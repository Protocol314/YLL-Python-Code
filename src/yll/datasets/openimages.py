"""Open Images V7 일부를 YOLO 형식 장애물 데이터셋으로 만든다.

데이터 확보 절차는 archive/docs/10_DATASET_AND_LABELING.md의 ③을 참고한다.

표준 라이브러리만 쓴다(Colab·PC 공용). 흐름:

1. 클래스 목록·박스 주석 CSV를 받는다(캐시 폴더, SHA256 기록).
2. 설정의 ``class_map``에 있는 클래스 박스를 모은다.
   묶음 박스(IsGroupOf)·그림 속 물체(IsDepiction)가 있는 이미지는 뺀다.
   개별 물체가 라벨되지 않아 학습을 망치기 때문이다.
3. 원본 클래스마다 최대 N장을 seed 고정으로 고르고, 장애물 없는 배경 이미지를 일정 비율 섞는다.
4. 이미지 ID 해시로 train/val을 나누고(다시 만들어도 같은 분할), 이미지를 받아 YOLO 라벨·data.yaml·
   manifest를 쓴다.

사용::

    python -m yll.datasets.openimages --config configs/datasets/openimages_obstacles.yaml \\
        --out /content/datasets/oi_obstacles [--dry-run] [--resume] [--workers 16]

라이선스: Open Images 주석 CC BY 4.0, 이미지 CC BY 2.0.
이미지별 저작자 표시는 Open Images 메타데이터에 있고, 선택한 ID는 ``image_ids.txt``에 남긴다.
데이터는 git에 올리지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .._record import Record, spec
from ..config import load_yaml
from ..exceptions import ConfigError, SchemaValidationError
from ..types import SCHEMA_VERSION

BASE_URL = "https://storage.googleapis.com/openimages"
CSV_URLS = {
    "classes": f"{BASE_URL}/v7/oidv7-class-descriptions-boxable.csv",
    "validation": f"{BASE_URL}/v5/validation-annotations-bbox.csv",
    "test": f"{BASE_URL}/v5/test-annotations-bbox.csv",
    "train": f"{BASE_URL}/v6/oidv6-train-annotations-bbox.csv",
}
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"
SPLITS = ("validation", "test", "train")
_USER_AGENT = "yll-dataset-builder/0.1"

Fetch = Callable[[str, Path], None]


@dataclass(frozen=True, kw_only=True)
class OpenImagesSubsetConfig(Record):
    schema_version: int = spec(default=SCHEMA_VERSION, const=SCHEMA_VERSION)
    names: tuple[str, ...] = spec(minItems=1, uniqueItems=True)
    class_map: dict[str, str]
    splits: tuple[str, ...] = spec(minItems=1, uniqueItems=True)
    max_images_per_class: int = spec(minimum=1)
    background_fraction: float = spec(minimum=0.0, maximum=0.5)
    val_fraction: float = spec(exclusiveMinimum=0.0, exclusiveMaximum=1.0)
    seed: int
    exclude_group_of: bool
    exclude_depiction: bool

    def _validate(self) -> None:
        if not self.class_map:
            self._fail("class_map must not be empty")
        unknown = sorted(set(self.class_map.values()) - set(self.names))
        if unknown:
            self._fail(f"class_map targets not in names: {unknown}")
        bad = sorted(set(self.splits) - set(SPLITS))
        if bad:
            self._fail(f"unknown splits {bad}; choose from {list(SPLITS)}")


@dataclass(frozen=True)
class Box:
    image_id: str
    split: str
    source: str  # Open Images 표시 이름
    target: str  # 출력 클래스
    x_min: float
    x_max: float
    y_min: float
    y_max: float


def load_config(path: str | Path) -> OpenImagesSubsetConfig:
    try:
        return OpenImagesSubsetConfig.from_dict(load_yaml(path), path=str(path))
    except SchemaValidationError as exc:
        raise ConfigError(str(exc)) from exc


def read_class_descriptions(path: Path) -> dict[str, str]:
    """LabelName(/m/...) → DisplayName."""
    with open(path, encoding="utf-8", newline="") as fh:
        return {row["LabelName"]: row["DisplayName"] for row in csv.DictReader(fh)}


def resolve_label_map(cfg: OpenImagesSubsetConfig, descriptions: dict[str, str]) -> dict[str, str]:
    """LabelName → 표시 이름 (class_map에 있는 것만). 없는 이름은 오류(조용히 빠뜨리지 않음)."""
    by_name: dict[str, list[str]] = defaultdict(list)
    for label, name in descriptions.items():
        by_name[name].append(label)
    missing = sorted(n for n in cfg.class_map if n not in by_name)
    if missing:
        raise ConfigError(f"Open Images has no class named {missing}")
    return {label: name for name in cfg.class_map for label in by_name[name]}


def scan_annotations(
    rows: Iterable[dict[str, str]],
    split: str,
    label_map: dict[str, str],
    cfg: OpenImagesSubsetConfig,
) -> tuple[dict[str, list[Box]], set[str], set[str]]:
    """(이미지별 박스, 제외 이미지, 이 분할의 전체 이미지 ID)."""
    boxes: dict[str, list[Box]] = defaultdict(list)
    excluded: set[str] = set()
    all_ids: set[str] = set()
    for row in rows:
        image_id = row["ImageID"]
        all_ids.add(image_id)
        source = label_map.get(row["LabelName"])
        if source is None:
            continue
        if (cfg.exclude_group_of and row.get("IsGroupOf") == "1") or (
            cfg.exclude_depiction and row.get("IsDepiction") == "1"
        ):
            excluded.add(image_id)
            continue
        boxes[image_id].append(
            Box(
                image_id=image_id,
                split=split,
                source=source,
                target=cfg.class_map[source],
                x_min=float(row["XMin"]),
                x_max=float(row["XMax"]),
                y_min=float(row["YMin"]),
                y_max=float(row["YMax"]),
            )
        )
    return boxes, excluded, all_ids


def select_images(
    boxes: dict[str, list[Box]],
    excluded: set[str],
    all_ids: set[str],
    cfg: OpenImagesSubsetConfig,
) -> tuple[list[str], list[str]]:
    """(장애물 이미지, 배경 이미지). seed가 같으면 같은 결과."""
    rng = random.Random(cfg.seed)
    usable = {i: b for i, b in boxes.items() if i not in excluded}
    by_source: dict[str, list[str]] = defaultdict(list)
    for image_id in sorted(usable):
        for source in sorted({b.source for b in usable[image_id]}):
            by_source[source].append(image_id)
    chosen: dict[str, None] = {}
    for source in cfg.class_map:  # 설정 순서대로
        candidates = by_source.get(source, [])
        rng.shuffle(candidates)
        for image_id in candidates[: cfg.max_images_per_class]:
            chosen.setdefault(image_id, None)
    positives = list(chosen)
    n_background = round(len(positives) * cfg.background_fraction / (1 - cfg.background_fraction))
    pool = sorted(all_ids - set(boxes) - excluded)
    background = rng.sample(pool, min(n_background, len(pool)))
    return positives, background


def split_for(image_id: str, seed: int, val_fraction: float) -> str:
    digest = hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest()
    return "val" if int(digest[:8], 16) / 0x1_0000_0000 < val_fraction else "train"


def yolo_lines(boxes: Iterable[Box], names: tuple[str, ...]) -> list[str]:
    """정규화 xyxy → ``cls xc yc w h``. 범위 밖은 자르고 면적 0 박스는 버린다."""
    index = {n: i for i, n in enumerate(names)}
    lines = []
    for b in boxes:
        x1, x2 = sorted((min(max(b.x_min, 0.0), 1.0), min(max(b.x_max, 0.0), 1.0)))
        y1, y2 = sorted((min(max(b.y_min, 0.0), 1.0), min(max(b.y_max, 0.0), 1.0)))
        if x2 - x1 <= 0.0 or y2 - y1 <= 0.0:
            continue
        lines.append(
            f"{index[b.target]} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"
        )
    return lines


def http_fetch(url: str, dest: Path, timeout: float = 60.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cached(name: str, cache: Path, fetch: Fetch) -> Path:
    url = CSV_URLS[name]
    dest = cache / url.rsplit("/", 1)[1]
    if not (dest.exists() and dest.stat().st_size > 0):
        print(f"downloading {url}", flush=True)
        fetch(url, dest)
    return dest


def build(
    cfg: OpenImagesSubsetConfig,
    out_dir: Path,
    *,
    cache_dir: Path,
    fetch: Fetch = http_fetch,
    workers: int = 16,
    dry_run: bool = False,
    resume: bool = False,
) -> dict:
    """데이터셋을 만들고 manifest(dict)를 돌려준다.

    ``dry_run``이면 이미지를 받지 않고 개수만 센다.
    """
    if not dry_run and out_dir.exists() and any(out_dir.iterdir()) and not resume:
        raise FileExistsError(f"{out_dir} is not empty; use a new folder or --resume")
    descriptions = read_class_descriptions(_cached("classes", cache_dir, fetch))
    label_map = resolve_label_map(cfg, descriptions)

    boxes: dict[str, list[Box]] = {}
    excluded: set[str] = set()
    split_of_image: dict[str, str] = {}  # 이미지 ID → Open Images 원본 분할 (이미지 URL에 필요)
    sources = {"classes": CSV_URLS["classes"]}
    for split in cfg.splits:
        path = _cached(split, cache_dir, fetch)
        sources[split] = CSV_URLS[split]
        with open(path, encoding="utf-8", newline="") as fh:
            b, e, ids = scan_annotations(csv.DictReader(fh), split, label_map, cfg)
        overlap = ids & split_of_image.keys()
        if overlap:  # 분할 사이 ID 중복은 없어야 한다
            raise SchemaValidationError(f"{len(overlap)} image ids repeat across splits")
        boxes.update(b)
        excluded |= e
        split_of_image.update(dict.fromkeys(ids, split))
    positives, background = select_images(boxes, excluded, set(split_of_image), cfg)
    selected = positives + background
    part = {i: split_for(i, cfg.seed, cfg.val_fraction) for i in selected}
    counts: dict[str, Counter] = {"train": Counter(), "val": Counter()}
    for image_id in positives:
        for b in boxes[image_id]:
            counts[part[image_id]][b.target] += 1
    summary = {
        "positive_images": len(positives),
        "background_images": len(background),
        "excluded_images": len(excluded),
        "images_per_part": dict(Counter(part.values())),
        "boxes_per_part": {k: dict(v) for k, v in counts.items()},
        "source_class_images": dict(
            Counter(s for i in positives for s in {b.source for b in boxes[i]})
        ),
    }
    if dry_run:
        return {"dry_run": True, **summary}

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    def get(image_id: str) -> str | None:
        dest = out_dir / "images" / part[image_id] / f"{image_id}.jpg"
        if dest.exists() and dest.stat().st_size > 0:
            return None
        url = IMAGE_URL.format(split=split_of_image[image_id], image_id=image_id)
        for _ in range(3):
            try:
                fetch(url, dest)
                return None
            except OSError as exc:
                error = f"{image_id}: {exc}"
        return error

    with ThreadPoolExecutor(max_workers=workers) as pool:
        failures = [f for f in pool.map(get, selected) if f]
    failed_ids = {f.split(":", 1)[0] for f in failures}

    kept = [i for i in selected if i not in failed_ids]
    for image_id in kept:
        lines = yolo_lines(boxes.get(image_id, []), cfg.names)
        label = out_dir / "labels" / part[image_id] / f"{image_id}.txt"
        label.write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")
    ids_text = "".join(f"{split_of_image[i]}/{i}\n" for i in sorted(kept))
    (out_dir / "image_ids.txt").write_text(ids_text, encoding="utf-8", newline="\n")
    data_yaml = (
        f"path: {out_dir.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(cfg.names))
    )
    (out_dir / "data.yaml").write_text(data_yaml, encoding="utf-8", newline="\n")

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": cfg.to_dict(),
        "sources": {
            k: {"url": url, "sha256": _sha256(_cached(k, cache_dir, fetch))}
            for k, url in sources.items()
        },
        "label_map": dict(sorted(label_map.items())),
        **summary,
        "download_failures": len(failures),
        "kept_images": len(kept),
        "image_ids_sha256": _sha256(out_dir / "image_ids.txt"),
        "license": "Open Images V7: annotations CC BY 4.0, images CC BY 2.0 (per-image attribution "
        "via Open Images metadata; ids in image_ids.txt). Not for redistribution in git.",
        "note": "public data is supplementary; evaluate on the project's own captured test set",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    if failures:
        (out_dir / "download_failures.txt").write_text(
            "".join(f + "\n" for f in failures), encoding="utf-8", newline="\n"
        )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a YOLO obstacle dataset from Open Images V7"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="CSV cache folder (default: <out>/../_oi_cache)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-images-per-class", type=int)
    parser.add_argument("--splits", nargs="+", choices=SPLITS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    overrides = {}
    if args.max_images_per_class:
        overrides["max_images_per_class"] = args.max_images_per_class
    if args.splits:
        overrides["splits"] = tuple(args.splits)
    if overrides:
        cfg = OpenImagesSubsetConfig.from_dict({**cfg.to_dict(), **overrides})
    cache = args.cache or args.out.parent / "_oi_cache"
    manifest = build(
        cfg,
        args.out,
        cache_dir=cache,
        workers=args.workers,
        dry_run=args.dry_run,
        resume=args.resume,
    )
    keys = (
        "positive_images",
        "background_images",
        "excluded_images",
        "images_per_part",
        "boxes_per_part",
        "kept_images",
        "download_failures",
    )
    print(json.dumps({k: manifest[k] for k in keys if k in manifest}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
