"""Python export of notebooks/YLL_colab_openimages_140k_dataset.ipynb. Run the notebook in Colab."""

# %% [notebook cell 3]
from pathlib import Path
from google.colab import drive

drive.mount("/content/drive")
DRIVE_ROOT = Path("/content/drive/MyDrive/YLL")
OUT = DRIVE_ROOT / "datasets/yll_140k.zip"
WORK = OUT.parent / "yll_140k_work"
TARGET_IMAGES = 140_000
SEED = 42
WORKERS = 16
SHARD_SIZE = 1_000
# CLASS_MAP의 출처는 저장소 configs/datasets/openimages_obstacles.yaml이다.
CLASS_MAP = {
    "Box": "obstacle",
    "Toy": "obstacle",
    "Footwear": "obstacle",
    "Boot": "obstacle",
    "Sandal": "obstacle",
    "Book": "obstacle",
    "Chair": "obstacle",
    "Stool": "obstacle",
    "Table": "obstacle",
    "Coffee table": "obstacle",
    "Desk": "obstacle",
    "Shelf": "obstacle",
    "Bookcase": "obstacle",
    "Cabinetry": "obstacle",
    "Waste container": "obstacle",
    "Cart": "obstacle",
    "Ladder": "obstacle",
    "Suitcase": "obstacle",
    "Backpack": "obstacle",
    "Stairs": "obstacle",
    "Houseplant": "obstacle",
    "Flowerpot": "obstacle",
    "Plastic bag": "obstacle",
    "Bottle": "obstacle",
    "Tin can": "obstacle",
    "Bench": "obstacle",
    "Bicycle": "obstacle",
    "Dog": "obstacle",
    "Cat": "obstacle",
    "Person": "person"
}

# %% [notebook cell 5]
"""Plan the YLL Open Images training subset without downloading image bytes."""

from __future__ import annotations

import csv
import hashlib
import math
import random
import re
from pathlib import Path

_CLASS_INDEX = {"obstacle": 0, "person": 1}
_IMAGE_ID = re.compile(r"[0-9a-f]{16}")
_BOX_COLUMNS = ("XMin", "XMax", "YMin", "YMax")


def _box(row: dict[str, str]) -> tuple[float, float, float, float] | None:
    try:
        coordinates = [float(row[name]) for name in _BOX_COLUMNS]
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in coordinates):
        return None
    x1, x2, y1, y2 = [min(max(value, 0.0), 1.0) for value in coordinates]
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    w, h = x2 - x1, y2 - y1
    if round(w, 6) == 0 or round(h, 6) == 0:
        return None
    return (x1 + x2) / 2, (y1 + y2) / 2, w, h


def _targets(total_images: int) -> dict[str, int]:
    val = min(total_images - 1, max(1, (total_images * 15 + 50) // 100))
    background = (total_images * 5 + 50) // 100
    val_background = (background * val + total_images // 2) // total_images
    train_background = background - val_background
    return {
        "train_positive": total_images - val - train_background,
        "val_positive": val - val_background,
        "train_background": train_background,
        "val_background": val_background,
    }


def _round_robin(pools: list[list[str]], limit: int, rng: random.Random) -> list[str]:
    for pool in pools:
        rng.shuffle(pool)
    chosen: set[str] = set()
    ordered = []
    while pools and len(ordered) < limit:
        remaining = []
        for pool in pools:
            while pool and pool[-1] in chosen:
                pool.pop()
            if pool:
                image_id = pool.pop()
                ordered.append(image_id)
                chosen.add(image_id)
                if len(ordered) == limit:
                    return ordered
            if pool:
                remaining.append(pool)
        pools = remaining
    return ordered


def plan_images(
    annotation_csv: Path,
    classes_csv: Path,
    class_map: dict[str, str],
    *,
    total_images: int = 140_000,
    seed: int = 42,
) -> dict:
    """Return deterministic train/val foreground and background lists and quotas.

    The two CSV passes keep one integer mask per candidate in the first pass
    and materialize box strings only for selected and reserve images in the second.
    Annotation IDs without mapped boxes are background candidates.
    """
    if not isinstance(total_images, int) or total_images < 2:
        raise ValueError("total_images must be an integer of at least 2")
    if set(class_map.values()) != _CLASS_INDEX.keys():
        raise ValueError("class_map must map to exactly obstacle and person")
    sources = sorted(class_map)
    source_bits = {source: 2 << index for index, source in enumerate(sources)}
    with classes_csv.open(encoding="utf-8-sig", newline="") as file:
        label_names = {
            row["LabelName"]: row["DisplayName"]
            for row in csv.DictReader(file)
            if row["DisplayName"] in class_map
        }
    missing = set(class_map) - set(label_names.values())
    if missing:
        raise ValueError(f"Open Images has no classes named {sorted(missing)}")

    masks: dict[str, int] = {}
    label_bits = {label: source_bits[source] for label, source in label_names.items()}
    with annotation_csv.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        required = {"ImageID", "LabelName", "IsGroupOf", "IsDepiction", *_BOX_COLUMNS}
        if not required.issubset(rows.fieldnames or ()):
            raise ValueError("missing required Open Images box annotation columns")
        for row in rows:
            image_id = row["ImageID"]
            mask = masks.get(image_id)
            if mask is None:
                if not _IMAGE_ID.fullmatch(image_id):
                    raise ValueError(f"invalid Open Images image ID: {image_id!r}")
                masks[image_id] = mask = 0
            bit = label_bits.get(row["LabelName"])
            if bit is None or mask == -1:
                continue
            if row["IsGroupOf"] == "1" or row["IsDepiction"] == "1":
                masks[image_id] = -1
            else:
                # A mapped but unusable box must not make this image a background.
                masks[image_id] = mask | 1 | (bit if mask & bit or _box(row) else 0)

    positive = {split: [[] for _ in sources] for split in ("train", "val")}
    background: dict[str, list[str]] = {"train": [], "val": []}
    eligible = {"train_positive": 0, "val_positive": 0, "train_background": 0, "val_background": 0}
    for image_id in sorted(masks):
        mask = masks[image_id]
        if mask in (-1, 1):
            continue
        raw = hashlib.sha256(f"{seed}:{image_id}".encode()).digest()
        split = "val" if int.from_bytes(raw[:4], "big") / 2**32 < 0.15 else "train"
        if mask == 0:
            background[split].append(image_id)
            eligible[f"{split}_background"] += 1
            continue
        eligible[f"{split}_positive"] += 1
        bits = mask >> 1
        while bits:
            bit = bits & -bits
            positive[split][bit.bit_length() - 1].append(image_id)
            bits ^= bit
    excluded = sum(mask == -1 for mask in masks.values())
    invalid_only = sum(mask == 1 for mask in masks.values())
    del masks

    targets = _targets(total_images)
    for bucket, quota in targets.items():
        if eligible[bucket] < quota:
            raise ValueError(
                f"not enough Open Images candidates for {bucket}: {eligible[bucket]} < {quota}"
            )

    rng = random.Random(seed)
    selected: dict[str, list[str]] = {}
    for split in ("train", "val"):
        bucket = f"{split}_positive"
        target = targets[bucket]
        selected[bucket] = _round_robin(positive[split], target + (target + 19) // 20, rng)
        bucket = f"{split}_background"
        target = targets[bucket]
        rng.shuffle(background[split])
        selected[bucket] = background[split][: target + (target + 19) // 20]
    del positive, background

    positives = {
        image_id: []
        for split in ("train", "val")
        for image_id in selected[f"{split}_positive"]
    }
    classes = {label: _CLASS_INDEX[class_map[source]] for label, source in label_names.items()}
    with annotation_csv.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            lines = positives.get(row["ImageID"])
            cls = classes.get(row["LabelName"])
            if lines is None or cls is None:
                continue
            coords = _box(row)
            if coords is not None:
                lines.append(f"{cls} " + " ".join(f"{value:.6f}" for value in coords) + "\n")
    if any(not lines for lines in positives.values()):
        raise ValueError("selected positive image lost all of its annotations")

    return {
        "targets": targets,
        "buckets": {
            bucket: [
                [image_id, "".join(sorted(set(positives.get(image_id, ()))))]
                for image_id in image_ids
            ]
            for bucket, image_ids in selected.items()
        },
        "eligible": eligible,
        "excluded_marked_images": excluded,
        "excluded_invalid_only_images": invalid_only,
        "seed": seed,
        "total_images": total_images,
    }

# %% [notebook cell 6]
import hashlib
import json
import shutil
import tempfile
from urllib.request import Request, urlopen

SOURCES = {
    "classes": "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv",
    "boxes": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "images": "https://open-images-dataset.s3.amazonaws.com/train/{image_id}.jpg",
    "credits": "https://storage.googleapis.com/openimages/web/download_v7.html#image-information",
}
WORK.mkdir(parents=True, exist_ok=True)
plan_path = WORK / "plan.json"
settings = {"format": 1, "target": TARGET_IMAGES, "seed": SEED, "class_map": [list(pair) for pair in CLASS_MAP.items()],
            "sources": SOURCES}

def file_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def drive_space_for(target):
    pending = target.with_suffix(target.suffix + ".part")
    # A failed copy's temporary file is replaced on retry.
    reclaimable = pending.stat().st_size if pending.is_file() else 0
    return shutil.disk_usage(target.parent).free + reclaimable

def publish_file(local, target):
    pending = target.with_suffix(target.suffix + ".part")
    if local.stat().st_size > drive_space_for(target):
        raise RuntimeError(f"Drive 여유 공간이 부족합니다. {target}")
    shutil.copyfile(local, pending)
    if target.exists():
        raise FileExistsError(f"완성 파일이 이미 있습니다. {target}")
    pending.replace(target)

def request_open(url):
    return urlopen(Request(url, headers={"User-Agent": "YLL-OpenImages/1.0"}), timeout=45)

if not plan_path.is_file():
    if OUT.exists() or any(WORK.glob("*.zip")):
        raise RuntimeError("이미 생성한 ZIP이 있습니다. 원래 yll_140k_work/plan.json을 복원하세요.")
    with tempfile.TemporaryDirectory(prefix="yll_oi_annotations_") as temp:
        paths = {}
        for source in ("classes", "boxes"):
            print("박스 주석 준비", SOURCES[source], flush=True)
            paths[source] = Path(temp) / f"{source}.csv"
            with request_open(SOURCES[source]) as response, paths[source].open("wb") as output:
                size = response.headers.get("Content-Length")
                shutil.copyfileobj(response, output, length=1 << 20)
            if not paths[source].stat().st_size or (size and paths[source].stat().st_size != int(size)):
                raise RuntimeError(f"주석 다운로드가 중단됐습니다. ②를 다시 실행하세요. {source}")
        plan = plan_images(paths["boxes"], paths["classes"], CLASS_MAP, total_images=TARGET_IMAGES, seed=SEED)
        plan.update(settings=settings, source_sha256={key: file_sha256(path) for key, path in paths.items()})
        local_plan = Path(temp) / "plan.json"
        local_plan.write_text(json.dumps(plan, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        publish_file(local_plan, plan_path)
else:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("settings") != settings:
        raise ValueError("이전 다운로드 계획과 설정이 다릅니다. 기존 설정이나 새 작업 폴더를 사용하세요.")
plan_sha = file_sha256(plan_path)
if sum(plan["targets"].values()) != TARGET_IMAGES:
    raise ValueError("목표 이미지 수가 계획과 일치하지 않습니다.")
print("분할별 목표", plan["targets"])
print("예비분을 포함한 후보 수", {key: len(rows) for key, rows in plan["buckets"].items()})
print("계획 SHA-256", plan_sha)

# %% [notebook cell 8]
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from io import BytesIO
from time import sleep
from urllib.error import HTTPError
from zipfile import ZIP_STORED, ZipFile

from PIL import Image

def fetch_jpeg(row):
    image_id, _ = row
    if not _IMAGE_ID.fullmatch(image_id):
        raise ValueError(f"올바르지 않은 Open Images ID입니다. {image_id!r}")
    for attempt in range(3):
        try:
            with request_open(SOURCES["images"].format(image_id=image_id)) as response:
                data = response.read((20 << 20) + 1)
        except (OSError, HTTPException) as error:
            if isinstance(error, HTTPError) and error.code in (403, 404, 410):
                return None
            if attempt == 2:
                raise RuntimeError(f"이미지 다운로드를 재시도하세요. {image_id}") from error
            sleep(attempt + 1)
        else:
            break
    if len(data) > (20 << 20):
        return None
    try:
        with Image.open(BytesIO(data), formats=("JPEG",)) as image:
            if min(image.size) < 10 or max(image.size) > 4096:
                return None
            image.load()
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    return data

def image_members(split, image_id):
    if split not in ("train", "val") or not _IMAGE_ID.fullmatch(image_id):
        raise ValueError(f"잘못된 이미지 ID 또는 분할입니다. {split}/{image_id}")
    return f"images/{split}/{image_id}.jpg", f"labels/{split}/{image_id}.txt"

def read_shard(path, bucket, start, rows, remaining):
    with ZipFile(path) as archive:
        info = json.loads(archive.read("shard.json"))
        end, kept = info["end"], info["kept"]
        expected = {"plan_sha256": plan_sha, "bucket": bucket, "start": start, "end": end, "kept": kept}
        if info != expected or not start < end <= len(rows) or end - start > remaining:
            raise ValueError(f"다운로드 묶음과 계획이 다릅니다. {path}")
        kept_ids = set(kept)
        if kept != [image_id for image_id, _ in rows[start:end] if image_id in kept_ids]:
            raise ValueError(f"다운로드 묶음의 이미지 ID가 계획과 다릅니다. {path}")
        split = bucket.split("_")[0]
        members = ["shard.json"] + [name for image_id in kept for name in image_members(split, image_id)]
        if sorted(archive.namelist()) != sorted(members):
            raise ValueError(f"다운로드 묶음에 이미지 또는 라벨이 빠졌습니다. {path}")
    return end, kept

def collect_shards():
    shards = []
    for bucket, target in plan["targets"].items():
        rows = plan["buckets"][bucket]
        split = bucket.split("_")[0]
        start = count = 0
        while count < target:
            shard = WORK / f"{bucket}_{start:06d}.zip"
            if not shard.is_file():
                batch = rows[start:start + min(SHARD_SIZE, target - count)]
                if not batch:
                    raise RuntimeError(f"{bucket}의 예비 후보가 부족합니다. {count:,}/{target:,}장")
                with tempfile.TemporaryDirectory(prefix="yll_oi_shard_") as temp:
                    local = Path(temp) / shard.name
                    with ZipFile(local, "w", ZIP_STORED) as archive, ThreadPoolExecutor(max_workers=WORKERS) as pool:
                        kept = []
                        for (image_id, label), data in zip(batch, pool.map(fetch_jpeg, batch), strict=True):
                            if data is None:
                                continue
                            jpg_name, label_name = image_members(split, image_id)
                            archive.writestr(jpg_name, data)
                            archive.writestr(label_name, label)
                            kept.append(image_id)
                        archive.writestr("shard.json", json.dumps(
                            {"plan_sha256": plan_sha, "bucket": bucket, "start": start,
                             "end": start + len(batch), "kept": kept}))
                    read_shard(local, bucket, start, rows, target - count)
                    publish_file(local, shard)
            start, kept = read_shard(shard, bucket, start, rows, target - count)
            shards.append((shard, split, kept))
            count += len(kept)
            print(f"{bucket} {count:,}/{target:,}장", flush=True)
    return shards

shards = None if OUT.exists() else collect_shards()

# %% [notebook cell 10]
def verify_final(path):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        planned = {split: sum(count for key, count in plan["targets"].items() if key.startswith(split + "_"))
                   for split in ("train", "val")}
        if manifest["plan_sha256"] != plan_sha or manifest["images_per_part"] != planned:
            raise ValueError(f"기존 ZIP이 현재 생성 계획과 다릅니다. {path}")
        ids_text = archive.read("image_ids.txt")
        if hashlib.sha256(ids_text).hexdigest() != manifest["image_ids_sha256"]:
            raise ValueError(f"기존 ZIP의 이미지 ID 목록 해시가 다릅니다. {path}")
        expected = {"data.yaml", "manifest.json", "image_ids.txt"}
        ids = set()
        counts = {"train": 0, "val": 0}
        for row in ids_text.decode("ascii").splitlines():
            split, image_id = row.split("/")
            if split not in counts or image_id in ids:
                raise ValueError(f"중복 이미지 또는 잘못된 분할입니다. {row}")
            expected.update(image_members(split, image_id))
            counts[split] += 1
            ids.add(image_id)
        members = archive.namelist()
        if manifest["images_per_part"] != counts or len(expected) != len(members) or set(members) != expected:
            raise ValueError(f"ZIP의 이미지·라벨 쌍이 계획과 일치하지 않습니다. {path}")
    return counts

if shards is not None:
    shard_bytes = sum(path.stat().st_size for path, _, _ in shards)
    if shard_bytes > drive_space_for(OUT) or shard_bytes > shutil.disk_usage(tempfile.gettempdir()).free:
        raise RuntimeError("최종 ZIP을 만들 Drive 또는 Colab 디스크 여유 공간이 부족합니다.")
    with tempfile.TemporaryDirectory(prefix="yll_oi_final_") as temp:
        local = Path(temp) / OUT.name
        counts = {"train": 0, "val": 0}
        catalog = []
        boxes = {split: {"obstacle": 0, "person": 0} for split in counts}
        with ZipFile(local, "w", ZIP_STORED, allowZip64=True) as target:
            for path, split, kept in shards:
                with ZipFile(path) as source:
                    for image_id in kept:
                        jpeg_name, label_name = image_members(split, image_id)
                        target.writestr(jpeg_name, source.read(jpeg_name))
                        labels = source.read(label_name)
                        for line in labels.splitlines():
                            cls = int(line.split()[0])
                            if cls not in (0, 1):
                                raise ValueError(f"알 수 없는 YOLO 클래스입니다. {label_name}")
                            boxes[split][("obstacle", "person")[cls]] += 1
                        target.writestr(label_name, labels)
                        catalog.append(f"{split}/{image_id}\n")
                counts[split] += len(kept)
            if any(not all(counts.values()) for counts in boxes.values()):
                raise ValueError(f"학습·검증 분할에 두 클래스 라벨이 모두 필요합니다. {boxes}")
            ids_text = "".join(catalog).encode("ascii")
            target.writestr("image_ids.txt", ids_text)
            target.writestr("data.yaml", "train: images/train\nval: images/val\nnames:\n  0: obstacle\n  1: person\n")
            target.writestr("manifest.json", json.dumps(
                {"source_split": "train", "plan_sha256": plan_sha, "settings": settings,
                 "source_sha256": plan["source_sha256"], "images_per_part": counts,
                 "targets": plan["targets"], "boxes_per_part": boxes,
                 "image_ids_sha256": hashlib.sha256(ids_text).hexdigest(),
                 "license": "Open Images V7: annotations CC BY 4.0, images CC BY 2.0; see individual image credits in official metadata.",
                 "id_list": "image_ids.txt uses the YLL split; the original CVDF source split is train."},
                ensure_ascii=False, indent=2))
        verify_final(local)
        if OUT.exists():
            raise FileExistsError(f"결과 ZIP이 이미 있습니다. {OUT}")
        publish_file(local, OUT)

print("검증된 이미지·라벨 쌍", verify_final(OUT))
print(f"완료 {OUT} · {OUT.stat().st_size / 10**9:.2f} GB")
print("본학습 노트북 ①의 DATASET_ZIP에서 이 파일을 사용하세요.")
