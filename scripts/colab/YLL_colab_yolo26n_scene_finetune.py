"""Python export of notebooks/YLL_colab_yolo26n_scene_finetune.ipynb. Run the notebook in Colab."""

# %% [notebook cell 4]
from pathlib import Path

TASK = "detect"                       # "detect" 또는 "semantic"
ACTION = "prepare"                    # "prepare", "train", "resume", "evaluate"
RUN_ID = "train50k01"
DATASET_TAG = "coco2017_ade2016_v1"     # 같은 파일명의 원본을 바꿨다면 새 태그
COPY_COCO_IMAGES_LOCAL = True         # 준비 중 원본 JPEG ZIP을 /content에 잠시 복사
EXPORT_NCNN = False
SHOW_LABEL_PREVIEW = True

ROOT = Path("/content/drive/MyDrive/YLL")
WORK = Path("/content/yll_scene_v2")
CACHE_ROOT = ROOT / "datasets/scene_v2_50k"
SOURCE_ZIP_DIR = ROOT / "datasets"  # 원본 ZIP을 둔 실제 Drive 폴더
COCO_ANNOTATIONS_ZIP = SOURCE_ZIP_DIR / "annotations_trainval2017.zip"
COCO_TRAIN_ZIP = SOURCE_ZIP_DIR / "train2017.zip"
COCO_VAL_ZIP = SOURCE_ZIP_DIR / "val2017.zip"
COCO_STUFF_ZIP = SOURCE_ZIP_DIR / "stuffthingmaps_trainval2017.zip"
ADE20K_ZIP = SOURCE_ZIP_DIR / "ADEChallengeData2016.zip"
YLL_LAST = ROOT / "runs/yolo26n_oi_obstacles_140k_ft_v1/weights/last.pt"
EXPECTED_LAST_SHA256 = "ea2c4fb87e57144c079694f73d816883177bcf4d695b3c051b0533783d2331d0"
SEMANTIC_BASE = WORK / "yolo26n-sem-ade20k.pt"
PREVIEW_IMAGE = None                  # 선택: 현장 사진 한 장의 로컬 Path

DETECT_NAMES = (
    "person", "bicycle", "car", "motorcycle", "bus", "truck", "bench", "backpack",
    "bottle", "chair", "potted_plant", "suitcase", "dining_table", "traffic_light",
    "stop_sign", "dog",
)
SEMANTIC_NAMES = ("other", "wall", "floor", "road", "sidewalk")
DETECT_TRAIN_IMAGES, DETECT_VAL_IMAGES = 50_000, 2_000
SEMANTIC_TRAIN_IMAGES, SEMANTIC_VAL_IMAGES = 50_000, 2_000
SHARD_IMAGES = 1_000

EPOCHS, IMGSZ, BATCH, WORKERS = 20, 512, 8, 2
EDGE_IMGSZ, DETECT_CONF, SEED = 320, 0.25, 42
ULTRALYTICS_VERSION = "8.4.218"
REPO_BASE = "de0e40e8e394e58f53fe087bf67bfe16c199cc7f"
NOTEBOOK_REVISION = "scene_v2"

DETECT_ENABLED = TASK == "detect"

# ①을 다시 실행하면 이전 실행 결과 대신 현재 설정으로 ②와 ⑥을 확인한다.
SCENE_SETUP_READY = SCENE_DATA_READY = None

# %% [notebook cell 6]
SCENE_SETUP_READY = SCENE_DATA_READY = None

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from importlib.metadata import version
from zipfile import is_zipfile

import yaml
from google.colab import drive

if globals().get("TASK") not in {"detect", "semantic"} or globals().get("ACTION") not in {
    "prepare", "train", "resume", "evaluate",
}:
    raise ValueError("① 설정 셀에서 TASK와 ACTION을 확인하고 ①부터 실행하세요.")
if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", RUN_ID):
    raise ValueError("RUN_ID는 영문·숫자·밑줄·대시 1~48자입니다.")
limits = (DETECT_TRAIN_IMAGES, DETECT_VAL_IMAGES, SEMANTIC_TRAIN_IMAGES, SEMANTIC_VAL_IMAGES, SHARD_IMAGES)
if any(type(limit) is not int or limit < 1 for limit in limits):
    raise ValueError("학습·검증 장수와 Drive 묶음 크기는 양의 정수여야 합니다.")
if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", DATASET_TAG):
    raise ValueError("DATASET_TAG는 영문·숫자·밑줄·대시 1~64자입니다.")
if min(EPOCHS, BATCH) < 1 or WORKERS < 0 or any(size < 32 or size % 32 for size in (IMGSZ, EDGE_IMGSZ)):
    raise ValueError("학습 회수·배치·워커 또는 32의 배수 입력 크기를 확인하세요.")

drive_mountpoint = "/content/drive"
if os.path.ismount(drive_mountpoint) and os.path.isdir(f"{drive_mountpoint}/MyDrive"):
    print("② 현재 연결된 Google Drive를 재사용합니다.", flush=True)
else:
    print("② Google Drive 연결을 다시 설정합니다. 인증 창이 열리면 연결을 완료하세요.", flush=True)
    drive.mount(drive_mountpoint, force_remount=True, timeout_ms=180_000)
if not ROOT.is_dir():
    raise FileNotFoundError(f"Drive의 YLL 폴더가 없습니다. {ROOT}\n①의 ROOT를 실제 Drive 경로로 지정하세요.")
WORK.mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(WORK / "ultralytics")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


archive_paths = {
    "coco_annotations": COCO_ANNOTATIONS_ZIP,
    "coco_train": COCO_TRAIN_ZIP,
    "coco_val": COCO_VAL_ZIP,
    "ade20k": ADE20K_ZIP,
    "coco_stuff": COCO_STUFF_ZIP,
}
class_names = DETECT_NAMES if DETECT_ENABLED else SEMANTIC_NAMES
target_counts = (
    {"train": DETECT_TRAIN_IMAGES, "val": DETECT_VAL_IMAGES}
    if DETECT_ENABLED else {"train": SEMANTIC_TRAIN_IMAGES, "val": SEMANTIC_VAL_IMAGES}
)
plan_spec = {
    "revision": NOTEBOOK_REVISION,
    "dataset_tag": DATASET_TAG,
    "task": TASK,
    "seed": SEED,
    "detect_sizes": [DETECT_TRAIN_IMAGES, DETECT_VAL_IMAGES],
    "semantic_sizes": [SEMANTIC_TRAIN_IMAGES, SEMANTIC_VAL_IMAGES],
    "detect_names": list(DETECT_NAMES),
    "semantic_names": list(SEMANTIC_NAMES),
    "sources": {name: str(path) for name, path in archive_paths.items()},
}


def structure_sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def scene_plan_path(spec):
    return CACHE_ROOT / "plans" / f"{spec['task']}_{structure_sha(spec)[:24]}.json"


source_zip_urls = {
    "coco_annotations": "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "coco_train": "https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip",
    "coco_val": "https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip",
    "ade20k": "https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip",
    "coco_stuff": "https://huggingface.co/datasets/JPShi/COCO-Stuff/resolve/main/stuffthingmaps_trainval2017.zip",
}


def require_source_file(key):
    source = archive_paths[key]
    if not source.is_file():
        raise FileNotFoundError(
            f"⑥에서 필요한 원본 ZIP이 없습니다. {source}\n"
            f"받는 곳: {source_zip_urls[key]}\n"
            "이 경로에 파일을 두거나 ①의 해당 ZIP 경로를 수정한 뒤 ②부터 다시 실행하세요."
        )
    return source


plan_path = scene_plan_path(plan_spec)
if plan_path.is_file():
    print(f"② 기존 데이터 계획 확인 · {plan_path.name}. ⑥에서 Drive 묶음을 검사합니다.", flush=True)
elif ACTION == "prepare":
    required = ("coco_annotations", "coco_train", "coco_val")
    if not DETECT_ENABLED:
        required += ("ade20k", "coco_stuff")
    problems = []
    print(f"② 원본 ZIP 확인 · {SOURCE_ZIP_DIR}", flush=True)
    for key in required:
        source = archive_paths[key]
        if not source.is_file():
            status = "파일 없음"
        elif not is_zipfile(source):
            status = "ZIP 형식을 확인할 수 없음"
        else:
            print(f"확인 · {source.name}", flush=True)
            continue
        problems.append(f"{status} · {source}\n  받는 곳: {source_zip_urls[key]}")
    if problems:
        raise FileNotFoundError(
            "\n".join(problems)
            + "\n위 경로에 원본 ZIP을 풀지 않고 저장하세요. 다른 폴더에 있다면 "
            "①의 SOURCE_ZIP_DIR 또는 개별 ZIP 경로를 바꾼 뒤 ②를 다시 실행하세요."
        )
else:
    raise FileNotFoundError(
        f"이 설정의 Drive 데이터 계획이 없습니다. {plan_path}\n"
        "기존 묶음을 재사용하려면 ①을 이전과 같은 설정으로 맞추세요. "
        "처음 실행한다면 CPU 런타임에서 ACTION='prepare'로 ⑥을 완료하세요."
    )


if ACTION != "prepare":
    from importlib.metadata import PackageNotFoundError

    try:
        installed_version = version("ultralytics")
    except PackageNotFoundError:
        installed_version = None
    if installed_version != ULTRALYTICS_VERSION:
        if "ultralytics" in sys.modules:
            raise RuntimeError("Colab 런타임을 다시 시작하고 ①부터 실행하세요.")
        subprocess.run([sys.executable, "-m", "pip", "install", f"ultralytics=={ULTRALYTICS_VERSION}"],
                       check=True)
    import torch
    from ultralytics import YOLO, settings

    settings.update(dict.fromkeys(
        ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb"), False
    ))
    if ACTION in {"train", "resume"} and not torch.cuda.is_available():
        raise RuntimeError("GPU 런타임으로 연결하고 ①부터 다시 실행하세요.")
    DEVICE = 0 if torch.cuda.is_available() else "cpu"

SCENE_SETUP_READY = (TASK, ACTION)
print(f"② 확인 완료 · {TASK} / {ACTION} · 실제 데이터 준비는 ⑥에서 시작합니다.", flush=True)

# %% [notebook cell 8]
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from zipfile import ZipFile


def _coco_box(bbox, image_width, image_height):
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in bbox):
        return None
    x, y, width, height = bbox
    left, right = max(0, x), min(image_width, x + width)
    top, bottom = max(0, y), min(image_height, y + height)
    if right <= left or bottom <= top:
        return None
    return (
        (left + right) / (2 * image_width),
        (top + bottom) / (2 * image_height),
        (right - left) / image_width,
        (bottom - top) / image_height,
    )


def _plan_coco_split(source, split, count, names, seed):
    official_split = f"{split}2017"
    official_classes = {row["name"].replace(" ", "_"): row["id"] for row in source["categories"]}
    missing = set(names) - official_classes.keys()
    if missing:
        raise ValueError(f"COCO 원본에 없는 검출 클래스가 있습니다. {sorted(missing)}")
    target_classes = {official_classes[name]: class_id for class_id, name in enumerate(names)}
    images = {}
    seen_ids = set()
    for row in source["images"]:
        image_id = row["id"]
        if type(image_id) is not int or not 0 <= image_id < 10**12 or image_id in seen_ids:
            raise ValueError(f"COCO {official_split} 이미지 ID가 중복되었거나 형식이 다릅니다.")
        seen_ids.add(image_id)
        if (row.get("file_name") == f"{image_id:012d}.jpg"
                and all(type(row.get(key)) is int and row[key] > 0 for key in ("width", "height"))
                and type(row.get("license")) is int):
            images[image_id] = row

    boxes = defaultdict(list)
    excluded = set()
    for row in source["annotations"]:
        class_id = target_classes.get(row["category_id"])
        image_id = row["image_id"]
        if class_id is None or image_id not in images or image_id in excluded:
            continue
        image = images[image_id]
        normalized = _coco_box(row.get("bbox"), image["width"], image["height"])
        if row.get("iscrowd") not in (0, False) or normalized is None:
            excluded.add(image_id)
        else:
            boxes[image_id].append((class_id, normalized))

    positive_pool = sorted(set(boxes) - excluded)
    negative_pool = sorted(set(images) - boxes.keys() - excluded)
    if count > len(positive_pool) + len(negative_pool):
        raise ValueError(
            f"COCO {official_split} 검출 표본이 부족합니다. 목표 {count:,}장, "
            f"유효 양성 {len(positive_pool):,}장, 주석상 음성 {len(negative_pool):,}장."
        )
    negative_count = max(min(count // 20, len(negative_pool)), count - len(positive_pool))
    positive_count = count - negative_count

    by_class = [set() for _ in names]
    for image_id in positive_pool:
        for class_id, _ in boxes[image_id]:
            by_class[class_id].add(image_id)
    if any(not ids for ids in by_class):
        absent = [name for name, ids in zip(names, by_class) if not ids]
        raise ValueError(f"COCO {official_split}에서 유효한 박스가 없는 클래스입니다. {absent}")

    rng = random.Random(seed)
    selected = set()
    # 희소 클래스부터 일부 자리를 확보한 뒤 남은 자리는 대상 박스가 있는 전체 후보에서 뽑는다.
    floor = max(1, positive_count // (4 * len(names)))
    for pool in sorted(by_class, key=len):
        missing_count = max(0, floor - len(pool & selected))
        options = sorted(pool - selected)
        add_count = min(missing_count, len(options), positive_count - len(selected))
        selected.update(rng.sample(options, add_count))
    options = [image_id for image_id in positive_pool if image_id not in selected]
    selected.update(rng.sample(options, positive_count - len(selected)))
    selected.update(rng.sample(negative_pool, negative_count))

    records = []
    label_images, label_boxes = Counter(), Counter()
    for image_id in sorted(selected):
        image = images[image_id]
        labels = boxes.get(image_id, ())
        for class_id in {class_id for class_id, _ in labels}:
            label_images[names[class_id]] += 1
        label_boxes.update(names[class_id] for class_id, _ in labels)
        label = "".join(
            f"{class_id} " + " ".join(f"{value:.9g}" for value in values) + "\n"
            for class_id, values in labels
        )
        stem = f"{image_id:012d}"
        records.append({
            "split": split, "source": "coco", "id": stem,
            "image": f"{official_split}/{stem}.jpg", "label": label,
            "width": image["width"], "height": image["height"], "license": image["license"],
        })

    if len(records) != count:
        raise RuntimeError(f"COCO {official_split} 검출 표본 수가 목표와 다릅니다.")
    absent = [name for name in names if not label_images[name]]
    if absent:
        raise ValueError(f"COCO {official_split} 목표가 너무 작아 클래스가 빠졌습니다. {absent}")
    report = {
        "official_split": official_split,
        "official_images": len(seen_ids),
        "invalid_metadata_images": len(seen_ids) - len(images),
        "excluded_target_crowd_or_invalid_images": len(excluded),
        "positive_candidates": len(positive_pool),
        "annotation_negative_candidates": len(negative_pool),
        "images": len(records),
        "annotation_negative_images": negative_count,
        "annotation_negative_fraction": negative_count / len(records),
        "class_images": {name: label_images[name] for name in names},
        "class_boxes": {name: label_boxes[name] for name in names},
        "license_images": {str(license_id): number for license_id, number in sorted(
            Counter(row["license"] for row in records).items()
        )},
    }
    metadata = {
        f"{image_id:012d}": {key: image[key] for key in ("width", "height", "license")}
        for image_id, image in images.items()
    }
    return records, report, metadata


def plan_detection(annotation_zip, train_count, val_count, names, seed):
    annotation_zip = Path(annotation_zip)
    if not annotation_zip.is_file():
        raise FileNotFoundError(f"COCO instances 주석 ZIP을 Drive에 준비하세요. {annotation_zip}")
    if not names or len(set(names)) != len(names):
        raise ValueError("검출 클래스 목록의 이름과 순서를 확인하세요.")
    if any(type(count) is not int or count < 1 for count in (train_count, val_count)):
        raise ValueError("COCO 학습·검증 장수는 양의 정수여야 합니다.")
    records, splits, licenses, coco_info = [], {}, {}, {}
    with ZipFile(annotation_zip) as archive:
        for index, (split, count) in enumerate((("train", train_count), ("val", val_count))):
            with archive.open(f"annotations/instances_{split}2017.json") as member:
                source = json.load(member)
            licenses.update({str(row["id"]): row for row in source.get("licenses", ())})
            split_records, splits[split], coco_info[split] = _plan_coco_split(
                source, split, count, names, seed + index,
            )
            records.extend(split_records)
            del source

    if len({row["id"] for row in records}) != len(records):
        raise ValueError("COCO 학습·검증의 이미지 ID가 중복됩니다.")
    source_report = {
        "source": "COCO 2017 instances",
        "source_url": "https://cocodataset.org/dataset/detection-2017.htm",
        "license_url": "https://cocodataset.org/dataset/termsofuse.htm",
        "annotation_sha256": file_sha256(annotation_zip),
        "seed": seed,
        "names": list(names),
        "licenses": licenses,
        "splits": splits,
    }
    return records, source_report, coco_info

print("③ 검출 표본 선별 함수 등록 완료 · 실제 데이터 처리는 ⑥에서 시작합니다.", flush=True)

# %% [notebook cell 10]
from collections import Counter, deque
from pathlib import Path
import io
import random
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image


SURFACE_CLASS_NAMES = ("other", "wall", "floor", "road", "sidewalk")
SURFACE_RAW_GROUPS = {
    "ade20k": {1: (1,), 2: (4,), 3: (7,), 4: (12,)},
    # COCO-Stuff indexed PNG IDs are official label IDs minus one.
    "coco_stuff": {1: tuple(range(170, 177)), 2: tuple(range(113, 118)), 3: (148,), 4: (139,)},
}
SURFACE_MAX_LABEL = {"ade20k": 150, "coco_stuff": 181}


def _surface_lut(source):
    table = np.full(256, 255, dtype=np.uint8)
    lo = 1 if source == "ade20k" else 0
    table[lo:SURFACE_MAX_LABEL[source] + 1] = 0
    for class_id, raw_ids in SURFACE_RAW_GROUPS[source].items():
        table[list(raw_ids)] = class_id
    return table


SURFACE_LUTS = {source: _surface_lut(source) for source in SURFACE_RAW_GROUPS}


def _check_surface_indices(raw, source):
    maximum = SURFACE_MAX_LABEL[source]
    if raw.ndim != 2 or raw.dtype != np.uint8 or not raw.size:
        raise ValueError(f"{source} 마스크는 8비트 인덱스 PNG여야 합니다.")
    invalid = (raw > maximum) & (raw != 255)
    if np.any(invalid):
        raise ValueError(f"{source} 마스크의 원본 픽셀 ID 범위가 다릅니다.")


def remap_surface_mask(raw, source):
    _check_surface_indices(raw, source)
    return SURFACE_LUTS[source][raw]


def _surface_zip_indexes(ade, stuff, coco_info, excluded):
    ade_pattern = re.compile(
        r"ADEChallengeData2016/(images|annotations)/(training|validation)/"
        r"([A-Za-z0-9_-]+)\.(jpg|png)"
    )
    stuff_pattern = re.compile(r"(?:annotations/)?(train|val)2017/(\d{12})\.png")
    ade_rows = {}
    coco_rows = {"train": {}, "val": {}}
    for entry in ade.infolist():
        match = ade_pattern.fullmatch(entry.filename)
        if not match:
            continue
        kind, source_split, sample_id, extension = match.groups()
        if extension != ("jpg" if kind == "images" else "png"):
            continue
        split = "train" if source_split == "training" else "val"
        row = ade_rows.setdefault(
            (split, sample_id), {"split": split, "id": sample_id, "source": "ade20k"}
        )
        field = "image" if kind == "images" else "mask"
        if field in row:
            raise ValueError(f"ADE20K ZIP의 중복 경로를 확인하세요. {entry.filename}")
        row[field] = entry.filename
    for entry in stuff.infolist():
        match = stuff_pattern.fullmatch(entry.filename)
        if not match:
            continue
        split, sample_id = match.groups()
        if sample_id in excluded or sample_id not in coco_info[split]:
            continue
        if sample_id in coco_rows[split]:
            raise ValueError(f"COCO-Stuff ZIP의 중복 마스크를 확인하세요. {entry.filename}")
        info = coco_info[split][sample_id]
        coco_rows[split][sample_id] = {
            "split": split, "source": "coco_stuff", "id": sample_id,
            "image": f"{split}2017/{sample_id}.jpg", "mask": entry.filename,
            "width": info["width"], "height": info["height"], "license": info["license"],
        }
    ade_splits = {"train": [], "val": []}
    for row in ade_rows.values():
        if "image" in row and "mask" in row:
            ade_splits[row["split"]].append(row)
    if not all(ade_splits.values()):
        raise ValueError("ADEChallengeData2016 ZIP의 공식 이미지·마스크 train/val 쌍을 확인하세요.")
    if not all(coco_rows.values()):
        raise ValueError("COCO-Stuff 공식 ZIP에 검출과 겹치지 않는 train/val 마스크가 필요합니다.")
    return ade_splits, {key: list(rows.values()) for key, rows in coco_rows.items()}


def _surface_candidates(archive, records, seed):
    rows = sorted(records, key=lambda row: row["id"])
    random.Random(seed).shuffle(rows)
    candidates = []
    rejected = 0
    for index, row in enumerate(rows, 1):
        if index == 1 or index % 5000 == 0 or index == len(rows):
            print(f"{row['source']} {row['split']} 마스크 확인 {index:,}/{len(rows):,}", flush=True)
        try:
            mask_info = archive.getinfo(row["mask"])
            if mask_info.file_size > 24 * 1024**2:
                raise ValueError("마스크 파일 크기 제한을 초과했습니다.")
            with Image.open(io.BytesIO(archive.read(mask_info))) as image:
                if image.format != "PNG" or image.mode not in {"L", "P"}:
                    raise ValueError("마스크는 원본 8비트 인덱스 PNG여야 합니다.")
                if image.width * image.height > 20_000_000:
                    raise ValueError("최대 마스크 해상도를 초과했습니다.")
                if "width" in row and image.size != (row["width"], row["height"]):
                    raise ValueError("COCO 이미지 메타데이터와 마스크 크기가 다릅니다.")
                width, height = image.size
                raw = np.array(image)
            present_ids = np.flatnonzero(np.bincount(raw.ravel(), minlength=256))
            if np.any((present_ids > SURFACE_MAX_LABEL[row["source"]]) & (present_ids != 255)):
                raise ValueError("마스크의 원본 픽셀 ID 범위가 다릅니다.")
            classes = frozenset(int(class_id) for class_id in SURFACE_LUTS[row["source"]][present_ids]
                                if class_id != 255)
            if not classes:
                raise ValueError("무시 픽셀만 있는 마스크입니다.")
        except (OSError, ValueError):
            rejected += 1
            continue
        candidates.append(({**row, "width": width, "height": height}, classes))
    return candidates, rejected


def _surface_sample(candidates, limit):
    if len(candidates) == limit:
        return candidates
    surface_ids = range(1, len(SURFACE_CLASS_NAMES))
    pools = {
        label: deque(item for item in candidates if label in item[1])
        for label in surface_ids
    }
    background = [item for item in candidates if item[1] == {0}]
    # A small background reserve keeps some scenes without the four target surfaces.
    background_reserve = min(len(background), limit // 20)
    selected = []
    seen = set()
    ordered_labels = sorted(surface_ids, key=lambda label: len(pools[label]))
    while len(selected) < limit - background_reserve and any(pools.values()):
        for label in ordered_labels:
            pending = pools[label]
            while pending and pending[0][0]["id"] in seen:
                pending.popleft()
            if pending and len(selected) < limit - background_reserve:
                row, classes = pending.popleft()
                seen.add(row["id"])
                selected.append((row, classes))
    remaining = (item for item in background if item[0]["id"] not in seen)
    selected.extend(next(remaining) for _ in range(limit - len(selected)))
    return selected


def plan_semantic(ade_zip, stuff_zip, coco_info, detection_records, train_count, val_count, names, seed):
    if tuple(names) != SURFACE_CLASS_NAMES:
        raise ValueError("표면 분할의 클래스와 순서를 확인하세요.")
    if min(train_count, val_count) < 1:
        raise ValueError("표면 분할의 학습·검증 장수는 양수여야 합니다.")
    excluded = {record["id"] for record in detection_records if record["source"] == "coco"}
    ade_zip, stuff_zip = Path(ade_zip), Path(stuff_zip)
    plan, splits = [], {}
    with ZipFile(ade_zip) as ade, ZipFile(stuff_zip) as stuff:
        ade_rows, coco_rows = _surface_zip_indexes(ade, stuff, coco_info, excluded)
        for offset, (split, count) in enumerate((("train", train_count), ("val", val_count))):
            if len(ade_rows[split]) + len(coco_rows[split]) < count:
                raise ValueError(f"표면 분할 {split} 원본 쌍이 부족합니다. 요청 {count:,}장")
            ade_pairs, ade_rejected = _surface_candidates(ade, ade_rows[split], seed + 2 * offset)
            coco_pairs, coco_rejected = _surface_candidates(stuff, coco_rows[split], seed + 2 * offset + 1)
            if len(ade_pairs) + len(coco_pairs) < count:
                raise ValueError(
                    f"표면 분할 {split}에 유효한 쌍이 부족합니다. "
                    f"요청 {count:,}장, 유효 {len(ade_pairs) + len(coco_pairs):,}장"
                )
            ade_fraction = 20_210 / 50_000 if split == "train" else 0.50
            ade_target = max(1, round(ade_fraction * count))
            ade_count = min(len(ade_pairs), max(ade_target, count - len(coco_pairs)))
            selection = _surface_sample(ade_pairs, ade_count) + _surface_sample(coco_pairs, count - ade_count)
            class_counts = Counter(class_id for _, classes in selection for class_id in classes)
            absent = [name for class_id, name in enumerate(names) if not class_counts[class_id]]
            if absent:
                raise ValueError(f"표면 분할 {split}에서 빠진 클래스가 있습니다. {absent}")
            splits[split] = {
                "image_count": len(selection),
                "sources": {"ade20k": ade_count, "coco_stuff": count - ade_count},
                "class_images": {name: class_counts[index] for index, name in enumerate(names)},
                "invalid_masks": {"ade20k": ade_rejected, "coco_stuff": coco_rejected},
            }
            print(f"표면 분할 {split} 선택 {len(selection):,}장. {splits[split]['sources']}", flush=True)
            plan.extend(row for row, _ in sorted(selection, key=lambda item: (item[0]["source"], item[0]["id"])))
    keys = [(row["source"], row["id"]) for row in plan]
    if len(set(keys)) != train_count + val_count:
        raise ValueError("표면 학습·검증의 이미지 ID가 겹칩니다.")
    report = {
        "source": "ADEChallengeData2016 + COCO-Stuff 2017",
        "source_files": {
            "ade20k": {"sha256": file_sha256(ade_zip), "file": ade_zip.name},
            "coco_stuff": {"sha256": file_sha256(stuff_zip), "file": stuff_zip.name},
        },
        "classes": list(names),
        "seed": seed,
        "excluded_detection_coco_ids": len(excluded),
        "splits": splits,
    }
    return plan, report

print("④ 의미 분할 표본 선별 함수 등록 완료 · 실제 데이터 처리는 ⑥에서 시작합니다.", flush=True)

# %% [notebook cell 12]
def prepare_scene_dataset(task, records, source_report, names, cache_root, work, shard_size, get_files,
                          *, build_missing=True):
    """Build resumable Drive shards and a validated local Ultralytics dataset."""
    import hashlib
    import itertools
    import json
    import re
    import shutil
    import tempfile
    import zlib
    from collections import Counter
    from pathlib import Path
    from zipfile import BadZipFile, ZIP_STORED, ZipFile

    import yaml

    if task not in {"detect", "semantic"} or not isinstance(shard_size, int) or shard_size < 1:
        raise ValueError("학습 종류와 샤드 크기를 확인하세요.")
    if not names or len(set(names)) != len(names):
        raise ValueError("클래스 이름은 비어 있거나 중복될 수 없습니다.")
    label_folder, label_suffix = ("labels", "txt") if task == "detect" else ("masks", "png")

    def member_paths(row):
        stem = f"{row['source']}_{row['id']}"
        split = row["split"]
        if split not in {"train", "val"} or not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", stem):
            raise ValueError("계획의 분할 또는 파일 ID가 잘못됐습니다.")
        return f"images/{split}/{stem}.jpg", f"{label_folder}/{split}/{stem}.{label_suffix}"

    def canonical(value):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)

    identifier = hashlib.sha256(canonical(["scene-shards-v1", task, list(names), shard_size, source_report]).encode())
    groups = {"train": [], "val": []}
    seen = set()
    expected = set()
    for row in records:
        members = member_paths(row)
        key = Path(members[0]).stem
        if key in seen:
            raise ValueError(f"학습 계획에 중복 이미지가 있습니다. {key}")
        seen.add(key)
        expected.update(members)
        groups[row["split"]].append((row, members))
        identifier.update(b"\n")
        identifier.update(canonical(row).encode())
    if not all(groups.values()):
        raise ValueError("학습과 검증에 각각 한 장 이상이 필요합니다.")

    plan_sha = identifier.hexdigest()
    cache = Path(cache_root).resolve() / task / plan_sha
    work = Path(work).resolve()
    output = work / f"{task}_{plan_sha[:16]}"
    dataset_yaml = output / "data.yaml"
    report_path = output / "dataset_report.json"
    yaml_data = {"path": output.as_posix(), "train": "images/train", "val": "images/val", "names": list(names)}
    if task == "semantic":
        yaml_data["masks_dir"] = label_folder
    yaml_text = yaml.safe_dump(yaml_data, allow_unicode=True, sort_keys=False)
    report = {
        "version": 1, "task": task, "plan_sha256": plan_sha, "names": list(names),
        "shard_size": shard_size, "splits": {split: len(rows) for split, rows in groups.items()},
        "source_counts": {split: dict(Counter(row["source"] for row, _ in rows)) for split, rows in groups.items()},
        "sources": source_report,
    }
    report_text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"

    if output.exists():
        try:
            sizes = json.loads((output / "member_sizes.json").read_text(encoding="utf-8"))
            if (
                expected != sizes.keys()
                or dataset_yaml.read_text(encoding="utf-8") != yaml_text
                or report_path.read_text(encoding="utf-8") != report_text
            ):
                raise ValueError("저장된 목록이 계획과 다릅니다.")
            for folder in ("images", label_folder):
                for split in groups:
                    directory = output / folder / split
                    found = {}
                    for path in directory.iterdir():
                        if not path.is_file() or path.is_symlink():
                            raise ValueError(f"예상하지 않은 파일 형식입니다. {path}")
                        found[path.relative_to(output).as_posix()] = path.stat().st_size
                    planned = {p: n for p, n in sizes.items() if p.startswith(f"{folder}/{split}/")}
                    if found != planned:
                        raise ValueError(f"저장된 이미지·라벨 목록 또는 크기가 다릅니다. {folder}/{split}")
        except (OSError, ValueError, TypeError) as exc:
            raise RuntimeError(f"로컬 데이터셋을 재사용할 수 없습니다. 새 WORK 경로를 지정하세요. {output}") from exc
        print(f"로컬 데이터셋 재사용 · train {len(groups['train']):,} · val {len(groups['val']):,}", flush=True)
        return dataset_yaml, report_path

    if not build_missing:
        missing = [
            f"{split}-{number:05d}.zip"
            for split, rows in groups.items()
            for number in range(1, (len(rows) + shard_size - 1) // shard_size + 1)
            if not (cache / f"{split}-{number:05d}.zip").is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Drive 샤드 {len(missing)}개가 부족합니다. CPU에서 ACTION='prepare'를 실행하세요.")

    cache.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    print(f"Drive 완료 샤드 경로 · {cache}", flush=True)
    print(f"준비할 이미지 · train {len(groups['train']):,} · val {len(groups['val']):,}", flush=True)

    def extract(zip_path, staging, names_in_shard):
        with ZipFile(zip_path) as archive:
            members = archive.infolist()
            if [info.filename for info in members] != names_in_shard or any(info.flag_bits & 1 for info in members):
                raise BadZipFile("예상한 이미지·라벨과 샤드의 구성원이 다릅니다.")
            required = sum(info.file_size for info in members)
            if shutil.disk_usage(staging).free < required:
                raise OSError(f"Colab 로컬 디스크가 부족합니다. 현재 샤드에 {required / (1024**3):.2f} GiB가 필요합니다.")
            sizes = {}
            for info in members:
                # 읽는 동안 ZIP CRC를 확인하고, 계획과 일치한 경로만 쓴다.
                with archive.open(info) as source, (staging / info.filename).open("wb") as destination:
                    shutil.copyfileobj(source, destination, 1024**2)
                sizes[info.filename] = info.file_size
            return sizes

    with tempfile.TemporaryDirectory(prefix=f"{task}_prepare_", dir=work) as temp:
        temp = Path(temp)
        staging = temp / "dataset"
        for directory in ("images", label_folder):
            for split in groups:
                (staging / directory / split).mkdir(parents=True)
        local_zip = temp / "shard.zip"
        sizes = {}
        for split, group in groups.items():
            count = (len(group) + shard_size - 1) // shard_size
            for number, start in enumerate(range(0, len(group), shard_size), 1):
                block = group[start:start + shard_size]
                names_in_shard = list(itertools.chain.from_iterable(members for _, members in block))
                drive_zip = cache / f"{split}-{number:05d}.zip"
                if drive_zip.is_file():
                    if shutil.disk_usage(temp).free < drive_zip.stat().st_size:
                        raise OSError(f"Colab 로컬 디스크에 샤드를 복사할 공간이 부족합니다. {drive_zip.name}")
                    shutil.copyfile(drive_zip, local_zip)
                    try:
                        sizes.update(extract(local_zip, staging, names_in_shard))
                    except (BadZipFile, zlib.error, EOFError, NotImplementedError):
                        print(f"손상된 Drive 샤드를 원본에서 다시 만듭니다. {drive_zip.name}", flush=True)
                    else:
                        print(f"{split} {number}/{count} · Drive 샤드 재사용", flush=True)
                        continue

                with ZipFile(local_zip, "w", compression=ZIP_STORED) as archive:
                    for row, (image_path, label_path) in block:
                        image, label = get_files(row)
                        archive.writestr(image_path, image)
                        archive.writestr(label_path, label)
                sizes.update(extract(local_zip, staging, names_in_shard))
                # 임시 이름으로 전송하므로 중단 시 완성 이름의 ZIP은 보존된다.
                with tempfile.NamedTemporaryFile(prefix=f".{drive_zip.stem}_", suffix=".part", dir=cache, delete=False) as file:
                    temporary = Path(file.name)
                    try:
                        with local_zip.open("rb") as source:
                            shutil.copyfileobj(source, file, 8 * 1024**2)
                        file.close()
                        temporary.replace(drive_zip)
                    finally:
                        file.close()
                        temporary.unlink(missing_ok=True)
                print(f"{split} {number}/{count} · Drive 저장 완료 ({min(start + shard_size, len(group)):,}/{len(group):,}장)", flush=True)
        if expected != sizes.keys():
            raise RuntimeError("로컬 데이터셋에 계획한 전체 이미지·라벨이 준비되지 않았습니다.")
        (staging / dataset_yaml.name).write_text(yaml_text, encoding="utf-8")
        (staging / report_path.name).write_text(report_text, encoding="utf-8")
        (staging / "member_sizes.json").write_text(canonical(sizes) + "\n", encoding="utf-8")
        staging.rename(output)

    return dataset_yaml, report_path

print("⑤ Drive 묶음 처리 함수 등록 완료 · 실제 데이터 처리는 ⑥에서 시작합니다.", flush=True)

# %% [notebook cell 14]
SCENE_DATA_READY = None
if globals().get("SCENE_SETUP_READY") != (globals().get("TASK"), globals().get("ACTION")):
    raise RuntimeError("① 설정과 ② Drive·원본 ZIP 확인을 완료한 뒤 ⑥을 다시 실행하세요.")

from collections import Counter
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import io

import numpy as np
from PIL import Image

def member_signature(archive, name, limit):
    info = archive.getinfo(name)
    if info.is_dir() or not 0 < info.file_size <= limit:
        raise ValueError(f"ZIP 항목의 파일 크기를 확인하세요. {name}")
    return [info.file_size, info.CRC]


def image_archive(record):
    return "ade20k" if record["source"] == "ade20k" else f"coco_{record['split']}"


def load_scene_plan(path, spec):
    plan = json.loads(path.read_text(encoding="utf-8"))
    if plan["settings"] != spec or structure_sha(plan["payload"]) != plan["sha256"]:
        raise ValueError(f"Drive 데이터 계획의 해시를 확인하세요. {path}")
    return plan["payload"]


with ExitStack() as resources:
    archives, local_paths = {}, {}

    def local_source(key):
        if key in local_paths:
            return local_paths[key]
        source = require_source_file(key)
        should_copy = key not in {"coco_train", "coco_val"} or COPY_COCO_IMAGES_LOCAL
        if not should_copy:
            return source
        required = source.stat().st_size
        if shutil.disk_usage(WORK).free < required + 2 * 1024**3:
            raise OSError(f"Colab 로컬 공간이 부족합니다. {source.name} 원본 복사에 {required / 1024**3:.1f} GiB가 필요합니다.")
        scratch = Path(resources.enter_context(TemporaryDirectory(prefix=f"{key}_", dir=WORK)))
        local = scratch / source.name
        print(f"원본 ZIP 로컬 복사 · {source.name} · {required / 1024**3:.1f} GiB", flush=True)
        shutil.copyfile(source, local)
        if local.stat().st_size != required:
            raise OSError(f"복사한 ZIP 크기를 확인하세요. {source}")
        local_paths[key] = local
        return local

    def get_archive(key, *, local):
        identity = (key, local)
        if identity not in archives:
            if local:
                path = local_source(key)
            else:
                path = local_paths[key] if key in local_paths else require_source_file(key)
            archives[identity] = resources.enter_context(ZipFile(path))
        return archives[identity]

    if plan_path.is_file():
        saved = load_scene_plan(plan_path, plan_spec)
        records, source_report = saved["records"], saved["sources"]
        print(f"Drive 데이터 계획 재사용 · {plan_path.name}", flush=True)
    else:
        if ACTION != "prepare":
            raise FileNotFoundError("CPU 런타임에서 ACTION='prepare'로 데이터 준비를 먼저 완료하세요.")
        print("COCO 공식 분할에서 검출 표본을 확정합니다.", flush=True)
        detection_records, detection_report, coco_info = plan_detection(
            local_source("coco_annotations"), DETECT_TRAIN_IMAGES, DETECT_VAL_IMAGES, DETECT_NAMES, SEED,
        )
        used_detection = {row["id"] for row in detection_records}
        if DETECT_ENABLED:
            records, source_report = detection_records, detection_report
        else:
            print("검출에 배정한 COCO ID를 제외하고 표면 분할 표본을 확정합니다.", flush=True)
            records, source_report = plan_semantic(
                local_source("ade20k"), local_source("coco_stuff"), coco_info, detection_records,
                SEMANTIC_TRAIN_IMAGES, SEMANTIC_VAL_IMAGES, SEMANTIC_NAMES, SEED,
            )
            if any(row["source"] == "coco_stuff" and row["id"] in used_detection for row in records):
                raise ValueError("검출과 표면 분할의 COCO 이미지 ID가 겹칩니다.")
        del coco_info
        source_report["coco_reservation"] = {
            "annotation_sha256": detection_report["annotation_sha256"],
            "detection_ids_sha256": structure_sha(sorted(used_detection)),
        }
        other_spec = {**plan_spec, "task": "semantic" if DETECT_ENABLED else "detect"}
        other_path = scene_plan_path(other_spec)
        if other_path.is_file():
            other_report = load_scene_plan(other_path, other_spec)["sources"]
            if other_report["coco_reservation"] != source_report["coco_reservation"]:
                raise ValueError("두 작업의 COCO 원본 또는 예약 ID가 다릅니다. 원본을 복원하거나 새 DATASET_TAG를 쓰세요.")
        # ZIP의 선택 항목만 고정해, 전체 COCO 이미지 ZIP을 매번 해시하지 않고도 원본 교체를 감지한다.
        for record in records:
            record["image_sig"] = member_signature(
                get_archive(image_archive(record), local=False), record["image"], 64 * 1024**2,
            )
            if not DETECT_ENABLED:
                record["mask_sig"] = member_signature(
                    get_archive(record["source"], local=False), record["mask"], 24 * 1024**2,
                )
        source_report["plan_settings"] = plan_spec
        payload = {"records": records, "sources": source_report}
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(plan_path, {"settings": plan_spec, "sha256": structure_sha(payload), "payload": payload})
        print(f"Drive에 데이터 계획 저장 · {plan_path.name}", flush=True)

    if Counter(record["split"] for record in records) != target_counts:
        raise ValueError(f"데이터 계획 장수가 설정값과 다릅니다. {target_counts}")

    def read_verified_member(record, field, key, limit):
        archive = get_archive(key, local=True)
        name = record[field]
        if member_signature(archive, name, limit) != record[field + "_sig"]:
            raise ValueError(f"계획을 생성한 ZIP과 파일이 다릅니다. {key}/{name}")
        return archive.read(name)  # ZIP CRC는 읽는 시점에도 검사한다.

    def get_files(record):
        if ACTION != "prepare":
            raise RuntimeError("완료된 Drive 묶음이 없습니다. CPU에서 ACTION='prepare'로 먼저 준비하세요.")
        jpg = read_verified_member(record, "image", image_archive(record), 64 * 1024**2)
        with Image.open(io.BytesIO(jpg)) as image:
            size = image.size
            if image.format not in {"JPEG", "PNG"} or size[0] * size[1] > 50_000_000:
                raise ValueError(f"지원 범위를 벗어난 이미지 · {image.format} {size} · {record['image']}")
            if record.get("width") is not None and size != (record["width"], record["height"]):
                raise ValueError(f"주석과 이미지 크기가 다릅니다. {record['image']}")
            image.load()
            if image.format == "PNG":  # COCO에는 .jpg 이름을 가진 PNG 원본도 있다.
                encoded = io.BytesIO()
                image.convert("RGB").save(encoded, format="JPEG", quality=95)
                jpg = encoded.getvalue()
                print(f"원본 PNG를 JPEG로 변환 · {record['image']} · {size[0]}×{size[1]}", flush=True)
        if DETECT_ENABLED:
            return jpg, record["label"].encode("utf-8")
        png = read_verified_member(record, "mask", record["source"], 24 * 1024**2)
        with Image.open(io.BytesIO(png)) as mask:
            if mask.format != "PNG" or mask.mode not in {"L", "P"} or mask.size != size:
                raise ValueError(f"인덱스 PNG의 형식 또는 이미지 크기를 확인하세요. {record['mask']}")
            converted = remap_surface_mask(np.array(mask), record["source"])
        result = io.BytesIO()
        Image.fromarray(converted).save(result, format="PNG")
        return jpg, result.getvalue()

    data_yaml, report_path = prepare_scene_dataset(
        TASK, records, source_report, class_names, CACHE_ROOT / "shards", WORK, SHARD_IMAGES, get_files,
        build_missing=ACTION == "prepare",
    )

print(f"{TASK} · 학습 {target_counts['train']:,}장 · 검증 {target_counts['val']:,}장", flush=True)
for split, stats in source_report["splits"].items():
    print(f"{split} 클래스별 포함 이미지 · {stats['class_images']}", flush=True)

SCENE_DATA_READY = (TASK, ACTION)
print("⑥ 데이터 준비·복원 완료 · GPU 가중치 학습은 ⑧의 train 또는 resume에서 시작합니다.", flush=True)

# %% [notebook cell 16]
if globals().get("SCENE_DATA_READY") != (globals().get("TASK"), globals().get("ACTION")):
    raise RuntimeError("현재 설정으로 ⑥ 데이터 준비·복원을 먼저 완료하세요.")

def first_split_image(data_yaml, split):
    spec = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    listed = Path(spec["path"]) / spec[split]
    if listed.is_dir():
        return next(iter(sorted(listed.glob("*.jpg"))))
    return listed.parent / next(line for line in listed.read_text(encoding="utf-8").splitlines() if line)


if SHOW_LABEL_PREVIEW and ACTION == "prepare":
    import numpy as np
    from IPython.display import display
    from PIL import Image, ImageDraw

    for split in ("train", "val"):
        image_path = first_split_image(data_yaml, split)
        with Image.open(image_path) as original:
            image = original.convert("RGB")
        sidecar = image_path.parents[2] / ("labels" if DETECT_ENABLED else "masks") / split
        if DETECT_ENABLED:
            draw = ImageDraw.Draw(image)
            for row in (sidecar / image_path.with_suffix(".txt").name).read_text(encoding="utf-8").splitlines():
                label, cx, cy, width, height = map(float, row.split())
                x1, y1 = (cx - width / 2) * image.width, (cy - height / 2) * image.height
                x2, y2 = (cx + width / 2) * image.width, (cy + height / 2) * image.height
                draw.rectangle((x1, y1, x2, y2), outline="yellow", width=2)
                draw.text((x1, y1), class_names[int(label)], fill="yellow", stroke_width=1, stroke_fill="black")
        else:
            with Image.open(sidecar / image_path.with_suffix(".png").name) as source:
                mask = np.asarray(source)
            colors = np.array([(255, 115, 78), (213, 190, 112), (94, 153, 255), (51, 242, 171)], dtype=np.uint8)
            overlay = np.array(image)
            for label, color in enumerate(colors, 1):
                overlay[mask == label] = color
            image = Image.blend(image, Image.fromarray(overlay), 0.45)
            print("벽 주황 · 바닥 베이지 · 도로 파랑 · 보도 초록")
        image.thumbnail((640, 480))
        print(split, image_path.name)
        display(image)

# %% [notebook cell 18]
if globals().get("SCENE_DATA_READY") != (globals().get("TASK"), globals().get("ACTION")):
    raise RuntimeError("현재 설정으로 ⑥ 데이터 준비·복원을 먼저 완료하세요.")

report_hash = file_sha256(report_path)
run_dir = ROOT / "runs" / NOTEBOOK_REVISION / f"{TASK}_{RUN_ID}"
best = run_dir / "weights/best.pt"
last = run_dir / "weights/last.pt"
run_config = run_dir / "experiment.json"

identity = {
    "revision": NOTEBOOK_REVISION,
    "git_base": REPO_BASE,
    "task": TASK,
    "ultralytics": ULTRALYTICS_VERSION,
    "dataset_report_sha256": report_hash,
    "split_image_counts": target_counts,
    "class_names": list(class_names),
    "seed": SEED,
    "epochs": EPOCHS,
    "imgsz": IMGSZ,
    "batch": BATCH,
    "cache": False,
    "model_license": "Ultralytics AGPL-3.0",
}

def confirm_training_counts(trainer):
    counts = {"train": len(trainer.train_loader.dataset), "val": len(trainer.test_loader.dataset)}
    if counts != target_counts:
        raise RuntimeError(f"Ultralytics가 읽은 장수가 계획과 다릅니다. 계획 {target_counts}, 확인 {counts}")
    print(f"학습기 입력 확인 · 학습 {counts['train']:,}장 · 검증 {counts['val']:,}장", flush=True)


if ACTION == "prepare":
    print("⑧ 학습 미실행 · 준비 모드입니다. GPU에서 ACTION='train'을 선택하고 ①부터 실행하세요.")
elif ACTION == "train":
    if run_dir.exists():
        raise FileExistsError(f"새 RUN_ID를 사용하거나 resume/evaluate를 선택하세요. {run_dir}")
    base = Path(YLL_LAST if DETECT_ENABLED else SEMANTIC_BASE)
    if DETECT_ENABLED:
        if not base.is_file() or file_sha256(base) != EXPECTED_LAST_SHA256.lower():
            raise ValueError(f"Epoch 100 last.pt의 위치와 SHA-256을 확인하세요. {base}")
    model = YOLO(str(base), task=TASK)
    run_dir.mkdir(parents=True, exist_ok=False)
    save_json(run_config, {
        "identity": identity,
        "base_weights": base.name,
        "base_sha256": file_sha256(base),
        "torch": str(torch.__version__),
        "train_device": torch.cuda.get_device_name(DEVICE),
        "preprocess": f"RGB, Ultralytics letterbox, train imgsz {IMGSZ}",
        "augmentation": "Ultralytics defaults (see args.yaml)",
    })
    shutil.copyfile(report_path, run_dir / "data_manifest.json")
    print(f"⑧ 학습 시작 · {TASK} · 최대 {EPOCHS} Epoch", flush=True)
    model.add_callback("on_train_start", confirm_training_counts)
    model.train(data=str(data_yaml), project=str(run_dir.parent), name=run_dir.name,
                exist_ok=True, epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, workers=WORKERS,
                device=DEVICE, seed=SEED, deterministic=True, cache=False, save_period=5)
    print(f"학습 종료 · {run_dir}")
else:
    if not run_config.is_file() or json.loads(run_config.read_text(encoding="utf-8"))["identity"] != identity:
        raise ValueError("데이터·클래스·학습 설정이 해당 실행과 다릅니다. 처음과 같은 설정을 사용하세요.")
    if ACTION == "resume":
        if not last.is_file():
            raise FileNotFoundError(f"처음 완료한 epoch의 체크포인트가 없습니다. {last}")
        model = YOLO(str(last), task=TASK)
        checkpoint = model.ckpt or {}
        if checkpoint.get("epoch", -1) < 0 or checkpoint.get("optimizer") is None:
            raise ValueError("완료된 체크포인트입니다. evaluate 또는 새 RUN_ID를 사용하세요.")
        print(f"⑧ 학습 재개 · {TASK} · {last.name}", flush=True)
        model.add_callback("on_train_start", confirm_training_counts)
        model.train(resume=True, data=str(data_yaml), device=DEVICE, workers=WORKERS)
        print(f"재개 학습 종료 · {run_dir}")
    else:
        print("⑧ 학습 미실행 · ⑨에서 저장된 모델을 평가합니다.")

# %% [notebook cell 20]
if globals().get("SCENE_DATA_READY") != (globals().get("TASK"), globals().get("ACTION")):
    raise RuntimeError("현재 설정으로 ⑥ 데이터 준비·복원을 먼저 완료하세요.")

def evaluate_sizes(model, data_yaml, sizes, device, names):
    reports = {}
    for size in sizes:
        metrics = model.val(data=str(data_yaml), split="val", imgsz=size, rect=False,
                            batch=BATCH, workers=WORKERS, device=device, plots=False,
                            project=str(WORK / "evaluation"), name=f"{TASK}_{size}", exist_ok=True)
        rows = metrics.summary(decimals=6)
        reports[str(size)] = {
            "overall": {key: float(value) for key, value in metrics.results_dict.items()},
            "per_class": rows,
            "classes_without_support": [name for name in names if name not in {
                row["Class"] for row in rows if row["Images"] > 0
            }],
        }
        if TASK == "semantic":
            reports[str(size)]["pixel_confusion_rows_true_cols_predicted"] = metrics.matrix.cpu().tolist()
    return reports


if ACTION == "prepare":
    print("가중치 검증·변환은 train, resume 또는 evaluate에서 실행합니다.")
else:
    if not best.is_file():
        raise FileNotFoundError(f"검증할 best.pt가 없습니다. {best}")
    trained = YOLO(str(best), task=TASK)
    if tuple(trained.names.values()) != tuple(class_names):
        raise ValueError("가중치의 클래스 순서가 설정과 다릅니다.")
    sizes = sorted({IMGSZ, EDGE_IMGSZ}, reverse=True)
    evaluation = evaluate_sizes(trained, data_yaml, sizes, DEVICE, class_names)
    payload = {
        "best_sha256": file_sha256(best),
        "device": str(DEVICE),
        "split": "public_val",
        "rect": False,
        "preview_conf": DETECT_CONF if DETECT_ENABLED else None,
        "pytorch": evaluation,
    }
    save_json(run_dir / "evaluation.json", payload)
    for size, report in evaluation.items():
        print(size, report["overall"], "지원 표본 미확인:", report["classes_without_support"])

    if EXPORT_NCNN:
        # 변환 도중 중단돼도 Drive의 이전 산출물을 건드리지 않도록 별도 로컬 폴더를 쓴다.
        from tempfile import TemporaryDirectory

        stem = f"{TASK}_best_{EDGE_IMGSZ}"
        export_root = run_dir / "exports" / f"{stem}_{payload['best_sha256'][:12]}"
        model_folder = f"{stem}_ncnn_model"
        destination = export_root / model_folder
        manifest = {
            "task": TASK,
            "input_px": EDGE_IMGSZ,
            "input_shape": [1, 3, EDGE_IMGSZ, EDGE_IMGSZ],
            "precision": "FP32",
            "class_names": list(class_names),
            "ultralytics": ULTRALYTICS_VERSION,
            "source_sha256": payload["best_sha256"],
        }
        reuse = export_root.exists()
        with TemporaryDirectory(prefix="ncnn_", dir=WORK) as temp:
            if reuse:
                prior = json.loads((export_root / "export_manifest.json").read_text(encoding="utf-8"))
                if any(prior.get(key) != value for key, value in manifest.items()):
                    raise ValueError(f"기존 NCNN 설정이 다릅니다. {export_root}")
                exported = destination
            else:
                staged = Path(temp) / f"{stem}.pt"
                shutil.copyfile(best, staged)
                exported = Path(YOLO(str(staged), task=TASK).export(
                    format="ncnn", imgsz=EDGE_IMGSZ, batch=1, device="cpu",
                ))
            hashes = {path.name: file_sha256(path) for path in sorted(exported.iterdir()) if path.is_file()}
            required = {"metadata.yaml", "model.ncnn.param", "model.ncnn.bin", "model_ncnn.py"}
            if not required.issubset(hashes) or (reuse and prior["files"] != hashes):
                raise ValueError(f"NCNN 필수 파일 또는 해시를 확인하세요. {exported}")
            edge = YOLO(str(exported), task=TASK)
            sample = first_split_image(data_yaml, "val")
            prediction = edge.predict(str(sample), imgsz=EDGE_IMGSZ, device="cpu", rect=False,
                                      conf=DETECT_CONF, verbose=False)[0]
            output = prediction.boxes if DETECT_ENABLED else prediction.semantic_mask
            if output is None or tuple(prediction.names.values()) != tuple(class_names):
                raise RuntimeError("320px NCNN의 출력 종류 또는 클래스 확인에 실패했습니다.")
            if not reuse:
                export_root.parent.mkdir(parents=True, exist_ok=True)
                # 가중치와 매니페스트가 모두 준비된 폴더만 공개한다.
                with TemporaryDirectory(prefix=".copy_", dir=export_root.parent) as copy_root:
                    pending = Path(copy_root) / export_root.name
                    shutil.copytree(exported, pending / model_folder)
                    save_json(pending / "export_manifest.json", {
                        **manifest, "files": hashes,
                        "cpu_smoke_output": "boxes" if DETECT_ENABLED else "semantic_mask",
                    })
                    pending.rename(export_root)
            print(f"{EDGE_IMGSZ}px NCNN · {destination}")

    if PREVIEW_IMAGE is not None:
        from IPython.display import display
        from PIL import Image

        preview = trained.predict(str(PREVIEW_IMAGE), imgsz=EDGE_IMGSZ, device=DEVICE,
                                  rect=False, conf=DETECT_CONF, verbose=False)[0]
        display(Image.fromarray(preview.plot()[..., ::-1]))
