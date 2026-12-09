"""Python export of notebooks/YLL_colab_yolo26n_140k_finetune.ipynb. Run the notebook in Colab."""

# %% [notebook cell 3]
from pathlib import Path
from google.colab import drive

DRIVE_ROOT = Path("/content/drive/MyDrive/YLL")
BASE_WEIGHTS = DRIVE_ROOT / "runs/yolo26n_oi_obstacles_v1/weights/best.pt"
BASE_SHA256 = "304d4f3a824702a398f703d65f02e50853c1ceb46295aa3d46ca3ac2109f2a07"
DATASET_ZIP = DRIVE_ROOT / "datasets/yll_140k.zip"
RUN_NAME = "yolo26n_oi_obstacles_140k_ft_v1"
TOTAL_IMAGES = 140_000
EPOCHS = 100
PAUSE_AFTER_EPOCH = None  # 이동 전 체크포인트가 필요하면 이번 세션의 마지막 epoch 번호
DATASET_DIR = Path("/content/datasets/yll_140k_finetune")
ULTRALYTICS_VERSION = "8.4.219"
TRAIN_ARGS = dict(epochs=EPOCHS, imgsz=640, batch=-1, workers=8, seed=42, deterministic=True,
                  device=0, amp=True, cache=False, fraction=1.0, close_mosaic=10,
                  val=True, save=True, save_period=5, plots=True, patience=30)

drive.mount("/content/drive")

# %% [notebook cell 5]
import csv
import hashlib
import json
import pickle
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

import torch
import yaml

def sha256_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

if not torch.cuda.is_available():
    raise RuntimeError("Colab 런타임을 GPU로 변경한 뒤 ①부터 실행하세요.")
if not re.fullmatch(r"[A-Za-z0-9_-]+", RUN_NAME):
    raise ValueError("RUN_NAME에는 영문자, 숫자, 밑줄, 하이픈만 사용할 수 있습니다.")
if not BASE_WEIGHTS.is_file() or sha256_file(BASE_WEIGHTS) != BASE_SHA256:
    raise ValueError(f"원본 가중치 파일의 위치 또는 SHA-256을 확인하세요. {BASE_WEIGHTS}")
DATASET_ZIP = Path(DATASET_ZIP).resolve()
if not DATASET_ZIP.is_file():
    raise FileNotFoundError(f"①에 Drive에 저장한 YOLO 데이터 ZIP을 지정하세요. {DATASET_ZIP}")

zip_stat = DATASET_ZIP.stat()
archive_id = {"path": str(DATASET_ZIP), "size": zip_stat.st_size, "mtime_ns": zip_stat.st_mtime_ns}
run_dir = DRIVE_ROOT / "runs" / RUN_NAME
identity_file = run_dir / "yll_run_identity.json"
if run_dir.exists() and not identity_file.is_file():
    raise ValueError(f"식별 기록이 없는 실행 폴더입니다. 새 RUN_NAME을 사용하세요. {run_dir}")
previous = json.loads(identity_file.read_text(encoding="utf-8")) if identity_file.is_file() else None

stamp_path = DATASET_DIR / ".yll_archive.json"
if DATASET_DIR.exists():
    if not stamp_path.is_file():
        raise ValueError(f"관리 기록이 없는 데이터 폴더입니다. ①의 DATASET_DIR을 바꾸세요. {DATASET_DIR}")
    stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    if stamp["archive"] != archive_id:
        raise ValueError("기존 Colab 데이터 폴더와 ZIP이 다릅니다. 원래 ZIP 또는 새 데이터 폴더를 사용하세요.")
    dataset_sha = stamp["sha256"]
else:
    DATASET_DIR.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(DATASET_ZIP) as archive:
        members = archive.infolist()
        if any(PurePosixPath(entry.filename).is_absolute() or ".." in PurePosixPath(entry.filename).parts
               or "\\" in entry.filename for entry in members):
            raise ValueError("ZIP에 데이터 폴더 밖을 가리키는 경로가 있습니다.")
        required = zip_stat.st_size + sum(entry.file_size for entry in members)
    if shutil.disk_usage(DATASET_DIR.parent).free < required:
        raise RuntimeError("Colab 디스크에 ZIP과 압축 해제본을 함께 저장할 공간이 부족합니다.")
    with tempfile.TemporaryDirectory(dir=DATASET_DIR.parent) as temp:
        local_zip = Path(temp) / "dataset.zip"
        shutil.copyfile(DATASET_ZIP, local_zip)
        dataset_sha = sha256_file(local_zip)
        if previous and dataset_sha != previous["dataset_zip_sha256"]:
            raise ValueError("이전 학습과 ZIP 해시가 다릅니다. 원본 ZIP을 복원하세요.")
        unpacked = Path(temp) / "unpacked"
        with ZipFile(local_zip) as archive:
            archive.extractall(unpacked)
        descriptors = list(unpacked.glob("data.yaml")) + list(unpacked.glob("*/data.yaml"))
        if len(descriptors) != 1 or (descriptors[0].parent / stamp_path.name).exists():
            raise ValueError("ZIP의 최상위 또는 바로 아래에 원본 data.yaml 하나가 있어야 합니다.")
        stamp = {"archive": archive_id, "sha256": dataset_sha}
        (descriptors[0].parent / stamp_path.name).write_text(json.dumps(stamp), encoding="utf-8")
        descriptors[0].parent.rename(DATASET_DIR)

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                f"ultralytics=={ULTRALYTICS_VERSION}"], check=True)
import ultralytics
from ultralytics import YOLO
from ultralytics.data.utils import IMG_FORMATS

if ultralytics.__version__ != ULTRALYTICS_VERSION:
    raise RuntimeError("Ultralytics 버전이 다릅니다. 런타임을 재시작하고 ①부터 실행하세요.")
names = yaml.safe_load((DATASET_DIR / "data.yaml").read_text(encoding="utf-8"))["names"]
if names not in (["obstacle", "person"], {0: "obstacle", 1: "person"}):
    raise ValueError("data.yaml의 클래스 순서가 0=obstacle, 1=person이어야 합니다.")

images, ids = {}, {}
for split in ("train", "val"):
    root = DATASET_DIR / "images" / split
    if not (DATASET_DIR / "labels" / split).is_dir():
        raise FileNotFoundError(f"labels/{split}/ 폴더가 없습니다.")
    images[split] = sorted(path for path in root.rglob("*")
                           if path.is_file() and path.suffix[1:].lower() in IMG_FORMATS)
    ids[split] = {path.relative_to(root).with_suffix("").as_posix() for path in images[split]}
    if not images[split] or len(ids[split]) != len(images[split]):
        raise ValueError(f"{split}에 이미지가 없거나 중복 ID가 있습니다.")
if ids["train"] & ids["val"]:
    raise ValueError("train과 val에 같은 이미지 ID가 있습니다.")
total = sum(len(paths) for paths in images.values())
if total < TOTAL_IMAGES:
    raise ValueError(f"데이터가 {total:,}장입니다. {TOTAL_IMAGES:,}장 이상이 필요합니다.")

val_count = max(1, min(TOTAL_IMAGES - 1, round(TOTAL_IMAGES * len(images["val"]) / total)))
counts = {"train": TOTAL_IMAGES - val_count, "val": val_count}
rng = random.Random(TRAIN_ARGS["seed"])
selected = {split: sorted(rng.sample(paths, counts[split])) for split, paths in images.items()}
split_hashes = {}
for split, paths in selected.items():
    relative_paths = "".join(f"{path.relative_to(DATASET_DIR).as_posix()}\n" for path in paths)
    split_hashes[split] = hashlib.sha256(relative_paths.encode("utf-8")).hexdigest()
prepared = DATASET_DIR / ".yll_run" / RUN_NAME
data_yaml = prepared / "data.yaml"
identity = {
    "format": 1, "run_name": RUN_NAME, "base_sha256": BASE_SHA256, "data_yaml": str(data_yaml),
    "dataset_zip_sha256": dataset_sha, "split_sha256": split_hashes, "counts": counts,
    "ultralytics": ULTRALYTICS_VERSION, "train_args": TRAIN_ARGS,
}
if previous is not None and previous != identity:
    raise ValueError("기존 실행과 데이터 또는 학습 설정이 다릅니다. 원래 설정을 복원하세요.")
if previous is None:
    run_dir.mkdir(parents=True, exist_ok=False)
    with identity_file.open("x", encoding="utf-8") as file:
        json.dump(identity, file, ensure_ascii=False, indent=2)

prepared.mkdir(parents=True, exist_ok=True)
spec = {"names": names}
for split, paths in selected.items():
    listing = prepared / f"{split}.txt"
    listing.write_text("".join(f"{path}\n" for path in paths), encoding="utf-8")
    spec[split] = str(listing)
data_yaml.write_text(yaml.safe_dump(spec), encoding="utf-8")
print(f"학습 {counts['train']:,}장 · 검증 {counts['val']:,}장")
print(f"Drive 실행 폴더 {run_dir}")

# %% [notebook cell 7]
weights_dir = run_dir / "weights"
last = weights_dir / "last.pt"
best = weights_dir / "best.pt"

def read_checkpoint(path):
    # 이 실행 폴더에서 학습기가 생성한 체크포인트만 읽는다.
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, EOFError, RuntimeError, ValueError, pickle.UnpicklingError, BadZipFile):
        print(f"읽을 수 없는 체크포인트 {path.name}")
        return None
    epoch = ckpt.get("epoch")
    args = ckpt.get("train_args", {})
    saved_dir = (Path(args.get("project", "")) / args.get("name", "") if epoch == -1
                 else Path(args.get("save_dir", "")))
    if (saved_dir != run_dir or Path(args.get("data", "")) != data_yaml
            or args.get("epochs") != EPOCHS):
        raise ValueError(f"현재 실행 설정과 다른 체크포인트입니다. {path}")
    if not isinstance(epoch, int) or (epoch >= 0 and ckpt.get("optimizer") is None):
        print(f"학습 상태가 없는 체크포인트 {path.name}")
        return None
    return epoch, ckpt.get("train_results")

periodic = sorted((path for path in weights_dir.glob("epoch*.pt")
                   if path.stem.removeprefix("epoch").isdigit()),
                  key=lambda path: int(path.stem.removeprefix("epoch")), reverse=True)
candidates = ([last] if last.is_file() else []) + periodic
checkpoint = None
state = None
for candidate in candidates:
    state = read_checkpoint(candidate)
    if state is not None:
        checkpoint = candidate
        break
if candidates and checkpoint is None:
    raise RuntimeError("읽을 수 있는 학습 체크포인트가 없습니다. Drive의 백업을 확인하세요.")
if checkpoint is None and best.exists():
    raise RuntimeError("best.pt만 있고 학습 재개에 필요한 체크포인트가 없습니다.")

already_finished = state is not None and (state[0] == -1 or state[0] + 1 >= EPOCHS)
if PAUSE_AFTER_EPOCH is not None and not already_finished:
    done = state[0] + 1 if state is not None else 0
    if not isinstance(PAUSE_AFTER_EPOCH, int) or not done < PAUSE_AFTER_EPOCH < EPOCHS:
        raise ValueError(f"PAUSE_AFTER_EPOCH는 현재 {done}보다 크고 목표 {EPOCHS}보다 작아야 합니다.")

class SessionPause(Exception):
    pass

def check_data(trainer):
    splits = {"train": trainer.train_loader.dataset, "val": trainer.test_loader.dataset}
    loaded = {split: len(dataset) for split, dataset in splits.items()}
    boxes = {split: sum(len(label["cls"]) for label in dataset.labels)
             for split, dataset in splits.items()}
    if loaded != counts or not all(boxes.values()):
        raise RuntimeError(f"선택한 이미지 장수 또는 박스 라벨을 확인하세요. {loaded}, {boxes}")
    print(f"실제 로더 {loaded}, 박스 {boxes}, 배치 {trainer.batch_size}")

def pause_after_save(trainer):
    if trainer.epoch + 1 == PAUSE_AFTER_EPOCH and not trainer.stop:
        raise SessionPause

if already_finished:
    if not best.is_file() or read_checkpoint(best) is None:
        raise RuntimeError("학습은 종료됐지만 읽을 수 있는 best.pt를 찾을 수 없습니다.")
    print(f"이미 종료된 학습입니다. best.pt {best} · SHA-256 {sha256_file(best)}")
else:
    if checkpoint is not None and state[1]:
        # 체크포인트 이후 쓰인 CSV 행이 남았을 수 있으므로 같은 시점의 지표를 복원한다.
        restored_csv = run_dir / "results.csv.tmp"
        with restored_csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(state[1].keys())
            writer.writerows(zip(*state[1].values()))
        restored_csv.replace(run_dir / "results.csv")

    model = YOLO(str(checkpoint if checkpoint is not None else BASE_WEIGHTS))
    model.add_callback("on_train_start", check_data)
    model.add_callback("on_model_save", pause_after_save)
    try:
        if checkpoint is None:
            print("기존 YLL best.pt에서 본학습을 시작합니다.")
            model.train(data=str(data_yaml), project=str(run_dir.parent), name=RUN_NAME,
                        exist_ok=True, **TRAIN_ARGS)
        else:
            print(f"{checkpoint.name}의 {state[0] + 1} epoch 다음부터 이어서 학습합니다.")
            model.train(resume=str(checkpoint), data=str(data_yaml))
    except SessionPause:
        print(f"{PAUSE_AFTER_EPOCH} epoch 저장 뒤 일시 정지했습니다. {last}")
    else:
        print(f"학습 종료 · best.pt {best} · SHA-256 {sha256_file(best)}")
