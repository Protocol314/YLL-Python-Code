"""Python export of notebooks/YLL_colab_train_obstacles.ipynb. Run the notebook in Colab."""

# %% [notebook cell 3]
REPO_URL = "https://github.com/Protocol314/YLL.git"
BRANCH = "main"
USE_DRIVE = True
DRIVE_ROOT = "/content/drive/MyDrive/YLL"

# 데이터: 기본은 Open Images 일부. 직접 촬영 데이터로 학습할 때는 그 data.yaml 경로를 넣는다.
DATASET_CONFIG = "configs/datasets/openimages_obstacles.yaml"
SPLITS = ["validation", "test"]        # "train" 추가 시 주석 CSV만 2.26 GB
MAX_IMAGES_PER_CLASS = 400             # 이미지 1장 약 0.3 MB
CUSTOM_DATA_YAML = None                # 예: f"{DRIVE_ROOT}/datasets/own_v1/data.yaml"

# 학습
BASE_WEIGHTS = "yolo26n.pt"            # 2단계 학습이면 1단계 best.pt 경로
RUN_NAME = "yolo26n_oi_obstacles_v1"   # 같은 이름이면 last.pt에서 이어서 학습
EPOCHS = 100
IMGSZ = 640
BATCH = -1                             # -1: GPU 메모리에 맞춰 자동
PATIENCE = 30                          # 검증 점수가 이만큼 안 오르면 조기 종료
SEED = 42
EXPORT_IMGSZ = [320, 640]              # Pi 측정용 NCNN/ONNX 입력 크기

# %% [notebook cell 5]
import os
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
os.makedirs(DRIVE_ROOT, exist_ok=True)
print("DRIVE_ROOT:", DRIVE_ROOT)

# %% [notebook cell 7]
import shutil, subprocess, sys
REPO_DIR = "/content/YLL"
RESET_CLONE = False

def run(cmd):
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)

if RESET_CLONE and os.path.exists(REPO_DIR):
    shutil.rmtree(REPO_DIR)
if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
    if os.path.exists(REPO_DIR):
        raise RuntimeError(f"{REPO_DIR}가 git 저장소가 아니다. RESET_CLONE = True로 다시 실행하세요.")
    run(["git", "clone", "--branch", BRANCH, REPO_URL, REPO_DIR])
else:
    run(["git", "-C", REPO_DIR, "fetch", "origin", BRANCH])
    run(["git", "-C", REPO_DIR, "merge", "--ff-only", f"origin/{BRANCH}"])
run(["git", "-C", REPO_DIR, "log", "--oneline", "-1"])
if not os.path.exists(os.path.join(REPO_DIR, "pyproject.toml")):
    raise RuntimeError("pyproject.toml이 없다: 오래된 clone이다. RESET_CLONE = True로 다시 실행하세요.")

os.chdir(REPO_DIR)
run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{REPO_DIR}[dev]", "ultralytics>=8.4.0"])
sys.path.insert(0, f"{REPO_DIR}/src")
import yll
print("yll", yll.__version__, "from", yll.__file__)

# %% [notebook cell 9]
import datetime, json, pathlib, platform
import torch, ultralytics

run([sys.executable, "-m", "pytest", "-q", REPO_DIR])
GIT_COMMIT = subprocess.check_output(["git", "-C", REPO_DIR, "rev-parse", "HEAD"], text=True).strip()
RUN_TAG = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
ENV = {
    "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "ultralytics": ultralytics.__version__, "git_commit": GIT_COMMIT, "run_tag": RUN_TAG,
}
print(json.dumps(ENV, indent=2))
if not torch.cuda.is_available():
    print("경고: GPU가 없다. 런타임 유형을 GPU로 바꾸지 않으면 학습이 매우 느리다.")

# %% [notebook cell 11]
from yll import io as yio

if CUSTOM_DATA_YAML:
    DATA_YAML = pathlib.Path(CUSTOM_DATA_YAML)
    DATASET_MANIFEST = None
    print("custom dataset:", DATA_YAML)
else:
    DATA_DIR = pathlib.Path("/content/datasets/oi_obstacles")
    tag = f"{'-'.join(SPLITS)}_{MAX_IMAGES_PER_CLASS}"
    CACHE_ZIP = pathlib.Path(DRIVE_ROOT) / "datasets" / f"oi_obstacles_{tag}.zip"
    if (DATA_DIR / "manifest.json").exists():
        print("already built:", DATA_DIR)
    elif CACHE_ZIP.exists():
        print("unpacking cache:", CACHE_ZIP)
        shutil.unpack_archive(str(CACHE_ZIP), str(DATA_DIR.parent))
    else:
        run([sys.executable, "-m", "yll.datasets.openimages",
             "--config", f"{REPO_DIR}/{DATASET_CONFIG}", "--out", str(DATA_DIR),
             "--cache", str(DATA_DIR.parent / "_oi_cache"), "--splits", *SPLITS,
             "--max-images-per-class", str(MAX_IMAGES_PER_CLASS), "--workers", "32", "--resume"])
        CACHE_ZIP.parent.mkdir(parents=True, exist_ok=True)
        shutil.make_archive(str(CACHE_ZIP.with_suffix("")), "zip", root_dir=str(DATA_DIR.parent),
                            base_dir=DATA_DIR.name)
        print("cached to Drive:", CACHE_ZIP)
    DATA_YAML = DATA_DIR / "data.yaml"
    DATASET_MANIFEST = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    keys = ["positive_images", "background_images", "excluded_images", "images_per_part",
            "boxes_per_part", "kept_images", "download_failures"]
    print(json.dumps({k: DATASET_MANIFEST[k] for k in keys}, indent=2, ensure_ascii=False))
print(DATA_YAML.read_text(encoding="utf-8"))

# %% [notebook cell 13]
from ultralytics import YOLO

RUNS_DIR = pathlib.Path(DRIVE_ROOT) / "runs"
RUN_DIR = RUNS_DIR / RUN_NAME
last = RUN_DIR / "weights" / "last.pt"
TRAIN_ARGS = dict(data=str(DATA_YAML), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, patience=PATIENCE,
                  seed=SEED, deterministic=True, project=str(RUNS_DIR), name=RUN_NAME, exist_ok=True)

def training_finished(ckpt_path):
    # Ultralytics는 학습이 끝나면 last.pt의 optimizer를 비우고 epoch를 -1로 바꾼다.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return ckpt.get("epoch", -1) == -1

if last.exists() and training_finished(last):
    print("training already finished:", RUN_DIR)
elif last.exists():
    print("resuming from", last)
    YOLO(str(last)).train(resume=True)
else:
    YOLO(BASE_WEIGHTS).train(**TRAIN_ARGS)
BEST = RUN_DIR / "weights" / "best.pt"
print("best:", BEST, yio.sha256_file(BEST))

# %% [notebook cell 15]
import subprocess
import sys

subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics==8.4.219"])

# %% [notebook cell 16]
from pathlib import Path
import hashlib
import importlib.util
import json
import shutil

# Google Drive 연결
from google.colab import drive
drive.mount("/content/drive")

# 학습 완료 화면에 표시된 가중치
BEST = Path(
    "/content/drive/MyDrive/YLL/runs/"
    "yolo26n_oi_obstacles_v1/weights/best.pt"
)

if not BEST.is_file():
    raise FileNotFoundError(
        f"best.pt를 찾을 수 없습니다: {BEST}\n"
        "Google Drive 연결과 파일 위치를 확인하세요."
    )

# 학습 완료 화면에 기록된 SHA-256과 비교
expected_sha256 = (
    "304d4f3a824702a398f703d65f02e508"
    "53c1ceb46295aa3d46ca3ac2109f2a07"
)
actual_sha256 = hashlib.sha256(BEST.read_bytes()).hexdigest()

print("best.pt:", BEST)
print("크기:", BEST.stat().st_size, "bytes")
print("SHA-256:", actual_sha256)

if actual_sha256 != expected_sha256:
    raise RuntimeError(
        "best.pt 해시가 학습 완료 화면의 기록과 다릅니다. "
        "파일을 덮어쓰지 말고 경로를 확인하세요."
    )

# 패키지가 없으면 설치 방법을 표시하고 중단
if importlib.util.find_spec("ultralytics") is None:
    raise RuntimeError(
        "Ultralytics가 설치되어 있지 않습니다. "
        "별도 셀에서 %pip install ultralytics==8.4.219 를 실행한 뒤 "
        "이 셀을 다시 실행하세요."
    )

from ultralytics import YOLO

# 이전 학습의 기본 검증 데이터 위치
DATA_DIR = Path("/content/datasets/oi_obstacles")
DATA_YAML = DATA_DIR / "data.yaml"
CACHE_ZIP = Path(
    "/content/drive/MyDrive/YLL/datasets/"
    "oi_obstacles_validation-test_400.zip"
)

if not DATA_YAML.is_file():
    if DATA_DIR.exists() and any(DATA_DIR.iterdir()):
        raise RuntimeError(
            f"{DATA_DIR}에 불완전한 데이터가 있습니다. "
            "삭제하거나 덮어쓰지 말고 내용을 확인하세요."
        )
    if not CACHE_ZIP.is_file():
        raise FileNotFoundError(
            f"기존 데이터 캐시를 찾을 수 없습니다: {CACHE_ZIP}\n"
            "⑤ 셀을 바로 실행하지 말고 이 메시지를 알려주세요."
        )

    print("Drive에 저장된 데이터 캐시를 복원합니다. 시간이 걸릴 수 있습니다.")
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(str(CACHE_ZIP), str(DATA_DIR.parent))

if not DATA_YAML.is_file():
    raise FileNotFoundError(f"복원 후에도 data.yaml을 찾지 못했습니다: {DATA_YAML}")

IMGSZ = 640

print("검증 데이터 설정:", DATA_YAML)
print("가중치 해시 일치. ⑦ 평가 셀을 실행할 준비가 되었습니다.")

# %% [notebook cell 17]
metrics = YOLO(str(BEST)).val(data=str(DATA_YAML), imgsz=IMGSZ, split="val", rect=False, plots=False)
names = metrics.names
METRICS = {
    "overall": {k: round(float(v), 4) for k, v in metrics.results_dict.items()},
    "map50_95_per_class": {names[i]: round(float(v), 4) for i, v in enumerate(metrics.box.maps)},
    "scope": "Open Images val split of this subset; not the project's own-scene performance",
}
print(json.dumps(METRICS, indent=2, ensure_ascii=False))

# %% [notebook cell 18]
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform
import uuid

import torch
import ultralytics

tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
tag += "_" + uuid.uuid4().hex[:8]

eval_dir = Path("/content/drive/MyDrive/YLL/handoff") / f"evaluation_{tag}"
eval_dir.mkdir(parents=True, exist_ok=False)

record = {
    "kind": "separate_validation_after_runtime_recovery",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "best_path": str(BEST),
    "best_sha256": hashlib.sha256(Path(BEST).read_bytes()).hexdigest(),
    "data_yaml": str(DATA_YAML),
    "evaluation_settings": {
        "split": "val",
        "imgsz": IMGSZ,
        "rect": False,
    },
    "evaluation_environment": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    },
    "metrics": METRICS,
    "note": (
        "Evaluation after runtime recovery. This environment is not claimed "
        "to be the original training environment. Dataset identity should be "
        "checked against the original dataset manifest."
    ),
}

record_path = eval_dir / "evaluation_manifest.json"
with record_path.open("x", encoding="utf-8") as f:
    json.dump(record, f, ensure_ascii=False, indent=2)
    f.write("\n")

print("평가 기록 저장:", record_path)

# %% [notebook cell 20]
from pathlib import Path
from datetime import datetime, timezone
import subprocess
import sys
import uuid

# 기존 저장소가 없으면 별도 경로에 새로 가져옵니다.
repo_dir = Path("/content/YLL")
script = repo_dir / "tools" / "export_edge_models.py"

if not script.is_file():
    repo_dir = Path("/content") / f"YLL_export_{uuid.uuid4().hex[:8]}"
    subprocess.run(
        [
            "git", "clone", "--depth", "1", "--branch", "main",
            "https://github.com/Protocol314/YLL.git",
            str(repo_dir),
        ],
        check=True,
    )
    script = repo_dir / "tools" / "export_edge_models.py"

tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
tag += "_" + uuid.uuid4().hex[:8]

edge_dir = (
    Path("/content/drive/MyDrive/YLL/edge")
    / f"export_recovery_{tag}"
)

print("변환 결과 저장 위치:", edge_dir)
print("변환 스크립트:", script)

subprocess.run(
    [
        sys.executable, str(script),
        "--weights", str(BEST),
        "--out", str(edge_dir),
        "--imgsz", "320", "640",
    ],
    check=True,
)

print("변환 완료:", edge_dir)
print("변환 기록:", edge_dir / "export_manifest.json")

# %% [notebook cell 22]
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import uuid

# 원본 학습 결과와 사용자가 확인한 변환 결과
RUN_DIR = Path(
    "/content/drive/MyDrive/YLL/runs/yolo26n_oi_obstacles_v1"
)
BEST = RUN_DIR / "weights" / "best.pt"

EDGE_DIR = Path(
    "/content/drive/MyDrive/YLL/edge/"
    "export_recovery_20261126T154412Z_833db5dd"
)
EXPORT_FILE = EDGE_DIR / "export_manifest.json"

# 앞에서 평가 기록을 저장할 때 생성한 변수 사용
if "record_path" not in globals():
    raise RuntimeError(
        "평가 기록 경로를 찾지 못했습니다. 런타임이 다시 시작됐다면 "
        "Drive의 YLL/handoff/evaluation_... 폴더에서 "
        "evaluation_manifest.json 경로를 확인해 알려주세요."
    )

EVAL_FILE = Path(record_path)

for path in (BEST, EVAL_FILE, EXPORT_FILE):
    if not path.is_file():
        raise FileNotFoundError(f"필요한 파일을 찾지 못했습니다: {path}")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_sha256(path):
    """내보내기 스크립트와 동일한 방식으로 파일 또는 폴더 해시를 계산."""
    if path.is_file():
        return sha256_file(path)

    if not path.is_dir():
        raise FileNotFoundError(f"변환 결과를 찾지 못했습니다: {path}")

    digest = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise RuntimeError(f"변환 결과 폴더가 비어 있습니다: {path}")

    for file in files:
        digest.update(file.relative_to(path).as_posix().encode("utf-8"))
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


evaluation = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
export = json.loads(EXPORT_FILE.read_text(encoding="utf-8"))

best_hash = sha256_file(BEST)

if evaluation.get("best_sha256") != best_hash:
    raise RuntimeError("평가 기록의 best.pt 해시가 현재 파일과 다릅니다.")

if export.get("source_sha256") != best_hash:
    raise RuntimeError("변환 기록의 원본 가중치 해시가 현재 best.pt와 다릅니다.")

expected_outputs = {
    ("ncnn", 320), ("ncnn", 640),
    ("onnx", 320), ("onnx", 640),
}
outputs = export.get("outputs", [])

found_outputs = {(item["format"], item["imgsz"]) for item in outputs}
if len(outputs) != 4 or found_outputs != expected_outputs:
    raise RuntimeError("예상한 NCNN·ONNX 변환 결과 4개와 기록이 다릅니다.")

for item in outputs:
    artifact = (EDGE_DIR / item["path"]).resolve()

    # 변환 결과가 지정된 폴더 밖을 가리키지 않는지 확인
    if not artifact.is_relative_to(EDGE_DIR.resolve()):
        raise RuntimeError(f"예상하지 않은 변환 결과 경로: {artifact}")

    actual_hash = artifact_sha256(artifact)
    if actual_hash != item["sha256"]:
        raise RuntimeError(f"변환 결과의 해시가 일치하지 않습니다: {artifact}")

    print("해시 확인:", item["format"], item["imgsz"], artifact.name)

# 검증이 모두 통과한 뒤 새 인계 폴더 생성
tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
tag += "_" + uuid.uuid4().hex[:8]

handoff_dir = (
    Path("/content/drive/MyDrive/YLL/handoff")
    / f"recovery_{tag}"
)
handoff_dir.mkdir(parents=True, exist_ok=False)

# 평가와 변환 기록은 원본을 보존하고 복사본을 인계 폴더에 둡니다.
shutil.copy2(EVAL_FILE, handoff_dir / "evaluation_manifest.json")
shutil.copy2(EXPORT_FILE, handoff_dir / "export_manifest.json")

# 실제 학습 run에 남아 있는 원본 로그만 별도로 복사합니다.
training_files = {}
for name in ("args.yaml", "results.csv"):
    source = RUN_DIR / name
    if source.is_file():
        target = handoff_dir / name
        shutil.copy2(source, target)
        training_files[name] = {
            "original_path": str(source),
            "sha256": sha256_file(target),
        }
    else:
        training_files[name] = None
        print("참고: 학습 기록 파일을 찾지 못했습니다:", source)

handoff = {
    "kind": "yll_recovery_handoff",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "best_weights": {
        "path_on_drive": str(BEST),
        "sha256": best_hash,
    },
    "evaluation": {
        "record": "evaluation_manifest.json",
        "sha256": sha256_file(handoff_dir / "evaluation_manifest.json"),
    },
    "export": {
        "directory_on_drive": str(EDGE_DIR),
        "record": "export_manifest.json",
        "sha256": sha256_file(handoff_dir / "export_manifest.json"),
        "artifacts_checked": len(outputs),
    },
    "training_evidence": training_files,
    "limitations": [
        "평가 및 변환 환경을 원래 학습 환경으로 간주하지 않음",
        "평가 데이터셋과 원래 학습 데이터셋의 동일성은 별도 확인 필요",
        "직접 촬영 장면의 성능, Pi 지연 및 융합 성능은 미검증",
    ],
}

handoff_path = handoff_dir / "handoff_recovery.json"
with handoff_path.open("x", encoding="utf-8") as file:
    json.dump(handoff, file, ensure_ascii=False, indent=2)
    file.write("\n")

print("\n인계 기록 작성 완료:", handoff_dir)
print("대표 인계 파일:", handoff_path)
print("best.pt SHA-256:", best_hash)
