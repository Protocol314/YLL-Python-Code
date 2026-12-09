"""YOLO26n을 보드용 형식(NCNN, ONNX)으로 내보낸다. PC에서 실행하고 결과 폴더를 Pi로 복사한다.

사용 (저장소 루트, vision extra + onnx/ncnn/pnnx가 설치된 .venv)::

    python tools/export_edge_models.py --weights weights/yolo26n.pt --out weights/edge

- 입력 크기별로 ``yolo26n_<imgsz>.onnx``, ``yolo26n_<imgsz>_ncnn_model/``을 만든다.
- ``export_manifest.json``에 원본·산출물 SHA256과 버전을 남긴다(docs/06 버전 잠금).
- 가중치·산출물은 git에 올리지 않는다(.gitignore). 기존 산출물은 덮어쓰지 않는다.
- 정확도 회귀는 ``tools/bench_yolo.py --reference``로 따로 확인한다(docs/06: 변환 후 회귀 시험).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path


def _sha256(path: Path) -> str:
    if path.is_dir():
        digest = hashlib.sha256()
        for p in sorted(path.rglob("*")):
            if p.is_file():
                digest.update(p.relative_to(path).as_posix().encode())
                digest.update(p.read_bytes())
        return digest.hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, nargs="+", default=[320, 640])
    parser.add_argument("--formats", nargs="+", default=["ncnn", "onnx"], choices=["ncnn", "onnx"])
    args = parser.parse_args()

    import ultralytics
    from ultralytics import YOLO

    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; choose a new output folder")
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.weights.stem
    work = args.out / f"{stem}.pt"
    shutil.copy(args.weights, work)

    outputs = []
    for imgsz in args.imgsz:
        for fmt in args.formats:
            exported = Path(YOLO(str(work)).export(format=fmt, imgsz=imgsz, device="cpu"))
            target = args.out / (
                f"{stem}_{imgsz}_ncnn_model" if fmt == "ncnn" else f"{stem}_{imgsz}.onnx"
            )
            exported.rename(target)
            outputs.append(
                {"format": fmt, "imgsz": imgsz, "path": target.name, "sha256": _sha256(target)}
            )
            print(f"exported {target}")
    work.unlink()

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_weights": args.weights.name,
        "source_sha256": _sha256(args.weights),
        "ultralytics": ultralytics.__version__,
        "python": platform.python_version(),
        "host": platform.platform(),
        "precision": "FP32 (default export)",
        "outputs": outputs,
        "license_note": "Ultralytics YOLO is AGPL-3.0 (docs/07)",
    }
    (args.out / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
