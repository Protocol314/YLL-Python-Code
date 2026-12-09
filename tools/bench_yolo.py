"""YOLO 모델(.pt / .onnx / *_ncnn_model)의 CPU 추론 시간과 검출 일치를 잰다. PC·Pi 공용.

사용::

    python tools/bench_yolo.py --model weights/edge/yolo26n_320_ncnn_model --imgsz 320 \\
        --image data/bench/bus.jpg --runs 50 --out results/bench/pi4_ncnn_320.json \\
        --reference results/summaries/bench/pc_cpu/pc_pt_320.json

- 처음 ``--warmup``회는 버린다. 이후 ``--runs``회의 Ultralytics 단계별 시간
  (전처리·추론·후처리, ms)과 호출 전체 wall time의 p50/p95/p99를 기록한다. GPU는 쓰지 않는다.
- ``--reference``: 다른 실행의 결과 JSON. 같은 클래스·IoU≥0.5로 짝지은 검출의 최소 IoU,
  최대 신뢰도 차이, 짝 없는 검출 수를 기록한다(변환 후 정확도 회귀 확인, docs/06).
  이미지 1장 비교는 **스모크 시험**이지 정확도 평가가 아니다.
- 결과는 기존 파일을 덮어쓰지 않는다. 숫자는 그 장치·조건에서 잰 값이며
  다른 장치로 일반화하지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path


def _percentiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)

    def pick(q: float) -> float:  # nearest-rank
        return ordered[min(len(ordered) - 1, max(0, round(q * len(ordered)) - 1))]

    return {
        "p50": round(statistics.median(ordered), 3),
        "p95": round(pick(0.95), 3),
        "p99": round(pick(0.99), 3),
        "min": round(ordered[0], 3),
        "max": round(ordered[-1], 3),
    }


def _model_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    for p in files:
        digest.update(p.read_bytes())
    return digest.hexdigest()


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "hardware", "model")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def compare(dets: list[dict], ref: list[dict], iou_min: float = 0.5) -> dict:
    """클래스가 같고 IoU가 가장 큰 검출끼리 짝짓는다(탐욕적)."""
    unused = list(range(len(ref)))
    ious, conf_diffs, unmatched = [], [], 0
    for d in sorted(dets, key=lambda x: -x["conf"]):
        best, best_iou = None, iou_min
        for j in unused:
            if ref[j]["cls"] == d["cls"]:
                v = _iou(d["xyxy"], ref[j]["xyxy"])
                if v >= best_iou:
                    best, best_iou = j, v
        if best is None:
            unmatched += 1
            continue
        unused.remove(best)
        ious.append(best_iou)
        conf_diffs.append(abs(d["conf"] - ref[best]["conf"]))
    return {
        "matched": len(ious),
        "unmatched_here": unmatched,
        "unmatched_reference": len(unused),
        "min_iou": round(min(ious), 4) if ious else None,
        "max_conf_abs_diff": round(max(conf_diffs), 4) if conf_diffs else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten")

    import ultralytics
    from ultralytics import YOLO

    model = YOLO(str(args.model), task="detect")
    # rect=False: .pt도 내보낸 고정 크기 모델과 같은 정사각형 letterbox 입력을 쓰게 한다.
    # (기본값이면 .pt만 직사각형 입력을 써서 형식 간 검출 비교가 불공정해진다.)
    kwargs = dict(
        source=str(args.image), imgsz=args.imgsz, conf=args.conf, device="cpu", rect=False
    )
    for _ in range(args.warmup):
        model.predict(verbose=False, **kwargs)
    stages: dict[str, list[float]] = {"preprocess": [], "inference": [], "postprocess": []}
    wall: list[float] = []
    result = None
    for _ in range(args.runs):
        start = time.perf_counter()
        result = model.predict(verbose=False, **kwargs)[0]
        wall.append((time.perf_counter() - start) * 1000.0)
        for k in stages:
            stages[k].append(float(result.speed[k]))

    dets = [
        {"cls": int(c), "conf": round(float(p), 4), "xyxy": [round(float(v), 2) for v in box]}
        for box, p, c in zip(
            result.boxes.xyxy.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.cls.tolist(),
            strict=True,
        )
    ]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model.name,
        "model_sha256": _model_sha256(args.model),
        "imgsz": args.imgsz,
        "image": args.image.name,
        "conf_threshold": args.conf,
        "runs": args.runs,
        "warmup": args.warmup,
        "device": "cpu",
        "letterbox": "square (rect=False) for every format",
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu": _cpu_name(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "ultralytics": ultralytics.__version__,
        },
        "ms": {k: _percentiles(v) for k, v in stages.items()} | {"wall": _percentiles(wall)},
        "detections": dets,
        "scope": "single image, CPU, this device only; not an accuracy or real-time claim",
    }
    if args.reference:
        ref = json.loads(args.reference.read_text(encoding="utf-8"))
        report["vs_reference"] = {"reference": args.reference.name} | compare(
            dets, ref["detections"]
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    wall = report["ms"]["wall"]
    print(f"{args.model.name} imgsz={args.imgsz}: wall p50 {wall['p50']} ms p95 {wall['p95']} ms")
    if "vs_reference" in report:
        print("vs reference:", report["vs_reference"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
