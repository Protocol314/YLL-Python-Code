"""합성 센서→대응 후보→특징→위험 점수 학습. 실측 연구 성능이 아니다.

python -m yll.synthetic_training --config configs/synthetic_training.yaml \\
    --out results/synthetic/model.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
from dataclasses import replace
from pathlib import Path

from .association import associate
from .config import load_yaml
from .feature_extractor import extract_features
from .lidar import normalize_scan
from .mock.clock import TestClock
from .mock.sensors import MockCamera, MockLidar, RangeSegment, ScriptedDetection
from .mock.session import synthetic_calibration
from .training import TrainingConfig, TrainingExample, train_model
from .types import BlindSpotType, FeatureLabel


def make_examples(config: dict) -> list[TrainingExample]:
    """별도 장면 기하로 라벨을 만들고 모의 센서 관측에서 특징을 추출한다."""
    sessions = int(config["sessions"])
    frame_count = int(config["frames_per_session"])
    scenarios = config["scenarios"]
    if not 3 <= sessions <= 10000 or not 1 <= frame_count <= 1000 or not scenarios:
        raise ValueError("invalid synthetic session/frame count or scenarios")
    rng = random.Random(config["seed"])
    calib = synthetic_calibration()
    # 고정 합성 보정과 장면의 카메라-레이저 높이가 서로 달라서는 안 된다.
    if not math.isclose(config["camera_height_m"] - config["lidar_height_m"], 0.1):
        raise ValueError("synthetic calibration requires camera 0.1 m above lidar")
    examples = []
    for session_idx in range(sessions):
        session_id = f"synthetic_{session_idx:04d}"
        for i in range(frame_count):
            scenario = scenarios[i % len(scenarios)]
            z1, z2 = float(scenario["min_z_m"]), float(scenario["max_z_m"])
            if z2 <= z1:
                raise ValueError("scenario height interval must be positive")
            distance = rng.uniform(config["object_min_distance_m"], config["object_max_distance_m"])
            width_m = config["object_width_m"]
            height_cam = config["camera_height_m"]
            fx, fy = calib.camera_matrix[0][0], calib.camera_matrix[1][1]
            cx, cy = calib.camera_matrix[0][2], calib.camera_matrix[1][2]
            box = (
                max(0.0, cx - fx * width_m / (2 * distance)),
                max(0.0, cy + fy * (height_cam - z2) / distance),
                min(float(calib.image_size_px[0]), cx + fx * width_m / (2 * distance)),
                min(float(calib.image_size_px[1]), cy + fy * (height_cam - z1) / distance),
            )
            intersects = z1 <= config["lidar_height_m"] <= z2
            segments = [
                RangeSegment(
                    -config["wall_half_angle_rad"],
                    config["wall_half_angle_rad"],
                    config["wall_distance_m"],
                )
            ]
            if intersects:
                half_angle = math.atan2(width_m / 2, distance)
                segments.append(RangeSegment(-half_angle, half_angle, distance))
            # 각 프레임은 독립 정적 예제이며 동일 세션 내에서 ID와 취득 시각은 다르다.
            clock = TestClock(start_ns=(i + 1) * 1_000_000_000)
            raw = MockLidar(
                session_id=session_id,
                seed=rng.randrange(2**31),
                clock=clock,
                segments=segments,
                ray_count=config["ray_count"],
                scan_time_s=config["scan_time_s"],
                noise_std_m=config["range_noise_std_m"],
            ).next_scan()
            raw = replace(raw, scan_id=f"scan_{i:06d}")
            clock.advance_ns(round(config["scan_time_s"] * 0.5 * 1_000_000_000))
            camera = MockCamera(
                session_id=session_id,
                seed=rng.randrange(2**31),
                clock=clock,
                image_size_px=calib.image_size_px,
                calibration_id=calib.calibration_id,
                scripted=[
                    ScriptedDetection(
                        0,
                        "obstacle",
                        box,
                        rng.uniform(
                            config["detector_confidence_min"], config["detector_confidence_max"]
                        ),
                    )
                ],
            )
            frame = camera.next_frame()
            # 매 반복에 MockCamera를 새로 만들므로 충돌하지 않는 ID를 명시한다.
            frame = replace(
                frame,
                frame_id=f"cam_{i:06d}",
                detections=(replace(frame.detections[0], detection_id=f"detection_{i:06d}"),),
            )
            scan = normalize_scan(raw, span_tolerance_ratio=config["timing_span_tolerance_ratio"])
            result = associate(
                scan,
                frame,
                calib,
                max_gap_m=config["cluster_max_gap_m"],
                min_cluster_size=config["cluster_min_size"],
                max_ray_skew_ms=config["max_ray_skew_ms"],
                clock_offset_camera_minus_lidar_ns=0,
                now_lidar_ns=scan.scan_end_ns,
                max_observation_age_ms=config["max_observation_age_ms"],
            )
            candidate = next(c for c in result.candidates if c.camera_detection_id is not None)
            vector = extract_features(
                frame, candidate, result, class_vocabulary=tuple(config["class_vocabulary"])
            )
            # 장면의 물리적 높이와 거리로 정의한 독립 정답. 투영·검출 결과는 쓰지 않는다.
            hazard = (
                z1 < config["robot_max_height_m"]
                and z2 > config["robot_min_height_m"]
                and distance <= config["robot_max_distance_m"]
            )
            label = FeatureLabel(
                is_true_hazard=hazard,
                is_valid_association=None,
                blind_spot_type=BlindSpotType.UNKNOWN,
            )
            examples.append(
                TrainingExample(
                    session_id,
                    f"scene_{session_idx:04d}",
                    f"object_{session_idx:04d}_{i:04d}",
                    replace(vector, label=label),
                )
            )
    return examples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic-only training; not field performance")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    config = load_yaml(args.config)
    if not isinstance(config, dict):
        raise ValueError("configuration must be a mapping")
    examples = make_examples(config)
    order = tuple(examples[0].vector.features)
    cfg = TrainingConfig(
        seed=config["seed"],
        epochs=config["epochs"],
        learning_rate=config["learning_rate"],
        l2=config["l2"],
        train_fraction=config["train_fraction"],
        validation_fraction=config["validation_fraction"],
    )
    repo_dir = Path(__file__).resolve().parents[2]
    try:
        root = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--show-toplevel"], text=True
        ).strip()
        if Path(root).resolve() != repo_dir:
            raise ValueError("installed code is not in the expected repository root")
        commit = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(repo_dir), "status", "--porcelain"], text=True
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError, ValueError):
        commit, dirty = "unavailable", True
    artifact = train_model(
        examples,
        order,
        cfg,
        git_commit=commit,
        git_dirty=dirty,
        license_notes="Programmatically generated synthetic scenes; no external dataset",
    )
    artifact["data_provenance"] = "synthetic only; not field performance or validated safety"
    artifact["synthetic_config"] = config
    artifact["synthetic_config_sha256"] = hashlib.sha256(args.config.read_bytes()).hexdigest()
    artifact["class_vocabulary"] = config["class_vocabulary"]
    artifact["source_sha256"] = {
        p.relative_to(repo_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((repo_dir / "src" / "yll").rglob("*.py"))
    }
    artifact["synthetic_limitations"] = (
        "Independent static examples reuse scene templates across splits; "
        "split metrics do not establish generalization to new scenes or real objects."
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(artifact, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print(f"synthetic-only model: {len(examples)} examples -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
