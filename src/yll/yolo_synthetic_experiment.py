"""실제 YOLO + 같은 기하의 도식 합성 RGB/LiDAR 실험. 실제 센서 결과가 아니다."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import subprocess
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from .config import load_yaml
from .hybrid_adapter import GroundTruthObject, adapt_frame
from .lidar.preprocess import normalize_scan, ranges_sha256
from .rules import apply_conservative_rules
from .synthetic_scene import SyntheticSceneSpec, render_scene
from .training import TrainingConfig, TrainingExample, score_model, split_examples, train_model
from .types import Decision, FeatureVector, TimeDomain
from .vision.convert import frame_from_arrays


def make_plan(config: dict[str, Any]) -> list[SyntheticSceneSpec]:
    """검출 실행 전에 모든 장면을 확정한다. 같은 색상 계열은 한 그룹으로 묶는다."""
    if "appearance_families" in config:
        return make_diverse_plan(config)
    n = config["groups"]
    palette = config["object_palette"]
    scenarios = config["scenarios"]
    if isinstance(n, bool) or not isinstance(n, int) or not 3 <= n <= len(palette):
        raise ValueError("groups must be an integer between 3 and the palette length")
    if len({tuple(x) for x in palette[:n]}) != n or not scenarios:
        raise ValueError("groups need distinct palette entries and nonempty scenarios")
    rng = random.Random(config["seed"])
    specs = []
    for group in range(n):
        for case, scenario in enumerate(scenarios):
            scene_id = f"scene_{group:03d}_{case:03d}"
            spec = SyntheticSceneSpec(
                session_id=f"session_{group:03d}",
                scene_id=scene_id,
                object_id=f"object_{scene_id}",
                physical_object_id=f"synthetic_template_group_{group:03d}",
                stamp_ns=1_000_000_000 * (1 + case),
                lidar_height_m=config["lidar_height_m"],
                camera_height_m=config["camera_height_m"],
                object_near_x_m=config["object_near_x_m"]
                + rng.uniform(-config["distance_jitter_m"], config["distance_jitter_m"]),
                object_center_y_m=config["object_center_y_m"]
                + rng.uniform(-config["position_jitter_m"], config["position_jitter_m"]),
                object_width_m=config["object_width_m"]
                + rng.uniform(-config["width_jitter_m"], config["width_jitter_m"]),
                object_depth_m=config["object_depth_m"],
                object_min_z_m=scenario["min_z_m"],
                object_max_z_m=scenario["max_z_m"],
                wall_x_m=config["wall_x_m"],
                robot_min_z_m=config["robot_min_z_m"],
                robot_max_z_m=config["robot_max_z_m"],
                robot_max_x_m=config["robot_max_x_m"],
                robot_half_width_m=config["robot_half_width_m"],
                ray_count=config["ray_count"],
                scan_time_s=config["scan_time_s"],
                range_min_m=config["range_min_m"],
                range_max_m=config["range_max_m"],
                seed=rng.randrange(2**31),
                image_width_px=config["image_width_px"],
                image_height_px=config["image_height_px"],
                focal_x_px=config["focal_x_px"],
                focal_y_px=config["focal_y_px"],
                object_rgb=tuple(palette[group]),
                wall_rgb=tuple(config["wall_rgb"]),
                floor_rgb=tuple(config["floor_rgb"]),
                range_noise_std_m=config["range_noise_std_m"],
                dropout_probability=config["dropout_probability"],
            )
            specs.append(spec)
    return specs


def make_diverse_plan(config: dict[str, Any]) -> list[SyntheticSceneSpec]:
    """외관 계열·구간을 사전 고정하고 장면 기하와 무관하게 렌더 설정을 정한다."""
    families = config["appearance_families"]
    if not isinstance(families, list) or len(families) != config["groups"]:
        raise ValueError("appearance_families must contain exactly one entry per group")
    names = [family["name"] for family in families]
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(
        names
    ):
        raise ValueError("appearance family names must be unique and nonempty")
    if {family["split"] for family in families} != {"train", "validation", "test"}:
        raise ValueError("appearance families must include train, validation, and test")
    pairs: dict[tuple[str, str], str] = {}
    for family in families:
        pair = (family["object_texture"], family["background_pattern"])
        if pair in pairs and pairs[pair] != family["split"]:
            raise ValueError("the same texture/background family cannot span splits")
        pairs[pair] = family["split"]
    low, high = config["illumination_range"]
    if not 0 < low <= high <= 2:
        raise ValueError("illumination_range must be within (0, 2]")
    t_low, t_high = config["texture_spacing_range_px"]
    p_low, p_high = config["pattern_spacing_range_px"]
    if not 2 <= t_low <= t_high <= 4096 or not 2 <= p_low <= p_high <= 4096:
        raise ValueError("spacing ranges must be integers within [2, 4096]")
    base = dict(config)
    del base["appearance_families"]
    specs = make_plan(base)
    rng = random.Random(config["appearance_seed"])
    result = []
    for spec in specs:
        group = int(spec.session_id.rsplit("_", 1)[1])
        family = families[group]
        result.append(
            replace(
                spec,
                physical_object_id=f"appearance_family:{family['name']}",
                object_texture=family["object_texture"],
                background_pattern=family["background_pattern"],
                texture_spacing_px=rng.randint(t_low, t_high),
                pattern_spacing_px=rng.randint(p_low, p_high),
                texture_contrast=config["texture_contrast"],
                pattern_contrast=config["pattern_contrast"],
                illumination=rng.uniform(low, high),
            )
        )
    return result


def plan_splits(
    specs: list[SyntheticSceneSpec],
    config: TrainingConfig,
    *,
    appearance_families: list[dict[str, str]] | None = None,
) -> dict[str, str]:
    """YOLO의 검출 유무를 보기 전에 전체 장면을 그룹 단위로 분할한다."""
    if appearance_families is not None:
        mapping = {f"appearance_family:{f['name']}": f["split"] for f in appearance_families}
        if len(mapping) != len(appearance_families) or set(mapping.values()) != {
            "train",
            "validation",
            "test",
        }:
            raise ValueError("appearance family splits must be unique and cover all partitions")
        try:
            return {spec.scene_id: mapping[spec.physical_object_id] for spec in specs}
        except KeyError as exc:
            raise ValueError("scene has an undeclared appearance family") from exc
    rows = [
        TrainingExample(
            spec.session_id,
            spec.scene_id,
            spec.physical_object_id,
            FeatureVector(
                sample_id=spec.scene_id,
                feature_order_version="split-placeholder-v1",
                features={"placeholder": 1.0},
                masks={"placeholder": True},
            ),
        )
        for spec in specs
    ]
    splits = split_examples(rows, config)
    return {row.scene_id: name for name, values in splits.items() for row in values}


def assert_disjoint_image_hashes(records: list[tuple[str, str]]) -> None:
    owners: dict[str, str] = {}
    for digest, split in records:
        if digest in owners and owners[digest] != split:
            raise ValueError("identical rendered image bytes occur in multiple splits")
        owners[digest] = split


def _float_json(value: float) -> float | str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Infinity" if value > 0 else "-Infinity"
    return value


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def _git_provenance(repo: Path) -> dict[str, Any]:
    try:
        root = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
            text=True,
            encoding="utf-8",
            stderr=subprocess.DEVNULL,
        ).strip()
        if Path(root).resolve() != repo:
            raise ValueError("source not located in expected repository")
        sha = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True,
            encoding="utf-8",
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(repo), "status", "--porcelain"],
                text=True,
                encoding="utf-8",
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        return {"commit": sha, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError, ValueError):
        return {"commit": "unavailable", "dirty": True}


def run_experiment(config: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """실제 모델의 예측을 별도의 장면 정답과 결합하고 원시 로그를 보존한다."""
    import numpy as np
    import PIL
    import torch
    import ultralytics
    from ultralytics import YOLO

    weights = Path(config["weights"])
    if not weights.is_file():
        raise FileNotFoundError(
            "weights must be an existing local file; automatic download disabled"
        )
    model_sha = _sha256_file(weights)
    if model_sha != config["weights_sha256"]:
        raise ValueError("YOLO weights SHA-256 mismatch")
    if out_dir.exists():
        raise FileExistsError("output directory already exists; choose a new directory")
    cfg = TrainingConfig(
        seed=config["seed"],
        epochs=config["epochs"],
        learning_rate=config["learning_rate"],
        l2=config["l2"],
        train_fraction=config["train_fraction"],
        validation_fraction=config["validation_fraction"],
    )
    specs = make_plan(config)
    families = config.get("appearance_families")
    split_for = plan_splits(specs, cfg, appearance_families=families)
    rendered = [(spec, render_scene(spec)) for spec in specs]
    image_hashes = [
        (hashlib.sha256(scene.image_rgb.tobytes()).hexdigest(), split_for[spec.scene_id])
        for spec, scene in rendered
    ]
    assert_disjoint_image_hashes(image_hashes)
    out_dir.mkdir(parents=True, exist_ok=False)
    plan_hash = None
    if families is not None:
        # 검출·점수 확인 전에 모든 장면과 분할을 파일로 고정한다.
        plan = {
            "kind": "frozen_synthetic_plan_v1",
            "config": config,
            "scene_specs": [asdict(spec) for spec in specs],
            "scene_split": split_for,
            "rgb_sha256_by_scene": {
                spec.scene_id: image_hash
                for spec, (image_hash, _) in zip(specs, image_hashes, strict=True)
            },
        }
        plan_path = out_dir / "plan.json"
        with plan_path.open("x", encoding="utf-8", newline="\n") as fh:
            json.dump(plan, fh, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            fh.write("\n")
        plan_hash = _sha256_file(plan_path)
    model = YOLO(str(weights))
    repo = Path(__file__).resolve().parents[2]
    git = _git_provenance(repo)
    source_hashes = {
        p.relative_to(repo).as_posix(): _sha256_file(p)
        for p in sorted((repo / "src" / "yll").rglob("*.py"))
    }
    scene_logs: list[dict[str, Any]] = []
    examples: list[TrainingExample] = []
    fixed: dict[str, list[TrainingExample]] = {"train": [], "validation": [], "test": []}
    rule_context: dict[str, tuple[Any, Any, Any, int]] = {}
    counts = {name: Counter() for name in fixed}
    for (spec, scene), (image_sha, split) in zip(rendered, image_hashes, strict=True):
        # Ultralytics numpy 입력은 BGR, 렌더러는 RGB다. 음수 stride를 없앤다.
        bgr = np.ascontiguousarray(scene.image_rgb[:, :, ::-1])
        bgr_sha = hashlib.sha256(bgr.tobytes()).hexdigest()
        pred = model.predict(
            source=bgr,
            imgsz=config["imgsz"],
            conf=config["confidence"],
            iou=config["detector_nms_iou"],
            max_det=config["detector_max_detections"],
            augment=False,
            rect=False,
            device=config["device"],
            verbose=False,
        )[0]
        raw = scene.scan
        scan = normalize_scan(raw, span_tolerance_ratio=config["timing_span_tolerance_ratio"])
        frame = frame_from_arrays(
            session_id=spec.session_id,
            frame_id=spec.scene_id,
            stamp_ns=scene.camera_stamp_ns,
            time_domain=TimeDomain.SIM_TIME,
            image_size_px=(spec.image_width_px, spec.image_height_px),
            model_id=f"yolo26n:{model_sha[:16]}",
            xyxy=pred.boxes.xyxy.tolist(),
            confidences=pred.boxes.conf.tolist(),
            class_ids=pred.boxes.cls.tolist(),
            class_names=pred.names,
            min_confidence=config["confidence"],
            calibration_id=scene.calibration.calibration_id,
        )
        gt = GroundTruthObject(
            object_id=scene.truth.object_id,
            physical_object_id=scene.truth.physical_object_id,
            bbox_xyxy_px=scene.truth.bbox_xyxy_px,
            is_true_hazard=scene.truth.is_true_hazard,
        )
        result = adapt_frame(
            scan,
            frame,
            scene.calibration,
            [gt],
            scene_id=spec.scene_id,
            iou_threshold=config["truth_match_iou"],
            association_config={
                "max_gap_m": config["cluster_max_gap_m"],
                "min_cluster_size": config["cluster_min_size"],
                "max_ray_skew_ms": config["max_ray_skew_ms"],
                "max_observation_age_ms": config["max_observation_age_ms"],
                "now_lidar_ns": scan.scan_end_ns,
                "clock_offset_camera_minus_lidar_ns": 0,
            },
            class_vocabulary=tuple(config["class_vocabulary"]),
        )
        cluster_map = {
            item.cluster.cluster_id: item.cluster for item in result.association.clusters
        }
        rule_outputs = [
            apply_conservative_rules(
                candidate,
                frame=frame,
                clusters=cluster_map,
                now_lidar_clock_ns=scan.scan_end_ns,
                clock_offset_camera_minus_lidar_ns=0,
                max_age_ms=config["max_observation_age_ms"],
                near_range_m=config["near_range_m"],
            ).to_dict()
            for candidate in result.association.candidates
        ]
        rule_context[spec.scene_id] = (
            frame,
            cluster_map,
            result.association.candidates,
            scan.scan_end_ns,
        )
        examples.extend(result.examples)
        fixed[split].extend(result.examples)
        audit = result.audit
        c = counts[split]
        c.update(
            {
                "scenes": 1,
                "ground_truth_objects": 1,
                "detections": len(frame.detections),
                "matched_ground_truth": len(audit["matched_gt_ids"]),
                "missed_ground_truth": len(audit["gt_missed_ids"]),
                "ambiguous_ground_truth": len(audit["ambiguous_gt_ids"]),
                "unmatched_detections": len(audit["unmatched_detection_ids"]),
                "ambiguous_detections": len(audit["ambiguous_detection_ids"]),
                "labeled_candidates": len(result.examples),
                "hazard_gt": int(gt.is_true_hazard),
                "nonhazard_gt": int(not gt.is_true_hazard),
                "missed_hazard_gt": int(gt.is_true_hazard and bool(audit["gt_missed_ids"])),
                "missed_nonhazard_gt": int(not gt.is_true_hazard and bool(audit["gt_missed_ids"])),
                "ambiguous_hazard_gt": int(gt.is_true_hazard and bool(audit["ambiguous_gt_ids"])),
                "ambiguous_nonhazard_gt": int(
                    not gt.is_true_hazard and bool(audit["ambiguous_gt_ids"])
                ),
            }
        )
        range_hash = ranges_sha256(raw.ranges_m)
        scene_logs.append(
            {
                "split": split,
                "spec": asdict(spec),
                "image_rgb_bytes_sha256": image_sha,
                "yolo_input_bgr_bytes_sha256": bgr_sha,
                "image_shape_hwc": list(bgr.shape),
                "synthetic_capture_time_ns": scene.camera_stamp_ns,
                "calibration": scene.calibration.to_dict(),
                "ground_truth": asdict(scene.truth),
                "raw_scan_ref": raw.to_ref("inline:ranges_m", ranges_sha256=range_hash).to_dict(),
                "raw_scan_ranges_m": [_float_json(r) for r in raw.ranges_m],
                "range_encoding": "finite float meters or NaN/+Infinity/-Infinity strings",
                "raw_scan_sha256_encoding": "IEEE-754 float32 little-endian ray array",
                "vision_frame": frame.to_dict(),
                "candidates": [candidate.to_dict() for candidate in result.association.candidates],
                "rule_outputs": rule_outputs,
                "audit": audit,
                "labeled_features": [e.vector.to_dict() for e in result.examples],
            }
        )
    with (out_dir / "scenes.jsonl").open("x", encoding="utf-8", newline="\n") as fh:
        for entry in scene_logs:
            fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    summary: dict[str, Any] = {
        "data_provenance": (
            "fully synthetic shared-renderer RGB/LiDAR; real YOLO weights; not real performance"
        ),
        "split_policy": (
            "explicit texture/background family split before YOLO inference; "
            "explicit assignments override training-config split fractions"
            if families is not None
            else "grouped by session and synthetic palette/template family before YOLO inference"
        ),
        "limitations": [
            "all splits use one simple cuboid renderer; appearance variation is synthetic",
            "candidate metrics exclude missed and unmatched objects",
            (
                "test appearance combinations were assigned before inference; same renderer and "
                "geometry were used during development; no external preregistration or real-world "
                "blind test; check execution history for prior test exposure"
                if families is not None
                else "test split was observed during development and is not a blind test"
            ),
            "no real camera or lidar acquisition and no real scene calibration",
            "no direct YOLO confidence as ground truth; scores cannot change safety policy",
        ],
        "detector": {
            "weights": str(weights),
            "weights_sha256": model_sha,
            "imgsz": config["imgsz"],
            "confidence": config["confidence"],
            "nms_iou": config["detector_nms_iou"],
            "max_detections": config["detector_max_detections"],
            "augment": False,
            "rect": False,
            "device": config["device"],
            "numpy_input": "BGR uint8 HWC",
            "class_names": {str(k): v for k, v in model.names.items()},
        },
        "ground_truth_match_iou": config["truth_match_iou"],
        "environment": {
            "git_commit": git["commit"],
            "git_dirty": git["dirty"],
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
        },
        "source_sha256": source_hashes,
        "frozen_plan_sha256": plan_hash,
        "scene_ids_by_split": {
            name: sorted(k for k, v in split_for.items() if v == name) for name in fixed
        },
        "counts_by_split": {name: dict(sorted(c.items())) for name, c in counts.items()},
        "scenes_jsonl_sha256": _sha256_file(out_dir / "scenes.jsonl"),
        "config": config,
    }
    try:
        if not examples:
            raise ValueError(
                "no YOLO detections uniquely matched independent synthetic ground truth"
            )
        for name, rows in fixed.items():
            labels = {r.vector.label.is_true_hazard for r in rows if r.vector.label is not None}
            if labels != {True, False}:
                raise ValueError(f"{name} split requires matched hazard and nonhazard examples")
        order = tuple(examples[0].vector.features)
        artifact = train_model(
            examples,
            order,
            cfg,
            git_commit=git["commit"],
            git_dirty=git["dirty"],
            license_notes="Synthetic renderer; Ultralytics YOLO AGPL-3.0",
            preset_splits=fixed,
        )
        artifact["data_provenance"] = summary["data_provenance"]
        artifact["detector"] = summary["detector"]
        artifact["class_vocabulary"] = config["class_vocabulary"]
        artifact["source_sha256"] = source_hashes
        artifact["runtime_versions"] = summary["environment"]
        artifact["synthetic_config"] = config
        artifact["audit_scenes_sha256"] = summary["scenes_jsonl_sha256"]
        artifact["frozen_plan_sha256"] = plan_hash
        artifact["limitations"] = summary["limitations"]
        by_scene = {entry["spec"]["scene_id"]: entry for entry in scene_logs}
        decision_rows = []
        baseline_counts = {name: Counter() for name in fixed}
        for split, rows in fixed.items():
            for row in rows:
                entry = by_scene[row.scene_id]
                matched = next(
                    output
                    for output in entry["rule_outputs"]
                    if output["camera_detection_id"] is not None
                    and row.vector.sample_id.endswith(":" + output["camera_detection_id"])
                )
                target = bool(row.vector.label.is_true_hazard)
                rule_decision = matched["decision"]
                if rule_decision == Decision.WARNING.value:
                    category = "tp" if target else "fp"
                elif rule_decision == Decision.CLEAR_IN_TESTED_AREA.value:
                    category = "fn" if target else "tn"
                else:
                    category = "unknown_hazard" if target else "unknown_nonhazard"
                baseline_counts[split][category] += 1
                score = score_model(artifact, row.vector)
                frame, clusters, candidates, now_ns = rule_context[row.scene_id]
                candidate = next(
                    candidate
                    for candidate in candidates
                    if candidate.camera_detection_id == matched["camera_detection_id"]
                )
                scored = apply_conservative_rules(
                    candidate,
                    frame=frame,
                    clusters=clusters,
                    now_lidar_clock_ns=now_ns,
                    clock_offset_camera_minus_lidar_ns=0,
                    max_age_ms=config["max_observation_age_ms"],
                    near_range_m=config["near_range_m"],
                    model_score=score,
                    model_id="synthetic-logreg-research-only",
                ).to_dict()
                invariant_fields = (
                    "status",
                    "decision",
                    "range_source",
                    "measured_range_m",
                    "estimated_range_m",
                    "lidar_cluster_id",
                    "bearing_laser_rad",
                )
                changed = any(matched[field] != scored[field] for field in invariant_fields)
                if changed:
                    raise RuntimeError("model score altered protected rule output")
                decision_rows.append(
                    {
                        "sample_id": row.vector.sample_id,
                        "split": split,
                        "ground_truth_is_hazard": target,
                        "rule_decision": rule_decision,
                        "model_uncalibrated_score": score,
                        "threshold": artifact["threshold"],
                        "score_above_threshold": score >= artifact["threshold"],
                        "safety_decision_changed_by_model": changed,
                        "scored_rule_output": scored,
                    }
                )
        with (out_dir / "decisions.jsonl").open("x", encoding="utf-8", newline="\n") as fh:
            for entry in decision_rows:
                fh.write(
                    json.dumps(entry, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
                )
        with (out_dir / "model.json").open("x", encoding="utf-8", newline="\n") as fh:
            json.dump(artifact, fh, ensure_ascii=False, indent=2, allow_nan=False)
            fh.write("\n")
        summary["training"] = {
            "status": "trained_on_matched_synthetic_candidates_only",
            "model_file": "model.json",
            "model_sha256": _sha256_file(out_dir / "model.json"),
            "candidate_metrics": artifact["metrics"],
            "baseline_rule_counts_on_same_matched_candidates": {
                name: dict(sorted(c.items())) for name, c in baseline_counts.items()
            },
            "decisions_jsonl_sha256": _sha256_file(out_dir / "decisions.jsonl"),
            "threshold": artifact["threshold"],
        }
    except ValueError as exc:
        # 적절한 그룹·양성·음성이 부족하면 가짜 학습/검증 수치를 만들지 않는다.
        summary["training"] = {"status": "not_trained", "reason": str(exc)}
    with (out_dir / "audit.json").open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    config = load_yaml(args.config)
    if not isinstance(config, dict):
        raise ValueError("config must be a mapping")
    result = run_experiment(config, args.out_dir)
    print(
        json.dumps(
            {
                "training": result["training"]["status"],
                "counts_by_split": result["counts_by_split"],
                "output": str(args.out_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if result["training"]["status"] != "not_trained" else 2


if __name__ == "__main__":
    raise SystemExit(main())
