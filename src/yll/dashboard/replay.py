"""기록된 합성 장면과 독립 검증 장면을 제공하는 읽기 전용 공급자.

장면 간 시간적 연속성은 없다. 기록된 합성 시각과 거리만 사용하며, 카메라
이미지의 복원 바이트를 검증한다. LiDAR 원본은 불변 사본에서 별도 정규화한다.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path

from ..association import associate
from ..lidar.preprocess import NormalizedScan, normalize_scan, ranges_sha256
from ..rules import apply_conservative_rules
from ..synthetic_scene import SyntheticSceneSpec, render_scene
from ..types import FusedObject, LaserScanSample, TimeDomain, VisionDetection, VisionDetectionFrame
from .risk import build_risk_sectors

_DEFAULT_DATA = (
    Path(__file__).resolve().parents[3]
    / "results/summaries/yolo_synthetic/20261127_diverse_v2"
)
_REPLAY_LABEL = "합성 장면 · 기록된 YOLO 검출 · 규칙 기반 융합"
_VERIFICATION_SCENE = SyntheticSceneSpec(
    session_id="dashboard-verification",
    scene_id="near-obstacle-08m",
    object_id="near-box",
    physical_object_id="verification-box",
    stamp_ns=1_000_000_000,
    lidar_height_m=0.25,
    camera_height_m=0.35,
    object_near_x_m=0.8,
    object_center_y_m=0.10,
    object_width_m=0.30,
    object_depth_m=0.30,
    object_min_z_m=0.0,
    object_max_z_m=0.50,
    wall_x_m=4.0,
    robot_min_z_m=0.0,
    robot_max_z_m=0.50,
    robot_max_x_m=3.50,
    robot_half_width_m=0.50,
    ray_count=500,
    scan_time_s=0.10,
    range_min_m=0.05,
    range_max_m=12.0,
    seed=216,
    image_width_px=640,
    image_height_px=480,
    focal_x_px=500.0,
    focal_y_px=500.0,
    object_rgb=(165, 110, 75),
    wall_rgb=(180, 180, 180),
    floor_rgb=(100, 100, 100),
    range_noise_std_m=0.0,
    dropout_probability=0.0,
)
_BELOW_PLANE_SCENE = replace(
    _VERIFICATION_SCENE,
    session_id="dashboard-verification-below-plane",
    scene_id="below-plane-obstacle",
    object_id="low-box",
    physical_object_id="verification-low-box",
    object_max_z_m=0.12,
)
_VERIFICATION_SCENES = {
    _VERIFICATION_SCENE.scene_id: (_VERIFICATION_SCENE, "검증용 · 0.8m 장애물"),
    _BELOW_PLANE_SCENE.scene_id: (_BELOW_PLANE_SCENE, "검증용 · 낮은 장애물"),
}
# configs/yolo_synthetic_diverse.yaml의 합성 시험값을 고정하여 장면을 재현한다.
_VERIFICATION_TIMING_TOLERANCE = 1.05
_VERIFICATION_CLUSTER_MAX_GAP_M = 0.25
_VERIFICATION_CLUSTER_MIN_SIZE = 2
_VERIFICATION_MAX_RAY_SKEW_MS = 50.0
_VERIFICATION_MAX_AGE_MS = 200.0
_VERIFICATION_NEAR_RANGE_M = 1.0


class ReplayProvider:
    """기존 합성 장면을 순서대로 재생하고 독립 검증 장면을 제공한다."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        root = Path(data_dir) if data_dir is not None else _DEFAULT_DATA
        audit = json.loads((root / "audit.json").read_text(encoding="utf-8"))
        payload = (root / "scenes.jsonl").read_bytes()
        if hashlib.sha256(payload).hexdigest() != audit["scenes_jsonl_sha256"]:
            raise ValueError("합성 장면 기록의 SHA-256이 감사 기록과 일치하지 않습니다")
        self._records = tuple(json.loads(line) for line in payload.splitlines() if line.strip())
        if not self._records:
            raise ValueError("재생할 합성 장면이 없습니다")
        self._tolerance = float(audit["config"]["timing_span_tolerance_ratio"])
        self._model_id = self._records[0]["vision_frame"]["model_id"]

    def session(self) -> dict:
        verification_scenes = [
            {"id": scene_id, "label": label}
            for scene_id, (_, label) in _VERIFICATION_SCENES.items()
        ]
        return {
            "frame_count": len(self._records),
            "source_label": _REPLAY_LABEL,
            "model_id": self._model_id,
            "data_kind": "synthetic_replay",
            "scenes_note": "독립 합성 장면 모음이며 연속 촬영 영상이나 실제 센서 측정이 아닙니다.",
            "verification_scene": verification_scenes[0].copy(),
            "verification_scenes": verification_scenes,
        }

    def snapshot(self, index: int) -> dict:
        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError("장면 번호는 정수여야 합니다")
        if index < 0 or index >= len(self._records):
            raise IndexError("장면 번호가 재생 범위를 벗어났습니다")
        record = self._records[index]
        spec = dict(record["spec"])
        for key in ("object_rgb", "wall_rgb", "floor_rgb"):
            spec[key] = tuple(spec[key])
        scene = render_scene(SyntheticSceneSpec(**spec))
        image_hash = hashlib.sha256(scene.image_rgb.tobytes()).hexdigest()
        if image_hash != record["image_rgb_bytes_sha256"]:
            raise ValueError("복원한 합성 이미지가 원본 YOLO 입력과 일치하지 않습니다")

        scan_ref = record["raw_scan_ref"]
        ranges = tuple(float(value) for value in record["raw_scan_ranges_m"])
        if (
            len(ranges) != scan_ref["ray_count"]
            or ranges_sha256(ranges) != scan_ref["ranges_sha256"]
        ):
            raise ValueError("합성 LiDAR 원본 범위의 해시가 일치하지 않습니다")
        scan = LaserScanSample(
            session_id=scan_ref["session_id"],
            scan_id=scan_ref["scan_id"],
            frame_id=scan_ref["frame_id"],
            stamp_first_ray_ns=scan_ref["stamp_first_ray_ns"],
            time_domain=TimeDomain(scan_ref["time_domain"]),
            angle_min_rad=scan_ref["angle_min_rad"],
            angle_increment_rad=scan_ref["angle_increment_rad"],
            time_increment_s=scan_ref["time_increment_s"],
            scan_time_s=scan_ref["scan_time_s"],
            range_min_m=scan_ref["range_min_m"],
            range_max_m=scan_ref["range_max_m"],
            ranges_m=ranges,
        )
        normalized = normalize_scan(scan, span_tolerance_ratio=self._tolerance)
        return {
            "index": index,
            "frame_count": len(self._records),
            "scene_id": record["audit"]["scene_id"],
            "session_id": record["audit"]["session_id"],
            "split": record["split"],
            "source_label": _REPLAY_LABEL,
            "calibration_id": record["calibration"]["calibration_id"],
            "calibration_validated": record["calibration"]["is_validated"],
            **_observation_payload(
                scan,
                normalized,
                scene.image_rgb,
                vision=record["vision_frame"],
                candidates=record["candidates"],
                objects=record["rule_outputs"],
            ),
        }

    def verification_snapshot(self, scene_id: str = _VERIFICATION_SCENE.scene_id) -> dict:
        """독립 합성 관측에서 기존 대응·경고·구간 집계 규칙을 실행한다."""
        spec, label = _VERIFICATION_SCENES[scene_id]
        scene = render_scene(spec)
        scan = scene.scan
        normalized = normalize_scan(scan, span_tolerance_ratio=_VERIFICATION_TIMING_TOLERANCE)
        detections = ()
        if scene_id == _BELOW_PLANE_SCENE.scene_id:
            # 합성 도식의 상자를 모의 관측 입력으로만 쓴다. 거리와 방향은 전달하지 않는다.
            detections = (
                VisionDetection(
                    detection_id="synthetic-low-box",
                    class_id=0,
                    class_name="obstacle",
                    confidence=1.0,
                    bbox_xyxy_px=scene.truth.bbox_xyxy_px,
                ),
            )
        frame = VisionDetectionFrame(
            session_id=scan.session_id,
            frame_id=spec.scene_id,
            camera_optical_frame=scene.calibration.target_frame,
            stamp_ns=scene.camera_stamp_ns,
            time_domain=scan.time_domain,
            image_size_px=scene.calibration.image_size_px,
            model_id="synthetic-fixture",
            detections=detections,
            calibration_id=scene.calibration.calibration_id,
        )
        association = associate(
            normalized,
            frame,
            scene.calibration,
            max_gap_m=_VERIFICATION_CLUSTER_MAX_GAP_M,
            min_cluster_size=_VERIFICATION_CLUSTER_MIN_SIZE,
            max_ray_skew_ms=_VERIFICATION_MAX_RAY_SKEW_MS,
            max_observation_age_ms=_VERIFICATION_MAX_AGE_MS,
            now_lidar_ns=normalized.scan_end_ns,
            clock_offset_camera_minus_lidar_ns=0,
            tf_available=bool(detections),
            static_scene_only=True,
        )
        clusters = {item.cluster.cluster_id: item.cluster for item in association.clusters}
        objects = [
            apply_conservative_rules(
                candidate,
                frame=frame,
                clusters=clusters,
                now_lidar_clock_ns=normalized.scan_end_ns,
                clock_offset_camera_minus_lidar_ns=0,
                max_age_ms=_VERIFICATION_MAX_AGE_MS,
                near_range_m=_VERIFICATION_NEAR_RANGE_M,
            ).to_dict()
            for candidate in association.candidates
        ]
        vision = frame.to_dict()
        vision["model_id"] = None
        if detections:
            vision["detection_source"] = "synthetic_fixture"
            # 1.0은 형식상 필요한 입력이며 실제 모델 신뢰도로 노출하지 않는다.
            for detection in vision["detections"]:
                detection["confidence"] = None
        return {
            "index": 0,
            "frame_count": 1,
            "scene_id": spec.scene_id,
            "session_id": scan.session_id,
            "split": "verification",
            "data_kind": "synthetic_verification",
            "source_label": label,
            "calibration_id": scene.calibration.calibration_id,
            "calibration_validated": scene.calibration.is_validated,
            **_observation_payload(
                scan,
                normalized,
                scene.image_rgb,
                vision=vision,
                candidates=[candidate.to_dict() for candidate in association.candidates],
                objects=objects,
            ),
        }


def _observation_payload(
    scan: LaserScanSample,
    normalized: NormalizedScan,
    image_rgb: object,
    *,
    vision: dict,
    candidates: list[dict],
    objects: list[dict],
) -> dict:
    rays = [
        {
            "index": i,
            "angle_rad": angle,
            "range_m": distance,
            "stamp_ns": str(normalized.ray_stamps_ns[i]) if normalized.ray_stamps_ns else None,
            "valid": distance is not None,
            "status": normalized.status[i].value,
        }
        for i, (angle, distance) in enumerate(
            zip(normalized.angles_rad, normalized.ranges_m, strict=True)
        )
    ]
    from PIL import Image

    image_bytes = io.BytesIO()
    Image.fromarray(image_rgb).save(image_bytes, format="PNG")
    encoded_png = base64.b64encode(image_bytes.getvalue()).decode("ascii")
    risk_sectors = build_risk_sectors(
        normalized, (FusedObject.from_dict(item) for item in objects)
    )
    objects = copy.deepcopy(objects)
    candidates = copy.deepcopy(candidates)
    # JavaScript number로 nanosecond 정수가 반올림되지 않도록 문자열로 직렬화한다.
    for item in [*objects, *candidates]:
        for key in ("stamp_ns", "expires_at_ns"):
            if item.get(key) is not None:
                item[key] = str(item[key])
    camera = {
        "width": vision["image_size_px"][0],
        "height": vision["image_size_px"][1],
        "image_data_uri": "data:image/png;base64," + encoded_png,
        "model_id": vision["model_id"],
        "detections": copy.deepcopy(vision["detections"]),
    }
    if "detection_source" in vision:
        camera["detection_source"] = vision["detection_source"]
    return {
        "timestamps": {
            "camera_capture_ns": str(vision["stamp_ns"]),
            "scan_first_ray_ns": str(normalized.stamp_first_ray_ns),
            "scan_end_ns": str(normalized.scan_end_ns),
            "time_domain": vision["time_domain"],
        },
        "camera": camera,
        "lidar": {
            "frame_id": scan.frame_id,
            "range_min_m": scan.range_min_m,
            "range_max_m": scan.range_max_m,
            "ray_count": scan.ray_count,
            "valid_count": normalized.valid_count,
            "invalid_count": scan.ray_count - normalized.valid_count,
            "timing_quality": normalized.timing_quality.value,
            "rays": rays,
        },
        "fusion": {"candidates": candidates, "objects": objects},
        "risk_sectors": risk_sectors,
        "summary": {
            "warning_count": sum(item["decision"] == "WARNING" for item in objects),
            "hold_count": sum(item["decision"] == "UNKNOWN" for item in objects),
            "fused_count": sum(item["status"] == "confirmed_fused" for item in objects),
            "camera_only_count": sum(item["status"] == "camera_only" for item in objects),
            "lidar_only_count": sum(item["status"] == "lidar_only" for item in objects),
        },
    }
