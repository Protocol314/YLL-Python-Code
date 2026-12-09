"""합성 장면 독립 정답과 실제 영상 검출을 보수적으로 결합한다.

YOLO 결과는 정답이 아니다. IoU 조건을 만족하는 관계가 양쪽에서 유일할 때만
장면 생성자가 제공한 독립 위험 라벨을 특징에 붙인다. 나머지 검출과 미검출은
감사 기록과 독립 센서 후보에 남긴다. 이 단계는 대응 거리나 안전 판단을 확정하지 않는다.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .association import AssociationResult, associate
from .feature_extractor import extract_features
from .lidar.preprocess import NormalizedScan
from .training import TrainingExample
from .types import (
    BlindSpotType,
    CalibrationRecord,
    FeatureLabel,
    VisionDetectionFrame,
)


@dataclass(frozen=True)
class GroundTruthObject:
    """장면 생성 기하와 별도 정답에서 온 객체; 검출 결과를 복사하지 않는다."""

    object_id: str
    physical_object_id: str
    bbox_xyxy_px: tuple[float, float, float, float]
    is_true_hazard: bool


@dataclass(frozen=True)
class HybridFrameResult:
    """전체 후보와 학습 가능한 유일 대응 및 미검출·불명확 검출의 감사 기록."""

    association: AssociationResult
    examples: tuple[TrainingExample, ...]
    audit: dict[str, Any]


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)


def adapt_frame(
    scan: NormalizedScan,
    frame: VisionDetectionFrame,
    calibration: CalibrationRecord | None,
    ground_truth: Sequence[GroundTruthObject],
    *,
    scene_id: str,
    iou_threshold: float,
    association_config: Mapping[str, Any],
    class_vocabulary: tuple[str, ...] = ("obstacle", "person"),
) -> HybridFrameResult:
    """객체 정답과 검출을 1:1로 연결해 학습 예제·전체 후보·미검출 기록을 반환.

    여러 정답이나 예측과 임계값 이상 겹치는 관계는 전부 미확정으로 남긴다.
    가려짐 등으로 IoU 임계값을 밑도는 정답은 미검출로 집계하며 이를 정상 검출로
    보정하거나, 미매칭 예측을 음성 정답으로 간주하지 않는다.
    """
    if not isinstance(scene_id, str) or not scene_id:
        raise ValueError("scene_id must be a nonempty string")
    if (
        isinstance(iou_threshold, bool)
        or not math.isfinite(iou_threshold)
        or not 0 < iou_threshold <= 1
    ):
        raise ValueError("iou_threshold must be finite and in (0, 1]")
    object_ids: set[str] = set()
    physical_ids: set[str] = set()
    width, height = frame.image_size_px
    for gt in ground_truth:
        if not isinstance(gt, GroundTruthObject):
            raise ValueError("ground_truth must contain GroundTruthObject entries")
        if (
            not isinstance(gt.object_id, str)
            or not gt.object_id
            or not isinstance(gt.physical_object_id, str)
            or not gt.physical_object_id
        ):
            raise ValueError("ground truth object identifiers must be nonempty strings")
        if gt.object_id in object_ids or gt.physical_object_id in physical_ids:
            raise ValueError(
                "ground truth object and physical identifiers must be unique per frame"
            )
        object_ids.add(gt.object_id)
        physical_ids.add(gt.physical_object_id)
        if not isinstance(gt.is_true_hazard, bool):
            raise ValueError("ground truth hazard must be a bool")
        if len(gt.bbox_xyxy_px) != 4 or not all(math.isfinite(v) for v in gt.bbox_xyxy_px):
            raise ValueError("ground truth box must contain four finite coordinates")
        x1, y1, x2, y2 = gt.bbox_xyxy_px
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("ground truth box must be nonempty and inside the original image")

    association = associate(scan, frame, calibration, **dict(association_config))
    by_detection = {
        candidate.camera_detection_id: candidate
        for candidate in association.candidates
        if candidate.camera_detection_id is not None
    }
    # 이분 그래프에서 차수가 양쪽 모두 1인 연결만 라벨링한다.
    det_to_gt: dict[str, list[int]] = {}
    gt_to_det: dict[int, list[str]] = {i: [] for i in range(len(ground_truth))}
    for detection in frame.detections:
        overlaps = [
            i
            for i, gt in enumerate(ground_truth)
            if _iou(detection.bbox_xyxy_px, gt.bbox_xyxy_px) >= iou_threshold
        ]
        det_to_gt[detection.detection_id] = overlaps
        for i in overlaps:
            gt_to_det[i].append(detection.detection_id)

    matched_gts: list[str] = []
    matched_detection_ids: list[str] = []
    unmatched_detection_ids: list[str] = []
    ambiguous_detection_ids: list[str] = []
    examples: list[TrainingExample] = []
    for detection in frame.detections:
        det_id = detection.detection_id
        overlaps = det_to_gt[det_id]
        if not overlaps:
            unmatched_detection_ids.append(det_id)
            continue
        if len(overlaps) != 1 or len(gt_to_det[overlaps[0]]) != 1:
            ambiguous_detection_ids.append(det_id)
            continue
        gt = ground_truth[overlaps[0]]
        vector = extract_features(
            frame, by_detection[det_id], association, class_vocabulary=class_vocabulary
        )
        label = FeatureLabel(
            is_true_hazard=gt.is_true_hazard,
            is_valid_association=None,
            blind_spot_type=BlindSpotType.UNKNOWN,
        )
        examples.append(
            TrainingExample(
                frame.session_id, scene_id, gt.physical_object_id, replace(vector, label=label)
            )
        )
        matched_gts.append(gt.object_id)
        matched_detection_ids.append(det_id)

    gt_missed = [gt.object_id for i, gt in enumerate(ground_truth) if not gt_to_det[i]]
    gt_ambiguous = [
        gt.object_id
        for i, gt in enumerate(ground_truth)
        if gt_to_det[i] and gt.object_id not in matched_gts
    ]
    return HybridFrameResult(
        association=association,
        examples=tuple(examples),
        audit={
            "session_id": frame.session_id,
            "scene_id": scene_id,
            "frame_id": frame.frame_id,
            "matched_gt_ids": matched_gts,
            "matched_detection_ids": matched_detection_ids,
            "gt_missed_ids": gt_missed,
            "ambiguous_gt_ids": gt_ambiguous,
            "unmatched_detection_ids": unmatched_detection_ids,
            "ambiguous_detection_ids": ambiguous_detection_ids,
            "camera_candidate_statuses": {k: v.status.value for k, v in by_detection.items()},
            "lidar_cluster_count": len(association.clusters),
        },
    )
