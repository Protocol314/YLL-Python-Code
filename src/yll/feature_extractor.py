"""관측 후보의 고정 순서 특징. 정답이나 객체 거리 확정을 생성하지 않는다."""

from __future__ import annotations

import statistics
from typing import TYPE_CHECKING

from .types import FeatureVector, FusionCandidate, FusionStatus, VisionDetectionFrame

if TYPE_CHECKING:
    from .association import AssociationResult


def extract_features(
    frame: VisionDetectionFrame,
    candidate: FusionCandidate,
    association: AssociationResult,
    *,
    class_vocabulary: tuple[str, ...],
) -> FeatureVector:
    """영상 후보의 관측만 추출한다. 거리값은 박스에 투영된 반사 후보의 값이다."""
    if (
        not class_vocabulary
        or len(set(class_vocabulary)) != len(class_vocabulary)
        or "other" in class_vocabulary
    ):
        raise ValueError("class_vocabulary must be unique and cannot contain reserved 'other'")
    if candidate not in association.candidates:
        raise ValueError("candidate is not part of the association result")
    if candidate.session_id != frame.session_id or candidate.camera_detection_id is None:
        raise ValueError("candidate must reference a detection in the frame's session")
    detections = [d for d in frame.detections if d.detection_id == candidate.camera_detection_id]
    if len(detections) != 1:
        raise ValueError("candidate detection not present in frame")
    detection = detections[0]
    x1, y1, x2, y2 = detection.bbox_xyxy_px
    width, height = frame.image_size_px
    features: dict[str, float | None] = {
        f"class:{name}": float(detection.class_name == name) for name in class_vocabulary
    }
    features["class:other"] = float(detection.class_name not in class_vocabulary)
    features.update(
        {
            "vision_confidence": detection.confidence,
            "bbox_cx": (x1 + x2) / (2 * width),
            "bbox_cy": (y1 + y2) / (2 * height),
            "bbox_width": (x2 - x1) / width,
            "bbox_height": (y2 - y1) / height,
        }
    )
    # 시간/보정 게이트에 실패하면 0개 관측과 구분하여 결측 처리한다.
    usable = candidate.status is not FusionStatus.STALE and candidate.tf_available
    cluster_indices = {
        index
        for item in association.clusters
        if item.cluster.cluster_id in candidate.lidar_cluster_ids
        for index in item.ray_indices
    }
    hits = (
        [
            ray.range_m
            for ray in association.projected_rays
            if ray.ray_index in cluster_indices
            and x1 <= ray.pixel_xy[0] < x2
            and y1 <= ray.pixel_xy[1] < y2
        ]
        if usable
        else []
    )
    features.update(
        {
            "projected_hit_count": float(len(hits)) if usable else None,
            "projected_nearest_range_m": min(hits) if hits else None,
            "projected_median_range_m": statistics.median(hits) if hits else None,
            "projected_range_spread_m": max(hits) - min(hits) if hits else None,
            "pair_skew_ms": candidate.pair_skew_ms if usable else None,
        }
    )
    return FeatureVector(
        sample_id=f"{frame.session_id}:{frame.frame_id}:{detection.detection_id}",
        feature_order_version="synthetic-candidate-v1",
        features=features,
        masks={name: value is not None for name, value in features.items()},
        label=None,
    )
