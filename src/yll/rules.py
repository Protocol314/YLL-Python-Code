"""보수적인 후보별 경고 규칙. 학습 모델이나 네트워크에 의존하지 않는다.

이 모듈은 투영 겹침만으로 대응을 확정하지 않는다. LiDAR-only 후보는 영상 후보와
별도로 출력되어야 한다. 모든 임계값은 호출자가 설정에서 전달해야 한다.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from .types import (
    Decision,
    FusedObject,
    FusionCandidate,
    FusionStatus,
    LidarCluster,
    RangeSource,
    ReasonCode,
    SourceFlag,
    VisionDetectionFrame,
)

_NS_PER_MS = 1_000_000


def apply_conservative_rules(
    candidate: FusionCandidate,
    *,
    frame: VisionDetectionFrame | None,
    clusters: Mapping[str, LidarCluster],
    now_lidar_clock_ns: int,
    clock_offset_camera_minus_lidar_ns: int | None,
    now_camera_clock_ns: int | None = None,
    max_age_ms: float,
    near_range_m: float,
    model_score: float | None = None,
    model_id: str | None = None,
) -> FusedObject:
    """후보를 출력 계약으로 변환한다. 모델 점수는 경고를 해제하지 않는다.

    ``now_lidar_clock_ns``는 LiDAR 시계의 현재 시각이다. 영상 시계 오프셋을 모르면
    영상 관측을 최신으로 판단하지 않고 STALE로 내린다. 스캔 또는 영상 입력이 빠졌을 때
    독립 센서 관측을 공급하는 책임은 호출자에게 있다.
    """
    if not math.isfinite(max_age_ms) or max_age_ms < 0:
        raise ValueError("max_age_ms must be finite and non-negative")
    if not math.isfinite(near_range_m) or near_range_m <= 0:
        raise ValueError("near_range_m must be finite and positive")
    if model_score is not None and (
        isinstance(model_score, bool)
        or not isinstance(model_score, (float, int))
        or not math.isfinite(model_score)
        or not 0 <= model_score <= 1
    ):
        # 모델 실패·손상 출력은 경고 경로를 중단하지 않는다.
        model_score, model_id = None, None
    if candidate.status is FusionStatus.CONFIRMED_FUSED:
        raise ValueError("confirmed associations require independent validated evidence")

    detection = None
    if candidate.camera_detection_id is not None:
        if (frame is None or candidate.session_id != frame.session_id
                or candidate.time_domain is not frame.time_domain):
            raise ValueError("camera frame missing or from a different session or time domain")
        detection = next(
            (d for d in frame.detections if d.detection_id == candidate.camera_detection_id), None
        )
        if detection is None or candidate.stamp_ns != frame.stamp_ns:
            raise ValueError("candidate camera detection or capture timestamp does not match frame")
    resolved = []
    for cluster_id in candidate.lidar_cluster_ids:
        cluster = clusters.get(cluster_id)
        if (cluster is None or cluster.cluster_id != cluster_id
                or cluster.session_id != candidate.session_id
                or cluster.time_domain is not candidate.time_domain):
            raise ValueError("candidate cluster missing or from a different session or time domain")
        resolved.append(cluster)
    if candidate.status is FusionStatus.LIDAR_ONLY and candidate.stamp_ns != resolved[0].stamp_ns:
        raise ValueError("candidate timestamp does not match cluster acquisition timestamp")

    flags = ((SourceFlag.CAMERA,) if detection else ()) + ((SourceFlag.LIDAR,) if resolved else ())
    reasons = list(candidate.reason_codes)
    status = candidate.status
    unknown_clock = detection is not None and clock_offset_camera_minus_lidar_ns is None
    reference_stamp = candidate.stamp_ns
    if detection is not None and not unknown_clock:
        reference_stamp -= clock_offset_camera_minus_lidar_ns  # type: ignore[operator]
    if unknown_clock:
        # 별도 카메라 시계가 없으면 필수 계약인 관측 나이를 산출할 수 없다.
        if now_camera_clock_ns is None or now_camera_clock_ns < candidate.stamp_ns:
            raise ValueError("camera clock required to report age when clock offset is unknown")
        age = (now_camera_clock_ns - candidate.stamp_ns) / _NS_PER_MS
        status = FusionStatus.STALE
        reasons.append(ReasonCode.TIME_SKEW_EXCEEDED)
    else:
        if reference_stamp > now_lidar_clock_ns:
            raise ValueError("observation acquisition timestamp is in the future")
        age = (now_lidar_clock_ns - reference_stamp) / _NS_PER_MS
        if age > max_age_ms:
            status = FusionStatus.STALE
            reasons.append(ReasonCode.EXPIRED)

    measured = None
    bearing = None
    range_source = RangeSource.UNKNOWN
    cluster_id = resolved[0].cluster_id if len(resolved) == 1 else None
    decision = Decision.UNKNOWN
    if status is FusionStatus.LIDAR_ONLY:
        cluster = resolved[0]
        measured = cluster.nearest_range_m
        # 군집 시작과 끝의 원형 중간 방향이다. 최단 거리 광선의 방향은 아니다.
        bearing = math.atan2(
            math.sin(cluster.bearing_start_rad) + math.sin(cluster.bearing_end_rad),
            math.cos(cluster.bearing_start_rad) + math.cos(cluster.bearing_end_rad),
        )
        range_source = RangeSource.LIDAR_MEASURED
        if measured <= near_range_m:
            decision = Decision.WARNING
            reasons.append(ReasonCode.VALID_LIDAR_OBSTACLE)
    elif status in (FusionStatus.CAMERA_ONLY, FusionStatus.AMBIGUOUS):
        # 영상만으로 거리를 만들어내지 않으며, 애매한 대응도 경고 후보로 보존한다.
        decision = Decision.WARNING
        if not reasons:
            reasons.append(ReasonCode.NO_VALID_LIDAR_ASSOCIATION)
    if status is FusionStatus.STALE and not reasons:
        reasons.append(ReasonCode.EXPIRED)

    return FusedObject(
        session_id=candidate.session_id,
        object_id=candidate.candidate_id,
        frame_id=frame.camera_optical_frame if detection and frame else resolved[0].frame_id,
        stamp_ns=candidate.stamp_ns,
        time_domain=candidate.time_domain,
        camera_detection_id=candidate.camera_detection_id,
        lidar_cluster_id=cluster_id,
        status=status,
        reason_codes=tuple(dict.fromkeys(reasons)),
        source_flags=flags,
        class_name=detection.class_name if detection else None,
        risk_score=None if status is FusionStatus.STALE else model_score,
        score_is_calibrated=False,
        measured_range_m=measured,
        estimated_range_m=None,
        range_source=range_source,
        range_std_m=None,
        bearing_laser_rad=bearing,
        bearing_camera_rad=None,
        observation_age_ms=age,
        pair_skew_ms=candidate.pair_skew_ms,
        calibration_id=candidate.calibration_id,
        model_id=None if status is FusionStatus.STALE else model_id,
        expires_at_ns=candidate.stamp_ns + round(max_age_ms * _NS_PER_MS),
        decision=decision,
    )
