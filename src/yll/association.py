"""LiDAR 군집과 영상의 보수적인 대응 후보. 실측을 바꾸거나 대응을 확정하지 않는다."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from .geometry import ProjectedRay, project_scan
from .lidar.preprocess import NormalizedScan, wrap_angle
from .types import (
    CalibrationRecord,
    FusionCandidate,
    FusionStatus,
    LidarCluster,
    ReasonCode,
    TimeDomain,
    VisionDetectionFrame,
)

_NS_PER_MS = 1_000_000


@dataclass(frozen=True)
class ClusterRays:
    cluster: LidarCluster
    ray_indices: tuple[int, ...]


@dataclass(frozen=True)
class AssociationResult:
    clusters: tuple[ClusterRays, ...]
    candidates: tuple[FusionCandidate, ...]
    projected_rays: tuple[ProjectedRay, ...]


def cluster_scan(
    scan: NormalizedScan, *, max_gap_m: float, min_cluster_size: int, circular: bool = False
) -> tuple[ClusterRays, ...]:
    """인접 유효 광선 사이 2D 끝점 거리를 사용한다. 작은 군집도 노이즈로 보존한다.

    circular=True는 등각 전주 스캔에서만 유효하다. 누락 광선은 군집을 끊는다.
    """
    if not math.isfinite(max_gap_m) or max_gap_m < 0:
        raise ValueError("max_gap_m must be finite and nonnegative")
    if (
        isinstance(min_cluster_size, bool)
        or not isinstance(min_cluster_size, int)
        or min_cluster_size < 1
    ):
        raise ValueError("min_cluster_size must be a positive integer")
    n = len(scan.ranges_m)
    if circular:
        if n < 3:
            raise ValueError("circular scan requires at least three rays")
        steps = [wrap_angle(scan.angles_rad[i + 1] - scan.angles_rad[i]) for i in range(n - 1)]
        if any(not math.isclose(s, steps[0], rel_tol=1e-6, abs_tol=1e-9) for s in steps):
            raise ValueError("circular scan must have uniformly spaced rays")
        if not math.isclose(abs(steps[0]) * n, 2 * math.pi, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError("circular scan must cover one full revolution")

    def close(a: int, b: int) -> bool:
        ra, rb = scan.ranges_m[a], scan.ranges_m[b]
        if ra is None or rb is None:
            return False
        aa, ab = scan.angles_rad[a], scan.angles_rad[b]
        return (
            math.hypot(ra * math.cos(aa) - rb * math.cos(ab), ra * math.sin(aa) - rb * math.sin(ab))
            <= max_gap_m
        )

    groups: list[list[int]] = []
    for i, distance in enumerate(scan.ranges_m):
        if distance is None:
            continue
        if groups and groups[-1][-1] == i - 1 and close(i - 1, i):
            groups[-1].append(i)
        else:
            groups.append([i])
    if circular and len(groups) > 1 and groups[0][0] == 0 and groups[-1][-1] == n - 1:
        if close(n - 1, 0):
            groups[0] = groups[-1] + groups[0]
            groups.pop()

    result: list[ClusterRays] = []
    for ordinal, indices in enumerate(groups):
        values = [scan.ranges_m[i] for i in indices]
        distances = [r for r in values if r is not None]
        representative = indices[len(indices) // 2]
        measured_stamp = scan.ray_stamps_ns is not None
        stamp = scan.ray_stamps_ns[representative] if measured_stamp else scan.stamp_first_ray_ns
        cluster = LidarCluster(
            session_id=scan.session_id,
            scan_id=scan.scan_id,
            cluster_id=f"{scan.scan_id}:cluster:{ordinal}",
            frame_id=scan.frame_id,
            stamp_ns=stamp,
            time_domain=scan.time_domain,
            timing_quality=measured_stamp,
            ray_index_start=indices[0],
            ray_index_end=indices[-1],
            valid_return_count=len(indices),
            bearing_start_rad=scan.angles_rad[indices[0]],
            bearing_end_rad=scan.angles_rad[indices[-1]],
            nearest_range_m=min(distances),
            median_range_m=statistics.median(distances),
            range_spread_m=max(distances) - min(distances),
            is_noise=len(indices) < min_cluster_size,
        )
        result.append(ClusterRays(cluster=cluster, ray_indices=tuple(indices)))
    return tuple(result)


def associate(
    scan: NormalizedScan,
    frame: VisionDetectionFrame,
    calibration: CalibrationRecord | None,
    *,
    max_gap_m: float,
    min_cluster_size: int,
    max_ray_skew_ms: float,
    max_observation_age_ms: float,
    now_lidar_ns: int,
    clock_offset_camera_minus_lidar_ns: int | None,
    tf_available: bool = True,
    static_scene_only: bool = False,
    circular: bool = False,
) -> AssociationResult:
    """기하 겹침은 언제나 모호한 후보다. 모든 LiDAR 군집은 별도 물리 관측으로 보존한다.

    시계 도메인, 오프셋, 취득 연령, 광선별 시차, 보정 ID/좌표계/해상도를 검사한다.
    합성 보정으로 후보 계산은 가능하나 현장 검증 증거가 아니다.
    광선별 시각이 없을 때 명시적인 정적 장면에서도 스캔 전체 구간을 시차 검사한다.
    """
    for name, value in (
        ("max_ray_skew_ms", max_ray_skew_ms),
        ("max_observation_age_ms", max_observation_age_ms),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if isinstance(now_lidar_ns, bool) or not isinstance(now_lidar_ns, int) or now_lidar_ns < 0:
        raise ValueError("now_lidar_ns must be a nonnegative integer")
    if clock_offset_camera_minus_lidar_ns is not None and (
        isinstance(clock_offset_camera_minus_lidar_ns, bool)
        or not isinstance(clock_offset_camera_minus_lidar_ns, int)
    ):
        raise ValueError("clock offset must be integer nanoseconds or None")
    if scan.session_id != frame.session_id:
        raise ValueError("scan and frame session mismatch")
    clusters = cluster_scan(
        scan, max_gap_m=max_gap_m, min_cluster_size=min_cluster_size, circular=circular
    )
    age_limit = max_observation_age_ms * _NS_PER_MS
    skew_limit = max_ray_skew_ms * _NS_PER_MS
    scan_stale = (
        scan.scan_end_ns > now_lidar_ns or now_lidar_ns - scan.stamp_first_ray_ns > age_limit
    )
    camera_time = (
        None
        if clock_offset_camera_minus_lidar_ns is None
        else (frame.stamp_ns - clock_offset_camera_minus_lidar_ns)
    )
    reasons: list[ReasonCode] = []
    if camera_time is None or frame.time_domain != scan.time_domain:
        reasons.append(ReasonCode.TIME_SKEW_EXCEEDED)
    elif camera_time < 0 or camera_time > now_lidar_ns or now_lidar_ns - camera_time > age_limit:
        reasons.append(ReasonCode.EXPIRED)
    if scan_stale:
        reasons.append(ReasonCode.EXPIRED)
    if camera_time is not None and (
        camera_time < scan.stamp_first_ray_ns - skew_limit
        or camera_time > scan.scan_end_ns + skew_limit
    ):
        reasons.append(ReasonCode.TIME_SKEW_EXCEEDED)
    if scan.ray_stamps_ns is None:
        if (
            not static_scene_only
            or camera_time is None
            or max(abs(camera_time - scan.stamp_first_ray_ns), abs(camera_time - scan.scan_end_ns))
            > skew_limit
        ):
            reasons.append(ReasonCode.TIME_SKEW_EXCEEDED)
    if not tf_available:
        reasons.append(ReasonCode.TF_UNAVAILABLE)
    if (
        calibration is None
        or frame.calibration_id != calibration.calibration_id
        or (not calibration.is_synthetic and not calibration.is_validated)
        or (calibration.is_synthetic and scan.time_domain is not TimeDomain.SIM_TIME)
    ):
        reasons.append(ReasonCode.CALIBRATION_INVALID)
    elif (
        scan.frame_id != calibration.source_frame
        or frame.camera_optical_frame != calibration.target_frame
        or frame.image_size_px != calibration.image_size_px
    ):
        reasons.append(ReasonCode.CALIBRATION_INVALID)
    reasons_tuple = tuple(dict.fromkeys(reasons))
    all_projected = (
        ()
        if reasons_tuple
        else project_scan(
            scan,
            calibration,
            camera_frame=frame.camera_optical_frame,
            image_size_px=frame.image_size_px,
        )
    )
    cluster_for_ray = {i: item.cluster.cluster_id for item in clusters for i in item.ray_indices}
    candidates: list[FusionCandidate] = []
    for det in frame.detections:
        x1, y1, x2, y2 = det.bbox_xyxy_px
        inside = [p for p in all_projected if x1 <= p.pixel_xy[0] < x2 and y1 <= p.pixel_xy[1] < y2]
        valid = [
            p for p in inside if p.stamp_ns is None or abs(p.stamp_ns - camera_time) <= skew_limit
        ]
        ids = tuple(dict.fromkeys(cluster_for_ray[p.ray_index] for p in valid))
        if reasons_tuple:
            status, why = FusionStatus.STALE, reasons_tuple
        elif inside and not valid:
            status, why = FusionStatus.STALE, (ReasonCode.TIME_SKEW_EXCEEDED,)
        elif ids:
            status, why = FusionStatus.AMBIGUOUS, (ReasonCode.BACKGROUND_RETURN_SUSPECTED,)
        else:
            status, why = FusionStatus.CAMERA_ONLY, (ReasonCode.NO_VALID_LIDAR_ASSOCIATION,)
        skew = (
            None
            if not valid
            else max(
                (
                    abs(p.stamp_ns - camera_time)
                    if p.stamp_ns is not None
                    else max(
                        abs(scan.stamp_first_ray_ns - camera_time),
                        abs(scan.scan_end_ns - camera_time),
                    )
                )
                / _NS_PER_MS
                for p in valid
            )
        )
        candidates.append(
            FusionCandidate(
                session_id=frame.session_id,
                candidate_id=f"{frame.frame_id}:camera:{det.detection_id}",
                stamp_ns=frame.stamp_ns,
                time_domain=frame.time_domain,
                camera_detection_id=det.detection_id,
                lidar_cluster_ids=ids,
                status=status,
                reason_codes=why,
                pair_skew_ms=skew,
                tf_available=tf_available,
                calibration_id=None if calibration is None else calibration.calibration_id,
            )
        )
    for item in clusters:
        c = item.cluster
        candidates.append(
            FusionCandidate(
                session_id=scan.session_id,
                candidate_id=f"{c.cluster_id}:lidar",
                stamp_ns=c.stamp_ns,
                time_domain=scan.time_domain,
                camera_detection_id=None,
                lidar_cluster_ids=(c.cluster_id,),
                status=FusionStatus.STALE if scan_stale else FusionStatus.LIDAR_ONLY,
                reason_codes=(ReasonCode.EXPIRED,) if scan_stale else (),
                pair_skew_ms=None,
                tf_available=tf_available,
                calibration_id=None,
            )
        )
    # 시간 게이트 밖 광선은 특징 추출에 전달하지 않는다.
    projected = tuple(
        p
        for p in all_projected
        if p.stamp_ns is None or abs(p.stamp_ns - camera_time) <= skew_limit
    )
    return AssociationResult(
        clusters=clusters, candidates=tuple(candidates), projected_rays=projected
    )
