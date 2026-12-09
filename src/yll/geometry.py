"""이상적인 2D 광선 끝점의 영상 투영. 대응 확정이나 거리 추정은 하지 않는다.

픽셀은 검출에 사용된 원본 크기의 영상 좌표다. 보정 영상이면 ``camera_matrix``는
해당 보정 영상의 K여야 하며 왜곡은 다시 적용하지 않는다. 동적 장면의 움직임 보상은
구현하지 않았으므로 광선 시각을 보존해 호출자가 별도로 시간 게이트를 적용해야 한다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .lidar.preprocess import NormalizedScan
from .types import CalibrationRecord, DistortionModel


@dataclass(frozen=True)
class ProjectedRay:
    ray_index: int
    stamp_ns: int | None
    range_m: float
    pixel_xy: tuple[float, float]
    camera_depth_m: float
    calibration_id: str


def _distort(x: float, y: float, calibration: CalibrationRecord) -> tuple[float, float]:
    if calibration.images_rectified:
        return x, y
    d = calibration.distortion_coeffs
    r2 = x * x + y * y
    if calibration.distortion_model is DistortionModel.EQUIDISTANT:
        r = math.sqrt(r2)
        if r == 0:
            return x, y
        theta = math.atan(r)
        t2 = theta * theta
        scale = theta * (1 + d[0] * t2 + d[1] * t2**2 + d[2] * t2**3 + d[3] * t2**4) / r
        return x * scale, y * scale
    k1, k2, p1, p2, k3 = d[:5]
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    if calibration.distortion_model is DistortionModel.RATIONAL_POLYNOMIAL:
        denominator = 1 + d[5] * r2 + d[6] * r2**2 + d[7] * r2**3
        if denominator == 0:
            return math.nan, math.nan
        radial /= denominator
    return (
        x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
        y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
    )


def project_scan(
    scan: NormalizedScan,
    calibration: CalibrationRecord,
    *,
    camera_frame: str,
    image_size_px: tuple[int, int],
) -> tuple[ProjectedRay, ...]:
    """유효한 광선만 투영한다. 프레임·영상 크기 불일치는 명시적으로 거부한다.

    반환된 점은 공간적 후보일 뿐 동일 물체 관측 또는 시간 정합의 증거가 아니다.
    시간 정보가 없는 광선의 ``stamp_ns``는 None이다.
    """
    if scan.frame_id != calibration.source_frame or camera_frame != calibration.target_frame:
        raise ValueError("scan/camera frame does not match calibration transform")
    if image_size_px != calibration.image_size_px:
        raise ValueError("image size does not match calibration")
    transform = calibration.T_camera_laser
    k = calibration.camera_matrix
    width, height = image_size_px
    result: list[ProjectedRay] = []
    for i, (angle, distance) in enumerate(zip(scan.angles_rad, scan.ranges_m, strict=True)):
        if distance is None:
            continue
        p = (distance * math.cos(angle), distance * math.sin(angle), 0.0, 1.0)
        x, y, z = (sum(row[j] * p[j] for j in range(4)) for row in transform[:3])
        if z <= 0:
            continue
        try:
            xd, yd = _distort(x / z, y / z, calibration)
            u = k[0][0] * xd + k[0][1] * yd + k[0][2]
            v = k[1][1] * yd + k[1][2]
        except OverflowError:
            # 극히 작은 양의 깊이에서 이미지 밖으로 발산하는 점은 버린다.
            continue
        if not (math.isfinite(u) and math.isfinite(v) and 0 <= u < width and 0 <= v < height):
            continue
        stamp = None if scan.ray_stamps_ns is None else scan.ray_stamps_ns[i]
        result.append(ProjectedRay(i, stamp, distance, (u, v), z, calibration.calibration_id))
    return tuple(result)
