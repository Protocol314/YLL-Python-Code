"""``LaserScan`` 광선 단위 정규화 (docs/05 §1, docs/08 §1).

``sensor_msgs/LaserScan`` 의미:

- ``header.stamp``(= ``stamp_first_ray_ns``)는 **첫 광선**의 측정 시각이다.
  스캔 전체의 시각이 아니다.
- ``time_increment``는 광선 사이 시간 간격, ``scan_time``은 스캔과 스캔 사이 간격이다.
- 광선 i의 각도는 ``angle_min + i * angle_increment``다. 고정 360개 빔을 가정하지 않는다.

정규화 결과는 별도 :class:`NormalizedScan`이며 원본 값은 그대로 남는다. 유효하지 않은 광선의 거리는
``None``이다(``0.0`` 아님). ``+inf``는 '반사 없음'이지 0 m 물체가 아니다.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from ..timebase import NS_PER_S
from ..types import LaserScanSample, TimeDomain

_TWO_PI = 2.0 * math.pi


class RayStatus(str, Enum):
    VALID = "VALID"
    NAN = "NAN"
    NO_RETURN = "NO_RETURN"  # +inf
    NEG_INF = "NEG_INF"
    NON_POSITIVE = "NON_POSITIVE"  # 0 이하 (일부 드라이버는 0을 '반사 없음'으로 씀)
    BELOW_MIN = "BELOW_MIN"
    ABOVE_MAX = "ABOVE_MAX"


class TimingQuality(str, Enum):
    PER_RAY = "PER_RAY"  # time_increment로 광선별 시각을 계산할 수 있다
    MISSING = "MISSING"  # time_increment == 0: 드라이버가 광선별 시각을 주지 않음
    IMPLAUSIBLE = "IMPLAUSIBLE"  # (n-1)*time_increment가 scan_time보다 지나치게 큼


def wrap_angle(theta: float) -> float:
    """[-π, π)로 정규화."""
    return (theta + math.pi) % _TWO_PI - math.pi


def ranges_to_f32_bytes(ranges: Sequence[float]) -> bytes:
    """ROS ``LaserScan.ranges``와 같은 float32 little-endian 바이트."""
    return struct.pack(f"<{len(ranges)}f", *ranges)


def ranges_sha256(ranges: Sequence[float]) -> str:
    return hashlib.sha256(ranges_to_f32_bytes(ranges)).hexdigest()


def classify_range(r: float, range_min_m: float, range_max_m: float) -> RayStatus:
    if math.isnan(r):
        return RayStatus.NAN
    if r == math.inf:
        return RayStatus.NO_RETURN
    if r == -math.inf:
        return RayStatus.NEG_INF
    if r <= 0.0:
        return RayStatus.NON_POSITIVE
    if r < range_min_m:
        return RayStatus.BELOW_MIN
    if r > range_max_m:
        return RayStatus.ABOVE_MAX
    return RayStatus.VALID


def assess_timing(sample: LaserScanSample, span_tolerance_ratio: float) -> TimingQuality:
    """광선별 시각을 믿을 수 있는지 판정. 허용비는 설정값(``lidar.timing_span_tolerance_ratio``)."""
    if sample.time_increment_s <= 0.0:
        return TimingQuality.MISSING
    span_s = (sample.ray_count - 1) * sample.time_increment_s
    if sample.scan_time_s > 0.0 and span_s > sample.scan_time_s * span_tolerance_ratio:
        return TimingQuality.IMPLAUSIBLE
    return TimingQuality.PER_RAY


@dataclass(frozen=True)
class NormalizedScan:
    """원본과 분리된 광선 단위 사본."""

    session_id: str
    scan_id: str
    frame_id: str
    time_domain: TimeDomain
    stamp_first_ray_ns: int
    scan_end_ns: int
    timing_quality: TimingQuality
    angles_rad: tuple[float, ...]
    ray_stamps_ns: tuple[int, ...] | None  # PER_RAY일 때만
    ranges_m: tuple[float | None, ...]  # VALID 광선만 값, 나머지는 None
    status: tuple[RayStatus, ...]

    @property
    def status_counts(self) -> dict[str, int]:
        counts = Counter(s.value for s in self.status)
        return {s.value: counts.get(s.value, 0) for s in RayStatus}

    @property
    def valid_count(self) -> int:
        return sum(1 for s in self.status if s is RayStatus.VALID)


def normalize_scan(sample: LaserScanSample, *, span_tolerance_ratio: float) -> NormalizedScan:
    timing = assess_timing(sample, span_tolerance_ratio)
    n = sample.ray_count
    first = sample.stamp_first_ray_ns
    angles = tuple(
        wrap_angle(sample.angle_min_rad + i * sample.angle_increment_rad) for i in range(n)
    )
    if timing is TimingQuality.PER_RAY:
        stamps: tuple[int, ...] | None = tuple(
            first + round(i * sample.time_increment_s * NS_PER_S) for i in range(n)
        )
        scan_end = stamps[-1]
    else:
        # 광선별 시각이 없으면 스캔 구간 [first, first + scan_time] 안의 어느 시점인지 모른다.
        stamps = None
        scan_end = first + round(sample.scan_time_s * NS_PER_S)
    status = tuple(
        classify_range(r, sample.range_min_m, sample.range_max_m) for r in sample.ranges_m
    )
    ranges = tuple(
        r if s is RayStatus.VALID else None for r, s in zip(sample.ranges_m, status, strict=True)
    )
    return NormalizedScan(
        session_id=sample.session_id,
        scan_id=sample.scan_id,
        frame_id=sample.frame_id,
        time_domain=sample.time_domain,
        stamp_first_ray_ns=first,
        scan_end_ns=scan_end,
        timing_quality=timing,
        angles_rad=angles,
        ray_stamps_ns=stamps,
        ranges_m=ranges,
        status=status,
    )
