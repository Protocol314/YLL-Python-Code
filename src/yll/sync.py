"""카메라 프레임 ↔ LiDAR 스캔 시간 짝짓기와 TTL 게이트 (SYNC-001, docs/04).

여기서 정하는 것은 **스캔 단위 후보**다. 어떤 광선이 어떤 물체를 쳤는지는 PHASE 03 대응 단계가
광선별 시각으로 다시 확인한다.

- 모든 시각은 **LiDAR 시계** 기준으로 바꿔 비교한다: ``camera_stamp - clock_offset``.
- ``pair_skew_ms``는 카메라 촬영 시각과 스캔 구간 [첫 광선, 끝 광선] 사이의 최소 거리다
  (구간 안이면 0). 스캔 내부 광선 시차는 50 ms보다 클 수 있으므로 구간으로 다룬다.
- 시계 오프셋을 모르거나, 광선별 시각이 없는데 ``static_scene_only``가 아니면 시간 정합을
  보장할 수 없으므로 ``TIME_SKEW_EXCEEDED``로 표시하고 융합에 쓰지 않는다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ._record import Record, spec
from .config import TimeConfig
from .lidar.preprocess import NormalizedScan, TimingQuality
from .timebase import age_ms, ns_to_ms, require_same_domain
from .types import ReasonCode, TimeDomain


@dataclass(frozen=True)
class ScanWindow:
    """짝짓기 버퍼에 넣는 스캔 시간 구간 (LiDAR 시계)."""

    scan_id: str
    time_domain: TimeDomain
    first_ns: int
    end_ns: int
    timing_quality: TimingQuality

    @classmethod
    def from_scan(cls, scan: NormalizedScan) -> ScanWindow:
        return cls(
            scan_id=scan.scan_id,
            time_domain=scan.time_domain,
            first_ns=scan.stamp_first_ray_ns,
            end_ns=scan.scan_end_ns,
            timing_quality=scan.timing_quality,
        )

    def skew_ns(self, t_ns: int) -> int:
        if t_ns < self.first_ns:
            return self.first_ns - t_ns
        if t_ns > self.end_ns:
            return t_ns - self.end_ns
        return 0


@dataclass(frozen=True, kw_only=True)
class PairDecision(Record):
    camera_frame_id: str = spec(minLength=1)
    camera_stamp_lidar_clock_ns: int
    scan_id: str | None
    scan_timing: TimingQuality | None
    camera_age_ms: float = spec(minimum=0.0)
    scan_age_ms: float | None = spec(minimum=0.0)
    pair_skew_ms: float | None = spec(minimum=0.0)
    clock_offset_known: bool
    tf_available: bool
    reason_codes: tuple[ReasonCode, ...] = spec(uniqueItems=True)
    usable_for_fusion: bool

    def _validate(self) -> None:
        if self.usable_for_fusion and (
            self.scan_id is None
            or self.reason_codes
            or not self.clock_offset_known
            or not self.tf_available
        ):
            self._fail("usable_for_fusion requires a scan, no reason codes, known offset and tf")


def pair_camera_frame(
    *,
    camera_frame_id: str,
    camera_stamp_ns: int,
    camera_time_domain: TimeDomain,
    scans: Sequence[ScanWindow],
    now_ns: int,
    time_cfg: TimeConfig,
    clock_offset_camera_minus_lidar_ns: int | None,
    tf_available: bool,
    static_scene_only: bool,
) -> PairDecision:
    """``now_ns``는 LiDAR 시계 기준 처리 시각(재생에서는 이벤트 도착 시각)."""
    require_same_domain(camera_time_domain, *(s.time_domain for s in scans))
    offset_known = clock_offset_camera_minus_lidar_ns is not None
    cam_ns = camera_stamp_ns - (clock_offset_camera_minus_lidar_ns or 0)
    reasons: list[ReasonCode] = []

    camera_age = age_ms(cam_ns, now_ns)
    if camera_age > time_cfg.max_observation_age_ms:
        reasons.append(ReasonCode.EXPIRED)  # 늦게 도착한 추론 결과를 새 관측으로 쓰지 않는다

    best: ScanWindow | None = None
    for scan in scans:
        if best is None or (scan.skew_ns(cam_ns), -scan.end_ns) < (
            best.skew_ns(cam_ns),
            -best.end_ns,
        ):
            best = scan

    scan_age = skew = None
    if best is None:
        reasons.append(ReasonCode.EXPIRED)  # 짝지을 스캔 없음 (LiDAR timeout)
    else:
        scan_age = age_ms(best.end_ns, now_ns)
        skew = ns_to_ms(best.skew_ns(cam_ns))
        if skew > time_cfg.max_pair_skew_ms:
            reasons.append(ReasonCode.TIME_SKEW_EXCEEDED)
        if scan_age > time_cfg.max_observation_age_ms:
            reasons.append(ReasonCode.EXPIRED)
        if best.timing_quality is not TimingQuality.PER_RAY and not static_scene_only:
            reasons.append(ReasonCode.TIME_SKEW_EXCEEDED)
    if not offset_known:
        reasons.append(ReasonCode.TIME_SKEW_EXCEEDED)
    if not tf_available:
        reasons.append(ReasonCode.TF_UNAVAILABLE)

    unique = tuple(dict.fromkeys(reasons))
    return PairDecision(
        camera_frame_id=camera_frame_id,
        camera_stamp_lidar_clock_ns=cam_ns,
        scan_id=None if best is None else best.scan_id,
        scan_timing=None if best is None else best.timing_quality,
        camera_age_ms=camera_age,
        scan_age_ms=scan_age,
        pair_skew_ms=skew,
        clock_offset_known=offset_known,
        tf_available=tf_available,
        reason_codes=unique,
        usable_for_fusion=not unique,
    )
