"""seed로 재현 가능한 모의 LiDAR·카메라(검출기 포함).

- :class:`MockLidar`는 레이저 **평면 위의 표면만** 표현한다. 평면 아래·위 물체는 반사가 없다.
- :class:`MockCamera`는 카메라+검출기 스텁이다(AGENTS의 ``MockVision``). 영상 대신
  미리 정한 검출 결과에 지터·누락을 섞어 :class:`VisionDetectionFrame`을 낸다.

기본 스캔 파라미터는 C1 전형 사양(10 Hz, 5 kHz, 0.72°)을 흉내 낸 **합성값**이다.
"""

from __future__ import annotations

import math
import random
import struct
from collections.abc import Sequence
from dataclasses import dataclass

from ..exceptions import TimeDomainError
from ..lidar.preprocess import wrap_angle as _wrap
from ..timebase import Clock
from ..types import LaserScanSample, VisionDetection, VisionDetectionFrame

_C1_LIKE_RAYS = 500
_TWO_PI = 2.0 * math.pi


def _f32(x: float) -> float:
    """실제 LaserScan.ranges처럼 float32로 반올림 (기록·재생 왕복이 손실 없게)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


@dataclass(frozen=True)
class RangeSegment:
    """레이저 평면과 교차하는 표면. ``start > end``이면 -π/π 경계를 넘는 구간."""

    angle_start_rad: float
    angle_end_rad: float
    range_m: float

    def covers(self, theta: float) -> bool:
        t, s, e = _wrap(theta), _wrap(self.angle_start_rad), _wrap(self.angle_end_rad)
        return s <= t <= e if s <= e else (t >= s or t <= e)


@dataclass(frozen=True)
class ScriptedDetection:
    class_id: int
    class_name: str
    bbox_xyxy_px: tuple[float, float, float, float]
    confidence: float
    track_id: int | None = None


class MockLidar:
    def __init__(
        self,
        *,
        session_id: str,
        seed: int,
        clock: Clock,
        segments: Sequence[RangeSegment] = (),
        ray_count: int = _C1_LIKE_RAYS,
        angle_min_rad: float = -math.pi,
        scan_time_s: float = 0.1,
        time_increment_s: float | None = None,
        range_min_m: float = 0.05,
        range_max_m: float = 12.0,
        noise_std_m: float = 0.0,
        dropout_prob: float = 0.0,
        no_return_m: float = math.inf,
        frame_id: str = "laser",
        time_offset_ns: int = 0,
    ) -> None:
        if ray_count < 1:
            raise ValueError("ray_count must be >= 1")
        self.session_id = session_id
        self.clock = clock
        self.segments = tuple(segments)
        self.ray_count = ray_count
        self.angle_min_rad = angle_min_rad
        self.angle_increment_rad = _TWO_PI / ray_count
        self.scan_time_s = scan_time_s
        self.time_increment_s = (
            scan_time_s / ray_count if time_increment_s is None else time_increment_s
        )
        self.range_min_m = range_min_m
        self.range_max_m = range_max_m
        self.noise_std_m = noise_std_m
        self.dropout_prob = dropout_prob
        self.no_return_m = no_return_m
        self.frame_id = frame_id
        self.time_offset_ns = time_offset_ns
        self._rng = random.Random(seed)
        self._seq = 0

    def _true_range(self, theta: float) -> float:
        hits = [s.range_m for s in self.segments if s.covers(theta)]
        return min(hits) if hits else self.no_return_m  # 가장 가까운 표면이 가린다

    def next_scan(self) -> LaserScanSample:
        stamp = self.clock.now_ns() + self.time_offset_ns
        if stamp < 0:
            raise TimeDomainError("scan stamp would be negative")
        ranges = []
        for i in range(self.ray_count):
            r = self._true_range(self.angle_min_rad + i * self.angle_increment_rad)
            noise = self._rng.gauss(0.0, self.noise_std_m) if self.noise_std_m > 0 else 0.0
            dropped = self._rng.random() < self.dropout_prob
            if dropped:
                r = math.nan
            elif math.isfinite(r):
                r += noise
            ranges.append(_f32(r))
        sample = LaserScanSample(
            session_id=self.session_id,
            scan_id=f"scan_{self._seq:06d}",
            frame_id=self.frame_id,
            stamp_first_ray_ns=stamp,
            time_domain=self.clock.domain,
            angle_min_rad=self.angle_min_rad,
            angle_increment_rad=self.angle_increment_rad,
            time_increment_s=self.time_increment_s,
            scan_time_s=self.scan_time_s,
            range_min_m=self.range_min_m,
            range_max_m=self.range_max_m,
            ranges_m=tuple(ranges),
        )
        self._seq += 1
        return sample


class MockCamera:
    def __init__(
        self,
        *,
        session_id: str,
        seed: int,
        clock: Clock,
        scripted: Sequence[ScriptedDetection] = (),
        image_size_px: tuple[int, int] = (1280, 720),
        model_id: str = "mock-detector-v0-synthetic",
        camera_optical_frame: str = "camera_optical_frame",
        bbox_jitter_px: float = 0.0,
        confidence_jitter: float = 0.0,
        miss_prob: float = 0.0,
        inference_latency_ns: int = 0,
        time_offset_ns: int = 0,
        calibration_id: str | None = None,
    ) -> None:
        self.session_id = session_id
        self.clock = clock
        self.scripted = tuple(scripted)
        self.image_size_px = image_size_px
        self.model_id = model_id
        self.camera_optical_frame = camera_optical_frame
        self.bbox_jitter_px = bbox_jitter_px
        self.confidence_jitter = confidence_jitter
        self.miss_prob = miss_prob
        self.inference_latency_ns = inference_latency_ns
        self.time_offset_ns = time_offset_ns
        self.calibration_id = calibration_id
        self._rng = random.Random(seed)
        self._seq = 0

    def _jitter_box(self, box: tuple[float, float, float, float]) -> tuple[float, ...]:
        width, height = self.image_size_px
        if self.bbox_jitter_px <= 0:
            return box
        x1, y1, x2, y2 = (v + self._rng.gauss(0.0, self.bbox_jitter_px) for v in box)
        x1, x2 = sorted((min(max(x1, 0.0), width), min(max(x2, 0.0), width)))
        y1, y2 = sorted((min(max(y1, 0.0), height), min(max(y2, 0.0), height)))
        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            return box  # 지터로 퇴화한 박스는 원래 박스를 유지
        return (x1, y1, x2, y2)

    def next_frame(self) -> VisionDetectionFrame:
        stamp = self.clock.now_ns() + self.time_offset_ns
        if stamp < 0:
            raise TimeDomainError("frame stamp would be negative")
        detections = []
        for k, item in enumerate(self.scripted):
            if self._rng.random() < self.miss_prob:
                continue
            conf = item.confidence
            if self.confidence_jitter > 0:
                conf = min(max(conf + self._rng.gauss(0.0, self.confidence_jitter), 0.0), 1.0)
            detections.append(
                VisionDetection(
                    detection_id=f"d{self._seq:06d}_{k:02d}",
                    class_id=item.class_id,
                    class_name=item.class_name,
                    confidence=conf,
                    bbox_xyxy_px=self._jitter_box(item.bbox_xyxy_px),
                    track_id=item.track_id,
                )
            )
        frame = VisionDetectionFrame(
            session_id=self.session_id,
            frame_id=f"cam_{self._seq:06d}",
            camera_optical_frame=self.camera_optical_frame,
            stamp_ns=stamp,
            time_domain=self.clock.domain,
            image_size_px=self.image_size_px,
            model_id=self.model_id,
            detections=tuple(detections),
            calibration_id=self.calibration_id,
            inference_started_ns=stamp,
            inference_finished_ns=stamp + self.inference_latency_ns,
        )
        self._seq += 1
        return frame


MockVision = MockCamera
