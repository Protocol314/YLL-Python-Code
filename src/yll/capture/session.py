"""세션 디렉터리 기록(:class:`SessionWriter`)과 재생(:class:`ReplayAdapter`).

디렉터리 형식 (ADR-010)::

    <session_dir>/
      session.json        SessionManifest (파일별 SHA256 포함)
      scans.jsonl         ScanFrameRef 한 줄씩. ranges_ref = "scans.f32#offset=<byte>&count=<n>"
      scans.f32           원본 ranges, float32 little-endian 연속 저장 (NaN/±Inf 그대로)
      intensities.f32     원본 intensities (있을 때만)
      vision.jsonl        VisionDetectionFrame 한 줄씩
      calibration.json    CalibrationRecord (있을 때만)

원본 LaserScan ranges는 float32이므로 float32로 손실 없이 저장한다. float32로 표현되지 않는 값을
넘기면 기록을 거부한다(조용한 반올림 금지).

재생 순서는 **도착 시각** 기준이다. 스캔은 끝 광선이 측정된 때, 영상 검출은 추론이 끝난 때
(``inference_finished_ns``, 없으면 촬영 시각) 쓸 수 있게 된다. 모든 도착 시각은 LiDAR 시계로
환산한다. 같은 센서 안에서 촬영 시각이 거꾸로 가면 재생을 거부한다.
"""

from __future__ import annotations

import heapq
import json
import math
import re
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..exceptions import SchemaValidationError, TimeDomainError
from ..io import dumps, read_json, read_jsonl, sha256_file
from ..lidar.preprocess import ranges_sha256, ranges_to_f32_bytes
from ..timebase import NS_PER_S
from ..types import (
    CalibrationRecord,
    LaserScanSample,
    ScanFrameRef,
    SessionManifest,
    SessionSource,
    TimeDomain,
    VisionDetectionFrame,
)

MANIFEST = "session.json"
SCANS = "scans.jsonl"
RANGES = "scans.f32"
INTENSITIES = "intensities.f32"
VISION = "vision.jsonl"
CALIBRATION = "calibration.json"
_REF = re.compile(r"^(?P<file>[\w.]+)#offset=(?P<offset>\d+)&count=(?P<count>\d+)$")


def _same_float(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


def _require_f32(values: tuple[float, ...], what: str) -> bytes:
    raw = ranges_to_f32_bytes(values)
    back = struct.unpack(f"<{len(values)}f", raw)
    if not all(_same_float(a, b) for a, b in zip(values, back, strict=True)):
        raise SchemaValidationError(
            f"{what} are not float32-representable; raw LaserScan values are float32"
        )
    return raw


def scan_end_ns(ref: ScanFrameRef) -> int:
    """스캔의 끝 광선 시각(=도착 시각). 광선별 시각이 없으면 첫 광선 + scan_time."""
    if ref.has_per_ray_timing and ref.ray_count:
        return ref.stamp_first_ray_ns + round((ref.ray_count - 1) * ref.time_increment_s * NS_PER_S)
    return ref.stamp_first_ray_ns + round(ref.scan_time_s * NS_PER_S)


class SessionWriter:
    """비어 있는 새 디렉터리에만 기록한다(기존 기록 덮어쓰기 금지)."""

    def __init__(
        self,
        session_dir: str | Path,
        *,
        session_id: str,
        source: SessionSource,
        time_domain: TimeDomain,
        clock_offset_camera_minus_lidar_ns: int | None,
        static_scene_only: bool,
        calibration: CalibrationRecord | None = None,
        notes: str = "",
    ) -> None:
        self.dir = Path(session_dir)
        if self.dir.exists() and any(self.dir.iterdir()):
            raise FileExistsError(f"{self.dir} is not empty; sessions are never overwritten")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.source = source
        self.time_domain = time_domain
        self.clock_offset = clock_offset_camera_minus_lidar_ns
        self.static_scene_only = static_scene_only
        self.calibration = calibration
        self.notes = notes
        self._scans = open(self.dir / SCANS, "w", encoding="utf-8", newline="\n")
        self._ranges = open(self.dir / RANGES, "wb")
        self._intensities = None
        self._vision = open(self.dir / VISION, "w", encoding="utf-8", newline="\n")
        self._scan_count = self._vision_count = self._reversals = 0
        self._last_scan_stamp: int | None = None
        self._last_frame_stamp: int | None = None
        self._closed = False

    def _check(self, session_id: str, time_domain: TimeDomain) -> None:
        if self._closed:
            raise RuntimeError("session already closed")
        if session_id != self.session_id:
            raise SchemaValidationError(f"session_id {session_id!r} != {self.session_id!r}")
        if time_domain is not self.time_domain:
            raise TimeDomainError(f"time_domain {time_domain.value} != {self.time_domain.value}")

    def write_scan(self, sample: LaserScanSample) -> ScanFrameRef:
        self._check(sample.session_id, sample.time_domain)
        raw = _require_f32(sample.ranges_m, "ranges")
        offset = self._ranges.tell()
        self._ranges.write(raw)
        intensities_ref = None
        if sample.intensities:
            if self._intensities is None:
                self._intensities = open(self.dir / INTENSITIES, "wb")
                # 앞선 스캔에 intensities가 없었다면 이 시점부터 기록한다.
            ioff = self._intensities.tell()
            self._intensities.write(_require_f32(sample.intensities, "intensities"))
            intensities_ref = f"{INTENSITIES}#offset={ioff}&count={len(sample.intensities)}"
        ref = sample.to_ref(
            f"{RANGES}#offset={offset}&count={sample.ray_count}",
            intensities_ref,
            ranges_sha256(sample.ranges_m),
        )
        self._scans.write(dumps(ref) + "\n")
        if self._last_scan_stamp is not None and sample.stamp_first_ray_ns < self._last_scan_stamp:
            self._reversals += 1  # 원본은 그대로 기록하고 횟수만 남긴다
        self._last_scan_stamp = sample.stamp_first_ray_ns
        self._scan_count += 1
        return ref

    def write_vision(self, frame: VisionDetectionFrame) -> None:
        self._check(frame.session_id, frame.time_domain)
        self._vision.write(dumps(frame) + "\n")
        if self._last_frame_stamp is not None and frame.stamp_ns < self._last_frame_stamp:
            self._reversals += 1
        self._last_frame_stamp = frame.stamp_ns
        self._vision_count += 1

    def close(self) -> SessionManifest:
        if self._closed:
            raise RuntimeError("session already closed")
        for fh in (self._scans, self._ranges, self._intensities, self._vision):
            if fh is not None:
                fh.close()
        if self.calibration is not None:
            text = json.dumps(self.calibration.to_dict(), ensure_ascii=False, indent=2)
            (self.dir / CALIBRATION).write_text(text + "\n", encoding="utf-8", newline="\n")
        hashes = {p.name: sha256_file(p) for p in sorted(self.dir.iterdir()) if p.name != MANIFEST}
        manifest = SessionManifest(
            session_id=self.session_id,
            created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            source=self.source,
            time_domain=self.time_domain,
            scan_count=self._scan_count,
            vision_frame_count=self._vision_count,
            stamp_reversals=self._reversals,
            clock_offset_camera_minus_lidar_ns=self.clock_offset,
            calibration_id=None if self.calibration is None else self.calibration.calibration_id,
            file_sha256=hashes,
            static_scene_only=self.static_scene_only,
            notes=self.notes,
        )
        text = json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2)
        (self.dir / MANIFEST).write_text(text + "\n", encoding="utf-8", newline="\n")
        self._closed = True
        return manifest

    def __enter__(self) -> SessionWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._closed:
            if exc_type is None:
                self.close()
            else:
                for fh in (self._scans, self._ranges, self._intensities, self._vision):
                    if fh is not None:
                        fh.close()
                self._closed = True


@dataclass(frozen=True)
class ScanEvent:
    arrival_ns: int  # LiDAR 시계
    ref: ScanFrameRef
    sample: LaserScanSample


@dataclass(frozen=True)
class VisionEvent:
    arrival_ns: int  # LiDAR 시계
    frame: VisionDetectionFrame


class ReplayAdapter:
    """세션 디렉터리를 검증하고 도착 시각 순서로 이벤트를 낸다. ROS가 필요 없다."""

    def __init__(self, session_dir: str | Path) -> None:
        self.dir = Path(session_dir)
        self.manifest = read_json(self.dir / MANIFEST, SessionManifest)
        actual = {p.name for p in self.dir.iterdir() if p.name != MANIFEST}
        listed = set(self.manifest.file_sha256)
        if actual != listed:
            raise SchemaValidationError(
                f"{self.dir}: files {sorted(actual)} != manifest {sorted(listed)}"
            )
        for name, digest in self.manifest.file_sha256.items():
            if sha256_file(self.dir / name) != digest:
                raise SchemaValidationError(f"{self.dir / name}: SHA256 mismatch (file modified?)")
        self.calibration = (
            read_json(self.dir / CALIBRATION, CalibrationRecord)
            if (self.dir / CALIBRATION).exists()
            else None
        )
        if self.calibration and self.calibration.calibration_id != self.manifest.calibration_id:
            raise SchemaValidationError("calibration.json id does not match session manifest")

    def _blob(self, name: str) -> bytes:
        return (self.dir / name).read_bytes() if (self.dir / name).exists() else b""

    @staticmethod
    def _slice(ref: str, blobs: dict[str, bytes]) -> tuple[float, ...]:
        m = _REF.match(ref)
        if not m or m["file"] not in blobs:
            raise SchemaValidationError(f"bad array reference {ref!r}")
        offset, count = int(m["offset"]), int(m["count"])
        data = blobs[m["file"]][offset : offset + 4 * count]
        if len(data) != 4 * count:
            raise SchemaValidationError(f"array reference {ref!r} runs past end of file")
        return struct.unpack(f"<{count}f", data)

    def scans(self) -> Iterator[ScanEvent]:
        blobs = {RANGES: self._blob(RANGES), INTENSITIES: self._blob(INTENSITIES)}
        last = None
        for ref in read_jsonl(self.dir / SCANS, ScanFrameRef):
            if last is not None and ref.stamp_first_ray_ns < last:
                raise TimeDomainError(f"{ref.scan_id}: scan stamp went backwards in recording")
            last = ref.stamp_first_ray_ns
            ranges = self._slice(ref.ranges_ref, blobs)
            if ref.ranges_sha256 is not None and ranges_sha256(ranges) != ref.ranges_sha256:
                raise SchemaValidationError(f"{ref.scan_id}: raw ranges hash mismatch")
            intensities = self._slice(ref.intensities_ref, blobs) if ref.intensities_ref else ()
            sample = LaserScanSample(
                session_id=ref.session_id,
                scan_id=ref.scan_id,
                frame_id=ref.frame_id,
                stamp_first_ray_ns=ref.stamp_first_ray_ns,
                time_domain=ref.time_domain,
                angle_min_rad=ref.angle_min_rad,
                angle_increment_rad=ref.angle_increment_rad,
                time_increment_s=ref.time_increment_s,
                scan_time_s=ref.scan_time_s,
                range_min_m=ref.range_min_m,
                range_max_m=ref.range_max_m,
                ranges_m=ranges,
                intensities=intensities,
            )
            yield ScanEvent(scan_end_ns(ref), ref, sample)

    def vision(self) -> Iterator[VisionEvent]:
        offset = self.manifest.clock_offset_camera_minus_lidar_ns or 0
        last = None
        for frame in read_jsonl(self.dir / VISION, VisionDetectionFrame):
            if last is not None and frame.stamp_ns < last:
                raise TimeDomainError(f"{frame.frame_id}: camera stamp went backwards in recording")
            last = frame.stamp_ns
            done = frame.inference_finished_ns
            yield VisionEvent((frame.stamp_ns if done is None else done) - offset, frame)

    def events(self) -> Iterator[ScanEvent | VisionEvent]:
        """도착 시각 순. 같은 시각이면 스캔 먼저, 그다음 기록 순서."""
        streams = (
            ((e.arrival_ns, 0, i, e) for i, e in enumerate(self.scans())),
            ((e.arrival_ns, 1, i, e) for i, e in enumerate(self.vision())),
        )
        for *_, event in heapq.merge(*streams, key=lambda item: item[:3]):
            yield event
