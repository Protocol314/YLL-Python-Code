"""세션 재생 → 결정적 출력 로그(JSONL).

같은 세션·설정이면 바이트 단위로 같은 로그가 나와야 한다(docs/04 수락 조건). 로그에는 스캔별 광선
상태·시각 품질, 카메라 프레임별 짝짓기 결정, 마지막 요약(진단)이 들어간다.

짝짓기 시점: 추론 결과가 도착해도 그 촬영 시각을 덮는 스캔(끝 광선 ≥ 촬영 시각)이 아직 끝나지
않았으면 기다린다. 덮는 스캔이 도착하면 그때, 촬영 후 ``max_observation_age_ms``가 지나도 오지
않으면 그 한계 시각에 판정한다(LiDAR timeout → EXPIRED). ``decision_ns``가 판정 시각이다.

사용법::

    python -m yll.capture.replay --session data/sessions/MOCK_S001 --config configs/fusion.yaml \\
        --out results/replay/MOCK_S001.jsonl
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter, deque
from pathlib import Path
from typing import Any

from ..config import FusionConfig, load_fusion_config
from ..io import write_jsonl
from ..lidar.preprocess import RayStatus, normalize_scan
from ..sync import ScanWindow, pair_camera_frame
from ..timebase import NS_PER_S, age_ms, ms_to_ns
from ..types import VisionDetectionFrame
from .session import ReplayAdapter, ScanEvent


def _rate_hz(stamps: list[int]) -> float | None:
    diffs = [b - a for a, b in zip(stamps[:-1], stamps[1:], strict=True) if b > a]
    return NS_PER_S / statistics.median(diffs) if diffs else None


def replay_log(session_dir: str | Path, cfg: FusionConfig) -> list[dict[str, Any]]:
    adapter = ReplayAdapter(session_dir)
    m = adapter.manifest
    tf_available = adapter.calibration is not None  # 정적 외부 보정이 세션에 있을 때만
    max_age = cfg.time.max_observation_age_ms
    buffer: deque[ScanWindow] = deque(maxlen=cfg.sync.scan_buffer_size)
    offset = m.clock_offset_camera_minus_lidar_ns or 0

    log: list[dict[str, Any]] = []
    ray_totals: Counter[str] = Counter()
    timing_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    scan_stamps: list[int] = []
    cam_stamps: list[int] = []
    usable = evicted = 0
    last_cam_lidar_clock: int | None = None
    max_age_ns = ms_to_ns(max_age)
    pending: list[tuple[int, VisionDetectionFrame]] = []  # (도착 시각, 프레임)

    def cam_clock(frame: VisionDetectionFrame) -> int:
        return frame.stamp_ns - offset

    def due_ns(arrival_ns: int, frame: VisionDetectionFrame) -> int:
        # 덮는 스캔을 기다리는 한계: 촬영 후 max_age. 도착 전에는 판정할 수 없다.
        return max(arrival_ns, cam_clock(frame) + max_age_ns)

    def decide(frame: VisionDetectionFrame, arrival_ns: int, now_ns: int) -> None:
        nonlocal usable
        decision = pair_camera_frame(
            camera_frame_id=frame.frame_id,
            camera_stamp_ns=frame.stamp_ns,
            camera_time_domain=frame.time_domain,
            scans=tuple(buffer),
            now_ns=now_ns,
            time_cfg=cfg.time,
            clock_offset_camera_minus_lidar_ns=m.clock_offset_camera_minus_lidar_ns,
            tf_available=tf_available,
            static_scene_only=m.static_scene_only,
        )
        usable += decision.usable_for_fusion
        reason_counts.update(r.value for r in decision.reason_codes)
        log.append(
            {
                "event": "vision",
                "frame_id": frame.frame_id,
                "arrival_ns": arrival_ns,
                "decision_ns": now_ns,
                "stamp_ns": frame.stamp_ns,
                "detection_count": len(frame.detections),
                "pair": decision.to_dict(),
            }
        )

    def flush(condition) -> None:
        keep = []
        for arrival_ns, frame in pending:
            now = condition(arrival_ns, frame)
            if now is None:
                keep.append((arrival_ns, frame))
            else:
                decide(frame, arrival_ns, now)
        pending[:] = keep

    for event in adapter.events():
        # 기다리는 한계가 지난 프레임은 그 한계 시각에 판정한다 (LiDAR timeout 등).
        t = event.arrival_ns
        flush(lambda a, f, t=t: due_ns(a, f) if due_ns(a, f) < t else None)
        if isinstance(event, ScanEvent):
            scan = normalize_scan(
                event.sample, span_tolerance_ratio=cfg.lidar.timing_span_tolerance_ratio
            )
            if len(buffer) == buffer.maxlen:
                evicted += 1
            buffer.append(ScanWindow.from_scan(scan))
            counts = scan.status_counts
            ray_totals.update(counts)
            timing_counts[scan.timing_quality.value] += 1
            scan_stamps.append(scan.stamp_first_ray_ns)
            cam_age = (
                None
                if last_cam_lidar_clock is None
                else age_ms(last_cam_lidar_clock, event.arrival_ns)
            )
            log.append(
                {
                    "event": "scan",
                    "scan_id": scan.scan_id,
                    "arrival_ns": event.arrival_ns,
                    "stamp_first_ray_ns": scan.stamp_first_ray_ns,
                    "scan_end_ns": scan.scan_end_ns,
                    "timing_quality": scan.timing_quality.value,
                    "ray_status_counts": counts,
                    "ranges_sha256": event.ref.ranges_sha256,
                    "camera_age_ms": cam_age,
                    "camera_stale": cam_age is None or cam_age > max_age,
                }
            )
            # 촬영 시각을 덮는 스캔이 도착했으니 기다리던 프레임을 지금 판정한다.
            end = scan.scan_end_ns
            flush(lambda a, f, t=t, end=end: t if cam_clock(f) <= end else None)
        else:
            frame = event.frame
            last_cam_lidar_clock = cam_clock(frame)
            cam_stamps.append(frame.stamp_ns)
            covered = any(s.end_ns >= cam_clock(frame) for s in buffer)
            if covered or event.arrival_ns >= due_ns(event.arrival_ns, frame):
                decide(frame, event.arrival_ns, event.arrival_ns)
            else:
                pending.append((event.arrival_ns, frame))

    flush(due_ns)  # 스트림 끝: 남은 프레임은 기다리는 한계 시각에 판정

    log.append(
        {
            "event": "summary",
            "session_id": m.session_id,
            "source": m.source.value,
            "config_hash": cfg.config_hash(),
            "scan_count": len(scan_stamps),
            "vision_frame_count": len(cam_stamps),
            "lidar_scan_hz_median": _rate_hz(scan_stamps),
            "camera_fps_median": _rate_hz(cam_stamps),
            "invalid_rays": {
                k: v for k, v in sorted(ray_totals.items()) if k != RayStatus.VALID.value
            },
            "valid_rays": ray_totals.get(RayStatus.VALID.value, 0),
            "timing_quality_counts": dict(sorted(timing_counts.items())),
            "usable_pairs": usable,
            "unusable_pairs": len(cam_stamps) - usable,
            "reason_counts": dict(sorted(reason_counts.items())),
            "scan_buffer_evicted": evicted,
            "note": "replay of recorded/synthetic data; not a real-time latency measurement",
        }
    )
    return log


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay a YLL session into a JSONL log")
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/fusion.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    log = replay_log(args.session, load_fusion_config(args.config))
    n = write_jsonl(args.out, log)
    print(f"wrote {n} lines -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
