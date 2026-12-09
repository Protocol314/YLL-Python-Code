"""합성 세션 생성 (실측 아님). 하드웨어 없이 기록·재생·고장 주입을 시험한다.

기본 장면은 F06: 레이저 평면에는 4 m 벽만 걸리고, 1 m 앞 평면 아래 낮은 박스는 카메라에만 보인다.

사용법::

    python -m yll.mock.session --out data/sessions/MOCK_S001 --seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..capture.session import SessionWriter
from ..timebase import NS_PER_S, ms_to_ns
from ..types import CalibrationRecord, DistortionModel, SessionManifest, SessionSource
from .clock import TestClock
from .sensors import MockCamera, MockLidar, RangeSegment, ScriptedDetection

WALL = (RangeSegment(-0.6, 0.6, 4.0),)
LOW_BOX = (ScriptedDetection(0, "box", (600.0, 420.0, 700.0, 520.0), 0.8),)
_T0_NS = NS_PER_S  # 0이 아닌 시작 시각


def synthetic_calibration() -> CalibrationRecord:
    """``fixtures/synthetic/valid/CalibrationRecord__synthetic.json``과 같은 합성 보정."""
    return CalibrationRecord(
        calibration_id="calib_synthetic_v1",
        created_utc="2026-11-24T00:00:00Z",
        source_frame="laser",
        target_frame="camera_optical_frame",
        image_size_px=(1280, 720),
        camera_matrix=((600.0, 0.0, 640.0), (0.0, 600.0, 360.0), (0.0, 0.0, 1.0)),
        distortion_model=DistortionModel.PLUMB_BOB,
        distortion_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        images_rectified=False,
        T_camera_laser=(
            (0.0, -1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0, 0.1),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        intrinsic_rms_px=None,
        extrinsic_heldout_residual_px=None,
        sample_count=None,
        is_synthetic=True,
        is_validated=False,
        notes="synthetic: camera 0.10 m above the laser, optical axis = laser +x. Not measured.",
    )


def _inside(t_ns: int, window_ms: tuple[float, float] | None) -> bool:
    if window_ms is None:
        return False
    start, end = (_T0_NS + ms_to_ns(v) for v in window_ms)
    return start <= t_ns < end


def write_mock_session(
    out_dir: str | Path,
    *,
    session_id: str = "MOCK_S001",
    seed: int = 42,
    duration_s: float = 2.0,
    camera_fps: float = 30.0,
    inference_latency_ms: float = 20.0,
    lidar_dropout_ms: tuple[float, float] | None = None,
    camera_dropout_ms: tuple[float, float] | None = None,
    with_calibration: bool = True,
    clock_offset_camera_minus_lidar_ns: int | None = 0,
    time_increment_s: float | None = None,
    static_scene_only: bool = False,
) -> SessionManifest:
    """dropout 구간(ms, 세션 시작 기준)에 해당하는 센서 출력은 기록하지 않는다."""
    clock = TestClock(start_ns=0)
    calibration = synthetic_calibration() if with_calibration else None
    lidar = MockLidar(
        session_id=session_id,
        seed=seed,
        clock=clock,
        segments=WALL,
        noise_std_m=0.005,
        dropout_prob=0.01,
        time_increment_s=time_increment_s,
    )
    camera = MockCamera(
        session_id=session_id,
        seed=seed + 1,
        clock=clock,
        scripted=LOW_BOX,
        bbox_jitter_px=1.0,
        confidence_jitter=0.02,
        inference_latency_ns=ms_to_ns(inference_latency_ms),
        calibration_id=None if calibration is None else calibration.calibration_id,
    )
    n_scans = round(duration_s / lidar.scan_time_s)
    n_frames = round(duration_s * camera_fps)
    timeline = sorted(
        [(_T0_NS + round(k * lidar.scan_time_s * NS_PER_S), 0) for k in range(n_scans)]
        + [(_T0_NS + round(k * NS_PER_S / camera_fps), 1) for k in range(n_frames)]
    )
    with SessionWriter(
        out_dir,
        session_id=session_id,
        source=SessionSource.MOCK,
        time_domain=clock.domain,
        clock_offset_camera_minus_lidar_ns=clock_offset_camera_minus_lidar_ns,
        static_scene_only=static_scene_only,
        calibration=calibration,
        notes=f"synthetic F06 scene (wall 4 m + low box), seed={seed}; not a measurement",
    ) as writer:
        for t, kind in timeline:
            clock.set_ns(t)
            if kind == 0:
                scan = lidar.next_scan()
                if not _inside(t, lidar_dropout_ms):
                    writer.write_scan(scan)
            else:
                frame = camera.next_frame()
                if not _inside(t, camera_dropout_ms):
                    writer.write_vision(frame)
        return writer.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a synthetic YLL session (not measured)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--session-id", default="MOCK_S001")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration-s", type=float, default=2.0)
    args = parser.parse_args(argv)
    m = write_mock_session(
        args.out, session_id=args.session_id, seed=args.seed, duration_s=args.duration_s
    )
    print(f"wrote {m.scan_count} scans, {m.vision_frame_count} frames -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
