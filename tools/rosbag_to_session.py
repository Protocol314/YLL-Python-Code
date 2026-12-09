"""rosbag2의 ``/scan`` → YLL 세션 디렉터리 변환. ROS 2 Humble 환경(rosbag2_py, rclpy)에서 실행한다.

사용 (Pi 또는 ROS 2가 설치된 Ubuntu)::

    source /opt/ros/humble/setup.bash
    pip install -e .            # 저장소 루트에서 (yll 설치)
    python3 tools/rosbag_to_session.py --bag data/recordings/S001/bag --session-id S001 \\
        --out data/sessions/S001

상태: **미검증** (장비·ROS 환경 미접근). 메시지 변환 로직(``yll.capture.ros_convert``)만
가짜 메시지로 테스트했다. 영상 토픽 변환과 YOLO 추론은 PHASE 04에서 추가한다.

- ``--clock-offset-ns``: 카메라 시계 − LiDAR 시계. 확인된 값만 지정하고, 모르면 생략(None)한다.
- ``header.stamp``를 첫 광선 시각으로 쓴다. bag 기록 시각(``t``)으로 덮어쓰지 않는다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bag", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--topic", default="/scan")
    parser.add_argument("--storage", default="sqlite3", help="Humble 기본 sqlite3, 또는 mcap")
    parser.add_argument("--clock-offset-ns", type=int, default=None)
    parser.add_argument("--static-scene-only", action="store_true")
    args = parser.parse_args(argv)

    import rosbag2_py  # ROS 2 환경에서만 import
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import LaserScan

    from yll.capture.ros_convert import laser_scan_from_msg
    from yll.capture.session import SessionWriter
    from yll.types import SessionSource, TimeDomain

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=args.bag, storage_id=args.storage),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    reader.set_filter(rosbag2_py.StorageFilter(topics=[args.topic]))
    with SessionWriter(
        args.out,
        session_id=args.session_id,
        source=SessionSource.ROSBAG2,
        time_domain=TimeDomain.ROS_TIME,
        clock_offset_camera_minus_lidar_ns=args.clock_offset_ns,
        static_scene_only=args.static_scene_only,
        notes=f"converted from {args.bag} topic {args.topic}",
    ) as writer:
        seq = 0
        while reader.has_next():
            _topic, data, _bag_time_ns = reader.read_next()
            msg = deserialize_message(data, LaserScan)
            writer.write_scan(
                laser_scan_from_msg(msg, session_id=args.session_id, scan_id=f"scan_{seq:06d}")
            )
            seq += 1
        manifest = writer.close()
    reversals = manifest.stamp_reversals
    print(f"wrote {manifest.scan_count} scans -> {args.out} (stamp_reversals={reversals})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
