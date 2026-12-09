"""ROS 2 메시지 → 계약 타입 변환. ROS를 import하지 않는다(덕 타이핑).

``sensor_msgs/msg/LaserScan``과 ``std_msgs/msg/Header`` 속성 이름만 쓰므로, rclpy 메시지·
rosbag2에서 역직렬화한 메시지·테스트용 가짜 객체 모두 넣을 수 있다. 실제 ROS 메시지로는
**아직 검증하지 않았다**(장비·ROS 환경 미접근).
"""

from __future__ import annotations

from typing import Any

from ..timebase import NS_PER_S
from ..types import LaserScanSample, TimeDomain


def stamp_ns_from_header(header: Any) -> int:
    """``builtin_interfaces/Time`` (sec, nanosec) → 정수 ns."""
    sec, nanosec = int(header.stamp.sec), int(header.stamp.nanosec)
    if sec < 0 or not 0 <= nanosec < NS_PER_S:
        raise ValueError(f"invalid ROS time sec={sec} nanosec={nanosec}")
    return sec * NS_PER_S + nanosec


def laser_scan_from_msg(
    msg: Any,
    *,
    session_id: str,
    scan_id: str,
    time_domain: TimeDomain = TimeDomain.ROS_TIME,
) -> LaserScanSample:
    """``header.stamp``는 첫 광선 시각으로 그대로 옮긴다. ranges는 값 변경 없이 복사한다.

    ``angle_max``는 저장하지 않는다. 광선 각도는 항상 ``angle_min + i * angle_increment``로
    계산한다(docs/05). 음수 ``time_increment`` 같은 비정상 메타데이터는 명시적으로 거부된다.
    """
    return LaserScanSample(
        session_id=session_id,
        scan_id=scan_id,
        frame_id=str(msg.header.frame_id),
        stamp_first_ray_ns=stamp_ns_from_header(msg.header),
        time_domain=time_domain,
        angle_min_rad=float(msg.angle_min),
        angle_increment_rad=float(msg.angle_increment),
        time_increment_s=float(msg.time_increment),
        scan_time_s=float(msg.scan_time),
        range_min_m=float(msg.range_min),
        range_max_m=float(msg.range_max),
        ranges_m=tuple(float(r) for r in msg.ranges),
        intensities=tuple(float(i) for i in msg.intensities),
    )
