"""같은 Pi에서 두 센서가 같은 시간 창에 계속 수신되는지 확인한다."""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TopicSamples:
    count: int = 0
    first: tuple[int, int, str] | None = None
    last: tuple[int, int, str] | None = None
    newest_stamp: tuple[int, int] = (0, 0)
    updated_windows: set[int] = field(default_factory=set)

    def observe(self, header: Any, elapsed_s: float, duration_s: int) -> None:
        if not 0 <= elapsed_s < duration_s:
            return
        sec, nanosec, frame_id = header.stamp.sec, header.stamp.nanosec, header.frame_id
        self.count += 1
        self.last = (sec, nanosec, frame_id)
        if self.first is None:
            self.first = self.last
        stamp = (sec, nanosec)
        if frame_id and 0 <= nanosec < 1_000_000_000 and stamp > self.newest_stamp:
            self.newest_stamp = stamp
            self.updated_windows.add(int(elapsed_s) + 1)


def _format_header(sample: tuple[int, int, str] | None) -> str:
    if sample is None:
        return "—"
    sec, nanosec, frame_id = sample
    return f"{sec}.{nanosec:09d} (frame_id={frame_id!r})"


def report(
    samples: dict[str, TopicSamples], duration_s: int, publishers: dict[str, int]
) -> int:
    windows = set(range(1, duration_s + 1))
    failed = False
    for topic, observation in samples.items():
        publisher_count = publishers[topic]
        if publisher_count != 1:
            failed = True
            print(f"{topic} 퍼블리셔 {publisher_count}개 · 센서별 1개 필요")
        print(f"{topic} 수신 {observation.count}건 · 평균 {observation.count / duration_s:.2f} Hz")
        print(f"  첫 원본 헤더 {_format_header(observation.first)}")
        print(f"  마지막 원본 헤더 {_format_header(observation.last)}")
        missing = windows - observation.updated_windows
        if missing:
            failed = True
            print(f"  원본 시각 갱신 없는 1초 창 {', '.join(map(str, sorted(missing)))}")
    print("동시 수신 미확인" if failed else "동시 수신 확인")
    return int(failed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=int, default=20, help="수신 시험 시간(정수 초, 기본 20)")
    parser.add_argument("--warmup", type=int, default=2, help="측정 전 준비 시간(정수 초, 기본 2)")
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument("--image-topic", default="/camera/image_raw")
    args = parser.parse_args(argv)
    if not 2 <= args.duration <= 300:
        parser.error("시험 시간은 2~300초로 지정하세요.")
    if not 0 <= args.warmup <= 30:
        parser.error("준비 시간은 0~30초로 지정하세요.")
    if args.scan_topic == args.image_topic:
        parser.error("LiDAR와 카메라의 토픽을 각각 지정하세요.")

    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    os.environ.setdefault("ROS_DOMAIN_ID", "35")
    try:
        import rclpy
        from rclpy.executors import ExternalShutdownException
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image, LaserScan
    except ImportError:
        print("ROS 2 Humble 환경을 읽은 뒤 시스템 Python에서 다시 실행하세요.", file=sys.stderr)
        return 2

    rclpy.init(args=[])
    node = None
    samples = {args.scan_topic: TopicSamples(), args.image_topic: TopicSamples()}
    try:
        node = rclpy.create_node("yll_sensor_topic_check")
        start = time.monotonic() + args.warmup
        deadline = start + args.duration

        def observe(topic: str, msg: Any) -> None:
            samples[topic].observe(msg.header, time.monotonic() - start, args.duration)

        node.create_subscription(
            LaserScan, args.scan_topic, lambda msg: observe(args.scan_topic, msg),
            qos_profile_sensor_data,
        )
        node.create_subscription(
            Image, args.image_topic, lambda msg: observe(args.image_topic, msg),
            qos_profile_sensor_data,
        )
        print(f"{args.warmup}초 준비 후 {args.duration}초 동시 수신을 확인합니다.", flush=True)
        while rclpy.ok() and (remaining := deadline - time.monotonic()) > 0:
            rclpy.spin_once(node, timeout_sec=min(0.1, remaining))
        if not rclpy.ok():
            return 130
        publishers = {topic: node.count_publishers(topic) for topic in samples}
        return report(samples, args.duration, publishers)
    except (ExternalShutdownException, KeyboardInterrupt):
        return 130
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
