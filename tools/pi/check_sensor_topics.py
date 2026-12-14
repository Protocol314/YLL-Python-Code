"""같은 Pi에서 두 센서가 같은 시간 창에 계속 수신되는지 확인한다."""

from __future__ import annotations

import argparse
import json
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


def _header_fields(sample: tuple[int, int, str] | None) -> dict[str, int | str] | None:
    if sample is None:
        return None
    sec, nanosec, frame_id = sample
    return {"sec": sec, "nanosec": nanosec, "frame_id": frame_id}


def report(
    samples: dict[str, TopicSamples], duration_s: int, publishers: dict[str, int],
    *, json_output: bool = False,
) -> int:
    windows = set(range(1, duration_s + 1))
    missing_windows = {
        topic: sorted(windows - sample.updated_windows) for topic, sample in samples.items()
    }
    ok = all(publishers[topic] == 1 and not missing_windows[topic] for topic in samples)
    if json_output:
        topics = {
            topic: {
                "count": sample.count,
                "hz": sample.count / duration_s,
                "first": _header_fields(sample.first),
                "last": _header_fields(sample.last),
                "missing_windows": missing_windows[topic],
                "publisher_count": publishers[topic],
            }
            for topic, sample in samples.items()
        }
        print(json.dumps({"duration_s": duration_s, "ok": ok, "topics": topics}), flush=True)
        return int(not ok)

    for topic, observation in samples.items():
        publisher_count = publishers[topic]
        if publisher_count != 1:
            print(f"{topic} 퍼블리셔 {publisher_count}개 · 센서별 1개 필요")
        print(f"{topic} 수신 {observation.count}건 · 평균 {observation.count / duration_s:.2f} Hz")
        print(f"  첫 원본 헤더 {_format_header(observation.first)}")
        print(f"  마지막 원본 헤더 {_format_header(observation.last)}")
        missing = missing_windows[topic]
        if missing:
            print(f"  원본 시각 갱신 없는 1초 창 {', '.join(map(str, missing))}")
    print("동시 수신 확인" if ok else "동시 수신 미확인")
    return int(not ok)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=int, default=20, help="수신 시험 시간(정수 초, 기본 20)")
    parser.add_argument("--warmup", type=int, default=2, help="측정 전 준비 시간(정수 초, 기본 2)")
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument("--image-topic", default="/camera/image_raw")
    parser.add_argument("--json", action="store_true", help="측정 결과를 JSON으로 출력")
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
        if args.json:
            print(json.dumps({"ok": False, "error": "ros_unavailable"}), flush=True)
        return 2

    rclpy.init(args=[])
    node = None
    samples = {args.scan_topic: TopicSamples(), args.image_topic: TopicSamples()}
    try:
        node = rclpy.create_node("yll_sensor_topic_check")

        def observe(topic: str, msg: Any) -> None:
            samples[topic].observe(msg.header, time.monotonic() - start, args.duration)

        def spin_until(deadline: float) -> None:
            while rclpy.ok() and (remaining := deadline - time.monotonic()) > 0:
                rclpy.spin_once(node, timeout_sec=min(0.1, remaining))

        node.create_subscription(
            LaserScan, args.scan_topic, lambda msg: observe(args.scan_topic, msg),
            qos_profile_sensor_data,
        )
        node.create_subscription(
            Image, args.image_topic, lambda msg: observe(args.image_topic, msg),
            qos_profile_sensor_data,
        )
        start = time.monotonic() + args.warmup
        if args.json:
            ready = {"event": "ready", "warmup_s": args.warmup, "duration_s": args.duration}
            print(json.dumps(ready), file=sys.stderr, flush=True)
            spin_until(start)
            if rclpy.ok():
                started = {
                    "event": "measurement_start",
                    "duration_s": args.duration,
                    "timestamp_ns": time.time_ns(),
                }
                print(json.dumps(started), file=sys.stderr, flush=True)
        else:
            print(f"{args.warmup}초 준비 후 {args.duration}초 동시 수신을 확인합니다.", flush=True)
        spin_until(start + args.duration)
        if not rclpy.ok():
            raise ExternalShutdownException
        publishers = {topic: node.count_publishers(topic) for topic in samples}
        return report(samples, args.duration, publishers, json_output=args.json)
    except (ExternalShutdownException, KeyboardInterrupt):
        if args.json:
            print(json.dumps({"ok": False, "error": "interrupted"}), flush=True)
        return 130
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
