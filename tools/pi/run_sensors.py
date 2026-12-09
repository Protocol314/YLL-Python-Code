"""Pi에서 C1과 USB 카메라를 시작하고 선택적으로 웹 대시보드를 연다."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_PORT = 8765
# 대시보드 서버와 같은 RFC 1918 범위를 런처에서도 검사한다.
LAN_NETWORKS = tuple(
    IPv4Network(cidr) for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)


def signal_groups(processes: list[subprocess.Popen[bytes]], sig: int) -> bool:
    active = False
    for process in processes:
        process.poll()
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            continue
        active = True
    return active


def stop_drivers(processes: list[subprocess.Popen[bytes]]) -> None:
    for sig, grace_s in ((signal.SIGINT, 4), (signal.SIGTERM, 2), (signal.SIGKILL, 1)):
        if not signal_groups(processes, sig):
            return
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            if not signal_groups(processes, 0):
                return
            time.sleep(0.05)


def print_log_tail(log_path: Path) -> None:
    print(f"로그: {log_path}", file=sys.stderr)
    with log_path.open("rb") as log:
        log.seek(max(log_path.stat().st_size - 8192, 0))
        lines = log.read(8192).decode("utf-8", errors="replace").splitlines()
    print("\n".join(lines[-25:]), file=sys.stderr)


def supervise(commands: dict[str, list[str]], env: dict[str, str], log_dir: Path) -> int:
    exit_requested = 0

    def request_stop(sig: int, _frame: object) -> None:
        nonlocal exit_requested
        exit_requested = 128 + sig

    processes: dict[str, subprocess.Popen[bytes]] = {}
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    handlers = {sig: signal.signal(sig, request_stop) for sig in signals}
    try:
        for name, command in commands.items():
            if exit_requested:
                break
            with (log_dir / f"{name}.log").open("xb") as log:
                processes[name] = subprocess.Popen(
                    command, cwd=REPO_ROOT if name == "dashboard" else None,
                    env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )

        while not exit_requested:
            for name, process in list(processes.items()):
                code = process.poll()
                if code is None:
                    continue
                if name == "receive" and code == 0:
                    del processes[name]
                    print("시작 확인: /scan과 /camera/image_raw 수신 중", flush=True)
                    continue
                print(f"{name} 실패 (exit={code})", file=sys.stderr)
                print_log_tail(log_dir / f"{name}.log")
                if name == "receive":
                    print_log_tail(log_dir / "camera.log")
                    print_log_tail(log_dir / "lidar.log")
                return 1
            time.sleep(0.1)
        return exit_requested
    finally:
        try:
            stop_drivers(list(processes.values()))
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def camera_command(
    package: str, device: Path, width: int, height: int, camera_info: Path | None = None,
) -> list[str]:
    prefix = subprocess.check_output(["ros2", "pkg", "prefix", package], text=True, timeout=10)
    if package == "usb_cam":
        executable = "usb_cam_node_exe"
        params = [
            "-p", "io_method:=mmap", "-p", "pixel_format:=mjpeg2rgb",
            "-p", f"image_width:={width}", "-p", f"image_height:={height}",
            "-p", "framerate:=30.0", "-p", "frame_id:=camera_optical_frame",
        ]
    else:
        executable = "v4l2_camera_node"
        params = [
            "-p", "pixel_format:=YUYV", "-p", "output_encoding:=rgb8",
            "-p", f"image_size:=[{width}, {height}]", "-p", "camera_frame_id:=camera_optical_frame",
        ]
    if camera_info is not None:
        params.extend(("-p", f"camera_info_url:={camera_info.as_uri()}"))
    return [
        str(Path(prefix.strip()) / "lib" / package / executable),
        "--ros-args", "-r", "__ns:=/camera", "-p", f"video_device:={device}", *params,
    ]


def dashboard_command(bind: IPv4Address | None, clients: list[IPv4Address]) -> list[str] | None:
    if bind is None:
        if clients:
            raise ValueError("--allow-client를 쓰려면 --dashboard-bind를 지정하세요.")
        return None
    bind_host = str(bind)
    if bind_host != "127.0.0.1":
        if not any(bind in subnet for subnet in LAN_NETWORKS):
            raise ValueError("대시보드는 Pi의 사설 IPv4 또는 127.0.0.1에 연결하세요.")
        if not clients:
            raise ValueError("LAN 접속을 허용할 기기의 사설 IPv4를 --allow-client로 지정하세요.")
    if len(clients) > 16 or any(
        not any(client in subnet for subnet in LAN_NETWORKS) for client in clients
    ):
        raise ValueError("--allow-client에는 사설 IPv4를 16개까지 지정할 수 있습니다.")
    command = [
        sys.executable, "-m", "yll.dashboard.server", "--live", "--bind", bind_host,
        "--port", str(DASHBOARD_PORT), "--fusion-config", str(REPO_ROOT / "configs/fusion.yaml"),
    ]
    for client in clients:
        command.extend(("--allow-client", str(client)))
    return command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lidar_device", type=Path, help="C1의 /dev/serial/by-id 경로")
    parser.add_argument("camera_device", type=Path, help="카메라의 /dev/v4l/by-id 캡처 경로")
    parser.add_argument("--image-size", type=int, nargs=2, default=(640, 480), metavar=("W", "H"))
    parser.add_argument(
        "--camera-driver", choices=("v4l2_camera", "usb_cam"), default="v4l2_camera",
        help="MJPG MMAP 캡처를 확인한 경우 usb_cam 선택",
    )
    parser.add_argument(
        "--dashboard-bind", type=IPv4Address, metavar="IPV4", help="Pi의 사설 IPv4 또는 127.0.0.1"
    )
    parser.add_argument(
        "--allow-client", type=IPv4Address, metavar="IPV4", action="append", default=[],
        help="대시보드 접속을 허용할 기기의 사설 IPv4 (반복 가능)",
    )
    parser.add_argument("--preview-hz", type=float, help="라이브 영상 목표 Hz (기본 15)")
    parser.add_argument("--preview-width", type=int, help="JPEG 미리보기 폭 상한 (기본 480)")
    parser.add_argument("--camera-hz", type=float, help="YOLO·자세 분석의 처리율 상한 (기본 5)")
    parser.add_argument("--camera-info", type=Path, help="카메라 내부 보정 YAML")
    parser.add_argument("--pose-map", type=Path, help="대시보드 자세용 실측 ArUco 기준 지도")
    parser.add_argument("--weights", type=Path, help="검증할 로컬 YOLO26n 가중치 또는 NCNN 폴더")
    parser.add_argument("--decision-model", type=Path, help="비교용 로컬 경량 판단 모델 JSON")
    parser.add_argument("--calibration", type=Path, help="검증한 LiDAR→카메라 보정 파일")
    parser.add_argument("--clock-offset-ns", type=int, help="검증한 카메라−LiDAR 시간차(ns)")
    args = parser.parse_args(argv)
    try:
        dashboard = dashboard_command(args.dashboard_bind, args.allow_client)
    except ValueError as exc:
        parser.error(str(exc))
    rate_options = (
        ("--preview-hz", args.preview_hz, 0.5, 30),
        ("--preview-width", args.preview_width, 160, 960),
        ("--camera-hz", args.camera_hz, 0.5, 10),
    )
    for option, value, minimum, maximum in rate_options:
        if value is not None and not minimum <= value <= maximum:
            parser.error(f"{option}은 {minimum} 이상 {maximum} 이하여야 합니다.")
        if value is not None and dashboard is None:
            parser.error(f"{option}에는 --dashboard-bind를 지정하세요.")
    if dashboard is None and any((
        args.pose_map, args.weights, args.decision_model, args.calibration,
        args.clock_offset_ns is not None,
    )):
        parser.error("자세·AI·대응 설정에는 --dashboard-bind를 지정하세요.")
    if args.pose_map and not args.camera_info:
        parser.error("--pose-map을 사용하려면 같은 영상 모드의 --camera-info를 지정하세요.")
    if args.clock_offset_ns is not None and not args.calibration:
        parser.error("--clock-offset-ns를 사용하려면 --calibration을 지정하세요.")
    if args.decision_model and (
        not args.weights or not args.calibration or args.clock_offset_ns is None
    ):
        parser.error("경량 판단 모델에는 YOLO 가중치·외부 보정·실측 시간차가 필요합니다.")
    for path in (args.camera_info, args.pose_map, args.decision_model, args.calibration):
        if path is not None and not path.expanduser().is_file():
            parser.error(f"로컬 설정 파일을 찾을 수 없습니다: {path}")
    if args.weights and not args.weights.expanduser().exists():
        parser.error(f"로컬 YOLO 가중치를 찾을 수 없습니다: {args.weights}")
    camera_info = args.camera_info.expanduser().resolve() if args.camera_info else None
    if dashboard is not None:
        for option, value, _, _ in rate_options:
            if value is not None:
                dashboard.extend((option, str(value)))
        for option, path in (
            ("--weights", args.weights), ("--calibration", args.calibration),
            ("--decision-model", args.decision_model), ("--pose-map", args.pose_map),
        ):
            if path is not None:
                dashboard.extend((option, str(path.expanduser().resolve())))
        if args.weights:
            dashboard.append("--ai-off")
        if args.pose_map:
            dashboard.extend(("--pose-intrinsics", str(camera_info)))
        if args.clock_offset_ns is not None:
            dashboard.extend(("--clock-offset-ns", str(args.clock_offset_ns)))

    if sys.platform != "linux" or os.environ.get("ROS_DISTRO") != "humble":
        parser.error("Pi에서 ROS 2 Humble과 sllidar_ros2 작업공간을 먼저 source 하세요.")
    width, height = args.image_size
    if not (2 <= width <= 1920 and width % 2 == 0 and 1 <= height <= 1080):
        parser.error("영상 크기는 카메라가 지원하는 짝수 폭과 1920×1080 이하 크기를 쓰세요.")
    for path in (args.lidar_device, args.camera_device):
        if not path.is_absolute() or not path.is_char_device():
            parser.error(f"장치 경로를 확인하세요: {path}")
        if not os.access(path, os.R_OK | os.W_OK):
            parser.error(f"장치 접근 권한을 확인하세요: {path}")

    import fcntl  # Linux에서만 사용한다.

    os.umask(0o077)
    log_root = Path.home() / "yll-sensor-logs"
    try:
        log_root.mkdir(mode=0o700, exist_ok=True)
        with (log_root / ".run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("이 실행기로 시작한 센서 프로세스가 이미 있습니다.", file=sys.stderr)
                return 1

            log_dir = Path(tempfile.mkdtemp(prefix="run-", dir=log_root))
            env = os.environ | {"ROS_LOCALHOST_ONLY": "1", "ROS_LOG_DIR": str(log_dir / "ros")}
            env.setdefault("ROS_DOMAIN_ID", "35")
            print(f"센서 시작 (ROS_DOMAIN_ID={env['ROS_DOMAIN_ID']}). 로그: {log_dir}", flush=True)
            receive_script = Path(__file__).resolve().with_name("check_sensor_topics.py")
            commands = {
                "lidar": [
                    "ros2", "launch", "sllidar_ros2", "sllidar_c1_launch.py",
                    f"serial_port:={args.lidar_device}",
                ],
                "camera": camera_command(
                    args.camera_driver, args.camera_device, width, height, camera_info,
                ),
                "receive": [
                    sys.executable, str(receive_script), "--warmup", "8", "--duration", "3",
                ],
            }
            if dashboard is not None:
                env["PYTHONPATH"] = os.pathsep.join(
                    filter(None, (str(REPO_ROOT / "src"), env.get("PYTHONPATH")))
                )
                commands["dashboard"] = dashboard
                print(
                    f"웹 대시보드 주소 http://{args.dashboard_bind}:{DASHBOARD_PORT}/", flush=True
                )
            return supervise(commands, env, log_dir)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"센서 실행기를 시작할 수 없습니다: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
