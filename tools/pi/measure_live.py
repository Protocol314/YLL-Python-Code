"""Measure two live YLL dashboard windows from Windows."""

from __future__ import annotations

import argparse
import base64
import ipaddress
import json
import queue
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
DEFAULT_WINDOW_S = 20
WINDOW_CHOICES_S = (DEFAULT_WINDOW_S, 40)
WARMUP_S = 5
TARGET_FPS = 10.0
MAX_DISPLAY_ATTEMPTS = 3
PRIVATE_NETWORKS = tuple(
    ipaddress.IPv4Network(network) for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)


class MeasurementError(Exception):
    """The current measurement cannot produce a complete result."""


class LineProcess:
    def __init__(self, command: list[str], out: Path, name: str) -> None:
        self.name = name
        self.inbox: queue.Queue[dict | None] = queue.Queue()
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            encoding="utf-8", errors="replace", bufsize=1,
        )
        self.readers = []
        for stream, label in ((self.process.stdout, "stdout"), (self.process.stderr, "stderr")):
            assert stream is not None
            reader = threading.Thread(
                target=self._read, args=(stream, out / f"{name}.{label}.log", label), daemon=True,
            )
            reader.start()
            self.readers.append(reader)

    def _read(self, stream: TextIO, path: Path, label: str) -> None:
        try:
            with stream, path.open("w", encoding="utf-8", buffering=1) as log:
                for line in stream:
                    log.write(line)
                    try:
                        message = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(message, dict):
                        self.inbox.put(message)
        finally:
            if label == "stdout":
                self.inbox.put(None)

    def send(self, message: str) -> None:
        assert self.process.stdin is not None
        try:
            self.process.stdin.write(message + "\n")
            self.process.stdin.flush()
        except OSError as exc:
            raise MeasurementError(f"{self.name}에 명령을 전달하지 못했습니다.") from exc

    def receive(self, predicate: Callable[[dict], bool], timeout: float, stage: str) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            try:
                message = self.inbox.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty as exc:
                raise MeasurementError(f"{stage} 시간 초과 ({self.name})") from exc
            if message is None:
                self.inbox.put(None)
                raise MeasurementError(
                    f"{stage} 중 {self.name}이 종료됐습니다. stderr 로그를 확인하세요."
                )
            if predicate(message):
                return message

    def stop(self, timeout: int = 8) -> int:
        if self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except OSError:
                pass
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        for reader in self.readers:
            reader.join(timeout=2)
        return self.process.returncode


class Browser:
    def __init__(self, process: LineProcess) -> None:
        self.process = process
        self.request_id = 0

    def call(self, action: str, timeout: float = 15, **parameters) -> dict:
        self.request_id += 1
        self.process.send(json.dumps({"id": self.request_id, "action": action, **parameters}))
        response = self.process.receive(
            lambda item: item.get("id") == self.request_id, timeout, f"브라우저 {action}",
        )
        if "error" in response:
            raise MeasurementError(f"브라우저 {action}: {response['error']}")
        if not isinstance(response.get("result"), dict):
            raise MeasurementError(f"브라우저 {action}의 응답 형식이 올바르지 않습니다.")
        return response["result"]


def remote_command(ros_domain: int) -> str:
    source = base64.b64encode((TOOLS / "check_sensor_topics.py").read_bytes()).decode("ascii")
    command = f"""source /opt/ros/humble/setup.bash || exit 2
export ROS_DOMAIN_ID={ros_domain} ROS_LOCALHOST_ONLY=1
set -o pipefail
printf '%s\\n' '{{"event":"remote_ready"}}'
while IFS= read -r request; do
    request=${{request%$'\\r'}}
    case "$request" in
        'measure 20') duration=20 ;;
        'measure 40') duration=40 ;;
        *) exit 2 ;;
    esac
    printf '%s' {source} | base64 --decode |
        python3 -u - --json --warmup {WARMUP_S} --duration "$duration"
    printf '{{"event":"probe_exit","code":%d}}\\n' "$?"
done
"""
    return "bash -c " + shlex.quote(command)


def measure(
    browser: Browser, remote: LineProcess | None, enabled: bool, result: dict, *, duration_s: int,
) -> None:
    result["ai"] = "on" if enabled else "off"
    print(f"AI {result['ai'].upper()} 준비 중", flush=True)
    result["controls"] = browser.call("set-ai", timeout=50, enabled=enabled)
    if remote is None:
        time.sleep(WARMUP_S)
    else:
        remote.send(f"measure {duration_s}")
        start = remote.receive(
            lambda item: item.get("event") in {"measurement_start", "probe_exit"},
            30, "ROS 2 수신 계측 시작",
        )
        if start["event"] != "measurement_start":
            raise MeasurementError(f"Pi ROS 2 수신 계측 시작 실패, 종료 코드 {start.get('code')}")
        if start.get("duration_s") != duration_s:
            raise MeasurementError("Pi ROS 2 계측 구간 길이가 요청과 다릅니다.")
        result["ros_started_at_ns"] = start.get("timestamp_ns")

    fps = result["fps"] = dict.fromkeys(
        ("camera_raw", "pi_jpeg", "browser_display", "yolo_analysis"),
    )
    result["browser_10_fps_pass"] = None
    browser_error = None
    print(f"AI {result['ai'].upper()} {duration_s}초 계측 중", flush=True)
    try:
        browser.call("begin", duration_s=duration_s)
        time.sleep(duration_s)
        result["dashboard"] = dashboard = browser.call("end")
        if dashboard.get("elapsed_s") != duration_s:
            raise MeasurementError("브라우저 계측 구간 길이가 요청과 다릅니다.")
        fps.update(pi_jpeg=dashboard["pi_jpeg_fps"], browser_display=dashboard["browser_fps"],
                   yolo_analysis=dashboard["yolo_fps"])
        displayed = fps["browser_display"]
        result["browser_10_fps_pass"] = None if displayed is None else displayed >= TARGET_FPS
    except MeasurementError as exc:
        browser_error = exc
        result["browser_error"] = str(exc)
    if remote is not None:
        summary = remote.receive(
            lambda item: "topics" in item or item.get("event") == "probe_exit",
            duration_s + 10, "ROS 2 수신 결과",
        )
        if "topics" not in summary:
            raise MeasurementError(f"Pi ROS 2 수신 결과 없음, 종료 코드 {summary.get('code')}")
        result["ros"] = summary
        exit_status = remote.receive(
            lambda item: item.get("event") == "probe_exit", 5, "ROS 2 종료",
        )
        camera = summary["topics"]["/camera/image_raw"]
        fps["camera_raw"] = camera["hz"]
        result["ros_valid"] = (
            exit_status["code"] == 0 and summary["ok"] and summary.get("duration_s") == duration_s
        )
    if browser_error is not None and "탭이 숨겨졌습니다" not in str(browser_error):
        raise browser_error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Windows PC에서 Pi 대시보드의 AI OFF/ON 상태를 각각 계측합니다.",
    )
    parser.add_argument("--pi-ip", required=True, help="Pi 사설 IPv4 주소")
    parser.add_argument("--ssh-user", default="yll", help="Pi SSH 계정")
    parser.add_argument("--port", type=int, default=8765, help="Pi 대시보드 포트")
    parser.add_argument("--ros-domain", type=int, default=35, help="Pi 대시보드 ROS 도메인")
    parser.add_argument("--browser", help="브라우저 실행 파일 경로")
    parser.add_argument(
        "--duration", type=int, choices=WINDOW_CHOICES_S, default=DEFAULT_WINDOW_S,
        help="AI 상태별 계측 시간(초, 기본값: %(default)s)",
    )
    parser.add_argument(
        "--retry-40", action="store_true", help="20초 계측에서 10 fps 미달 시 40초 재측정",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--interactive-ssh", action="store_true", help="현재 Windows 터미널에서 SSH 인증을 입력",
    )
    mode.add_argument(
        "--browser-only", action="store_true",
        help="대시보드 계측만 실행하고 원본 FPS는 미계측으로 기록",
    )
    args = parser.parse_args()
    try:
        address = ipaddress.IPv4Address(args.pi_ip)
    except ipaddress.AddressValueError:
        parser.error("--pi-ip에 Pi 사설 IPv4 주소를 지정하세요.")
    if not any(address in network for network in PRIVATE_NETWORKS):
        parser.error("--pi-ip에 Pi 사설 IPv4 주소를 지정하세요.")
    if not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", args.ssh_user):
        parser.error("--ssh-user 형식이 올바르지 않습니다.")
    if not 1 <= args.port <= 65535 or not 0 <= args.ros_domain <= 232:
        parser.error("포트 또는 ROS 도메인 값이 범위를 벗어났습니다.")
    if args.browser is not None and not Path(args.browser).is_file():
        parser.error("--browser에 브라우저 실행 파일 경로를 지정하세요.")
    if args.retry_40 and args.duration != DEFAULT_WINDOW_S:
        parser.error("--retry-40은 20초 기준 계측에 사용하세요.")
    return args


def passes_both(values: list[bool | None]) -> bool | None:
    if False in values:
        return False
    return None if None in values else True


def measure_windows(browser: Browser, remote: LineProcess | None, run: dict) -> None:
    duration_s = run["window_s"]
    for enabled in (False, True):
        for attempt in range(1, MAX_DISPLAY_ATTEMPTS + 1):
            window: dict = {"attempt": attempt}
            run["windows"].append(window)
            measure(browser, remote, enabled, window, duration_s=duration_s)
            if window["browser_10_fps_pass"] is not None or attempt == MAX_DISPLAY_ATTEMPTS:
                break
            run.setdefault("discarded_windows", []).append(run["windows"].pop())
            print("계측 탭이 숨겨진 구간을 보관하고 같은 상태를 다시 측정합니다.", flush=True)

    display = [row["browser_10_fps_pass"] for row in run["windows"]]
    jpeg = [row["fps"]["pi_jpeg"] for row in run["windows"]]
    run["browser_10_fps_pass"] = None if None in display else all(display)
    run["pi_jpeg_10_fps_pass"] = passes_both([
        None if value is None else value >= TARGET_FPS for value in jpeg
    ])
    run["both_10_fps_pass"] = passes_both([*display, run["pi_jpeg_10_fps_pass"]])
    complete = all(row.get("ros_valid") and None not in row["fps"].values()
                   for row in run["windows"])
    run["status"] = "complete" if complete else "partial"


def run_summary(run: dict, results: str) -> dict:
    return {
        "window_s": run["window_s"], "results": results, "status": run["status"],
        "browser_10_fps_pass": run.get("browser_10_fps_pass"),
        "pi_jpeg_10_fps_pass": run.get("pi_jpeg_10_fps_pass"),
        "both_10_fps_pass": run.get("both_10_fps_pass"),
    }


def main() -> int:
    args = parse_args()
    log_root = ROOT / "results" / "bench"
    log_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(tempfile.mkdtemp(prefix=f"pi_live_{stamp}_", dir=log_root))
    report: dict = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "dashboard_origin": f"http://{args.pi_ip}:{args.port}",
        "ros_domain_id": args.ros_domain,
        "window_s": args.duration, "warmup_s": WARMUP_S, "browser_target_fps": TARGET_FPS,
        "browser_only": args.browser_only, "windows": [], "status": "failed",
    }
    remote = None
    browser = None
    active_run = report
    print(f"로그 폴더 {out}", flush=True)
    try:
        node = shutil.which("node")
        if not node:
            raise MeasurementError("Node.js 22 이상이 필요합니다.")
        if not args.browser_only:
            ssh = shutil.which("ssh")
            if not ssh:
                raise MeasurementError("Windows OpenSSH 클라이언트를 찾지 못했습니다.")
            batch = "no" if args.interactive_ssh else "yes"
            remote = LineProcess([
                ssh, "-T", "-o", f"BatchMode={batch}", "-o", "NumberOfPasswordPrompts=1",
                "-o", "ConnectTimeout=8", "-o", "StrictHostKeyChecking=yes",
                "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
                f"{args.ssh_user}@{args.pi_ip}", remote_command(args.ros_domain),
            ], out, "pi_ros")
            remote.receive(lambda item: item.get("event") == "remote_ready",
                           120 if args.interactive_ssh else 16, "Pi SSH 준비")

        command = [node, str(TOOLS / "measure_live_browser.mjs"), report["dashboard_origin"]]
        if args.browser:
            command.append(str(Path(args.browser).resolve()))
        browser = Browser(LineProcess(command, out, "browser"))
        report["browser"] = browser.process.receive(
            lambda item: "ready" in item, 65, "브라우저 준비",
        )
        if report["browser"]["ready"] is not True:
            raise MeasurementError(report["browser"].get("error", "브라우저 시작 실패"))
        measure_windows(browser, remote, report)
        if args.retry_40 and report["both_10_fps_pass"] is False:
            print("JPEG 또는 브라우저 표시가 10 fps 미만이어서 40초씩 다시 계측합니다.", flush=True)
            report["initial"] = run_summary(report, "windows")
            active_run = report["retry_40"] = {"window_s": 40, "windows": [], "status": "failed"}
            measure_windows(browser, remote, active_run)
    except (MeasurementError, OSError, KeyError, TypeError, KeyboardInterrupt) as exc:
        report["error"] = str(exc) or "사용자가 계측을 중단했습니다."
        if any(any(value is not None for value in row.get("fps", {}).values())
               for row in active_run["windows"]):
            active_run["status"] = "partial"
        print(report["error"], flush=True)
    finally:
        if browser is not None:
            try:
                report["cleanup"] = browser.call("close", timeout=12)
            except MeasurementError as exc:
                report["cleanup_error"] = str(exc)
            finally:
                report["browser_exit_code"] = browser.process.stop(timeout=20)
            if report["browser_exit_code"] != 0 and active_run["status"] == "complete":
                active_run["status"] = "partial"
        if remote is not None:
            remote.stop()
        final_summary = run_summary(
            active_run, "windows" if active_run is report else "retry_40.windows",
        )
        report["final"] = final_summary
        report["status"] = final_summary["status"]
        (out / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    for run in (report, report.get("retry_40", {})):
        for window in run.get("windows", []):
            if "fps" in window:
                print(
                    f"{run['window_s']}초 AI {window['ai'].upper()} {json.dumps(window['fps'])}"
                    f" | 10 fps {window['browser_10_fps_pass']}"
                )
    print(f"결과 {out / 'summary.json'}")
    passed = final_summary["both_10_fps_pass" if args.retry_40 else "browser_10_fps_pass"]
    return 0 if final_summary["status"] == "complete" and passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
