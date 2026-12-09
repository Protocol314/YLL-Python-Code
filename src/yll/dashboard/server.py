"""합성 재생과 Pi 현장 관측 및 비교 설정을 제공한다."""

from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import secrets
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from yll.config import load_fusion_config, load_yaml
from yll.dashboard.live import LiveState
from yll.dashboard.replay import ReplayProvider
from yll.types import CalibrationRecord

WEB_DIR = Path(__file__).resolve().parent / "web"
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; "
    "img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; "
    "base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
)
_LAN_NETWORKS = tuple(ipaddress.IPv4Network(subnet) for subnet in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
))
_LIVE_ROUTES = {"/api/live/status", "/api/live/frame", "/api/live/preview"}
_CONTROL_FIELDS = {"camera", "lidar", "ai"}
_MAX_CONTROL_BODY = 256


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("duplicate JSON fields")
    return values


class DashboardServer(ThreadingHTTPServer):
    """재생은 루프백, 라이브는 루프백 또는 명시적으로 허용한 LAN에 제공한다."""

    daemon_threads = True

    def __init__(
        self,
        port: int,
        provider: ReplayProvider | None = None,
        *,
        live: LiveState | None = None,
        bind: str = "127.0.0.1",
        clients: tuple[str, ...] = (),
    ) -> None:
        if (provider is None) == (live is None):
            raise ValueError("Choose replay or live")
        bind_ip = ipaddress.IPv4Address(bind)
        if bind != "127.0.0.1" and (
            live is None or not clients or not any(bind_ip in subnet for subnet in _LAN_NETWORKS)
        ):
            raise ValueError("Live LAN mode requires private IPv4 addresses for the Pi and clients")
        if len(clients) > 16 or any(
            not any(ipaddress.IPv4Address(client) in subnet for subnet in _LAN_NETWORKS)
            for client in clients
        ):
            raise ValueError("Supply up to 16 private client IPv4 addresses")
        self.provider = provider
        self.live = live
        self.allowed_client_ips = frozenset(clients) | {bind}
        self.token = secrets.token_urlsafe(32)
        self.provider_lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(8)
        super().__init__((bind, port), DashboardHandler)

    def get_request(self):
        request, address = super().get_request()
        request.settimeout(4)
        return request, address

    def verify_request(self, request, client_address) -> bool:
        return client_address[0] in self.allowed_client_ips

    def process_request(self, request, client_address) -> None:
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def log_message(self, format: str, *args: object) -> None:
        # 요청 URL이나 인증 헤더를 터미널에 기록하지 않는다.
        pass

    def _send(
        self, status: HTTPStatus, body: bytes, content_type: str,
        *, headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        if status != HTTPStatus.NO_CONTENT:
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._send(status, message.encode("utf-8"), "text/plain; charset=utf-8")

    def _authorized_host(self) -> str | None:
        bind, port = self.server.server_address
        hosts = {f"{bind}:{port}"}
        if bind == "127.0.0.1":
            hosts.add(f"localhost:{port}")
        if port == 80:
            hosts |= {host.removesuffix(":80") for host in hosts}
        requested = self.headers.get_all("Host", [])
        allowed_clients = getattr(self.server, "allowed_client_ips", {"127.0.0.1"})
        if (len(requested) != 1 or requested[0] not in hosts
                or self.client_address[0] not in allowed_clients
                or "cross-site" in self.headers.get_all("Sec-Fetch-Site", [])):
            return None
        return requested[0]

    def _has_token(self, header: str) -> bool:
        tokens = self.headers.get_all(header, [])
        return (len(tokens) == 1 and len(tokens[0]) <= 128 and tokens[0].isascii()
                and secrets.compare_digest(tokens[0], self.server.token))

    def do_GET(self) -> None:
        if self._authorized_host() is None:
            self._error(HTTPStatus.FORBIDDEN, "접근할 수 없습니다.")
            return
        if len(self.path) > 256:
            self._error(HTTPStatus.BAD_REQUEST, "요청이 올바르지 않습니다.")
            return
        try:
            parsed = urlsplit(self.path)
        except ValueError:
            self._error(HTTPStatus.BAD_REQUEST, "요청이 올바르지 않습니다.")
            return
        if parsed.netloc or parsed.scheme or parsed.fragment:
            self._error(HTTPStatus.BAD_REQUEST, "요청이 올바르지 않습니다.")
            return
        if parsed.path in STATIC_FILES and not parsed.query:
            filename, content_type = STATIC_FILES[parsed.path]
            try:
                body = (WEB_DIR / filename).read_bytes()
            except OSError:
                self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "화면을 불러올 수 없습니다.")
                return
            self._send(HTTPStatus.OK, body, content_type)
            return
        live = getattr(self.server, "live", None)
        if parsed.path in _LIVE_ROUTES:
            self._send_live(live, parsed.path, parsed.query)
            return
        if live is not None:
            self._error(HTTPStatus.NOT_FOUND, "요청한 항목이 없습니다.")
            return
        if parsed.path not in {"/api/session", "/api/frame", "/api/verification"}:
            self._error(HTTPStatus.NOT_FOUND, "요청한 항목이 없습니다.")
            return
        if not self._has_token("X-YLL-Token"):
            self._error(HTTPStatus.FORBIDDEN, "접근할 수 없습니다.")
            return
        try:
            with self.server.provider_lock:
                if parsed.path == "/api/session" and not parsed.query:
                    result = self.server.provider.session()
                elif parsed.path == "/api/verification":
                    if not parsed.query:
                        result = self.server.provider.verification_snapshot()
                    else:
                        query = parse_qs(parsed.query, strict_parsing=True, max_num_fields=1)
                        scenes = query.get("scene", [])
                        if set(query) != {"scene"} or len(scenes) != 1:
                            raise ValueError("invalid verification scene")
                        result = self.server.provider.verification_snapshot(scenes[0])
                elif parsed.path == "/api/frame":
                    query = parse_qs(parsed.query, strict_parsing=True, max_num_fields=1)
                    indices = query.get("index", [])
                    if set(query) != {"index"} or len(indices) != 1:
                        raise ValueError("invalid index")
                    value = indices[0]
                    if not value.isascii() or not value.isdecimal() or len(value) > 6:
                        raise ValueError("invalid index")
                    result = self.server.provider.snapshot(int(value))
                else:
                    raise ValueError("invalid query")
            body = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, IndexError, KeyError):
            self._error(HTTPStatus.BAD_REQUEST, "요청한 장면을 확인할 수 없습니다.")
            return
        except Exception:  # noqa: BLE001 - 서버 오류의 내부 경로는 응답에 노출하지 않는다.
            logging.exception("합성 재생 처리에 실패했습니다")
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "재생 데이터를 불러올 수 없습니다.")
            return
        self._send(HTTPStatus.OK, body, "application/json; charset=utf-8")

    def do_POST(self) -> None:
        host = self._authorized_host()
        if host is None:
            self._error(HTTPStatus.FORBIDDEN, "접근할 수 없습니다.")
            return
        live = getattr(self.server, "live", None)
        if live is None or self.path != "/api/live/controls":
            self._error(HTTPStatus.NOT_FOUND, "요청한 항목이 없습니다.")
            return
        if self.server.server_address[1] == 80:
            host = host.removesuffix(":80")
        if (self.headers.get_all("Origin", []) != [f"http://{host}"]
                or not self._has_token("X-YLL-Control")):
            self._error(HTTPStatus.FORBIDDEN, "접근할 수 없습니다.")
            return
        if (len(self.headers.get_all("Content-Type", [])) != 1
                or self.headers.get_content_type() != "application/json"):
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "JSON 설정을 보내세요.")
            return
        lengths = self.headers.get_all("Content-Length", [])
        if (self.headers.get_all("Transfer-Encoding") or len(lengths) != 1
                or len(lengths[0]) > 3 or not lengths[0].isascii() or not lengths[0].isdecimal()):
            self._error(HTTPStatus.BAD_REQUEST, "요청 길이를 확인하세요.")
            return
        size = int(lengths[0])
        if not 0 < size <= _MAX_CONTROL_BODY:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "설정 요청의 크기를 확인하세요.")
            return
        try:
            raw = self.rfile.read(size)
            fields = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
            if (len(raw) != size or not isinstance(fields, dict) or set(fields) != _CONTROL_FIELDS
                    or not all(isinstance(value, bool) for value in fields.values())):
                raise ValueError("invalid control fields")
        except ValueError:
            self._error(HTTPStatus.BAD_REQUEST, "카메라·LiDAR·AI 설정에 참 또는 거짓을 보내세요.")
            return
        try:
            controls = live.set_controls(**fields)
        except ValueError as exc:
            self._error(HTTPStatus.CONFLICT, str(exc))
            return
        body = json.dumps({"controls": controls}, ensure_ascii=False).encode("utf-8")
        self._send(HTTPStatus.OK, body, "application/json; charset=utf-8")

    def _send_live(self, live: LiveState | None, route: str, query: str) -> None:
        if route == "/api/live/status" and not query:
            result = ({**live.status(), "control_token": self.server.token}
                      if live is not None else {"available": False})
        elif live is None:
            self._error(HTTPStatus.NOT_FOUND, "실시간 입력을 사용할 수 없습니다.")
            return
        elif route == "/api/live/frame" and not query:
            result = live.snapshot()
        elif route == "/api/live/preview":
            self._send_live_preview(live, query)
            return
        else:
            self._error(HTTPStatus.BAD_REQUEST, "요청이 올바르지 않습니다.")
            return
        body = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send(HTTPStatus.OK, body, "application/json; charset=utf-8")

    def _send_live_preview(self, live: LiveState, query: str) -> None:
        key, sequence = "after", None
        if query:
            try:
                args = parse_qs(query, strict_parsing=True, max_num_fields=1)
                (key, (value,)), = args.items()
                if (key not in ("after", "seq") or len(value) > 12
                        or not value.isascii() or not value.isdecimal()):
                    raise ValueError("invalid preview sequence")
                sequence = int(value)
            except ValueError:
                self._error(HTTPStatus.BAD_REQUEST, "올바른 영상 번호가 필요합니다.")
                return
        if key == "seq":
            jpeg = live.preview(sequence)
            if jpeg is None:
                self._error(HTTPStatus.NOT_FOUND, "해당 미리보기 프레임이 없습니다.")
                return
            self._send(HTTPStatus.OK, jpeg, "image/jpeg")
            return

        preview = live.latest_preview(sequence)
        if preview is None:
            self._send(HTTPStatus.NO_CONTENT, b"", "image/jpeg")
            return
        self._send(
            HTTPStatus.OK, preview.jpeg, "image/jpeg",
            headers={
                "X-YLL-Preview-Sequence": str(preview.sequence),
                "X-YLL-Control-Revision": str(preview.control_revision),
                "X-YLL-Session-ID": live.session_id,
            },
        )


def _run_live(args: argparse.Namespace) -> None:
    from yll.dashboard.decision_model import DecisionModel
    from yll.dashboard.live_ros import run_ros
    from yll.dashboard.pose import PoseEstimator

    calibration = (CalibrationRecord.from_dict(load_yaml(args.calibration))
                   if args.calibration else None)
    if args.clock_offset_ns is not None and (calibration is None or not calibration.is_validated):
        raise ValueError("--clock-offset-ns requires a field-validated --calibration")
    estimator = (PoseEstimator.from_files(args.pose_intrinsics, args.pose_map)
                 if args.pose_map else None)
    decision_model = DecisionModel(args.decision_model) if args.decision_model else None
    live = LiveState(
        load_fusion_config(args.fusion_config), weights_enabled=args.weights is not None,
        ai_enabled=False if args.ai_off else None,
        calibration=calibration, clock_offset_ns=args.clock_offset_ns,
        near_range_m=args.near_range_m, decision_model=decision_model,
        pose_max_age_ns=estimator.max_age_ns if estimator else None,
        fast_preview=not args.no_preview,
    )
    stop = threading.Event()
    with DashboardServer(
        args.port, live=live, bind=args.bind, clients=tuple(args.allow_client),
    ) as server:
        http = threading.Thread(target=server.serve_forever, daemon=True)
        scan = threading.Thread(target=live.sample_until, args=(stop, args.scan_hz), daemon=True)
        http.start()
        scan.start()
        print(f"실시간 현장 관측 http://{args.bind}:{args.port}/  (종료 Ctrl+C)", flush=True)
        try:
            run_ros(
                live, scan_topic=args.scan_topic, image_topic=args.image_topic,
                weights=args.weights,
                camera_hz=args.camera_hz, preview_hz=args.preview_hz,
                preview_width=args.preview_width, imgsz=args.imgsz,
                model_sha256=args.model_sha256, publish_preview=not args.no_preview,
                camera_controls=live.controls, pose_estimator=estimator,
            )
        finally:
            stop.set()
            server.shutdown()
            scan.join()
            http.join()


def main() -> None:
    parser = argparse.ArgumentParser(description="YLL 합성 재생 및 Pi 현장 관측")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--live", action="store_true", help="ROS 2 실시간 관측")
    parser.add_argument("--bind", default="127.0.0.1", help="Pi의 사설 IPv4 또는 루프백")
    parser.add_argument("--allow-client", action="append", default=[], help="허용할 사설 IPv4")
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument("--image-topic", default="/camera/image_raw")
    parser.add_argument("--scan-hz", type=float, default=2.0)
    parser.add_argument(
        "--camera-hz", type=float, default=5.0, help="카메라 분석 입력 속도 상한(Hz)",
    )
    parser.add_argument("--preview-hz", type=float, default=15.0, help="실시간 영상 송출 목표(Hz)")
    parser.add_argument("--preview-width", type=int, default=480)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--weights", type=Path, help="신뢰할 수 있는 로컬 NCNN 디렉터리 또는 .pt")
    parser.add_argument("--ai-off", action="store_true", help="추론을 끈 상태로 시작")
    parser.add_argument("--model-sha256", help="선택적 로컬 가중치 무결성 확인값")
    parser.add_argument("--decision-model", type=Path, help="로컬 연구용 경량 판단 모델 JSON")
    parser.add_argument("--pose-intrinsics", type=Path, help="자세용 원본 영상 보정 YAML")
    parser.add_argument("--pose-map", type=Path, help="측량한 카메라 기준 마커 YAML")
    parser.add_argument("--calibration", type=Path, help="원본 영상용 CalibrationRecord")
    parser.add_argument("--clock-offset-ns", type=int, help="실측한 카메라 시각 - LiDAR 시각(ns)")
    parser.add_argument("--fusion-config", type=Path, default=Path("configs/fusion.yaml"))
    parser.add_argument("--near-range-m", type=float, default=1.0, help="표시용 근접 기준, 실험값")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("포트는 1부터 65535까지 지정해야 합니다.")
    if args.live:
        if (not 0.5 <= args.scan_hz <= 5.0 or not 0.5 <= args.camera_hz <= 10.0
                or not 0.5 <= args.preview_hz <= 30.0
                or not 0.05 <= args.near_range_m <= 12.0 or not 160 <= args.preview_width <= 960
                or not 160 <= args.imgsz <= 640 or args.imgsz % 32):
            parser.error("실시간 표시 속도·거리·이미지 크기의 허용 범위를 확인하세요.")
        if args.model_sha256 and args.weights is None:
            parser.error("--model-sha256 requires --weights")
        if (args.pose_intrinsics is None) != (args.pose_map is None):
            parser.error("--pose-intrinsics와 --pose-map을 함께 지정하세요.")
        if args.decision_model is not None and (
            args.weights is None or args.calibration is None or args.clock_offset_ns is None
        ):
            parser.error(
                "--decision-model에는 --weights, --calibration, --clock-offset-ns가 필요합니다."
            )
        try:
            _run_live(args)
        except KeyboardInterrupt:
            pass
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            parser.exit(1, f"실시간 대시보드를 시작할 수 없습니다. {exc}\n")
        return
    if args.bind != "127.0.0.1" or args.allow_client:
        parser.error("LAN 입력은 --live에서만 지정할 수 있습니다.")
    provider = ReplayProvider()
    server = DashboardServer(args.port, provider)
    # 토큰은 콘솔 로그에 남기지 않고 브라우저의 URL fragment로만 전달한다.
    opened = webbrowser.open(f"http://127.0.0.1:{args.port}/#token={server.token}")
    if not opened:
        print("브라우저를 열지 못했습니다. 기본 브라우저 설정을 확인하고 다시 실행하세요.")
        server.server_close()
        return
    print("합성 재생 대시보드를 기본 브라우저에서 열었습니다.", flush=True)
    print("종료: Ctrl+C", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
