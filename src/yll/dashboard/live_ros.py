"""Pi에서 원본 ROS 센서를 읽고 대시보드용 관측을 전달한다."""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable
from itertools import count
from pathlib import Path
from threading import Condition, Event, Thread
from typing import TYPE_CHECKING, Any, Protocol

from ..capture.ros_convert import laser_scan_from_msg, stamp_ns_from_header
from ..io import sha256_file, sha256_text
from ..types import LaserScanSample, TimeDomain, VisionDetectionFrame
from ..vision.convert import frame_from_arrays

if TYPE_CHECKING:
    from .live import LiveControls
    from .pose import PoseEstimator

LOGGER = logging.getLogger(__name__)
NCNN_FILES = ("model.ncnn.param", "model.ncnn.bin", "metadata.yaml")
MAX_IMAGE_BYTES = 32 * 1024 * 1024


class LivePublisher(Protocol):
    @property
    def session_id(self) -> str: ...

    @property
    def calibration_id(self) -> str | None: ...

    def update_scan(self, scan: LaserScanSample) -> None: ...

    def update_preview(
        self, jpeg: bytes, *, stamp_ns: int, control_revision: int | None = None,
    ) -> None: ...

    def update_camera(
        self,
        frame: VisionDetectionFrame | None,
        jpeg: bytes | None,
        *,
        stamp_ns: int,
        frame_id: str,
        width: int,
        height: int,
        vision_error: str | None = None,
        control_revision: int | None = None,
        camera_pose: dict | None = None,
    ) -> None: ...


def model_artifact_sha256(path: Path) -> str:
    """로컬 PT 파일 또는 Ultralytics NCNN 내보내기 결과의 지문을 계산한다."""
    if path.is_file() and path.suffix == ".pt":
        return sha256_file(path)
    if path.is_dir() and path.name.endswith("_ncnn_model"):
        params = list(path.glob("*.param"))
        files = [path / name for name in NCNN_FILES]
        if params == files[:1] and all(p.is_file() and p.stat().st_size for p in files):
            return sha256_text("\n".join(f"{p.name} {sha256_file(p)}" for p in files))
    raise ValueError(
        "로컬 .pt 파일 또는 model.ncnn.param, model.ncnn.bin, metadata.yaml을 포함한 "
        "*_ncnn_model 디렉터리를 지정하세요."
    )


def _decode_image(msg: Any, cv2: Any, np: Any, *, preview_width: int | None = None) -> Any:
    converters = {"rgb8": cv2.COLOR_RGB2BGR, "mono8": cv2.COLOR_GRAY2BGR, "bgr8": None}
    if msg.encoding not in converters:
        raise ValueError(f"지원하지 않는 Image 인코딩 {msg.encoding!r}")
    channels = 1 if msg.encoding == "mono8" else 3
    width, height, step = int(msg.width), int(msg.height), int(msg.step)
    row_bytes = width * channels
    size = step * height
    if width <= 0 or height <= 0 or step < row_bytes or not 0 < size <= MAX_IMAGE_BYTES:
        raise ValueError("Image 너비, 높이 또는 행 길이가 유효 범위를 벗어났습니다.")
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if raw.size != size:
        raise ValueError("Image 데이터 길이가 step × height와 일치하지 않습니다.")
    pixels = raw.reshape(height, step)[:, :row_bytes]
    if channels > 1:
        pixels = pixels.reshape(height, width, channels)
    if preview_width is not None and width > preview_width:
        pixels = _resize_preview(pixels, cv2, preview_width)
    convert = converters[msg.encoding]
    return np.ascontiguousarray(pixels) if convert is None else cv2.cvtColor(pixels, convert)


def _resize_preview(image: Any, cv2: Any, width: int) -> Any:
    height, original_width = image.shape[:2]
    scaled_height = max(1, round(height * width / original_width))
    return cv2.resize(image, (width, scaled_height), interpolation=cv2.INTER_AREA)


def _encode_preview(image: Any, cv2: Any, width: int, quality: int) -> bytes:
    if image.shape[1] > width:
        image = _resize_preview(image, cv2, width)
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG 인코딩 실패")
    return jpeg.tobytes()


def _load_yolo(weights: Path) -> Any:
    # 버전 8.4의 환경 변수로 네트워크 확인과 누락 의존성 자동 설치를 끈다.
    os.environ["YOLO_OFFLINE"] = "True"
    os.environ["YOLO_AUTOINSTALL"] = "False"
    if weights.is_dir():
        # AutoBackend의 설치 검사 전에 로컬 의존성의 존재를 확인한다.
        __import__("ncnn")
    from ultralytics import YOLO

    return YOLO(str(weights), task="detect")


class _LatestCameraWorker:
    """카메라 프레임을 한 개만 보관하고 ROS 스핀과 분리해 처리한다."""

    def __init__(
        self, process: Callable[[Any], None], rate_hz: float, *, name: str = "yll-camera",
        fixed_cadence: bool = False,
    ) -> None:
        self._condition = Condition()
        self._pending: Any = None
        self._closed = False
        self._process = process
        self._period = 1.0 / rate_hz
        self._fixed_cadence = fixed_cadence
        self._thread = Thread(target=self._run, name=name, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit(self, msg: Any) -> None:
        with self._condition:
            pending = self._pending is not None
            self._pending = msg
            if not pending:
                self._condition.notify()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        next_frame = 0.0
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                while not self._closed and (remaining := next_frame - time.monotonic()) > 0:
                    self._condition.wait(timeout=remaining)
                if self._closed:
                    return
                msg = self._pending
                self._pending = None
            started = time.monotonic()
            # 미리보기는 타이머의 작은 지연이 매 프레임 누적되지 않게 한다.
            if not self._fixed_cadence or started - next_frame >= self._period:
                next_frame = started
            next_frame += self._period
            self._process(msg)


def run_ros(
    publisher: LivePublisher,
    *,
    scan_topic: str = "/scan",
    image_topic: str = "/image_raw",
    weights: Path | None = None,
    camera_hz: float = 2.0,
    preview_hz: float | None = None,
    preview_width: int = 480,
    imgsz: int = 320,
    jpeg_quality: int = 70,
    confidence: float = 0.25,
    model_sha256: str | None = None,
    publish_preview: bool = True,
    camera_controls: Callable[[], LiveControls] | None = None,
    pose_estimator: PoseEstimator | None = None,
    ros_args: list[str] | None = None,
    ready: Event | None = None,
) -> None:
    """Humble 메인 스레드에서 스핀한다. 이미지와 숫자는 동일한 촬영 프레임에서 얻는다."""
    if not math.isfinite(camera_hz) or not 0 < camera_hz <= 30:
        raise ValueError("camera_hz는 0Hz 초과, 30Hz 이하여야 합니다.")
    if preview_hz is not None and not 0 < preview_hz <= 30:
        raise ValueError("preview_hz는 0Hz 초과, 30Hz 이하여야 합니다.")
    if preview_width <= 0 or imgsz <= 0 or not 0 <= jpeg_quality <= 100:
        raise ValueError("미리보기 폭, imgsz, JPEG 품질을 확인하세요.")
    if not 0 <= confidence <= 1:
        raise ValueError("confidence는 0에서 1 사이여야 합니다.")

    fingerprint = ""
    if weights is not None:
        weights = Path(weights).expanduser().resolve()
        fingerprint = model_artifact_sha256(weights)
    if model_sha256 is not None and model_sha256.lower() != fingerprint:
        raise ValueError("로컬 모델 파일의 SHA-256이 지정값과 일치하지 않습니다.")

    try:
        import rclpy
        from rclpy.executors import ExternalShutdownException
        from rclpy.qos import QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import Image, LaserScan
    except ImportError as exc:
        raise RuntimeError("ROS 2 Humble 환경과 sensor_msgs를 불러오지 못했습니다.") from exc
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("현재 Python에서 OpenCV와 NumPy를 불러오지 못했습니다.") from exc

    scan_ids, frame_ids = count(), count()
    warnings: dict[str, float] = {}
    model = None
    model_error = None

    def warn(kind: str, exc: Exception) -> None:
        now = time.monotonic()
        if now >= warnings.get(kind, 0.0):
            warnings[kind] = now + 5.0
            LOGGER.warning("%s: %s", kind, exc)

    def on_scan(msg: Any) -> None:
        try:
            scan = laser_scan_from_msg(
                msg, session_id=publisher.session_id, scan_id=f"scan_{next(scan_ids):08d}"
            )
        except (ValueError, TypeError) as exc:
            warn("LiDAR 메시지 해석 실패", exc)
            return
        # 샘플링은 LiveState가 한다. 원본 scan을 저장하거나 재발행하지 않는다.
        publisher.update_scan(scan)

    def camera_current(controls: LiveControls | None) -> bool:
        return camera_controls is None or (
            controls is not None and controls.revision == camera_controls().revision
        )

    def read_camera(msg: Any, *, preview_width: int | None = None) -> tuple[Any, int, str] | None:
        try:
            stamp_ns = stamp_ns_from_header(msg.header)
            optical_frame = str(msg.header.frame_id)
            if not optical_frame:
                raise ValueError("Image header.frame_id가 비어 있습니다.")
            return _decode_image(msg, cv2, np, preview_width=preview_width), stamp_ns, optical_frame
        except (ValueError, TypeError, cv2.error) as exc:
            warn("카메라 메시지 해석 실패", exc)
            return None

    def process_preview(job: tuple[Any, LiveControls | None]) -> None:
        msg, controls = job
        if not camera_current(controls):
            return
        decoded = read_camera(msg, preview_width=preview_width)
        if decoded is None:
            return
        image, stamp_ns, _ = decoded
        try:
            jpeg = _encode_preview(image, cv2, preview_width, jpeg_quality)
        except (ValueError, cv2.error) as exc:
            warn("카메라 미리보기 변환 실패", exc)
            return
        if camera_current(controls):
            publisher.update_preview(
                jpeg, stamp_ns=stamp_ns, control_revision=controls.revision if controls else None,
            )

    preview_worker = (
        _LatestCameraWorker(process_preview, preview_hz, name="yll-preview", fixed_cadence=True)
        if preview_hz is not None and publish_preview else None
    )

    def process_camera(job: tuple[Any, LiveControls | None]) -> None:
        nonlocal model, model_error
        msg, controls = job
        if not camera_current(controls) or (decoded := read_camera(msg)) is None:
            return
        image, stamp_ns, optical_frame = decoded
        height, width = image.shape[:2]
        frame_id = f"image_{next(frame_ids):08d}"
        should_predict = weights is not None and (controls is None or controls.ai)
        frame, jpeg, vision_error = None, None, model_error if should_predict else None
        if not camera_current(controls):
            return
        if should_predict and model_error is None:
            try:
                if model is None:
                    model = _load_yolo(weights)
            except Exception as exc:
                model_error = vision_error = "YOLO 모델을 불러오지 못했습니다."
                warn(vision_error, exc)
        if not camera_current(controls):
            return
        if should_predict and model is not None:
            try:
                started_ns = time.time_ns()
                result = model.predict(
                    image, device="cpu", imgsz=imgsz, conf=confidence, verbose=False, save=False
                )[0]
                finished_ns = time.time_ns()
                valid_clock = stamp_ns <= started_ns <= finished_ns
                if result.orig_shape != (height, width) or result.boxes is None:
                    raise ValueError("탐지 결과 좌표를 원본 영상과 맞출 수 없습니다.")
                boxes = result.boxes
                frame = frame_from_arrays(
                    session_id=publisher.session_id,
                    frame_id=frame_id,
                    stamp_ns=stamp_ns,
                    time_domain=TimeDomain.ROS_TIME,
                    image_size_px=(width, height),
                    model_id=f"yolo26n:{fingerprint[:16]}",
                    xyxy=boxes.xyxy.tolist(),
                    confidences=boxes.conf.tolist(),
                    class_ids=boxes.cls.tolist(),
                    class_names=result.names,
                    min_confidence=confidence,
                    camera_optical_frame=optical_frame,
                    calibration_id=publisher.calibration_id,
                    inference_started_ns=started_ns if valid_clock else None,
                    inference_finished_ns=finished_ns if valid_clock else None,
                )
            except Exception as exc:
                vision_error = "YOLO 추론에 실패했습니다."
                warn(vision_error, exc)
        if not camera_current(controls):
            return
        if publish_preview and (preview_worker is None or frame is not None):
            try:
                jpeg = _encode_preview(image, cv2, preview_width, jpeg_quality)
            except (ValueError, cv2.error) as exc:
                warn("카메라 미리보기 변환 실패", exc)
        if not camera_current(controls):
            return
        metadata: dict[str, Any] = {}
        if controls is not None:
            metadata["control_revision"] = controls.revision
        if pose_estimator is not None:
            metadata["camera_pose"] = pose_estimator.estimate(
                image, frame_id=frame_id, camera_optical_frame=optical_frame, stamp_ns=stamp_ns,
                now_ns=time.time_ns(),
            )
        publisher.update_camera(
            frame,
            jpeg,
            stamp_ns=stamp_ns,
            frame_id=frame_id,
            width=width,
            height=height,
            vision_error=vision_error,
            **metadata,
        )

    worker = _LatestCameraWorker(process_camera, camera_hz)

    def on_camera(msg: Any) -> None:
        controls = camera_controls() if camera_controls is not None else None
        if controls is None or controls.camera:
            job = (msg, controls)
            if preview_worker is not None:
                preview_worker.submit(job)
            if (preview_worker is None or pose_estimator is not None
                    or (weights is not None and (controls is None or controls.ai))):
                worker.submit(job)

    qos = QoSProfile(
        history=qos_profile_sensor_data.history,
        reliability=qos_profile_sensor_data.reliability,
        durability=qos_profile_sensor_data.durability,
        depth=1,
    )
    rclpy.init(args=ros_args if ros_args is not None else [])
    node = None
    started = []
    try:
        node = rclpy.create_node("yll_dashboard")
        node.create_subscription(LaserScan, scan_topic, on_scan, qos)
        node.create_subscription(Image, image_topic, on_camera, qos)
        for camera_worker in (worker, preview_worker):
            if camera_worker is not None:
                camera_worker.start()
                started.append(camera_worker)
        if ready is not None:
            ready.set()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for camera_worker in reversed(started):
            camera_worker.close()
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
