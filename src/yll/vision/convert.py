"""YOLO 추론 결과(배열) → :class:`~yll.types.VisionDetectionFrame`.

Colab 노트북과 이후 ROS 노드가 같은 변환 규칙을 쓰도록 순수 Python으로 둔다.
ultralytics에서는 ``result.boxes.xyxy/conf/cls``를 ``.tolist()``로 넘긴다. 이 값은 원본
영상(``result.orig_shape``) 좌표여야 하며, 범위를 벗어나면 계약 검증이 거부한다(letterbox 미복원
검출). 좌표를 조용히 잘라 맞추지 않는다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..io import sha256_file
from ..types import TimeDomain, VisionDetection, VisionDetectionFrame


def model_id_from_weights(path: str, family: str = "yolo26n") -> str:
    """가중치 파일 해시로 재현 가능한 ``model_id``를 만든다 (예: ``yolo26n:3f2a…``)."""
    return f"{family}:{sha256_file(path)[:16]}"


def frame_from_arrays(
    *,
    session_id: str,
    frame_id: str,
    stamp_ns: int,
    time_domain: TimeDomain,
    image_size_px: tuple[int, int],
    model_id: str,
    xyxy: Sequence[Sequence[float]],
    confidences: Sequence[float],
    class_ids: Sequence[int | float],
    class_names: Mapping[int, str],
    min_confidence: float,
    camera_optical_frame: str = "camera_optical_frame",
    calibration_id: str | None = None,
    inference_started_ns: int | None = None,
    inference_finished_ns: int | None = None,
    track_ids: Sequence[int | float | None] | None = None,
) -> VisionDetectionFrame:
    """``stamp_ns``는 **촬영 시각**이다. 추론 시각은 ``inference_*_ns``에만 넣는다."""
    n = len(xyxy)
    if (
        len(confidences) != n
        or len(class_ids) != n
        or (track_ids is not None and len(track_ids) != n)
    ):
        raise ValueError("xyxy, confidences, class_ids (and track_ids) must have equal length")
    detections = []
    for k in range(n):
        conf = float(confidences[k])
        if conf < min_confidence:
            continue
        cls = int(class_ids[k])
        track = None if track_ids is None or track_ids[k] is None else int(track_ids[k])
        detections.append(
            VisionDetection(
                detection_id=f"{frame_id}_d{k:03d}",
                class_id=cls,
                class_name=class_names[cls],
                confidence=conf,
                bbox_xyxy_px=tuple(float(v) for v in xyxy[k]),
                track_id=track,
            )
        )
    return VisionDetectionFrame(
        session_id=session_id,
        frame_id=frame_id,
        camera_optical_frame=camera_optical_frame,
        stamp_ns=stamp_ns,
        time_domain=time_domain,
        image_size_px=image_size_px,
        model_id=model_id,
        detections=tuple(detections),
        calibration_id=calibration_id,
        inference_started_ns=inference_started_ns,
        inference_finished_ns=inference_finished_ns,
    )
