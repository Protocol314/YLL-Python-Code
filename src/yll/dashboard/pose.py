"""측량한 ArUco 기준점과 원본 카메라 영상으로 자세를 계산한다."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import yaml

from ..io import sha256_text

_MAP_KEYS = {
    "reference", "reference_frame", "reference_note", "camera_optical_frame", "dictionary",
    "max_reprojection_error_px", "min_reprojection_error_gap_px", "min_horizontal_projection",
    "max_age_ms", "markers",
}
_POSE_FIELDS = (
    "quaternion_xyzw", "roll_deg", "pitch_deg", "yaw_deg", "heading_deg", "cardinal",
)
_OPTICAL_FROM_BODY = ((0, -1, 0), (0, 0, -1), (1, 0, 0))
# IPPE 입력의 수치 평면 판정과 동일한 자세 후보의 중복 제거에 사용한다.
_GEOMETRY_EPS = 1e-6
_DISTORTION_LENGTHS = {"plumb_bob": 5, "rational_polynomial": 8, "equidistant": 4}


class _PoseYamlLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError("자세 설정 파일에 중복 키가 있습니다.")
        return mapping


def invalidate_pose(pose: dict, status: str, reason: str) -> dict:
    """장애나 만료 시 취득 메타데이터를 유지하고 현재 자세의 유효값만 비운다."""
    return {**pose, **dict.fromkeys(_POSE_FIELDS), "status": status, "reason": reason}


def _read(path: str | Path) -> tuple[dict, str]:
    with Path(path).open("rb") as file:
        raw = file.read(128 * 1024 + 1)
    if len(raw) > 128 * 1024:
        raise ValueError("자세 설정 파일은 128 KiB 이하여야 합니다.")
    decoded = raw.decode("utf-8")
    try:
        data = yaml.load(decoded, Loader=_PoseYamlLoader)
    except yaml.YAMLError as exc:
        raise ValueError("자세 설정 파일의 YAML 형식이 잘못되었습니다.") from exc
    if not isinstance(data, dict):
        raise ValueError("자세 설정 파일은 YAML 매핑이어야 합니다.")
    return data, sha256_text(decoded)


def _positive(data: dict, key: str, maximum: float) -> float:
    value = data[key]
    if type(value) not in (int, float) or not 0 < value <= maximum:
        raise ValueError(f"{key}는 0보다 크고 {maximum} 이하여야 합니다.")
    return float(value)


def _matrix(data: Any, rows: int, cols: int, np: Any) -> Any:
    if not isinstance(data, dict) or data.get("rows") != rows or data.get("cols") != cols:
        raise ValueError(f"보정 행렬은 {rows}×{cols}여야 합니다.")
    values = data.get("data")
    if not isinstance(values, list) or len(values) != rows * cols:
        raise ValueError("보정 행렬의 원소 수가 일치하지 않습니다.")
    if any(type(value) not in (int, float) or not -1e9 <= value <= 1e9 for value in values):
        raise ValueError("보정 행렬에는 범위 내 유한한 숫자만 사용할 수 있습니다.")
    return np.array(values, dtype=np.float64).reshape(rows, cols)


def _orientation(
    world_from_optical: Any, reference: str, min_horizontal: float, cv2: Any, np: Any
) -> dict:
    world_from_body = world_from_optical @ _OPTICAL_FROM_BODY
    axis_angle = cv2.Rodrigues(world_from_body)[0].ravel()
    angle = float(np.linalg.norm(axis_angle))
    scale = math.sin(angle / 2) / angle if angle else 0.5
    quaternion = [*map(float, axis_angle * scale), math.cos(angle / 2)]
    east, north, up = world_from_optical[:, 2]
    horizontal = math.hypot(east, north)
    pitch = math.degrees(math.atan2(-up, horizontal))
    roll = yaw = heading = cardinal = reason = None
    if horizontal >= min_horizontal:
        roll = math.degrees(math.atan2(world_from_body[2, 1], world_from_body[2, 2]))
        yaw = math.degrees(math.atan2(north, east))
        if reference == "TRUE_NORTH":
            heading = math.degrees(math.atan2(east, north)) % 360.0
            if heading == 360.0:
                heading = 0.0
            cardinal = "NESW"[int((heading + 45.0) // 90.0) % 4]
    else:
        reason = "HEADING_UNDEFINED" if reference == "TRUE_NORTH" else "RPY_SINGULAR"
    return {
        "quaternion_xyzw": quaternion, "roll_deg": roll, "pitch_deg": pitch, "yaw_deg": yaw,
        "heading_deg": heading, "cardinal": cardinal, "reason": reason,
    }


class PoseEstimator:
    """한 카메라와 한 측량 기준계로 원본 영상의 자세를 추정한다."""

    @classmethod
    def from_files(
        cls, camera_info_path: str | Path, marker_map_path: str | Path
    ) -> PoseEstimator:
        intrinsics, camera_hash = _read(camera_info_path)
        marker_map, map_hash = _read(marker_map_path)
        return cls(intrinsics, marker_map, camera_hash, map_hash)

    def __init__(self, intrinsics: dict, marker_map: dict, camera_hash: str, map_hash: str) -> None:
        # 라이브 자세를 활성화할 때만 OpenCV/NumPy를 로드한다.
        import cv2
        import numpy as np

        self._cv2, self._np = cv2, np
        if marker_map.keys() != _MAP_KEYS:
            raise ValueError("카메라 자세 기준점 매핑의 필수 또는 알 수 없는 키를 확인하세요.")
        self._reference = marker_map["reference"]
        if self._reference not in ("LOCAL", "TRUE_NORTH"):
            raise ValueError("reference는 LOCAL 또는 TRUE_NORTH여야 합니다.")
        for key in ("reference_frame", "reference_note", "camera_optical_frame", "dictionary"):
            value = marker_map[key]
            if not isinstance(value, str) or not value.strip() or len(value) > 512:
                raise ValueError(f"{key}는 1–512자의 문자열이어야 합니다.")
        self._reference_frame = marker_map["reference_frame"]
        self._optical_frame = marker_map["camera_optical_frame"]
        self._max_error = _positive(marker_map, "max_reprojection_error_px", 100.0)
        self._min_gap = _positive(marker_map, "min_reprojection_error_gap_px", 100.0)
        self._min_horizontal = _positive(marker_map, "min_horizontal_projection", 1.0)
        self.max_age_ns = round(_positive(marker_map, "max_age_ms", 60_000.0) * 1_000_000)
        if not self.max_age_ns:
            raise ValueError("max_age_ms는 최소 1 ns에 해당해야 합니다.")

        dimensions = intrinsics.get("image_height"), intrinsics.get("image_width")
        if any(type(value) is not int or not 1 <= value <= 8192 for value in dimensions):
            raise ValueError("CameraInfo 너비와 높이는 1–8192 픽셀이어야 합니다.")
        self._image_shape = dimensions
        self._camera_matrix = _matrix(intrinsics.get("camera_matrix"), 3, 3, np)
        k = self._camera_matrix
        if not (
            k[0, 0] > 0 and k[1, 1] > 0 and k[0, 1] == k[1, 0] == 0
            and tuple(k[2]) == (0, 0, 1)
        ):
            raise ValueError("CameraInfo에 보정된 초점거리와 표준 카메라 행렬이 필요합니다.")
        distortion_model = intrinsics.get("distortion_model")
        if not isinstance(distortion_model, str) or distortion_model not in _DISTORTION_LENGTHS:
            raise ValueError("CameraInfo 왜곡 모델을 지원하지 않습니다.")
        self._fisheye = distortion_model == "equidistant"
        self._distortion = _matrix(
            intrinsics.get("distortion_coefficients"), 1, _DISTORTION_LENGTHS[distortion_model], np
        )
        self._camera_hash, self._map_hash = camera_hash, map_hash

        aruco = getattr(cv2, "aruco", None)
        dictionary_name = marker_map["dictionary"]
        if aruco is None:
            raise RuntimeError("설치한 OpenCV에서 ArUco 검출을 사용할 수 없습니다.")
        dictionary_id = getattr(aruco, dictionary_name, None)
        if not dictionary_name.startswith("DICT_") or type(dictionary_id) is not int:
            raise ValueError(f"지원하지 않는 ArUco 사전입니다. {dictionary_name}")
        dictionary = aruco.getPredefinedDictionary(dictionary_id)
        self._markers: dict[int, Any] = {}
        markers = marker_map["markers"]
        if not isinstance(markers, dict) or not 1 <= len(markers) <= 1024:
            raise ValueError("markers에 1–1024개 마커의 3D 모서리를 지정하세요.")
        for marker_id, points in markers.items():
            if isinstance(marker_id, str) and marker_id.isascii() and (
                1 <= len(marker_id) <= 4 and marker_id.isdecimal()
            ):
                marker_id = int(marker_id)
            if type(marker_id) is not int or not 0 <= marker_id < len(dictionary.bytesList):
                raise ValueError("markers의 ID가 선택한 ArUco 사전 범위를 벗어났습니다.")
            if marker_id in self._markers:
                raise ValueError(f"마커 {marker_id}가 설정에 중복되었습니다.")
            if not isinstance(points, list) or len(points) != 4 or any(
                not isinstance(point, list) or len(point) != 3 or any(
                    type(value) not in (int, float) or not -10_000 <= value <= 10_000
                    for value in point
                ) for point in points
            ):
                raise ValueError(f"마커 {marker_id}에 4개의 유효한 XYZ 좌표가 필요합니다.")
            xyz = np.array(points, dtype=np.float64)
            edges = np.roll(xyz, -1, axis=0) - xyz
            turns = np.cross(edges, np.roll(edges, -1, axis=0))
            if not (turns @ turns[0] > 0).all():
                raise ValueError(f"마커 {marker_id} 모서리는 둘레를 따라 순서대로 입력하세요.")
            self._markers[marker_id] = xyz
        if hasattr(aruco, "ArucoDetector"):
            self._detect = aruco.ArucoDetector(dictionary).detectMarkers
        else:
            self._detect = lambda gray: aruco.detectMarkers(gray, dictionary)

    def _candidates(self, world: Any, pixels: Any) -> list[tuple[float, Any, Any]]:
        cv2, np = self._cv2, self._np
        singular_values = np.linalg.svd(world - world.mean(axis=0), compute_uv=False)
        planar = singular_values[-1] <= singular_values[0] * _GEOMETRY_EPS
        method = cv2.SOLVEPNP_IPPE if planar else cv2.SOLVEPNP_SQPNP
        k, d = self._camera_matrix, self._distortion
        pixels_in = pixels.reshape(-1, 1, 2)
        if self._fisheye:
            corrected = cv2.fisheye.undistortPoints(pixels_in, k, d, P=k)
            if not np.isfinite(corrected).all() or (np.abs(corrected) > 100_000).any():
                return []
            fit = cv2.solvePnPGeneric(world, corrected, k, None, flags=method)
        else:
            fit = cv2.solvePnPGeneric(world, pixels_in, k, d, flags=method)
        candidates = []
        for rvec, tvec in zip(fit[1], fit[2], strict=True):
            if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
                continue
            rotation = cv2.Rodrigues(rvec)[0]
            if ((world @ rotation[2]) + tvec[2, 0] <= 0).any():
                continue
            if self._fisheye:
                projected = cv2.fisheye.projectPoints(world.reshape(-1, 1, 3), rvec, tvec, k, d)[0]
            else:
                projected = cv2.projectPoints(world, rvec, tvec, k, d)[0]
            delta = projected.reshape(-1, 2) - pixels
            rms = math.sqrt(float(np.mean(np.sum(delta * delta, axis=1))))
            if math.isfinite(rms):
                candidates.append((rms, rotation, tvec))
        return sorted(candidates, key=lambda candidate: candidate[0])

    def estimate(
        self, image: Any, *, frame_id: str, camera_optical_frame: str, stamp_ns: int,
        now_ns: int | None = None,
    ) -> dict:
        """BGR8 원본 영상의 자세와 취득 메타데이터. ROS 시계가 주어지면 입력 나이를 확인한다."""
        cv2, np = self._cv2, self._np
        pose = {
            **dict.fromkeys(_POSE_FIELDS),
            "status": "UNAVAILABLE", "reason": None, "source": "ARUCO", "marker_ids": [],
            "reference": self._reference, "reference_frame": self._reference_frame,
            "frame_id": frame_id, "camera_optical_frame": camera_optical_frame,
            "stamp_ns": stamp_ns,
            "calibration_id": self._camera_hash, "marker_map_id": self._map_hash,
            "reprojection_error_px": None,
        }
        if stamp_ns <= 0 or (now_ns is not None and now_ns < stamp_ns):
            pose["reason"] = "INVALID_STAMP"
        elif now_ns is not None and now_ns - stamp_ns > self.max_age_ns:
            pose.update(status="STALE", reason="EXPIRED")
        elif camera_optical_frame != self._optical_frame:
            pose["reason"] = "FRAME_MISMATCH"
        elif not isinstance(image, np.ndarray) or image.dtype != np.uint8 or (
            image.shape != (*self._image_shape, 3)
        ):
            pose["reason"] = "IMAGE_SHAPE_MISMATCH"
        else:
            try:
                self._estimate_image(image, pose)
            except (cv2.error, ValueError, np.linalg.LinAlgError):
                pose["reason"] = "POSE_ESTIMATION_FAILED"
        pose["completed_at_unix_ns"] = time.time_ns()
        return pose

    def _estimate_image(self, image: Any, pose: dict) -> None:
        cv2, np = self._cv2, self._np
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detect(gray)
        known = {} if ids is None else {
            int(index): points for index, points in zip(ids.ravel(), corners, strict=True)
            if int(index) in self._markers
        }
        if not known:
            pose["reason"] = "MARKER_NOT_VISIBLE"
            return
        if len(known) < sum(int(index) in self._markers for index in ids.ravel()):
            pose.update(status="AMBIGUOUS", reason="DUPLICATE_MARKER")
            return
        pose["marker_ids"] = marker_ids = sorted(known)
        world = np.concatenate([self._markers[index] for index in marker_ids])
        pixels = np.concatenate([known[index].reshape(4, 2) for index in marker_ids]).astype(
            np.float64
        )
        if not np.isfinite(pixels).all() or (pixels < 0).any() or (
            pixels >= (self._image_shape[1], self._image_shape[0])
        ).any():
            pose["reason"] = "INVALID_MARKER_CORNERS"
            return
        candidates = self._candidates(world, pixels)
        if not candidates:
            pose["reason"] = "NO_VALID_POSE"
            return
        error, rotation, translation = candidates[0]
        pose["reprojection_error_px"] = error
        if error > self._max_error:
            pose["reason"] = "REPROJECTION_ERROR"
            return
        for alternative_error, alternative_rotation, alternative_translation in candidates[1:]:
            same_pose = np.allclose(
                rotation, alternative_rotation, atol=_GEOMETRY_EPS, rtol=0
            ) and np.allclose(
                translation, alternative_translation, atol=_GEOMETRY_EPS, rtol=0
            )
            if not same_pose and alternative_error - error < self._min_gap:
                pose.update(status="AMBIGUOUS", reason="AMBIGUOUS_POSE")
                return
        pose.update(_orientation(rotation.T, self._reference, self._min_horizontal, cv2, np))
        pose["status"] = "VALID"
