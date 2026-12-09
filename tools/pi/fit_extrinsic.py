"""ROS 카메라 내부 보정 및 LiDAR 평면 대응점으로 외부 보정 후보를 생성한다."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml

from yll.io import sha256_file, write_json
from yll.types import CalibrationRecord, DistortionModel


def _points(
    entries: list[dict], minimum: int, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    if len(entries) < minimum:
        raise ValueError(f"서로 다른 대응점이 {minimum}개 이상 필요합니다.")
    xy = np.asarray([row["lidar_xy_m"] for row in entries], dtype=np.float64)
    uv = np.asarray([row["image_uv_px"] for row in entries], dtype=np.float64)
    if xy.shape != (len(entries), 2) or uv.shape != xy.shape:
        raise ValueError("각 대응점의 lidar_xy_m과 image_uv_px는 숫자 두 개여야 합니다.")
    if not np.isfinite(xy).all() or not np.isfinite(uv).all():
        raise ValueError("대응점 좌표는 유한한 값이어야 합니다.")
    if not ((uv >= 0) & (uv < (width, height))).all():
        raise ValueError("원본 영상 밖의 대응점이 있습니다.")
    for points in (xy, uv):
        if len(np.unique(points, axis=0)) != len(points):
            raise ValueError("한 그룹 안에 중복된 대응점이 있습니다.")
        if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
            raise ValueError("대응점이 한 직선 위에 있습니다. 거리와 좌우 위치를 바꿔 수집하세요.")
    xyz = np.column_stack((xy, np.zeros(len(xy))))
    return xyz, uv


def _errors(xyz, uv, rvec, tvec, matrix, dist) -> np.ndarray:
    projected, _ = cv2.projectPoints(xyz, rvec, tvec, matrix, dist)
    return np.linalg.norm(projected.reshape(-1, 2) - uv, axis=1)


def _rms(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(errors))))


def fit_record(
    camera: dict,
    points: dict,
    *,
    min_fit_gap_px: float = 1.0,
    max_held_out_rms_px: float | None = None,
    input_digests: str = "",
) -> CalibrationRecord:
    """준비된 대응점에서 IPPE 후보를 추정하고 별도 대응점으로 평가한다."""
    for value in (min_fit_gap_px, max_held_out_rms_px):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("잔차 기준은 유한한 양수여야 합니다.")
    width, height = camera["image_width"], camera["image_height"]
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise ValueError("camera.yaml의 image_width와 image_height를 확인하세요.")
    model = DistortionModel(camera["distortion_model"])
    coeff_count = {DistortionModel.PLUMB_BOB: 5, DistortionModel.RATIONAL_POLYNOMIAL: 8}
    if model not in coeff_count:
        raise ValueError("plumb_bob 또는 rational_polynomial ROS 내부 보정만 지원합니다.")
    matrix = np.asarray(camera["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
    dist = np.asarray(camera["distortion_coefficients"]["data"], dtype=np.float64)
    if dist.shape != (coeff_count[model],):
        raise ValueError("카메라 왜곡 계수 개수가 distortion_model과 다릅니다.")
    if not np.isfinite(matrix).all() or not np.isfinite(dist).all() or matrix[0, 1] != 0:
        raise ValueError("유한한 카메라 행렬과 계수가 필요하며 OpenCV 경로는 skew=0을 사용합니다.")

    xyz, uv = _points(points["fit"], 6, width, height)
    check_xyz, check_uv = _points(points["held_out"], 3, width, height)
    if set(map(tuple, xyz)) & set(map(tuple, check_xyz)):
        raise ValueError("적합용과 검증용은 서로 다른 LiDAR 좌표를 사용하세요.")
    synthetic = points.get("is_synthetic", False)
    if type(synthetic) is not bool:
        raise ValueError("is_synthetic은 JSON 불리언이어야 합니다.")

    _, rotations, translations, _ = cv2.solvePnPGeneric(
        xyz, uv, matrix, dist, flags=cv2.SOLVEPNP_IPPE
    )
    solutions = []
    for rvec, tvec in zip(rotations, translations, strict=True):
        rotation, _ = cv2.Rodrigues(rvec)
        translation = tvec[:, 0]
        fit_depth = (xyz @ rotation.T + translation)[:, 2]
        if np.all(fit_depth > 0):
            error = _rms(_errors(xyz, uv, rvec, tvec, matrix, dist))
            if math.isfinite(error):
                solutions.append((error, rotation, translation, rvec, tvec))
    if not solutions:
        raise ValueError("적합 대응점 모두가 카메라 전방에 있는 외부 보정 후보를 찾지 못했습니다.")
    solutions.sort(key=lambda result: result[0])
    fit_error, rotation, translation, rvec, tvec = solutions[0]
    gap = solutions[1][0] - fit_error if len(solutions) > 1 else None
    ambiguous = gap is not None and gap < min_fit_gap_px
    check_depth = (check_xyz @ rotation.T + translation)[:, 2]
    held_out_error = None
    held_out_points = []
    if np.all(check_depth > 0):
        errors = _errors(check_xyz, check_uv, rvec, tvec, matrix, dist)
        error = _rms(errors)
        if math.isfinite(error):
            held_out_error = error
            held_out_points = [round(float(value), 3) for value in errors]

    validated = bool(
        not synthetic
        and not ambiguous
        and max_held_out_rms_px is not None
        and held_out_error is not None
        and held_out_error <= max_held_out_rms_px
    )
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return CalibrationRecord(
        calibration_id=points["calibration_id"],
        created_utc=datetime.now(timezone.utc).isoformat(),
        source_frame=points["source_frame"],
        target_frame=points["target_frame"],
        image_size_px=(width, height),
        camera_matrix=tuple(map(tuple, matrix.tolist())),
        distortion_model=model,
        distortion_coeffs=tuple(dist.tolist()),
        images_rectified=False,
        T_camera_laser=tuple(map(tuple, transform.tolist())),
        intrinsic_rms_px=None,
        extrinsic_heldout_residual_px=held_out_error,
        sample_count=len(xyz) + len(check_xyz),
        is_synthetic=synthetic,
        is_validated=validated,
        notes=(
            f"IPPE. 적합 {len(xyz)}개 RMS {fit_error:.3f}px. 검증 {len(check_xyz)}개 "
            f"RMS {held_out_error!r}px. 후보간 적합 RMS 차이 {gap!r}px. "
            f"모호성 {ambiguous}. 최소 후보간 차이 {min_fit_gap_px}px. "
            f"검증용 RMS 상한 {max_held_out_rms_px!r}px. 검증점별 오차(px, 입력 순서) "
            f"{held_out_points}. {input_digests}"
        ).strip(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-info", type=Path, required=True, help="ROS 카메라 내부 보정 YAML")
    parser.add_argument("--points", type=Path, required=True, help="적합용·검증용 대응점 JSON")
    parser.add_argument("--output", type=Path, required=True, help="새 CalibrationRecord JSON 경로")
    parser.add_argument(
        "--min-fit-gap-px", type=float, default=1.0, help="후보의 최소 적합 RMS 차이"
    )
    parser.add_argument("--max-held-out-rms-px", type=float, help="수집 전에 정한 검증용 RMS 상한")
    args = parser.parse_args()
    try:
        camera = yaml.safe_load(args.camera_info.read_text(encoding="utf-8"))
        points = json.loads(args.points.read_text(encoding="utf-8"))
        record = fit_record(
            camera,
            points,
            min_fit_gap_px=args.min_fit_gap_px,
            max_held_out_rms_px=args.max_held_out_rms_px,
            input_digests=(
                f"camera_sha256={sha256_file(args.camera_info)} "
                f"points_sha256={sha256_file(args.points)}"
            ),
        )
        write_json(args.output, record)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError, cv2.error) as exc:
        parser.exit(1, f"외부 보정 후보 생성 실패: {exc}\n")
    print(f"{args.output} | is_validated={record.is_validated}")
    print(record.notes)


if __name__ == "__main__":
    main()
