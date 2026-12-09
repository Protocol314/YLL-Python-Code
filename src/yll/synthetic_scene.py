"""장면 기하로 RGB·단일 평면 LiDAR·독립 정답을 동시에 생성한다.

이 렌더러는 투명/반사·원근 가림·카메라 노이즈·움직임·실제 재질을 표현하지 않는
정적 도식이며 물리 센서 측정이 아니다. 표면 무늬·바닥 무늬·밝기는 단순 시각적
교란이지 실제 반사율이나 조명 시뮬레이션이 아니다. Pillow/numpy는 렌더링 시에만 필요하다.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace

from .types import CalibrationRecord, DistortionModel, LaserScanSample, TimeDomain


@dataclass(frozen=True, kw_only=True)
class SyntheticSceneSpec:
    session_id: str
    scene_id: str
    object_id: str
    physical_object_id: str
    stamp_ns: int  # 스캔 첫 광선의 가상 취득 시각
    lidar_height_m: float
    camera_height_m: float
    object_near_x_m: float
    object_center_y_m: float
    object_width_m: float
    object_depth_m: float
    object_min_z_m: float
    object_max_z_m: float
    wall_x_m: float
    robot_min_z_m: float
    robot_max_z_m: float
    robot_max_x_m: float
    robot_half_width_m: float
    ray_count: int
    scan_time_s: float
    range_min_m: float
    range_max_m: float
    seed: int
    image_width_px: int
    image_height_px: int
    focal_x_px: float
    focal_y_px: float
    object_rgb: tuple[int, int, int]
    wall_rgb: tuple[int, int, int]
    floor_rgb: tuple[int, int, int]
    range_noise_std_m: float
    dropout_probability: float
    # 장면 기하와 독립적인 도식 표면 변형. 기본값은 기존 렌더와 바이트 단위로 동일하다.
    object_texture: str = "solid"
    background_pattern: str = "flat"
    texture_spacing_px: int = 16
    pattern_spacing_px: int = 80
    texture_contrast: float = 0.20
    pattern_contrast: float = 0.10
    illumination: float = 1.0


@dataclass(frozen=True, kw_only=True)
class SceneTruth:
    object_id: str
    physical_object_id: str
    bbox_xyxy_px: tuple[float, float, float, float]
    is_true_hazard: bool


@dataclass(frozen=True, kw_only=True)
class SyntheticScene:
    image_rgb: object  # numpy.ndarray: optional vision dependency
    scan: LaserScanSample
    calibration: CalibrationRecord
    truth: SceneTruth
    camera_stamp_ns: int


def _validate(spec: SyntheticSceneSpec) -> None:
    if not all((spec.session_id, spec.scene_id, spec.object_id, spec.physical_object_id)):
        raise ValueError("scene and object identifiers must be nonempty")
    if not isinstance(spec.stamp_ns, int) or isinstance(spec.stamp_ns, bool) or spec.stamp_ns < 0:
        raise ValueError("stamp_ns must be a nonnegative integer")
    if (
        not isinstance(spec.ray_count, int)
        or isinstance(spec.ray_count, bool)
        or spec.ray_count < 4
        or spec.ray_count % 2 != 0
    ):
        raise ValueError("ray_count must be even and >= 4")
    values = (
        spec.lidar_height_m,
        spec.camera_height_m,
        spec.object_near_x_m,
        spec.object_center_y_m,
        spec.object_width_m,
        spec.object_depth_m,
        spec.object_min_z_m,
        spec.object_max_z_m,
        spec.wall_x_m,
        spec.robot_min_z_m,
        spec.robot_max_z_m,
        spec.robot_max_x_m,
        spec.robot_half_width_m,
        spec.scan_time_s,
        spec.range_min_m,
        spec.range_max_m,
        spec.focal_x_px,
        spec.focal_y_px,
        spec.range_noise_std_m,
        spec.dropout_probability,
    )
    if not all(math.isfinite(x) for x in values):
        raise ValueError("scene parameters must be finite")
    if (
        spec.lidar_height_m < 0
        or spec.camera_height_m < 0
        or spec.object_min_z_m < 0
        or spec.object_near_x_m <= 0
        or spec.object_width_m <= 0
        or spec.object_depth_m <= 0
        or spec.object_max_z_m <= spec.object_min_z_m
        or spec.object_near_x_m + spec.object_depth_m >= spec.wall_x_m
    ):
        raise ValueError("object must have positive dimensions and be strictly in front of wall")
    if (
        spec.robot_max_z_m <= spec.robot_min_z_m
        or spec.robot_max_x_m <= 0
        or spec.robot_half_width_m <= 0
    ):
        raise ValueError("invalid robot collision volume")
    if (
        spec.scan_time_s <= 0
        or spec.range_min_m < 0
        or spec.range_max_m <= spec.range_min_m
        or spec.range_noise_std_m < 0
        or not 0 <= spec.dropout_probability <= 1
    ):
        raise ValueError("invalid sensor range, timing or noise")
    if (
        not isinstance(spec.image_width_px, int)
        or not isinstance(spec.image_height_px, int)
        or spec.image_width_px < 2
        or spec.image_height_px < 2
        or spec.focal_x_px <= 0
        or spec.focal_y_px <= 0
    ):
        raise ValueError("invalid camera image dimensions or focal length")
    for rgb in (spec.object_rgb, spec.wall_rgb, spec.floor_rgb):
        if len(rgb) != 3 or any(
            isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 255 for c in rgb
        ):
            raise ValueError("colors must be integer RGB triples in [0,255]")
    if spec.object_texture not in {
        "solid",
        "vertical_stripes",
        "horizontal_stripes",
        "checker",
        "speckle",
    }:
        raise ValueError("unknown object_texture")
    if spec.background_pattern not in {"flat", "wall_lines", "floor_tiles"}:
        raise ValueError("unknown background_pattern")
    for name, value in (
        ("texture_spacing_px", spec.texture_spacing_px),
        ("pattern_spacing_px", spec.pattern_spacing_px),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not 2 <= value <= 4096:
            raise ValueError(f"{name} must be an integer in [2,4096]")
    for name, value in (
        ("texture_contrast", spec.texture_contrast),
        ("pattern_contrast", spec.pattern_contrast),
    ):
        if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be finite in [0,1]")
    if (
        isinstance(spec.illumination, bool)
        or not math.isfinite(spec.illumination)
        or not 0 < spec.illumination <= 2
    ):
        raise ValueError("illumination must be finite in (0,2]")


def _ray_box_range(dx: float, dy: float, spec: SyntheticSceneSpec) -> float | None:
    # 2D slab intersection, all coordinates in the laser plane.
    near, far = -math.inf, math.inf
    for direction, lower, upper in (
        (dx, spec.object_near_x_m, spec.object_near_x_m + spec.object_depth_m),
        (
            dy,
            spec.object_center_y_m - spec.object_width_m / 2,
            spec.object_center_y_m + spec.object_width_m / 2,
        ),
    ):
        if abs(direction) < 1e-12:  # floating-point zero guard, not a detection threshold
            if not lower <= 0 <= upper:
                return None
            continue
        a, b = lower / direction, upper / direction
        near, far = max(near, min(a, b)), min(far, max(a, b))
    return max(near, 0.0) if far >= max(near, 0.0) else None


def render_scene(spec: SyntheticSceneSpec) -> SyntheticScene:
    """同一 기하의 도식 RGB, 스캔 및 관측 독립 위험 라벨을 반환한다."""
    _validate(spec)
    try:
        import numpy as np
        from PIL import Image, ImageDraw, ImageEnhance
    except ImportError as exc:
        raise RuntimeError(
            "render_scene requires numpy and Pillow in the vision environment"
        ) from exc

    width, height = spec.image_width_px, spec.image_height_px
    cx, cy = width / 2.0, height / 2.0

    def project(x: float, y: float, z: float) -> tuple[float, float]:
        return (cx - spec.focal_x_px * y / x, cy + spec.focal_y_px * (spec.camera_height_m - z) / x)

    x0, x1 = spec.object_near_x_m, spec.object_near_x_m + spec.object_depth_m
    y0 = spec.object_center_y_m - spec.object_width_m / 2
    y1 = spec.object_center_y_m + spec.object_width_m / 2
    z0, z1 = spec.object_min_z_m, spec.object_max_z_m
    vertices = [project(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    xs, ys = zip(*vertices, strict=True)
    bbox = (
        max(0.0, min(xs)),
        max(0.0, min(ys)),
        min(float(width), max(xs)),
        min(float(height), max(ys)),
    )
    if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        raise ValueError("object is outside the camera image")

    image = Image.new("RGB", (width, height), spec.wall_rgb)
    draw = ImageDraw.Draw(image)
    wall_floor = project(spec.wall_x_m, 0.0, 0.0)[1]
    horizon = max(0, min(height, round(wall_floor)))
    draw.rectangle((0, horizon, width, height), fill=spec.floor_rgb)

    def darker(rgb: tuple[int, int, int], contrast: float) -> tuple[int, int, int]:
        return tuple(round(channel * (1 - contrast)) for channel in rgb)

    if spec.background_pattern == "wall_lines":
        ink = darker(spec.wall_rgb, spec.pattern_contrast)
        for x in range(0, width, spec.pattern_spacing_px):
            draw.line((x, 0, x, horizon), fill=ink, width=1)
    elif spec.background_pattern == "floor_tiles":
        ink = darker(spec.floor_rgb, spec.pattern_contrast)
        for x in range(0, width, spec.pattern_spacing_px):
            draw.line((x, horizon, x, height), fill=ink, width=1)
        for y in range(horizon, height, spec.pattern_spacing_px):
            draw.line((0, y, width, y), fill=ink, width=1)
    # Faces are determined by camera position; colors do not encode hazard labels.
    color = spec.object_rgb
    side = tuple(round(channel * 0.75) for channel in color)
    top = tuple(round(channel + (255 - channel) * 0.22) for channel in color)
    outline = tuple(round(channel * 0.45) for channel in color)
    if spec.object_center_y_m >= 0:
        side_y = y0
    else:
        side_y = y1
    draw.polygon(
        [
            project(x0, side_y, z0),
            project(x1, side_y, z0),
            project(x1, side_y, z1),
            project(x0, side_y, z1),
        ],
        fill=side,
        outline=outline,
    )
    if z1 < spec.camera_height_m:
        draw.polygon(
            [project(x0, y0, z1), project(x0, y1, z1), project(x1, y1, z1), project(x1, y0, z1)],
            fill=top,
            outline=outline,
        )
    elif z0 > spec.camera_height_m:
        draw.polygon(
            [project(x0, y0, z0), project(x0, y1, z0), project(x1, y1, z0), project(x1, y0, z0)],
            fill=top,
            outline=outline,
        )
    front = [project(x0, y0, z0), project(x0, y1, z0), project(x0, y1, z1), project(x0, y0, z1)]
    draw.polygon(front, fill=color, outline=outline)
    if spec.object_texture != "solid":
        # Pixel pattern is clipped to the projected front face; its physics is unchanged.
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).polygon(front, fill=255)
        texture = Image.new("RGB", (width, height), color)
        texture_draw = ImageDraw.Draw(texture)
        ink = darker(color, spec.texture_contrast)
        spacing = spec.texture_spacing_px
        if spec.object_texture == "vertical_stripes":
            for x in range(0, width, spacing):
                texture_draw.rectangle((x, 0, x + spacing // 2, height), fill=ink)
        elif spec.object_texture == "horizontal_stripes":
            for y in range(0, height, spacing):
                texture_draw.rectangle((0, y, width, y + spacing // 2), fill=ink)
        elif spec.object_texture == "checker":
            for y in range(0, height, spacing):
                for x in range(0, width, spacing):
                    if (x // spacing + y // spacing) % 2 == 0:
                        texture_draw.rectangle((x, y, x + spacing - 1, y + spacing - 1), fill=ink)
        else:  # Domain-separated from the LiDAR noise and dropout random stream.
            texture_rng = random.Random(f"yll.synthetic_scene.texture.v1:{spec.seed}")
            for _ in range((width * height) // (spacing * spacing)):
                x = texture_rng.randrange(width)
                y = texture_rng.randrange(height)
                radius = max(1, spacing // 8)
                texture_draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=ink)
        image.paste(texture, mask=mask)
        ImageDraw.Draw(image).line(front + [front[0]], fill=outline, width=1)
    if spec.illumination != 1.0:
        image = ImageEnhance.Brightness(image).enhance(spec.illumination)

    ranges = []
    rng = random.Random(spec.seed)
    angle_step = 2 * math.pi / spec.ray_count
    intersects_plane = z0 <= spec.lidar_height_m <= z1
    for i in range(spec.ray_count):
        angle = -math.pi + i * angle_step
        dx, dy = math.cos(angle), math.sin(angle)
        wall_range = spec.wall_x_m / dx if dx > 0 else math.inf
        box_range = _ray_box_range(dx, dy, spec) if intersects_plane else None
        distance = min(wall_range, box_range) if box_range is not None else wall_range
        if rng.random() < spec.dropout_probability:
            distance = math.nan
        elif math.isfinite(distance):
            distance += rng.gauss(0.0, spec.range_noise_std_m)
            if not spec.range_min_m <= distance <= spec.range_max_m:
                distance = math.inf
        ranges.append(distance)
    dt = spec.scan_time_s / spec.ray_count
    scan = LaserScanSample(
        session_id=spec.session_id,
        scan_id=f"scan:{spec.scene_id}",
        frame_id="laser",
        stamp_first_ray_ns=spec.stamp_ns,
        time_domain=TimeDomain.SIM_TIME,
        angle_min_rad=-math.pi,
        angle_increment_rad=angle_step,
        time_increment_s=dt,
        scan_time_s=spec.scan_time_s,
        range_min_m=spec.range_min_m,
        range_max_m=spec.range_max_m,
        ranges_m=tuple(ranges),
    )
    camera_stamp_ns = spec.stamp_ns + round((spec.ray_count // 2) * dt * 1_000_000_000)
    calibration = CalibrationRecord(
        calibration_id="pending",
        created_utc="2026-01-01T00:00:00Z",
        source_frame="laser",
        target_frame="camera_optical_frame",
        image_size_px=(width, height),
        camera_matrix=((spec.focal_x_px, 0.0, cx), (0.0, spec.focal_y_px, cy), (0.0, 0.0, 1.0)),
        distortion_model=DistortionModel.PLUMB_BOB,
        distortion_coeffs=(0.0,) * 5,
        images_rectified=True,
        T_camera_laser=(
            (0.0, -1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0, spec.camera_height_m - spec.lidar_height_m),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        intrinsic_rms_px=None,
        extrinsic_heldout_residual_px=None,
        sample_count=None,
        is_synthetic=True,
        is_validated=False,
        notes="deterministic synthetic calibration, not measured or field validated",
    )
    # Geometry hash changes whenever intrinsics, transform, image size or distortion changes.
    calibration = replace(
        calibration, calibration_id=f"synthetic-{calibration.geometry_sha256()[:16]}"
    )
    hazard = (
        x0 < spec.robot_max_x_m
        and x1 > 0
        and y0 < spec.robot_half_width_m
        and y1 > -spec.robot_half_width_m
        and z0 < spec.robot_max_z_m
        and z1 > spec.robot_min_z_m
    )
    truth = SceneTruth(
        object_id=spec.object_id,
        physical_object_id=spec.physical_object_id,
        bbox_xyxy_px=bbox,
        is_true_hazard=hazard,
    )
    return SyntheticScene(
        image_rgb=np.asarray(image).copy(),
        scan=scan,
        calibration=calibration,
        truth=truth,
        camera_stamp_ns=camera_stamp_ns,
    )
