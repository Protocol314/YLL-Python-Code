"""데이터 계약 v1 (archive/docs/09_DATA_AND_INTERFACE_CONTRACTS.md).

생성 시점에 강제하는 측정 정직성 불변식 (ADR-002, AGENTS.md 불변식 1–3, 8):

- ``camera_only`` 객체는 LiDAR 실측 거리도, LiDAR 기준 방위도 갖지 않는다.
- ``range_source=UNKNOWN`` ⇔ 모든 거리 필드가 ``None`` (측정 부재를 ``0.0``으로 쓰지 않는다).
- ``LIDAR_MEASURED``는 LiDAR 군집이 있어야 하고 ``confirmed_fused``/``lidar_only``에만 허용한다.
- ``stale`` 객체는 거리를 싣지 않으며 안전(CLEAR)으로 선언될 수 없다.

단위: 거리 m, 각도 rad, 픽셀 px, 시각 ns(정수). 모든 시각에는 ``time_domain``이 함께 있다.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from ._record import Record, spec
from .exceptions import SchemaValidationError
from .io import canonical_json

SCHEMA_VERSION = 1
_PI = math.pi
#: 회전행렬 직교성 검사의 수치 허용오차 (운영 임계값이 아닌 부동소수점 검증용).
_ROTATION_TOLERANCE = 1e-6


# --------------------------------------------------------------------------- Enum 계약


class TimeDomain(str, Enum):
    ROS_TIME = "ROS_TIME"  # ROS clock (실장비 기본)
    SYSTEM_TIME = "SYSTEM_TIME"  # 호스트 UTC epoch ns (time.time_ns)
    SIM_TIME = "SIM_TIME"  # 합성·시뮬레이션·테스트 시계


class FusionStatus(str, Enum):
    CONFIRMED_FUSED = "confirmed_fused"
    LIDAR_ONLY = "lidar_only"
    CAMERA_ONLY = "camera_only"
    AMBIGUOUS = "ambiguous"
    STALE = "stale"


class RangeSource(str, Enum):
    LIDAR_MEASURED = "LIDAR_MEASURED"
    IMAGE_ESTIMATED = "IMAGE_ESTIMATED"
    UNKNOWN = "UNKNOWN"


class SourceFlag(str, Enum):
    CAMERA = "CAMERA"
    LIDAR = "LIDAR"
    TEMPORAL_HISTORY = "TEMPORAL_HISTORY"


class Decision(str, Enum):
    WARNING = "WARNING"
    UNKNOWN = "UNKNOWN"
    CLEAR_IN_TESTED_AREA = "CLEAR_IN_TESTED_AREA"


class ReasonCode(str, Enum):
    NO_VALID_LIDAR_ASSOCIATION = "NO_VALID_LIDAR_ASSOCIATION"
    LOW_VISUAL_CONFIDENCE = "LOW_VISUAL_CONFIDENCE"
    BACKGROUND_RETURN_SUSPECTED = "BACKGROUND_RETURN_SUSPECTED"
    TIME_SKEW_EXCEEDED = "TIME_SKEW_EXCEEDED"
    TF_UNAVAILABLE = "TF_UNAVAILABLE"
    EXPIRED = "EXPIRED"
    CALIBRATION_INVALID = "CALIBRATION_INVALID"
    VALID_LIDAR_OBSTACLE = "VALID_LIDAR_OBSTACLE"
    UNKNOWN_CAUSE = "UNKNOWN_CAUSE"


class BlindSpotType(str, Enum):
    BELOW_PLANE = "below_plane"
    ABOVE_PLANE = "above_plane"
    INTERSECTS_PLANE = "intersects_plane"
    OTHER_MISSING = "other_missing"
    UNKNOWN = "unknown"


class DistortionModel(str, Enum):
    """ROS ``CameraInfo.distortion_model`` 이름을 따른다."""

    PLUMB_BOB = "plumb_bob"  # k1 k2 p1 p2 k3
    RATIONAL_POLYNOMIAL = "rational_polynomial"  # k1 k2 p1 p2 k3 k4 k5 k6
    EQUIDISTANT = "equidistant"  # fisheye k1 k2 k3 k4


class SessionSource(str, Enum):
    MOCK = "mock"  # 합성 (실측 아님)
    ROSBAG2 = "rosbag2"  # rosbag2 기록에서 변환
    LIVE = "live"  # 장비 직접 수집


def _parse_utc(text: str) -> datetime | None:
    """시간대가 있는 ISO-8601이면 datetime, 아니면 None."""
    try:
        value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return value if value.tzinfo is not None else None


_DISTORTION_LENGTH = {
    DistortionModel.PLUMB_BOB: 5,
    DistortionModel.RATIONAL_POLYNOMIAL: 8,
    DistortionModel.EQUIDISTANT: 4,
}

Row3 = tuple[float, float, float]
Row4 = tuple[float, float, float, float]
Mat3 = tuple[Row3, Row3, Row3]
Mat4 = tuple[Row4, Row4, Row4, Row4]


def _version_field():
    return spec(default=SCHEMA_VERSION, const=SCHEMA_VERSION)


# --------------------------------------------------------------------------- 1. Vision


@dataclass(frozen=True, kw_only=True)
class VisionDetection(Record):
    """YOLO 검출 1건. ``bbox_xyxy_px``는 **원본 촬영 영상** 기준 픽셀 좌표(docs/04).

    letterbox/resize 좌표는 반드시 원본으로 되돌린 뒤 담는다. 거리·높이 정보는 없다.
    """

    detection_id: str = spec(minLength=1)
    class_id: int = spec(minimum=0)
    class_name: str = spec(minLength=1)
    confidence: float = spec(minimum=0.0, maximum=1.0)
    bbox_xyxy_px: tuple[float, float, float, float]
    track_id: int | None = spec(default=None, minimum=0)
    mask_id: str | None = None

    def _validate(self) -> None:
        x1, y1, x2, y2 = self.bbox_xyxy_px
        if not (0.0 <= x1 < x2 and 0.0 <= y1 < y2):
            self._fail(f"bbox_xyxy_px must satisfy 0<=x1<x2 and 0<=y1<y2, got {self.bbox_xyxy_px}")


@dataclass(frozen=True, kw_only=True)
class VisionDetectionFrame(Record):
    """영상 1프레임의 YOLO 추론 결과 (archive/docs/09_DATA_AND_INTERFACE_CONTRACTS.md §1).

    - ``frame_id``: 이미지 프레임 식별자(예: ``cam_000123``). TF 좌표계 이름이 아니다.
    - ``camera_optical_frame``: TF 좌표계 이름.
    - ``stamp_ns``: **촬영(취득) 시각**. 추론 완료 시각으로 덮어쓰지 않는다.
    - ``inference_started_ns``/``inference_finished_ns``: ``stamp_ns``와 같은 시간 도메인.
    """

    schema_version: int = _version_field()
    session_id: str = spec(minLength=1)
    frame_id: str = spec(minLength=1)
    camera_optical_frame: str = spec(minLength=1)
    stamp_ns: int = spec(minimum=0)
    time_domain: TimeDomain
    image_size_px: tuple[int, int]
    model_id: str = spec(minLength=1)
    detections: tuple[VisionDetection, ...] = ()
    calibration_id: str | None = None
    inference_started_ns: int | None = spec(default=None, minimum=0)
    inference_finished_ns: int | None = spec(default=None, minimum=0)

    def _validate(self) -> None:
        width, height = self.image_size_px
        if width <= 0 or height <= 0:
            self._fail(f"image_size_px must be positive, got {self.image_size_px}")
        ids = [d.detection_id for d in self.detections]
        if len(set(ids)) != len(ids):
            self._fail(f"duplicate detection_id in frame {self.frame_id}")
        for det in self.detections:
            _, _, x2, y2 = det.bbox_xyxy_px
            if x2 > width or y2 > height:
                self._fail(
                    f"{det.detection_id}: bbox {det.bbox_xyxy_px} exceeds original image "
                    f"{self.image_size_px} (letterbox coordinates not reverted?)"
                )
        started, finished = self.inference_started_ns, self.inference_finished_ns
        if (started is None) != (finished is None):
            self._fail("inference_started_ns and inference_finished_ns must be set together")
        if started is not None and finished is not None:
            if started < self.stamp_ns:
                self._fail("inference_started_ns precedes capture stamp_ns")
            if finished < started:
                self._fail("inference_finished_ns precedes inference_started_ns")


# --------------------------------------------------------------------------- 2. LiDAR


@dataclass(frozen=True, kw_only=True)
class ScanFrameRef(Record):
    """원본 ``LaserScan``에 대한 기록·비교용 참조 래퍼.

    ``stamp_first_ray_ns``는 ``LaserScan.header.stamp``, 즉 **첫 광선의 측정 시각**이다.
    ``time_increment_s == 0``이면 드라이버가 광선별 시각을 제공하지 않은 것이므로
    광선별 시간 정합을 주장하지 않는다(``has_per_ray_timing``).
    """

    schema_version: int = _version_field()
    session_id: str = spec(minLength=1)
    scan_id: str = spec(minLength=1)
    frame_id: str = spec(minLength=1)
    stamp_first_ray_ns: int = spec(minimum=0)
    time_domain: TimeDomain
    angle_min_rad: float = spec(minimum=-2 * _PI, maximum=2 * _PI)
    angle_increment_rad: float
    time_increment_s: float = spec(minimum=0.0)
    scan_time_s: float = spec(minimum=0.0)
    range_min_m: float = spec(minimum=0.0)
    range_max_m: float = spec(exclusiveMinimum=0.0)
    ranges_ref: str = spec(minLength=1)
    intensities_ref: str | None = None
    ray_count: int | None = spec(default=None, minimum=1)
    #: 원본 ranges(float32 little-endian 바이트)의 SHA256. 재생 시 원본 불변 검증에 쓴다.
    ranges_sha256: str | None = spec(default=None, minLength=64)

    def _validate(self) -> None:
        if self.angle_increment_rad == 0.0:
            self._fail("angle_increment_rad must be non-zero")
        if self.range_max_m <= self.range_min_m:
            self._fail("range_max_m must exceed range_min_m")

    @property
    def has_per_ray_timing(self) -> bool:
        return self.time_increment_s > 0.0


@dataclass(frozen=True, kw_only=True)
class LaserScanSample:
    """메모리 내 원본 ``LaserScan`` 사본 (``sensor_msgs/msg/LaserScan`` 대응).

    ``ranges_m``는 드라이버 값 그대로이며 NaN·±Inf·0·범위 밖 값을 포함할 수 있다.
    이 객체는 값을 정규화하지 않는다(원본 불변, AGENTS 불변식 1). 유효성 판정은 LiDAR
    전처리 단계가 **복사본**에서 수행한다. JSON 계약 레코드가 아니므로 원본 저장은
    rosbag2 또는 별도 배열 형식을 쓰고, 기록에는 :meth:`to_ref`의 참조를 남긴다.
    """

    session_id: str
    scan_id: str
    frame_id: str
    stamp_first_ray_ns: int
    time_domain: TimeDomain
    angle_min_rad: float
    angle_increment_rad: float
    time_increment_s: float
    scan_time_s: float
    range_min_m: float
    range_max_m: float
    ranges_m: tuple[float, ...]
    intensities: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        # 호출자가 list를 넘겨도 내부에는 불변 사본만 보관한다.
        object.__setattr__(self, "ranges_m", tuple(float(r) for r in self.ranges_m))
        object.__setattr__(self, "intensities", tuple(float(i) for i in self.intensities))
        if not self.ranges_m:
            raise SchemaValidationError("LaserScanSample: ranges_m must not be empty")
        if self.intensities and len(self.intensities) != len(self.ranges_m):
            raise SchemaValidationError("LaserScanSample: intensities length mismatch")
        if not isinstance(self.time_domain, TimeDomain):
            raise SchemaValidationError("LaserScanSample: time_domain must be TimeDomain")
        if isinstance(self.stamp_first_ray_ns, bool) or not isinstance(
            self.stamp_first_ray_ns, int
        ):
            raise SchemaValidationError("LaserScanSample: stamp_first_ray_ns must be int ns")
        # 메타데이터 검증은 참조 레코드 규칙을 재사용한다.
        self.to_ref("validation-only")

    @property
    def ray_count(self) -> int:
        return len(self.ranges_m)

    def to_ref(
        self,
        ranges_ref: str,
        intensities_ref: str | None = None,
        ranges_sha256: str | None = None,
    ) -> ScanFrameRef:
        return ScanFrameRef(
            session_id=self.session_id,
            scan_id=self.scan_id,
            frame_id=self.frame_id,
            stamp_first_ray_ns=self.stamp_first_ray_ns,
            time_domain=self.time_domain,
            angle_min_rad=self.angle_min_rad,
            angle_increment_rad=self.angle_increment_rad,
            time_increment_s=self.time_increment_s,
            scan_time_s=self.scan_time_s,
            range_min_m=self.range_min_m,
            range_max_m=self.range_max_m,
            ranges_ref=ranges_ref,
            intensities_ref=intensities_ref,
            ray_count=self.ray_count,
            ranges_sha256=ranges_sha256,
        )


@dataclass(frozen=True, kw_only=True)
class LidarCluster(Record):
    """유효 광선만으로 만든 각도 연속 군집 (docs/05 §1). 모든 거리는 LiDAR 실측값이다.

    ``ray_index_start > ray_index_end``이면 스캔 경계(-π/π)를 넘어 순환한 군집이다.
    ``stamp_ns``는 군집 대표 광선의 측정 시각이며 ``timing_quality=False``면 스캔 대표 시각이다.
    """

    schema_version: int = _version_field()
    session_id: str = spec(minLength=1)
    scan_id: str = spec(minLength=1)
    cluster_id: str = spec(minLength=1)
    frame_id: str = spec(minLength=1)
    stamp_ns: int = spec(minimum=0)
    time_domain: TimeDomain
    timing_quality: bool
    ray_index_start: int = spec(minimum=0)
    ray_index_end: int = spec(minimum=0)
    valid_return_count: int = spec(minimum=1)
    bearing_start_rad: float = spec(minimum=-_PI, maximum=_PI)
    bearing_end_rad: float = spec(minimum=-_PI, maximum=_PI)
    nearest_range_m: float = spec(exclusiveMinimum=0.0)
    median_range_m: float = spec(exclusiveMinimum=0.0)
    range_spread_m: float = spec(minimum=0.0)
    is_noise: bool = False

    def _validate(self) -> None:
        if self.nearest_range_m > self.median_range_m:
            self._fail("nearest_range_m must not exceed median_range_m")


# --------------------------------------------------------------------------- 3. Association


@dataclass(frozen=True, kw_only=True)
class FusionCandidate(Record):
    """대응 단계의 출력: 가능한 대응 **후보**이며 같은 물체를 실측했다는 확정이 아니다.

    ``pair_skew_ms``는 카메라 촬영 시각과 관련 광선 시각의 절대 차이다.
    """

    schema_version: int = _version_field()
    session_id: str = spec(minLength=1)
    candidate_id: str = spec(minLength=1)
    stamp_ns: int = spec(minimum=0)
    time_domain: TimeDomain
    camera_detection_id: str | None
    lidar_cluster_ids: tuple[str, ...] = spec(default=(), uniqueItems=True)
    status: FusionStatus
    reason_codes: tuple[ReasonCode, ...] = spec(default=(), uniqueItems=True)
    pair_skew_ms: float | None = spec(minimum=0.0)
    tf_available: bool
    calibration_id: str | None

    def _validate(self) -> None:
        det, clusters, st = self.camera_detection_id, self.lidar_cluster_ids, self.status
        if det is None and not clusters:
            self._fail("candidate needs a camera detection or at least one LiDAR cluster")
        if st is FusionStatus.CAMERA_ONLY and (det is None or clusters):
            self._fail("camera_only requires a detection and no LiDAR clusters")
        if st is FusionStatus.LIDAR_ONLY and (det is not None or len(clusters) != 1):
            self._fail("lidar_only requires exactly one cluster and no detection")
        if st is FusionStatus.CONFIRMED_FUSED:
            if det is None or len(clusters) != 1:
                self._fail("confirmed_fused requires one detection and exactly one cluster")
            if not self.tf_available or self.calibration_id is None:
                self._fail("confirmed_fused requires a transform and calibration_id")
            if self.pair_skew_ms is None:
                self._fail("confirmed_fused requires pair_skew_ms")
        if st in (FusionStatus.AMBIGUOUS, FusionStatus.STALE) and not self.reason_codes:
            self._fail(f"{st.value} requires at least one reason code")


# --------------------------------------------------------------------------- 4. Fused output


_CAMERA_ONLY_RULE = {
    "if": {"properties": {"status": {"const": "camera_only"}}, "required": ["status"]},
    "then": {
        "properties": {
            "measured_range_m": {"type": "null"},
            "lidar_cluster_id": {"type": "null"},
            "bearing_laser_rad": {"type": "null"},
            "camera_detection_id": {"type": "string"},
            "range_source": {"not": {"const": "LIDAR_MEASURED"}},
            "reason_codes": {"minItems": 1},
        }
    },
}
_UNKNOWN_RANGE_RULE = {
    "if": {"properties": {"range_source": {"const": "UNKNOWN"}}, "required": ["range_source"]},
    "then": {
        "properties": {
            "measured_range_m": {"type": "null"},
            "estimated_range_m": {"type": "null"},
            "range_std_m": {"type": "null"},
        }
    },
}
_LIDAR_MEASURED_RULE = {
    "if": {
        "properties": {"range_source": {"const": "LIDAR_MEASURED"}},
        "required": ["range_source"],
    },
    "then": {
        "properties": {
            "measured_range_m": {"type": "number"},
            "estimated_range_m": {"type": "null"},
            "lidar_cluster_id": {"type": "string"},
            "bearing_laser_rad": {"type": "number"},
            "status": {"enum": ["confirmed_fused", "lidar_only"]},
        }
    },
}
_STALE_RULE = {
    "if": {"properties": {"status": {"const": "stale"}}, "required": ["status"]},
    "then": {"properties": {"range_source": {"const": "UNKNOWN"}}},
}


@dataclass(frozen=True, kw_only=True)
class FusedObject(Record):
    """관측 출처·거리 상태·유효시간을 담는 융합 결과 객체.

    - ``measured_range_m``: LiDAR 실측값만. ``estimated_range_m``: 독립 검증된 영상 추정값만.
    - ``bearing_camera_rad``는 카메라 기준이며 ``bearing_laser_rad``로 복사하지 않는다(TC-L07).
    - ``risk_score``는 ``score_is_calibrated=True``가 아니면 확률로 해석하지 않는다.
    - ``decision``은 안전 정책 적용 전이면 ``None``이다.
    """

    schema_version: int = _version_field()
    session_id: str = spec(minLength=1)
    object_id: str = spec(minLength=1)
    frame_id: str = spec(minLength=1)
    stamp_ns: int = spec(minimum=0)
    time_domain: TimeDomain
    camera_detection_id: str | None
    lidar_cluster_id: str | None
    status: FusionStatus
    reason_codes: tuple[ReasonCode, ...] = spec(uniqueItems=True)
    source_flags: tuple[SourceFlag, ...] = spec(minItems=1, uniqueItems=True)
    class_name: str | None
    risk_score: float | None = spec(minimum=0.0, maximum=1.0)
    score_is_calibrated: bool
    measured_range_m: float | None = spec(exclusiveMinimum=0.0)
    estimated_range_m: float | None = spec(exclusiveMinimum=0.0)
    range_source: RangeSource
    range_std_m: float | None = spec(minimum=0.0)
    bearing_laser_rad: float | None = spec(minimum=-_PI, maximum=_PI)
    bearing_camera_rad: float | None = spec(minimum=-_PI, maximum=_PI)
    observation_age_ms: float = spec(minimum=0.0)
    pair_skew_ms: float | None = spec(minimum=0.0)
    calibration_id: str | None
    model_id: str | None
    expires_at_ns: int = spec(minimum=0)
    decision: Decision | None = None

    _json_schema_rules = (_CAMERA_ONLY_RULE, _UNKNOWN_RANGE_RULE, _LIDAR_MEASURED_RULE, _STALE_RULE)

    def _validate(self) -> None:
        self._validate_range_source()
        self._validate_status()
        if self.expires_at_ns < self.stamp_ns:
            self._fail("expires_at_ns precedes stamp_ns")
        if self.score_is_calibrated and self.risk_score is None:
            self._fail("score_is_calibrated=True requires risk_score")

    def _validate_range_source(self) -> None:
        flags, rs = set(self.source_flags), self.range_source
        measured, estimated = self.measured_range_m, self.estimated_range_m
        if rs is RangeSource.UNKNOWN:
            if measured is not None or estimated is not None or self.range_std_m is not None:
                self._fail("range_source=UNKNOWN requires all range fields null (never 0.0)")
        elif rs is RangeSource.LIDAR_MEASURED:
            if measured is None:
                self._fail("LIDAR_MEASURED requires measured_range_m")
            if estimated is not None:
                self._fail("measured and estimated ranges must not be mixed")
            if self.lidar_cluster_id is None or SourceFlag.LIDAR not in flags:
                self._fail("LIDAR_MEASURED requires lidar_cluster_id and the LIDAR source flag")
            if self.bearing_laser_rad is None:
                self._fail("LIDAR_MEASURED requires bearing_laser_rad")
            if self.status not in (FusionStatus.CONFIRMED_FUSED, FusionStatus.LIDAR_ONLY):
                self._fail(f"status={self.status.value} cannot carry a LIDAR_MEASURED range")
        else:  # IMAGE_ESTIMATED
            if estimated is None or self.range_std_m is None:
                self._fail("IMAGE_ESTIMATED requires estimated_range_m and range_std_m")
            if measured is not None:
                self._fail("measured and estimated ranges must not be mixed")
            if self.camera_detection_id is None or SourceFlag.CAMERA not in flags:
                self._fail("IMAGE_ESTIMATED requires a camera detection and the CAMERA flag")
            if self.status not in (FusionStatus.CAMERA_ONLY, FusionStatus.AMBIGUOUS):
                self._fail(f"status={self.status.value} cannot carry an IMAGE_ESTIMATED range")

    def _validate_status(self) -> None:
        flags, st = set(self.source_flags), self.status
        det, cluster = self.camera_detection_id, self.lidar_cluster_id
        if st is FusionStatus.CONFIRMED_FUSED:
            if det is None or cluster is None:
                self._fail("confirmed_fused requires both camera_detection_id and lidar_cluster_id")
            if not {SourceFlag.CAMERA, SourceFlag.LIDAR} <= flags:
                self._fail("confirmed_fused requires CAMERA and LIDAR source flags")
            if self.range_source is not RangeSource.LIDAR_MEASURED:
                self._fail("confirmed_fused requires range_source=LIDAR_MEASURED")
            if self.calibration_id is None:
                self._fail("confirmed_fused requires calibration_id")
        elif st is FusionStatus.LIDAR_ONLY:
            if det is not None or cluster is None:
                self._fail("lidar_only requires lidar_cluster_id and no camera detection")
            if SourceFlag.LIDAR not in flags or SourceFlag.CAMERA in flags:
                self._fail("lidar_only requires LIDAR flag and no CAMERA flag")
            if self.range_source is not RangeSource.LIDAR_MEASURED:
                self._fail("lidar_only requires range_source=LIDAR_MEASURED")
        elif st is FusionStatus.CAMERA_ONLY:
            if det is None or cluster is not None:
                self._fail("camera_only requires camera_detection_id and no lidar_cluster_id")
            if SourceFlag.CAMERA not in flags or SourceFlag.LIDAR in flags:
                self._fail("camera_only requires CAMERA flag and no LIDAR flag")
            if self.bearing_laser_rad is not None:
                self._fail("camera_only must not carry bearing_laser_rad (camera bearing != laser)")
        elif st is FusionStatus.STALE:
            if self.range_source is not RangeSource.UNKNOWN:
                self._fail("stale objects must not carry a range")
            if self.decision not in (None, Decision.UNKNOWN):
                self._fail("stale objects can only have decision UNKNOWN")
        if st is not FusionStatus.LIDAR_ONLY and st is not FusionStatus.CONFIRMED_FUSED:
            if not self.reason_codes:
                self._fail(f"{st.value} requires at least one reason code")
        if (
            self.decision is Decision.CLEAR_IN_TESTED_AREA
            and st is not FusionStatus.CONFIRMED_FUSED
        ):
            self._fail("CLEAR_IN_TESTED_AREA is only allowed for confirmed_fused objects")


# --------------------------------------------------------------------------- 5. Features


@dataclass(frozen=True, kw_only=True)
class FeatureLabel(Record):
    """독립 정답(물리 계측·사건 주석). YOLO/LiDAR 예측을 그대로 복사하지 않는다."""

    is_true_hazard: bool | None
    is_valid_association: bool | None
    blind_spot_type: BlindSpotType


@dataclass(frozen=True, kw_only=True)
class FeatureVector(Record):
    """경량 판단기 입력. 결측은 ``null`` + ``masks[name]=False``로 표현한다.

    결측 LiDAR 값은 ``0.0``과 구분한다.
    """

    schema_version: int = _version_field()
    sample_id: str = spec(minLength=1)
    feature_order_version: str = spec(minLength=1)
    features: dict[str, float | None]
    masks: dict[str, bool]
    label: FeatureLabel | None = None

    def _validate(self) -> None:
        if not self.features:
            self._fail("features must not be empty")
        for name, value in self.features.items():
            mask = self.masks.get(name)
            if value is None and mask is not False:
                self._fail(f"feature {name!r} is null, so masks[{name!r}] must be False")
            if value is not None and mask is False:
                self._fail(f"feature {name!r} has a value but masks[{name!r}] is False")


# --------------------------------------------------------------------------- 6. Evaluation


@dataclass(frozen=True, kw_only=True)
class EvaluationEvent(Record):
    """독립 정답 이벤트 1건. ``true_distance_m``은 줄자 등 독립 계측값이다."""

    schema_version: int = _version_field()
    session_id: str = spec(minLength=1)
    event_id: str = spec(minLength=1)
    scenario: str = spec(minLength=1)
    object_physical_id: str = spec(minLength=1)
    ground_truth_hazard: bool
    true_distance_m: float | None = spec(minimum=0.0)
    true_object_height_m: float | None = spec(minimum=0.0)
    time_domain: TimeDomain
    first_visible_ns: int = spec(minimum=0)
    first_alert_ns: int | None = spec(minimum=0)
    alerted_in_window: bool
    evaluated_method: str = spec(minLength=1)
    notes: str = ""

    def _validate(self) -> None:
        if self.alerted_in_window and self.first_alert_ns is None:
            self._fail("alerted_in_window=True requires first_alert_ns")


# --------------------------------------------------------------------------- 7. Calibration

_CALIBRATION_GEOMETRY_FIELDS = (
    "source_frame",
    "target_frame",
    "image_size_px",
    "camera_matrix",
    "distortion_model",
    "distortion_coeffs",
    "images_rectified",
    "T_camera_laser",
)


@dataclass(frozen=True, kw_only=True)
class CalibrationRecord(Record):
    """카메라 내부(K, D) + LiDAR→카메라 외부(``T_camera_laser``) 보정 기록.

    - ``T_camera_laser``는 ``source_frame``(laser) 좌표를 ``target_frame``(camera optical)
      좌표로 바꾸는 4×4 강체 변환이다. 방향을 뒤집어 쓰지 않는다(docs/03).
    - ``images_rectified=True``면 YOLO 입력 영상이 이미 왜곡 보정된 것이므로 투영 시 ``D``를
      다시 적용하지 않는다(docs/08 §2).
    - ``is_synthetic=True``인 합성 fixture는 현장 검증(``is_validated``)을 주장할 수 없다.
    """

    schema_version: int = _version_field()
    calibration_id: str = spec(minLength=1)
    created_utc: str = spec(minLength=1)
    source_frame: str = spec(minLength=1)
    target_frame: str = spec(minLength=1)
    image_size_px: tuple[int, int]
    camera_matrix: Mat3
    distortion_model: DistortionModel
    distortion_coeffs: tuple[float, ...]
    images_rectified: bool
    T_camera_laser: Mat4  # noqa: N815 - docs/03 표기 유지
    intrinsic_rms_px: float | None = spec(minimum=0.0)
    extrinsic_heldout_residual_px: float | None = spec(minimum=0.0)
    sample_count: int | None = spec(minimum=0)
    is_synthetic: bool
    is_validated: bool
    notes: str = ""

    def _validate(self) -> None:
        if _parse_utc(self.created_utc) is None:
            self._fail(f"created_utc must be ISO-8601 with UTC offset, got {self.created_utc!r}")

        width, height = self.image_size_px
        if width <= 0 or height <= 0:
            self._fail("image_size_px must be positive")
        (fx, _skew, cx), (k10, fy, cy), (k20, k21, k22) = self.camera_matrix
        if fx <= 0.0 or fy <= 0.0:
            self._fail("camera_matrix focal lengths must be positive")
        if (k10, k20, k21, k22) != (0.0, 0.0, 0.0, 1.0):
            self._fail("camera_matrix must have the form [[fx,s,cx],[0,fy,cy],[0,0,1]]")
        if not (0.0 < cx < width and 0.0 < cy < height):
            self._fail("principal point must lie inside the image")
        expected = _DISTORTION_LENGTH[self.distortion_model]
        if len(self.distortion_coeffs) != expected:
            self._fail(f"{self.distortion_model.value} needs {expected} distortion coefficients")

        if self.T_camera_laser[3] != (0.0, 0.0, 0.0, 1.0):
            self._fail("T_camera_laser last row must be [0,0,0,1]")
        rot = [row[:3] for row in self.T_camera_laser[:3]]
        for i in range(3):
            for j in range(3):
                dot = sum(rot[k][i] * rot[k][j] for k in range(3))
                if abs(dot - (1.0 if i == j else 0.0)) > _ROTATION_TOLERANCE:
                    self._fail("T_camera_laser rotation is not orthonormal")
        det = (
            rot[0][0] * (rot[1][1] * rot[2][2] - rot[1][2] * rot[2][1])
            - rot[0][1] * (rot[1][0] * rot[2][2] - rot[1][2] * rot[2][0])
            + rot[0][2] * (rot[1][0] * rot[2][1] - rot[1][1] * rot[2][0])
        )
        if abs(det - 1.0) > _ROTATION_TOLERANCE:
            self._fail("T_camera_laser rotation must be proper (det=+1), not a reflection")

        if self.is_synthetic and self.is_validated:
            self._fail("synthetic calibration fixtures cannot be marked field-validated")
        if self.is_validated and self.extrinsic_heldout_residual_px is None:
            self._fail("is_validated requires extrinsic_heldout_residual_px (GT-01)")

    def geometry_sha256(self) -> str:
        """기하 파라미터만의 해시. 보정 불일치(F05) 검출에 쓴다."""
        data = self.to_dict()
        payload = {k: data[k] for k in _CALIBRATION_GEOMETRY_FIELDS}
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- 8. Session


@dataclass(frozen=True, kw_only=True)
class SessionManifest(Record):
    """기록 세션 디렉터리의 ``session.json``.

    - ``clock_offset_camera_minus_lidar_ns``: 카메라 시계 − LiDAR 시계. 같은 호스트면 0,
      모르면 ``None``(이 경우 시간 정합을 신뢰하지 않는다).
    - ``stamp_reversals``: 기록 중 센서별 촬영 시각이 거꾸로 간 횟수. 원본은 그대로 기록하고
      재생 단계가 명시적으로 거부한다.
    - ``static_scene_only``: 광선별 시각 없이 스캔 대표 시각을 쓰는 간략 모드 허용 여부(docs/04).
    """

    schema_version: int = _version_field()
    session_id: str = spec(minLength=1)
    created_utc: str = spec(minLength=1)
    source: SessionSource
    time_domain: TimeDomain
    scan_count: int = spec(minimum=0)
    vision_frame_count: int = spec(minimum=0)
    stamp_reversals: int = spec(minimum=0)
    clock_offset_camera_minus_lidar_ns: int | None
    calibration_id: str | None
    file_sha256: dict[str, str]
    static_scene_only: bool
    notes: str = ""

    def _validate(self) -> None:
        if _parse_utc(self.created_utc) is None:
            self._fail(f"created_utc must be ISO-8601 with UTC offset, got {self.created_utc!r}")
        for name, digest in self.file_sha256.items():
            if "/" in name or "\\" in name or name.startswith("."):
                self._fail(f"file_sha256 keys must be plain file names, got {name!r}")
            if len(digest) != 64:
                self._fail(f"file_sha256[{name!r}] is not a SHA256 hex digest")


#: JSON Schema로 내보내는 최상위 계약 레코드.
CONTRACT_RECORDS: tuple[type[Record], ...] = (
    VisionDetectionFrame,
    ScanFrameRef,
    LidarCluster,
    FusionCandidate,
    FusedObject,
    FeatureVector,
    EvaluationEvent,
    CalibrationRecord,
    SessionManifest,
)
