"""설정 로딩. 수치 임계값은 코드 기본값이 아니라 YAML에서만 온다 (AGENTS: 숨은 매직 상수 금지).

모든 키가 필수이고 알 수 없는 키는 거부한다. ``config_hash``는 결과 메타데이터에 남긴다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import yaml

from ._record import Record, spec
from .exceptions import ConfigError, SchemaValidationError
from .io import canonical_json, sha256_text
from .types import SCHEMA_VERSION, TimeDomain


@dataclass(frozen=True, kw_only=True)
class TimeConfig(Record):
    time_domain: TimeDomain
    max_pair_skew_ms: float = spec(exclusiveMinimum=0.0)
    max_observation_age_ms: float = spec(exclusiveMinimum=0.0)
    object_ttl_ms: float = spec(exclusiveMinimum=0.0)


@dataclass(frozen=True, kw_only=True)
class VisionConfig(Record):
    min_confidence: float = spec(minimum=0.0, maximum=1.0)


@dataclass(frozen=True, kw_only=True)
class RangeEstimationConfig(Record):
    #: 영상 기반 거리 추정. 독립 검증 전에는 false (docs/03, FR-13).
    image_estimator_enabled: bool


@dataclass(frozen=True, kw_only=True)
class JevConfig(Record):
    #: 원격 Jev shadow 비교. 사용자 명시 허용 전에는 false (ADR-003, docs/07).
    enabled: bool


@dataclass(frozen=True, kw_only=True)
class LidarConfig(Record):
    #: (ray_count-1)*time_increment <= scan_time * ratio 이면 광선별 시각을 신뢰한다.
    timing_span_tolerance_ratio: float = spec(minimum=1.0)
    cluster_max_gap_m: float = spec(default=0.25, exclusiveMinimum=0.0)
    cluster_min_size: int = spec(default=2, minimum=1)


@dataclass(frozen=True, kw_only=True)
class SyncConfig(Record):
    #: 카메라 프레임과 짝지을 후보로 보관하는 최근 스캔 수.
    scan_buffer_size: int = spec(minimum=1)


@dataclass(frozen=True, kw_only=True)
class FusionConfig(Record):
    schema_version: int = spec(default=SCHEMA_VERSION, const=SCHEMA_VERSION)
    time: TimeConfig
    lidar: LidarConfig
    sync: SyncConfig
    vision: VisionConfig
    range_estimation: RangeEstimationConfig
    jev: JevConfig

    def config_hash(self) -> str:
        return sha256_text(canonical_json(self.to_dict()))


class QosReliability(str, Enum):
    AUTO = "auto"  # publisher QoS를 확인해 맞춘다
    RELIABLE = "reliable"
    BEST_EFFORT = "best_effort"


class QosDurability(str, Enum):
    VOLATILE = "volatile"
    TRANSIENT_LOCAL = "transient_local"


@dataclass(frozen=True, kw_only=True)
class QosConfig(Record):
    reliability: QosReliability
    durability: QosDurability
    history_depth: int = spec(minimum=1)


@dataclass(frozen=True, kw_only=True)
class ScanTopicConfig(Record):
    topic: str = spec(minLength=1)
    qos: QosConfig


@dataclass(frozen=True, kw_only=True)
class CameraTopicConfig(Record):
    image_topic: str = spec(minLength=1)
    info_topic: str = spec(minLength=1)
    qos: QosConfig


@dataclass(frozen=True, kw_only=True)
class RosConfig(Record):
    schema_version: int = spec(default=SCHEMA_VERSION, const=SCHEMA_VERSION)
    scan: ScanTopicConfig
    camera: CameraTopicConfig
    tf_static_topic: str = spec(minLength=1)


def load_ros_config(path: str | Path) -> RosConfig:
    try:
        return RosConfig.from_dict(load_yaml(path), path=str(path))
    except SchemaValidationError as exc:
        raise ConfigError(str(exc)) from exc


def load_yaml(path: str | Path) -> object:
    try:
        with open(path, encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc


def load_fusion_config(path: str | Path) -> FusionConfig:
    data = load_yaml(path)
    try:
        return FusionConfig.from_dict(data, path=str(path))
    except SchemaValidationError as exc:
        raise ConfigError(str(exc)) from exc
