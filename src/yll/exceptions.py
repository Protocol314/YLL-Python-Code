"""yll 공통 예외."""

from __future__ import annotations


class VerticalFusionError(Exception):
    """패키지 최상위 예외."""


class SchemaValidationError(VerticalFusionError, ValueError):
    """형식·타입·범위가 데이터 계약(archive/docs/09_DATA_AND_INTERFACE_CONTRACTS.md)에 맞지 않음."""


class ContractViolationError(SchemaValidationError):
    """측정 정직성 불변식 위반 (예: camera_only에 LiDAR 실측 거리 부여)."""


class TimeDomainError(VerticalFusionError, ValueError):
    """시간 도메인 혼용, 음수 age, 광선별 시각 계산 불가 등 시간 계약 위반."""


class ConfigError(VerticalFusionError, ValueError):
    """설정 파일을 읽을 수 없거나 계약에 맞지 않음."""
