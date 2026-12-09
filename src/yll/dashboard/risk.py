"""기록된 LiDAR 광선과 규칙 결과를 대시보드에 표시할 방향별 요약으로 변환한다."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Iterable
from typing import Literal, TypedDict

from ..lidar.preprocess import NormalizedScan
from ..types import Decision, FusedObject, FusionStatus, RangeSource, SourceFlag

# 표시 해상도. 위험 거리나 유효 불유효를 정하는 판정 임계값과 무관하다.
_EDGES_DEG = tuple(range(-180, 181, 15))
_EDGES_RAD = tuple(math.radians(degree) for degree in _EDGES_DEG)


class RiskSector(TypedDict):
    start_deg: int
    end_deg: int
    state: Literal["WARNING", "OBSERVATION_UNKNOWN", "OBSERVED"]
    valid_ray_count: int
    min_observed_range_m: float | None
    warning_ids: list[str]
    unknown_ids: list[str]


class RiskSectors(TypedDict):
    frame_id: str
    sectors: list[RiskSector]
    unlocated_warning_ids: list[str]
    unlocated_unknown_ids: list[str]


def _sector_index(bearing_rad: float) -> int:
    # 두 끝은 뒤쪽의 같은 방향이며, 각 구간은 [시작, 끝)이다.
    if bearing_rad == math.pi:
        bearing_rad = -math.pi
    return bisect_right(_EDGES_RAD, bearing_rad) - 1


def _lidar_bearing(scan: NormalizedScan, obj: FusedObject) -> float | None:
    if (
        obj.session_id == scan.session_id
        and obj.time_domain is scan.time_domain
        and obj.frame_id == scan.frame_id
        and obj.status in (FusionStatus.LIDAR_ONLY, FusionStatus.CONFIRMED_FUSED)
        and obj.range_source is RangeSource.LIDAR_MEASURED
        and SourceFlag.LIDAR in obj.source_flags
    ):
        return obj.bearing_laser_rad
    return None


def build_risk_sectors(scan: NormalizedScan, objects: Iterable[FusedObject]) -> RiskSectors:
    """집계 우선순위는 경고 → 관측 미확정 → 유효 반사 관측 순이다.

    각도와 거리는 정규화된 스캔과 같은 좌표계의 기록에서만 읽는다.
    방향을 붙일 수 없는 판단은 별도로 보존하고, 유효 반사 역시 안전을 뜻하지 않는다.
    """
    sectors: list[RiskSector] = [
        {
            "start_deg": start,
            "end_deg": end,
            "state": "OBSERVATION_UNKNOWN",
            "valid_ray_count": 0,
            "min_observed_range_m": None,
            "warning_ids": [],
            "unknown_ids": [],
        }
        for start, end in zip(_EDGES_DEG[:-1], _EDGES_DEG[1:], strict=True)
    ]
    for bearing, distance in zip(scan.angles_rad, scan.ranges_m, strict=True):
        if distance is None:
            continue
        sector = sectors[_sector_index(bearing)]
        sector["valid_ray_count"] += 1
        nearest = sector["min_observed_range_m"]
        if nearest is None or distance < nearest:
            sector["min_observed_range_m"] = distance

    unlocated_warning_ids: list[str] = []
    unlocated_unknown_ids: list[str] = []
    for obj in objects:
        if obj.decision is Decision.CLEAR_IN_TESTED_AREA:
            continue
        bearing = _lidar_bearing(scan, obj)
        if bearing is None:
            unlocated = (
                unlocated_warning_ids if obj.decision is Decision.WARNING else unlocated_unknown_ids
            )
            unlocated.append(obj.object_id)
            continue
        sector = sectors[_sector_index(bearing)]
        if obj.decision is Decision.WARNING:
            sector["warning_ids"].append(obj.object_id)
        else:
            sector["unknown_ids"].append(obj.object_id)

    for sector in sectors:
        if sector["warning_ids"]:
            sector["state"] = "WARNING"
        elif sector["valid_ray_count"] and not sector["unknown_ids"]:
            sector["state"] = "OBSERVED"

    return {
        "frame_id": scan.frame_id,
        "sectors": sectors,
        "unlocated_warning_ids": unlocated_warning_ids,
        "unlocated_unknown_ids": unlocated_unknown_ids,
    }
