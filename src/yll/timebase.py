"""시간 기준 유틸리티 (docs/04, docs/08 §1).

촬영 시각과 처리 완료 시각은 다르다. 모든 시각은 정수 ns이며 같은 ``TimeDomain``끼리만 비교한다.
"""

from __future__ import annotations

import math
import time
from typing import Protocol

from .exceptions import TimeDomainError
from .types import TimeDomain

NS_PER_MS = 1_000_000
NS_PER_S = 1_000_000_000


class Clock(Protocol):
    domain: TimeDomain

    def now_ns(self) -> int: ...


class SystemClock:
    domain = TimeDomain.SYSTEM_TIME

    def now_ns(self) -> int:
        return time.time_ns()


def ns_to_ms(ns: int) -> float:
    return ns / NS_PER_MS


def ms_to_ns(ms: float) -> int:
    if not math.isfinite(ms):
        raise TimeDomainError(f"non-finite duration {ms!r} ms")
    return round(ms * NS_PER_MS)


def require_same_domain(*domains: TimeDomain) -> TimeDomain:
    """서로 다른 시간 도메인을 조용히 섞지 않는다. 변환은 명시적으로 하고 기록한다."""
    if not domains:
        raise ValueError("at least one time domain is required")
    if len(set(domains)) != 1:
        names = sorted(d.value for d in set(domains))
        raise TimeDomainError(f"mixed time domains {names}; convert explicitly and log it")
    return domains[0]


def age_ms(stamp_ns: int, now_ns: int) -> float:
    """관측 나이. 음수(시계 역행·스큐)는 오류로 처리한다."""
    if now_ns < stamp_ns:
        raise TimeDomainError(
            f"negative age ({ns_to_ms(now_ns - stamp_ns):.3f} ms): clock skew or time reversal"
        )
    return ns_to_ms(now_ns - stamp_ns)


def pair_skew_ms(a_ns: int, b_ns: int) -> float:
    return abs(ns_to_ms(a_ns - b_ns))


def is_expired(stamp_ns: int, now_ns: int, ttl_ms: float) -> bool:
    return age_ms(stamp_ns, now_ns) > ttl_ms


def ray_stamp_ns(stamp_first_ray_ns: int, ray_index: int, time_increment_s: float) -> int:
    """``t_ray_i = header.stamp + i * time_increment``.

    ``time_increment_s``가 0 이하이면 드라이버가 광선별 시각을 주지 않은 것이므로 계산을
    거부한다. 호출자는 ``static_scene_only`` 간략 모드로 명시 전환한다(docs/04 시계·스캔 시간 정책).
    """
    if ray_index < 0:
        raise ValueError(f"ray_index must be >= 0, got {ray_index}")
    if not (math.isfinite(time_increment_s) and time_increment_s > 0.0):
        raise TimeDomainError(f"time_increment_s={time_increment_s!r}: per-ray timing unavailable")
    return stamp_first_ray_ns + round(ray_index * time_increment_s * NS_PER_S)
