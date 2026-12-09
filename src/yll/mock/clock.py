"""수동으로 진행하는 결정적 시계."""

from __future__ import annotations

from ..exceptions import TimeDomainError
from ..timebase import ms_to_ns
from ..types import TimeDomain


class TestClock:
    """테스트·합성 재생용 시계. 기본 도메인은 ``SIM_TIME``이다."""

    __test__ = False  # pytest가 테스트 클래스로 수집하지 않도록

    def __init__(self, start_ns: int = 0, domain: TimeDomain = TimeDomain.SIM_TIME) -> None:
        if start_ns < 0:
            raise TimeDomainError("start_ns must be >= 0")
        self._now_ns = start_ns
        self.domain = domain

    def now_ns(self) -> int:
        return self._now_ns

    def advance_ns(self, delta_ns: int) -> int:
        if delta_ns < 0:
            raise TimeDomainError(
                "TestClock cannot run backwards; use set_ns(..., allow_backwards=True) "
                "to inject time reversal explicitly"
            )
        self._now_ns += delta_ns
        return self._now_ns

    def advance_ms(self, delta_ms: float) -> int:
        return self.advance_ns(ms_to_ns(delta_ms))

    def set_ns(self, now_ns: int, *, allow_backwards: bool = False) -> None:
        if now_ns < 0 or (now_ns < self._now_ns and not allow_backwards):
            raise TimeDomainError(f"refusing to move clock from {self._now_ns} to {now_ns}")
        self._now_ns = now_ns
