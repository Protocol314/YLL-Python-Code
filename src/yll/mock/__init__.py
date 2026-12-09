"""하드웨어 없는 결정적 모의 입력. 합성 결과는 실제 성능 근거로 쓰지 않는다."""

from .clock import TestClock
from .sensors import MockCamera, MockLidar, MockVision, RangeSegment, ScriptedDetection

__all__ = [
    "MockCamera",
    "MockLidar",
    "MockVision",
    "RangeSegment",
    "ScriptedDetection",
    "TestClock",
]
