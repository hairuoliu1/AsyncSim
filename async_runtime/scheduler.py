"""由时钟驱动的传感器和动作调度器。"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class StreamEvent:
    stream: str
    capture_ts: float


class StreamScheduler:
    """以相互独立的固定频率生成传感器事件。"""

    def __init__(self, max_events_per_tick: int = 10_000):
        if isinstance(max_events_per_tick, bool) or max_events_per_tick <= 0:
            raise ValueError("max_events_per_tick must be a positive integer")
        self.max_events_per_tick = max_events_per_tick
        self._intervals: dict[str, float] = {}
        self._next_due: dict[str, float] = {}

    def register(self, stream_name: str, rate_hz: float, start_ts: float = 0.0) -> None:
        if not isinstance(stream_name, str) or not stream_name.strip():
            raise ValueError("stream_name must be a non-empty string")
        rate_hz = self._positive(rate_hz, "rate_hz")
        start_ts = self._finite(start_ts, "start_ts")
        self._intervals[stream_name] = 1.0 / rate_hz
        self._next_due[stream_name] = start_ts

    def unregister(self, stream_name: str) -> None:
        self._intervals.pop(stream_name, None)
        self._next_due.pop(stream_name, None)

    def tick(self, sim_ts: float) -> list[StreamEvent]:
        sim_ts = self._finite(sim_ts, "sim_ts")
        events: list[StreamEvent] = []
        for stream_name in self._intervals:
            interval = self._intervals[stream_name]
            next_due = self._next_due[stream_name]
            while next_due <= sim_ts + 1e-12:
                events.append(StreamEvent(stream=stream_name, capture_ts=next_due))
                next_due += interval
                if len(events) >= self.max_events_per_tick:
                    raise RuntimeError("stream scheduler exceeded max_events_per_tick")
            self._next_due[stream_name] = next_due
        events.sort(key=lambda event: (event.capture_ts, event.stream))
        return events

    def reset(self, start_ts: float = 0.0) -> None:
        start_ts = self._finite(start_ts, "start_ts")
        for stream_name in self._next_due:
            self._next_due[stream_name] = start_ts

    def registrations(self) -> dict[str, float]:
        return {stream: 1.0 / interval for stream, interval in self._intervals.items()}

    @staticmethod
    def _finite(value: float, name: str) -> float:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value
    @classmethod
    def _positive(cls, value: float, name: str) -> float:
        value = cls._finite(value, name)
        if value <= 0.0:
            raise ValueError(f"{name} must be greater than zero")
        return value
