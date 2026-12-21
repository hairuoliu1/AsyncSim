"""用于带时间戳异步传感器数据包的有界缓存。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math

from async_runtime.packet import DuplicateSequenceError, StreamPacket, values_equal


class BufferOverflowError(BufferError):
    """配置为 ``overflow='error'`` 的流缓存已满时抛出。"""


@dataclass(frozen=True, slots=True)
class StreamBufferStats:
    pushed: int
    duplicate: int
    dropped_old: int
    dropped_new: int
    available_reads: int
    misses: int

    def to_dict(self) -> dict[str, int]:
        return {
            "pushed": self.pushed,
            "duplicate": self.duplicate,
            "dropped_old": self.dropped_old,
            "dropped_new": self.dropped_new,
            "available_reads": self.available_reads,
            "misses": self.misses,
        }


class StreamBuffer:
    """单个命名数据流的有界时间戳索引缓存。

    ``available_ts`` 是数据可见时间戳。消费者只能看到可用时间不晚于
    请求仿真时间的数据包。
    """

    OVERFLOW_POLICIES = frozenset({"drop_old", "drop_new", "error"})

    def __init__(self, stream: str, capacity: int = 1, overflow: str = "drop_old"):
        if not isinstance(stream, str) or not stream.strip():
            raise ValueError("stream must be a non-empty string")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        if overflow not in self.OVERFLOW_POLICIES:
            raise ValueError(f"overflow must be one of {sorted(self.OVERFLOW_POLICIES)}")

        self.stream = stream
        self.capacity = capacity
        self.overflow = overflow
        self._packets: dict[int, StreamPacket] = {}
        self._seen_sequences: set[int] = set()
        self._pushed = 0
        self._duplicate = 0
        self._dropped_old = 0
        self._dropped_new = 0
        self._available_reads = 0
        self._misses = 0

    def push(self, packet: StreamPacket) -> bool:
        """插入数据包并返回该数据包是否被保留。

        重复提交内容相同的序列是幂等操作。使用同一序列号提交不同内容会被拒绝，
        因为这种行为会使回放结果产生歧义。
        """
        if packet.stream != self.stream:
            raise ValueError(f"packet stream {packet.stream!r} does not match {self.stream!r}")
        existing = self._packets.get(packet.seq)
        if existing is not None:
            if not values_equal(existing, packet):
                raise DuplicateSequenceError(f"sequence {packet.seq} already exists in stream {self.stream}")
            self._duplicate += 1
            return False
        if packet.seq in self._seen_sequences:
            raise DuplicateSequenceError(f"sequence {packet.seq} was already evicted from stream {self.stream}")

        if len(self._packets) >= self.capacity and self.overflow == "error":
            raise BufferOverflowError(f"stream buffer {self.stream!r} is full")

        self._pushed += 1
        self._seen_sequences.add(packet.seq)
        if len(self._packets) >= self.capacity:
            if self.overflow == "drop_new":
                self._dropped_new += 1
                return False
            oldest_seq = min(self._packets, key=lambda seq: self._sort_key(self._packets[seq]))
            del self._packets[oldest_seq]
            self._dropped_old += 1

        self._packets[packet.seq] = packet
        return True

    def latest(self, available_ts: float | None = None) -> StreamPacket | None:
        """返回在 ``available_ts`` 时刻可见的最新数据包。

        省略 ``available_ts`` 时，所有保留的数据包均视为可见。运行时消费者
        应传入当前仿真时间。
        """
        packet = self._latest(self._visible_packets(available_ts))
        if packet is None:
            self._misses += 1
            return None
        self._available_reads += 1
        return packet

    def latest_before(self, sim_ts: float) -> StreamPacket | None:
        """返回可用时间不晚于 ``sim_ts`` 的最新数据包。"""
        sim_ts = self._finite(sim_ts, "sim_ts")
        return self.latest(available_ts=sim_ts)

    def window(self, start_ts: float, end_ts: float) -> list[StreamPacket]:
        """返回满足 ``start_ts <= available_ts <= end_ts`` 的数据包。"""
        start_ts = self._finite(start_ts, "start_ts")
        end_ts = self._finite(end_ts, "end_ts")
        if end_ts < start_ts:
            raise ValueError("end_ts must be greater than or equal to start_ts")
        packets = [packet for packet in self._packets.values() if start_ts <= packet.available_ts <= end_ts]
        packets.sort(key=self._sort_key)
        if packets:
            self._available_reads += len(packets)
        else:
            self._misses += 1
        return packets

    def available(self, available_ts: float, after_seq: int | None = None) -> list[StreamPacket]:
        """按可用时间顺序返回 ``after_seq`` 之后的所有可见数据包。"""
        available_ts = self._finite(available_ts, "available_ts")
        if after_seq is not None and (isinstance(after_seq, bool) or not isinstance(after_seq, int)):
            raise ValueError("after_seq must be an integer or None")
        packets = [
            packet
            for packet in self._packets.values()
            if packet.available_ts <= available_ts and (after_seq is None or packet.seq > after_seq)
        ]
        packets.sort(key=self._sort_key)
        if packets:
            self._available_reads += len(packets)
        else:
            self._misses += 1
        return packets

    def packets(self) -> tuple[StreamPacket, ...]:
        """按可用时间顺序返回保留的数据包，用于诊断。"""
        return tuple(sorted(self._packets.values(), key=self._sort_key))

    def stats(self) -> StreamBufferStats:
        return StreamBufferStats(
            pushed=self._pushed,
            duplicate=self._duplicate,
            dropped_old=self._dropped_old,
            dropped_new=self._dropped_new,
            available_reads=self._available_reads,
            misses=self._misses,
        )

    def reset(self) -> None:
        self._packets.clear()
        self._seen_sequences.clear()
        self._pushed = 0
        self._duplicate = 0
        self._dropped_old = 0
        self._dropped_new = 0
        self._available_reads = 0
        self._misses = 0

    def _visible_packets(self, available_ts: float | None) -> Iterable[StreamPacket]:
        if available_ts is None:
            return self._packets.values()
        available_ts = self._finite(available_ts, "available_ts")
        return (packet for packet in self._packets.values() if packet.available_ts <= available_ts)

    @staticmethod
    def _latest(packets: Iterable[StreamPacket]) -> StreamPacket | None:
        return max(packets, key=lambda packet: (packet.available_ts, packet.seq), default=None)

    @staticmethod
    def _sort_key(packet: StreamPacket) -> tuple[float, int]:
        return packet.available_ts, packet.seq

    @staticmethod
    def _finite(value: float, name: str) -> float:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value
