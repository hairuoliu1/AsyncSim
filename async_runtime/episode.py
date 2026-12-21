"""供后续仿真器适配器使用的纯 CPU 异步 episode 运行时。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from enum import StrEnum
import hashlib
import itertools
import math
from typing import Any

from async_runtime.action_chunk import ActionChunkBuffer, CanonicalActionChunk
from async_runtime.canonical_command import CanonicalCommand, CommandBuffer
from async_runtime.clock import DeterministicClock, SimClock
from async_runtime.latency import LatencyModel
from async_runtime.metrics import MetricsRecorder
from async_runtime.packet import EpisodeInfo, StreamPacket
from async_runtime.scheduler import StreamScheduler
from async_runtime.stream_buffer import StreamBuffer


def _stream_latency_seed(seed: int | None, stream: str) -> int | None:
    """按 episode 种子和流名称派生可复现且跨模态独立的随机种子。"""
    if seed is None:
        return None
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


class EpisodeState(StrEnum):
    CREATED = "created"
    RESETTING = "resetting"
    READY = "ready"
    RUNNING = "running"
    SAFE_HOLD = "safe_hold"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    FINISHED = "finished"


SensorProducer = Callable[[str, float], Any]
ActionReleaseHandler = Callable[[], None]
PhysicsHandler = Callable[[float, float], None]
ResetHandler = Callable[[], None]
ResultProvider = Callable[[], Mapping[str, Any]]
CloseHandler = Callable[[], None]
CommandHandler = Callable[[CanonicalCommand], None]


class AsyncEpisodeRuntime:
    """在不导入仿真器代码的情况下驱动带时间戳的数据流和命令。

    适配器为每条数据流注册生产器，并注册 canonical command 处理器。``tick`` 负责推进
    时钟、应用命令、采集到期的传感器事件并记录指标。因此可以围绕该类接入
    Isaac Sim，而无需改变数据包或调度语义。
    """

    def __init__(
        self,
        clock: SimClock | None = None,
        physics_dt: float = 0.004,
        command_delay_s: float = 0.0,
    ):
        if not math.isfinite(physics_dt) or physics_dt <= 0.0:
            raise ValueError("physics_dt must be greater than zero")
        self.clock = clock or DeterministicClock()
        self.physics_dt = float(physics_dt)
        if not math.isfinite(command_delay_s) or command_delay_s < 0.0:
            raise ValueError("command_delay_s must be finite and non-negative")
        self.command_delay_s = float(command_delay_s)
        self.stream_scheduler = StreamScheduler()
        self.command_buffer = CommandBuffer()
        self.action_chunks = ActionChunkBuffer()
        self._chunk_mode = False
        self._chunk_action_dt_s = None
        self._command_progress = None
        self.metrics_recorder = MetricsRecorder()
        self.state = EpisodeState.CREATED
        self.episode_id: str | None = None
        self.seed: int | None = None
        self.recording_directory: str | None = None
        self._episode_counter = itertools.count(1)
        self._buffers: dict[str, StreamBuffer] = {}
        self._pending_stream_packets: dict[str, list[StreamPacket]] = {}
        self._latency_models: dict[str, LatencyModel] = {}
        self._producers: dict[str, SensorProducer] = {}
        self._physics_handler: PhysicsHandler | None = None
        self._result_provider: ResultProvider | None = None
        self._reset_handlers: list[ResetHandler] = []
        self._close_handlers: list[CloseHandler] = []
        self._closed = False
        self._seq_by_stream: dict[str, int] = {}
        self._last_applied_seq: int | None = None
        self._command_group_dims: dict[str, int] = {}
        self.command_action_space = "joint_position"
        self._command_handler: CommandHandler | None = None
        self._command_release: ActionReleaseHandler | None = None
        self._command_ready: Callable[[], bool] | None = None
        self._last_command_applied: dict[str, Any] | None = None
        self._policy_snapshot_handler: Callable[[tuple[str, ...], float], dict[str, Any]] | None = None

    def set_policy_snapshot_handler(self, handler: Callable[[tuple[str, ...], float], dict[str, Any]]) -> None:
        self._policy_snapshot_handler = handler

    def capture_policy_snapshot(self, streams: tuple[str, ...]) -> dict[str, Any]:
        self._require_episode()
        if self._policy_snapshot_handler is None:
            raise RuntimeError("runtime does not support fresh policy snapshots")
        for stream in streams:
            self._get_buffer(stream)
        now = self.clock.now()
        sample_ns = self.clock.wall_now_ns()
        payloads = self._policy_snapshot_handler(streams, now)
        if self.clock.now() != now:
            raise RuntimeError("policy capture advanced the simulation clock")
        packets = {}
        for stream in streams:
            seq = self._seq_by_stream[stream]
            self._seq_by_stream[stream] += 1
            packet = StreamPacket(
                episode_id=self.episode_id, stream=stream, seq=seq,
                capture_ts=now, available_ts=now, payload=payloads[stream],
                wall_ts_ns=sample_ns, metadata={"source": "policy_capture"},
            )
            packets[stream] = {"status": "available", "packet": packet.to_dict(), "age_s": 0.0}
        return {
            "episode_id": self.episode_id, "sim_ts": now,
            "clock_anchor": {"sim_ts": now, "monotonic_ns": self.clock.wall_now_ns()},
            "packets": packets,
        }

    def set_command_handlers(
        self,
        group_dims: Mapping[str, int],
        apply: CommandHandler,
        release: ActionReleaseHandler | None = None,
        *, action_space: str = "joint_position",
        ready: Callable[[], bool] | None = None,
        chunk_action_dt_s: float | None = None,
        progress: Callable[[], dict] | None = None,
    ) -> None:
        if self.state not in (EpisodeState.CREATED, EpisodeState.FINISHED):
            raise RuntimeError("command layout can only be configured outside an episode")
        if not group_dims or any(
            not isinstance(name, str) or not name.strip() or
            isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
            for name, dim in group_dims.items()
        ):
            raise ValueError("group_dims must map group names to positive dimensions")
        if not callable(apply) or (release is not None and not callable(release)):
            raise TypeError("command handlers must be callable")
        if ready is not None and not callable(ready):
            raise TypeError("command readiness handler must be callable or None")
        if chunk_action_dt_s is not None and (ready is None or not math.isfinite(chunk_action_dt_s) or chunk_action_dt_s <= 0):
            raise ValueError("chunk execution requires a completion gate and positive action period")
        if progress is not None and not callable(progress):
            raise TypeError("command progress handler must be callable")
        if action_space not in {"joint_position", "eef_pose"}:
            raise ValueError("unsupported command action space")
        if action_space == "eef_pose" and any(dim != 8 for dim in group_dims.values()):
            raise ValueError("eef_pose command groups must have dimension eight")
        self.command_action_space = action_space
        self._command_group_dims = dict(group_dims)
        self._command_handler = apply
        self._command_release = release
        self._command_ready = ready
        self._chunk_action_dt_s = chunk_action_dt_s
        self._command_progress = progress

    def register_stream(
        self,
        stream: str,
        rate_hz: float,
        producer: SensorProducer,
        *,
        capacity: int = 1,
        overflow: str = "drop_old",
        latency: LatencyModel | None = None,
    ) -> None:
        if self.state not in (EpisodeState.CREATED, EpisodeState.READY, EpisodeState.FINISHED):
            raise RuntimeError("streams can only be registered outside a running episode")
        if stream in self._buffers:
            raise ValueError(f"stream {stream!r} is already registered")
        if not callable(producer):
            raise TypeError("producer must be callable")
        self._buffers[stream] = StreamBuffer(stream, capacity=capacity, overflow=overflow)
        self._pending_stream_packets[stream] = []
        self._latency_models[stream] = latency or LatencyModel()
        self._producers[stream] = producer
        self._seq_by_stream[stream] = 0
        self.stream_scheduler.register(stream, rate_hz)

    def set_physics_handler(self, handler: PhysicsHandler | None = None) -> None:
        """注册每个运行时 tick 唯一调用的仿真推进函数。"""
        if handler is not None and not callable(handler):
            raise TypeError("physics handler must be callable or None")
        self._physics_handler = handler

    def add_reset_handler(self, handler: ResetHandler) -> None:
        """注册随 episode reset 一起执行的适配器清理函数。"""
        if not callable(handler):
            raise TypeError("reset handler must be callable")
        if handler not in self._reset_handlers:
            self._reset_handlers.append(handler)

    def add_close_handler(self, handler: CloseHandler) -> None:
        """注册 simulator loop 退出时在其所有者线程执行的资源清理函数。"""
        if not callable(handler):
            raise TypeError("close handler must be callable")
        if handler not in self._close_handlers:
            self._close_handlers.append(handler)

    def set_result_provider(self, provider: ResultProvider | None = None) -> None:
        """注册只读任务结果；provider 仅在 simulator loop 中调用。"""
        if provider is not None and not callable(provider):
            raise TypeError("result provider must be callable or None")
        self._result_provider = provider

    def close(self) -> None:
        """按注册顺序释放仿真资源；重复调用不会再次释放。"""
        if self._closed:
            return
        self._closed = True
        first_error: Exception | None = None
        for handler in self._close_handlers:
            try:
                handler()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        # Bound methods and closures retain the complete simulator/IK graph.
        # Release them even when native teardown failed; a closed runtime cannot
        # execute another episode or keep the old stage's sensor buffers alive.
        self._close_handlers.clear()
        self._reset_handlers.clear()
        self._producers.clear()
        self._physics_handler = None
        self._result_provider = None
        self._policy_snapshot_handler = None
        self._command_handler = None
        self._command_release = None
        self._command_ready = None
        self._command_progress = None
        for buffer in self._buffers.values():
            buffer.reset()
        for pending in self._pending_stream_packets.values():
            pending.clear()
        self.state = EpisodeState.FINISHED
        if first_error is not None:
            raise first_error

    def reset(
        self, seed: int | None = None, episode_id: str | None = None,
        recording_directory: str | None = None,
    ) -> EpisodeInfo:
        if self._closed:
            raise RuntimeError("cannot reset a closed runtime")
        self.state = EpisodeState.RESETTING
        self.seed = seed
        self.recording_directory = recording_directory
        self.episode_id = episode_id or f"episode-{next(self._episode_counter):06d}"
        self.clock.reset(0.0)
        self.stream_scheduler.reset(0.0)
        for buffer in self._buffers.values():
            buffer.reset()
        for pending in self._pending_stream_packets.values():
            pending.clear()
        for stream in self._seq_by_stream:
            self._seq_by_stream[stream] = 0
        for stream, latency in self._latency_models.items():
            latency.reset(_stream_latency_seed(seed, stream))
        self.command_buffer.reset()
        self.action_chunks.reset()
        self._chunk_mode = False
        self._last_command_applied = None
        self.metrics_recorder.reset()
        self._last_applied_seq = None
        for handler in self._reset_handlers:
            handler()
        self.state = EpisodeState.READY
        return self.info()

    def start(self) -> EpisodeInfo:
        self._require_episode()
        if self.state != EpisodeState.READY:
            raise RuntimeError(f"cannot start episode in state {self.state.value}")
        self.state = EpisodeState.RUNNING
        return self.info()

    def tick(self, dt: float | None = None) -> list[StreamPacket]:
        self._require_episode()
        if self.state == EpisodeState.READY:
            self.start()
        if self.state not in (EpisodeState.RUNNING, EpisodeState.SAFE_HOLD):
            return []
        if dt is None:
            dt = self.physics_dt
        self.clock.advance(dt)
        sim_ts = self.clock.now()
        self.metrics_recorder.tick()

        if self.state == EpisodeState.RUNNING:
            self._apply_due_command(sim_ts)

        if self._physics_handler is not None:
            self._physics_handler(sim_ts, dt)
        if self._chunk_mode and self._command_ready():
            self.action_chunks.complete_action(sim_ts)

        return self.capture_due_streams()

    def capture_due_streams(self) -> list[StreamPacket]:
        """Publish scheduled observations without advancing physical or simulation time."""
        self._require_episode()
        sim_ts = self.clock.now()
        packets = []
        for event in self.stream_scheduler.tick(sim_ts):
            packet = self._capture(event.stream, event.capture_ts)
            if packet is not None:
                packets.append(packet)
        self._deliver_pending_streams(sim_ts)
        return packets

    @property
    def command_group_dims(self) -> dict[str, int]:
        return dict(self._command_group_dims)

    def submit_command(self, command: CanonicalCommand) -> dict[str, Any]:
        self._require_episode()
        reason = "accepted"
        if self._chunk_mode:
            reason = "command_mode_conflict"
        elif command.episode_id != self.episode_id:
            reason = "episode_mismatch"
        elif self.state not in (EpisodeState.READY, EpisodeState.RUNNING):
            reason = "episode_not_accepting_commands"
        elif self._command_handler is None:
            reason = "unsupported_command"
        elif command.action_space != self.command_action_space:
            reason = "action_space_mismatch"
        elif set(command.groups) != set(self._command_group_dims) or any(
            len(command.groups[name]) != dim for name, dim in self._command_group_dims.items()
        ):
            reason = "group_mismatch"
        else:
            apply_after = command.apply_after_sim_ts + self.command_delay_s
            reason = (
                "expired" if apply_after >= command.expires_at_sim_ts
                else self.command_buffer.submit(
                    replace(command, apply_after_sim_ts=apply_after), self.clock.now(),
                )
            )
            if reason == "accepted":
                self.metrics_recorder.record_command_submitted()
            elif reason == "expired":
                self.metrics_recorder.record_command_expired()
        return {
            "episode_id": command.episode_id,
            "command_seq": command.command_seq,
            "plan_id": command.plan_id,
            "accepted": reason in ("accepted", "duplicate"),
            "reason": reason,
        }

    def submit_action_chunk(self, chunk: CanonicalActionChunk) -> dict[str, Any]:
        self._require_episode()
        command = chunk.first
        if command.episode_id != self.episode_id:
            reason = "episode_mismatch"
        elif self.state not in (EpisodeState.READY, EpisodeState.RUNNING):
            reason = "episode_not_accepting_commands"
        elif self._chunk_action_dt_s is None:
            reason = "unsupported_action_chunks"
        elif not math.isclose(chunk.action_dt_s, self._chunk_action_dt_s, rel_tol=0, abs_tol=1e-9):
            reason = "action_period_mismatch"
        elif self.command_buffer.seen:
            reason = "command_mode_conflict"
        elif command.apply_after_sim_ts + self.command_delay_s >= command.expires_at_sim_ts:
            reason = "expired"
            self.action_chunks.expired += len(chunk.commands)
            self.metrics_recorder.record_command_expired(len(chunk.commands))
        elif command.action_space != self.command_action_space:
            reason = "action_space_mismatch"
        elif {k: len(v) for k, v in command.groups.items()} != self._command_group_dims:
            reason = "group_mismatch"
        else:
            chunk = replace(
                chunk,
                commands=tuple(
                    replace(c, apply_after_sim_ts=c.apply_after_sim_ts + self.command_delay_s)
                    for c in chunk.commands
                ),
            )
            reason = self.action_chunks.submit(chunk, self.clock.now())
            if reason == "accepted":
                self._chunk_mode = True
                for _ in chunk.commands:
                    self.metrics_recorder.record_command_submitted()
            elif reason == "expired":
                self.metrics_recorder.record_command_expired(len(chunk.commands))
        return {"episode_id":command.episode_id, "plan_id":command.plan_id,
                "command_seq":command.command_seq, "action_count":len(chunk.commands),
                "accepted":reason in {"accepted", "duplicate"}, "reason":reason}

    def action_chunk_status(self):
        return {**self.action_chunks.status(), "enabled":self._chunk_action_dt_s is not None,
                "feedback":{} if self._command_progress is None else self._command_progress()}

    def read_snapshot(self, streams: tuple[str, ...], sim_ts: float | None = None) -> dict[str, Any]:
        self._require_episode()
        now = self._read_ts(sim_ts)
        clock_sim_ts = self.clock.now()
        sample_ns = self.clock.wall_now_ns()
        packets: dict[str, dict[str, Any]] = {}
        for stream in streams:
            packet = self._get_buffer(stream).latest_before(now)
            self.metrics_recorder.record_stream_read(stream, packet, now)
            packets[stream] = {
                "status": "missing" if packet is None else "available",
                "packet": None if packet is None else packet.to_dict(),
                "age_s": None if packet is None else max(0.0, now - packet.capture_ts),
            }
        return {
            "episode_id": self.episode_id,
            "sim_ts": now,
            "clock_anchor": {"sim_ts": clock_sim_ts, "monotonic_ns": sample_ns},
            "packets": packets,
        }

    def get_latest(self, stream: str, sim_ts: float | None = None) -> StreamPacket | None:
        buffer = self._get_buffer(stream)
        now = self._read_ts(sim_ts)
        packet = buffer.latest_before(now)
        self.metrics_recorder.record_stream_read(stream, packet, now)
        return packet

    def poll(self, stream: str, after_seq: int | None = None, sim_ts: float | None = None) -> list[StreamPacket]:
        buffer = self._get_buffer(stream)
        now = self._read_ts(sim_ts)
        packets = buffer.available(now, after_seq=after_seq)
        if packets:
            for packet in packets:
                self.metrics_recorder.record_stream_read(stream, packet, now)
        else:
            self.metrics_recorder.record_stream_read(stream, None, now)
        return packets

    def mark_done(self, success: bool) -> EpisodeInfo:
        self._require_episode()
        if self.state not in (EpisodeState.RUNNING, EpisodeState.SAFE_HOLD):
            raise RuntimeError(f"cannot mark done in state {self.state.value}")
        self.state = EpisodeState.SUCCEEDED if success else EpisodeState.FAILED
        return self.info()

    def safe_hold(self) -> EpisodeInfo:
        self._require_episode()
        if self.state == EpisodeState.RUNNING:
            self.state = EpisodeState.SAFE_HOLD
        if self._command_release is not None:
            self._command_release()
        self.command_buffer.pending.clear()
        self.command_buffer.held = None
        self.action_chunks.cancel(self.clock.now())
        return self.info()

    def resume(self) -> EpisodeInfo:
        self._require_episode()
        if self.state != EpisodeState.SAFE_HOLD:
            raise RuntimeError(f"cannot resume episode in state {self.state.value}")
        self.state = EpisodeState.RUNNING
        return self.info()

    def finish(self) -> EpisodeInfo:
        self._require_episode()
        if self.state not in (EpisodeState.SUCCEEDED, EpisodeState.FAILED, EpisodeState.SAFE_HOLD):
            raise RuntimeError(f"cannot finish episode in state {self.state.value}")
        self.state = EpisodeState.FINISHED
        return self.info()

    def info(self) -> EpisodeInfo:
        self._require_episode()
        return EpisodeInfo(self.episode_id, self.seed, self.state.value, self.clock.now())

    def metrics(self) -> dict[str, Any]:
        buffer_metrics = {}
        for stream, buffer in sorted(self._buffers.items()):
            stats = buffer.stats().to_dict()
            stats["pending_delivery"] = len(self._pending_stream_packets[stream])
            buffer_metrics[stream] = stats
        runtime_snapshot = self.metrics_recorder.snapshot()
        if self._chunk_mode:
            pending_count = (
                len(self.action_chunks.pending.commands)
                if self.action_chunks.pending is not None
                else 0
            )
            if self.action_chunks.active is not None:
                pending_count += max(0, len(self.action_chunks.active.commands) - self.action_chunks.index)
            applied_seq = self._last_applied_seq
        else:
            pending_count = len(self.command_buffer.pending)
            applied_seq = self.command_buffer.applied_seq
        return {
            "episode_id": self.episode_id,
            "state": self.state.value,
            "sim_ts": self.clock.now(),
            "streams": buffer_metrics,
            "commands": {
                "pending": pending_count,
                "applied_seq": applied_seq,
                "expired": runtime_snapshot["commands"]["expired"],
                "last_applied": self._last_command_applied,
            },
            "runtime": runtime_snapshot,
            "action_chunk": {**self.action_chunk_status(), "history": self.action_chunks.history},
        }

    def result(self) -> dict[str, Any]:
        self._require_episode()
        if self._result_provider is None:
            raise RuntimeError("episode runtime does not have a result provider")
        result = self._result_provider()
        if not isinstance(result, Mapping):
            raise TypeError("result provider must return a mapping")
        return {
            "episode_id": self.episode_id,
            "state": self.state.value,
            "sim_ts": self.clock.now(),
            "result": dict(result),
        }

    def _capture(self, stream: str, capture_ts: float) -> StreamPacket | None:
        seq = self._seq_by_stream[stream]
        self._seq_by_stream[stream] += 1
        latency = self._latency_models[stream]
        available_ts = latency.sample_available_ts(capture_ts)
        self.metrics_recorder.record_stream_produced(stream)
        if available_ts is None:
            self.metrics_recorder.record_stream_dropped(stream)
            return None
        payload = self._producers[stream](stream, capture_ts)
        packet = StreamPacket(
            episode_id=self.episode_id,
            stream=stream,
            seq=seq,
            capture_ts=capture_ts,
            available_ts=available_ts,
            payload=payload,
            wall_ts_ns=self.clock.wall_now_ns(),
        )
        self._pending_stream_packets[stream].append(packet)
        return packet

    def _deliver_pending_streams(self, sim_ts: float) -> None:
        """Move packets whose modeled transport delay elapsed into visible buffers."""
        for stream, pending in self._pending_stream_packets.items():
            ready = [packet for packet in pending if packet.available_ts <= sim_ts + 1e-12]
            if not ready:
                continue
            ready_ids = {id(packet) for packet in ready}
            self._pending_stream_packets[stream] = [packet for packet in pending if id(packet) not in ready_ids]
            ready.sort(key=lambda packet: (packet.available_ts, packet.seq))
            buffer = self._buffers[stream]
            for packet in ready:
                before = buffer.stats()
                buffer.push(packet)
                after = buffer.stats()
                overflow_drops = (after.dropped_old + after.dropped_new) - (
                    before.dropped_old + before.dropped_new
                )
                if overflow_drops:
                    self.metrics_recorder.record_stream_dropped(stream, overflow_drops, reason="overflow")

    def _apply_due_command(self, sim_ts: float) -> None:
        # Native interpolation is non-preemptible, including by target expiry.
        # Explicit safe_hold/reset still bypass this gate for safety.
        if self._command_ready is not None and not self._command_ready():
            return
        if self._chunk_mode:
            expired_before = self.action_chunks.expired
            command = self.action_chunks.next_command(sim_ts)
            if self.action_chunks.expired > expired_before:
                self.metrics_recorder.record_command_expired(self.action_chunks.expired - expired_before)
            if command is not None:
                self._command_handler(command)
                self.metrics_recorder.record_command_applied(command.issued_sim_ts, sim_ts)
                self._last_applied_seq = command.command_seq
                self._last_command_applied = {
                    "command_seq": command.command_seq,
                    "plan_id": command.plan_id,
                    "issued_sim_ts": command.issued_sim_ts,
                    "applied_sim_ts": sim_ts,
                    "latency_s": sim_ts - command.issued_sim_ts,
                }
            return
        expired_before = self.command_buffer.expired
        command, expired_hold = self.command_buffer.tick(sim_ts)
        if self.command_buffer.expired > expired_before:
            self.metrics_recorder.record_command_expired(self.command_buffer.expired - expired_before)
        if expired_hold and command is None:
            self.safe_hold()
            return
        if command is not None and command.command_seq == self.command_buffer.applied_seq:
            if self._last_applied_seq != command.command_seq:
                assert self._command_handler is not None
                self._command_handler(command)
                self.metrics_recorder.record_command_applied(command.issued_sim_ts, sim_ts)
                self._last_applied_seq = command.command_seq
                self._last_command_applied = {
                    "plan_id": command.plan_id,
                    "command_seq": command.command_seq,
                    "issued_sim_ts": command.issued_sim_ts,
                    "applied_sim_ts": sim_ts,
                    "latency_s": sim_ts - command.issued_sim_ts,
                }

    def _get_buffer(self, stream: str) -> StreamBuffer:
        try:
            return self._buffers[stream]
        except KeyError as exc:
            raise KeyError(f"unknown stream {stream!r}") from exc

    def _require_episode(self) -> None:
        if self.episode_id is None:
            raise RuntimeError("reset() must be called before using the episode runtime")

    def _read_ts(self, sim_ts: float | None) -> float:
        now = self.clock.now()
        if sim_ts is None:
            return now
        sim_ts = float(sim_ts)
        if not math.isfinite(sim_ts):
            raise ValueError("sim_ts must be finite")
        if sim_ts > now + 1e-12:
            raise ValueError("sim_ts cannot be in the future")
        return sim_ts
