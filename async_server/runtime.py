"""唯一拥有并推进 AsyncEpisodeRuntime 的 simulator loop。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import gc
from queue import Empty, Queue
from threading import Event, Thread, current_thread
import time
from typing import Any

from async_runtime.episode import AsyncEpisodeRuntime, EpisodeState
from async_runtime.canonical_command import CanonicalCommand
from async_runtime.action_chunk import CanonicalActionChunk
from async_server.health import HealthStatus
from async_server.ablation import AblationTransactions, IDLE_PAUSE_EXECUTION, MODES


class SimulatorLoopError(RuntimeError):
    """simulator loop 无法执行命令时抛出。"""


class EpisodeMismatchError(SimulatorLoopError):
    """session 绑定 episode 与当前 runtime 不一致时抛出。"""


@dataclass(slots=True)
class _Command:
    operation: str
    payload: dict[str, Any]
    result: Queue[tuple[bool, Any]] = field(default_factory=lambda: Queue(maxsize=1))


class SimulatorLoop:
    """在单一 owner 线程中串行执行所有 runtime 和 simulator 调用。"""

    ACTIVE_STATES = frozenset({EpisodeState.READY, EpisodeState.RUNNING, EpisodeState.SAFE_HOLD})

    def __init__(
        self,
        runtime: AsyncEpisodeRuntime | Callable[[], AsyncEpisodeRuntime],
        *,
        tick_interval_s: float = 0.001,
        command_timeout_s: float = 10.0,
        pause_when_idle: bool = False,
        rebuild_on_reset: bool = False,
    ):
        if not isinstance(runtime, AsyncEpisodeRuntime) and not callable(runtime):
            raise TypeError("runtime must be an AsyncEpisodeRuntime or a runtime factory")
        if tick_interval_s < 0.0:
            raise ValueError("tick_interval_s must be non-negative")
        if command_timeout_s <= 0.0:
            raise ValueError("command_timeout_s must be greater than zero")
        if not isinstance(rebuild_on_reset, bool):
            raise TypeError("rebuild_on_reset must be a boolean")
        if rebuild_on_reset and isinstance(runtime, AsyncEpisodeRuntime):
            raise ValueError("rebuild_on_reset requires a runtime factory")
        self._runtime = runtime if isinstance(runtime, AsyncEpisodeRuntime) else None
        self._runtime_factory = None if isinstance(runtime, AsyncEpisodeRuntime) else runtime
        self.rebuild_on_reset = rebuild_on_reset
        self._reset_attempts = 0
        self._runtime_generation = int(self._runtime is not None)
        self._rebuild_error: str | None = None
        self.tick_interval_s = float(tick_interval_s)
        self.command_timeout_s = float(command_timeout_s)
        if not isinstance(pause_when_idle, bool):
            raise TypeError("pause_when_idle must be a boolean")
        self.pause_when_idle = pause_when_idle
        self._commands: Queue[_Command] = Queue()
        self._stop = Event()
        self._started = Event()
        self._thread: Thread | None = None
        self._startup_error: Exception | None = None
        self._last_error: str | None = None
        self._auto_tick = True
        self.ablation = AblationTransactions()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def runtime(self) -> AsyncEpisodeRuntime:
        if self._runtime is None:
            raise SimulatorLoopError("runtime is not initialized")
        return self._runtime

    def start(self) -> None:
        if self.running:
            return
        self._prepare_start()
        self._thread = Thread(target=self._run, name="asyncsim-simulator", daemon=True)
        self._thread.start()
        if not self._started.wait(self.command_timeout_s):
            raise SimulatorLoopError("simulator loop did not start in time")
        self._raise_startup_error()

    def run_forever(self, *, on_started: Callable[[], None] | None = None) -> None:
        """在调用线程中运行 loop，供要求主线程所有权的 simulator 使用。"""

        if self.running:
            raise SimulatorLoopError("simulator loop is already running")
        self._prepare_start()
        self._thread = current_thread()
        try:
            self._run(on_started=on_started)
            self._raise_startup_error()
        finally:
            self._thread = None

    def request_stop(self) -> None:
        """请求 owner loop 在当前命令或 tick 完成后退出。"""

        self._stop.set()

    def call(self, operation: str, *, timeout_s: float | None = None, **payload: Any) -> Any:
        if not self.running or self._stop.is_set():
            raise SimulatorLoopError("simulator loop is not running")
        command = _Command(operation=operation, payload=payload)
        self._commands.put(command)
        timeout = self.command_timeout_s if timeout_s is None else timeout_s
        try:
            succeeded, value = command.result.get(timeout=timeout)
        except Empty as exc:
            raise TimeoutError(f"simulator command {operation!r} timed out") from exc
        if succeeded:
            return value
        raise value

    def close(self, timeout_s: float | None = None) -> None:
        self.request_stop()
        thread = self._thread
        if thread is None or thread is current_thread():
            return
        thread.join(self.command_timeout_s if timeout_s is None else timeout_s)
        if thread.is_alive():
            raise SimulatorLoopError("simulator loop did not stop in time")

    def _prepare_start(self) -> None:
        self._stop.clear()
        self._started.clear()
        self._startup_error = None

    def _raise_startup_error(self) -> None:
        if self._startup_error is not None:
            raise SimulatorLoopError(f"runtime factory failed: {self._startup_error}") from self._startup_error

    def _run(self, *, on_started: Callable[[], None] | None = None) -> None:
        try:
            if self._runtime is None:
                if self._runtime_factory is None:
                    raise SimulatorLoopError("runtime factory is unavailable")
                runtime = self._runtime_factory()
                if not isinstance(runtime, AsyncEpisodeRuntime):
                    raise TypeError("runtime factory must return AsyncEpisodeRuntime")
                self._runtime = runtime
                self._runtime_generation += 1
            self._validate_runtime(self.runtime)
        except Exception as exc:
            self._startup_error = exc
            self._started.set()
            return
        self._started.set()
        try:
            if on_started is not None:
                on_started()
            while not self._stop.is_set():
                processed = self._drain_commands()
                if self._stop.is_set():
                    break
                if self._should_tick():
                    tick_start = time.monotonic()
                    self._tick_once()
                    if self.tick_interval_s:
                        self._service_between_ticks(tick_start + self.tick_interval_s)
                elif not processed:
                    try:
                        command = self._commands.get(timeout=max(self.tick_interval_s, 0.001))
                    except Empty:
                        continue
                    self._execute(command)
        finally:
            self._stop.set()
            self._fail_pending_commands(SimulatorLoopError("simulator loop stopped"))
            try:
                self.runtime.close()
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
            finally:
                self._fail_pending_commands(SimulatorLoopError("simulator loop stopped"))

    def _validate_runtime(self, runtime: AsyncEpisodeRuntime) -> None:
        if not isinstance(runtime, AsyncEpisodeRuntime):
            raise TypeError("runtime factory must return AsyncEpisodeRuntime")
        if self.pause_when_idle:
            from async_runtime.clock import DeterministicClock

            if (not isinstance(runtime.clock, DeterministicClock)
                    or not runtime.action_chunk_status()["enabled"]
                    or runtime.command_delay_s != 0):
                raise ValueError("idle pause requires native chunks, deterministic time and zero command delay")

    def _rebuild_runtime(self) -> None:
        # Native env.close() replaces the USD stage. No adapter bound to the old
        # stage may survive; construct the complete bundle again on this thread.
        replacement = None
        try:
            self.runtime.close()
            gc.collect()
            replacement = self._runtime_factory()
            if replacement is self._runtime:
                raise RuntimeError("runtime factory reused the closed runtime")
            self._validate_runtime(replacement)
        except Exception as exc:
            if isinstance(replacement, AsyncEpisodeRuntime) and replacement is not self._runtime:
                try:
                    replacement.close()
                except Exception:
                    pass
            self._rebuild_error = f"{type(exc).__name__}: {exc}"
            raise SimulatorLoopError("stage rebuild failed; restart the simulator process") from exc
        self._runtime = replacement
        self._runtime_generation += 1

    def _episode_lifecycle(self) -> dict[str, Any]:
        return {
            "execution": "rebuild_stage_per_episode_v1" if self.rebuild_on_reset else "reuse_runtime",
            "runtime_generation": self._runtime_generation,
            "reset_attempts": self._reset_attempts,
        }

    def _service_between_ticks(self, deadline: float | None = None) -> None:
        """在剩余节拍周期内服务 RPC，不增加额外的物理等待。"""
        target = time.monotonic() + self.tick_interval_s if deadline is None else deadline
        while not self._stop.is_set():
            remaining = target - time.monotonic()
            if remaining <= 0:
                return
            try:
                command = self._commands.get(timeout=remaining)
            except Empty:
                return
            self._execute(command)

    def _fail_pending_commands(self, error: Exception) -> None:
        """loop 停止时快速唤醒所有排队等待中的调用方。"""
        while True:
            try:
                command = self._commands.get_nowait()
            except Empty:
                return
            command.result.put((False, error))

    def _drain_commands(self, limit: int = 64) -> bool:
        processed = False
        for _ in range(limit):
            try:
                command = self._commands.get_nowait()
            except Empty:
                break
            self._execute(command)
            processed = True
        return processed

    def _execute(self, command: _Command) -> None:
        try:
            result = self._dispatch(command.operation, command.payload)
        except Exception as exc:
            command.result.put((False, exc))
        else:
            command.result.put((True, result))

    def _dispatch(self, operation: str, payload: dict[str, Any]) -> Any:
        if operation == "health":
            episode = self.runtime.info().to_dict() if self.runtime.episode_id is not None else None
            result = HealthStatus(
                ready=self._last_error is None,
                loop_running=True,
                registered_streams=tuple(sorted(self.runtime.stream_scheduler.registrations())),
                episode=episode,
                last_error=self._last_error,
            ).to_dict()
            result["canonical_group_dims"] = self.runtime.command_group_dims
            result["command_action_space"] = self.runtime.command_action_space
            result["action_chunk"] = self.runtime.action_chunk_status()
            result["ablation_modes"] = list(MODES)
            result["ablation"] = self.ablation.metrics()
            result["idle_pause"] = self._idle_pause_status()
            result["episode_lifecycle"] = self._episode_lifecycle()
            return result
        if operation == "reset":
            self._auto_tick = False
            self.ablation.reset()
            try:
                if self._rebuild_error is not None:
                    raise SimulatorLoopError("stage rebuild failed; restart the simulator process")
                if self.rebuild_on_reset and self._reset_attempts:
                    self._rebuild_runtime()
                self._reset_attempts += 1
                episode_id = payload.get("episode_id")
                if self.rebuild_on_reset and not episode_id:
                    episode_id = f"episode-{self._reset_attempts:06d}"
                result = self.runtime.reset(
                    seed=payload.get("seed"), episode_id=episode_id,
                    recording_directory=payload.get("recording_directory"),
                )
                if self.pause_when_idle:
                    self.runtime.capture_due_streams()
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                raise
            self._last_error = None
            self._auto_tick = True
            return result.to_dict()

        expected_episode = payload.pop("expected_episode", None)
        self._ensure_episode(expected_episode)
        if operation == "streams":
            return tuple(sorted(self.runtime.stream_scheduler.registrations()))
        if operation == "poll":
            return [
                packet.to_dict()
                for packet in self.runtime.poll(
                    payload["stream"],
                    after_seq=payload.get("after_seq"),
                    sim_ts=payload.get("sim_ts"),
                )
            ]
        if operation == "get_latest":
            packet = self.runtime.get_latest(payload["stream"], sim_ts=payload.get("sim_ts"))
            return None if packet is None else packet.to_dict()
        if operation == "read_snapshot":
            return self.runtime.read_snapshot(payload["streams"], sim_ts=payload.get("sim_ts"))
        if operation == "policy_snapshot":
            if self.pause_when_idle and payload.get("mode") not in {"stream_paused", "fresh_paused"}:
                raise ValueError("idle-paused server requires a paused observation mode")
            if "lease_timeout_s" in payload:
                payload["timeout_s"] = payload.pop("lease_timeout_s")
            return self.ablation.capture(self.runtime, **payload)
        if operation == "finish_inference":
            if self.pause_when_idle:
                if payload.get("command") is not None:
                    raise ValueError("idle pause accepts complete native chunks only")
                if payload.get("chunk") is not None:
                    self._validate_idle_chunk(payload["chunk"])
            return self.ablation.finish(self.runtime, **payload)
        if operation == "submit_command":
            if self.pause_when_idle:
                raise ValueError("idle pause accepts complete native chunks only")
            command = payload["command"]
            if not isinstance(command, CanonicalCommand):
                raise TypeError("command must be a CanonicalCommand")
            return self.runtime.submit_command(command)
        if operation == "submit_action_chunk":
            chunk = payload["chunk"]
            if not isinstance(chunk, CanonicalActionChunk):
                raise TypeError("chunk must be a CanonicalActionChunk")
            if self.pause_when_idle:
                self._validate_idle_chunk(chunk)
            return self.runtime.submit_action_chunk(chunk)
        if operation == "get_metrics":
            return {**self.runtime.metrics(), "ablation": self.ablation.metrics(),
                    "idle_pause": self._idle_pause_status(),
                    "episode_lifecycle": self._episode_lifecycle()}
        if operation == "get_result":
            return self.runtime.result()
        if operation == "safe_hold":
            self.ablation.release_owner(self.runtime, payload.get("session_id", ""))
            return self.runtime.safe_hold().to_dict()
        raise SimulatorLoopError(f"unsupported simulator operation {operation!r}")

    def _ensure_episode(self, expected_episode: str | None) -> None:
        if self.runtime.episode_id is None:
            raise SimulatorLoopError("reset must create an episode first")
        if expected_episode is not None and expected_episode != self.runtime.episode_id:
            raise EpisodeMismatchError(
                f"session episode {expected_episode!r} does not match current episode {self.runtime.episode_id!r}"
            )

    def _should_tick(self) -> bool:
        if self.ablation.expired():
            pause = self.ablation.pause
            self.ablation.finish(self.runtime, token=pause["token"], session_id=pause["session_id"], reason="lease_expired")
            self._last_error = "inference pause lease expired; reset is required"
            self._auto_tick = False
            self.runtime.safe_hold()
        if self.ablation.pause is not None:
            return False
        if self.pause_when_idle and not self.runtime.action_chunk_status()["busy"]:
            return False
        return self._auto_tick and self.runtime.episode_id is not None and self.runtime.state in self.ACTIVE_STATES

    def _validate_idle_chunk(self, chunk: CanonicalActionChunk) -> None:
        if chunk.first.apply_after_sim_ts > self.runtime.clock.now() + 1e-12:
            raise ValueError("idle pause cannot advance time waiting for a future action")

    def _idle_pause_status(self) -> dict[str, Any]:
        return {"enabled": self.pause_when_idle,
                "execution": IDLE_PAUSE_EXECUTION if self.pause_when_idle else None,
                "physics_ticks": self.runtime.metrics_recorder.snapshot()["ticks"]}

    def _tick_once(self) -> None:
        try:
            self.runtime.tick()
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._auto_tick = False
            try:
                self.runtime.safe_hold()
            except (RuntimeError, ValueError):
                pass
