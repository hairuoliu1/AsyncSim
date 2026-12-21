"""Experimental policy capture and owner-scoped inference pause transactions."""

from __future__ import annotations

import math
import time
from typing import Any
import uuid

from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime, EpisodeState

MODES = ("stream_async", "fresh_async", "stream_paused", "fresh_paused")
IDLE_PAUSE_EXECUTION = "native_chunk_idle_pause_v1"


class AblationTransactions:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.pause: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []
        self.captures = 0
        self._completed: dict[str, tuple[str, str, dict[str, Any]]] = {}

    def capture(self, runtime: AsyncEpisodeRuntime, *, streams: tuple[str, ...], mode: str,
                session_id: str, request_seq: int, timeout_s: float) -> dict[str, Any]:
        if mode not in {"fresh_async", "stream_paused", "fresh_paused"}:
            raise ValueError("policy capture requires a fresh or paused mode")
        if not isinstance(runtime.clock, DeterministicClock):
            raise ValueError("ablation requires a deterministic simulation clock")
        if runtime.state not in {EpisodeState.READY, EpisodeState.RUNNING}:
            raise RuntimeError("episode is not accepting policy observations")
        if self.pause is not None:
            raise RuntimeError("an inference pause is already active")
        if not math.isfinite(timeout_s) or not 0 < timeout_s <= 3600:
            raise ValueError("pause timeout must be in (0, 3600] seconds")
        started = time.monotonic()
        snapshot = (runtime.capture_policy_snapshot(streams) if mode in {"fresh_async", "fresh_paused"}
                    else runtime.read_snapshot(streams))
        if any(entry["packet"] is None for entry in snapshot["packets"].values()):
            raise RuntimeError("policy capture contains missing streams")
        info = {
            "mode": mode, "snapshot_id": uuid.uuid4().hex, "request_seq": request_seq,
            "sim_ts": snapshot["sim_ts"], "physics_step_id": runtime.metrics_recorder.snapshot()["ticks"],
            "capture_wall_s": time.monotonic() - started,
        }
        if mode in {"stream_paused", "fresh_paused"}:
            self.pause = {**info, "token": uuid.uuid4().hex, "session_id": session_id,
                          "episode_id": runtime.episode_id, "started_wall": started,
                          "expires_wall": started + timeout_s}
            info["pause_token"] = self.pause["token"]
        self.captures += 1
        snapshot["ablation"] = info
        return snapshot

    def finish(self, runtime: AsyncEpisodeRuntime, *, token: str, session_id: str,
               command=None, chunk=None, reason: str = "command_ready") -> dict[str, Any]:
        if command is not None and chunk is not None:
            raise ValueError("cannot resume with both a command and an action chunk")
        completed = self._completed.get(token)
        if completed is not None:
            owner, episode_id, result = completed
            if owner != session_id or episode_id != runtime.episode_id:
                raise ValueError("pause token belongs to another session or episode")
            return result
        pause = self.pause
        if pause is None or pause["token"] != token or pause["session_id"] != session_id:
            raise ValueError("invalid inference pause token or owner")
        if pause["episode_id"] != runtime.episode_id:
            raise ValueError("pause token belongs to another episode")
        result = {}
        if command is not None:
            result = runtime.submit_command(command)
            if not result["accepted"]:
                raise RuntimeError(f"paused command rejected: {result['reason']}")
        if chunk is not None:
            result = runtime.submit_action_chunk(chunk)
            if not result["accepted"]:
                raise RuntimeError(f"paused action chunk rejected: {result['reason']}")
        event = {
            "kind": "inference_pause_finished", "request_seq": pause["request_seq"],
            "snapshot_id": pause["snapshot_id"], "reason": reason,
            "start_sim_ts": pause["sim_ts"], "end_sim_ts": runtime.clock.now(),
            "sim_elapsed_s": runtime.clock.now() - pause["sim_ts"],
            "wall_elapsed_s": time.monotonic() - pause["started_wall"],
            "first_command_seq": (chunk.first.command_seq if chunk is not None
                                  else None if command is None else command.command_seq),
            "chunk_plan_id":None if chunk is None else chunk.first.plan_id,
        }
        self.events.append(event)
        self.pause = None
        result = {**result, "ablation": event}
        self._completed[token] = (session_id, runtime.episode_id, result)
        return result

    def release_owner(self, runtime: AsyncEpisodeRuntime, session_id: str) -> None:
        if self.pause is not None and self.pause["session_id"] == session_id:
            self.finish(runtime, token=self.pause["token"], session_id=session_id, reason="disconnect")

    def expired(self) -> bool:
        return self.pause is not None and time.monotonic() > self.pause["expires_wall"]

    def metrics(self) -> dict[str, Any]:
        return {"policy_captures": self.captures, "paused": self.pause is not None, "events": list(self.events)}
