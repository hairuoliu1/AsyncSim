"""Single-target canonical joint commands exchanged with ManiMux."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

from async_runtime.packet import PacketValidationError


@dataclass(frozen=True, slots=True)
class CanonicalCommand:
    episode_id: str
    command_seq: int
    issued_sim_ts: float
    apply_after_sim_ts: float
    expires_at_sim_ts: float
    plan_id: str
    action_space: str
    groups: Mapping[str, tuple[float, ...]]

    def __post_init__(self) -> None:
        if not isinstance(self.episode_id, str) or not self.episode_id.strip():
            raise PacketValidationError("episode_id must be a non-empty string")
        if isinstance(self.command_seq, bool) or not isinstance(self.command_seq, int) or self.command_seq < 0:
            raise PacketValidationError("command_seq must be a non-negative integer")
        if not isinstance(self.plan_id, str) or not self.plan_id.strip():
            raise PacketValidationError("plan_id must be a non-empty string")
        if self.action_space not in {"joint_position", "eef_pose"}:
            raise PacketValidationError("invalid_action_space: expected joint_position or eef_pose")
        times = (self.issued_sim_ts, self.apply_after_sim_ts, self.expires_at_sim_ts)
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0 for t in times):
            raise PacketValidationError("command timestamps must be finite non-negative numbers")
        if not times[0] <= times[1] < times[2]:
            raise PacketValidationError("issued_sim_ts <= apply_after_sim_ts < expires_at_sim_ts required")
        if not isinstance(self.groups, Mapping) or not self.groups:
            raise PacketValidationError("groups must be a non-empty mapping")
        groups: dict[str, tuple[float, ...]] = {}
        for name, values in self.groups.items():
            if not isinstance(name, str) or not name.strip():
                raise PacketValidationError("group names must be non-empty strings")
            if isinstance(values, (str, bytes, Mapping)):
                raise PacketValidationError(f"group {name!r} must be a vector")
            try:
                vector = tuple(values)
            except TypeError as exc:
                raise PacketValidationError(f"group {name!r} must be a vector") from exc
            if not vector or any(
                isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v)
                for v in vector
            ):
                raise PacketValidationError(f"group {name!r} must contain finite numeric values")
            groups[name] = tuple(float(v) for v in vector)
            if self.action_space == "eef_pose":
                if len(vector) != 8:
                    raise PacketValidationError("eef_pose requires xyz, quaternion wxyz and scalar gripper")
                norm = math.sqrt(sum(v * v for v in vector[3:7]))
                if not math.isclose(norm, 1.0, abs_tol=1e-3):
                    raise PacketValidationError("eef_pose requires a unit quaternion")
        object.__setattr__(self, "groups", groups)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CanonicalCommand:
        if not isinstance(value, Mapping):
            raise PacketValidationError("command must be a mapping")
        try:
            return cls(**value)
        except TypeError as exc:
            raise PacketValidationError(str(exc)) from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "command_seq": self.command_seq,
            "issued_sim_ts": self.issued_sim_ts,
            "apply_after_sim_ts": self.apply_after_sim_ts,
            "expires_at_sim_ts": self.expires_at_sim_ts,
            "plan_id": self.plan_id,
            "action_space": self.action_space,
            "groups": {name: list(values) for name, values in self.groups.items()},
        }


class CommandBuffer:
    """One canonical target per tick; never interpolate or compose policy plans."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.pending: list[CanonicalCommand] = []
        self.held: CanonicalCommand | None = None
        self.seen: dict[int, CanonicalCommand] = {}
        self.last_seq = -1
        self.applied_seq: int | None = None
        self.expired = 0

    def submit(self, command: CanonicalCommand, now: float) -> str:
        previous = self.seen.get(command.command_seq)
        if previous is not None:
            return "duplicate" if previous == command else "sequence_conflict"
        if command.command_seq < self.last_seq:
            return "stale"
        if command.expires_at_sim_ts <= now:
            self.expired += 1
            return "expired"
        if command.issued_sim_ts > now + 1e-12:
            return "future_issued"
        self.seen[command.command_seq] = command
        self.last_seq = command.command_seq
        self.pending = [item for item in self.pending if item.command_seq > command.command_seq]
        self.pending.append(command)
        return "accepted"

    def tick(self, now: float) -> tuple[CanonicalCommand | None, bool]:
        retained = [item for item in self.pending if item.expires_at_sim_ts > now]
        self.expired += len(self.pending) - len(retained)
        self.pending = retained
        expired_hold = self.held is not None and self.held.expires_at_sim_ts <= now
        if expired_hold:
            self.expired += 1
            self.held = None
        ready = [item for item in self.pending if item.apply_after_sim_ts <= now]
        if ready:
            command = max(ready, key=lambda item: item.command_seq)
            self.pending = [item for item in self.pending if item.command_seq > command.command_seq]
            self.held = command
            self.applied_seq = command.command_seq
            return command, expired_hold
        return self.held, expired_hold
