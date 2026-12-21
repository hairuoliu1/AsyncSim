"""Ordered action chunks, replaceable only between completed native actions."""
from collections.abc import Mapping
from dataclasses import dataclass
import math

from async_runtime.canonical_command import CanonicalCommand
from async_runtime.packet import PacketValidationError

CHUNK_EXECUTION = "native_chunk_boundary_replace_v1"


@dataclass(frozen=True)
class CanonicalActionChunk:
    commands: tuple[CanonicalCommand, ...]
    action_dt_s: float

    def __post_init__(self):
        commands = tuple(self.commands)
        if not 1 <= len(commands) <= 4096 or any(not isinstance(c, CanonicalCommand) for c in commands):
            raise PacketValidationError("chunk must contain 1..4096 canonical commands")
        if (isinstance(self.action_dt_s, bool) or not isinstance(self.action_dt_s, (float, int))
                or not math.isfinite(self.action_dt_s) or self.action_dt_s <= 0):
            raise PacketValidationError("chunk action_dt_s must be finite and positive")
        first = commands[0]
        for index, command in enumerate(commands):
            if (command.command_seq != first.command_seq + index
                    or any(getattr(command, key) != getattr(first, key) for key in (
                        "episode_id", "plan_id", "action_space", "issued_sim_ts",
                        "apply_after_sim_ts", "expires_at_sim_ts"))
                    or {k:len(v) for k,v in command.groups.items()} != {k:len(v) for k,v in first.groups.items()}):
                raise PacketValidationError("chunk commands must share a contract and consecutive sequences")
        object.__setattr__(self, "commands", commands)

    @property
    def first(self):
        return self.commands[0]

    def to_dict(self):
        return {"commands":[c.to_dict() for c in self.commands], "action_dt_s":self.action_dt_s}

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, Mapping) or set(value) != {"commands", "action_dt_s"}:
            raise PacketValidationError("invalid canonical action chunk")
        rows = value["commands"]
        if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= 4096:
            raise PacketValidationError("invalid chunk command count")
        return cls(tuple(CanonicalCommand.from_dict(c) for c in rows), value["action_dt_s"])


class ActionChunkBuffer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.pending = None
        self.active = None
        self.inflight = None
        self.index = 0
        self.last_seq = -1
        self.last_completed_plan_id = None
        self.last_completed_command_seq = None
        self.expired = 0
        self.seen = {}
        self.history = []
        self._records = {}

    def submit(self, chunk, now):
        first = chunk.first
        previous = self.seen.get(first.command_seq)
        if previous is not None:
            return "duplicate" if chunk == previous else "sequence_conflict"
        if first.command_seq <= self.last_seq:
            return "stale"
        if first.expires_at_sim_ts <= now:
            self.expired += len(chunk.commands)
            return "expired"
        if first.issued_sim_ts > now + 1e-12:
            return "future_issued"
        if self.pending is not None:
            record = self._records[self.pending.first.command_seq]
            record.update(status="superseded_pending", superseded_by=first.plan_id,
                          discarded_unstarted=record["action_count"])
        self.pending = chunk
        self.seen[first.command_seq] = chunk
        self.last_seq = chunk.commands[-1].command_seq
        record = {"plan_id":first.plan_id, "first_command_seq":first.command_seq,
                  "action_count":len(chunk.commands), "started":0, "completed":0,
                  "accepted_sim_ts":now, "status":"pending", "discarded_unstarted":0}
        self.history.append(record)
        self._records[first.command_seq] = record
        return "accepted"

    def next_command(self, now):
        if self.inflight is not None:
            raise RuntimeError("previous native action has not completed")
        pending = self.pending
        if pending is not None and pending.first.expires_at_sim_ts <= now:
            self._records[pending.first.command_seq].update(
                status="expired_before_start",
                discarded_unstarted=len(pending.commands),
            )
            self.expired += len(pending.commands)
            self.pending = pending = None
        if pending is not None and pending.first.apply_after_sim_ts <= now:
            if self.active is not None and self.index < len(self.active.commands):
                self._records[self.active.first.command_seq].update(status="superseded",
                    superseded_by=pending.first.plan_id,
                    discarded_unstarted=len(self.active.commands) - self.index)
            self.active = pending
            self.pending = None
            self.index = 0
            self._records[pending.first.command_seq].update(status="executing", started_sim_ts=now)
        if self.active is None or self.index >= len(self.active.commands):
            return None
        command = self.active.commands[self.index]
        self.index += 1
        self.inflight = command
        self._records[self.active.first.command_seq]["started"] += 1
        return command

    def complete_action(self, now):
        if self.inflight is None:
            return
        self.last_completed_command_seq = self.inflight.command_seq
        self.inflight = None
        record = self._records[self.active.first.command_seq]
        record["completed"] += 1
        if self.index == len(self.active.commands):
            record.update(status="completed", completed_sim_ts=now)
            self.last_completed_plan_id = self.active.first.plan_id

    def cancel(self, now):
        for record in self.history:
            if record["status"] in {"pending", "executing"}:
                record.update(status="cancelled", cancelled_sim_ts=now)
        self.pending = self.active = self.inflight = None
        self.index = 0

    def status(self):
        return {"mode":CHUNK_EXECUTION,
                "busy":self.pending is not None or self.inflight is not None
                    or (self.active is not None and self.index < len(self.active.commands)),
                "active_plan_id":None if self.active is None else self.active.first.plan_id,
                "pending_plan_id":None if self.pending is None else self.pending.first.plan_id,
                "executing_command_seq":None if self.inflight is None else self.inflight.command_seq,
                "next_action_index":self.index,
                "last_completed_plan_id":self.last_completed_plan_id,
                "last_completed_command_seq":self.last_completed_command_seq}
