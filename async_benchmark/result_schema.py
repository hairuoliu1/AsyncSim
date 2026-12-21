"""Benchmark 结果 schema、异步指标归一化和产物写入。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import hashlib
import json
import math
from pathlib import Path
import tempfile
from typing import Any

import yaml

from async_benchmark.profile_loader import AsyncProfile
from async_runtime.packet import StreamPacket

SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class BenchmarkManifest:
    run_id: str
    task: str
    seed: int
    condition: str
    policy: str
    checkpoint: str
    profile_name: str
    profile_sha256: str
    git_commit: str | None = None
    created_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("run_id", "task", "condition", "policy", "checkpoint", "profile_name"):
            _non_empty(getattr(self, name), name)
        _non_negative_int(self.seed, "seed")
        if len(self.profile_sha256) != 64 or any(char not in "0123456789abcdef" for char in self.profile_sha256):
            raise ValueError("profile_sha256 must be a lowercase SHA-256 digest")
        if self.git_commit is not None:
            _non_empty(self.git_commit, "git_commit")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported manifest schema_version {self.schema_version}")

    def to_dict(self) -> dict[str, Any]:
        return _json_value(asdict(self))


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    episode_id: str
    success_rate: float
    score: float
    episode_time_s: float
    action_count: int
    policy_inference_time_s: float
    sim_real_time_factor: float
    episode_count: int = 1
    termination_reason: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _non_empty(self.episode_id, "episode_id")
        success_rate = _finite(self.success_rate, "success_rate")
        if not 0.0 <= success_rate <= 1.0:
            raise ValueError("success_rate must be between 0 and 1")
        _finite(self.score, "score")
        _non_negative(self.episode_time_s, "episode_time_s")
        _non_negative_int(self.action_count, "action_count")
        _non_negative(self.policy_inference_time_s, "policy_inference_time_s")
        _non_negative(self.sim_real_time_factor, "sim_real_time_factor")
        _non_negative_int(self.episode_count, "episode_count")
        if self.episode_count == 0:
            raise ValueError("episode_count must be a positive integer")
        if not isinstance(self.termination_reason, str):
            raise TypeError("termination_reason must be a string")
        if not isinstance(self.extra, Mapping):
            raise TypeError("extra must be a mapping")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported result schema_version {self.schema_version}")

    def to_dict(self) -> dict[str, Any]:
        return _json_value(asdict(self))

    @classmethod
    def from_robodojo(
        cls,
        evaluation_id: str,
        result: Mapping[str, Any],
        *,
        episode_time_s: float = 0.0,
        action_count: int = 0,
        policy_inference_time_s: float = 0.0,
        sim_real_time_factor: float = 0.0,
    ) -> EpisodeResult:
        """将 RoboDojo 原始 ``_result.json`` 转成统一结果 schema。"""
        if not isinstance(result, Mapping):
            raise TypeError("RoboDojo result must be a mapping")
        values = dict(result)
        details = values.pop("details", {})
        episode_count = values.pop("eval_time", None)
        if episode_count is None and isinstance(details, Mapping):
            episode_count = len(details)
        if isinstance(episode_count, bool) or not isinstance(episode_count, int) or episode_count <= 0:
            raise ValueError("RoboDojo eval_time must be a positive integer")
        return cls(
            episode_id=evaluation_id,
            success_rate=values.pop("success_rate"),
            score=values.pop("score"),
            episode_time_s=episode_time_s,
            action_count=action_count,
            policy_inference_time_s=policy_inference_time_s,
            sim_real_time_factor=sim_real_time_factor,
            episode_count=episode_count,
            extra={"details": details, "robodojo": values},
        )


@dataclass(frozen=True, slots=True)
class BenchmarkArtifacts:
    manifest: BenchmarkManifest
    result: EpisodeResult
    async_metrics: Mapping[str, Any]
    profile: AsyncProfile | Mapping[str, Any]
    audit: Mapping[str, Any] | None = None
    packets: Sequence[StreamPacket | Mapping[str, Any]] = ()

    def write(self, directory: str | Path) -> Path:
        """原子写入单次 run 的必需产物和可选回放索引。"""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        _write_json(target / "_manifest.json", self.manifest.to_dict())
        _write_json(target / "_result.json", self.result.to_dict())
        _write_json(target / "_async_metrics.json", self.async_metrics)
        profile_data = self.profile.to_dict() if isinstance(self.profile, AsyncProfile) else dict(self.profile)
        _write_yaml(target / "_profile.yml", profile_data)
        if self.audit is not None:
            _write_json(target / "_audit.json", dict(self.audit))
        if self.packets:
            _write_packet_index(target / "packets" / "index.jsonl", self.packets)
        return target


def profile_sha256(profile: AsyncProfile | Mapping[str, Any]) -> str:
    data = profile.to_dict() if isinstance(profile, AsyncProfile) else dict(profile)
    encoded = json.dumps(_json_value(data), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def profile_runtime_sha256(profile: AsyncProfile | Mapping[str, Any]) -> str:
    """计算决定服务端运行时行为（时钟、命令时延、异步流配置）的规范摘要。"""
    data = profile.to_dict() if isinstance(profile, AsyncProfile) else dict(profile)
    runtime_fields = {
        key: data[key]
        for key in ("schema_version", "clock", "commands", "streams")
        if key in data
    }
    encoded = json.dumps(_json_value(runtime_fields), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_async_metrics(
    runtime_metrics: Mapping[str, Any] | None,
    audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """将 runtime、buffer 和 ManiMux 选帧指标合并为稳定 schema。"""
    raw = {} if runtime_metrics is None else dict(runtime_metrics)
    runtime = _optional_mapping(raw.get("runtime"))
    runtime_streams = _optional_mapping(runtime.get("streams"))
    buffers = _optional_mapping(raw.get("streams"))
    audit_data = _audit_dict(audit)
    selected: dict[str, list[Mapping[str, Any]]] = {}
    for snapshot in audit_data.get("snapshots", []):
        if not isinstance(snapshot, Mapping):
            continue
        for selection in snapshot.get("selections", []):
            if not isinstance(selection, Mapping):
                continue
            stream = selection.get("stream")
            if isinstance(stream, str):
                selected.setdefault(stream, []).append(selection)

    stream_names = sorted(set(runtime_streams) | set(buffers) | set(selected))
    streams = {}
    for name in stream_names:
        counters = _optional_mapping(runtime_streams.get(name))
        buffer = _optional_mapping(buffers.get(name))
        selections = selected.get(name, [])
        ages = [float(item["age_s"]) for item in selections if _is_finite_number(item.get("age_s"))]
        sources = Counter(str(item.get("source", "unknown")) for item in selections)
        produced = _counter(counters.get("produced"))
        dropped = _counter(counters.get("dropped"))
        buffer_overflow_dropped = _counter(buffer.get("dropped_old")) + _counter(buffer.get("dropped_new"))
        injected_dropped = _counter(counters.get("injected_dropped"))
        if "injected_dropped" not in counters:
            injected_dropped = max(0, dropped - buffer_overflow_dropped)
        overflow_dropped = _counter(counters.get("overflow_dropped"))
        if "overflow_dropped" not in counters:
            overflow_dropped = buffer_overflow_dropped
        runtime_fallbacks = _counter(counters.get("fallbacks"))
        selection_fallbacks = sum(count for source, count in sources.items() if source != "fresh")
        streams[name] = {
            "produced": produced,
            "dropped": dropped,
            "injected_dropped": injected_dropped,
            "drop_rate": injected_dropped / produced if produced else 0.0,
            "overflow_dropped": overflow_dropped,
            "total_discard_rate": dropped / produced if produced else 0.0,
            "reads": _counter(counters.get("reads")),
            "misses": _counter(counters.get("misses")),
            "fallbacks": selection_fallbacks if selections else runtime_fallbacks,
            "runtime_fallbacks": runtime_fallbacks,
            "selection_fallbacks": selection_fallbacks,
            "runtime_age_s": _json_value(counters.get("age_s", _distribution([]))),
            "selection_age_s": _distribution(ages),
            "selection_sources": dict(sorted(sources.items())),
            "buffer": _json_value(buffer),
        }

    runtime_commands = _optional_mapping(runtime.get("commands"))
    command_acks = [item for item in audit_data.get("actions", []) if isinstance(item, Mapping)]
    metrics = {
        "schema_version": SCHEMA_VERSION,
        "episode_id": raw.get("episode_id") or audit_data.get("episode_id"),
        "state": raw.get("state"),
        "sim_ts": raw.get("sim_ts"),
        "ticks": _counter(runtime.get("ticks")),
        "streams": streams,
        "commands": {
            "submitted": _counter(runtime_commands.get("submitted")),
            "applied": _counter(runtime_commands.get("applied")),
            "expired": _counter(runtime_commands.get("expired")),
            "latency_s": _json_value(runtime_commands.get("latency_s", _distribution([]))),
            "audit_submissions": len(command_acks),
            "audit_rejected": sum(not bool(item.get("accepted")) for item in command_acks),
        },
    }
    if isinstance(raw.get("commands"), Mapping):
        metrics["commands"].update(_json_value(raw["commands"]))
    return metrics


def load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _audit_dict(audit: Mapping[str, Any] | None) -> dict[str, Any]:
    if audit is None:
        return {}
    if not isinstance(audit, Mapping):
        raise TypeError("audit must be a mapping or None")
    return dict(audit)


def _write_json(path: Path, value: Any) -> None:
    _atomic_write(path, json.dumps(_json_value(value), ensure_ascii=False, indent=2) + "\n")


def _write_yaml(path: Path, value: Mapping[str, Any]) -> None:
    content = yaml.safe_dump(_json_value(value), sort_keys=False, allow_unicode=True)
    _atomic_write(path, content)


def _write_packet_index(path: Path, packets: Sequence[StreamPacket | Mapping[str, Any]]) -> None:
    lines = []
    for raw in packets:
        packet = raw if isinstance(raw, StreamPacket) else StreamPacket.from_dict(raw)
        data = packet.to_dict()
        data["payload"] = None
        lines.append(json.dumps(_json_value(data), ensure_ascii=False, separators=(",", ":")))
    _atomic_write(path, "\n".join(lines) + "\n")


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
        handle.flush()
    temporary.replace(path)


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_value(value.tolist())
    if hasattr(value, "item"):
        return _json_value(value.item())
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"value of type {type(value).__name__} is not JSON serializable")


def _distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": sum(ordered) / len(ordered),
        "p50": _percentile(ordered, 0.50),
        "p95": _percentile(ordered, 0.95),
        "max": ordered[-1],
    }


def _percentile(values: Sequence[float], quantile: float) -> float:
    return values[min(len(values) - 1, max(0, math.ceil(quantile * len(values)) - 1))]


def _optional_mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _counter(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _non_empty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _non_negative(value: Any, name: str) -> float:
    result = _finite(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value
