"""Run a benchmark episode through ManiMux's independent AsyncSimRuntime."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from async_benchmark.profile_loader import AsyncProfile
from async_benchmark.result_schema import profile_runtime_sha256, profile_sha256
from async_benchmark.runner import BenchmarkRequest, EpisodeOutcome


class AsyncSimRuntimeBenchmarkExecutor:
    uses_manimux = True

    def __init__(
        self, experiment: str | Path, *, endpoint: str | None = None,
        policy_url: str | None = None, local: str | Path | None = None,
        timeout_s: float = 3600.0,
        request_timeout_s: float = 900.0, max_actions: int = 10_000,
        runtime_factory: Callable[..., Any] | None = None,
        ablation_mode: str = "stream_async",
    ) -> None:
        from manimux.cli import load_config
        from manimux.runtime.asyncsim import AsyncSimRuntime

        self.experiment = Path(experiment).expanduser().resolve()
        self.config = load_config(self.experiment, local=local)
        if ablation_mode not in {"stream_async", "fresh_async", "stream_paused", "fresh_paused"}:
            raise ValueError("unknown ablation mode")
        self.config["run"]["ablation_mode"] = ablation_mode
        if self.config["robot"]["type"] != "asyncsim":
            raise ValueError("benchmark experiment must select robot.type=asyncsim")
        if self.config["policy"]["worker"] == "xpolicylab_ws" and not self.config["policy"]["expected_backend"]:
            raise ValueError("XPolicyLab benchmark requires a pinned expected_backend identity")
        if timeout_s <= 0 or request_timeout_s <= 0 or max_actions <= 0:
            raise ValueError("benchmark timeouts and action limit must be positive")
        if endpoint is not None:
            self.config["robot"]["options"]["endpoint"] = endpoint
        if policy_url is not None:
            self.config["policy"]["options"]["server"] = policy_url
        self.timeout_s = timeout_s
        self.request_timeout_s = request_timeout_s
        self.max_actions = max_actions
        self._custom_runtime_factory = runtime_factory is not None
        if runtime_factory is None and self.config["robot"]["options"].get("motor_control_config"):
            from manimux.runtime.compat_motor import CompatibleMotorRuntime
            runtime_factory = CompatibleMotorRuntime
        self.runtime_factory = runtime_factory or AsyncSimRuntime

    def validate_profile(self, task: str, streams: Mapping[str, object]) -> None:
        if task != self.config["run"]["task"]:
            raise ValueError("benchmark task does not match ManiMux experiment run.task")
        options = self.config["robot"]["options"]
        required = {options.get("state_stream", "proprio.joint_state")}
        required.update(self.config["run"].get("observation_streams", []))
        for sensor in self.config["sensors"]:
            required.update(sensor["options"]["streams"].values())
        instruction_stream = self.config["run"].get("instruction_stream")
        if instruction_stream:
            required.add(instruction_stream)
        missing = required - set(streams)
        if missing:
            raise ValueError(f"profile lacks ManiMux observation streams: {sorted(missing)}")

    @staticmethod
    def verify_server_profile(health: Mapping[str, Any], *, task: str, profile: AsyncProfile) -> None:
        """当服务端通过 health 声明 profile 摘要时，校验其与当前评测配置一致。"""
        server_profile = health.get("profile")
        if server_profile is None:
            return
        if not isinstance(server_profile, Mapping):
            raise ValueError("AsyncSim server health.profile must be a mapping")
        server_task = server_profile.get("task")
        if server_task is not None and server_task != task:
            raise ValueError(
                f"AsyncSim server task {server_task!r} does not match benchmark task {task!r}"
            )
        server_runtime_sha = server_profile.get("runtime_sha256")
        server_sha = server_profile.get("sha256")
        if server_runtime_sha is not None:
            expected_runtime_sha = profile_runtime_sha256(profile)
            if server_runtime_sha != expected_runtime_sha:
                raise ValueError(
                    "AsyncSim server profile runtime mismatch: "
                    f"server={server_profile.get('name')!r} ({server_runtime_sha[:12]}), "
                    f"client={profile.name!r} ({expected_runtime_sha[:12]})"
                )
        elif server_sha is not None:
            expected_sha = profile_sha256(profile)
            if server_sha != expected_sha:
                raise ValueError(
                    "AsyncSim server profile mismatch: "
                    f"server={server_profile.get('name')!r} ({server_sha[:12]}), "
                    f"client={profile.name!r} ({expected_sha[:12]})"
                )

    async def run(self, request: BenchmarkRequest) -> EpisodeOutcome:
        if request.condition.kind != "async" or request.condition.profile is None:
            raise ValueError("AsyncSimRuntime benchmark requires an async profile")
        self.validate_profile(request.task, request.condition.profile.streams)
        config = deepcopy(self.config)
        from manimux.embodiments.asyncsim import AsyncSimClient

        client = AsyncSimClient(config["robot"]["options"]["endpoint"], timeout_s=self.request_timeout_s)
        runtime = self.runtime_factory(config, client=client)

        def _execute() -> dict[str, Any]:
            if not self._custom_runtime_factory:
                client.connect()
                try:
                    self.verify_server_profile(
                        client.health(),
                        task=request.task,
                        profile=request.condition.profile,
                    )
                except BaseException:
                    client.close()
                    raise
            return runtime.run_policy(
                seed=request.seed,
                recording_directory=request.output_directory,
                max_steps=min(
                    config["run"].get("max_command_submissions", config["run"]["max_control_steps"]),
                    self.max_actions,
                ),
                timeout_s=self.timeout_s,
            )

        run = await asyncio.to_thread(_execute)
        raw = run["asyncsim_result"]
        if raw["state"] not in {"succeeded", "failed", "finished"}:
            raise RuntimeError(f"AsyncSim episode did not terminate: {raw['state']}")
        result = raw["result"]
        if not isinstance(result, Mapping):
            raise ValueError("AsyncSim result is not a mapping")
        audit = dict(run["audit"])
        if "execution_contract" in result:
            audit["execution_contract"] = dict(result["execution_contract"])
            if "physics_during_inference" in audit["execution_contract"]:
                audit["execution_contract"]["physics_during_inference"] = config["run"]["ablation_mode"] not in {
                    "stream_paused", "fresh_paused",
                }
        audit["ablation"] = run["asyncsim_metrics"].get("ablation", {})
        audit["idle_pause"] = run["asyncsim_metrics"].get("idle_pause", {})
        audit["episode_lifecycle"] = run["asyncsim_metrics"].get("episode_lifecycle", {})
        audit["manimux"] = {
            "session_id": run["session_id"], "episode_id": run["episode_id"],
            "backend_metadata": run["backend_metadata"],
            "accepted_plans": run["accepted_plans"], "rejected_plans": run["rejected_plans"],
            "rejection_reasons": run["rejection_reasons"],
        }
        request.output_directory.joinpath("_manimux_config.json").write_text(
            json.dumps(config, default=str, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        sim_ts = float(raw["sim_ts"])
        return EpisodeOutcome(
            episode_id=str(raw["episode_id"]),
            success_rate=float(result["success_rate"]), score=float(result["score"]),
            episode_time_s=sim_ts, action_count=int(result.get("action_count", 0)),
            policy_inference_time_s=run["inference_time_s"],
            sim_real_time_factor=sim_ts / max(run["wall_elapsed_s"], 1e-12),
            episode_count=int(result.get("episode_count", 1)),
            termination_reason=str(raw["state"]),
            extra={"details": result.get("details", {}), "manimux_session_id": run["session_id"],
                   "ablation_mode": config["run"]["ablation_mode"],
                   **{key: result[key] for key in ("evaluation_dt_s", "evaluation_steps") if key in result}},
            runtime_metrics=run["asyncsim_metrics"], audit=audit, packets=run["packets"],
        )
