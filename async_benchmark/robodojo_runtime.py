"""将已构造的 RoboDojo task 环境绑定到 profile 驱动的异步 runtime。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any

from async_benchmark.profile_loader import AsyncProfile
from async_runtime.adapters import (
    ActionAdapter,
    CanonicalJointMapper,
    RenderAdapter,
    SensorAdapter,
    TaskAdapter,
    TaskStatus,
)
from async_runtime.episode import AsyncEpisodeRuntime, EpisodeState
from async_server.recording import RoboDojoVideoRecorder

SeedTransform = Callable[[int | None, int], Any]


@dataclass(frozen=True, slots=True)
class RoboDojoRuntimeBundle:
    runtime: AsyncEpisodeRuntime
    task: TaskAdapter
    sensors: SensorAdapter
    actions: ActionAdapter
    render: RenderAdapter


def build_robodojo_runtime(
    env: Any,
    profile: AsyncProfile,
    *,
    env_idx_list: Sequence[int] | None = None,
    meta_control_factory: Callable[[dict[str, Any]], Any] | None = None,
    seed_transform: SeedTransform | None = None,
    control_chain: str = "joint",
) -> RoboDojoRuntimeBundle:
    """绑定观测、动作、任务结束和结果读取，且不让策略接触 ``env``。"""
    obs_manager = getattr(env, "obs_manager", None)
    if obs_manager is None:
        raise TypeError("RoboDojo environment must provide obs_manager")
    if env.num_envs != 1:
        raise ValueError("AsyncSim canonical commands currently require num_envs=1")
    recorder = RoboDojoVideoRecorder(obs_manager.collect_freq)
    render = RenderAdapter(obs_manager)
    mapper = CanonicalJointMapper(env.robot_manager)
    if control_chain not in {"joint", "native_joint", "native_eef", "manimux_compat_eef", "motor"}:
        raise ValueError("unknown control chain")
    if "proprio.canonical_joint_state" not in profile.streams:
        raise ValueError("ManiMux controller requires proprio.canonical_joint_state in the profile")
    sensors = SensorAdapter(
        obs_manager,
        env_idx_list=env_idx_list,
        render_adapter=render,
        stream_extractors={"proprio.canonical_joint_state": mapper.state_payload},
        on_vision_snapshot=recorder.record,
    )
    if control_chain == "motor":
        from async_runtime.adapters.motor_joint_mapper import MotorJointMapper, physical_motor_control_factory
        mapper = MotorJointMapper(env.robot_manager)
        if "proprio.motor_joint_state" not in profile.streams:
            raise ValueError("physical motor interface requires proprio.motor_joint_state")
        sensors.stream_extractors["proprio.motor_joint_state"] = mapper.state_payload
    runtime = profile.create_runtime({stream: sensors.capture for stream in profile.streams})
    def capture_policy_snapshot(streams, capture_ts):
        from env.camera_manager.capture.render_sync import dispatcher_time, zero_delay_active

        if not zero_delay_active():
            raise RuntimeError("fresh_async requires active zero-delay Kit render settings")
        before = dispatcher_time()
        snapshot = sensors.capture_policy_snapshot(streams, capture_ts)
        after = dispatcher_time()
        if before is None or after is None or before == after:
            raise RuntimeError("fresh_async render fence did not confirm a delivered frame")
        return snapshot

    runtime.set_policy_snapshot_handler(capture_policy_snapshot)
    task = TaskAdapter(env)
    control_hz = float(obs_manager.collect_freq)
    if not math.isfinite(control_hz) or control_hz <= 0:
        raise ValueError("RoboDojo observation/control frequency must be finite and positive")
    control_dt_s = 1.0 / control_hz
    physics_per_control = control_dt_s / runtime.physics_dt
    if not math.isfinite(physics_per_control) or not math.isclose(
        physics_per_control, round(physics_per_control), abs_tol=1e-9,
    ) or physics_per_control < 1:
        raise ValueError("RoboDojo control period must be an integer number of physics ticks")

    def control_step_complete(indices: tuple[int, ...]) -> None:
        status = task.control_step_complete(indices)
        if status.done and all(status.done) and runtime.state in {EpisodeState.RUNNING, EpisodeState.SAFE_HOLD}:
            runtime.mark_done(all(status.success))

    action_class = ActionAdapter
    if control_chain == "native_eef":
        from async_runtime.adapters.native_eef import NativeEEFActionAdapter
        action_class = NativeEEFActionAdapter
    elif control_chain == "native_joint":
        from async_runtime.adapters.native_eef import NativeJointActionAdapter
        action_class = NativeJointActionAdapter
    elif control_chain == "manimux_compat_eef":
        from async_runtime.adapters.compat_eef import CompatibleEEFActionAdapter
        action_class = CompatibleEEFActionAdapter
    actions = action_class(
        env,
        env_idx_list=env_idx_list,
        meta_control_factory=(
            physical_motor_control_factory(
                meta_control_factory or ActionAdapter._load_meta_control_factory()
            )
            if control_chain == "motor"
            else meta_control_factory
        ),
        on_control_step=control_step_complete,
        control_dt_s=control_dt_s,
        canonical_mapper=mapper,
        direct_motor_targets=control_chain == "motor",
    )
    actions.bind(runtime)
    if control_chain == "native_joint":
        sensors.stream_extractors["proprio.canonical_joint_state"] = actions.state_payload
    if control_chain in {"native_eef", "manimux_compat_eef"}:
        if "proprio.canonical_eef_state" not in profile.streams:
            raise ValueError("native EEF requires proprio.canonical_eef_state")
        sensors.stream_extractors["proprio.canonical_eef_state"] = actions.state_payload

    def reset_task() -> None:
        recorder.abort()
        seed = runtime.seed
        if seed_transform is not None:
            seed = seed_transform(seed, task.num_envs)
        task.reset(seed=seed)
        sensors.reset()
        recorder.start(runtime.recording_directory)

    runtime.add_reset_handler(reset_task)
    def result() -> dict[str, Any]:
        status = task.status()
        result = _task_result(status, task.result())
        result["evaluation_dt_s"] = control_dt_s
        result["evaluation_steps"] = sum(status.action_count)
        if control_chain in {"native_joint", "native_eef", "manimux_compat_eef"}:
            result["execution_contract"] = actions.audit()
        if runtime.state in {EpisodeState.SUCCEEDED, EpisodeState.FAILED, EpisodeState.FINISHED}:
            result["videos"] = recorder.finish(all(status.success))
        return result

    runtime.set_result_provider(result)
    runtime.add_close_handler(recorder.abort)
    close = getattr(env, "close", None)
    if callable(close):
        runtime.add_close_handler(close)
    return RoboDojoRuntimeBundle(runtime, task, sensors, actions, render)


def _task_result(status: TaskStatus, aggregate: dict[str, Any]) -> dict[str, Any]:
    details = {
        str(index): {
            "done": status.done[index],
            "success": status.success[index],
            "score": status.scores[index],
            "reward": status.rewards[index],
            "action_count": status.action_count[index],
        }
        for index in range(len(status.done))
    }
    return {
        "success_rate": aggregate["success_rate"],
        "score": aggregate["mean_score"],
        "episode_count": aggregate["completed_envs"],
        "action_count": sum(status.action_count),
        "details": details,
    }
