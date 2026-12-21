"""RoboDojo/Isaac 环境配置与无内置策略客户端的异步环境入口。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
from typing import Any

from async_server.errors import UnstableLayoutError


def _reuse_tiled_capture_on_soft_reset(capture: Any) -> None:
    """Keep official tiled products for unchanged cameras; restart after a hard reset."""
    if not hasattr(capture, "tiled_render_products"):
        return
    original_reset = capture.reset
    signature = None

    def camera_signature() -> tuple[Any, ...]:
        return (id(capture.sim), tuple(
            tuple((id(camera), camera.prim_path, tuple(camera._resolution)) for camera in row)
            for row in capture.camera_manager.cameras
        ))

    def reset() -> None:
        nonlocal signature
        current = camera_signature()
        if signature is None:
            if capture.tiled_render_products:
                raise RuntimeError("CaptureRestartRequired: unexpected preexisting tiled products")
            original_reset()
            signature = current
        elif current != signature:
            raise RuntimeError("CaptureRestartRequired: camera/backend changed; restart simulator")
        count = len(capture.camera_manager.cameras[0])
        if len(capture.tiled_render_products) != count or len(capture.tiled_cameras) != count:
            raise RuntimeError("CaptureRestartRequired: tiled camera resource count changed")
        print(json.dumps({"event": "capture_soft_reset", "render_products": count}), flush=True)

    capture.reset = reset


def build_robodojo_config(
    task_name: str,
    *,
    env_cfg_type: str = "arx_x5",
    num_envs: int = 1,
    device_id: int = 0,
    eval_seed: int = 0,
) -> Any:
    """按 RoboDojo 原始 eval 入口的顺序组装环境配置。"""
    task_name = _name(task_name, "task_name")
    env_cfg_type = _name(env_cfg_type, "env_cfg_type")
    num_envs = _positive_int(num_envs, "num_envs")
    device_id = _non_negative_int(device_id, "device_id")
    eval_seed = _non_negative_int(eval_seed, "eval_seed")

    from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
    from omegaconf import OmegaConf
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization, resolve_random_task_num_envs

    task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
    benchmark_path = os.path.join(ROOT_DIR, "task", BENCHMARK)
    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, env_cfg_type + ".yml"))
    eval_cfg.update(
        {
            "task_name": task_name,
            "num_envs": num_envs,
            "device_id": device_id,
            "eval_batch": num_envs > 1,
            "policy_name": "asyncsim",
            "additional_info": "async",
            "seed": eval_seed,
            "physx_monitor_enabled": False,
        }
    )
    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
            "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", eval_cfg["config"]["scene"] + ".yml")),
            "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", eval_cfg["config"]["camera"] + ".yml")),
            "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", eval_cfg["config"]["robot"] + ".yml")),
            "task_env": load_yaml(task_registry.task_config_path(os.path.join(benchmark_path, "config"), task_name)),
            "eval_cfg": eval_cfg,
        }
    )
    num_envs = resolve_random_task_num_envs(task_name, num_envs, env_cfg.sim)
    eval_cfg["num_envs"] = num_envs
    OmegaConf.update(env_cfg, "sim.scene.num_envs", num_envs, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", num_envs, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, eval_num = process_config(env_cfg, task_name=task_name)
    OmegaConf.update(env_cfg, "eval_cfg.eval_num", eval_num, force_add=True)
    OmegaConf.update(
        env_cfg,
        "camera.default_frequency",
        eval_cfg["observation"].get("collect_freq", 0),
        force_add=True,
    )
    env_cfg.sim.seed = [0 for _ in range(num_envs)]
    return env_cfg


def create_async_robodojo_env(
    config: Any, app: Any, *, native_policy_port: int | None = None, **kwargs: Any,
) -> Any:
    """构造复用 RoboDojo task/reward/scene、但不连接策略 server 的环境。"""
    from env.global_configs import BENCHMARK
    from env.observation_manager.obs_manager import ObsManager
    from env.seed_manager.seed_manager import SeedManager
    from utils.cluttered_generator import UnStableError
    from utils.pipeline_utils import get_robot_action_dim_info

    task_name = config.eval_cfg.get("task_name")
    if not isinstance(task_name, str) or not task_name:
        raise ValueError("Task name must be specified in eval_cfg")
    task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
    task_name, task_class = task_registry.load_task_class(task_name)
    config.eval_cfg["task_name"] = task_name

    class AsyncRoboDojoEnv(task_class):
        def __init__(self, env_config: Any, simulation_app: Any, **env_kwargs: Any):
            super().__init__(env_config, simulation_app, **env_kwargs)
            self.eval_cfg = env_config.eval_cfg
            self.eval_seed = _non_negative_int(self.eval_cfg.get("seed", 0), "eval_seed")
            self.task_name = str(self.eval_cfg["task_name"])
            _reuse_tiled_capture_on_soft_reset(self.capture_manager)
            self.obs_config = deepcopy(self.eval_cfg.get("observation", {}))
            self.description_cfg = self.eval_cfg.get("description", {})
            self.obs_manager = ObsManager(
                obs_config=self.obs_config,
                num_envs=self.num_envs,
                dt=self.dt,
                task_name=self.task_name,
                description_cfg=self.description_cfg,
                seeds_per_env=self.env_seed_list,
            )
            self.scene_manager.layout_manager.replay = True
            self.seed_manager = SeedManager(self.eval_cfg)
            self.seed_manager.init_eval()
            self.robot_action_dim_info = get_robot_action_dim_info(env_cfg=self.eval_cfg)
            self.current_layout_seeds = [0] * self.num_envs
            self.success = [True] * self.num_envs
            self.end_flag = [False] * self.num_envs
            self.take_action_cnt = [0] * self.num_envs

        def _post_setup_scene(self, sim: Any) -> None:
            super()._post_setup_scene(sim)
            self.obs_manager.initialize(self)

        def reset(self, seed: Any = None, options: dict[str, Any] | None = None) -> None:
            layout_seeds = _layout_seeds(seed, self.num_envs)
            self.current_layout_seeds = layout_seeds
            self.success = [True] * self.num_envs
            self.end_flag = [False] * self.num_envs
            self.take_action_cnt = [0] * self.num_envs
            for env_idx, layout_seed in enumerate(layout_seeds):
                layout = self.seed_manager.get_seed_scene_info(layout_seed)
                self.scene_manager.layout_manager.set_saved_layout(env_idx, layout)
            super().reset(seed=layout_seeds, options=options)
            self.obs_manager.reset()
            try:
                self._setup_saved_scene()
            except UnStableError as exc:
                raise UnstableLayoutError(str(exc)) from exc
            self.robot_manager.set_origin_endpose()
            self.robot_manager.set_robot_init_state()

        def _setup_saved_scene(self) -> None:
            indices = list(range(self.num_envs))
            self.scene_manager.apply_saved_poses(env_idx_list=indices)
            invalid = [index for index in indices if not bool(self.scene_manager.layout_manager.layout_valid[index])]
            for index in invalid:
                self.success[index] = False
                self.end_flag[index] = True
            success, unstable_envs = self.scene_manager.layout_manager.check_layout_stability(self)
            unstable = sorted(set(int(index) for index in unstable_envs if int(index) < self.num_envs))
            if not success or unstable or invalid:
                raise UnStableError(f"saved scene is unstable; unstable_envs={unstable}, invalid_layout_envs={invalid}")
            for _ in range(10):
                self.render()
            for step_index in range(200):
                self.sim_step()
                if step_index % 5 == 0:
                    self.obs_manager.render_for_capture()
                    self.obs_manager.get_obs()

        def convert_policy_action(self, action: Mapping[str, Any], env_idx: int) -> list[dict[str, Any]]:
            """复用同步 EvalEnv 的动作校验、IK、夹爪映射和控制插值语义。"""
            env_idx = _env_index(env_idx, self.num_envs)
            self._validate_policy_action(action)
            action_type = self._policy_action_type(action)
            control_info: dict[str, Any] = {}
            for robot in self.robot_manager.robot_list:
                if robot.type != "target":
                    continue
                arm_key = self.robot_manager.process_name(robot.arm_name)
                if action_type == "joint":
                    control_info[arm_key] = {"position": action[arm_key]}
                else:
                    ee_key = f"{robot.arm_name.split('_')[0]}_ee_pose"
                    ik_result = self.robot_manager.solve_ik(
                        target_pose=action[ee_key],
                        env_idx=env_idx,
                        robot=robot,
                    )
                    if ik_result["status"] == "Success":
                        control_info[arm_key] = {"position": ik_result["joint_value"]}
                gripper_key = self.robot_manager.process_name(robot.gripper_name)
                if robot.ee_type == "gripper":
                    control_info[gripper_key] = {"position": self._gripper_position(robot, action[gripper_key])}
                elif robot.ee_type == "hand":
                    control_info[gripper_key] = {"position": action[gripper_key]}
            return self._interpolate_control(control_info, env_idx)

        def _policy_action_type(self, action: Mapping[str, Any]) -> str:
            found = []
            for robot in self.robot_manager.robot_list:
                if robot.type != "target":
                    continue
                joint_key = self.robot_manager.process_name(robot.arm_name)
                ee_key = f"{robot.arm_name.split('_')[0]}_ee_pose"
                if joint_key in action and "joint" not in found:
                    found.append("joint")
                if ee_key in action and "ee" not in found:
                    found.append("ee")
            if len(found) != 1:
                raise ValueError(f"expected exactly one action type, found {found} in keys {list(action)}")
            return found[0]

        def _validate_policy_action(self, action: Mapping[str, Any]) -> None:
            import numpy as np

            if not isinstance(action, Mapping) or not action:
                raise TypeError("policy action must be a non-empty mapping")
            arm_dims = deepcopy(self.robot_action_dim_info["arm_dim"])
            ee_dims = deepcopy(self.robot_action_dim_info["ee_dim"])
            if len(arm_dims) != len(ee_dims):
                raise ValueError("robot action dimension metadata is inconsistent")
            if len(arm_dims) == 1:
                expected = {
                    "arm_joint_state": arm_dims[0],
                    "ee_joint_state": ee_dims[0],
                    "ee_pose": 7,
                    "tcp_pose": 7,
                    "delta_ee_pose": 7,
                }
                forbidden_prefixes = ("left_", "right_")
            elif len(arm_dims) == 2:
                expected = {
                    "left_arm_joint_state": arm_dims[0],
                    "left_ee_joint_state": ee_dims[0],
                    "left_ee_pose": 7,
                    "left_tcp_pose": 7,
                    "left_delta_ee_pose": 7,
                    "right_arm_joint_state": arm_dims[1],
                    "right_ee_joint_state": ee_dims[1],
                    "right_ee_pose": 7,
                    "right_tcp_pose": 7,
                    "right_delta_ee_pose": 7,
                }
                forbidden_prefixes = ()
            else:
                raise NotImplementedError(f"unsupported arm count {len(arm_dims)}")
            if forbidden_prefixes and any(key.startswith(forbidden_prefixes) for key in action):
                raise ValueError("single-arm action must not contain left_/right_ keys")
            unknown = [key for key in action if key not in expected]
            if unknown:
                raise ValueError(f"unexpected action keys: {unknown}")
            for key, value in action.items():
                array = np.asarray(value)
                if array.ndim != 1 or array.shape[0] != expected[key]:
                    raise ValueError(f"action {key!r} must have shape ({expected[key]},), got {array.shape}")

        @staticmethod
        def _gripper_position(robot: Any, value: Any) -> list[Any]:
            import numpy as np

            scalar = np.clip(deepcopy(value[0]), 0, 1)
            low, high = robot.gripper_scale
            if robot.gripper_move["sign"] == 1:
                position = scalar * (high - low) + low
            else:
                position = (1 - scalar) * (high - low) + low
            return [position, position * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2]]

        def _interpolate_control(self, control_info: Mapping[str, Any], env_idx: int) -> list[dict[str, Any]]:
            import numpy as np

            interpolation_steps = int(self.obs_manager.collect_interval)
            if interpolation_steps <= 0:
                return [deepcopy(dict(control_info))]
            sequence = [deepcopy(dict(control_info)) for _ in range(interpolation_steps)]
            for robot in self.robot_manager.robot_list:
                if robot.type != "target" and hasattr(self, "support_arm_action"):
                    for step in sequence:
                        if not self.support_arm_action[env_idx]:
                            break
                        step.update(self.support_arm_action[env_idx].pop(0))
                arm_key = self.robot_manager.process_name(robot.arm_name)
                if arm_key in control_info:
                    current = self.robot_manager.get_joint(robot, env_idx_list=[env_idx])[env_idx]
                    if current is not None:
                        _interpolate_position(sequence, arm_key, current, control_info[arm_key]["position"])
                gripper_key = self.robot_manager.process_name(robot.gripper_name)
                if gripper_key in control_info and robot.ee_type == "gripper":
                    current = self.robot_manager.get_end_effector_real_val(robot, env_idx_list=[env_idx])[env_idx][0]
                    if current is not None:
                        target = float(control_info[gripper_key]["position"][0])
                        low, high = robot.gripper_scale
                        count = int(np.floor(interpolation_steps * 0.8))
                        for index in range(count):
                            alpha = (index + 1) / (count + 1)
                            position = np.clip((1 - alpha) * current + alpha * target, low, high)
                            sequence[index][gripper_key]["position"] = [
                                position,
                                position * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                            ]
                        position = np.clip(target, low, high)
                        for index in range(count, interpolation_steps):
                            sequence[index][gripper_key]["position"] = [
                                position,
                                position * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                            ]
            return sequence

        def close(self) -> None:
            self.obs_manager.reset()
            super().close()

    if native_policy_port is None:
        return AsyncRoboDojoEnv(config, app, **kwargs)

    from types import MethodType

    from omegaconf import OmegaConf
    from src.eval_client.eval_env import create_eval_env

    # Instantiate the real native class through its public factory. Its client
    # performs a real handshake, then closes; ManiMux owns policy inference.
    OmegaConf.update(config, "deploy_cfg", {
        "host": "127.0.0.1", "port": native_policy_port, "policy_name": "asyncsim",
    }, force_add=True)
    env = create_eval_env(config, app, **kwargs)
    env.model_client.close()
    env.native_eef_control = True
    env.current_layout_seeds = [0] * env.num_envs
    _reuse_tiled_capture_on_soft_reset(env.capture_manager)

    def reset_native_async(self, seed=None, options=None):
        layout_seeds = _layout_seeds(seed, self.num_envs)
        self.current_layout_seeds = layout_seeds
        self.success = [True] * self.num_envs
        self.end_flag = [False] * self.num_envs
        self.take_action_cnt = [0] * self.num_envs
        for index, layout in enumerate(layout_seeds):
            self.scene_manager.layout_manager.set_saved_layout(index, self.seed_manager.get_seed_scene_info(layout))
        task_class.reset(self, seed=layout_seeds, options=options)
        self.obs_manager.reset()
        try:
            AsyncRoboDojoEnv._setup_saved_scene(self)
        except UnStableError as exc:
            raise UnstableLayoutError(str(exc)) from exc
        self.robot_manager.set_origin_endpose()
        self.robot_manager.set_robot_init_state()

    env.reset = MethodType(reset_native_async, env)
    return env


def layout_seed_batch(seed: int | None, num_envs: int) -> list[int]:
    """把 benchmark 的首个 layout id 展开成连续的 RoboDojo layout id。"""
    start = 0 if seed is None else _non_negative_int(seed, "seed")
    return list(range(start, start + _positive_int(num_envs, "num_envs")))


def _layout_seeds(seed: Any, num_envs: int) -> list[int]:
    if seed is None or isinstance(seed, int) and not isinstance(seed, bool):
        return layout_seed_batch(seed, num_envs)
    if isinstance(seed, Sequence) and not isinstance(seed, (str, bytes, bytearray)):
        values = [_non_negative_int(value, "layout seed") for value in seed]
        if len(values) != num_envs:
            raise ValueError(f"layout seed count {len(values)} does not match num_envs {num_envs}")
        return values
    raise TypeError("seed must be an integer, a sequence of integers, or None")


def _interpolate_position(sequence: list[dict[str, Any]], key: str, current: Any, target: Any) -> None:
    import numpy as np

    count = int(np.floor(len(sequence) * 0.8))
    current_array = np.asarray(current)
    target_array = np.asarray(target)
    for index in range(count):
        alpha = (index + 1) / (count + 1)
        sequence[index][key]["position"] = ((1 - alpha) * current_array + alpha * target_array).tolist()
    for index in range(count, len(sequence)):
        sequence[index][key]["position"] = target_array.tolist()


def _env_index(value: Any, num_envs: int) -> int:
    value = _non_negative_int(value, "env_idx")
    if value >= num_envs:
        raise ValueError(f"env_idx {value} is outside num_envs={num_envs}")
    return value


def _name(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if Path(value).name != value:
        raise ValueError(f"{name} must not contain path separators")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value
