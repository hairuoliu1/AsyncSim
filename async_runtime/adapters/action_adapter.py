"""Apply ManiMux canonical joint targets to RoboDojo physics ticks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
import math
from typing import Any

from async_runtime.adapters.canonical_joint_mapper import CanonicalJointMapper
from async_runtime.canonical_command import CanonicalCommand

MetaControlFactory = Callable[[Mapping[str, Any]], Any]
ActionCompleteHandler = Callable[[tuple[int, ...]], None]


class ActionAdapter:
    """Apply one canonical target per tick; ManiMux owns the action timeline."""

    def __init__(
        self,
        env: Any,
        *,
        env_idx_list: Sequence[int] | None = None,
        meta_control_factory: MetaControlFactory | None = None,
        on_action_complete: ActionCompleteHandler | None = None,
        on_control_step: ActionCompleteHandler | None = None,
        control_dt_s: float | None = None,
        canonical_mapper: CanonicalJointMapper,
        direct_motor_targets: bool = False,
    ):
        self.env = env
        self.robot_manager = self._require_attr(env, "robot_manager")
        self.control_manager = self._require_attr(self.robot_manager, "control_manager")
        num_envs = self._positive_int(getattr(env, "num_envs", None), "env.num_envs")
        self.num_envs = num_envs
        indices = (0,) if env_idx_list is None else tuple(env_idx_list)
        if (
            len(indices) != 1
            or isinstance(indices[0], bool)
            or not isinstance(indices[0], int)
            or not 0 <= indices[0] < num_envs
        ):
            raise ValueError("canonical joint commands require exactly one valid environment index")
        self.env_idx = indices[0]
        self.meta_control_factory = meta_control_factory or self._load_meta_control_factory()
        if on_action_complete is not None and not callable(on_action_complete):
            raise TypeError("on_action_complete must be callable or None")
        self.on_action_complete = on_action_complete
        if on_control_step is not None and (not callable(on_control_step) or control_dt_s is None):
            raise ValueError("on_control_step requires a callback and control_dt_s")
        if control_dt_s is not None and (not math.isfinite(control_dt_s) or control_dt_s <= 0):
            raise ValueError("control_dt_s must be finite and positive")
        self.on_control_step = on_control_step
        self._control_dt_ns = None if control_dt_s is None else round(control_dt_s * 1e9)
        self._control_elapsed_ns = 0
        if canonical_mapper is None:
            raise ValueError("canonical_mapper is required")
        self.canonical_mapper = canonical_mapper
        self.direct_motor_targets = direct_motor_targets
        self._canonical_target: dict[str, Any] | None = None
        self._canonical_fresh = False
    def apply_command(self, command: CanonicalCommand) -> None:
        self._canonical_target = self.canonical_mapper.control_target(command)
        self._canonical_fresh = True

    def release_command(self) -> None:
        self._canonical_target = None
        self._canonical_fresh = False

    def advance(self, sim_ts: float, dt: float) -> None:
        """Apply the current target and always advance physics once."""
        del sim_ts
        target = self._canonical_target
        if target is not None:
            meta_controls: list[Any] = [[] for _ in range(self.num_envs)]
            control = deepcopy(target)
            # Official interactive tasks queue support-arm controls per physics tick.
            support_actions = getattr(self.env, "support_arm_action", None)
            if getattr(self.env, "interact", False) and support_actions is not None:
                queue = support_actions[self.env_idx]
                if queue:
                    support = queue[0]
                    if control.keys() & support.keys():
                        raise ValueError("support-arm controls must not overwrite canonical target controls")
                    control.update(deepcopy(queue.pop(0)))
            meta_control = self.meta_control_factory(control)
            if not self.direct_motor_targets:
                meta_control = self.control_manager.update_current_missing_ctrl_info(self.env_idx, meta_control)
                self.control_manager.update_prev_control(self.env_idx, meta_control)
            meta_controls[self.env_idx] = meta_control
            self.robot_manager.control_robot(meta_control_list=meta_controls)
        self.env.sim_step(render=False)
        if target is not None and self._canonical_fresh:
            self._canonical_fresh = False
            if self.on_action_complete is not None:
                self.on_action_complete((self.env_idx,))
        if self._control_dt_ns is not None:
            self._control_elapsed_ns += round(dt * 1e9)
            if self._control_elapsed_ns >= self._control_dt_ns:
                self._control_elapsed_ns -= self._control_dt_ns
                if self.on_control_step is not None:
                    self.on_control_step((self.env_idx,))

    def reset(self) -> None:
        self.release_command()
        self._control_elapsed_ns = 0

    def bind(self, runtime: Any) -> None:
        """Bind canonical commands, physics and reset to the episode runtime."""
        runtime.set_command_handlers(
            self.canonical_mapper.group_dims, self.apply_command, self.release_command,
        )
        runtime.set_physics_handler(self.advance)
        runtime.add_reset_handler(self.reset)

    @staticmethod
    def _load_meta_control_factory() -> MetaControlFactory:
        try:
            from env.robot_manager.control_manager import MetaControl
        except ImportError as exc:
            raise RuntimeError(
                "RoboDojo is not importable; pass meta_control_factory when constructing ActionAdapter"
            ) from exc
        return MetaControl

    @staticmethod
    def _require_attr(value: Any, name: str) -> Any:
        result = getattr(value, name, None)
        if result is None:
            raise TypeError(f"object must provide {name}")
        return result

    @staticmethod
    def _positive_int(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return value
