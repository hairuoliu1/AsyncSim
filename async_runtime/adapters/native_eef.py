"""Bridge native RoboDojo EEF planning to the independently clocked physics loop."""

from copy import deepcopy
import hashlib
import json
import math

from async_runtime.adapters.action_adapter import ActionAdapter
from async_runtime.canonical_command import CanonicalCommand


class _NativePlanCaptured(Exception):
    pass


class NativeEEFActionAdapter(ActionAdapter):
    """Use actual EvalEnv.take_action/IK/interpolation, but never its blocking loop.

    All planning and queue access runs on the simulator owner thread. The queue
    boundary ends native planning before it can step physics or count rewards.
    """

    action_space = "eef_pose"
    interpolation_execution = "atomic_action_latest_pending_v1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.group_dims = dict.fromkeys(self.canonical_mapper.group_dims, 8)
        if not getattr(self.env, "native_eef_control", False):
            raise ValueError("native EEF requires an official EvalEnv control implementation")
        self._held_controls = None
        self.records = []
        self.native_ticks = 0
        self.discarded_ticks = 0

    def state_payload(self, observations):
        result = {}
        measured = self.canonical_mapper.state_payload(observations)
        for index, observation in observations.items():
            state = observation["state"]
            result[int(index)] = {name: [
                *state[f"{name.removesuffix('_arm')}_ee_pose"], measured[int(index)][name][-1],
            ] for name in self.group_dims}
        return result

    def _clear_queue(self):
        queue = self.control_manager.control_queue[self.env_idx]
        removed = 0
        while not queue.is_empty():
            queue.pop()
            removed += 1
        return removed

    def native_action(self, command: CanonicalCommand):
        action = {}
        for name, vector in command.groups.items():
            prefix = name.removesuffix("_arm")
            action[f"{prefix}_ee_pose"] = list(vector[:7])
            action[f"{prefix}_ee_joint_state"] = [vector[7]]
        return action

    def apply_command(self, command: CanonicalCommand):
        if command.action_space != self.action_space or set(command.groups) != set(self.group_dims):
            raise ValueError("native action command contract mismatch")
        if not self.ready_for_command():
            raise RuntimeError("cannot replace an active native interpolation")
        action = self.native_action(command)
        sequences = []
        original_push = self.control_manager.push
        before_count = list(self.env.take_action_cnt)
        before_step = self.env.sim._sim_step_counter

        def capture(indices, plans):
            if list(indices) != [self.env_idx] or len(plans) != 1 or not plans[0]:
                raise RuntimeError("native EEF planner returned an unexpected queue")
            sequences.extend(deepcopy(plans[0]))
            raise _NativePlanCaptured

        self.control_manager.push = capture
        try:
            self.env.take_action(action)
        except _NativePlanCaptured:
            pass
        finally:
            self.control_manager.push = original_push
            self.env.take_action_cnt[:] = before_count
        if self.env.sim._sim_step_counter != before_step or not sequences:
            raise RuntimeError("native EEF planning advanced physics or produced no sequence")
        original_push([self.env_idx], [sequences])
        self._canonical_target = action
        self._canonical_fresh = True
        self.records.append({
            "command_seq": command.command_seq, "plan_id": command.plan_id,
            "groups": {name: list(values) for name, values in command.groups.items()},
            "native_interpolation_ticks": len(sequences), "discarded_previous_ticks": 0,
            "start_physics_step": before_step, "executed_interpolation_ticks": 0,
            "native_sequence_sha256": hashlib.sha256(json.dumps(
                sequences, sort_keys=True, default=lambda value: value.tolist(),
            ).encode()).hexdigest(),
        })

    def ready_for_command(self):
        return self.control_manager.control_queue[self.env_idx].is_empty()

    def execution_progress(self):
        current = self.records[-1] if self.records else {}
        sim = getattr(self.env, "sim", None)
        return {"physics_ready": sim is not None,
                "physics_step_id": None if sim is None else int(sim._sim_step_counter),
                "command_seq":current.get("command_seq"),
                "interpolation_tick":current.get("executed_interpolation_ticks", 0),
                "interpolation_ticks":current.get("native_interpolation_ticks", 0),
                "action_completed":sim is not None and self.ready_for_command()}

    def release_command(self):
        super().release_command()
        self._clear_queue()
        self._held_controls = None

    def advance(self, sim_ts, dt):
        del sim_ts
        if self._canonical_target is not None:
            if not self.control_manager.control_queue[self.env_idx].is_empty():
                self._held_controls = self.control_manager.pop([self.env_idx])
                self.native_ticks += 1
                if "executed_interpolation_ticks" in self.records[-1]:
                    self.records[-1]["executed_interpolation_ticks"] += 1
            if self._held_controls is not None:
                self.robot_manager.control_robot(meta_control_list=self._held_controls)
        self.env.sim_step(render=False)
        if self._canonical_fresh:
            self._canonical_fresh = False
            if self.on_action_complete is not None:
                self.on_action_complete((self.env_idx,))
        if self._control_dt_ns is not None:
            self._control_elapsed_ns += round(dt * 1e9)
            if self._control_elapsed_ns >= self._control_dt_ns:
                self._control_elapsed_ns -= self._control_dt_ns
                if self.on_control_step is not None:
                    self.on_control_step((self.env_idx,))

    def reset(self):
        super().reset()
        self.records = []
        self.native_ticks = 0
        self.discarded_ticks = 0

    def bind(self, runtime):
        self._bound_runtime = runtime
        runtime.set_command_handlers(
            self.group_dims, self.apply_command, self.release_command, action_space=self.action_space,
            ready=self.ready_for_command,
            chunk_action_dt_s=self.env.obs_manager.collect_interval * runtime.physics_dt,
            progress=self.execution_progress,
        )
        runtime.set_physics_handler(self.advance)
        runtime.add_reset_handler(self.reset)

    def audit(self):
        return {"action_space": self.action_space, "manimux_ik": False, "manimux_interpolation": False,
                "interpolation_execution": self.interpolation_execution,
                "robodojo_interpolation": True, "physics_during_inference": True,
                "planner": "src.eval_client.eval_env.EvalEnv.take_action",
                "commands": self.records, "native_physics_ticks": self.native_ticks,
                "chunk_execution": (
                    None
                    if not getattr(self, "_bound_runtime", None) or not self._bound_runtime._chunk_mode
                    else {
                        **self._bound_runtime.action_chunk_status(),
                        "history": self._bound_runtime.action_chunks.history,
                    }
                ),
                "discarded_pending_ticks": self.discarded_ticks}


class NativeJointActionAdapter(NativeEEFActionAdapter):
    """Keep Pi05 joint outputs in joint space and use actual native interpolation."""

    action_space = "joint_position"
    gripper_state_source = "robodojo_observation_normalized_prev_control"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.group_dims = dict(self.canonical_mapper.group_dims)

    def state_payload(self, observations):
        result = {}
        for index, observation in observations.items():
            state = observation["state"]
            groups = {}
            for name, dimension in self.group_dims.items():
                prefix = name.removesuffix("_arm")
                # ObsManager already normalizes the last applied gripper target.
                arm = state[f"{name}_joint_state"]
                gripper = state[f"{prefix}_ee_joint_state"]
                values = [float(value) for value in arm] + [float(value) for value in gripper]
                if (len(gripper) != 1 or len(values) != dimension
                        or not all(math.isfinite(value) for value in values)):
                    raise ValueError(f"invalid native joint state for {name!r}")
                groups[name] = values
            result[int(index)] = groups
        return result

    def audit(self):
        return {**super().audit(), "gripper_state_source": self.gripper_state_source}

    def native_action(self, command):
        action = {}
        for name, vector in command.groups.items():
            action[name + "_joint_state"] = list(vector[:6])
            action[name.removesuffix("_arm") + "_ee_joint_state"] = [vector[6]]
        return action
