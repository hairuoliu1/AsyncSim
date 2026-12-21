"""Map physical motor positions without IK, scaling or interpolation."""

from copy import deepcopy
import math


def physical_motor_control_factory(base):
    class PhysicalMotorControl(base):
        def get_action(self, robot_manager, env_idx):
            del robot_manager, env_idx
            return {k: {"position": deepcopy(v["position"]),
                        "velocity": deepcopy(v.get("velocity", [0.] * len(v["position"])))}
                    for k, v in self.control_info_dict.items()}
    return PhysicalMotorControl


class MotorJointMapper:
    def __init__(self, robot_manager):
        self.robot_manager = robot_manager
        self.robots = {r.arm_name: r for r in robot_manager.robot_list if r.type == "target"}
        self.group_dims = {name: len(r.arm_joints_name) + len(r.gripper_joints_name)
                           for name, r in self.robots.items()}
        if len(self.robots) != 2 or any(dim != 8 for dim in self.group_dims.values()):
            raise ValueError("physical motor interface requires two six-joint/two-finger X5 groups")

    def state_payload(self, observations):
        result = {}
        for index, observation in observations.items():
            groups = {}
            for name, robot in self.robots.items():
                arm = observation["state"][self.robot_manager.process_name(robot.arm_name)]
                grip = self.robot_manager.get_end_effector_real_val(robot, env_idx_list=[index])[index]
                values = [float(v) for v in arm] + [float(v) for v in grip]
                if len(values) != self.group_dims[name] or not all(map(math.isfinite, values)):
                    raise ValueError("invalid measured physical motor state")
                groups[name] = values
            result[int(index)] = groups
        return result

    def control_target(self, command):
        if set(command.groups) != set(self.group_dims):
            raise ValueError("physical motor groups mismatch")
        result = {}
        for name, robot in self.robots.items():
            values = list(command.groups[name])
            if len(values) != self.group_dims[name] or not all(map(math.isfinite, values)):
                raise ValueError("invalid physical motor target")
            result[self.robot_manager.process_name(robot.arm_name)] = {"position": values[:6]}
            result[self.robot_manager.process_name(robot.gripper_name)] = {"position": values[6:]}
        return result
