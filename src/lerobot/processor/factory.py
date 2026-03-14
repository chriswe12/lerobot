#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from pathlib import Path

from lerobot.motors.motors_bus import MotorNormMode

from .converters import (
    observation_to_transition,
    robot_action_observation_to_transition,
    transition_to_observation,
    transition_to_robot_action,
)
from .core import RobotAction, RobotObservation
from .pipeline import IdentityProcessorStep, RobotProcessorPipeline

EE_TELEOP_TYPES = {"gamepad", "keyboard_ee"}
SO_FOLLOWER_TYPES = {"so100_follower", "so101_follower"}


@dataclass
class SOFollowerEEProcessorConfig:
    urdf_path: str | Path | None = None
    target_frame_name: str = "gripper_frame_link"
    end_effector_bounds: dict[str, list[float]] = field(
        default_factory=lambda: {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]}
    )
    end_effector_step_sizes: dict[str, float] = field(
        default_factory=lambda: {"x": 0.005, "y": 0.005, "z": 0.005}
    )
    max_ee_step_m: float = 0.01
    gripper_speed_factor: float = 20.0


def _make_so_follower_ee_processors(
    robot, processor_cfg: SOFollowerEEProcessorConfig | None
) -> tuple[
    RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction],
    RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction],
    RobotProcessorPipeline[RobotObservation, RobotObservation],
]:
    if processor_cfg is None or processor_cfg.urdf_path is None:
        raise ValueError(
            "SO follower end-effector teleoperation requires kinematics config. "
            "Pass `--processor.urdf_path=/path/to/so101_new_calib.urdf` "
            "and optionally `--processor.target_frame_name=gripper_frame_link`."
        )

    from lerobot.model.kinematics import RobotKinematics
    from lerobot.processor.delta_action_processor import MapDeltaActionToRobotActionStep
    from lerobot.robots.so_follower.robot_kinematic_processor import (
        EEBoundsAndSafety,
        EEReferenceAndDelta,
        ForwardKinematicsJointsToEE,
        GripperVelocityToJoint,
        InverseKinematicsEEToJoints,
    )

    # The kinematics stack expects joint observations and actions in degrees.
    # SO followers default to normalized joint commands, so switch the arm joints
    # into degree mode for the specialized EE teleop path.
    for motor_name, motor in robot.bus.motors.items():
        if motor_name == "gripper":
            continue
        if hasattr(motor, "norm_mode"):
            motor.norm_mode = MotorNormMode.DEGREES

    motor_names = list(robot.bus.motors.keys())
    kinematics_solver = RobotKinematics(
        urdf_path=str(processor_cfg.urdf_path),
        target_frame_name=processor_cfg.target_frame_name,
        joint_names=motor_names,
    )

    teleop_action_processor = RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
        steps=[
            MapDeltaActionToRobotActionStep(),
            EEReferenceAndDelta(
                kinematics=kinematics_solver,
                end_effector_step_sizes=processor_cfg.end_effector_step_sizes,
                motor_names=motor_names,
                use_latched_reference=False,
            ),
            EEBoundsAndSafety(
                end_effector_bounds=processor_cfg.end_effector_bounds,
                max_ee_step_m=processor_cfg.max_ee_step_m,
            ),
            GripperVelocityToJoint(
                speed_factor=processor_cfg.gripper_speed_factor,
                discrete_gripper=True,
            ),
        ],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )

    robot_action_processor = RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
        steps=[
            InverseKinematicsEEToJoints(
                kinematics=kinematics_solver,
                motor_names=motor_names,
                initial_guess_current_joints=True,
            ),
        ],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )

    robot_observation_processor = RobotProcessorPipeline[RobotObservation, RobotObservation](
        steps=[
            ForwardKinematicsJointsToEE(
                kinematics=kinematics_solver,
                motor_names=motor_names,
            ),
        ],
        to_transition=observation_to_transition,
        to_output=transition_to_observation,
    )

    return teleop_action_processor, robot_action_processor, robot_observation_processor


def make_default_teleop_action_processor() -> RobotProcessorPipeline[
    tuple[RobotAction, RobotObservation], RobotAction
]:
    teleop_action_processor = RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
        steps=[IdentityProcessorStep()],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )
    return teleop_action_processor


def make_default_robot_action_processor() -> RobotProcessorPipeline[
    tuple[RobotAction, RobotObservation], RobotAction
]:
    robot_action_processor = RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
        steps=[IdentityProcessorStep()],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )
    return robot_action_processor


def make_default_robot_observation_processor() -> RobotProcessorPipeline[RobotObservation, RobotObservation]:
    robot_observation_processor = RobotProcessorPipeline[RobotObservation, RobotObservation](
        steps=[IdentityProcessorStep()],
        to_transition=observation_to_transition,
        to_output=transition_to_observation,
    )
    return robot_observation_processor


def make_default_processors():
    teleop_action_processor = make_default_teleop_action_processor()
    robot_action_processor = make_default_robot_action_processor()
    robot_observation_processor = make_default_robot_observation_processor()
    return (teleop_action_processor, robot_action_processor, robot_observation_processor)


def make_processors(teleop, robot, *, processor_cfg: SOFollowerEEProcessorConfig | None = None):
    teleop_type = getattr(getattr(teleop, "config", None), "type", None)
    robot_type = getattr(getattr(robot, "config", None), "type", None)

    if teleop_type in EE_TELEOP_TYPES and robot_type in SO_FOLLOWER_TYPES:
        return _make_so_follower_ee_processors(robot, processor_cfg)

    return make_default_processors()
