#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from lerobot.motors.motors_bus import MotorNormMode
from lerobot.processor import SOFollowerEEProcessorConfig, TransitionKey, make_processors
from lerobot.robots.so_follower.robot_kinematic_processor import EEBoundsAndSafety, EEReferenceAndDelta


class FakeKinematics:
    def __init__(self, *args, **kwargs):
        pass

    def forward_kinematics(self, joint_pos_deg):
        transform = np.eye(4, dtype=float)
        transform[:3, 3] = [0.1, 0.2, 0.3]
        return transform

    def inverse_kinematics(self, current_joint_pos, desired_ee_pose):
        return np.asarray(current_joint_pos, dtype=float)


class FakeObservationDrivenKinematics:
    def forward_kinematics(self, joint_pos_deg):
        transform = np.eye(4, dtype=float)
        transform[:3, 3] = [joint_pos_deg[0], 0.2, 0.3]
        return transform


class FakeEETeleop:
    def __init__(self, teleop_type: str):
        self.name = teleop_type
        self.config = SimpleNamespace(type=teleop_type, use_gripper=True)

    @property
    def action_features(self):
        return {
            "delta_x": float,
            "delta_y": float,
            "delta_z": float,
            "gripper": float,
        }


class FakeJointTeleop:
    name = "mock_teleop"

    def __init__(self):
        self.config = SimpleNamespace(type="mock_teleop")

    @property
    def action_features(self):
        return {"shoulder_pan.pos": float}


class FakeSOFollowerRobot:
    name = "so_follower"
    robot_type = "so_follower"

    def __init__(self):
        motor_names = [
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
            "gripper",
        ]
        self.config = SimpleNamespace(type="so101_follower")
        self.bus = SimpleNamespace(
            motors={
                name: SimpleNamespace(
                    norm_mode=(
                        MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.RANGE_M100_100
                    )
                )
                for name in motor_names
            }
        )


def test_make_processors_requires_urdf_for_so_follower_ee_teleop():
    teleop = FakeEETeleop("gamepad")
    robot = FakeSOFollowerRobot()

    try:
        make_processors(teleop, robot)
    except ValueError as exc:
        assert "processor.urdf_path" in str(exc)
    else:
        raise AssertionError("Expected ValueError when EE teleop is missing kinematics config")


def test_make_processors_builds_specialized_pipeline_for_gamepad_so_follower():
    teleop = FakeEETeleop("gamepad")
    robot = FakeSOFollowerRobot()

    with patch("lerobot.model.kinematics.RobotKinematics", FakeKinematics):
        teleop_action_processor, robot_action_processor, robot_observation_processor = make_processors(
            teleop,
            robot,
            processor_cfg=SOFollowerEEProcessorConfig(urdf_path="dummy.urdf"),
        )

    assert [type(step).__name__ for step in teleop_action_processor.steps] == [
        "MapDeltaActionToRobotActionStep",
        "EEReferenceAndDelta",
        "EEBoundsAndSafety",
        "GripperVelocityToJoint",
    ]
    assert [type(step).__name__ for step in robot_action_processor.steps] == [
        "InverseKinematicsEEToJoints"
    ]
    assert [type(step).__name__ for step in robot_observation_processor.steps] == [
        "ForwardKinematicsJointsToEE"
    ]
    assert robot.bus.motors["shoulder_pan"].norm_mode is MotorNormMode.DEGREES
    assert robot.bus.motors["gripper"].norm_mode is MotorNormMode.RANGE_0_100


def test_make_processors_builds_specialized_pipeline_for_keyboard_ee_so_follower():
    teleop = FakeEETeleop("keyboard_ee")
    robot = FakeSOFollowerRobot()

    with patch("lerobot.model.kinematics.RobotKinematics", FakeKinematics):
        teleop_action_processor, robot_action_processor, robot_observation_processor = make_processors(
            teleop,
            robot,
            processor_cfg=SOFollowerEEProcessorConfig(urdf_path="dummy.urdf"),
        )

    assert [type(step).__name__ for step in teleop_action_processor.steps] == [
        "MapDeltaActionToRobotActionStep",
        "EEReferenceAndDelta",
        "EEBoundsAndSafety",
        "GripperVelocityToJoint",
    ]
    assert [type(step).__name__ for step in robot_action_processor.steps] == [
        "InverseKinematicsEEToJoints"
    ]
    assert [type(step).__name__ for step in robot_observation_processor.steps] == [
        "ForwardKinematicsJointsToEE"
    ]


def test_make_processors_keeps_default_pipeline_for_non_ee_teleop():
    teleop = FakeJointTeleop()
    robot = FakeSOFollowerRobot()

    teleop_action_processor, robot_action_processor, robot_observation_processor = make_processors(
        teleop,
        robot,
        processor_cfg=SOFollowerEEProcessorConfig(urdf_path="dummy.urdf"),
    )

    assert [type(step).__name__ for step in teleop_action_processor.steps] == ["IdentityProcessorStep"]
    assert [type(step).__name__ for step in robot_action_processor.steps] == ["IdentityProcessorStep"]
    assert [type(step).__name__ for step in robot_observation_processor.steps] == ["IdentityProcessorStep"]


def test_ee_bounds_and_safety_clamps_large_jumps_without_raising():
    processor = EEBoundsAndSafety(
        end_effector_bounds={"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]},
        max_ee_step_m=0.1,
    )
    processor._last_pos = np.array([0.0, 0.0, 0.0], dtype=float)

    action = processor.action(
        {
            "ee.x": 0.3,
            "ee.y": 0.0,
            "ee.z": 0.0,
            "ee.wx": 0.0,
            "ee.wy": 0.0,
            "ee.wz": 0.0,
        }
    )

    assert action["ee.x"] == 0.1
    assert action["ee.y"] == 0.0
    assert action["ee.z"] == 0.0


def test_so_follower_gamepad_defaults_use_small_ee_steps():
    teleop = FakeEETeleop("gamepad")
    robot = FakeSOFollowerRobot()
    observation = {f"{motor}.pos": 0.0 for motor in robot.bus.motors}

    with patch("lerobot.model.kinematics.RobotKinematics", FakeKinematics):
        teleop_action_processor, _, _ = make_processors(
            teleop,
            robot,
            processor_cfg=SOFollowerEEProcessorConfig(urdf_path="dummy.urdf"),
        )

    action = teleop_action_processor(
        (
            {
                "delta_x": 1.0,
                "delta_y": 0.0,
                "delta_z": 0.0,
                "gripper": 1.0,
            },
            observation,
        )
    )

    assert action["ee.x"] == pytest.approx(0.105)
    assert action["ee.y"] == pytest.approx(0.2)
    assert action["ee.z"] == pytest.approx(0.3)


def test_ee_reference_and_delta_keeps_integrating_from_last_commanded_pose():
    processor = EEReferenceAndDelta(
        kinematics=FakeObservationDrivenKinematics(),
        end_effector_step_sizes={"x": 0.005, "y": 0.005, "z": 0.005},
        motor_names=["shoulder_pan"],
        use_latched_reference=False,
    )

    first_transition = processor(
        {
            TransitionKey.ACTION: {
                "enabled": True,
                "target_x": 0.0,
                "target_y": 0.0,
                "target_z": 1.0,
                "target_wx": 0.0,
                "target_wy": 0.0,
                "target_wz": 0.0,
                "gripper_vel": 1.0,
            },
            TransitionKey.OBSERVATION: {"shoulder_pan.pos": 0.1},
        }
    )
    assert first_transition[TransitionKey.ACTION]["ee.x"] == pytest.approx(0.1)
    assert first_transition[TransitionKey.ACTION]["ee.z"] == pytest.approx(0.305)

    second_transition = processor(
        {
            TransitionKey.ACTION: {
                "enabled": True,
                "target_x": 0.0,
                "target_y": 0.0,
                "target_z": 1.0,
                "target_wx": 0.0,
                "target_wy": 0.0,
                "target_wz": 0.0,
                "gripper_vel": 1.0,
            },
            # Simulate the measured robot drifting backward in x after the first command.
            TransitionKey.OBSERVATION: {"shoulder_pan.pos": 0.09},
        }
    )
    assert second_transition[TransitionKey.ACTION]["ee.x"] == pytest.approx(0.1)
    assert second_transition[TransitionKey.ACTION]["ee.z"] == pytest.approx(0.31)
