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

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lerobot.processor import SOFollowerEEProcessorConfig
from lerobot.scripts.lerobot_calibrate import CalibrateConfig, calibrate
from lerobot.scripts.lerobot_record import DatasetRecordConfig, RecordConfig, record
from lerobot.scripts.lerobot_replay import DatasetReplayConfig, ReplayConfig, replay
from lerobot.scripts.lerobot_teleoperate import TeleoperateConfig, _get_effective_fps, teleoperate
from lerobot.teleoperators.gamepad import GamepadTeleop, GamepadTeleopConfig
from tests.fixtures.constants import DUMMY_REPO_ID
from tests.mocks.mock_robot import MockRobotConfig
from tests.mocks.mock_teleop import MockTeleopConfig


class FakeKinematics:
    def __init__(self, *args, **kwargs):
        pass

    def forward_kinematics(self, joint_pos_deg):
        transform = np.eye(4, dtype=float)
        transform[:3, 3] = [0.1, 0.2, 0.3]
        return transform

    def inverse_kinematics(self, current_joint_pos, desired_ee_pose):
        return np.asarray(current_joint_pos, dtype=float)


class FakeSOFollowerRobot:
    name = "so_follower"
    robot_type = "so_follower"

    def __init__(self):
        self.config = SimpleNamespace(type="so101_follower")
        motor_names = [
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
            "gripper",
        ]
        self.bus = SimpleNamespace(motors={name: object() for name in motor_names})
        self.action_features = {f"{name}.pos": float for name in motor_names}
        self.observation_features = {f"{name}.pos": float for name in motor_names}
        self.cameras = {}
        self.connected = False
        self.sent_actions = []

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    @property
    def is_connected(self):
        return self.connected

    def get_observation(self):
        return {name: 0.0 for name in self.observation_features}

    def send_action(self, action):
        self.sent_actions.append(action)
        return action


def test_calibrate():
    robot_cfg = MockRobotConfig()
    cfg = CalibrateConfig(robot=robot_cfg)
    calibrate(cfg)


def test_teleoperate():
    robot_cfg = MockRobotConfig()
    teleop_cfg = MockTeleopConfig()
    cfg = TeleoperateConfig(
        robot=robot_cfg,
        teleop=teleop_cfg,
        teleop_time_s=0.1,
    )
    teleoperate(cfg)


def test_teleoperate_gamepad_so_follower_uses_ee_processors(tmp_path):
    robot = FakeSOFollowerRobot()
    teleop_device = GamepadTeleop(GamepadTeleopConfig(calibration_dir=tmp_path / "gamepad_cal"))
    teleop_device.connect = lambda: None
    teleop_device.disconnect = lambda: None
    teleop_device.get_action = lambda: {
        "delta_x": 0.05,
        "delta_y": -0.02,
        "delta_z": 0.01,
        "gripper": 1.0,
    }
    cfg = TeleoperateConfig(
        robot=MockRobotConfig(),
        teleop=MockTeleopConfig(),
        teleop_time_s=0.01,
        processor=SOFollowerEEProcessorConfig(urdf_path="dummy.urdf"),
    )

    with (
        patch("lerobot.scripts.lerobot_teleoperate.make_robot_from_config", return_value=robot),
        patch("lerobot.scripts.lerobot_teleoperate.make_teleoperator_from_config", return_value=teleop_device),
        patch("lerobot.model.kinematics.RobotKinematics", FakeKinematics),
    ):
        teleoperate(cfg)

    assert robot.sent_actions
    assert all(key.endswith(".pos") for key in robot.sent_actions[0])
    assert "delta_x" not in robot.sent_actions[0]


def test_get_effective_fps_caps_so_follower_ee_teleop():
    cfg = TeleoperateConfig(
        robot=SimpleNamespace(type="so101_follower"),
        teleop=SimpleNamespace(type="gamepad"),
        fps=60,
    )

    assert _get_effective_fps(cfg) == 20


def test_get_effective_fps_keeps_requested_rate_for_other_teleops():
    cfg = TeleoperateConfig(
        robot=SimpleNamespace(type="mock_robot"),
        teleop=SimpleNamespace(type="mock_teleop"),
        fps=60,
    )

    assert _get_effective_fps(cfg) == 60


def test_record_and_resume(tmp_path):
    robot_cfg = MockRobotConfig()
    teleop_cfg = MockTeleopConfig()
    dataset_cfg = DatasetRecordConfig(
        repo_id=DUMMY_REPO_ID,
        single_task="Dummy task",
        root=tmp_path / "record",
        num_episodes=1,
        episode_time_s=0.1,
        reset_time_s=0,
        push_to_hub=False,
    )
    cfg = RecordConfig(
        robot=robot_cfg,
        dataset=dataset_cfg,
        teleop=teleop_cfg,
        play_sounds=False,
    )

    dataset = record(cfg)

    assert dataset.fps == 30
    assert dataset.meta.total_episodes == dataset.num_episodes == 1
    assert dataset.meta.total_frames == dataset.num_frames == 3
    assert dataset.meta.total_tasks == 1

    cfg.resume = True
    # Mock the revision to prevent Hub calls during resume
    with (
        patch("lerobot.datasets.lerobot_dataset.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.lerobot_dataset.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(tmp_path / "record")
        dataset = record(cfg)

    assert dataset.meta.total_episodes == dataset.num_episodes == 2
    assert dataset.meta.total_frames == dataset.num_frames == 6
    assert dataset.meta.total_tasks == 1


def test_record_gamepad_so_follower_uses_ee_dataset_features(tmp_path):
    robot = FakeSOFollowerRobot()
    teleop_device = GamepadTeleop(GamepadTeleopConfig(calibration_dir=tmp_path / "gamepad_cal"))
    teleop_device.connect = lambda: None
    teleop_device.disconnect = lambda: None
    teleop_device.get_action = lambda: {
        "delta_x": 0.05,
        "delta_y": -0.02,
        "delta_z": 0.01,
        "gripper": 1.0,
    }
    dataset_cfg = DatasetRecordConfig(
        repo_id=DUMMY_REPO_ID,
        single_task="Dummy task",
        root=tmp_path / "record_ee",
        num_episodes=1,
        episode_time_s=0.01,
        reset_time_s=0,
        push_to_hub=False,
    )
    cfg = RecordConfig(
        robot=MockRobotConfig(),
        dataset=dataset_cfg,
        teleop=MockTeleopConfig(),
        processor=SOFollowerEEProcessorConfig(urdf_path="dummy.urdf"),
        play_sounds=False,
    )
    stop_after_create = RuntimeError("stop_after_create")

    with (
        patch("lerobot.scripts.lerobot_record.make_robot_from_config", return_value=robot),
        patch("lerobot.scripts.lerobot_record.make_teleoperator_from_config", return_value=teleop_device),
        patch("lerobot.model.kinematics.RobotKinematics", FakeKinematics),
        patch("lerobot.scripts.lerobot_record.LeRobotDataset.create", side_effect=stop_after_create) as create_mock,
    ):
        try:
            record(cfg)
        except RuntimeError as exc:
            assert exc is stop_after_create
        else:
            raise AssertionError("Expected to stop after dataset creation")

    features = create_mock.call_args.kwargs["features"]
    assert set(features["action"]["names"]) == {
        "ee.x",
        "ee.y",
        "ee.z",
        "ee.wx",
        "ee.wy",
        "ee.wz",
        "ee.gripper_pos",
    }


def test_record_and_replay(tmp_path):
    robot_cfg = MockRobotConfig()
    teleop_cfg = MockTeleopConfig()
    record_dataset_cfg = DatasetRecordConfig(
        repo_id=DUMMY_REPO_ID,
        single_task="Dummy task",
        root=tmp_path / "record_and_replay",
        num_episodes=1,
        episode_time_s=0.1,
        push_to_hub=False,
    )
    record_cfg = RecordConfig(
        robot=robot_cfg,
        dataset=record_dataset_cfg,
        teleop=teleop_cfg,
        play_sounds=False,
    )
    replay_dataset_cfg = DatasetReplayConfig(
        repo_id=DUMMY_REPO_ID,
        episode=0,
        root=tmp_path / "record_and_replay",
    )
    replay_cfg = ReplayConfig(
        robot=robot_cfg,
        dataset=replay_dataset_cfg,
        play_sounds=False,
    )

    record(record_cfg)

    # Mock the revision to prevent Hub calls during replay
    with (
        patch("lerobot.datasets.lerobot_dataset.get_safe_version") as mock_get_safe_version,
        patch("lerobot.datasets.lerobot_dataset.snapshot_download") as mock_snapshot_download,
    ):
        mock_get_safe_version.return_value = "v3.0"
        mock_snapshot_download.return_value = str(tmp_path / "record_and_replay")
        replay(replay_cfg)
