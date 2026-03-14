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

from pathlib import Path

from lerobot.model.kinematics import RobotKinematics


def test_repo_so101_urdf_loads_and_runs_forward_kinematics():
    urdf_path = Path(__file__).resolve().parents[2] / "so101_new_calib.urdf"

    kinematics = RobotKinematics(
        urdf_path=str(urdf_path),
        target_frame_name="gripper_frame_link",
        joint_names=[
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
            "gripper",
        ],
    )

    pose = kinematics.forward_kinematics([0, 0, 0, 0, 0, 50])

    assert pose.shape == (4, 4)
    assert pose[3, 3] == 1.0


def test_repo_so101_relative_urdf_path_loads(monkeypatch):
    repo_root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(repo_root)

    kinematics = RobotKinematics(
        urdf_path="so101_new_calib.urdf",
        target_frame_name="gripper_frame_link",
        joint_names=[
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
            "gripper",
        ],
    )

    pose = kinematics.forward_kinematics([0, 0, 0, 0, 0, 50])

    assert pose.shape == (4, 4)
    assert pose[3, 3] == 1.0
