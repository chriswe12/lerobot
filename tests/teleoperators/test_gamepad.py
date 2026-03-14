import sys
from types import ModuleType

from lerobot.scripts.lerobot_teleoperate import teleop_loop
from lerobot.teleoperators.gamepad.gamepad_utils import (
    GamepadController,
    get_gamepad_profile,
    get_gamepad_profile_from_mapping,
)
from lerobot.teleoperators.gamepad.teleop_gamepad import GamepadTeleop
from lerobot.teleoperators.gamepad.configuration_gamepad import GamepadTeleopConfig
from lerobot.teleoperators.utils import TeleopEvents


class FakeJoystick:
    def __init__(self, axes, buttons):
        self._axes = axes
        self._buttons = buttons

    def get_numaxes(self):
        return len(self._axes)

    def get_numbuttons(self):
        return len(self._buttons)

    def get_axis(self, idx):
        return self._axes[idx]

    def get_button(self, idx):
        return self._buttons[idx]


class FakeControllerDevice:
    def __init__(self, *, quit_requested=False, episode_end_status=None, intervention=False):
        self.quit_requested = quit_requested
        self.episode_end_status = episode_end_status
        self.intervention = intervention

    def update(self):
        pass

    def should_intervene(self):
        return self.intervention

    def consume_quit_requested(self):
        quit_requested = self.quit_requested
        self.quit_requested = False
        return quit_requested

    def get_episode_end_status(self):
        status = self.episode_end_status
        self.episode_end_status = None
        return status


class FakeTeleop:
    def __init__(self):
        self.action_calls = 0

    def get_action(self):
        self.action_calls += 1
        return {"joint.pos": 0.0}

    def get_teleop_events(self):
        return {
            TeleopEvents.IS_INTERVENTION: False,
            TeleopEvents.TERMINATE_EPISODE: True,
            TeleopEvents.SUCCESS: False,
            TeleopEvents.RERECORD_EPISODE: False,
        }


class FakeRobot:
    action_features = {"joint.pos": float}

    def __init__(self):
        self.sent_actions = []

    def get_observation(self):
        return {"joint.pos": 0.0}

    def send_action(self, action):
        self.sent_actions.append(action)
        return action


def test_get_gamepad_profile_detects_xbox_controller():
    profile = get_gamepad_profile("Xbox One Controller", num_axes=6)

    assert profile.left_x_axis == 0
    assert profile.left_y_axis == 1
    assert profile.right_y_axis == 4
    assert profile.failure_button == 0
    assert profile.exit_button == 1
    assert profile.rerecord_button == 2
    assert profile.success_button == 3
    assert profile.close_gripper_axis == 2
    assert profile.open_gripper_axis == 5


def test_get_gamepad_profile_from_sdl_mapping_uses_standardized_axes_and_buttons():
    profile = get_gamepad_profile_from_mapping(
        {
            "a": "b0",
            "b": "b1",
            "x": "b2",
            "y": "b3",
            "rightshoulder": "b5",
            "lefttrigger": "a2",
            "leftx": "a0",
            "lefty": "a1",
            "righttrigger": "a5",
            "righty": "a4",
        }
    )

    assert profile is not None
    assert profile.left_x_axis == 0
    assert profile.left_y_axis == 1
    assert profile.right_y_axis == 4
    assert profile.failure_button == 0
    assert profile.exit_button == 1
    assert profile.rerecord_button == 2
    assert profile.success_button == 3
    assert profile.intervention_button == 5
    assert profile.close_gripper_axis == 2
    assert profile.open_gripper_axis == 5


def test_gamepad_controller_uses_xbox_profile_for_buttons_axes_and_triggers(monkeypatch):
    pygame = ModuleType("pygame")
    pygame.error = RuntimeError
    monkeypatch.setitem(sys.modules, "pygame", pygame)

    controller = GamepadController()
    controller.profile = get_gamepad_profile("Xbox One Controller", num_axes=6)
    controller.joystick = FakeJoystick(
        axes=[0.25, -0.5, 0.8, 0.1, -0.4, -1.0],
        buttons=[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    )

    controller._handle_button_down(controller.profile.rerecord_button)
    assert controller.episode_end_status == TeleopEvents.RERECORD_EPISODE

    controller._handle_button_down(controller.profile.exit_button)
    assert controller.consume_quit_requested() is True

    controller._update_realtime_state()
    assert controller.should_intervene() is True
    assert controller.gripper_command() == "close"

    delta_x, delta_y, delta_z = controller.get_deltas()
    assert delta_x == -0.25
    assert delta_y == 0.5
    assert delta_z == 0.4


def test_gamepad_controller_subtracts_center_offset_before_deadzone(monkeypatch):
    pygame = ModuleType("pygame")
    pygame.error = RuntimeError
    monkeypatch.setitem(sys.modules, "pygame", pygame)

    controller = GamepadController(deadzone=0.1)
    controller.profile = get_gamepad_profile("Xbox One Controller", num_axes=6)
    controller.axis_center_offsets = {controller.profile.left_x_axis: 0.1125}
    controller.joystick = FakeJoystick(
        axes=[0.1125, 0.0, -1.0, 0.0, 0.0, -1.0],
        buttons=[0] * 11,
    )

    delta_x, delta_y, delta_z = controller.get_deltas()

    assert delta_x == 0.0
    assert delta_y == 0.0
    assert delta_z == 0.0


def test_gamepad_teleop_reports_exit_request_as_terminate_event(tmp_path):
    teleop = GamepadTeleop(GamepadTeleopConfig(calibration_dir=tmp_path))
    teleop.gamepad = FakeControllerDevice(quit_requested=True)

    events = teleop.get_teleop_events()

    assert events[TeleopEvents.TERMINATE_EPISODE] is True
    assert events[TeleopEvents.SUCCESS] is False
    assert events[TeleopEvents.RERECORD_EPISODE] is False


def test_teleop_loop_stops_before_sending_action_when_teleop_requests_termination():
    teleop = FakeTeleop()
    robot = FakeRobot()

    teleop_loop(
        teleop=teleop,
        robot=robot,
        fps=30,
        teleop_action_processor=lambda value: value[0],
        robot_action_processor=lambda value: value[0],
        robot_observation_processor=lambda obs: obs,
        duration=0.0,
    )

    assert teleop.action_calls == 1
    assert robot.sent_actions == []
