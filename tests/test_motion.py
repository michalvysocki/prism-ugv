import numpy as np

from prism_ugv.motion import (
    Response,
    current_velocity,
    delayed_kinematics,
    ideal_kinematics,
    integrate,
    pose_errors,
    respond,
)
from prism_ugv.windows import FUTURE, HISTORY, WINDOW, Windows


def drive(v, w, dt_s=0.02):
    """Integrate a constant command for FUTURE steps and return the only window."""
    velocity = np.tile([v, w], (1, FUTURE, 1)).astype(float)
    return integrate(velocity, np.full((1, FUTURE), dt_s))[0]


def test_straight_line():
    pose = drive(0.5, 0)
    assert pose.shape == (FUTURE, 3)
    np.testing.assert_allclose(pose[0], [0.01, 0, 0], atol=1e-12)
    np.testing.assert_allclose(pose[-1], [1, 0, 0], atol=1e-12)


def test_reverse():
    np.testing.assert_allclose(drive(-0.5, 0)[-1], [-1, 0, 0], atol=1e-12)


def test_turn_in_place():
    np.testing.assert_allclose(drive(0, 1)[-1], [0, 0, 2], atol=1e-12)


def test_left_arc():
    # At 1 m/s and 1 rad/s the robot follows a circle of radius 1 m.
    angle = 0.02 * np.arange(1, FUTURE + 1)
    expected = np.stack([np.sin(angle), 1 - np.cos(angle), angle], axis=-1)
    np.testing.assert_allclose(drive(1, 1), expected, atol=1e-4)


def test_uses_the_duration_of_each_step():
    velocity = np.array([[[1.0, 0], [2, 0], [0, 1]]])
    pose = integrate(velocity, np.array([[0.1, 0.2, 0.3]]))
    np.testing.assert_allclose(
        pose[0], [[0.1, 0, 0], [0.5, 0, 0], [0.5, 0, 0.3]], atol=1e-12
    )


def test_ideal_kinematics_applies_each_command_until_the_next_sample():
    time_s = 0.02 * (np.arange(WINDOW) - HISTORY)
    command = np.zeros((2, WINDOW, 2))
    # Only the command at "now" moves the robot in the first window.
    command[0, HISTORY, 0] = 1
    # Past commands and the command at the last sample must have no effect.
    command[1, :HISTORY, 0] = 1
    command[1, -1, 0] = 1
    windows = Windows(
        scene=np.array([15, 15]),
        time_s=np.tile(time_s, (2, 1)),
        pose=np.full((2, WINDOW, 3), np.nan),
        command=command,
    )
    pose = ideal_kinematics(windows)
    assert pose.shape == (2, FUTURE, 3)
    np.testing.assert_allclose(pose[0], np.tile([0.02, 0, 0], (FUTURE, 1)), atol=1e-12)
    np.testing.assert_allclose(pose[1], 0, atol=1e-12)


def test_pose_errors():
    predicted = np.array([[[3, 4, 0.1], [1, 1, np.pi - 0.01]]])
    actual = np.array([[[0, 0, 0.3], [1, 1, -np.pi + 0.01]]])
    position_m, yaw_rad = pose_errors(predicted, actual)
    np.testing.assert_allclose(position_m, [[5, 0]])
    # The second pair differs by 0.02 rad, not by almost a full turn.
    np.testing.assert_allclose(yaw_rad, [[0.2, 0.02]])


INSTANT = 1e-6  # A time constant this short makes inertia negligible.


def make_windows(command, pose=None):
    """Return one window. Future poses are NaN because no model may read them."""
    time_s = 0.02 * (np.arange(WINDOW) - HISTORY)
    if pose is None:
        pose = np.zeros((WINDOW, 3))
    pose[HISTORY + 1 :] = np.nan
    return Windows(
        scene=np.array([15]),
        time_s=time_s[None],
        pose=pose[None],
        command=command[None],
    )


def step_response(command, response, initial=0.0, dt_s=None):
    if dt_s is None:
        dt_s = np.full(FUTURE, 0.02)
    return respond(command[None], np.array([initial]), dt_s[None], response)[0]


def test_current_velocity_comes_from_the_last_two_steps():
    time_s = 0.02 * (np.arange(WINDOW) - HISTORY)
    pose = np.stack([0.5 * time_s, 0 * time_s, -0.2 * time_s], axis=-1)
    pose[: HISTORY - 2] = 100
    windows = make_windows(np.zeros((WINDOW, 2)), pose)
    np.testing.assert_allclose(current_velocity(windows), [[0.5, -0.2]])


def test_delay_postpones_a_new_command():
    command = np.zeros(WINDOW)
    command[HISTORY:] = 1
    velocity = step_response(command, Response(3, INSTANT, 1))
    np.testing.assert_allclose(velocity[:5], [0, 0, 0, 1, 1], atol=1e-12)


def test_delay_keeps_executing_commands_sent_before_now():
    command = np.zeros(WINDOW)
    command[:HISTORY] = 1
    velocity = step_response(command, Response(3, INSTANT, 1), initial=1)
    np.testing.assert_allclose(velocity[:5], [1, 1, 1, 0, 0], atol=1e-12)


def test_inertia_approaches_the_scaled_command_exponentially():
    dt_s = np.where(np.arange(FUTURE) % 2, 0.03, 0.01)
    elapsed = np.cumsum(dt_s)
    velocity = step_response(np.ones(WINDOW), Response(0, 0.1, 0.8), 0.2, dt_s)
    np.testing.assert_allclose(velocity, 0.8 - 0.6 * np.exp(-elapsed / 0.1))


def test_without_delay_and_inertia_the_model_is_ideal():
    command = np.random.default_rng(0).uniform(-1, 1, (WINDOW, 2))
    windows = make_windows(command)
    instant = Response(0, INSTANT, 1)
    np.testing.assert_allclose(
        delayed_kinematics(windows, instant, instant),
        ideal_kinematics(windows),
        atol=1e-9,
    )


def test_linear_and_angular_responses_are_independent():
    windows = make_windows(np.ones((WINDOW, 2)))
    pose = delayed_kinematics(
        windows, Response(0, INSTANT, 0), Response(0, INSTANT, 0.5)
    )
    np.testing.assert_allclose(pose[0, -1], [0, 0, 1], atol=1e-9)
