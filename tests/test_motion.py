import numpy as np

from prism_ugv.motion import ideal_kinematics, integrate, pose_errors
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
