"""Integrate velocity commands and measure pose prediction errors."""

import numpy as np

from prism_ugv.windows import HISTORY, Windows


def integrate(velocity: np.ndarray, dt_s: np.ndarray) -> np.ndarray:
    """Return the pose after each constant-velocity step, starting at the origin."""
    turn = velocity[..., 1] * dt_s
    yaw = np.cumsum(turn, axis=1)
    midpoint_yaw = yaw - turn / 2
    # The chord points in the midpoint direction and is shorter than the arc.
    chord = velocity[..., 0] * dt_s * np.sinc(turn / (2 * np.pi))
    x = np.cumsum(chord * np.cos(midpoint_yaw), axis=1)
    y = np.cumsum(chord * np.sin(midpoint_yaw), axis=1)
    return np.stack((x, y, yaw), axis=-1)


def ideal_kinematics(windows: Windows) -> np.ndarray:
    """Predict poses after now by applying each command until the next sample."""
    dt_s = np.diff(windows.time_s[:, HISTORY:], axis=1)
    return integrate(windows.command[:, HISTORY:-1], dt_s)


def pose_errors(
    predicted: np.ndarray, actual: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return position distance in meters and absolute yaw error in radians."""
    delta = predicted - actual
    position_m = np.hypot(delta[..., 0], delta[..., 1])
    yaw_rad = (delta[..., 2] + np.pi) % (2 * np.pi) - np.pi
    return position_m, np.abs(yaw_rad)
