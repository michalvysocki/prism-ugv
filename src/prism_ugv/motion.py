"""Integrate velocity commands and measure pose prediction errors."""

from dataclasses import dataclass

import numpy as np

from prism_ugv.windows import HISTORY, Windows


@dataclass(frozen=True)
class Response:
    """Delay in samples, time constant in seconds, and gain for one channel."""

    delay_steps: int
    time_constant_s: float
    gain: float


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


def current_velocity(windows: Windows) -> np.ndarray:
    """Estimate signed forward and angular velocity from the last two steps."""
    earlier = HISTORY - 2
    dt_s = windows.time_s[:, HISTORY] - windows.time_s[:, earlier]
    # Poses are expressed in the robot frame at now, where x and yaw are zero.
    return -windows.pose[:, earlier, (0, 2)] / dt_s[:, None]


def respond(
    command: np.ndarray, initial: np.ndarray, dt_s: np.ndarray, response: Response
) -> np.ndarray:
    """Return the updated velocity for each future step of one channel."""
    if not 0 <= response.delay_steps <= HISTORY:
        raise ValueError("delay_steps must be within the available command history")
    if response.time_constant_s < 0:
        raise ValueError("time_constant_s must be nonnegative")

    start = HISTORY - response.delay_steps
    target = response.gain * command[:, start : start + dt_s.shape[1]]
    if response.time_constant_s == 0:
        return target

    fraction = -np.expm1(-dt_s / response.time_constant_s)
    velocity = np.empty(dt_s.shape, dtype=np.result_type(initial, target, fraction))
    previous = initial
    for step in range(dt_s.shape[1]):
        previous = previous + fraction[:, step] * (target[:, step] - previous)
        velocity[:, step] = previous
    return velocity


def delayed_velocity(
    windows: Windows, linear: Response, angular: Response
) -> np.ndarray:
    """Predict velocities using separate linear and angular command responses."""
    initial = current_velocity(windows)
    dt_s = np.diff(windows.time_s[:, HISTORY:], axis=1)
    forward = respond(windows.command[..., 0], initial[:, 0], dt_s, linear)
    turn = respond(windows.command[..., 1], initial[:, 1], dt_s, angular)
    return np.stack((forward, turn), axis=-1)


def delayed_kinematics(
    windows: Windows, linear: Response, angular: Response
) -> np.ndarray:
    """Predict poses by integrating the delayed velocities."""
    dt_s = np.diff(windows.time_s[:, HISTORY:], axis=1)
    return integrate(delayed_velocity(windows, linear, angular), dt_s)


def pose_errors(
    predicted: np.ndarray, actual: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return position distance in meters and absolute yaw error in radians."""
    delta = predicted - actual
    position_m = np.hypot(delta[..., 0], delta[..., 1])
    yaw_rad = (delta[..., 2] + np.pi) % (2 * np.pi) - np.pi
    return position_m, np.abs(yaw_rad)
