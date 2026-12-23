"""Fit delay, inertia, and gain of the delayed motion model by grid search."""

from collections.abc import Callable, Iterable
from itertools import product

from prism_ugv.motion import Response, delayed_kinematics, pose_errors
from prism_ugv.windows import HISTORY, Windows


def fit_responses(windows: Windows) -> tuple[Response, Response]:
    """Return the linear and angular responses with the lowest mean 2 s error."""
    actual = windows.pose[:, HISTORY + 1 :]
    stopped = Response(delay_steps=0, time_constant_s=0, gain=0)

    def yaw_error(angular: Response) -> float:
        predicted = delayed_kinematics(windows, stopped, angular)
        return pose_errors(predicted, actual)[1].mean()

    # Yaw does not depend on forward speed, so the angular response comes first.
    angular = search(yaw_error)

    def position_error(linear: Response) -> float:
        predicted = delayed_kinematics(windows, linear, angular)
        return pose_errors(predicted, actual)[0].mean()

    return search(position_error), angular


def search(error: Callable[[Response], float]) -> Response:
    """Search a coarse grid, then a fine grid around its best point."""
    # Integer hundredths keep the grid values exact.
    coarse = best(error, range(0, 13, 2), range(0, 25, 4), range(70, 111, 10))
    delay = coarse.delay_steps
    time_constant = round(100 * coarse.time_constant_s)
    gain = round(100 * coarse.gain)
    return best(
        error,
        range(max(delay - 2, 0), delay + 3),
        range(max(time_constant - 4, 0), time_constant + 5),
        range(gain - 10, gain + 11),
    )


def best(
    error: Callable[[Response], float],
    delays: Iterable[int],
    time_constants: Iterable[int],
    gains: Iterable[int],
) -> Response:
    grid = product(delays, time_constants, gains)
    return min((Response(d, t / 100, g / 100) for d, t, g in grid), key=error)
