import numpy as np
import pytest

from prism_ugv.evaluate import evaluate, moving
from prism_ugv.windows import FUTURE, HISTORY, WINDOW, Windows


def make_windows():
    """Return a still window, a driving one, and one that turns in place and back."""
    pose = np.zeros((3, WINDOW, 3))
    pose[1, HISTORY:, 0] = np.linspace(0, 1, FUTURE + 1)
    pose[2, HISTORY + 50, 2] = 0.1
    return Windows(
        scene=np.array([41, 41, 42]),
        time_s=np.tile(0.02 * (np.arange(WINDOW) - HISTORY), (3, 1)),
        pose=pose,
        command=np.zeros((3, WINDOW, 2)),
    )


def test_moving_ignores_past_motion_and_sees_motion_that_returns():
    windows = make_windows()
    windows.pose[0, :HISTORY, 0] = -1
    np.testing.assert_array_equal(moving(windows), [False, True, True])


def test_errors_are_grouped_by_horizon_motion_and_scene():
    windows = make_windows()
    predicted = windows.pose[:, HISTORY + 1 :].copy()
    # Position errors in cm at 0.5, 1, and 2 s, scaled by window number.
    for step, error_m in ((25, 0.01), (50, 0.02), (100, 0.04)):
        predicted[:, step - 1, 1] += error_m * np.arange(3)
    predicted[..., 2] += np.radians(3)

    rows = {(row.windows, row.horizon_s): row for row in evaluate(windows, predicted)}
    assert [rows["all", h].position_mean_cm for h in (0.5, 1, 2)] == pytest.approx(
        [1, 2, 4]
    )
    assert [rows["moving", h].position_mean_cm for h in (0.5, 1, 2)] == pytest.approx(
        [1.5, 3, 6]
    )
    assert rows["all", 2].position_p95_cm == pytest.approx(7.6)
    assert rows["all", 2].yaw_mean_deg == pytest.approx(3)
    assert rows["all", 2].yaw_p95_deg == pytest.approx(3)
    # Scene rows cover moving windows only, at 2 s.
    assert rows["scene 41", 2].count == 1
    assert rows["scene 41", 2].position_mean_cm == pytest.approx(4)
    assert rows["scene 42", 2].position_mean_cm == pytest.approx(8)
    assert len(rows) == 8
