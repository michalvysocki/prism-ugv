import csv
from math import cos, sin

import numpy as np
import pytest

from prism_ugv.export import CSV_COLUMNS
from prism_ugv.splits import SCENE_SPLITS
from prism_ugv.windows import HISTORY, STRIDE, WINDOW, load_windows, scene_windows

SAMPLES = WINDOW + 4 * STRIDE


def write_scene(
    path, *, jump=None, gap=None, repeat=None, missing=None, rotation=0.0, shift=0.0
):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, CSV_COLUMNS)
        writer.writeheader()
        for i in range(SAMPLES):
            x, y = 0.02 * i, 0.0001 * i**2
            writer.writerow(
                {
                    "scene_id": path.stem,
                    "odom_header_stamp_ns": 1_730_213_843_000_000_000
                    + (i - (i == repeat)) * 20_000_000,
                    "odom_x_m": cos(rotation) * x - sin(rotation) * y + shift,
                    "odom_y_m": sin(rotation) * x + cos(rotation) * y - shift,
                    # Wrapped like atan2, so some windows cross +pi/-pi.
                    "odom_yaw_rad": (rotation + 0.01 * i + np.pi) % (2 * np.pi) - np.pi,
                    "odom_gap_before": "true" if i in (0, gap) else "false",
                    "odom_jump_before": "true" if i == jump else "false",
                    "cmd_linear_x_mps": "" if i == missing else i,
                    "cmd_angular_z_radps": "" if i == missing else -i,
                    "cmd_status": "missing" if i == missing else "matched",
                }
            )
    return path


def starts(windows):
    """Recover each window's first row from the row index stored as the command."""
    return windows.command[:, 0, 0].astype(int).tolist()


def test_window_layout(tmp_path):
    windows = scene_windows(write_scene(tmp_path / "15.csv"))
    assert starts(windows) == [0, 25, 50, 75, 100]
    assert windows.pose.shape == (5, WINDOW, 3)
    np.testing.assert_allclose(windows.time_s[0, [0, HISTORY, -1]], [-0.5, 0, 2])
    np.testing.assert_array_equal(windows.command[1, :, 0], np.arange(25, 25 + WINDOW))
    np.testing.assert_array_equal(windows.command[1, :, 1], -windows.command[1, :, 0])


@pytest.mark.parametrize("problem", ["jump", "gap", "repeat"])
def test_breaks_only_reject_windows_that_cross_them(tmp_path, problem):
    # A break before row 25 leaves the window that starts there intact.
    at_start = scene_windows(write_scene(tmp_path / "15.csv", **{problem: 25}))
    assert starts(at_start) == [25, 50, 75, 100]
    at_end = scene_windows(write_scene(tmp_path / "15.csv", **{problem: WINDOW - 1}))
    assert starts(at_end) == []
    after_first = scene_windows(write_scene(tmp_path / "15.csv", **{problem: WINDOW}))
    assert starts(after_first) == [0]


def test_missing_command_rejects_every_window_that_contains_it(tmp_path):
    windows = scene_windows(write_scene(tmp_path / "15.csv", missing=25))
    assert starts(windows) == [50, 75, 100]


def test_pose_is_relative_to_now_and_independent_of_the_map(tmp_path):
    original = scene_windows(write_scene(tmp_path / "15.csv"))
    moved = scene_windows(write_scene(tmp_path / "16.csv", rotation=2.5, shift=30))
    np.testing.assert_allclose(original.pose[:, HISTORY], 0, atol=1e-12)
    np.testing.assert_allclose(moved.pose, original.pose, atol=1e-9)
    np.testing.assert_allclose(np.diff(moved.pose[..., 2]), 0.01, atol=1e-9)


def test_split_contains_only_its_own_scenes(tmp_path):
    for group in SCENE_SPLITS.values():
        for scene in group:
            write_scene(tmp_path / f"{scene}.csv")
    for split, group in SCENE_SPLITS.items():
        windows = load_windows(split, tmp_path)
        assert windows.scene.tolist() == [scene for scene in group for _ in range(5)]
        assert len(windows.pose) == len(windows.command) == len(windows.scene)
