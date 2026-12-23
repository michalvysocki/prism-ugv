"""Cut exported odometry into fixed-length windows for motion models."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from prism_ugv.prepare import OUTPUT_DIR
from prism_ugv.splits import SCENE_SPLITS

# Odometry arrives every 20 ms.
HISTORY = 25  # samples before "now": 0.5 s
FUTURE = 100  # samples after "now": 2 s
WINDOW = HISTORY + 1 + FUTURE
STRIDE = 25
POSE_COLUMNS = ("odom_x_m", "odom_y_m", "odom_yaw_rad")
COMMAND_COLUMNS = ("cmd_linear_x_mps", "cmd_angular_z_radps")


@dataclass(frozen=True)
class Windows:
    """N windows of WINDOW samples each. Index HISTORY on the sample axis is "now"."""

    scene: np.ndarray  # (N,)
    time_s: np.ndarray  # (N, WINDOW), sensor time relative to now
    pose: np.ndarray  # (N, WINDOW, 3), x, y, yaw in the robot frame at now
    command: np.ndarray  # (N, WINDOW, 2), linear and angular velocity


def scene_windows(path: Path) -> Windows:
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    stamp_ns = np.array([int(row["odom_header_stamp_ns"]) for row in rows])
    pose = np.array([[float(row[key]) for key in POSE_COLUMNS] for row in rows])
    command = np.array(
        [[float(row[key] or "nan") for key in COMMAND_COLUMNS] for row in rows]
    )
    # A break lies between a row and the one before it.
    broken = np.array(
        ["true" in (row["odom_gap_before"], row["odom_jump_before"]) for row in rows]
    )
    # Velocities need sensor time to move forward.
    broken[1:] |= np.diff(stamp_ns) <= 0
    unmatched = np.array([row["cmd_status"] != "matched" for row in rows])

    starts = np.array(
        [
            start
            for start in range(0, len(rows) - WINDOW + 1, STRIDE)
            if not broken[start + 1 : start + WINDOW].any()
            and not unmatched[start : start + WINDOW].any()
        ],
        dtype=int,
    )
    index = starts[:, None] + np.arange(WINDOW)
    now = starts + HISTORY
    return Windows(
        scene=np.full(len(starts), int(path.stem)),
        time_s=(stamp_ns[index] - stamp_ns[now, None]) / 1e9,
        pose=relative_pose(pose[index]),
        command=command[index],
    )


def relative_pose(pose: np.ndarray) -> np.ndarray:
    origin = pose[:, HISTORY, None]
    dx, dy = np.moveaxis(pose[..., :2] - origin[..., :2], -1, 0)
    cos, sin = np.cos(origin[..., 2]), np.sin(origin[..., 2])
    yaw = np.unwrap(pose[..., 2], axis=1)
    return np.stack(
        [cos * dx + sin * dy, cos * dy - sin * dx, yaw - yaw[:, HISTORY, None]],
        axis=-1,
    )


def load_windows(split: str, directory: Path = OUTPUT_DIR / "odometry") -> Windows:
    scenes = [
        scene_windows(directory / f"{scene}.csv") for scene in SCENE_SPLITS[split]
    ]
    return Windows(
        scene=np.concatenate([windows.scene for windows in scenes]),
        time_s=np.concatenate([windows.time_s for windows in scenes]),
        pose=np.concatenate([windows.pose for windows in scenes]),
        command=np.concatenate([windows.command for windows in scenes]),
    )
