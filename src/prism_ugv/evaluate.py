"""Fit motion models on training scenes and compare them on held-out scenes."""

import argparse
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from prism_ugv.fit import fit_responses
from prism_ugv.motion import delayed_kinematics, ideal_kinematics, pose_errors
from prism_ugv.train import SEEDS, load_model, predict
from prism_ugv.windows import HISTORY, Windows, load_windows

HORIZON_STEPS = {0.5: 25, 1.0: 50, 2.0: 100}
MOVING_M = 0.02
MOVING_RAD = np.radians(2)


@dataclass(frozen=True)
class Row:
    windows: str
    horizon_s: float
    count: int
    position_mean_cm: float
    position_p95_cm: float
    yaw_mean_deg: float
    yaw_p95_deg: float


def moving(windows: Windows) -> np.ndarray:
    """Select windows where the robot leaves its current pose within 2 s."""
    future = windows.pose[:, HISTORY + 1 :]
    distance = np.hypot(future[..., 0], future[..., 1]).max(axis=1)
    turn = np.abs(future[..., 2]).max(axis=1)
    return (distance > MOVING_M) | (turn > MOVING_RAD)


def evaluate(windows: Windows, predicted: np.ndarray) -> Iterator[Row]:
    """Yield errors for all and moving windows, then for each scene at 2 s."""
    position_m, yaw_rad = pose_errors(predicted, windows.pose[:, HISTORY + 1 :])

    def row(name: str, selected: np.ndarray, horizon_s: float) -> Row:
        step = HORIZON_STEPS[horizon_s] - 1
        position_cm = 100 * position_m[selected, step]
        yaw_deg = np.degrees(yaw_rad[selected, step])
        return Row(
            name,
            horizon_s,
            int(selected.sum()),
            position_cm.mean(),
            np.percentile(position_cm, 95),
            yaw_deg.mean(),
            np.percentile(yaw_deg, 95),
        )

    is_moving = moving(windows)
    for name, selected in (
        ("all", np.ones_like(is_moving)),
        ("moving", is_moving),
    ):
        for horizon_s in HORIZON_STEPS:
            yield row(name, selected, horizon_s)
    for scene in np.unique(windows.scene):
        yield row(f"scene {scene}", is_moving & (windows.scene == scene), 2.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--networks",
        action="store_true",
        help="add the networks trained by prism_ugv.train",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="use the test scenes, only for the final result of a chosen model",
    )
    args = parser.parse_args()
    split = "test" if args.test else "validation"

    linear, angular = fit_responses(load_windows("train"))
    print(f"Fitted on train: linear {linear}, angular {angular}")

    windows = load_windows(split)
    predictions = {
        "ideal": ideal_kinematics(windows),
        "delayed": delayed_kinematics(windows, linear, angular),
    }
    if args.networks:
        for seed in SEEDS:
            network, *responses = load_model(seed)
            predictions[f"gru-{seed}"] = predict(network, windows, *responses)
    print(f"Errors on {split} scenes. Scene rows cover moving windows only.")
    print("model    windows   time_s count  pos_cm    p95  yaw_deg    p95")
    for model, predicted in predictions.items():
        for row in evaluate(windows, predicted):
            print(
                f"{model:8} {row.windows:9} {row.horizon_s:6.1f} {row.count:5} "
                f"{row.position_mean_cm:7.2f} {row.position_p95_cm:6.2f} "
                f"{row.yaw_mean_deg:8.2f} {row.yaw_p95_deg:6.2f}"
            )


if __name__ == "__main__":
    main()
