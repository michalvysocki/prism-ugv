"""Train networks that correct the delayed motion model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from prism_ugv.fit import fit_responses
from prism_ugv.motion import Response, delayed_velocity, integrate
from prism_ugv.network import ResidualGRU
from prism_ugv.prepare import OUTPUT_DIR
from prism_ugv.windows import HISTORY, Windows, load_windows

MODEL_DIR = OUTPUT_DIR / "models"
SEEDS = (0, 1, 2)
# Training scenes used only to choose the best epoch.
STOP_SCENES = (25, 26)
EPOCHS = 100
BATCH_SIZE = 256
LEARNING_RATE = 3e-3


def integrate_torch(velocity: Tensor, dt_s: Tensor) -> Tensor:
    """Differentiable counterpart of prism_ugv.motion.integrate."""
    turn = velocity[..., 1] * dt_s
    yaw = turn.cumsum(dim=1)
    midpoint_yaw = yaw - turn / 2
    chord = velocity[..., 0] * dt_s * torch.sinc(turn / (2 * torch.pi))
    x = (chord * midpoint_yaw.cos()).cumsum(dim=1)
    y = (chord * midpoint_yaw.sin()).cumsum(dim=1)
    return torch.stack((x, y, yaw), dim=-1)


def past_velocity(windows: Windows) -> np.ndarray:
    """Return the measured forward and angular velocity of each history step."""
    pose = windows.pose[:, : HISTORY + 1]
    dt_s = np.diff(windows.time_s[:, : HISTORY + 1], axis=1)
    dx, dy, turn = np.moveaxis(np.diff(pose, axis=1), -1, 0)
    midpoint_yaw = pose[:, :-1, 2] + turn / 2
    chord = dx * np.cos(midpoint_yaw) + dy * np.sin(midpoint_yaw)
    forward = chord / np.sinc(turn / (2 * np.pi))
    return np.stack((forward, turn), axis=-1) / dt_s[..., None]


def network_inputs(
    windows: Windows, linear: Response, angular: Response
) -> tuple[Tensor, Tensor]:
    """Return the history and future tensors described in ResidualGRU."""
    history = (past_velocity(windows), windows.command[:, :HISTORY])
    future = (
        delayed_velocity(windows, linear, angular),
        windows.command[:, HISTORY:-1],
    )
    return to_tensor(np.concatenate(history, axis=-1)), to_tensor(
        np.concatenate(future, axis=-1)
    )


def to_tensor(array: np.ndarray) -> Tensor:
    return torch.tensor(array, dtype=torch.float32)


def predict(
    network: ResidualGRU, windows: Windows, linear: Response, angular: Response
) -> np.ndarray:
    """Return the corrected future poses."""
    with torch.no_grad():
        velocity = network(*network_inputs(windows, linear, angular))
    return integrate(
        velocity.double().numpy(), np.diff(windows.time_s[:, HISTORY:], axis=1)
    )


def loss(network: ResidualGRU, batch: tuple[Tensor, ...]) -> Tensor:
    """Mean position error in meters plus yaw error in radians over all steps."""
    history, future, dt_s, actual = batch
    error = integrate_torch(network(history, future), dt_s) - actual
    # The small constant keeps the gradient finite when the error is zero.
    position = (error[..., :2].square().sum(dim=-1) + 1e-12).sqrt()
    return position.mean() + error[..., 2].abs().mean()


def train(
    seed: int,
    windows: Windows,
    stop_windows: Windows,
    linear: Response,
    angular: Response,
    epochs: int = EPOCHS,
) -> ResidualGRU:
    """Return the network from the epoch with the lowest loss on stop_windows."""
    torch.manual_seed(seed)
    network = ResidualGRU()
    data, stop_data = (
        (
            *network_inputs(part, linear, angular),
            to_tensor(np.diff(part.time_s[:, HISTORY:], axis=1)),
            to_tensor(part.pose[:, HISTORY + 1 :]),
        )
        for part in (windows, stop_windows)
    )
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    best_loss, best_epoch, best_state = float("inf"), 0, {}
    # Epoch 0 is the untrained network, which equals the delayed model.
    for epoch in range(epochs + 1):
        if epoch:
            for index in torch.randperm(len(data[0])).split(BATCH_SIZE):
                optimizer.zero_grad()
                loss(network, tuple(part[index] for part in data)).backward()
                optimizer.step()
        with torch.no_grad():
            stop_loss = loss(network, stop_data).item()
        if not isfinite(stop_loss):
            raise ValueError(f"seed {seed}: loss is not finite at epoch {epoch}")
        if epoch == 0:
            start_loss = stop_loss
        if stop_loss < best_loss:
            best_loss, best_epoch = stop_loss, epoch
            best_state = {k: v.clone() for k, v in network.state_dict().items()}
    print(
        f"seed {seed}: stop loss {start_loss:.4f} -> {best_loss:.4f} "
        f"at epoch {best_epoch} of {epochs}",
        flush=True,
    )
    network.load_state_dict(best_state)
    return network


def select(windows: Windows, selected: np.ndarray) -> Windows:
    return Windows(
        windows.scene[selected],
        windows.time_s[selected],
        windows.pose[selected],
        windows.command[selected],
    )


def model_path(seed: int) -> Path:
    return MODEL_DIR / f"residual-gru-{seed}.pt"


def train_and_save(seed: int, linear: Response, angular: Response) -> None:
    # One thread per process keeps runs repeatable and the seeds independent.
    torch.set_num_threads(1)
    windows = load_windows("train")
    stop = np.isin(windows.scene, STOP_SCENES)
    network = train(
        seed, select(windows, ~stop), select(windows, stop), linear, angular
    )
    torch.save(
        {
            "network": network.state_dict(),
            "linear": astuple(linear),
            "angular": astuple(angular),
        },
        model_path(seed),
    )


def load_model(seed: int) -> tuple[ResidualGRU, Response, Response]:
    saved = torch.load(model_path(seed))
    network = ResidualGRU()
    network.load_state_dict(saved["network"])
    return network, Response(*saved["linear"]), Response(*saved["angular"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite", action="store_true", help="replace the saved networks"
    )
    args = parser.parse_args()
    existing = [str(model_path(seed)) for seed in SEEDS if model_path(seed).exists()]
    if existing and not args.overwrite:
        parser.error(f"{', '.join(existing)} already exist; use --overwrite")

    linear, angular = fit_responses(load_windows("train"))
    print(f"Baseline: linear {linear}, angular {angular}", flush=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(len(SEEDS)) as pool:
        for future in [
            pool.submit(train_and_save, seed, linear, angular) for seed in SEEDS
        ]:
            future.result()


if __name__ == "__main__":
    main()
