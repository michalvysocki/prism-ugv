import sys

import numpy as np
import pytest
import torch

from prism_ugv import train as train_module
from prism_ugv.motion import Response, delayed_kinematics, delayed_velocity, integrate
from prism_ugv.train import (
    integrate_torch,
    network_inputs,
    past_velocity,
    predict,
    train,
)
from prism_ugv.windows import FUTURE, HISTORY, WINDOW, Windows

LINEAR, ANGULAR = Response(7, 0.04, 1), Response(1, 0.1, 0.9)


def make_windows(count, slowdown=0.0):
    """Return windows of a robot that loses forward speed while turning."""
    rng = np.random.default_rng(0)
    command = np.repeat(rng.uniform(-1, 1, (count, WINDOW // 25 + 1, 2)), 25, axis=1)
    command = command[:, :WINDOW]
    velocity = command[:, :-1].copy()
    velocity[..., 0] *= 1 - slowdown * np.abs(velocity[..., 1])
    pose = np.concatenate(
        [
            np.zeros((count, 1, 3)),
            integrate(velocity, np.full((count, WINDOW - 1), 0.02)),
        ],
        axis=1,
    )
    # Express poses in the robot frame at now, as load_windows does.
    now = pose[:, HISTORY, None]
    dx, dy = np.moveaxis(pose[..., :2] - now[..., :2], -1, 0)
    cos, sin = np.cos(now[..., 2]), np.sin(now[..., 2])
    pose = np.stack(
        [cos * dx + sin * dy, cos * dy - sin * dx, pose[..., 2] - now[..., 2]], axis=-1
    )
    time_s = np.tile(0.02 * (np.arange(WINDOW) - HISTORY), (count, 1))
    return Windows(np.full(count, 15), time_s, pose, command)


def test_integrate_torch_matches_numpy_and_has_finite_gradients():
    rng = np.random.default_rng(0)
    velocity = rng.uniform(-1.5, 1.5, (4, 100, 2))
    velocity[0, :, 1] = 0  # Straight driving is where sinc could divide by zero.
    dt_s = rng.uniform(0.01, 0.03, (4, 100))
    tensor = torch.tensor(velocity, requires_grad=True)
    pose = integrate_torch(tensor, torch.tensor(dt_s))
    np.testing.assert_allclose(
        pose.detach().numpy(), integrate(velocity, dt_s), atol=1e-12
    )
    (gradient,) = torch.autograd.grad(pose.square().sum(), tensor)
    assert gradient.isfinite().all()


def test_past_velocity_recovers_the_velocity_that_produced_the_poses():
    windows = make_windows(5, slowdown=0.3)
    expected = windows.command[:, :HISTORY].copy()
    expected[..., 0] *= 1 - 0.3 * np.abs(expected[..., 1])
    np.testing.assert_allclose(past_velocity(windows), expected, atol=1e-9)


def test_network_inputs_never_read_future_poses():
    windows = make_windows(5)
    windows.pose[:, HISTORY + 1 :] = np.nan
    history, future = network_inputs(windows, LINEAR, ANGULAR)
    assert history.shape == (5, HISTORY, 4)
    assert future.shape == (5, FUTURE, 4)
    assert history.isfinite().all() and future.isfinite().all()
    np.testing.assert_allclose(
        future[..., :2], delayed_velocity(windows, LINEAR, ANGULAR), atol=1e-6
    )
    np.testing.assert_allclose(
        future[..., 2:], windows.command[:, HISTORY:-1], atol=1e-6
    )


def test_training_learns_a_hidden_effect_and_repeats_with_the_same_seed():
    instant = Response(0, 0, 1)
    windows = make_windows(64, slowdown=0.3)
    first = train(0, windows, windows, instant, instant, epochs=100)
    second = train(0, windows, windows, instant, instant, epochs=100)
    for a, b in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    actual = windows.pose[:, HISTORY + 1 :]
    baseline = np.abs(delayed_kinematics(windows, instant, instant) - actual).mean()
    trained = np.abs(predict(first, windows, instant, instant) - actual).mean()
    assert trained < 0.5 * baseline


def test_training_stops_when_the_loss_is_not_finite():
    windows = make_windows(4)
    windows.pose[0, HISTORY - 1, 0] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        train(0, windows, make_windows(4), LINEAR, ANGULAR, epochs=2)


@pytest.mark.parametrize("arguments", [[], ["--help"]])
def test_command_never_replaces_models_by_default(tmp_path, monkeypatch, arguments):
    def fail(*_):
        raise AssertionError("training started")

    monkeypatch.setattr(train_module, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(train_module, "load_windows", fail)
    monkeypatch.setattr(sys, "argv", ["train", *arguments])
    (tmp_path / "residual-gru-2.pt").write_text("chosen")
    with pytest.raises(SystemExit):
        train_module.main()
    assert (tmp_path / "residual-gru-2.pt").read_text() == "chosen"
