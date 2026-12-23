import pytest
import torch

from prism_ugv.network import ResidualGRU
from prism_ugv.windows import FUTURE, HISTORY


def make_inputs(count=4):
    generator = torch.Generator().manual_seed(0)
    history = torch.randn(count, HISTORY, 4, generator=generator)
    future = torch.randn(count, FUTURE, 4, generator=generator)
    return history, future


def randomized_network():
    """A new network returns the baseline, so give every weight a random value."""
    torch.manual_seed(0)
    network = ResidualGRU()
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.normal_(std=0.3)
    return network


def test_new_network_returns_exactly_the_baseline_velocity():
    history, future = make_inputs()
    velocity = ResidualGRU()(history, future)
    assert velocity.shape == (4, FUTURE, 2)
    torch.testing.assert_close(velocity, future[..., :2], rtol=0, atol=0)


@pytest.mark.parametrize("feature", range(4))
def test_later_inputs_never_change_earlier_steps(feature):
    network = randomized_network()
    history, future = make_inputs()
    changed = future.clone()
    changed[:, 40, feature] += 1
    before, after = network(history, future), network(history, changed)
    torch.testing.assert_close(after[:, :40], before[:, :40], rtol=0, atol=1e-6)
    assert ((after - before)[:, 40].abs().amax(dim=-1) > 1e-4).all()
    # The memory carries the change into the next step.
    assert ((after - before)[:, 41].abs().amax(dim=-1) > 1e-4).all()


@pytest.mark.parametrize("step", [HISTORY - 5, HISTORY - 1])
def test_history_affects_the_first_future_step(step):
    network = randomized_network()
    history, future = make_inputs()
    changed = history.clone()
    changed[:, step] += 1
    difference = network(changed, future) - network(history, future)
    assert (difference[:, 0].abs().amax(dim=-1) > 1e-5).all()


def test_windows_do_not_affect_each_other():
    network = randomized_network()
    history, future = make_inputs()
    together = network(history, future)
    alone = network(history[1:2], future[1:2])
    torch.testing.assert_close(together[1:2], alone, rtol=0, atol=1e-5)


def test_can_memorize_a_few_windows():
    torch.manual_seed(0)
    network = ResidualGRU()
    history, future = make_inputs()
    # The missing velocity depends on the history and on the current command.
    correction = 0.3 * history[:, -1:, :2] + 0.2 * torch.tanh(future[..., 2:])
    target = future[..., :2] + correction
    optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
    losses = []
    for _ in range(300):
        loss = (network(history, future) - target).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0]
