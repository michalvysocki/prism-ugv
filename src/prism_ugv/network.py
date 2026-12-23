"""Learn velocity corrections for the kinematic motion model."""

from torch import Tensor, nn


class ResidualGRU(nn.Module):
    """Correct future kinematic velocities using command and motion history."""

    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size=4, hidden_size=hidden_size, batch_first=True)
        self.correction = nn.Linear(hidden_size, 2)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, history: Tensor, future: Tensor) -> Tensor:
        _, memory = self.gru(history)
        states, _ = self.gru(future, memory)
        return future[..., :2] + self.correction(states)
