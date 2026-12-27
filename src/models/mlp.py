import torch
import torch.nn as nn


class F1MLP(nn.Module):
    """
    Bazowy wielowarstwowy perceptron (MLP) dla danych tabelarycznych z bieżącego okrążenia t.
    Zwraca surowe logity o kształcie (batch_size,).
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.25,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = in_features

        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)