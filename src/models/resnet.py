import torch
import torch.nn as nn


class TabularResBlock(nn.Module):
    """
    Pojedynczy blok rezydualny dla danych tabelarycznych (Gorishniy et al., 2021):
    x -> [BN -> Linear -> GELU -> Dropout -> Linear -> Dropout] + x
    """

    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class F1TabularResNet(nn.Module):
    """
    Sieć rezydualna (ResNet) dla danych tabelarycznych (pełne 26 cech lub wariant + PCA 20 cech).
    Zwraca surowe logity o kształcie (batch_size,).
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 128,
        num_blocks: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.input_proj = nn.Linear(in_features, hidden_dim)
        self.blocks = nn.ModuleList([
            TabularResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)
        ])
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.head(h).squeeze(-1)