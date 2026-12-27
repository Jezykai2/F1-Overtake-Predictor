import torch
import torch.nn as nn


class F1BattleGRU(nn.Module):
    """
    Hybrydowa sieć sekwencyjno-kontekstowa:
      - gałąź GRU przetwarza okno 5 ostatnich okrążeń [t-4 .. t] o kształcie (B, 5, 12),
      - gałąź statyczna przetwarza kontekst toru, kwalifikacji i formy (B, 14),
      - głowica fuzyjna łączy obie reprezentacje i zwraca surowe logity (B,).
    """

    def __init__(
        self,
        seq_feat_dim: int,
        static_dim: int,
        gru_hidden_dim: int = 64,
        gru_layers: int = 2,
        static_hidden_dim: int = 32,
        head_hidden_dim: int = 64,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=seq_feat_dim,
            hidden_size=gru_hidden_dim,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.seq_norm = nn.LayerNorm(gru_hidden_dim)

        self.static_encoder = nn.Sequential(
            nn.Linear(static_dim, static_hidden_dim),
            nn.BatchNorm1d(static_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.fusion_head = nn.Sequential(
            nn.Linear(gru_hidden_dim + static_hidden_dim, head_hidden_dim),
            nn.BatchNorm1d(head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, 1),
        )

    def forward(self, x_seq: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        # h_n ma kształt (gru_layers, B, gru_hidden_dim) — bierzemy stan ostatniej warstwy w kroku t
        _, h_n = self.gru(x_seq)
        seq_repr = self.seq_norm(h_n[-1])
        static_repr = self.static_encoder(x_static)
        fused = torch.cat([seq_repr, static_repr], dim=1)
        return self.fusion_head(fused).squeeze(-1)