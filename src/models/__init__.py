import torch
import torch.nn as nn

from .gru import F1BattleGRU
from .mlp import F1MLP
from .resnet import F1TabularResNet, TabularResBlock

__all__ = [
    "F1MLP",
    "TabularResBlock",
    "F1TabularResNet",
    "F1BattleGRU",
    "count_parameters",
    "build_model",
    "run_smoke_test",
]


def count_parameters(model: nn.Module) -> int:
    """Zwraca liczbę trenowalnych parametrów (wag i biasów) modelu."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(model_name: str, dims: dict[str, int], cfg: dict | None = None) -> nn.Module:
    """
    Fabryka modeli dla całej pętli treningowej i ewaluacyjnej.
    Obsługiwane nazwy: 'mlp', 'resnet', 'resnet_pca', 'gru'.
    """
    m_cfg = (cfg or {}).get("models", {})
    dropout = float(m_cfg.get("dropout", 0.25))

    if model_name == "mlp":
        hidden_dims = tuple(m_cfg.get("mlp_hidden_dims", [128, 64]))
        return F1MLP(in_features=dims["tab_dim"], hidden_dims=hidden_dims, dropout=dropout)

    if model_name == "resnet":
        return F1TabularResNet(
            in_features=dims["tab_dim"],
            hidden_dim=int(m_cfg.get("resnet_hidden_dim", 128)),
            num_blocks=int(m_cfg.get("resnet_blocks", 2)),
            dropout=dropout,
        )

    if model_name == "resnet_pca":
        return F1TabularResNet(
            in_features=dims["tab_pca_dim"],
            hidden_dim=int(m_cfg.get("resnet_hidden_dim", 128)),
            num_blocks=int(m_cfg.get("resnet_blocks", 2)),
            dropout=dropout,
        )

    if model_name == "gru":
        return F1BattleGRU(
            seq_feat_dim=dims["seq_feat_dim"],
            static_dim=dims["static_dim"],
            gru_hidden_dim=int(m_cfg.get("gru_hidden_dim", 64)),
            gru_layers=int(m_cfg.get("gru_layers", 2)),
            static_hidden_dim=int(m_cfg.get("static_hidden_dim", 32)),
            head_hidden_dim=int(m_cfg.get("head_hidden_dim", 64)),
            dropout=dropout,
        )

    raise ValueError(f"Nieznany model: '{model_name}'. Dozwolone: 'mlp', 'resnet', 'resnet_pca', 'gru'.")


def run_smoke_test() -> None:
    """Weryfikuje poprawność kształtów wyjściowych (tryb batch i LIVE) dla wszystkich 4 wariantów."""
    dims = {"tab_dim": 26, "tab_pca_dim": 20, "seq_len": 5, "seq_feat_dim": 12, "static_dim": 14}
    batch_size = 32

    print("\n" + "=" * 72)
    print("SMOKE TEST PAKIETU ARCHITEKTUR (src/models/)")
    print("=" * 72)

    for name in ["mlp", "resnet", "resnet_pca", "gru"]:
        model = build_model(name, dims)
        n_params = count_parameters(model)

        # Tryb treningowy (batch_size=32)
        model.train()
        if name == "gru":
            out_train = model(
                torch.randn(batch_size, dims["seq_len"], dims["seq_feat_dim"]),
                torch.randn(batch_size, dims["static_dim"]),
            )
        else:
            in_dim = dims["tab_pca_dim"] if name == "resnet_pca" else dims["tab_dim"]
            out_train = model(torch.randn(batch_size, in_dim))

        assert out_train.shape == (batch_size,), f"Zły kształt wyjścia dla {name}: {out_train.shape}"
        assert not torch.isnan(out_train).any(), f"Wykryto NaN na wyjściu modelu {name}!"

        # Tryb inferencji LIVE (batch_size=1)
        model.eval()
        with torch.no_grad():
            if name == "gru":
                out_live = model(
                    torch.randn(1, dims["seq_len"], dims["seq_feat_dim"]),
                    torch.randn(1, dims["static_dim"]),
                )
            else:
                in_dim = dims["tab_pca_dim"] if name == "resnet_pca" else dims["tab_dim"]
                out_live = model(torch.randn(1, in_dim))

        assert out_live.shape == (1,), f"Zły kształt wyjścia LIVE dla {name}: {out_live.shape}"
        print(
            f"[{name:10s}] parametry: {n_params:6,d} | "
            f"wyjście train: {tuple(out_train.shape)} | LIVE: {tuple(out_live.shape)} -> OK"
        )

    print("=" * 72 + "\n")


if __name__ == "__main__":
    run_smoke_test()