from pathlib import Path

import torch
import torch.nn as nn
import yaml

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


def build_model(model_name: str, dims: dict[str, int], cfg: dict) -> nn.Module:
    """
    Fabryka modeli dla pętli treningowej, HPO i ewaluacji.
    Czyta parametry WYŁĄCZNIE jawnie z cfg['models'] (brak cichych wartości zapasowych).
    Obsługiwane nazwy: 'mlp', 'resnet', 'resnet_pca', 'gru'.
    """
    m_cfg = cfg["models"]

    if model_name == "mlp":
        c = m_cfg["mlp"]
        return F1MLP(
            in_features=dims["tab_dim"],
            hidden_dims=tuple(int(h) for h in c["hidden_dims"]),
            dropout=float(c["dropout"]),
        )

    if model_name in ("resnet", "resnet_pca"):
        c = m_cfg["tabular_resnet"]
        in_features = dims["tab_pca_dim"] if model_name == "resnet_pca" else dims["tab_dim"]
        return F1TabularResNet(
            in_features=in_features,
            hidden_dim=int(c["hidden_dim"]),
            num_blocks=int(c["num_blocks"]),
            dropout=float(c["dropout"]),
        )

    if model_name == "gru":
        c = m_cfg["battle_gru"]
        if bool(c["bidirectional"]):
            raise ValueError(
                "battle_gru.bidirectional=true jest zabronione — narusza przyczynowość pod tryb LIVE."
            )
        return F1BattleGRU(
            seq_feat_dim=dims["seq_feat_dim"],
            static_dim=dims["static_dim"],
            gru_hidden_dim=int(c["hidden_dim"]),
            gru_layers=int(c["num_layers"]),
            static_hidden_dim=int(c["static_hidden_dim"]),
            head_hidden_dim=int(c["head_hidden_dim"]),
            dropout=float(c["dropout"]),
        )

    raise ValueError(f"Nieznany model: '{model_name}'. Dozwolone: 'mlp', 'resnet', 'resnet_pca', 'gru'.")


def run_smoke_test(config_path: str = "configs/config.yaml") -> None:
    """Weryfikuje poprawność kształtów (batch z config.yaml + LIVE) dla wszystkich 4 wariantów."""
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        raise FileNotFoundError(f"Brak pliku konfiguracyjnego: {cfg_file}")

    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dims = {"tab_dim": 26, "tab_pca_dim": 20, "seq_len": 5, "seq_feat_dim": 12, "static_dim": 14}
    batch_size = int(cfg["training"]["batch_size"])

    print("\n" + "=" * 76)
    print(f"SMOKE TEST PAKIETU ARCHITEKTUR (konfiguracja z: {config_path})")
    print(f"batch_size z YAML: {batch_size} | models: {cfg['models']}")
    print("=" * 76)

    for name in ["mlp", "resnet", "resnet_pca", "gru"]:
        model = build_model(name, dims, cfg)
        n_params = count_parameters(model)

        # Tryb treningowy (batch_size z config.yaml)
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

    print("=" * 76 + "\n")


if __name__ == "__main__":
    run_smoke_test()