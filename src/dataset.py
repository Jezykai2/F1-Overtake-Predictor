import argparse
from pathlib import Path
from typing import Sequence, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import yaml


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class F1TabularDataset(Dataset):
    """Dataset PyTorch dla modeli tabelarycznych: F1MLP, F1TabularResNet i ResNet + PCA."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


class F1SequenceDataset(Dataset):
    """Dataset PyTorch dla modelu sekwencyjnego F1BattleGRU (okno 5 okrążeń + kontekst statyczny)."""

    def __init__(self, X_seq: np.ndarray, X_static: np.ndarray, y: np.ndarray):
        self.X_seq = torch.tensor(X_seq, dtype=torch.float32)
        self.X_static = torch.tensor(X_static, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X_seq[idx], self.X_static[idx], self.y[idx]


def load_dataset_arrays(cfg: dict, mode: str = "full") -> dict[str, np.ndarray]:
    """Wczytuje wszystkie gotowe macierze z pliku dataset_{mode}.npz."""
    npz_path = Path(cfg["paths"]["processed_dir"]) / f"dataset_{mode}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Brak pliku {npz_path}. Uruchom najpierw: python src/features.py --mode {mode}"
        )
    with np.load(npz_path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def get_input_dims(arrays: dict[str, np.ndarray]) -> dict[str, int]:
    """Zwraca wymiary wejściowe wszystkich macierzy (do automatycznej inicjalizacji sieci w models.py)."""
    return {
        "tab_dim": int(arrays["X_tab"].shape[1]),
        "tab_pca_dim": int(arrays["X_tab_pca"].shape[1]),
        "seq_len": int(arrays["X_seq"].shape[1]),
        "seq_feat_dim": int(arrays["X_seq"].shape[2]),
        "static_dim": int(arrays["X_static"].shape[1]),
    }


def compute_pos_weight(arrays: dict[str, np.ndarray], splits: Union[str, Sequence[str]] = "train") -> float:
    """Oblicza pos_weight = N_neg / N_pos wyłącznie dla wskazanego podzbioru treningowego."""
    split_list = [splits] if isinstance(splits, str) else list(splits)
    mask = np.isin(arrays["split"], split_list)
    y_sub = arrays["y"][mask]
    n_pos = int((y_sub == 1).sum())
    n_neg = int((y_sub == 0).sum())
    if n_pos == 0:
        raise ValueError(f"Brak próbek pozytywnych (y=1) w podzbiorze {split_list}!")
    return float(n_neg / n_pos)


def create_dataloader(
    arrays: dict[str, np.ndarray],
    splits: Union[str, Sequence[str]],
    dataset_type: str = "tab",
    batch_size: int = 128,
    shuffle: bool = False,
    seed: int = 42,
) -> DataLoader:
    """
    Tworzy pojedynczy DataLoader dla wybranego podzbioru (lub listy podzbiorów, np. ['ood_adapt', 'ood_eval']).
    dataset_type: 'tab' (MLP/ResNet) | 'tab_pca' (ResNet+PCA) | 'seq' (BattleGRU)
    """
    split_list = [splits] if isinstance(splits, str) else list(splits)
    mask = np.isin(arrays["split"], split_list)
    if mask.sum() == 0:
        raise ValueError(f"Brak próbek dla podzbioru: {split_list}")

    y_sub = arrays["y"][mask]

    if dataset_type == "tab":
        ds = F1TabularDataset(arrays["X_tab"][mask], y_sub)
    elif dataset_type == "tab_pca":
        ds = F1TabularDataset(arrays["X_tab_pca"][mask], y_sub)
    elif dataset_type == "seq":
        ds = F1SequenceDataset(arrays["X_seq"][mask], arrays["X_static"][mask], y_sub)
    else:
        raise ValueError(f"Nieznany dataset_type='{dataset_type}'. Dozwolone: 'tab', 'tab_pca', 'seq'.")

    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)

    # Zabezpieczenie dla BatchNorm: nigdy nie dopuszczamy do 1-elementowego ostatniego batcha w treningu
    drop_last = bool(shuffle and len(ds) > batch_size and (len(ds) % batch_size == 1))

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        generator=generator,
    )


def build_dataloaders(
    cfg: dict,
    dataset_type: str = "tab",
    mode: str = "full",
    batch_size: int | None = None,
    seed: int | None = None,
) -> tuple[dict[str, DataLoader], dict[str, int], float]:
    """
    Zwraca komplet DataLoaderów dla całego eksperymentu, słownik wymiarów wejścia
    oraz pos_weight policzone ściśle na zbiorze 'train'.
    """
    arrays = load_dataset_arrays(cfg, mode=mode)
    bs = int(batch_size or cfg.get("training", {}).get("batch_size", 128))
    sd = int(seed if seed is not None else cfg["project"]["seed"])

    loaders = {
        "train": create_dataloader(arrays, "train", dataset_type, batch_size=bs, shuffle=True, seed=sd),
        "val": create_dataloader(arrays, "val", dataset_type, batch_size=bs, shuffle=False),
        "test_id": create_dataloader(arrays, "test_id", dataset_type, batch_size=bs, shuffle=False),
        "ood_adapt": create_dataloader(arrays, "ood_adapt", dataset_type, batch_size=bs, shuffle=True, seed=sd),
        "ood_eval": create_dataloader(arrays, "ood_eval", dataset_type, batch_size=bs, shuffle=False),
        "test_ood_full": create_dataloader(
            arrays, ["ood_adapt", "ood_eval"], dataset_type, batch_size=bs, shuffle=False
        ),
    }

    dims = get_input_dims(arrays)
    pos_weight = compute_pos_weight(arrays, splits="train")
    return loaders, dims, pos_weight


def main():
    parser = argparse.ArgumentParser(description="Smoke test klas PyTorch Dataset i DataLoader.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    args = parser.parse_args()

    cfg = load_config(args.config)

    print("\n" + "=" * 72)
    print("SMOKE TEST PYTORCH DATALOADERÓW")
    print("=" * 72)

    for ds_type in ["tab", "tab_pca", "seq"]:
        loaders, dims, pos_weight = build_dataloaders(cfg, dataset_type=ds_type, mode=args.mode)
        batch = next(iter(loaders["train"]))

        if ds_type == "seq":
            x_seq, x_stat, y = batch
            assert not torch.isnan(x_seq).any() and not torch.isnan(x_stat).any()
            print(
                f"[{ds_type:7s}] train batch -> X_seq: {tuple(x_seq.shape)}, "
                f"X_static: {tuple(x_stat.shape)}, y: {tuple(y.shape)} (y=1 w batchu: {int(y.sum().item())})"
            )
        else:
            x, y = batch
            assert not torch.isnan(x).any()
            print(
                f"[{ds_type:7s}] train batch -> X: {tuple(x.shape)}, "
                f"y: {tuple(y.shape)} (y=1 w batchu: {int(y.sum().item())})"
            )

    print("-" * 72)
    print("Liczba próbek w podzbiorach (DataLoadery):")
    for name, loader in loaders.items():
        print(f"  {name:14s}: {len(loader.dataset):5d} próbek ({len(loader):3d} batchy)")
    print(f"Wymiary wejścia : {dims}")
    print(f"pos_weight      : {pos_weight:.2f}")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()