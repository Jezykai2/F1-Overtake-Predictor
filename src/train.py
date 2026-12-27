import argparse
import copy
import json
import logging
import random
import sys
import time
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn

# Zapewnia poprawne importy niezależnie od tego, czy uruchomisz `python src/train.py`, czy `python -m src.train`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import build_dataloaders, load_config
from src.models import build_model, count_parameters


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

MODEL_TO_DATASET_TYPE = {
    "mlp": "tab",
    "resnet": "tab",
    "resnet_pca": "tab_pca",
    "gru": "seq",
}


def set_seed(seed: int) -> None:
    """Ustawia deterministyczne ziarno losowości dla Pythona, NumPy i PyTorcha."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def forward_batch(
    model: nn.Module,
    batch: tuple[torch.Tensor, ...],
    dataset_type: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Przepuszcza pojedynczy batch przez model tabelaryczny albo sekwencyjny GRU."""
    if dataset_type == "seq":
        x_seq, x_static, y = batch
        logits = model(x_seq.to(device), x_static.to(device))
    else:
        x, y = batch
        logits = model(x.to(device))
    return logits, y.to(device)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Oblicza zestaw metryk klasyfikacji binarnej dla podanego progu."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def find_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    low: float = 0.10,
    high: float = 0.90,
    steps: int = 161,
) -> tuple[float, float]:
    """Szuka wyłącznie na zbiorze 'val' progu maksymalizującego F1 dla klasy pozytywnej (y=1)."""
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(low, high, steps):
        score = f1_score(y_true, (y_prob >= thr).astype(np.int64), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_thr = float(thr)
    return round(best_thr, 4), best_f1


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    dataset_type: str,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Ewaluacja bez liczenia gradientów: zwraca (średnia strata, y_true, y_prob)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets = []
    all_probs = []

    for batch in loader:
        logits, y = forward_batch(model, batch, dataset_type, device)
        loss = criterion(logits, y)
        bs = y.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        all_targets.append(y.cpu().numpy())
        all_probs.append(torch.sigmoid(logits).cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1)
    y_true = np.concatenate(all_targets).astype(np.int64)
    y_prob = np.concatenate(all_probs)
    return avg_loss, y_true, y_prob


def train_single_run(
    model_name: str,
    cfg: dict,
    seed: int,
    mode: str = "full",
    save_artifacts: bool = True,
    tag: str = "",
    verbose: bool = True,
) -> dict:
    """
    Trenuje pojedynczy model na wskazanym seedzie (WYŁĄCZNIE train + val).
    Funkcja przystosowana również do wywołań z src/hpo.py (save_artifacts=False).
    """
    set_seed(seed)
    device = get_device()
    dataset_type = MODEL_TO_DATASET_TYPE[model_name]

    t_cfg = cfg["training"]
    batch_size = int(t_cfg["batch_size"])
    max_epochs = int(t_cfg["max_epochs"])
    patience = int(t_cfg["early_stopping_patience"])
    lr = float(t_cfg["learning_rate"])
    weight_decay = float(t_cfg["weight_decay"])
    sched_factor = float(t_cfg["lr_scheduler_factor"])
    sched_patience = int(t_cfg["lr_scheduler_patience"])
    grad_clip = float(t_cfg["grad_clip_norm"])
    scheduler_type = str(t_cfg.get("scheduler_type", "plateau"))
    pos_weight_power = float(t_cfg.get("pos_weight_power", 1.0))

    loaders, dims, raw_pos_weight = build_dataloaders(
        cfg, dataset_type=dataset_type, mode=mode, batch_size=batch_size, seed=seed
    )
    pos_weight = float(raw_pos_weight ** pos_weight_power)
    model = build_model(model_name, dims, cfg).to(device)
    n_params = count_parameters(model)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs, eta_min=lr * 0.01
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=sched_factor, patience=sched_patience
        )

    history = {
        "epoch": [],
        "lr": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_pr_auc": [],
        "val_roc_auc": [],
        "val_f1_05": [],
    }

    best_pr_auc = -1.0
    best_epoch = 0
    best_state_dict = None
    no_improve = 0
    start_time = time.time()

    for epoch in range(1, max_epochs + 1):
        # --- Epoka treningowa ---
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for batch in loaders["train"]:
            optimizer.zero_grad()
            logits, y = forward_batch(model, batch, dataset_type, device)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            bs = y.size(0)
            train_loss_sum += loss.item() * bs
            preds = (torch.sigmoid(logits) >= 0.5).float()
            train_correct += int((preds == y).sum().item())
            train_total += bs

        train_loss = train_loss_sum / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        # --- Walidacja na podzbiorze 'val' ---
        val_loss, y_val, prob_val = evaluate_loader(
            model, loaders["val"], criterion, dataset_type, device
        )
        val_metrics_05 = compute_metrics(y_val, prob_val, threshold=0.5)
        current_lr = float(optimizer.param_groups[0]["lr"])

        history["epoch"].append(epoch)
        history["lr"].append(current_lr)
        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_metrics_05["accuracy"], 5))
        history["val_pr_auc"].append(round(val_metrics_05["pr_auc"], 5))
        history["val_roc_auc"].append(round(val_metrics_05["roc_auc"], 5))
        history["val_f1_05"].append(round(val_metrics_05["f1"], 5))

        if scheduler_type == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_metrics_05["pr_auc"])

        if val_metrics_05["pr_auc"] > best_pr_auc + 1e-5:
            best_pr_auc = val_metrics_05["pr_auc"]
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    elapsed_s = time.time() - start_time

    # Przywracamy najlepszą epokę i dobieramy optymalny próg decyzyjny WYŁĄCZNIE na 'val'
    model.load_state_dict(best_state_dict)
    best_val_loss, y_val, prob_val = evaluate_loader(
        model, loaders["val"], criterion, dataset_type, device
    )
    best_threshold, _ = find_best_threshold(y_val, prob_val)
    best_val_metrics = compute_metrics(y_val, prob_val, threshold=best_threshold)
    best_val_metrics["loss"] = float(best_val_loss)

    if verbose:
        logger.info(
            f"[{model_name:10s} | seed={seed:3d}] "
            f"ep={best_epoch:2d}/{len(history['epoch']):2d} ({elapsed_s:4.1f}s) | "
            f"val PR-AUC={best_val_metrics['pr_auc']:.4f} | "
            f"ROC-AUC={best_val_metrics['roc_auc']:.4f} | "
            f"F1={best_val_metrics['f1']:.4f} (thr={best_threshold:.2f}) | "
            f"Acc={best_val_metrics['accuracy']:.4f}"
        )

    suffix = f"_{tag}" if tag else ""
    if save_artifacts:
        results_dir = Path(cfg["paths"]["results_dir"])
        ckpt_dir = results_dir / "checkpoints"
        metrics_dir = results_dir / "metrics"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)

        ckpt_path = ckpt_dir / f"{model_name}{suffix}_seed{seed}.pt"
        torch.save(
            {
                "model_name": model_name,
                "dataset_type": dataset_type,
                "seed": seed,
                "tag": tag,
                "dims": dims,
                "n_params": n_params,
                "model_config": copy.deepcopy(cfg["models"]),
                "training_config": copy.deepcopy(cfg["training"]),
                "pos_weight": pos_weight,
                "best_epoch": best_epoch,
                "best_threshold": best_threshold,
                "val_metrics": best_val_metrics,
                "state_dict": best_state_dict,
            },
            ckpt_path,
        )

        hist_path = metrics_dir / f"history_{model_name}{suffix}_seed{seed}.json"
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model_name": model_name,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_threshold": best_threshold,
                    "val_metrics": best_val_metrics,
                    "history": history,
                },
                f,
                indent=2,
            )

    return {
        "model_name": model_name,
        "seed": seed,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "epochs_run": len(history["epoch"]),
        "elapsed_s": round(elapsed_s, 2),
        "best_threshold": best_threshold,
        "val_metrics": best_val_metrics,
        "history": history,
    }


def plot_training_curves(all_runs: list[dict], out_path: Path) -> None:
    """Rysuje uśrednione (lub dla pierwszego seeda) krzywe Train/Val Loss oraz Val PR-AUC dla 4 modeli."""
    models_order = []
    for r in all_runs:
        if r["model_name"] not in models_order:
            models_order.append(r["model_name"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=180)
    colors = {
        "mlp": "#1f77b4",
        "resnet": "#ff7f0e",
        "resnet_pca": "#2ca02c",
        "gru": "#d62728",
    }

    for m_name in models_order:
        # Bierzemy przebieg pierwszego seeda dla czytelności linii + pionowy znacznik najlepszej epoki
        run = next(r for r in all_runs if r["model_name"] == m_name)
        hist = run["history"]
        epochs = hist["epoch"]
        c = colors.get(m_name, None)

        axes[0].plot(epochs, hist["train_loss"], linestyle="--", alpha=0.55, color=c, label=f"{m_name} train")
        axes[0].plot(epochs, hist["val_loss"], linewidth=2.0, color=c, label=f"{m_name} val")
        axes[1].plot(epochs, hist["val_pr_auc"], linewidth=2.0, color=c, label=f"{m_name} (best ep {run['best_epoch']})")

    axes[0].set_title("Train vs. Val Loss (BCEWithLogits)")
    axes[0].set_xlabel("Epoka")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2)

    axes[1].set_title("Val PR-AUC w trakcie treningu (selekcja modelu)")
    axes[1].set_xlabel("Epoka")
    axes[1].set_ylabel("PR-AUC")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    logger.info(f"Zapisano wykres krzywych uczenia do: {out_path}")


def summarize_val_results(all_runs: list[dict], out_dir: Path, tag: str = "") -> pd.DataFrame:
    """Tworzy tabelę porównawczą na zbiorze 'val' (średnia ± SD po seedach)."""
    rows = []
    for r in all_runs:
        m = r["val_metrics"]
        rows.append({
            "model": r["model_name"],
            "seed": r["seed"],
            "n_params": r["n_params"],
            "best_epoch": r["best_epoch"],
            "best_thr": r["best_threshold"],
            "val_pr_auc": m["pr_auc"],
            "val_roc_auc": m["roc_auc"],
            "val_f1": m["f1"],
            "val_macro_f1": m["macro_f1"],
            "val_precision": m["precision"],
            "val_recall": m["recall"],
            "val_acc": m["accuracy"],
            "val_loss": m["loss"],
        })

    df_raw = pd.DataFrame(rows)
    summary_rows = []
    for model_name, grp in df_raw.groupby("model", sort=False):
        def fmt(col: str) -> str:
            if len(grp) > 1:
                return f"{grp[col].mean():.4f} ± {grp[col].std(ddof=1):.4f}"
            return f"{grp[col].mean():.4f}"

        summary_rows.append({
            "model": model_name,
            "params": int(grp["n_params"].iloc[0]),
            "val_pr_auc": fmt("val_pr_auc"),
            "val_roc_auc": fmt("val_roc_auc"),
            "val_f1": fmt("val_f1"),
            "val_macro_f1": fmt("val_macro_f1"),
            "val_acc": fmt("val_acc"),
            "mean_thr": round(float(grp["best_thr"].mean()), 3),
            "_sort_pr_auc": float(grp["val_pr_auc"].mean()),
        })

    df_summary = (
        pd.DataFrame(summary_rows)
        .sort_values("_sort_pr_auc", ascending=False)
        .drop(columns=["_sort_pr_auc"])
        .reset_index(drop=True)
    )

    suffix = f"_{tag}" if tag else ""
    out_dir.mkdir(parents=True, exist_ok=True)
    df_raw.to_csv(out_dir / f"val_runs{suffix}.csv", index=False)
    df_summary.to_csv(out_dir / f"val_summary{suffix}.csv", index=False)
    return df_summary


def main():
    parser = argparse.ArgumentParser(description="Etap 3: trening multi-seed wszystkich 4 modeli PyTorch (tylko train/val).")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["mlp", "resnet", "resnet_pca", "gru"],
        choices=["mlp", "resnet", "resnet_pca", "gru"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Nadpisz seedy (domyślnie z config.yaml)")
    parser.add_argument("--tag", default="", help="Opcjonalny dopisek do nazw plików (np. 'hpo')")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seeds = args.seeds if args.seeds is not None else [int(s) for s in cfg["project"]["multi_seeds"]]
    device = get_device()

    logger.info("=" * 78)
    logger.info(f"START TRENINGU | urządzenie: {device} | modele: {args.models} | seedy: {seeds}")
    logger.info(f"Parametry z YAML -> batch_size={cfg['training']['batch_size']}, "
                f"lr={cfg['training']['learning_rate']}, wd={cfg['training']['weight_decay']}, "
                f"max_epochs={cfg['training']['max_epochs']}, patience={cfg['training']['early_stopping_patience']}")
    logger.info("=" * 78)

    all_runs = []
    for model_name in args.models:
        for seed in seeds:
            run_info = train_single_run(
                model_name=model_name,
                cfg=cfg,
                seed=seed,
                mode=args.mode,
                save_artifacts=True,
                tag=args.tag,
                verbose=True,
            )
            all_runs.append(run_info)

    results_dir = Path(cfg["paths"]["results_dir"])
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_tag = f"{args.tag}_{run_ts}" if args.tag else run_ts

    df_summary = summarize_val_results(all_runs, results_dir / "metrics", tag=report_tag)
    plot_training_curves(all_runs, results_dir / "figures" / f"train_val_curves_{report_tag}.png")

    print("\n" + "=" * 90)
    print("PODSUMOWANIE WALIDACJI (VAL: 2025 R4 -> R13) — POSORTOWANE WG PR-AUC")
    print("=" * 90)
    print(df_summary.to_string(index=False))
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()