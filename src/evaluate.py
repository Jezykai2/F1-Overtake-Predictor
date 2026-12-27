import argparse
import copy
from datetime import datetime
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import load_config
from src.models import build_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

MODEL_CONFIG_KEYS = {
    "mlp": "mlp",
    "resnet": "tabular_resnet",
    "resnet_pca": "tabular_resnet",
    "gru": "battle_gru",
}

MODEL_DISPLAY = {
    "gru": "F1BattleGRU (5-lap seq)",
    "resnet_pca": "ResNet + PCA",
    "resnet": "Tabular ResNet",
    "mlp": "MLP",
}

MODEL_COLORS = {
    "gru": "#d62728",
    "resnet_pca": "#2ca02c",
    "resnet": "#ff7f0e",
    "mlp": "#1f77b4",
}


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) w n_bins równych przedziałach [0, 1]."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            acc_bin = float(np.mean(y_true[mask]))
            conf_bin = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_all_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Oblicza pełen zestaw metryk dyskryminacyjnych i kalibracyjnych przy zamrożonym progu."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": compute_ece(y_true, y_prob, n_bins=10),
    }


def build_eval_cfg_from_ckpt(base_cfg: dict, ckpt: dict) -> dict:
    """Odtwarza konfigurację modelu dokładnie na podstawie zapisanego checkpointu .pt."""
    cfg = copy.deepcopy(base_cfg)
    model_name = ckpt["model_name"]
    mc = ckpt.get("model_config")
    if isinstance(mc, dict):
        if any(k in mc for k in ("mlp", "tabular_resnet", "battle_gru")):
            cfg["models"].update(mc)
        else:
            cfg["models"][MODEL_CONFIG_KEYS[model_name]] = mc
    return cfg


def build_split_loader(npz_data: dict, split_name: str, dataset_type: str, batch_size: int = 512) -> tuple[DataLoader, np.ndarray]:
    """Tworzy deterministyczny DataLoader (shuffle=False) zachowujący dokładną kolejność wierszy."""
    mask = npz_data["split"] == split_name
    y = npz_data["y"][mask].astype(np.int64)

    if dataset_type == "seq":
        x_seq = torch.from_numpy(npz_data["X_seq"][mask].astype(np.float32))
        x_stat = torch.from_numpy(npz_data["X_static"][mask].astype(np.float32))
        ds = TensorDataset(x_seq, x_stat)
    elif dataset_type in ("tab_pca", "pca"):
        x_tab = torch.from_numpy(npz_data["X_tab_pca"][mask].astype(np.float32))
        ds = TensorDataset(x_tab)
    elif dataset_type == "tab":
        x_tab = torch.from_numpy(npz_data["X_tab"][mask].astype(np.float32))
        ds = TensorDataset(x_tab)
    else:
        raise ValueError(f"Nieznany dataset_type: {dataset_type}")

    return DataLoader(ds, batch_size=batch_size, shuffle=False), y


@torch.no_grad()
def predict_proba(model: torch.nn.Module, loader: DataLoader, dataset_type: str, device: torch.device) -> np.ndarray:
    """Zwraca wektor prawdopodobieństw P(y=1) dla całego zbioru."""
    model.eval()
    probs_list = []
    for batch in loader:
        if dataset_type == "seq":
            x_seq, x_stat = batch[0].to(device), batch[1].to(device)
            logits = model(x_seq, x_stat)
        else:
            x = batch[0].to(device)
            logits = model(x)
        probs = torch.sigmoid(logits.view(-1)).cpu().numpy()
        probs_list.append(probs)
    return np.concatenate(probs_list, axis=0)


def paired_bootstrap_pr_auc(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """
    Sparowany test bootstrapowy dla różnicy PR-AUC (model A - model B).
    Zwraca obserwowaną różnicę, 95% CI oraz dwustronne p-value.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    obs_a = float(average_precision_score(y_true, probs_a))
    obs_b = float(average_precision_score(y_true, probs_b))
    obs_diff = obs_a - obs_b

    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            diffs[i] = obs_diff
            continue
        diffs[i] = average_precision_score(yb, probs_a[idx]) - average_precision_score(yb, probs_b[idx])

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    # Dwustronne p-value z rozkładu bootstrapowego
    p_pos = float(np.mean(diffs <= 0.0))
    p_neg = float(np.mean(diffs >= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))

    return {
        "pr_auc_a": obs_a,
        "pr_auc_b": obs_b,
        "delta": obs_diff,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "p_value": p_val,
    }


def format_mean_std(vals: list[float]) -> str:
    if len(vals) == 1:
        return f"{vals[0]:.4f}"
    return f"{np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}"


def plot_pr_roc_curves(
    y_by_split: dict[str, np.ndarray],
    ens_probs: dict[tuple[str, str, str], np.ndarray],
    models: list[str],
    variant: str,
    save_path: Path,
) -> None:
    """Rysuje siatkę 2x2: krzywe PR (góra) i ROC (dół) dla test_id (lewa) oraz ood_eval (prawa)."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    split_titles = [
        ("test_id", "Test In-Distribution (2025 R14–R24)"),
        ("ood_eval", "Test OOD — Nowe Przepisy (2026)"),
    ]

    for col, (split_name, title) in enumerate(split_titles):
        y_true = y_by_split[split_name]
        prevalence = float(np.mean(y_true))

        # Górny wiersz: PR Curve
        ax_pr = axes[0, col]
        for m in models:
            key = (m, variant, split_name)
            if key not in ens_probs:
                continue
            p = ens_probs[key]
            prec, rec, _ = precision_recall_curve(y_true, p)
            ap = average_precision_score(y_true, p)
            ax_pr.plot(rec, prec, lw=2.2, color=MODEL_COLORS[m], label=f"{MODEL_DISPLAY[m]} (AP={ap:.4f})")

        ax_pr.axhline(prevalence, ls="--", color="gray", lw=1.2, label=f"Losowy klasyfikator ({prevalence:.3f})")
        ax_pr.set_title(f"Krzywa Precision–Recall | {title}", fontsize=11, fontweight="bold")
        ax_pr.set_xlabel("Recall (Czułość)")
        ax_pr.set_ylabel("Precision (Precyzja)")
        ax_pr.set_xlim(0, 1)
        ax_pr.set_ylim(0, 1.02)
        ax_pr.grid(alpha=0.3)
        ax_pr.legend(loc="lower left", fontsize=8.5)

        # Dolny wiersz: ROC Curve
        ax_roc = axes[1, col]
        for m in models:
            key = (m, variant, split_name)
            if key not in ens_probs:
                continue
            p = ens_probs[key]
            fpr, tpr, _ = roc_curve(y_true, p)
            auc = roc_auc_score(y_true, p)
            ax_roc.plot(fpr, tpr, lw=2.2, color=MODEL_COLORS[m], label=f"{MODEL_DISPLAY[m]} (AUC={auc:.4f})")

        ax_roc.plot([0, 1], [0, 1], ls="--", color="gray", lw=1.2)
        ax_roc.set_title(f"Krzywa ROC | {title}", fontsize=11, fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_xlim(0, 1)
        ax_roc.set_ylim(0, 1.02)
        ax_roc.grid(alpha=0.3)
        ax_roc.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)
    logger.info(f"Zapisano wykres krzywych PR/ROC: {save_path}")


def plot_id_vs_ood_bars(df_runs: pd.DataFrame, models: list[str], variant: str, save_path: Path) -> None:
    """Wykres słupkowy z błędami (± SD z 3 seedów): Val vs Test ID (2025) vs OOD (2026)."""
    sub = df_runs[df_runs["variant"] == variant]
    splits = [("val", "Val (2025 R4–13)", "#4c72b0"), ("test_id", "Test ID (2025 R14–24)", "#55a868"), ("ood_eval", "Test OOD (2026)", "#c44e52")]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    metrics = [("pr_auc", "PR-AUC (metryka główna)"), ("macro_f1", "Macro F1 (zamrożony próg z Val)")]

    x = np.arange(len(models))
    width = 0.25

    for ax, (metric, title) in zip(axes, metrics):
        for idx, (sp_key, sp_label, color) in enumerate(splits):
            means, stds = [], []
            for m in models:
                vals = sub[(sub["model"] == m) & (sub["split"] == sp_key)][metric].values
                means.append(float(np.mean(vals)) if len(vals) else 0.0)
                stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            offset = (idx - 1) * width
            bars = ax.bar(x + offset, means, width, yerr=stds, capsize=4, label=sp_label, color=color, alpha=0.9)
            for b, val in zip(bars, means):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_DISPLAY[m] for m in models], rotation=12, ha="right", fontsize=9)
        ax.set_ylim(0.45, 0.90)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)
    logger.info(f"Zapisano wykres degradacji ID -> OOD: {save_path}")


def plot_calibration_and_cm(
    y_by_split: dict[str, np.ndarray],
    ens_probs: dict[tuple[str, str, str], np.ndarray],
    ens_thrs: dict[tuple[str, str], float],
    models: list[str],
    winner_model: str,
    variant: str,
    save_path: Path,
) -> None:
    """Góra: wykresy kalibracji (Reliability Diagram). Dół: macierze pomyłek zwycięzcy."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5))
    split_titles = [
        ("test_id", "Test ID (2025 R14–R24)"),
        ("ood_eval", "Test OOD (2026)"),
    ]

    for col, (split_name, title) in enumerate(split_titles):
        y_true = y_by_split[split_name]

        # Kalibracja
        ax_cal = axes[0, col]
        ax_cal.plot([0, 1], [0, 1], ls="--", color="black", lw=1.2, label="Idealna kalibracja")
        for m in models:
            key = (m, variant, split_name)
            if key not in ens_probs:
                continue
            p = ens_probs[key]
            frac_pos, mean_pred = calibration_curve(y_true, p, n_bins=10, strategy="uniform")
            ece = compute_ece(y_true, p)
            brier = brier_score_loss(y_true, p)
            ax_cal.plot(
                mean_pred, frac_pos, marker="o", lw=2.0, color=MODEL_COLORS[m],
                label=f"{MODEL_DISPLAY[m]} (ECE={ece:.3f}, Brier={brier:.3f})"
            )
        ax_cal.set_title(f"Kalibracja prawdopodobieństw | {title}", fontsize=11, fontweight="bold")
        ax_cal.set_xlabel("Średnie przewidywane prawdopodobieństwo")
        ax_cal.set_ylabel("Rzeczywista częstość wyprzedzeń")
        ax_cal.grid(alpha=0.3)
        ax_cal.legend(loc="upper left", fontsize=8)

        # Macierz pomyłek dla zwycięskiego modelu (ensemble 3 seedów + zamrożony próg z Val)
        ax_cm = axes[1, col]
        key_w = (winner_model, variant, split_name)
        if key_w in ens_probs:
            p_w = ens_probs[key_w]
            thr = ens_thrs[(winner_model, variant)]
            y_pred = (p_w >= thr).astype(int)
            cm = confusion_matrix(y_true, y_pred)
            cm_norm = cm / cm.sum(axis=1, keepdims=True)

            im = ax_cm.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
            for i in range(2):
                for j in range(2):
                    txt_color = "white" if cm_norm[i, j] > 0.55 else "black"
                    ax_cm.text(
                        j, i, f"{cm[i, j]:,d}\n({cm_norm[i, j] * 100:.1f}%)",
                        ha="center", va="center", color=txt_color, fontsize=11, fontweight="bold"
                    )
            ax_cm.set_xticks([0, 1])
            ax_cm.set_yticks([0, 1])
            ax_cm.set_xticklabels(["Pred:\nObrona (0)", "Pred:\nWyprzedzenie (1)"])
            ax_cm.set_yticklabels(["Prawda:\nObrona (0)", "Prawda:\nWyprzedzenie (1)"])
            ax_cm.set_title(
                f"Macierz pomyłek: {MODEL_DISPLAY[winner_model]} (thr={thr:.2f})\n{title}",
                fontsize=10.5, fontweight="bold",
            )
            plt.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

        plt.tight_layout(pad=2.0, w_pad=3.0)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
    logger.info(f"Zapisano wykres kalibracji i macierzy pomyłek: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Etap 4: końcowa ewaluacja na test_id (2025) oraz OOD (2026).")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    parser.add_argument("--models", nargs="+", default=["gru", "resnet_pca", "resnet", "mlp"])
    parser.add_argument("--variants", nargs="+", default=["baseline", "hpo"], choices=["baseline", "hpo"])
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    seeds = [int(s) for s in cfg["project"]["multi_seeds"]]

    proc_dir = Path(cfg["paths"]["processed_dir"])
    npz_path = proc_dir / f"dataset_{args.mode}.npz"
    results_dir = Path(cfg["paths"]["results_dir"])
    ckpt_dir = results_dir / "checkpoints"
    metrics_dir = results_dir / "metrics"
    figures_dir = results_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    eval_splits = ["val", "test_id", "ood_eval"]

    logger.info("=" * 90)
    logger.info(f"START ETAPU 4 — EWALUACJA KOŃCOWA | urządzenie: {device} | plik danych: {npz_path.name}")
    logger.info("ZASADA ANTI-LEAKAGE: progi decyzyjne zamrożone z 'val'; split 'ood_adapt' WYŁĄCZONY z ewaluacji.")
    logger.info("=" * 90)

    npz_raw = np.load(npz_path, allow_pickle=True)
    npz_data = {k: npz_raw[k] for k in npz_raw.files}

    # Podsumowanie liczebności i balansu klas na ocenianych splitach
    y_by_split: dict[str, np.ndarray] = {}
    for sp in eval_splits:
        mask = npz_data["split"] == sp
        y_sp = npz_data["y"][mask].astype(np.int64)
        y_by_split[sp] = y_sp
        logger.info(f"  Split {sp:10s}: n={len(y_sp):5,d} | wyprzedzenia={int(y_sp.sum()):4,d} ({100 * y_sp.mean():.2f}%)")

    # Wykrycie dostępnych checkpointów i informacja o ewentualnych brakach
    missing_ckpts = []
    run_rows = []
    probs_store: dict[tuple[str, str, str], list[np.ndarray]] = {}
    thrs_store: dict[tuple[str, str], list[float]] = {}
    saved_npz_preds: dict[str, np.ndarray] = {f"y_{sp}": y_by_split[sp] for sp in eval_splits}

    # Cache DataLoaderów (per dataset_type i split)
    loader_cache: dict[tuple[str, str], DataLoader] = {}

    for variant in args.variants:
        for model_name in args.models:
            for seed in seeds:
                fname = f"{model_name}_hpo_seed{seed}.pt" if variant == "hpo" else f"{model_name}_seed{seed}.pt"
                ckpt_path = ckpt_dir / fname
                if not ckpt_path.exists():
                    missing_ckpts.append(fname)
                    continue

                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                dataset_type = str(ckpt["dataset_type"])
                frozen_thr = float(ckpt["best_threshold"])
                eval_cfg = build_eval_cfg_from_ckpt(cfg, ckpt)

                model = build_model(model_name, ckpt["dims"], eval_cfg).to(device)
                model.load_state_dict(ckpt["state_dict"])

                thrs_store.setdefault((model_name, variant), []).append(frozen_thr)

                for sp in eval_splits:
                    cache_key = (dataset_type, sp)
                    if cache_key not in loader_cache:
                        loader_cache[cache_key], _ = build_split_loader(npz_data, sp, dataset_type)

                    probs = predict_proba(model, loader_cache[cache_key], dataset_type, device)
                    metrics = compute_all_metrics(y_by_split[sp], probs, frozen_thr)

                    probs_store.setdefault((model_name, variant, sp), []).append(probs)
                    saved_npz_preds[f"probs_{model_name}_{variant}_seed{seed}_{sp}"] = probs.astype(np.float32)

                    run_rows.append({
                        "variant": variant,
                        "model": model_name,
                        "seed": seed,
                        "split": sp,
                        "params": int(ckpt["n_params"]),
                        "frozen_thr": frozen_thr,
                        **metrics,
                    })

    if missing_ckpts:
        logger.warning(f"Brakujące checkpointy ({len(missing_ckpts)}): {missing_ckpts}")

    df_runs = pd.DataFrame(run_rows)
    df_runs.to_csv(metrics_dir / f"eval_runs_{run_ts}.csv", index=False)

    # Agregacja 3 seedów (mean ± std)
    summary_rows = []
    for (variant, split_name, model_name), grp in df_runs.groupby(["variant", "split", "model"], sort=False):
        summary_rows.append({
            "variant": variant,
            "split": split_name,
            "model": model_name,
            "seeds": len(grp),
            "params": int(grp["params"].iloc[0]),
            "pr_auc": format_mean_std(grp["pr_auc"].tolist()),
            "roc_auc": format_mean_std(grp["roc_auc"].tolist()),
            "f1": format_mean_std(grp["f1"].tolist()),
            "macro_f1": format_mean_std(grp["macro_f1"].tolist()),
            "prec": format_mean_std(grp["precision"].tolist()),
            "rec": format_mean_std(grp["recall"].tolist()),
            "brier": format_mean_std(grp["brier"].tolist()),
            "ece": format_mean_std(grp["ece"].tolist()),
            "_sort_pr": float(grp["pr_auc"].mean()),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.drop(columns=["_sort_pr"]).to_csv(metrics_dir / f"eval_summary_{run_ts}.csv", index=False)

    # Wypisanie czytelnych tabel dla test_id oraz ood_eval
    for sp, title in [
        ("test_id", "WYNIKI TEST IN-DISTRIBUTION (test_id: 2025 R14–R24, 3 SEEDY, ZAMROŻONY PRÓG Z VAL)"),
        ("ood_eval", "WYNIKI TEST OOD — SZOK PRZEPISÓW 2026 (ood_eval, ZERO-SHOT, 3 SEEDY)"),
    ]:
        print("\n" + "=" * 124)
        print(title)
        print("=" * 124)
        sub = (
            df_summary[df_summary["split"] == sp]
            .sort_values(["variant", "_sort_pr"], ascending=[False, False])
            .drop(columns=["split", "_sort_pr"])
        )
        print(sub.to_string(index=False))
        print("=" * 124)

    # Tabela degradacji ID -> OOD (dla HPO)
    deg_rows = []
    for variant in args.variants:
        for m in args.models:
            g_id = df_runs[(df_runs["variant"] == variant) & (df_runs["model"] == m) & (df_runs["split"] == "test_id")]
            g_ood = df_runs[(df_runs["variant"] == variant) & (df_runs["model"] == m) & (df_runs["split"] == "ood_eval")]
            if g_id.empty or g_ood.empty:
                continue
            deg_rows.append({
                "variant": variant,
                "model": m,
                "id_pr_auc": round(float(g_id["pr_auc"].mean()), 4),
                "ood_pr_auc": round(float(g_ood["pr_auc"].mean()), 4),
                "delta_pr_auc": f"{float(g_ood['pr_auc'].mean() - g_id['pr_auc'].mean()):+.4f}",
                "id_roc_auc": round(float(g_id["roc_auc"].mean()), 4),
                "ood_roc_auc": round(float(g_ood["roc_auc"].mean()), 4),
                "delta_roc_auc": f"{float(g_ood['roc_auc'].mean() - g_id['roc_auc'].mean()):+.4f}",
                "id_macro_f1": round(float(g_id["macro_f1"].mean()), 4),
                "ood_macro_f1": round(float(g_ood["macro_f1"].mean()), 4),
                "delta_macro_f1": f"{float(g_ood['macro_f1'].mean() - g_id['macro_f1'].mean()):+.4f}",
            })

    df_deg = pd.DataFrame(deg_rows)
    df_deg.to_csv(metrics_dir / f"eval_degradation_id_to_ood_{run_ts}.csv", index=False)
    print("\n" + "=" * 116)
    print("ANALIZA DEGRADACJI DOMENOWEJ: TEST ID (2025) -> TEST OOD (2026)")
    print("=" * 116)
    print(df_deg.to_string(index=False))
    print("=" * 116)

    # 3-seed Ensemble (uśrednione prawdopodobieństwa + średni zamrożony próg z val)
    ens_probs: dict[tuple[str, str, str], np.ndarray] = {}
    ens_thrs: dict[tuple[str, str], float] = {}
    ens_rows = []
    for (m, v, sp), p_list in probs_store.items():
        p_ens = np.mean(np.stack(p_list, axis=0), axis=0)
        thr_ens = float(np.mean(thrs_store[(m, v)]))
        ens_probs[(m, v, sp)] = p_ens
        ens_thrs[(m, v)] = thr_ens
        saved_npz_preds[f"ens_{m}_{v}_{sp}"] = p_ens.astype(np.float32)

        if sp in ("test_id", "ood_eval"):
            met = compute_all_metrics(y_by_split[sp], p_ens, thr_ens)
            ens_rows.append({
                "variant": v,
                "split": sp,
                "model": m,
                "thr": round(thr_ens, 3),
                **{k: round(val, 4) for k, val in met.items()},
            })

    df_ens = pd.DataFrame(ens_rows).sort_values(["split", "variant", "pr_auc"], ascending=[False, False, False])
    df_ens.to_csv(metrics_dir / f"eval_ensemble_{run_ts}.csv", index=False)
    print("\n" + "=" * 116)
    print("3-SEED ENSEMBLE (UŚREDNIONE PRAWDOPODOBIEŃSTWA Z 3 SEEDÓW — ZERO DODATKOWEGO TRENINGU)")
    print("=" * 116)
    print(df_ens.to_string(index=False))
    print("=" * 116)

    # Sparowany test bootstrapowy: gru (hpo) vs pozostałe modele HPO oraz gru (baseline)
    boot_rows = []
    primary_variant = "hpo" if "hpo" in args.variants else args.variants[0]
    ref_model = "gru"

    for sp in ("test_id", "ood_eval"):
        ref_key = (ref_model, primary_variant, sp)
        if ref_key not in ens_probs:
            continue
        p_ref = ens_probs[ref_key]
        comparisons = [(m, primary_variant) for m in args.models if m != ref_model]
        if primary_variant == "hpo" and (ref_model, "baseline", sp) in ens_probs:
            comparisons.append((ref_model, "baseline"))

        for comp_m, comp_v in comparisons:
            comp_key = (comp_m, comp_v, sp)
            if comp_key not in ens_probs:
                continue
            res = paired_bootstrap_pr_auc(
                y_by_split[sp], p_ref, ens_probs[comp_key], n_boot=args.n_bootstrap, seed=42
            )
            sig = "TAK (p < 0.01)" if res["p_value"] < 0.01 else ("TAK (p < 0.05)" if res["p_value"] < 0.05 else "NIE")
            boot_rows.append({
                "split": sp,
                "comparison": f"{ref_model}({primary_variant}) vs {comp_m}({comp_v})",
                "pr_auc_ref": round(res["pr_auc_a"], 4),
                "pr_auc_other": round(res["pr_auc_b"], 4),
                "delta": f"{res['delta']:+.4f}",
                "ci_95": f"[{res['ci_95_low']:+.4f}, {res['ci_95_high']:+.4f}]",
                "p_value": f"{res['p_value']:.4f}",
                "istotne": sig,
            })

    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(metrics_dir / f"eval_bootstrap_{run_ts}.csv", index=False)
    print("\n" + "=" * 116)
    print(f"TEST ISTOTNOŚCI STATYSTYCZNEJ (PAIRED BOOTSTRAP PR-AUC, B={args.n_bootstrap}, 3-SEED ENSEMBLE)")
    print("=" * 116)
    print(df_boot.to_string(index=False))
    print("=" * 116 + "\n")

    # Zapis predykcji do .npz (pod dalszą analizę błędów i XAI)
    np.savez_compressed(metrics_dir / f"eval_predictions_{run_ts}.npz", **saved_npz_preds)

    # Wykresy (dla wariantu głównego: hpo)
    plot_pr_roc_curves(
        y_by_split, ens_probs, args.models, primary_variant,
        figures_dir / f"eval_pr_roc_curves_{primary_variant}_{run_ts}.png",
    )
    plot_id_vs_ood_bars(
        df_runs, args.models, primary_variant,
        figures_dir / f"eval_id_vs_ood_{primary_variant}_{run_ts}.png",
    )
    plot_calibration_and_cm(
        y_by_split, ens_probs, ens_thrs, args.models, ref_model, primary_variant,
        figures_dir / f"eval_calibration_cm_{primary_variant}_{run_ts}.png",
    )

    logger.info(f"Ewaluacja zakończona. Raporty CSV/NPZ zapisano w {metrics_dir}, wykresy w {figures_dir}.")


if __name__ == "__main__":
    main()