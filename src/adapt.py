import argparse
import copy
from datetime import datetime
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import load_config
from src.evaluate import (
    MODEL_DISPLAY,
    build_eval_cfg_from_ckpt,
    compute_all_metrics,
    compute_ece,
    format_mean_std,
    get_device,
    paired_bootstrap_pr_auc,
)
from src.models import build_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader_from_indices(
    npz_data: dict,
    indices: np.ndarray,
    dataset_type: str,
    batch_size: int = 256,
    shuffle: bool = False,
    seed: int = 42,
) -> DataLoader:
    y = torch.from_numpy(npz_data["y"][indices].astype(np.float32))
    if dataset_type == "seq":
        x_seq = torch.from_numpy(npz_data["X_seq"][indices].astype(np.float32))
        x_stat = torch.from_numpy(npz_data["X_static"][indices].astype(np.float32))
        ds = TensorDataset(x_seq, x_stat, y)
    elif dataset_type in ("tab_pca", "pca"):
        x_tab = torch.from_numpy(npz_data["X_tab_pca"][indices].astype(np.float32))
        ds = TensorDataset(x_tab, y)
    elif dataset_type == "tab":
        x_tab = torch.from_numpy(npz_data["X_tab"][indices].astype(np.float32))
        ds = TensorDataset(x_tab, y)
    else:
        raise ValueError(f"Nieznany dataset_type: {dataset_type}")

    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen if shuffle else None)


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    dataset_type: str,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    out = []
    for batch in loader:
        if dataset_type == "seq":
            logits = model(batch[0].to(device), batch[1].to(device))
        else:
            logits = model(batch[0].to(device))
        out.append(logits.view(-1).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float64)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def fit_platt_scaling(logits: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """
    Dopasowuje monotoniczną kalibrację Platta: p = sigmoid(a * logit + b), z a = exp(log_a) > 0.
    Nie zmienia rankingu (PR-AUC / ROC-AUC identyczne), a eliminuje błąd kalibracji (ECE / Brier).
    """
    y = y_true.astype(np.float64)

    def nll(params):
        a = np.exp(np.clip(params[0], -4.0, 4.0))
        b = params[1]
        z = a * logits + b
        loss = np.mean(np.logaddexp(0.0, z) - y * z)
        reg = 1e-4 * (params[0] ** 2 + b ** 2)
        return float(loss + reg)

    res = minimize(nll, x0=np.array([0.0, 0.0]), method="BFGS")
    a_opt = float(np.exp(np.clip(res.x[0], -4.0, 4.0)))
    b_opt = float(res.x[1])
    return a_opt, b_opt


def find_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.15, 0.85, 71):
        score = f1_score(y_true, (probs >= thr).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 3)


def find_best_blend_weight(y_val: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> tuple[float, float]:
    """Dobiera wagę w w [0, 1] dla w * p_a + (1 - w) * p_b maksymalizującą PR-AUC na adapt_val."""
    best_w, best_ap = 0.5, -1.0
    for w in np.linspace(0.0, 1.0, 41):
        p = w * p_a + (1.0 - w) * p_b
        ap = float(average_precision_score(y_val, p))
        if ap > best_ap:
            best_ap = ap
            best_w = float(w)
    return round(best_w, 3), best_ap


def split_ood_adapt_chronologically(
    npz_data: dict,
    meta_df: pd.DataFrame,
    val_round_frac: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Dzieli split 'ood_adapt' ściśle chronologicznie po numerach rund (zero przecieku w obrębie GP)."""
    ood_idx = np.where(npz_data["split"] == "ood_adapt")[0]
    sub_meta = meta_df.iloc[ood_idx]
    rounds_sorted = sorted(sub_meta["round_number"].unique().tolist())

    n_val = max(1, int(round(len(rounds_sorted) * val_round_frac)))
    val_rounds = set(rounds_sorted[-n_val:])

    is_val = sub_meta["round_number"].isin(val_rounds).values
    adapt_train_idx = ood_idx[~is_val]
    adapt_val_idx = ood_idx[is_val]

    train_events = (
        sub_meta[~is_val][["round_number", "event_name"]]
        .drop_duplicates()
        .sort_values("round_number")
        .apply(lambda r: f"R{int(r['round_number'])} {r['event_name']}", axis=1)
        .tolist()
    )
    val_events = (
        sub_meta[is_val][["round_number", "event_name"]]
        .drop_duplicates()
        .sort_values("round_number")
        .apply(lambda r: f"R{int(r['round_number'])} {r['event_name']}", axis=1)
        .tolist()
    )
    return adapt_train_idx, adapt_val_idx, train_events, val_events


def finetune_single_model(
    model: nn.Module,
    model_name: str,
    dataset_type: str,
    npz_data: dict,
    train_hist_idx: np.ndarray,
    adapt_train_idx: np.ndarray,
    adapt_val_idx: np.ndarray,
    device: torch.device,
    lr: float,
    l2_sp: float,
    weight_decay: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    replay_ratio: float,
    pos_weight: float,
    freeze_gru: bool,
    seed: int,
) -> tuple[nn.Module, int, float, float, float, float]:
    """
    Delikatny fine-tuning z regularyzacją L2-SP (kotwiczenie do wag startowych theta_0),
    zachowanym pos_weight (brak szoku w 1. epoce) oraz experience replay z 2022–2025.
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)

    # Opcjonalne zamrożenie rekurencyjnego rdzenia GRU (dostrajamy tylko gałąź statyczną + głowicę)
    if freeze_gru and model_name == "gru":
        for name, param in model.named_parameters():
            if "gru" in name.lower() or "rnn" in name.lower():
                param.requires_grad = False

    trainable_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    init_params = {n: p.detach().clone() for n, p in trainable_params}

    val_loader = make_loader_from_indices(npz_data, adapt_val_idx, dataset_type, batch_size=512, shuffle=False)
    y_val = npz_data["y"][adapt_val_idx].astype(int)

    logits_ep0 = predict_logits(model, val_loader, dataset_type, device)
    best_val_ap = float(average_precision_score(y_val, sigmoid_np(logits_ep0)))
    val_ap_ep0 = best_val_ap
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    # Gdy aktywne jest L2-SP, klasyczne weight_decay -> 0, aby nie ciągnąć wag ku zeru
    eff_wd = 0.0 if l2_sp > 0.0 else weight_decay
    optimizer = torch.optim.AdamW([p for _, p in trainable_params], lr=lr, weight_decay=eff_wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=lr * 0.1)

    n_replay = int(round(len(adapt_train_idx) * replay_ratio))
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        if n_replay > 0:
            rep_idx = rng.choice(train_hist_idx, size=min(n_replay, len(train_hist_idx)), replace=False)
            ep_idx = np.concatenate([adapt_train_idx, rep_idx])
        else:
            ep_idx = adapt_train_idx

        train_loader = make_loader_from_indices(
            npz_data, ep_idx, dataset_type, batch_size=batch_size, shuffle=True, seed=seed + epoch
        )

        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            if dataset_type == "seq":
                logits = model(batch[0].to(device), batch[1].to(device)).view(-1)
                yb = batch[2].to(device)
            else:
                logits = model(batch[0].to(device)).view(-1)
                yb = batch[1].to(device)
            loss = criterion(logits, yb)
            if l2_sp > 0.0:
                sp_pen = sum(torch.sum((p - init_params[n]) ** 2) for n, p in trainable_params)
                loss = loss + 0.5 * l2_sp * sp_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for _, p in trainable_params], max_norm=1.0)
            optimizer.step()

        scheduler.step()

        val_logits = predict_logits(model, val_loader, dataset_type, device)
        val_ap = float(average_precision_score(y_val, sigmoid_np(val_logits)))

        if val_ap > best_val_ap + 1e-4:
            best_val_ap = val_ap
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    # Odblokowanie parametrów przed ewentualnym dalszym użyciem
    for p in model.parameters():
        p.requires_grad = True

    final_val_logits = predict_logits(model, val_loader, dataset_type, device)
    calib_a, calib_b = fit_platt_scaling(final_val_logits, y_val)
    return model, best_epoch, val_ap_ep0, best_val_ap, calib_a, calib_b


def plot_adaptation_comparison(
    df_runs: pd.DataFrame,
    hybrid_ood_metrics: dict[str, float],
    models: list[str],
    save_path: Path,
) -> None:
    """Porównanie Zero-Shot vs Adapted (+ linia odniesienia Hybrydy GRU+MLP) bez kolizji etykiet."""
    sub = df_runs[df_runs["split"] == "ood_eval"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.8))
    metrics = [
        ("pr_auc", "PR-AUC (wyżej = lepiej)", (0.60, 0.76)),
        ("roc_auc", "ROC-AUC (wyżej = lepiej)", (0.80, 0.90)),
        ("macro_f1", "Macro F1 (wyżej = lepiej)", (0.68, 0.81)),
        ("ece", "Błąd kalibracji ECE (niżej = lepiej)", (0.0, 0.14)),
    ]

    x = np.arange(len(models))
    w = 0.34

    for ax, (m_key, title, ylim) in zip(axes.ravel(), metrics):
        zs_m, zs_s, ad_m, ad_s = [], [], [], []
        for m in models:
            v_zs = sub[(sub["model"] == m) & (sub["stage"] == "zero_shot")][m_key].values
            v_ad = sub[(sub["model"] == m) & (sub["stage"] == "adapted")][m_key].values
            zs_m.append(float(np.mean(v_zs)))
            zs_s.append(float(np.std(v_zs, ddof=1)) if len(v_zs) > 1 else 0.0)
            ad_m.append(float(np.mean(v_ad)))
            ad_s.append(float(np.std(v_ad, ddof=1)) if len(v_ad) > 1 else 0.0)

        b1 = ax.bar(x - w / 2, zs_m, w, yerr=zs_s, capsize=4, label="Zero-Shot (2022–2025)", color="#7f8c8d", alpha=0.88)
        b2 = ax.bar(x + w / 2, ad_m, w, yerr=ad_s, capsize=4, label="Po adaptacji (L2-SP + Platt)", color="#c44e52", alpha=0.92)

        pad = (ylim[1] - ylim[0]) * 0.02
        for bars, vals, sds in [(b1, zs_m, zs_s), (b2, ad_m, ad_s)]:
            for bar, val, sd in zip(bars, vals, sds):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + sd + pad,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

        if m_key in hybrid_ood_metrics:
            hv = hybrid_ood_metrics[m_key]
            ax.axhline(hv, ls="--", lw=1.8, color="#2ca02c", label=f"Hybryda GRU+MLP ({hv:.3f})")

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_DISPLAY[m] for m in models], rotation=12, ha="right", fontsize=9)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="best", fontsize=8.5)

    fig.suptitle("Adaptacja domenowa na sezonie 2026 (ood_eval, 3 seedy ± SD + Hybryda GRU+MLP)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Zapisano wykres porównawczy adaptacji: {save_path}")


def plot_gru_rescue_details(
    y_ood: np.ndarray,
    p_gru_zs: np.ndarray,
    p_gru_ad: np.ndarray,
    p_mlp_ad: np.ndarray,
    p_hyb_ad: np.ndarray,
    df_events: pd.DataFrame,
    save_path: Path,
) -> None:
    """Lewa: kalibracja przed/po + Hybryda. Prawa: zmiana PR-AUC (Hybryda vs GRU Zero-Shot) per GP."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4))

    ax0 = axes[0]
    ax0.plot([0, 1], [0, 1], ls="--", color="black", lw=1.2, label="Idealna kalibracja")
    for label, probs, color in [
        ("GRU Zero-Shot", p_gru_zs, "#7f8c8d"),
        ("GRU Po adaptacji + Platt", p_gru_ad, "#d62728"),
        ("MLP Po adaptacji + Platt", p_mlp_ad, "#1f77b4"),
        ("Hybryda GRU+MLP (Adapted)", p_hyb_ad, "#2ca02c"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_ood, probs, n_bins=10, strategy="uniform")
        ece = compute_ece(y_ood, probs)
        brier = brier_score_loss(y_ood, probs)
        ax0.plot(mean_pred, frac_pos, marker="o", lw=2.1, color=color, label=f"{label} (ECE={ece:.3f}, Brier={brier:.3f})")
    ax0.set_title("Kalibracja na Test OOD (2026) — przed i po naprawie", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Przewidywane prawdopodobieństwo")
    ax0.set_ylabel("Rzeczywista częstość wyprzedzeń")
    ax0.grid(alpha=0.3)
    ax0.legend(loc="upper left", fontsize=8.5)

    ax1 = axes[1]
    ev_sorted = df_events.sort_values("hyb_vs_gru_zs").reset_index(drop=True)
    y_pos = np.arange(len(ev_sorted))
    vals = ev_sorted["hyb_vs_gru_zs"].values
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in vals]
    ax1.barh(y_pos, vals, color=colors, alpha=0.88)
    ax1.axvline(0.0, color="black", lw=0.9)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ev_sorted["event"], fontsize=9)
    ax1.set_xlabel("Zmiana PR-AUC: Hybryda GRU+MLP (Adapted) − GRU (Zero-Shot)")
    ax1.set_title("Zysk Hybrydy GRU+MLP na konkretnych Grand Prix 2026", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)

    span = max(float(np.max(np.abs(vals))), 0.02)
    ax1.set_xlim(min(float(np.min(vals)), 0.0) - 0.28 * span, max(float(np.max(vals)), 0.0) + 0.28 * span)
    for idx, val in enumerate(vals):
        offset = 0.03 * span if val >= 0 else -0.03 * span
        ha = "left" if val >= 0 else "right"
        ax1.text(val + offset, idx, f"{val:+.3f}", va="center", ha=ha, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Zapisano szczegóły adaptacji i Hybrydy: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Etap 5: Adaptacja domenowa (L2-SP + Platt) + Hybryda GRU+MLP na 2026.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    parser.add_argument("--models", nargs="+", default=["gru", "resnet_pca", "resnet", "mlp"])
    parser.add_argument("--lr", type=float, default=5e-5, help="Łagodny learning rate do fine-tuningu")
    parser.add_argument("--l2-sp", type=float, default=1e-2, help="Siła kotwiczenia L2-SP do wag 2022–2025")
    parser.add_argument("--weight-decay", type=float, default=1e-3, help="Używane tylko gdy --l2-sp 0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--replay-ratio", type=float, default=0.5, help="Domieszka próbek z train (2022–2025)")
    parser.add_argument(
        "--pos-weight-mode",
        choices=["ckpt", "one"],
        default="ckpt",
        help="'ckpt' zachowuje pos_weight z checkpointu (brak szoku w ep. 1); 'one' = czyste BCE",
    )
    parser.add_argument("--freeze-gru", action="store_true", help="Zamraża rdzeń GRU i doucza tylko gałąź statyczną + głowicę")
    parser.add_argument("--val-round-frac", type=float, default=0.25)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    seeds = [int(s) for s in cfg["project"]["multi_seeds"]]

    proc_dir = Path(cfg["paths"]["processed_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    ckpt_dir = results_dir / "checkpoints"
    metrics_dir = results_dir / "metrics"
    figures_dir = results_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    npz_raw = np.load(proc_dir / f"dataset_{args.mode}.npz", allow_pickle=True)
    npz_data = {k: npz_raw[k] for k in npz_raw.files}
    meta_df = pd.read_parquet(proc_dir / f"pairs_{args.mode}_meta.parquet")

    train_hist_idx = np.where(npz_data["split"] == "train")[0]
    test_id_idx = np.where(npz_data["split"] == "test_id")[0]
    ood_eval_idx = np.where(npz_data["split"] == "ood_eval")[0]
    adapt_train_idx, adapt_val_idx, tr_events, va_events = split_ood_adapt_chronologically(
        npz_data, meta_df, val_round_frac=args.val_round_frac
    )

    y_by_split = {
        "adapt_val": npz_data["y"][adapt_val_idx].astype(int),
        "test_id": npz_data["y"][test_id_idx].astype(int),
        "ood_eval": npz_data["y"][ood_eval_idx].astype(int),
    }

    logger.info("=" * 98)
    logger.info(
        f"ADAPTACJA DOMENOWA v2 (L2-SP + Platt + Hybryda GRU+MLP) | lr={args.lr} | l2_sp={args.l2_sp} | "
        f"replay={args.replay_ratio} | pw={args.pos_weight_mode} | freeze_gru={args.freeze_gru} | dev={device}"
    )
    logger.info(f"  adapt_train ({len(adapt_train_idx):,d} par, {100*npz_data['y'][adapt_train_idx].mean():.1f}%): {', '.join(tr_events)}")
    logger.info(f"  adapt_val   ({len(adapt_val_idx):,d} par, {100*y_by_split['adapt_val'].mean():.1f}%): {', '.join(va_events)}")
    logger.info(f"  ood_eval    ({len(ood_eval_idx):,d} par, {100*y_by_split['ood_eval'].mean():.1f}%): ZAMROŻONE (wyłącznie ocena końcowa)")
    logger.info("=" * 98)

    run_rows = []
    ens_probs_store: dict[tuple[str, str, str], list[np.ndarray]] = {}
    ens_thrs_store: dict[tuple[str, str], list[float]] = {}
    eval_loaders_cache: dict[tuple[str, str], DataLoader] = {}

    for model_name in args.models:
        for seed in seeds:
            ckpt_path = ckpt_dir / f"{model_name}_hpo_seed{seed}.pt"
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            dataset_type = str(ckpt["dataset_type"])
            eval_cfg = build_eval_cfg_from_ckpt(cfg, ckpt)

            for sp, idx_sp in [("adapt_val", adapt_val_idx), ("test_id", test_id_idx), ("ood_eval", ood_eval_idx)]:
                if (dataset_type, sp) not in eval_loaders_cache:
                    eval_loaders_cache[(dataset_type, sp)] = make_loader_from_indices(
                        npz_data, idx_sp, dataset_type, batch_size=512, shuffle=False
                    )

            # 1) ZERO-SHOT (wagi 2022–2025 + zamrożony próg z Val 2025)
            model = build_model(model_name, ckpt["dims"], eval_cfg).to(device)
            model.load_state_dict(ckpt["state_dict"])
            thr_zs = float(ckpt["best_threshold"])
            ens_thrs_store.setdefault((model_name, "zero_shot"), []).append(thr_zs)

            for sp in ("adapt_val", "test_id", "ood_eval"):
                logits_zs = predict_logits(model, eval_loaders_cache[(dataset_type, sp)], dataset_type, device)
                probs_zs = sigmoid_np(logits_zs)
                ens_probs_store.setdefault((model_name, "zero_shot", sp), []).append(probs_zs)
                if sp != "adapt_val":
                    met_zs = compute_all_metrics(y_by_split[sp], probs_zs, thr_zs)
                    run_rows.append({
                        "stage": "zero_shot",
                        "split": sp,
                        "model": model_name,
                        "seed": seed,
                        "best_ep": 0,
                        "thr": thr_zs,
                        **met_zs,
                    })

            # 2) ADAPTACJA DOMENOWA (L2-SP + zachowane pos_weight + kalibracja Platta na adapt_val)
            pw = float(ckpt.get("pos_weight", 1.0)) if args.pos_weight_mode == "ckpt" else 1.0
            model_ad, best_ep, ap0, ap_best, calib_a, calib_b = finetune_single_model(
                model=model,
                model_name=model_name,
                dataset_type=dataset_type,
                npz_data=npz_data,
                train_hist_idx=train_hist_idx,
                adapt_train_idx=adapt_train_idx,
                adapt_val_idx=adapt_val_idx,
                device=device,
                lr=args.lr,
                l2_sp=args.l2_sp,
                weight_decay=args.weight_decay,
                batch_size=args.batch_size,
                max_epochs=args.max_epochs,
                patience=args.patience,
                replay_ratio=args.replay_ratio,
                pos_weight=pw,
                freeze_gru=args.freeze_gru,
                seed=seed,
            )

            ad_val_probs = sigmoid_np(
                calib_a * predict_logits(model_ad, eval_loaders_cache[(dataset_type, "adapt_val")], dataset_type, device)
                + calib_b
            )
            thr_ad = find_best_f1_threshold(y_by_split["adapt_val"], ad_val_probs)
            ens_thrs_store.setdefault((model_name, "adapted"), []).append(thr_ad)

            out_ckpt = copy.deepcopy(ckpt)
            out_ckpt["tag"] = "hpo_adapted_2026"
            out_ckpt["state_dict"] = {k: v.cpu() for k, v in model_ad.state_dict().items()}
            out_ckpt["best_threshold"] = thr_ad
            out_ckpt["platt_a"] = calib_a
            out_ckpt["platt_b"] = calib_b
            out_ckpt["adapt_best_epoch"] = best_ep
            out_ckpt["adapt_val_pr_auc"] = ap_best
            out_ckpt["adapt_params"] = {
                "lr": args.lr,
                "l2_sp": args.l2_sp,
                "replay_ratio": args.replay_ratio,
                "pos_weight_mode": args.pos_weight_mode,
                "freeze_gru": args.freeze_gru,
            }
            torch.save(out_ckpt, ckpt_dir / f"{model_name}_hpo_adapted_seed{seed}.pt")

            for sp in ("adapt_val", "test_id", "ood_eval"):
                logits_ad = predict_logits(model_ad, eval_loaders_cache[(dataset_type, sp)], dataset_type, device)
                probs_ad = sigmoid_np(calib_a * logits_ad + calib_b)
                ens_probs_store.setdefault((model_name, "adapted", sp), []).append(probs_ad)
                if sp != "adapt_val":
                    met_ad = compute_all_metrics(y_by_split[sp], probs_ad, thr_ad)
                    run_rows.append({
                        "stage": "adapted",
                        "split": sp,
                        "model": model_name,
                        "seed": seed,
                        "best_ep": best_ep,
                        "thr": thr_ad,
                        **met_ad,
                    })

            logger.info(
                f"  [{model_name:10s} | seed={seed:3d}] adapt_val PR-AUC: {ap0:.4f} -> {ap_best:.4f} (ep={best_ep:2d}) | "
                f"Platt(a={calib_a:.2f}, b={calib_b:+.2f}) | thr={thr_ad:.2f}"
            )

    df_runs = pd.DataFrame(run_rows)
    df_runs.to_csv(metrics_dir / f"adapt_runs_{run_ts}.csv", index=False)

    # Tabele 3-seedowe (mean ± std)
    for sp, title in [
        ("ood_eval", "TEST OOD 2026 (ood_eval): ZERO-SHOT vs PO ADAPTACJI L2-SP (3 SEEDY ± SD)"),
        ("test_id", "TEST ID 2025 (test_id): KONTROLA ZAPOMINANIA KATASTROFICZNEGO (3 SEEDY ± SD)"),
    ]:
        rows = []
        for (stage, m), grp in df_runs[df_runs["split"] == sp].groupby(["stage", "model"], sort=False):
            rows.append({
                "stage": stage,
                "model": m,
                "pr_auc": format_mean_std(grp["pr_auc"].tolist()),
                "roc_auc": format_mean_std(grp["roc_auc"].tolist()),
                "f1": format_mean_std(grp["f1"].tolist()),
                "macro_f1": format_mean_std(grp["macro_f1"].tolist()),
                "prec": format_mean_std(grp["precision"].tolist()),
                "rec": format_mean_std(grp["recall"].tolist()),
                "brier": format_mean_std(grp["brier"].tolist()),
                "ece": format_mean_std(grp["ece"].tolist()),
                "_sort": float(grp["pr_auc"].mean()),
            })
        df_sp = pd.DataFrame(rows).sort_values(["stage", "_sort"], ascending=[True, False]).drop(columns=["_sort"])
        print("\n" + "=" * 124)
        print(title)
        print("=" * 124)
        print(df_sp.to_string(index=False))
        print("=" * 124)

    # 3-seed Ensemble dla każdego modelu + HYBRYDA GRU + MLP (waga dobrana wyłącznie na adapt_val!)
    ens_probs: dict[tuple[str, str, str], np.ndarray] = {}
    ens_thrs: dict[tuple[str, str], float] = {}
    for (m, st, sp), p_list in ens_probs_store.items():
        ens_probs[(m, st, sp)] = np.mean(np.stack(p_list, axis=0), axis=0)
        ens_thrs[(m, st)] = float(np.mean(ens_thrs_store[(m, st)]))

    # Hybryda GRU + MLP (adapted): 1) waga optymalna na adapt_val, 2) prosta średnia 50/50
    w_opt, hyb_val_ap = find_best_blend_weight(
        y_by_split["adapt_val"],
        ens_probs[("gru", "adapted", "adapt_val")],
        ens_probs[("mlp", "adapted", "adapt_val")],
    )
    logger.info(
        f"HYBRYDA GRU+MLP (dobór wyłącznie na adapt_val): w_GRU={w_opt:.3f}, w_MLP={1-w_opt:.3f} | "
        f"adapt_val PR-AUC={hyb_val_ap:.4f} (vs GRU={average_precision_score(y_by_split['adapt_val'], ens_probs[('gru','adapted','adapt_val')]):.4f}, "
        f"MLP={average_precision_score(y_by_split['adapt_val'], ens_probs[('mlp','adapted','adapt_val')]):.4f})"
    )

    hybrid_specs = [
        ("hybrid_val_w", w_opt, "adapted"),
        ("hybrid_50_50", 0.50, "adapted"),
        ("hybrid_50_50_zs", 0.50, "zero_shot"),
    ]
    for h_name, w_g, base_st in hybrid_specs:
        p_val_h = w_g * ens_probs[("gru", base_st, "adapt_val")] + (1.0 - w_g) * ens_probs[("mlp", base_st, "adapt_val")]
        thr_h = find_best_f1_threshold(y_by_split["adapt_val"], p_val_h)
        ens_thrs[(h_name, base_st)] = thr_h
        for sp in ("adapt_val", "test_id", "ood_eval"):
            ens_probs[(h_name, base_st, sp)] = (
                w_g * ens_probs[("gru", base_st, sp)] + (1.0 - w_g) * ens_probs[("mlp", base_st, sp)]
            )

    # Zapis konfiguracji hybrydy pod przyszłe użycie LIVE / demo
    with open(metrics_dir / "adapt_hybrid_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "w_gru_val_opt": w_opt,
                "w_mlp_val_opt": round(1.0 - w_opt, 3),
                "thr_val_opt": ens_thrs[("hybrid_val_w", "adapted")],
                "thr_50_50": ens_thrs[("hybrid_50_50", "adapted")],
                "adapt_val_pr_auc": round(hyb_val_ap, 4),
            },
            f,
            indent=2,
        )

    # Zbiorcza tabela 3-seed Ensemble + Hybrydy dla ood_eval oraz test_id
    for sp, title in [
        ("ood_eval", "3-SEED ENSEMBLE + HYBRYDA GRU+MLP NA ood_eval (2026)"),
        ("test_id", "3-SEED ENSEMBLE + HYBRYDA GRU+MLP NA test_id (2025)"),
    ]:
        ens_rows = []
        for st in ("adapted", "zero_shot"):
            for m in args.models:
                met = compute_all_metrics(y_by_split[sp], ens_probs[(m, st, sp)], ens_thrs[(m, st)])
                ens_rows.append({"stage": st, "model": m, "thr": round(ens_thrs[(m, st)], 3), **{k: round(v, 4) for k, v in met.items()}})
        for h_name, w_g, base_st in hybrid_specs:
            met = compute_all_metrics(y_by_split[sp], ens_probs[(h_name, base_st, sp)], ens_thrs[(h_name, base_st)])
            lbl = f"{h_name} ({w_g:.2f}/{1-w_g:.2f})"
            ens_rows.append({"stage": base_st, "model": lbl, "thr": round(ens_thrs[(h_name, base_st)], 3), **{k: round(v, 4) for k, v in met.items()}})

        df_ens = pd.DataFrame(ens_rows).sort_values(["pr_auc"], ascending=False)
        if sp == "ood_eval":
            df_ens.to_csv(metrics_dir / f"adapt_ensemble_ood_{run_ts}.csv", index=False)
        print("\n" + "=" * 124)
        print(title)
        print("=" * 124)
        print(df_ens.to_string(index=False))
        print("=" * 124)

    # Sparowany test bootstrapowy na ood_eval oraz test_id (Hybryda 50/50 i adapted GRU vs reszta)
    boot_rows = []
    for sp in ("ood_eval", "test_id"):
        p_hyb = ens_probs[("hybrid_50_50", "adapted", sp)]
        p_gru_ad = ens_probs[("gru", "adapted", sp)]
        comparisons = [
            (sp, "hybrid_50_50(ad) vs gru(zs)", p_hyb, ens_probs[("gru", "zero_shot", sp)]),
            (sp, "hybrid_50_50(ad) vs gru(ad)", p_hyb, p_gru_ad),
            (sp, "hybrid_50_50(ad) vs mlp(ad)", p_hyb, ens_probs[("mlp", "adapted", sp)]),
            (sp, "hybrid_50_50(ad) vs mlp(zs)", p_hyb, ens_probs[("mlp", "zero_shot", sp)]),
            (sp, "gru(ad) vs gru(zs)", p_gru_ad, ens_probs[("gru", "zero_shot", sp)]),
            (sp, "gru(ad) vs mlp(ad)", p_gru_ad, ens_probs[("mlp", "adapted", sp)]),
        ]
        for sp_n, label, pa, pb in comparisons:
            res = paired_bootstrap_pr_auc(y_by_split[sp_n], pa, pb, n_boot=args.n_bootstrap, seed=42)
            sig = "TAK (p < 0.01)" if res["p_value"] < 0.01 else ("TAK (p < 0.05)" if res["p_value"] < 0.05 else "NIE")
            boot_rows.append({
                "split": sp_n,
                "comparison": label,
                "ref_ap": round(res["pr_auc_a"], 4),
                "other_ap": round(res["pr_auc_b"], 4),
                "delta": f"{res['delta']:+.4f}",
                "ci_95": f"[{res['ci_95_low']:+.4f}, {res['ci_95_high']:+.4f}]",
                "p_value": f"{res['p_value']:.4f}",
                "istotne": sig,
            })

    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(metrics_dir / f"adapt_bootstrap_{run_ts}.csv", index=False)
    print("\n" + "=" * 116)
    print(f"TEST ISTOTNOŚCI STATYSTYCZNEJ (PAIRED BOOTSTRAP PR-AUC, B={args.n_bootstrap})")
    print("=" * 116)
    print(df_boot.to_string(index=False))
    print("=" * 116)

    # Rozbicie po wyścigach 2026: GRU ZS vs GRU Adapted vs MLP Adapted vs Hybryda 50/50
    sub_meta = meta_df.iloc[ood_eval_idx].reset_index(drop=True)
    y_ood = y_by_split["ood_eval"]
    p_gru_zs = ens_probs[("gru", "zero_shot", "ood_eval")]
    p_gru_ad = ens_probs[("gru", "adapted", "ood_eval")]
    p_mlp_ad = ens_probs[("mlp", "adapted", "ood_eval")]
    p_hyb_ad = ens_probs[("hybrid_50_50", "adapted", "ood_eval")]

    ev_rows = []
    for ev, grp in sub_meta.groupby("event_name", sort=False):
        idx = grp.index.values
        yg = y_ood[idx]
        if yg.sum() < 5:
            continue
        ap_gzs = float(average_precision_score(yg, p_gru_zs[idx]))
        ap_gad = float(average_precision_score(yg, p_gru_ad[idx]))
        ap_mad = float(average_precision_score(yg, p_mlp_ad[idx]))
        ap_hyb = float(average_precision_score(yg, p_hyb_ad[idx]))
        ev_rows.append({
            "event": str(ev),
            "n": len(idx),
            "rate_%": round(100.0 * yg.mean(), 1),
            "gru_zs": round(ap_gzs, 4),
            "gru_ad": round(ap_gad, 4),
            "mlp_ad": round(ap_mad, 4),
            "hybrid_50_50": round(ap_hyb, 4),
            "hyb_vs_gru_zs": round(ap_hyb - ap_gzs, 4),
            "hyb_vs_mlp_ad": round(ap_hyb - ap_mad, 4),
        })
    df_events = pd.DataFrame(ev_rows)
    df_events.to_csv(metrics_dir / f"adapt_by_event_ood_{run_ts}.csv", index=False)
    print("\n" + "=" * 116)
    print("WYŚCIGI 2026 (ood_eval): GRU (ZS) vs GRU (AD) vs MLP (AD) vs HYBRYDA GRU+MLP (50/50)")
    print("=" * 116)
    print(df_events.to_string(index=False))
    print("=" * 116 + "\n")

    hyb_ood_met = compute_all_metrics(y_ood, p_hyb_ad, ens_thrs[("hybrid_50_50", "adapted")])
    plot_adaptation_comparison(
        df_runs, hyb_ood_met, args.models, figures_dir / f"adapt_before_after_ood_{run_ts}.png"
    )
    plot_gru_rescue_details(
        y_ood, p_gru_zs, p_gru_ad, p_mlp_ad, p_hyb_ad, df_events,
        figures_dir / f"adapt_gru_rescue_details_{run_ts}.png",
    )

    logger.info(f"Adaptacja v2 zakończona. Artefakty w {metrics_dir} i {figures_dir}.")


if __name__ == "__main__":
    main()