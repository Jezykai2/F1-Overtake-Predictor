import argparse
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
from scipy.stats import ks_2samp
import shap
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import load_config
from src.evaluate import build_eval_cfg_from_ckpt, get_device
from src.models import build_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


class Logit2DWrapper(nn.Module):
    """Opakowanie zwracające tensor (B, 1) wymagany przez shap.GradientExplainer."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, *args):
        return self.model(*args).view(-1, 1)


def load_ensemble(
    model_name: str,
    variant: str,
    seeds: list[int],
    base_cfg: dict,
    ckpt_dir: Path,
    device: torch.device,
) -> tuple[list[nn.Module], float]:
    """Wczytuje komplet modeli (3 seedy) oraz średni zamrożony próg z Val."""
    models = []
    thrs = []
    for s in seeds:
        fname = f"{model_name}_hpo_seed{s}.pt" if variant == "hpo" else f"{model_name}_seed{s}.pt"
        path = ckpt_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Brak checkpointu: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        eval_cfg = build_eval_cfg_from_ckpt(base_cfg, ckpt)
        m = build_model(model_name, ckpt["dims"], eval_cfg).to(device)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        models.append(m)
        thrs.append(float(ckpt["best_threshold"]))
    return models, float(np.mean(thrs))


@torch.no_grad()
def predict_ensemble_tab(
    models: list[nn.Module],
    x_tab: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Predykcja uśrednionego prawdopodobieństwa 3-seedowego ensemble dla modelu tabelarycznego."""
    n = len(x_tab)
    probs_sum = np.zeros(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        xb = torch.from_numpy(x_tab[start : start + batch_size].astype(np.float32)).to(device)
        batch_p = np.zeros(len(xb), dtype=np.float64)
        for m in models:
            batch_p += torch.sigmoid(m(xb).view(-1)).cpu().numpy()
        probs_sum[start : start + batch_size] = batch_p / len(models)
    return probs_sum


@torch.no_grad()
def predict_ensemble_gru(
    models: list[nn.Module],
    x_seq: np.ndarray,
    x_stat: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    """Predykcja uśrednionego prawdopodobieństwa 3-seedowego ensemble dla F1BattleGRU."""
    n = len(x_seq)
    probs_sum = np.zeros(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        xs = torch.from_numpy(x_seq[start : start + batch_size].astype(np.float32)).to(device)
        xt = torch.from_numpy(x_stat[start : start + batch_size].astype(np.float32)).to(device)
        batch_p = np.zeros(len(xs), dtype=np.float64)
        for m in models:
            batch_p += torch.sigmoid(m(xs, xt).view(-1)).cpu().numpy()
        probs_sum[start : start + batch_size] = batch_p / len(models)
    return probs_sum


def analyze_feature_shift(
    npz_data: dict,
    tab_names: list[str],
    seq_names: list[str],
) -> pd.DataFrame:
    """Porównuje rozkład (KS, średnia, SD) oraz siłę sygnału (ROC-AUC) między test_id a ood_eval."""
    m_id = npz_data["split"] == "test_id"
    m_ood = npz_data["split"] == "ood_eval"
    y_id = npz_data["y"][m_id].astype(int)
    y_ood = npz_data["y"][m_ood].astype(int)

    rows = []

    def _add_feature_row(name: str, source: str, v_id: np.ndarray, v_ood: np.ndarray):
        ks_stat, ks_p = ks_2samp(v_id, v_ood)
        auc_id = float(roc_auc_score(y_id, v_id)) if np.std(v_id) > 0 else 0.5
        auc_ood = float(roc_auc_score(y_ood, v_ood)) if np.std(v_ood) > 0 else 0.5
        # Zachowujemy ten sam kierunek cechy co na ID, aby wykryć nawet odwrócenie znaku
        if auc_id < 0.5:
            auc_id = 1.0 - auc_id
            auc_ood = 1.0 - auc_ood
        rows.append({
            "feature": name,
            "source": source,
            "mean_id": round(float(np.mean(v_id)), 4),
            "mean_ood": round(float(np.mean(v_ood)), 4),
            "delta_mean": round(float(np.mean(v_ood) - np.mean(v_id)), 4),
            "std_ratio": round(float((np.std(v_ood) + 1e-8) / (np.std(v_id) + 1e-8)), 3),
            "ks_stat": round(float(ks_stat), 4),
            "ks_p": float(ks_p),
            "auc_id": round(auc_id, 4),
            "auc_ood": round(auc_ood, 4),
            "delta_auc": round(auc_ood - auc_id, 4),
        })

    x_tab_id = npz_data["X_tab"][m_id]
    x_tab_ood = npz_data["X_tab"][m_ood]
    for i, name in enumerate(tab_names):
        _add_feature_row(name, "tab", x_tab_id[:, i], x_tab_ood[:, i])

    # Dwie cechy występujące wyłącznie w sekwencji GRU (krok bieżący t = -1)
    for extra in ("seq_is_neutralized", "seq_had_pit"):
        if extra in seq_names:
            j = seq_names.index(extra)
            _add_feature_row(
                f"{extra} (t)",
                "gru_only",
                npz_data["X_seq"][m_id, -1, j],
                npz_data["X_seq"][m_ood, -1, j],
            )
            # Dodatkowo udział cechy w całym oknie 5 okrążeń
            _add_feature_row(
                f"{extra} (any 5-lap)",
                "gru_only",
                (npz_data["X_seq"][m_id, :, j] > 0.5).any(axis=1).astype(float),
                (npz_data["X_seq"][m_ood, :, j] > 0.5).any(axis=1).astype(float),
            )

    return pd.DataFrame(rows)


def perm_importance_mlp(
    models: list[nn.Module],
    x_tab: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    device: torch.device,
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Permutation Importance (spadek PR-AUC) dla MLP."""
    rng = np.random.default_rng(seed)
    base_ap = float(average_precision_score(y, predict_ensemble_tab(models, x_tab, device)))
    rows = []
    for i, name in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            x_perm = x_tab.copy()
            x_perm[:, i] = rng.permutation(x_perm[:, i])
            ap = float(average_precision_score(y, predict_ensemble_tab(models, x_perm, device)))
            drops.append(base_ap - ap)
        rows.append({
            "feature": name,
            "group": "tab",
            "drop_mean": float(np.mean(drops)),
            "drop_std": float(np.std(drops, ddof=1)),
        })
    return pd.DataFrame(rows).sort_values("drop_mean", ascending=False).reset_index(drop=True)


def perm_importance_gru(
    models: list[nn.Module],
    x_seq: np.ndarray,
    x_stat: np.ndarray,
    y: np.ndarray,
    seq_names: list[str],
    stat_names: list[str],
    device: torch.device,
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Permutation Importance (spadek PR-AUC) dla F1BattleGRU (cechy sekwencyjne + statyczne)."""
    rng = np.random.default_rng(seed)
    base_ap = float(average_precision_score(y, predict_ensemble_gru(models, x_seq, x_stat, device)))
    n = len(y)
    rows = []

    for j, name in enumerate(seq_names):
        drops = []
        for _ in range(n_repeats):
            xs_perm = x_seq.copy()
            idx = rng.permutation(n)
            xs_perm[:, :, j] = xs_perm[idx, :, j]
            ap = float(average_precision_score(y, predict_ensemble_gru(models, xs_perm, x_stat, device)))
            drops.append(base_ap - ap)
        rows.append({
            "feature": name,
            "group": "seq",
            "drop_mean": float(np.mean(drops)),
            "drop_std": float(np.std(drops, ddof=1)),
        })

    for k, name in enumerate(stat_names):
        drops = []
        for _ in range(n_repeats):
            xt_perm = x_stat.copy()
            xt_perm[:, k] = rng.permutation(xt_perm[:, k])
            ap = float(average_precision_score(y, predict_ensemble_gru(models, x_seq, xt_perm, device)))
            drops.append(base_ap - ap)
        rows.append({
            "feature": name,
            "group": "static",
            "drop_mean": float(np.mean(drops)),
            "drop_std": float(np.std(drops, ddof=1)),
        })

    return pd.DataFrame(rows).sort_values("drop_mean", ascending=False).reset_index(drop=True)


def gru_temporal_diagnostics(
    models: list[nn.Module],
    x_seq: np.ndarray,
    x_stat: np.ndarray,
    y: np.ndarray,
    seq_names: list[str],
    device: torch.device,
    n_repeats_step: int = 10,
    n_repeats_grid: int = 5,
    seed: int = 42,
) -> tuple[dict, pd.DataFrame, np.ndarray]:
    """
    Diagnostyka pamięci czasowej GRU:
    1) Test wyłączenia historii (powielenie okrążenia t oraz wyzerowanie t-4..t-1),
    2) Permutation importance per krok czasowy (t-4 .. t),
    3) Macierz 12 cech x 5 kroków (spadek PR-AUC).
    """
    rng = np.random.default_rng(seed)
    n, n_steps, n_feat = x_seq.shape

    p_normal = predict_ensemble_gru(models, x_seq, x_stat, device)
    ap_normal = float(average_precision_score(y, p_normal))
    roc_normal = float(roc_auc_score(y, p_normal))

    # Test 1: powielenie bieżącego okrążenia t na wszystkie 5 kroków (brak dynamiki historycznej)
    x_repeat_t = np.repeat(x_seq[:, -1:, :], n_steps, axis=1)
    p_rep = predict_ensemble_gru(models, x_repeat_t, x_stat, device)

    # Test 2: wyzerowanie kroków t-4..t-1 (zostaje tylko krok t)
    x_zero_hist = np.zeros_like(x_seq)
    x_zero_hist[:, -1, :] = x_seq[:, -1, :]
    p_zero = predict_ensemble_gru(models, x_zero_hist, x_stat, device)

    # Test 3: zamiana samych kroków t-4..t-1 na losowe z innych próbek (niszczy historię, zachowuje rozkład)
    idx_hist = rng.permutation(n)
    x_shuf_hist = x_seq.copy()
    x_shuf_hist[:, :-1, :] = x_seq[idx_hist, :-1, :]
    p_shuf_hist = predict_ensemble_gru(models, x_shuf_hist, x_stat, device)

    ablation = {
        "normal_pr_auc": ap_normal,
        "normal_roc_auc": roc_normal,
        "repeat_t_pr_auc": float(average_precision_score(y, p_rep)),
        "repeat_t_roc_auc": float(roc_auc_score(y, p_rep)),
        "repeat_t_delta_pr": float(average_precision_score(y, p_rep) - ap_normal),
        "zero_hist_pr_auc": float(average_precision_score(y, p_zero)),
        "zero_hist_delta_pr": float(average_precision_score(y, p_zero) - ap_normal),
        "shuf_hist_pr_auc": float(average_precision_score(y, p_shuf_hist)),
        "shuf_hist_delta_pr": float(average_precision_score(y, p_shuf_hist) - ap_normal),
    }

    # Permutation importance per krok czasowy (t-4 .. t)
    step_labels = [f"t-{n_steps - 1 - s}" if s < n_steps - 1 else "t (bieżące)" for s in range(n_steps)]
    step_rows = []
    for s in range(n_steps):
        drops = []
        for _ in range(n_repeats_step):
            xs_p = x_seq.copy()
            idx = rng.permutation(n)
            xs_p[:, s, :] = xs_p[idx, s, :]
            ap = float(average_precision_score(y, predict_ensemble_gru(models, xs_p, x_stat, device)))
            drops.append(ap_normal - ap)
        step_rows.append({
            "step": step_labels[s],
            "drop_mean": float(np.mean(drops)),
            "drop_std": float(np.std(drops, ddof=1)),
        })
    df_steps = pd.DataFrame(step_rows)

    # Macierz 12 cech x 5 kroków
    grid = np.zeros((n_feat, n_steps), dtype=np.float64)
    for j in range(n_feat):
        for s in range(n_steps):
            drops = []
            for _ in range(n_repeats_grid):
                xs_p = x_seq.copy()
                xs_p[:, s, j] = rng.permutation(xs_p[:, s, j])
                ap = float(average_precision_score(y, predict_ensemble_gru(models, xs_p, x_stat, device)))
                drops.append(ap_normal - ap)
            grid[j, s] = float(np.mean(drops))

    return ablation, df_steps, grid


def _unwrap_shap_array(arr: np.ndarray, expected_ndim: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == expected_ndim + 1 and a.shape[-1] == 1:
        a = a[..., 0]
    return a


def compute_shap_mlp(
    model: nn.Module,
    x_bg: np.ndarray,
    x_eval: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Oblicza wartości SHAP (GradientExplainer) dla MLP (seed 42)."""
    wrapper = Logit2DWrapper(model).to(device)
    wrapper.eval()
    bg_t = torch.from_numpy(x_bg.astype(np.float32)).to(device)
    ev_t = torch.from_numpy(x_eval.astype(np.float32)).to(device)
    explainer = shap.GradientExplainer(wrapper, bg_t)
    sv = explainer.shap_values(ev_t)
    if isinstance(sv, list):
        sv = sv[0]
    return _unwrap_shap_array(sv, expected_ndim=2)


def compute_shap_gru(
    model: nn.Module,
    bg_seq: np.ndarray,
    bg_stat: np.ndarray,
    ev_seq: np.ndarray,
    ev_stat: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Oblicza wartości SHAP (GradientExplainer) dla dwuwejściowego F1BattleGRU.
    Wyłącza na czas backward cuDNN RNN (wymagane przez PyTorch w trybie eval()).
    """
    wrapper = Logit2DWrapper(model).to(device)
    wrapper.eval()
    bg_s = torch.from_numpy(bg_seq.astype(np.float32)).to(device)
    bg_t = torch.from_numpy(bg_stat.astype(np.float32)).to(device)
    ev_s = torch.from_numpy(ev_seq.astype(np.float32)).to(device)
    ev_t = torch.from_numpy(ev_stat.astype(np.float32)).to(device)

    with torch.backends.cudnn.flags(enabled=False):
        try:
            explainer = shap.GradientExplainer(wrapper, [bg_s, bg_t])
            sv = explainer.shap_values([ev_s, ev_t])
            if isinstance(sv, list) and len(sv) == 1 and isinstance(sv[0], list):
                sv = sv[0]
            sv_seq = _unwrap_shap_array(sv[0], expected_ndim=3)
            sv_stat = _unwrap_shap_array(sv[1], expected_ndim=2)
            return sv_seq, sv_stat
        except Exception as exc:
            logger.warning(f"SHAP GradientExplainer dla GRU rzucił wyjątek ({exc}) — przełączam na Integrated Gradients.")
            # Awaryjne Integrated Gradients (32 kroki względem średniej z tła)
            base_s = bg_s.mean(dim=0, keepdim=True)
            base_t = bg_t.mean(dim=0, keepdim=True)
            steps = 32
            grads_s = torch.zeros_like(ev_s)
            grads_t = torch.zeros_like(ev_t)
            for alpha in torch.linspace(0.0, 1.0, steps, device=device):
                inp_s = (base_s + alpha * (ev_s - base_s)).detach().requires_grad_(True)
                inp_t = (base_t + alpha * (ev_t - base_t)).detach().requires_grad_(True)
                out = wrapper(inp_s, inp_t).sum()
                gs, gt = torch.autograd.grad(out, [inp_s, inp_t])
                grads_s += gs.detach()
                grads_t += gt.detach()
            sv_seq = ((ev_s - base_s) * (grads_s / steps)).cpu().numpy()
            sv_stat = ((ev_t - base_t) * (grads_t / steps)).cpu().numpy()
            return sv_seq, sv_stat


def analyze_disagreement_and_circuits(
    npz_data: dict,
    p_gru_ood: np.ndarray,
    p_mlp_ood: np.ndarray,
    thr_gru: float,
    thr_mlp: float,
    tab_names: list[str],
    seq_names: list[str],
    meta_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    Forensyka błędów na ood_eval (2026):
    1) Profil sytuacji, gdzie MLP trafia, a GRU się myli (FP oraz FN),
    2) Rozbicie PR-AUC po konkretnych wyścigach / torach (jeśli meta.parquet pasuje wiersz-w-wiersz).
    """
    m_ood = npz_data["split"] == "ood_eval"
    y_ood = npz_data["y"][m_ood].astype(int)
    x_tab_ood = npz_data["X_tab"][m_ood]
    x_seq_ood = npz_data["X_seq"][m_ood]

    err_gru = np.abs(y_ood - p_gru_ood)
    err_mlp = np.abs(y_ood - p_mlp_ood)
    # Różnica błędu > 0 oznacza, że GRU pomyliło się wyraźniej niż MLP
    gru_worse = (err_gru - err_mlp) > 0.15
    mlp_worse = (err_mlp - err_gru) > 0.15

    pred_gru = (p_gru_ood >= thr_gru).astype(int)
    pred_mlp = (p_mlp_ood >= thr_mlp).astype(int)
    gru_fp_only = (y_ood == 0) & (pred_gru == 1) & (pred_mlp == 0)
    gru_fn_only = (y_ood == 1) & (pred_gru == 0) & (pred_mlp == 1)

    logger.info(
        f"Forensyka OOD 2026 (n={len(y_ood)}): "
        f"GRU dużo gorsze niż MLP (Δ|err|>0.15): {gru_worse.sum()} | "
        f"MLP dużo gorsze niż GRU: {mlp_worse.sum()} | "
        f"Wyłączne FP GRU: {gru_fp_only.sum()} | Wyłączne FN GRU: {gru_fn_only.sum()}"
    )

    # Które cechy najbardziej wyróżniają przypadki "GRU dużo gorsze niż MLP" na tle całego OOD?
    profile_rows = []
    for i, name in enumerate(tab_names):
        v_all = x_tab_ood[:, i]
        v_bad = x_tab_ood[gru_worse, i] if gru_worse.any() else v_all
        v_fp = x_tab_ood[gru_fp_only, i] if gru_fp_only.any() else v_all
        v_fn = x_tab_ood[gru_fn_only, i] if gru_fn_only.any() else v_all
        profile_rows.append({
            "feature": name,
            "mean_ood_all": round(float(np.mean(v_all)), 3),
            "mean_gru_worse": round(float(np.mean(v_bad)), 3),
            "diff_worse_vs_all": round(float(np.mean(v_bad) - np.mean(v_all)), 3),
            "mean_gru_only_FP": round(float(np.mean(v_fp)), 3),
            "mean_gru_only_FN": round(float(np.mean(v_fn)), 3),
        })

    # Dodajemy cechy tylko z GRU (krok t oraz historia 5 okrążeń)
    for extra in ("seq_is_neutralized", "seq_had_pit"):
        if extra in seq_names:
            j = seq_names.index(extra)
            v_all = (x_seq_ood[:, :, j] > 0.5).any(axis=1).astype(float)
            v_bad = v_all[gru_worse] if gru_worse.any() else v_all
            v_fp = v_all[gru_fp_only] if gru_fp_only.any() else v_all
            v_fn = v_all[gru_fn_only] if gru_fn_only.any() else v_all
            profile_rows.append({
                "feature": f"{extra} (any 5-lap)",
                "mean_ood_all": round(float(np.mean(v_all)), 3),
                "mean_gru_worse": round(float(np.mean(v_bad)), 3),
                "diff_worse_vs_all": round(float(np.mean(v_bad) - np.mean(v_all)), 3),
                "mean_gru_only_FP": round(float(np.mean(v_fp)), 3),
                "mean_gru_only_FN": round(float(np.mean(v_fn)), 3),
            })

    # Dodatkowo rozrzut zmian luki w oknie 5 okrążeń (zmienność dynamiki w 2026)
    if "seq_delta_gap" in seq_names:
        j = seq_names.index("seq_delta_gap")
        v_vol = np.std(x_seq_ood[:, :, j], axis=1)
        profile_rows.append({
            "feature": "std(seq_delta_gap, 5 laps)",
            "mean_ood_all": round(float(np.mean(v_vol)), 3),
            "mean_gru_worse": round(float(np.mean(v_vol[gru_worse])) if gru_worse.any() else 0.0, 3),
            "diff_worse_vs_all": round(float(np.mean(v_vol[gru_worse]) - np.mean(v_vol)) if gru_worse.any() else 0.0, 3),
            "mean_gru_only_FP": round(float(np.mean(v_vol[gru_fp_only])) if gru_fp_only.any() else 0.0, 3),
            "mean_gru_only_FN": round(float(np.mean(v_vol[gru_fn_only])) if gru_fn_only.any() else 0.0, 3),
        })

    df_profile = pd.DataFrame(profile_rows).reindex(
        pd.DataFrame(profile_rows)["diff_worse_vs_all"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)

    # Rozbicie po Grand Prix z pairs_full_meta.parquet
    df_circuits = None
    if meta_path.exists():
        meta_df = pd.read_parquet(meta_path)
        if len(meta_df) == len(npz_data["y"]):
            sub_meta = meta_df.loc[m_ood].reset_index(drop=True)
            event_col = next(
                (c for c in meta_df.columns if c.lower() in ("eventname", "event", "gp", "grand_prix", "circuit", "round_name", "track")),
                None,
            )
            if event_col is not None:
                c_rows = []
                for ev, grp in sub_meta.groupby(event_col, sort=False):
                    idx = grp.index.values
                    yg = y_ood[idx]
                    if yg.sum() < 5 or yg.sum() == len(yg):
                        continue
                    ap_g = float(average_precision_score(yg, p_gru_ood[idx]))
                    ap_m = float(average_precision_score(yg, p_mlp_ood[idx]))
                    c_rows.append({
                        "event": str(ev),
                        "n": len(idx),
                        "overtakes": int(yg.sum()),
                        "rate_%": round(100.0 * yg.mean(), 1),
                        "gru_pr_auc": round(ap_g, 4),
                        "mlp_pr_auc": round(ap_m, 4),
                        "gru_minus_mlp": round(ap_g - ap_m, 4),
                    })
                if c_rows:
                    df_circuits = pd.DataFrame(c_rows).sort_values("gru_minus_mlp").reset_index(drop=True)
        else:
            logger.warning(f"Rozmiar {meta_path.name} ({len(meta_df)}) != dataset ({len(npz_data['y'])}) — pomijam analizę torów.")

    return df_profile, df_circuits


def plot_perm_importance(
    pi_gru_id: pd.DataFrame,
    pi_gru_ood: pd.DataFrame,
    pi_mlp_id: pd.DataFrame,
    pi_mlp_ood: pd.DataFrame,
    save_path: Path,
) -> None:
    """Porównanie Top-14 cech Permutation Importance (ID vs OOD) dla GRU i MLP."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    for ax, df_id, df_ood, title in [
        (axes[0], pi_gru_id, pi_gru_ood, "F1BattleGRU — Permutation Importance (Δ PR-AUC)"),
        (axes[1], pi_mlp_id, pi_mlp_ood, "MLP — Permutation Importance (Δ PR-AUC)"),
    ]:
        merged = df_id[["feature", "drop_mean"]].merge(
            df_ood[["feature", "drop_mean"]], on="feature", suffixes=("_id", "_ood")
        )
        merged["max_imp"] = merged[["drop_mean_id", "drop_mean_ood"]].max(axis=1)
        top = merged.sort_values("max_imp", ascending=False).head(14).iloc[::-1]

        y_pos = np.arange(len(top))
        h = 0.36
        ax.barh(y_pos + h / 2, top["drop_mean_id"], h, label="Test ID (2025)", color="#4c72b0", alpha=0.9)
        ax.barh(y_pos - h / 2, top["drop_mean_ood"], h, label="Test OOD (2026)", color="#c44e52", alpha=0.9)
        ax.axvline(0.0, color="black", lw=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top["feature"], fontsize=9)
        ax.set_xlabel("Spadek PR-AUC po przetasowaniu cechy (wyżej = ważniejsza)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        ax.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Zapisano wykres Permutation Importance: {save_path}")


def plot_gru_temporal_diagnostics(
    steps_id: pd.DataFrame,
    steps_ood: pd.DataFrame,
    grid_id: np.ndarray,
    grid_ood: np.ndarray,
    seq_names: list[str],
    save_path: Path,
) -> None:
    """Wykres 1x3: waga kroków czasowych + heatmapy 12 cech x 5 okrążeń (ID vs OOD)."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), gridspec_kw={"width_ratios": [1.0, 1.15, 1.15]})
    step_short = ["t-4", "t-3", "t-2", "t-1", "t"]

    # Panel 1: waga całych kroków czasowych
    ax0 = axes[0]
    x = np.arange(len(step_short))
    w = 0.36
    ax0.bar(x - w / 2, steps_id["drop_mean"], w, yerr=steps_id["drop_std"], capsize=3, label="Test ID (2025)", color="#4c72b0")
    ax0.bar(x + w / 2, steps_ood["drop_mean"], w, yerr=steps_ood["drop_std"], capsize=3, label="Test OOD (2026)", color="#c44e52")
    ax0.axhline(0.0, color="black", lw=0.8)
    ax0.set_xticks(x)
    ax0.set_xticklabels(step_short, fontsize=10)
    ax0.set_ylabel("Spadek PR-AUC po przetasowaniu kroku")
    ax0.set_title("Wkład kroków czasowych w GRU\n(ID vs OOD)", fontsize=11, fontweight="bold")
    ax0.grid(axis="y", alpha=0.3)
    ax0.legend(fontsize=9)

    # Panel 2 i 3: heatmapy cech x okrążenia
    vmax = float(max(np.max(np.abs(grid_id)), np.max(np.abs(grid_ood)), 0.01))
    clean_names = [n.replace("seq_", "") for n in seq_names]
    for ax, grid, title in [
        (axes[1], grid_id, "GRU: cecha × krok | Test ID (2025)"),
        (axes[2], grid_ood, "GRU: cecha × krok | Test OOD (2026)"),
    ]:
        im = ax.imshow(grid, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=vmax)
        ax.set_xticks(range(len(step_short)))
        ax.set_xticklabels(step_short, fontsize=9.5)
        ax.set_yticks(range(len(clean_names)))
        ax.set_yticklabels(clean_names, fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                val = grid[r, c]
                if abs(val) >= 0.002:
                    txt_c = "white" if val > 0.55 * vmax else "black"
                    ax.text(c, r, f"{val:.3f}", ha="center", va="center", fontsize=7.5, color=txt_c)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Δ PR-AUC")

    plt.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Zapisano wykres diagnostyki czasowej GRU: {save_path}")


def plot_shap_summary_comparison(
    gru_shap_df: pd.DataFrame,
    mlp_shap_df: pd.DataFrame,
    sv_mlp_ood: np.ndarray,
    x_mlp_ood_sample: np.ndarray,
    tab_names: list[str],
    save_bar_path: Path,
    save_beeswarm_path: Path,
) -> None:
    """Rysuje porównanie średniego |SHAP| (ID vs OOD) oraz wykres Beeswarm dla MLP na OOD."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, df, title in [
        (axes[0], gru_shap_df, "F1BattleGRU — średnie |SHAP| (ID vs OOD)"),
        (axes[1], mlp_shap_df, "MLP — średnie |SHAP| (ID vs OOD)"),
    ]:
        top = df.sort_values("mean_abs_id", ascending=False).head(14).iloc[::-1]
        y_pos = np.arange(len(top))
        h = 0.36
        ax.barh(y_pos + h / 2, top["mean_abs_id"], h, label="Test ID (2025)", color="#4c72b0", alpha=0.9)
        ax.barh(y_pos - h / 2, top["mean_abs_ood"], h, label="Test OOD (2026)", color="#c44e52", alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top["feature"], fontsize=9)
        ax.set_xlabel("Średni bezwzględny wpływ na logit wyprzedzenia |SHAP|")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        ax.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    fig.savefig(save_bar_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Zapisano porównanie |SHAP| (GRU vs MLP): {save_bar_path}")

    # Klasyczny Beeswarm SHAP dla MLP na 2026 OOD
    plt.figure(figsize=(10, 7.5))
    shap.summary_plot(
        sv_mlp_ood,
        features=x_mlp_ood_sample,
        feature_names=tab_names,
        max_display=15,
        show=False,
    )
    plt.title("SHAP Beeswarm — MLP (HPO) na Test OOD (2026)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_beeswarm_path, dpi=180, bbox_inches="tight")
    plt.close()
    logger.info(f"Zapisano SHAP Beeswarm (MLP OOD): {save_beeswarm_path}")


def main():
    parser = argparse.ArgumentParser(description="Etap 4 (cz. 2): XAI i diagnostyka spadku GRU na 2026 OOD.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    parser.add_argument("--variant", choices=["hpo", "baseline"], default="hpo")
    parser.add_argument("--n-repeats", type=int, default=10, help="Liczba powtórzeń dla Permutation Importance")
    parser.add_argument("--shap-samples", type=int, default=500, help="Liczba próbek do estymacji SHAP")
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
    with open(proc_dir / f"feature_artifacts_{args.mode}.json", encoding="utf-8") as f:
        artifacts = json.load(f)

    tab_names: list[str] = artifacts["tab_features"]
    seq_names: list[str] = artifacts["seq_features"]
    stat_names: list[str] = artifacts["static_features"]

    logger.info("=" * 94)
    logger.info(f"START XAI & DIAGNOSTYKI OOD | wariant: {args.variant} | urządzenie: {device}")
    logger.info("=" * 94)

    gru_models, thr_gru = load_ensemble("gru", args.variant, seeds, cfg, ckpt_dir, device)
    mlp_models, thr_mlp = load_ensemble("mlp", args.variant, seeds, cfg, ckpt_dir, device)

    m_tr = npz_data["split"] == "train"
    m_id = npz_data["split"] == "test_id"
    m_ood = npz_data["split"] == "ood_eval"

    # 1. PRZESUNIĘCIE ROZKŁADÓW I SIŁY CECH (2025 -> 2026)
    df_shift = analyze_feature_shift(npz_data, tab_names, seq_names)
    df_shift.to_csv(metrics_dir / f"xai_feature_shift_{run_ts}.csv", index=False)

    print("\n" + "=" * 114)
    print("1. PRZESUNIĘCIE CECH: TEST ID (2025) -> TEST OOD (2026) — POSORTOWANE WG SPADKU JEDNOWYMIAROWEGO ROC-AUC")
    print("=" * 114)
    print(df_shift.sort_values("delta_auc").head(14).drop(columns=["ks_p"]).to_string(index=False))
    print("=" * 114)

    print("\n--- TOP 10 CECH Z NAJWIĘKSZYM PRZESUNIĘCIEM ROZKŁADU (STATYSTYKA KS) ---")
    print(df_shift.sort_values("ks_stat", ascending=False).head(10).drop(columns=["ks_p"]).to_string(index=False))

    # 2. PERMUTATION IMPORTANCE (GRU vs MLP na ID i OOD)
    logger.info("Liczenie Permutation Importance (GRU i MLP na test_id oraz ood_eval)...")
    pi_gru_id = perm_importance_gru(
        gru_models, npz_data["X_seq"][m_id], npz_data["X_static"][m_id], npz_data["y"][m_id],
        seq_names, stat_names, device, n_repeats=args.n_repeats, seed=42,
    )
    pi_gru_ood = perm_importance_gru(
        gru_models, npz_data["X_seq"][m_ood], npz_data["X_static"][m_ood], npz_data["y"][m_ood],
        seq_names, stat_names, device, n_repeats=args.n_repeats, seed=43,
    )
    pi_mlp_id = perm_importance_mlp(
        mlp_models, npz_data["X_tab"][m_id], npz_data["y"][m_id],
        tab_names, device, n_repeats=args.n_repeats, seed=42,
    )
    pi_mlp_ood = perm_importance_mlp(
        mlp_models, npz_data["X_tab"][m_ood], npz_data["y"][m_ood],
        tab_names, device, n_repeats=args.n_repeats, seed=43,
    )

    pi_gru_cmp = pi_gru_id.merge(pi_gru_ood, on=["feature", "group"], suffixes=("_id", "_ood"))
    pi_gru_cmp["delta_ood_minus_id"] = pi_gru_cmp["drop_mean_ood"] - pi_gru_cmp["drop_mean_id"]
    pi_gru_cmp.to_csv(metrics_dir / f"xai_perm_importance_gru_{run_ts}.csv", index=False)

    pi_mlp_cmp = pi_mlp_id.merge(pi_mlp_ood, on=["feature", "group"], suffixes=("_id", "_ood"))
    pi_mlp_cmp["delta_ood_minus_id"] = pi_mlp_cmp["drop_mean_ood"] - pi_mlp_cmp["drop_mean_id"]
    pi_mlp_cmp.to_csv(metrics_dir / f"xai_perm_importance_mlp_{run_ts}.csv", index=False)

    print("\n" + "=" * 102)
    print("2A. PERMUTATION IMPORTANCE — F1BattleGRU (TOP 12 + cechy z UJEMNYM spadkiem na OOD = szkodliwe!)")
    print("=" * 102)
    print(pi_gru_cmp.sort_values("drop_mean_id", ascending=False).head(12).round(4).to_string(index=False))
    harmful_gru = pi_gru_cmp[pi_gru_cmp["drop_mean_ood"] < -0.0005].sort_values("drop_mean_ood")
    if not harmful_gru.empty:
        print("\n>>> UWAGA! Cechy w GRU, których przetasowanie POPRAWIA PR-AUC na 2026 OOD (aktywnie szkodzą!):")
        print(harmful_gru.round(4).to_string(index=False))

    print("\n" + "=" * 102)
    print("2B. PERMUTATION IMPORTANCE — MLP (TOP 12 na Test ID vs Test OOD)")
    print("=" * 102)
    print(pi_mlp_cmp.sort_values("drop_mean_id", ascending=False).head(12).round(4).to_string(index=False))

    # 3. TEST PAMIĘCI CZASOWEJ GRU
    logger.info("Liczenie diagnostyki czasowej GRU (test wyłączenia historii + heatmapa 12x5)...")
    abl_id, steps_id, grid_id = gru_temporal_diagnostics(
        gru_models, npz_data["X_seq"][m_id], npz_data["X_static"][m_id], npz_data["y"][m_id],
        seq_names, device, n_repeats_step=args.n_repeats, n_repeats_grid=5, seed=42,
    )
    abl_ood, steps_ood, grid_ood = gru_temporal_diagnostics(
        gru_models, npz_data["X_seq"][m_ood], npz_data["X_static"][m_ood], npz_data["y"][m_ood],
        seq_names, device, n_repeats_step=args.n_repeats, n_repeats_grid=5, seed=43,
    )

    df_abl = pd.DataFrame([{"split": "test_id (2025)", **abl_id}, {"split": "ood_eval (2026)", **abl_ood}])
    df_abl.to_csv(metrics_dir / f"xai_gru_history_ablation_{run_ts}.csv", index=False)

    print("\n" + "=" * 114)
    print("3A. TEST WYŁĄCZENIA HISTORII W GRU (powielenie t / wyzerowanie historii / przetasowanie t-4..t-1)")
    print("=" * 114)
    print(df_abl.round(4).to_string(index=False))
    print("=" * 114)

    df_steps_cmp = steps_id.merge(steps_ood, on="step", suffixes=("_id", "_ood"))
    print("\n3B. WKŁAD POSZCZEGÓLNYCH OKRĄŻEŃ W OKNIE GRU (Δ PR-AUC po przetasowaniu kroku):")
    print(df_steps_cmp.round(4).to_string(index=False))

    # 4. SHAP (seed=42 jako reprezentant, na losowej próbie tła z train)
    logger.info(f"Liczenie SHAP (GradientExplainer, tło=256 z train, próbka={args.shap_samples})...")
    rng = np.random.default_rng(42)
    idx_bg = rng.choice(int(m_tr.sum()), size=min(256, int(m_tr.sum())), replace=False)
    idx_id_s = rng.choice(int(m_id.sum()), size=min(args.shap_samples, int(m_id.sum())), replace=False)
    idx_ood_s = rng.choice(int(m_ood.sum()), size=min(args.shap_samples, int(m_ood.sum())), replace=False)

    sv_mlp_id = compute_shap_mlp(
        mlp_models[0], npz_data["X_tab"][m_tr][idx_bg], npz_data["X_tab"][m_id][idx_id_s], device
    )
    sv_mlp_ood = compute_shap_mlp(
        mlp_models[0], npz_data["X_tab"][m_tr][idx_bg], npz_data["X_tab"][m_ood][idx_ood_s], device
    )

    sv_gru_seq_id, sv_gru_stat_id = compute_shap_gru(
        gru_models[0],
        npz_data["X_seq"][m_tr][idx_bg], npz_data["X_static"][m_tr][idx_bg],
        npz_data["X_seq"][m_id][idx_id_s], npz_data["X_static"][m_id][idx_id_s],
        device,
    )
    sv_gru_seq_ood, sv_gru_stat_ood = compute_shap_gru(
        gru_models[0],
        npz_data["X_seq"][m_tr][idx_bg], npz_data["X_static"][m_tr][idx_bg],
        npz_data["X_seq"][m_ood][idx_ood_s], npz_data["X_static"][m_ood][idx_ood_s],
        device,
    )

    # Agregacja |SHAP| po 5 krokach dla cech sekwencyjnych GRU
    gru_shap_rows = []
    for j, name in enumerate(seq_names):
        gru_shap_rows.append({
            "feature": name,
            "group": "seq",
            "mean_abs_id": float(np.mean(np.abs(sv_gru_seq_id[:, :, j]).sum(axis=1))),
            "mean_abs_ood": float(np.mean(np.abs(sv_gru_seq_ood[:, :, j]).sum(axis=1))),
        })
    for k, name in enumerate(stat_names):
        gru_shap_rows.append({
            "feature": name,
            "group": "static",
            "mean_abs_id": float(np.mean(np.abs(sv_gru_stat_id[:, k]))),
            "mean_abs_ood": float(np.mean(np.abs(sv_gru_stat_ood[:, k]))),
        })
    df_shap_gru = pd.DataFrame(gru_shap_rows).sort_values("mean_abs_id", ascending=False).reset_index(drop=True)
    df_shap_gru.to_csv(metrics_dir / f"xai_shap_gru_{run_ts}.csv", index=False)

    df_shap_mlp = pd.DataFrame({
        "feature": tab_names,
        "mean_abs_id": np.mean(np.abs(sv_mlp_id), axis=0),
        "mean_abs_ood": np.mean(np.abs(sv_mlp_ood), axis=0),
    }).sort_values("mean_abs_id", ascending=False).reset_index(drop=True)
    df_shap_mlp.to_csv(metrics_dir / f"xai_shap_mlp_{run_ts}.csv", index=False)

    # 5. FORENSYKA ROZBIEŻNOŚCI (GRU vs MLP NA OOD 2026) + TORY
    p_gru_ood = predict_ensemble_gru(gru_models, npz_data["X_seq"][m_ood], npz_data["X_static"][m_ood], device)
    p_mlp_ood = predict_ensemble_tab(mlp_models, npz_data["X_tab"][m_ood], device)

    df_profile, df_circuits = analyze_disagreement_and_circuits(
        npz_data, p_gru_ood, p_mlp_ood, thr_gru, thr_mlp, tab_names, seq_names,
        proc_dir / f"pairs_{args.mode}_meta.parquet",
    )
    df_profile.to_csv(metrics_dir / f"xai_ood_disagreement_profile_{run_ts}.csv", index=False)

    print("\n" + "=" * 108)
    print("4. FORENSYKA OOD 2026 — PROFIL SYTUACJI, GDZIE GRU MYLI SIĘ MOCNIEJ NIŻ MLP (TOP 12 RÓŻNIC)")
    print("=" * 108)
    print(df_profile.head(12).to_string(index=False))
    print("=" * 108)

    if df_circuits is not None:
        df_circuits.to_csv(metrics_dir / f"xai_ood_by_event_{run_ts}.csv", index=False)
        print("\n" + "=" * 94)
        print("5. ROZBICIE OOD 2026 PO WYŚCIGACH (GDZIE GRU NAJBARDZIEJ PRZEGRYWA Z MLP)")
        print("=" * 94)
        print(df_circuits.to_string(index=False))
        print("=" * 94)

    # WYKRESY
    plot_perm_importance(
        pi_gru_id, pi_gru_ood, pi_mlp_id, pi_mlp_ood,
        figures_dir / f"xai_perm_importance_{run_ts}.png",
    )
    plot_gru_temporal_diagnostics(
        steps_id, steps_ood, grid_id, grid_ood, seq_names,
        figures_dir / f"xai_gru_temporal_heatmap_{run_ts}.png",
    )
    plot_shap_summary_comparison(
        df_shap_gru, df_shap_mlp, sv_mlp_ood, npz_data["X_tab"][m_ood][idx_ood_s], tab_names,
        figures_dir / f"xai_shap_gru_vs_mlp_{run_ts}.png",
        figures_dir / f"xai_shap_beeswarm_mlp_ood_{run_ts}.png",
    )

    logger.info(f"Diagnostyka XAI zakończona. Raporty w {metrics_dir}, wykresy w {figures_dir}.")


if __name__ == "__main__":
    main()