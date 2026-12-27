import json
import pickle
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import yaml

# Obsługa dwóch trybów uruchomienia:
# 1) wewnątrz repozytorium GitHub (src/models)
# 2) jako samodzielna paczka pobrana z Hugging Face Hub (models/ obok inference.py)
_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from src.models import build_model
except ImportError:
    from models import build_model

ModelChoice = Literal["hybrid", "gru", "mlp", "resnet", "resnet_pca"]

DEFAULT_SEEDS = (42, 123, 777)
STATIC_BIN_FEATURES = ("is_wet_compound", "rainfall", "is_street_circuit")
SEQ_BIN_FEATURES = ("seq_in_1s_window", "seq_is_neutralized", "seq_had_pit")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


MODEL_CONFIG_KEYS = {
    "mlp": "mlp",
    "resnet": "tabular_resnet",
    "resnet_pca": "tabular_resnet",
    "gru": "battle_gru",
}


def _merge_ckpt_config(base_cfg: dict, ckpt: dict, model_name: str) -> dict:
    """Łączy bazowy config.yaml z model_config zapisanym w checkpoincie."""
    cfg = json.loads(json.dumps(base_cfg)) if base_cfg else {}
    cfg.setdefault("models", {})
    mc = ckpt.get("model_config")
    if isinstance(mc, dict):
        if any(k in mc for k in ("mlp", "tabular_resnet", "battle_gru")):
            cfg["models"].update(mc)
        else:
            cfg["models"][MODEL_CONFIG_KEYS[model_name]] = mc
    return cfg


class F1OvertakePredictor:
    """
    Samowystarczalny silnik inferencji dla F1 Overtake Predictor.
    Obsługuje wszystkie 4 architektury (gru, mlp, resnet, resnet_pca) oraz
    domyślną skalibrowaną Hybrydę GRU + MLP (50/50, Platt Scaling).
    """

    def __init__(
        self,
        checkpoints_dir: str | Path,
        preprocessors_path: str | Path,
        artifacts_path: str | Path,
        hybrid_config_path: str | Path | None = None,
        config_path: str | Path | None = None,
        models_to_load: tuple[str, ...] = ("gru", "mlp"),
        seeds: tuple[int, ...] = DEFAULT_SEEDS,
        device: str | None = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.checkpoints_dir = Path(checkpoints_dir)
        self.seeds = tuple(seeds)

        with open(preprocessors_path, "rb") as f:
            self.preprocessors = pickle.load(f)
        with open(artifacts_path, "r", encoding="utf-8") as f:
            self.artifacts = json.load(f)

        self.base_cfg = {}
        if config_path is not None and Path(config_path).exists():
            with open(config_path, "r", encoding="utf-8") as f:
                self.base_cfg = yaml.safe_load(f) or {}

        self.hybrid_cfg = {"w_gru": 0.50, "w_mlp": 0.50, "thr_50_50": 0.35}
        if hybrid_config_path is not None and Path(hybrid_config_path).exists():
            with open(hybrid_config_path, "r", encoding="utf-8") as f:
                raw_h = json.load(f)
            self.hybrid_cfg.update(raw_h)

        self.tab_features: list[str] = self.artifacts["tab_features"]
        self.tab_cont_features: list[str] = self.artifacts["tab_cont_features"]
        self.tab_bin_features: list[str] = self.artifacts["tab_bin_features"]
        self.seq_features: list[str] = self.artifacts["seq_features"]
        self.static_features: list[str] = self.artifacts["static_features"]

        self.ensembles: dict[str, list[dict]] = {}
        self.thresholds: dict[str, float] = {}
        for m_name in models_to_load:
            self._load_family(m_name)

        self.thresholds["hybrid"] = float(self.hybrid_cfg.get("thr_50_50", 0.35))

    @classmethod
    def from_local_repo(
        cls,
        repo_root: str | Path = _ROOT_DIR,
        models_to_load: tuple[str, ...] = ("gru", "mlp"),
        device: str | None = None,
    ) -> "F1OvertakePredictor":
        root = Path(repo_root)
        return cls(
            checkpoints_dir=root / "results" / "checkpoints",
            preprocessors_path=root / "data" / "processed" / "preprocessors_full.pkl",
            artifacts_path=root / "data" / "processed" / "feature_artifacts_full.json",
            hybrid_config_path=root / "results" / "metrics" / "adapt_hybrid_config.json",
            config_path=root / "configs" / "config.yaml",
            models_to_load=models_to_load,
            device=device,
        )

    @classmethod
    def from_bundle_dir(
        cls,
        bundle_dir: str | Path,
        models_to_load: tuple[str, ...] = ("gru", "mlp"),
        device: str | None = None,
    ) -> "F1OvertakePredictor":
        bdir = Path(bundle_dir)
        return cls(
            checkpoints_dir=bdir / "checkpoints",
            preprocessors_path=bdir / "preprocessors_full.pkl",
            artifacts_path=bdir / "feature_artifacts_full.json",
            hybrid_config_path=bdir / "adapt_hybrid_config.json",
            config_path=bdir / "config.yaml",
            models_to_load=models_to_load,
            device=device,
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        models_to_load: tuple[str, ...] = ("gru", "mlp"),
        revision: str | None = None,
        device: str | None = None,
    ) -> "F1OvertakePredictor":
        """Pobiera kompletną paczkę z Hugging Face Hub i inicjalizuje predyktor."""
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(repo_id=repo_id, revision=revision)
        return cls.from_bundle_dir(local_dir, models_to_load=models_to_load, device=device)

    def _load_family(self, model_name: str) -> None:
        members = []
        thrs = []
        for seed in self.seeds:
            path = self.checkpoints_dir / f"{model_name}_hpo_adapted_seed{seed}.pt"
            if not path.exists():
                raise FileNotFoundError(f"Brak checkpointu: {path}")
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            cfg = _merge_ckpt_config(self.base_cfg, ckpt, model_name)
            model: nn.Module = build_model(model_name, ckpt["dims"], cfg).to(self.device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            members.append({
                "model": model,
                "dataset_type": str(ckpt["dataset_type"]),
                "platt_a": float(ckpt.get("platt_a", 1.0)),
                "platt_b": float(ckpt.get("platt_b", 0.0)),
                "threshold": float(ckpt.get("best_threshold", 0.5)),
            })
            thrs.append(float(ckpt.get("best_threshold", 0.5)))
        self.ensembles[model_name] = members
        self.thresholds[model_name] = float(np.mean(thrs))

    # ------------------------------------------------------------------
    # Preprocessing surowych cech (pod demo Gradio / dane LIVE)
    # ------------------------------------------------------------------
    def preprocess_tab(self, raw_tab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Przekształca surowe cechy (N, 26) w kolejności `self.tab_features`
        na przeskalowane `X_tab` (N, 26) oraz `X_tab_pca` (N, 20).
        """
        arr = np.asarray(raw_tab, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        n_cont = len(self.tab_cont_features)
        x_cont = arr[:, :n_cont].copy()
        x_bin = np.nan_to_num(arr[:, n_cont:], nan=0.0)

        medians = np.asarray(self.preprocessors["tab_medians"], dtype=np.float64)
        nan_mask = np.isnan(x_cont)
        if nan_mask.any():
            x_cont[nan_mask] = np.take(medians, np.where(nan_mask)[1])

        x_cont_scaled = self.preprocessors["tab_scaler"].transform(x_cont)
        x_tab = np.concatenate([x_cont_scaled, x_bin], axis=1).astype(np.float32)

        x_pca_cont = self.preprocessors["pca"].transform(x_cont_scaled)
        x_tab_pca = np.concatenate([x_pca_cont, x_bin], axis=1).astype(np.float32)
        return x_tab, x_tab_pca

    def preprocess_static(self, raw_static: np.ndarray) -> np.ndarray:
        """Przekształca surowe cechy statyczne (N, 14) w kolejności `self.static_features`."""
        arr = np.asarray(raw_static, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        n_cont = len(self.static_features) - len(STATIC_BIN_FEATURES)
        x_cont = arr[:, :n_cont].copy()
        x_bin = np.nan_to_num(arr[:, n_cont:], nan=0.0)

        medians = np.asarray(self.preprocessors["stat_medians"], dtype=np.float64)
        nan_mask = np.isnan(x_cont)
        if nan_mask.any():
            x_cont[nan_mask] = np.take(medians, np.where(nan_mask)[1])

        x_cont_scaled = self.preprocessors["stat_scaler"].transform(x_cont)
        return np.concatenate([x_cont_scaled, x_bin], axis=1).astype(np.float32)

    def preprocess_seq(self, raw_seq: np.ndarray) -> np.ndarray:
        """Przekształca surowe sekwencje (N, 5, 12) w kolejności `self.seq_features`."""
        arr = np.asarray(raw_seq, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        n, t, _ = arr.shape
        n_cont = len(self.seq_features) - len(SEQ_BIN_FEATURES)
        x_cont = arr[:, :, :n_cont].reshape(n * t, n_cont).copy()
        x_bin = np.nan_to_num(arr[:, :, n_cont:], nan=0.0)

        medians = np.asarray(self.preprocessors["seq_medians"], dtype=np.float64)
        nan_mask = np.isnan(x_cont)
        if nan_mask.any():
            x_cont[nan_mask] = np.take(medians, np.where(nan_mask)[1])

        x_cont_scaled = self.preprocessors["seq_scaler"].transform(x_cont).reshape(n, t, n_cont)
        return np.concatenate([x_cont_scaled, x_bin], axis=2).astype(np.float32)

    # ------------------------------------------------------------------
    # Inferencja na przeskalowanych tensorach
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _predict_family(
        self,
        model_name: str,
        x_tab: np.ndarray | None = None,
        x_tab_pca: np.ndarray | None = None,
        x_seq: np.ndarray | None = None,
        x_static: np.ndarray | None = None,
        batch_size: int = 1024,
    ) -> np.ndarray:
        if model_name not in self.ensembles:
            raise ValueError(f"Model '{model_name}' nie został załadowany. Dostępne: {list(self.ensembles.keys())}")

        members = self.ensembles[model_name]
        ds_type = members[0]["dataset_type"]

        if ds_type == "seq":
            if x_seq is None or x_static is None:
                raise ValueError("Model 'gru' wymaga x_seq i x_static.")
            n = len(x_seq)
        elif ds_type in ("tab_pca", "pca"):
            if x_tab_pca is None:
                raise ValueError("Model 'resnet_pca' wymaga x_tab_pca.")
            n = len(x_tab_pca)
        else:
            if x_tab is None:
                raise ValueError(f"Model '{model_name}' wymaga x_tab.")
            n = len(x_tab)

        probs_sum = np.zeros(n, dtype=np.float64)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_p = np.zeros(end - start, dtype=np.float64)
            if ds_type == "seq":
                xs = torch.from_numpy(np.asarray(x_seq[start:end], dtype=np.float32)).to(self.device)
                xt = torch.from_numpy(np.asarray(x_static[start:end], dtype=np.float32)).to(self.device)
                for mem in members:
                    logits = mem["model"](xs, xt).view(-1).cpu().numpy()
                    batch_p += _sigmoid(mem["platt_a"] * logits + mem["platt_b"])
            else:
                src = x_tab_pca if ds_type in ("tab_pca", "pca") else x_tab
                xb = torch.from_numpy(np.asarray(src[start:end], dtype=np.float32)).to(self.device)
                for mem in members:
                    logits = mem["model"](xb).view(-1).cpu().numpy()
                    batch_p += _sigmoid(mem["platt_a"] * logits + mem["platt_b"])
            probs_sum[start:end] = batch_p / len(members)
        return probs_sum

    def predict_proba(
        self,
        model: ModelChoice = "hybrid",
        x_tab: np.ndarray | None = None,
        x_tab_pca: np.ndarray | None = None,
        x_seq: np.ndarray | None = None,
        x_static: np.ndarray | None = None,
        hybrid_w_gru: float = 0.50,
    ) -> dict[str, np.ndarray]:
        """
        Zwraca skalibrowane prawdopodobieństwa wyprzedzenia w oknie [t+1, t+3].
        Dla `model='hybrid'` zwraca również składowe `prob_gru` i `prob_mlp`.
        """
        if model == "hybrid":
            p_gru = self._predict_family("gru", x_seq=x_seq, x_static=x_static)
            p_mlp = self._predict_family("mlp", x_tab=x_tab)
            p = hybrid_w_gru * p_gru + (1.0 - hybrid_w_gru) * p_mlp
            thr = self.thresholds["hybrid"]
            return {
                "prob": p,
                "pred": (p >= thr).astype(int),
                "threshold": np.full_like(p, thr),
                "prob_gru": p_gru,
                "prob_mlp": p_mlp,
            }

        p = self._predict_family(model, x_tab=x_tab, x_tab_pca=x_tab_pca, x_seq=x_seq, x_static=x_static)
        thr = self.thresholds[model]
        return {
            "prob": p,
            "pred": (p >= thr).astype(int),
            "threshold": np.full_like(p, thr),
        }

    def predict_from_raw(
        self,
        raw_tab: np.ndarray,
        raw_seq: np.ndarray | None = None,
        raw_static: np.ndarray | None = None,
        model: ModelChoice = "hybrid",
        hybrid_w_gru: float = 0.50,
    ) -> dict[str, np.ndarray]:
        """Wygodna funkcja end-to-end od surowych cech (w oryginalnych jednostkach F1) do prawdopodobieństwa."""
        x_tab, x_tab_pca = self.preprocess_tab(raw_tab)
        x_seq = self.preprocess_seq(raw_seq) if raw_seq is not None else None
        x_static = self.preprocess_static(raw_static) if raw_static is not None else None
        return self.predict_proba(
            model=model,
            x_tab=x_tab,
            x_tab_pca=x_tab_pca,
            x_seq=x_seq,
            x_static=x_static,
            hybrid_w_gru=hybrid_w_gru,
        )


def _smoke_test() -> None:
    """Weryfikuje działanie wszystkich 4 modeli + Hybrydy oraz zgodność preprocessingu z dataset_full.npz."""
    import pandas as pd
    from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

    predictor = F1OvertakePredictor.from_local_repo(
        models_to_load=("gru", "mlp", "resnet", "resnet_pca")
    )
    print(f"Załadowano modele na urządzenie: {predictor.device}")
    print(f"Progi decyzyjne: { {k: round(v, 3) for k, v in predictor.thresholds.items()} }")

    npz = np.load(_ROOT_DIR / "data" / "processed" / "dataset_full.npz", allow_pickle=True)
    meta = pd.read_parquet(_ROOT_DIR / "data" / "processed" / "pairs_full_meta.parquet")

    # 1. Test zgodności preprocessingu surowych cech (meta.parquet -> X_tab i X_tab_pca)
    sample_idx = np.where(npz["split"] == "ood_eval")[0][:200]
    raw_tab_sample = meta.iloc[sample_idx][predictor.tab_features].to_numpy(dtype=np.float64)
    raw_stat_sample = meta.iloc[sample_idx][predictor.static_features].to_numpy(dtype=np.float64)
    xt_rec, xpca_rec = predictor.preprocess_tab(raw_tab_sample)
    xst_rec = predictor.preprocess_static(raw_stat_sample)
    print("\n--- WERYFIKACJA PREPROCESSINGU (surowe cechy -> tensory) ---")
    print(f"  max |X_tab_rec - X_tab_npz|     = {np.max(np.abs(xt_rec - npz['X_tab'][sample_idx])):.6f}")
    print(f"  max |X_pca_rec - X_pca_npz|     = {np.max(np.abs(xpca_rec - npz['X_tab_pca'][sample_idx])):.6f}")
    print(f"  max |X_static_rec - X_stat_npz| = {np.max(np.abs(xst_rec - npz['X_static'][sample_idx])):.6f}")

    # 2. Test metryk na test_id (2025) oraz ood_eval (2026)
    for sp in ("test_id", "ood_eval"):
        m = npz["split"] == sp
        y = npz["y"][m].astype(int)
        print(f"\n--- SMOKE TEST INFERENCJI: {sp} (n={len(y)}) ---")
        for model_name in ("hybrid", "gru", "mlp", "resnet", "resnet_pca"):
            out = predictor.predict_proba(
                model=model_name,
                x_tab=npz["X_tab"][m],
                x_tab_pca=npz["X_tab_pca"][m],
                x_seq=npz["X_seq"][m],
                x_static=npz["X_static"][m],
            )
            p, pred = out["prob"], out["pred"]
            ap = average_precision_score(y, p)
            roc = roc_auc_score(y, p)
            mf1 = f1_score(y, pred, average="macro", zero_division=0)
            brier = brier_score_loss(y, p)
            print(f"  {model_name:11s} | PR-AUC={ap:.4f} | ROC-AUC={roc:.4f} | Macro-F1={mf1:.4f} | Brier={brier:.4f}")

    # 3. Przykład 1 konkretnego pojedynku z 2026 (podgląd pod przyszłe demo)
    m_ood = np.where(npz["split"] == "ood_eval")[0]
    i0 = m_ood[0]
    row = meta.iloc[i0]
    res0 = predictor.predict_proba(
        model="hybrid",
        x_tab=npz["X_tab"][i0 : i0 + 1],
        x_seq=npz["X_seq"][i0 : i0 + 1],
        x_static=npz["X_static"][i0 : i0 + 1],
    )
    print("\n--- PRZYKŁADOWA PREDYKCJA POJEDYNKU (2026 OOD) ---")
    print(
        f"  {row['event_name']} (okr. {int(row['lap_number'])}): {row['attacker']} goni {row['defender']} "
        f"(gap={row['gap_to_front']:.2f}s, Δopony={row['tyre_life_diff']:+.0f} okr.)"
    )
    print(
        f"  Hybryda: {100*res0['prob'][0]:.1f}% (GRU: {100*res0['prob_gru'][0]:.1f}%, "
        f"MLP: {100*res0['prob_mlp'][0]:.1f}%) | Decyzja: {'WYPRZEDZENIE' if res0['pred'][0] else 'OBRONA'} "
        f"| Prawda z toru: {'WYPRZEDZENIE' if int(row['target']) else 'OBRONA'}"
    )


if __name__ == "__main__":
    _smoke_test()