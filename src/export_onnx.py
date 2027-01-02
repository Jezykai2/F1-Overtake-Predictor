import inspect
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from src.inference import F1OvertakePredictor

ROOT_DIR = Path(__file__).resolve().parent.parent
ALL_MODELS = ("gru", "mlp", "resnet", "resnet_pca")


class UnifiedF1OvertakeONNX(nn.Module):
    """
    Samowystarczalny graf ONNX: surowe cechy F1 -> 5 skalibrowanych prawdopodobieństw
    w kolejności: [hybrid, gru, mlp, resnet, resnet_pca].
    Zawiera w środku imputację medianami, 3 StandardScalery, PCA, 12 sieci (3 seedy x 4)
    oraz kalibrację Platta.
    """

    def __init__(self, predictor: F1OvertakePredictor):
        super().__init__()
        prep = predictor.preprocessors

        self.register_buffer("tab_medians", torch.tensor(prep["tab_medians"], dtype=torch.float32))
        self.register_buffer("tab_mean", torch.tensor(prep["tab_scaler"].mean_, dtype=torch.float32))
        self.register_buffer("tab_scale", torch.tensor(prep["tab_scaler"].scale_, dtype=torch.float32))

        pca = prep["pca"]
        self.register_buffer("pca_mean", torch.tensor(pca.mean_, dtype=torch.float32))
        pca_proj = pca.components_.T.astype(np.float32)
        if getattr(pca, "whiten", False):
            pca_proj = pca_proj / np.sqrt(pca.explained_variance_.astype(np.float32))[None, :]
        self.register_buffer("pca_proj", torch.tensor(pca_proj, dtype=torch.float32))

        self.register_buffer("stat_medians", torch.tensor(prep["stat_medians"], dtype=torch.float32))
        self.register_buffer("stat_mean", torch.tensor(prep["stat_scaler"].mean_, dtype=torch.float32))
        self.register_buffer("stat_scale", torch.tensor(prep["stat_scaler"].scale_, dtype=torch.float32))

        self.register_buffer("seq_medians", torch.tensor(prep["seq_medians"], dtype=torch.float32))
        self.register_buffer("seq_mean", torch.tensor(prep["seq_scaler"].mean_, dtype=torch.float32))
        self.register_buffer("seq_scale", torch.tensor(prep["seq_scaler"].scale_, dtype=torch.float32))

        self.n_tab_cont = len(prep["tab_medians"])
        self.n_stat_cont = len(prep["stat_medians"])
        self.n_seq_cont = len(prep["seq_medians"])

        for name in ALL_MODELS:
            members = predictor.ensembles[name]
            setattr(self, f"{name}_models", nn.ModuleList([m["model"].cpu().eval() for m in members]))
            self.register_buffer(
                f"{name}_platt_a",
                torch.tensor([m["platt_a"] for m in members], dtype=torch.float32),
            )
            self.register_buffer(
                f"{name}_platt_b",
                torch.tensor([m["platt_b"] for m in members], dtype=torch.float32),
            )

    @staticmethod
    def _clean_bin(x: torch.Tensor) -> torch.Tensor:
        return torch.where(torch.isnan(x), torch.zeros_like(x), x)

    def _preprocess_tab(self, raw_tab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_cont = raw_tab[:, : self.n_tab_cont]
        x_bin = self._clean_bin(raw_tab[:, self.n_tab_cont :])
        x_cont = torch.where(torch.isnan(x_cont), self.tab_medians, x_cont)
        x_cont_scaled = (x_cont - self.tab_mean) / self.tab_scale
        x_tab = torch.cat([x_cont_scaled, x_bin], dim=1)
        x_pca_cont = torch.matmul(x_cont_scaled - self.pca_mean, self.pca_proj)
        x_tab_pca = torch.cat([x_pca_cont, x_bin], dim=1)
        return x_tab, x_tab_pca

    def _preprocess_static(self, raw_static: torch.Tensor) -> torch.Tensor:
        x_cont = raw_static[:, : self.n_stat_cont]
        x_bin = self._clean_bin(raw_static[:, self.n_stat_cont :])
        x_cont = torch.where(torch.isnan(x_cont), self.stat_medians, x_cont)
        x_cont_scaled = (x_cont - self.stat_mean) / self.stat_scale
        return torch.cat([x_cont_scaled, x_bin], dim=1)

    def _preprocess_seq(self, raw_seq: torch.Tensor) -> torch.Tensor:
        x_cont = raw_seq[:, :, : self.n_seq_cont]
        x_bin = self._clean_bin(raw_seq[:, :, self.n_seq_cont :])
        x_cont = torch.where(torch.isnan(x_cont), self.seq_medians, x_cont)
        x_cont_scaled = (x_cont - self.seq_mean) / self.seq_scale
        return torch.cat([x_cont_scaled, x_bin], dim=2)

    def _run_family_tab(self, name: str, x: torch.Tensor) -> torch.Tensor:
        models = getattr(self, f"{name}_models")
        pa = getattr(self, f"{name}_platt_a")
        pb = getattr(self, f"{name}_platt_b")
        probs = []
        for i, m in enumerate(models):
            logits = m(x).view(-1)
            probs.append(torch.sigmoid(pa[i] * logits + pb[i]))
        return torch.stack(probs, dim=0).mean(dim=0)

    def _run_family_gru(self, x_seq: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        models = self.gru_models
        pa = self.gru_platt_a
        pb = self.gru_platt_b
        probs = []
        for i, m in enumerate(models):
            logits = m(x_seq, x_static).view(-1)
            probs.append(torch.sigmoid(pa[i] * logits + pb[i]))
        return torch.stack(probs, dim=0).mean(dim=0)

    def forward(self, raw_tab: torch.Tensor, raw_seq: torch.Tensor, raw_static: torch.Tensor) -> torch.Tensor:
        x_tab, x_tab_pca = self._preprocess_tab(raw_tab)
        x_static = self._preprocess_static(raw_static)
        x_seq = self._preprocess_seq(raw_seq)

        p_gru = self._run_family_gru(x_seq, x_static)
        p_mlp = self._run_family_tab("mlp", x_tab)
        p_resnet = self._run_family_tab("resnet", x_tab)
        p_resnet_pca = self._run_family_tab("resnet_pca", x_tab_pca)
        p_hybrid = 0.5 * p_gru + 0.5 * p_mlp

        return torch.stack([p_hybrid, p_gru, p_mlp, p_resnet, p_resnet_pca], dim=1)


def _inverse_scale_samples(predictor: F1OvertakePredictor, npz) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Odtwarza surowe tensory dla próbek OOD 2026 tak, by ONNX przeliczał je dokładnie jak w LIVE."""
    prep = predictor.preprocessors
    x_tab = npz["X_tab"]
    x_seq = npz["X_seq"]
    x_stat = npz["X_static"]

    n_tc = len(prep["tab_medians"])
    raw_tab = np.concatenate([prep["tab_scaler"].inverse_transform(x_tab[:, :n_tc]), x_tab[:, n_tc:]], axis=1)

    n_sc = len(prep["stat_medians"])
    raw_stat = np.concatenate([prep["stat_scaler"].inverse_transform(x_stat[:, :n_sc]), x_stat[:, n_sc:]], axis=1)

    n_qc = len(prep["seq_medians"])
    n, t, _ = x_seq.shape
    seq_cont = prep["seq_scaler"].inverse_transform(x_seq[:, :, :n_qc].reshape(n * t, n_qc)).reshape(n, t, n_qc)
    raw_seq = np.concatenate([seq_cont, x_seq[:, :, n_qc:]], axis=2)

    return raw_tab.astype(np.float32), raw_seq.astype(np.float32), raw_stat.astype(np.float32)


def _sanitize_json(obj):
    """Zamienia NaN/Inf na null (zgodne ze standardem JSON w przeglądarce)."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def export_all(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    predictor = F1OvertakePredictor.from_local_repo(ROOT_DIR, models_to_load=ALL_MODELS, device="cpu")
    wrapper = UnifiedF1OvertakeONNX(predictor).eval()

    dummy_tab = torch.zeros(2, len(predictor.tab_features), dtype=torch.float32)
    dummy_seq = torch.zeros(2, 5, len(predictor.seq_features), dtype=torch.float32)
    dummy_stat = torch.zeros(2, len(predictor.static_features), dtype=torch.float32)

    onnx_path = out_dir / "f1_overtake_predictor.onnx"
    export_kwargs = dict(
        input_names=["raw_tab", "raw_seq", "raw_static"],
        output_names=["probs"],
        dynamic_axes={
            "raw_tab": {0: "batch"},
            "raw_seq": {0: "batch"},
            "raw_static": {0: "batch"},
            "probs": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(wrapper, (dummy_tab, dummy_seq, dummy_stat), str(onnx_path), **export_kwargs)

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"Wyeksportowano ONNX: {onnx_path} ({size_mb:.2f} MB)")

    demo_dir = ROOT_DIR / "data" / "demo"
    demo_meta = json.loads((demo_dir / "demo_meta.json").read_text(encoding="utf-8"))
    ood_npz = np.load(demo_dir / "ood_2026_samples.npz")
    raw_tab, raw_seq, raw_stat = _inverse_scale_samples(predictor, ood_npz)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_probs = sess.run(
        ["probs"],
        {"raw_tab": raw_tab, "raw_seq": raw_seq, "raw_static": raw_stat},
    )[0]

    names = ("hybrid", "gru", "mlp", "resnet", "resnet_pca")
    print("\n--- WERYFIKACJA ZGODNOŚCI PyTorch vs ONNX (72 pojedynki 2026 OOD) ---")
    for col_i, m_name in enumerate(names):
        pt_p = predictor.predict_proba(
            model=m_name,
            x_tab=ood_npz["X_tab"],
            x_tab_pca=ood_npz["X_tab_pca"],
            x_seq=ood_npz["X_seq"],
            x_static=ood_npz["X_static"],
        )["prob"]
        diff = float(np.max(np.abs(pt_p - onnx_probs[:, col_i])))
        print(f"  {m_name:11s} | max |PyTorch - ONNX| = {diff:.7f}")
        assert diff < 1e-4, f"Zbyt duża rozbieżność ONNX dla {m_name}: {diff}"

    nan_tab = np.full((1, len(predictor.tab_features)), np.nan, dtype=np.float32)
    nan_seq = np.full((1, 5, len(predictor.seq_features)), np.nan, dtype=np.float32)
    nan_stat = np.full((1, len(predictor.static_features)), np.nan, dtype=np.float32)
    nan_out = sess.run(["probs"], {"raw_tab": nan_tab, "raw_seq": nan_seq, "raw_static": nan_stat})[0]
    assert np.all(np.isfinite(nan_out)), "ONNX zwrócił NaN/Inf dla brakujących danych!"
    print(f"  Test imputacji NaN w ONNX: OK (hybryda={100 * float(nan_out[0, 0]):.2f}%)")

    web_samples = []
    for i, s in enumerate(demo_meta["samples"]):
        item = dict(s)
        item["raw_tab"] = np.round(raw_tab[i], 5).tolist()
        item["raw_seq"] = np.round(raw_seq[i], 5).tolist()
        item["raw_static"] = np.round(raw_stat[i], 5).tolist()
        web_samples.append(item)

    web_payload = {
        "model_order": list(names),
        "thresholds": {k: round(float(predictor.thresholds[k]), 4) for k in names},
        "tab_features": predictor.tab_features,
        "seq_features": predictor.seq_features,
        "static_features": predictor.static_features,
        "seq_delta_gap_sign": int(demo_meta["seq_delta_gap_sign"]),
        "circuits": demo_meta["circuits"],
        "samples": web_samples,
    }
    web_json_path = out_dir / "demo_web_data.json"
    web_json_path.write_text(
        json.dumps(_sanitize_json(web_payload), separators=(",", ":"), ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Zapisano dane web: {web_json_path} ({web_json_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    export_all(ROOT_DIR / "results" / "hf_space_static")