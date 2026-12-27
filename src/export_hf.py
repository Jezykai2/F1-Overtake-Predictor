import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def build_model_card_en(repo_id: str) -> str:
    return f"""---
license: mit
library_name: pytorch
tags:
  - formula-1
  - motorsport
  - sports-analytics
  - tabular-classification
  - time-series
  - gru
  - mlp
  - resnet
  - pytorch
metrics:
  - pr_auc
  - roc_auc
  - f1
  - brier_score
---

**🇬🇧 English** | [🇵🇱 Polski](./README_PL.md)

# F1 Overtake Predictor (PyTorch From Scratch)

[![GitHub](https://img.shields.io/badge/GitHub-Source%20Code-181717?logo=github)](https://github.com/Jezykai2/f1-overtake-predictor)
[![PyTorch](https://img.shields.io/badge/PyTorch-From%20Scratch-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

**Predicting clean on-track overtakes in Formula 1 within the next 3 laps (`[t+1, t+3]`)** for any close battle pair (`gap <= 2.0 s`, `lap >= 6`), built strictly causally (`bidirectional=False`, zero future leakage) for real-time / LIVE race telemetry readiness.

- **Author:** Kamil Różański
- **Source code & full training pipeline:** [github.com/Jezykai2/f1-overtake-predictor](https://github.com/Jezykai2/f1-overtake-predictor)
- **Data coverage:** 2023–2026 F1 seasons (93/93 Grands Prix, 25,407 clean battle pairs after censoring pit stops, DNFs, SC/VSC and red flags)

---

## Model Overview & Included Artifacts

This repository contains a **self-contained inference bundle** (~4 MB) with all **4 PyTorch architectures** trained from scratch (3 seeds each: `42, 123, 777`), tuned via multi-seed Optuna HPO v2, adapted to the 2026 regulation era (*Active Aero & Boost*) using `L2-SP` + experience replay, and calibrated with monotonic **Platt Scaling**:

| Model (`model=` arg) | Input | Architecture | Params (1 seed) | Role |
| :--- | :--- | :--- | :---: | :--- |
| **`hybrid`** *(recommended)* | 5-lap seq + 1-lap snapshot | 50/50 calibrated soft-voting ensemble (`F1BattleGRU` + `F1MLP`) | `58,386` | **Best overall across both 2025 & 2026** |
| **`gru`** | Sequence `(5, 12)` + static `(14)` | 1-layer causal `GRU(96)` + `LayerNorm` + static branch `(16)` + head `(16)` | `34,001` | Best single model in the DRS era (2025) |
| **`mlp`** | 1-lap snapshot `(26)` | `Linear -> BN -> GELU -> Dropout(0.4)` (`[192, 96]`) | `24,385` | Most robust single model under 2026 OOD shift |
| **`resnet`** | 1-lap snapshot `(26)` | Projection `160` + 2 Pre-Norm tabular residual blocks (`Dropout=0.35`) | `108,481` | Deep tabular baseline |
| **`resnet_pca`** | `20` features (`15` PCA + `5` bin) | Projection `160` + 3 residual blocks (PCA retains 96.72% variance) | `159,361` | PCA ablation study |

### Bundle Contents
- `checkpoints/*_hpo_adapted_seed{{42,123,777}}.pt` — 12 adapted & Platt-calibrated PyTorch checkpoints (weights, dimensions, thresholds, Platt `a`/`b`).
- `models/` & `inference.py` — standalone PyTorch architecture definitions and `F1OvertakePredictor` engine.
- `preprocessors_full.pkl` & `feature_artifacts_full.json` — train-only medians, `StandardScaler`s, PCA transformer, and exact feature order.
- `adapt_hybrid_config.json` & `config.yaml` — ensemble thresholds and configuration.

---

## Evaluation Results (3-Seed Calibrated Ensembles)

Evaluated on strictly held-out chronological splits:
- **Test ID (2025 R14–R24, DRS era):** 3,590 battle pairs (`13.8%` overtakes)
- **Test OOD (2026 R12–R23, Active Aero & Boost era):** 3,052 battle pairs (`23.8%` overtakes)

| Model (Adapted + Platt) | Test ID PR-AUC | Test ID ROC-AUC | Test ID Macro F1 | Test ID Brier / ECE | Test OOD PR-AUC | Test OOD ROC-AUC | Test OOD Macro F1 | Test OOD Brier / ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Hybrid GRU + MLP (50/50)`** | **`0.7223`** | **`0.9127`** | **`0.7929`** | **`0.0685`** / `0.0381` | **`0.6940`** | `0.8589` | **`0.7552`** | **`0.1203`** / `0.0325` |
| `F1BattleGRU` | `0.7177` | `0.9108` | `0.7884` | `0.0691` / **`0.0304`** | `0.6713` | `0.8464` | `0.7355` | `0.1265` / `0.0454` |
| `F1MLP` | `0.7027` | `0.9073` | `0.7820` | `0.0717` / `0.0459` | `0.6865` | **`0.8591`** | `0.7548` | `0.1212` / `0.0326` |
| `F1TabularResNet` | `0.6973` | `0.9057` | `0.7800` | `0.0729` / `0.0497` | `0.6783` | `0.8543` | `0.7461` | `0.1230` / `0.0342` |
| `F1TabularResNet + PCA` | `0.6944` | `0.9057` | `0.7625` | `0.0728` / `0.0482` | `0.6719` | `0.8513` | `0.7493` | `0.1237` / **`0.0279`** |

**Statistical significance (paired bootstrap, B=2,000):**
- On **Test ID (2025)**, `Hybrid GRU + MLP` significantly outperforms `F1MLP` (`+0.0196` PR-AUC, `p = 0.001`).
- On **Test OOD (2026)**, `Hybrid GRU + MLP` significantly outperforms `F1BattleGRU` (`+0.0240` PR-AUC vs zero-shot, `p < 0.0001`).
- **Platt Scaling** reduces Expected Calibration Error (`ECE`) by 3–4× (from `0.08–0.17` down to `0.028–0.045`) with zero catastrophic forgetting on 2025.

---

## Quick Start (Standalone Inference)

```bash
pip install torch numpy scikit-learn pyyaml huggingface_hub
```

```python
import sys
import numpy as np
from huggingface_hub import snapshot_download

bundle_dir = snapshot_download(repo_id="{repo_id}")
sys.path.insert(0, bundle_dir)

from inference import F1OvertakePredictor

# Load the recommended calibrated Hybrid GRU + MLP ensemble
# (pass models_to_load=("gru", "mlp", "resnet", "resnet_pca") to load all 4)
predictor = F1OvertakePredictor.from_bundle_dir(bundle_dir)

# Raw feature order is exposed on the predictor:
# predictor.tab_features (26), predictor.seq_features (12), predictor.static_features (14)
raw_tab = np.full((1, len(predictor.tab_features)), np.nan)       # NaNs are imputed via train medians
raw_seq = np.full((1, 5, len(predictor.seq_features)), np.nan)
raw_static = np.full((1, len(predictor.static_features)), np.nan)

# Example: fill a few key battle signals
raw_tab[0, predictor.tab_features.index("gap_to_front")] = 0.65
raw_tab[0, predictor.tab_features.index("tyre_life_diff")] = 8.0
raw_tab[0, predictor.tab_features.index("in_1s_window")] = 1.0
raw_seq[0, :, predictor.seq_features.index("seq_gap_to_front")] = [1.45, 1.20, 1.02, 0.84, 0.65]
raw_seq[0, :, predictor.seq_features.index("seq_tyre_life_diff")] = 8.0
raw_seq[0, :, predictor.seq_features.index("seq_in_1s_window")] = [0, 0, 0, 1, 1]

out = predictor.predict_from_raw(raw_tab, raw_seq=raw_seq, raw_static=raw_static, model="hybrid")
print(
    f"Overtake probability [t+1..t+3]: {{100 * out['prob'][0]:.1f}}% "
    f"(GRU: {{100 * out['prob_gru'][0]:.1f}}%, MLP: {{100 * out['prob_mlp'][0]:.1f}}%)"
)
```

---

## Limitations & Domain Shift Notes

- **No direct ERS / battery telemetry:** Public timing feeds lack live battery State-of-Charge (`SoC`) or Boost deployment flags, which increases uncertainty on high-volatility 2026 circuits (e.g. Las Vegas, Monza).
- **Censored events:** Predictions represent clean on-track overtakes assuming neither car pits and no SC/VSC/DNF interrupts the next 3 laps.
- **Intended use:** Motorsport analytics, research on temporal vs. tabular neural networks under regulation shift, and educational live race dashboards.
"""


def build_model_card_pl(repo_id: str) -> str:
    return f"""[🇬🇧 English](https://huggingface.co/{repo_id}) | **🇵🇱 Polski**

# F1 Overtake Predictor (PyTorch od zera)

[![GitHub](https://img.shields.io/badge/GitHub-Kod%20%C5%BAr%C3%B3d%C5%82owy-181717?logo=github)](https://github.com/Jezykai2/f1-overtake-predictor)
[![PyTorch](https://img.shields.io/badge/PyTorch-Od%20zera-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/Licencja-MIT-green.svg)](https://opensource.org/licenses/MIT)

**Przewidywanie czystych wyprzedzeń na torze w Formule 1 w horyzoncie najbliższych 3 okrążeń (`[t+1, t+3]`)** dla każdej bliskiej pary walczących bolidów (`gap <= 2.0 s`, `lap >= 6`). Wszystkie sieci zbudowano ściśle przyczynowo (`bidirectional=False`, zero wycieku z przyszłości) pod gotowość do pracy na telemetrii na żywo (LIVE).

- **Autor:** Kamil Różański
- **Kod źródłowy i pełny pipeline treningowy:** [github.com/Jezykai2/f1-overtake-predictor](https://github.com/Jezykai2/f1-overtake-predictor)
- **Zakres danych:** sezony F1 2023–2026 (93/93 wyścigi GP, 25 407 czystych par po ocenzurowaniu pit-stopów, awarii DNF, SC/VSC i czerwonych flag)

---

## Przegląd modeli i zawartość paczki

Repozytorium zawiera **samowystarczalną paczkę inferencyjną** (~4 MB) ze wszystkimi **4 architekturami PyTorch** wytrenowanymi od zera (po 3 seedy: `42, 123, 777`), dostrojonymi wieloziarnowym Optuna HPO v2, zaadaptowanymi do ery przepisów 2026 (*Active Aero & Boost*) metodą `L2-SP` + *experience replay* oraz skalibrowanymi monotonicznym **Platt Scaling**:

| Model (argument `model=`) | Wejście | Architektura | Parametry (1 seed) | Rola |
| :--- | :--- | :--- | :---: | :--- |
| **`hybrid`** *(rekomendowany)* | Sekwencja 5 okr. + 1 okr. | Skalibrowana fuzja 50/50 (`F1BattleGRU` + `F1MLP`, Soft Voting) | `58 386` | **Najlepszy model łącznie na 2025 i 2026** |
| **`gru`** | Sekwencja `(5, 12)` + statyczne `(14)` | 1-warstwowy przyczynowy `GRU(96)` + `LayerNorm` + gałąź statyczna `(16)` + głowica `(16)` | `34 001` | Najlepszy pojedynczy model w erze DRS (2025) |
| **`mlp`** | 1 okrążenie `(26)` | `Linear -> BN -> GELU -> Dropout(0.4)` (`[192, 96]`) | `24 385` | Najbardziej odporny pojedynczy model w 2026 OOD |
| **`resnet`** | 1 okrążenie `(26)` | Projekcja `160` + 2 bloki rezydualne Pre-Norm (`Dropout=0.35`) | `108 481` | Głęboki model tabelaryczny |
| **`resnet_pca`** | `20` cech (`15` PCA + `5` bin.) | Projekcja `160` + 3 bloki rezydualne (PCA zachowuje 96.72% wariancji) | `159 361` | Eksperyment ablacyjny PCA |

### Co znajduje się w paczce?
- `checkpoints/*_hpo_adapted_seed{{42,123,777}}.pt` — 12 zaadaptowanych i skalibrowanych checkpointów PyTorch (wagi, wymiary, progi decyzyjne, parametry Platta `a`/`b`).
- `models/` oraz `inference.py` — niezależne definicje architektur PyTorch oraz silnik `F1OvertakePredictor`.
- `preprocessors_full.pkl` i `feature_artifacts_full.json` — mediany, skalery `StandardScaler`, PCA (wszystko dopasowane wyłącznie na `train`) oraz dokładna kolejność cech.
- `adapt_hybrid_config.json` i `config.yaml` — progi ensemble oraz konfiguracja.

---

## Wyniki ewaluacji (3-seedowe skalibrowane ensemble)

Ocena na ściśle odizolowanych, chronologicznych zbiorach testowych:
- **Test ID (2025 R14–R24, era DRS):** 3 590 par (`13.8%` wyprzedzeń)
- **Test OOD (2026 R12–R23, era Active Aero & Boost):** 3 052 pary (`23.8%` wyprzedzeń)

| Model (Adapted + Platt) | Test ID PR-AUC | Test ID ROC-AUC | Test ID Macro F1 | Test ID Brier / ECE | Test OOD PR-AUC | Test OOD ROC-AUC | Test OOD Macro F1 | Test OOD Brier / ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Hybryda GRU + MLP (50/50)`** | **`0.7223`** | **`0.9127`** | **`0.7929`** | **`0.0685`** / `0.0381` | **`0.6940`** | `0.8589` | **`0.7552`** | **`0.1203`** / `0.0325` |
| `F1BattleGRU` | `0.7177` | `0.9108` | `0.7884` | `0.0691` / **`0.0304`** | `0.6713` | `0.8464` | `0.7355` | `0.1265` / `0.0454` |
| `F1MLP` | `0.7027` | `0.9073` | `0.7820` | `0.0717` / `0.0459` | `0.6865` | **`0.8591`** | `0.7548` | `0.1212` / `0.0326` |
| `F1TabularResNet` | `0.6973` | `0.9057` | `0.7800` | `0.0729` / `0.0497` | `0.6783` | `0.8543` | `0.7461` | `0.1230` / `0.0342` |
| `F1TabularResNet + PCA` | `0.6944` | `0.9057` | `0.7625` | `0.0728` / `0.0482` | `0.6719` | `0.8513` | `0.7493` | `0.1237` / **`0.0279`** |

**Istotność statystyczna (sparowany bootstrap, B=2 000):**
- Na **Test ID (2025)** `Hybryda GRU + MLP` istotnie wygrywa z `F1MLP` (`+0.0196` PR-AUC, `p = 0.001`).
- Na **Test OOD (2026)** `Hybryda GRU + MLP` istotnie wygrywa z `F1BattleGRU` (`+0.0240` PR-AUC vs zero-shot, `p < 0.0001`).
- **Kalibracja Platta** zbija błąd kalibracji `ECE` 3–4-krotnie (z `0.08–0.17` do `0.028–0.045`) bez zapominania katastroficznego na 2025.

---

## Szybki start (samodzielna inferencja)

```bash
pip install torch numpy scikit-learn pyyaml huggingface_hub
```

```python
import sys
import numpy as np
from huggingface_hub import snapshot_download

bundle_dir = snapshot_download(repo_id="{repo_id}")
sys.path.insert(0, bundle_dir)

from inference import F1OvertakePredictor

# Wczytanie rekomendowanej skalibrowanej Hybrydy GRU + MLP
# (przekaż models_to_load=("gru", "mlp", "resnet", "resnet_pca"), aby załadować wszystkie 4 modele)
predictor = F1OvertakePredictor.from_bundle_dir(bundle_dir)

# Dokładną kolejność surowych cech zwracają atrybuty predyktora:
# predictor.tab_features (26), predictor.seq_features (12), predictor.static_features (14)
raw_tab = np.full((1, len(predictor.tab_features)), np.nan)       # wartości NaN są imputowane medianami z train
raw_seq = np.full((1, 5, len(predictor.seq_features)), np.nan)
raw_static = np.full((1, len(predictor.static_features)), np.nan)

# Przykład: uzupełnienie kilku kluczowych sygnałów z walki
raw_tab[0, predictor.tab_features.index("gap_to_front")] = 0.65
raw_tab[0, predictor.tab_features.index("tyre_life_diff")] = 8.0
raw_tab[0, predictor.tab_features.index("in_1s_window")] = 1.0
raw_seq[0, :, predictor.seq_features.index("seq_gap_to_front")] = [1.45, 1.20, 1.02, 0.84, 0.65]
raw_seq[0, :, predictor.seq_features.index("seq_tyre_life_diff")] = 8.0
raw_seq[0, :, predictor.seq_features.index("seq_in_1s_window")] = [0, 0, 0, 1, 1]

out = predictor.predict_from_raw(raw_tab, raw_seq=raw_seq, raw_static=raw_static, model="hybrid")
print(
    f"Szansa wyprzedzenia [t+1..t+3]: {{100 * out['prob'][0]:.1f}}% "
    f"(GRU: {{100 * out['prob_gru'][0]:.1f}}%, MLP: {{100 * out['prob_mlp'][0]:.1f}}%)"
)
```

---

## Ograniczenia i uwagi domenowe

- **Brak bezpośredniej telemetrii baterii / ERS:** publiczne dane czasowe nie zawierają poziomu naładowania baterii (`SoC`) ani flagi aktywacji trybu *Boost*, co zwiększa niepewność na torach o dużej zmienności w 2026 (np. Las Vegas, Monza).
- **Zdarzenia cenzurowane:** predykcje dotyczą czystej walki na torze przy założeniu braku pit-stopu, awarii (DNF) oraz neutralizacji SC/VSC w oknie najbliższych 3 okrążeń.
- **Przeznaczenie:** analityka motorsportowa, badania nad odpornością sieci sekwencyjnych i tabelarycznych na szok regulaminowy oraz edukacyjne dashboardy wyścigowe.
"""


def stage_bundle(bundle_dir: Path, repo_id: str) -> None:
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    ckpt_out = bundle_dir / "checkpoints"
    models_out = bundle_dir / "models"
    ckpt_out.mkdir(parents=True, exist_ok=True)
    models_out.mkdir(parents=True, exist_ok=True)

    # 1. Wszystkie 12 zaadaptowanych checkpointów
    adapted_ckpts = sorted((ROOT_DIR / "results" / "checkpoints").glob("*_hpo_adapted_seed*.pt"))
    if len(adapted_ckpts) != 12:
        raise RuntimeError(f"Oczekiwano 12 checkpointów *_hpo_adapted_seed*.pt, znaleziono: {len(adapted_ckpts)}")
    for src_p in adapted_ckpts:
        shutil.copy2(src_p, ckpt_out / src_p.name)

    # 2. Kod architektur src/models/*.py (normalizacja importów pod niezależną paczkę)
    for py_file in sorted((ROOT_DIR / "src" / "models").glob("*.py")):
        code = py_file.read_text(encoding="utf-8")
        code = code.replace("from src.models.", "from .")
        (models_out / py_file.name).write_text(code, encoding="utf-8")

    # 3. Silnik inferencji, preprocesory i konfiguracje
    files_to_copy = [
        (ROOT_DIR / "src" / "inference.py", bundle_dir / "inference.py"),
        (ROOT_DIR / "data" / "processed" / "preprocessors_full.pkl", bundle_dir / "preprocessors_full.pkl"),
        (ROOT_DIR / "data" / "processed" / "feature_artifacts_full.json", bundle_dir / "feature_artifacts_full.json"),
        (ROOT_DIR / "results" / "metrics" / "adapt_hybrid_config.json", bundle_dir / "adapt_hybrid_config.json"),
        (ROOT_DIR / "configs" / "config.yaml", bundle_dir / "config.yaml"),
    ]
    for src_p, dst_p in files_to_copy:
        if not src_p.exists():
            raise FileNotFoundError(f"Brak wymaganego pliku do paczki HF: {src_p}")
        shutil.copy2(src_p, dst_p)

    # 4. Dwujęzyczna Model Card: README.md (EN) + README_PL.md (PL)
    (bundle_dir / "README.md").write_text(build_model_card_en(repo_id), encoding="utf-8")
    (bundle_dir / "README_PL.md").write_text(build_model_card_pl(repo_id), encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in bundle_dir.rglob("*") if p.is_file())
    print(f"Złożono paczkę HF w: {bundle_dir} ({total_bytes / (1024 * 1024):.2f} MB)")
    for p in sorted(bundle_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(bundle_dir)
            print(f"  - {str(rel):46s} {p.stat().st_size / 1024:6.1f} KB")


def verify_bundle_isolated(bundle_dir: Path) -> None:
    """Testuje paczkę w odizolowanym procesie Pythona bez dostępu do repozytorium src/."""
    test_code = (
        "import numpy as np\n"
        "from inference import F1OvertakePredictor\n"
        "p = F1OvertakePredictor.from_bundle_dir('.', models_to_load=('gru','mlp','resnet','resnet_pca'))\n"
        "rt = np.full((2, len(p.tab_features)), np.nan)\n"
        "rs = np.full((2, 5, len(p.seq_features)), np.nan)\n"
        "rx = np.full((2, len(p.static_features)), np.nan)\n"
        "for m in ('hybrid','gru','mlp','resnet','resnet_pca'):\n"
        "    out = p.predict_from_raw(rt, raw_seq=rs, raw_static=rx, model=m)\n"
        "    assert out['prob'].shape == (2,) and np.all(np.isfinite(out['prob']))\n"
        "print('ISOLATED BUNDLE TEST: OK | all 5 modes verified on', p.device)\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", test_code],
        cwd=str(bundle_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        print("STDOUT:", res.stdout)
        print("STDERR:", res.stderr)
        raise RuntimeError("Izolowany test paczki HF nie przeszedł!")
    print(res.stdout.strip())


def push_bundle(bundle_dir: Path, repo_id: str, private: bool = False) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    user_info = api.whoami()
    print(f"Zalogowano na Hugging Face jako: {user_info.get('name', 'unknown')}")

    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(bundle_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Update bilingual Model Card (EN/PL) and GitHub cross-links",
    )
    print(f"\nGOTOWE! Model opublikowany pod adresem: https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Buduje, weryfikuje i wysyła paczkę F1 Overtake Predictor na Hugging Face Hub.")
    parser.add_argument("--repo-id", required=True, help="Docelowe repo HF, np. Jezyk43/f1-overtake-predictor")
    parser.add_argument("--bundle-dir", default="results/hf_bundle", help="Lokalny katalog roboczy paczki")
    parser.add_argument("--push", action="store_true", help="Wysyła zweryfikowaną paczkę na Hugging Face Hub")
    parser.add_argument("--private", action="store_true", help="Utwórz prywatne repozytorium HF")
    args = parser.parse_args()

    bundle_dir = ROOT_DIR / args.bundle_dir
    stage_bundle(bundle_dir, args.repo_id)
    verify_bundle_isolated(bundle_dir)

    if args.push:
        push_bundle(bundle_dir, args.repo_id, private=args.private)
    else:
        print("\nTryb suchy (bez wysyłki). Aby wysłać na Hugging Face, uruchom ponownie z flagą --push.")


if __name__ == "__main__":
    main()