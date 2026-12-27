[🇵🇱 Polski](./README.md) | **🇬🇧 English**

# F1 Overtake Predictor

[![Live Demo](https://img.shields.io/badge/Live%20Demo-HF%20Space%20(ONNX)-E10600.svg)](https://huggingface.co/spaces/Jezyk43/f1-overtake-predictor)
![Status](https://img.shields.io/badge/Status-Live%20Demo%20%26%20Models%20Published-brightgreen.svg)
![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-From%20Scratch-ee4c2c.svg)
![Data](https://img.shields.io/badge/Data-FastF1%20%7C%20Jolpica--F1-red.svg)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E.svg)](https://huggingface.co/Jezyk43/f1-overtake-predictor)
![Status](https://img.shields.io/badge/Status-Models%20Published%20on%20HF-brightgreen.svg)

An individual Deep Learning project (PyTorch) aimed at predicting **clean on-track overtakes in Formula 1 within the next 3 laps**.

All neural networks are built **from scratch** (no pretrained weights), and the entire data pipeline is strictly causal (`bidirectional=False`, zero future leakage) to ensure readiness for real-time race telemetry (LIVE 2027).

> **Trained weights and a self-contained inference bundle (all 4 architectures + `GRU + MLP` Hybrid) are published on Hugging Face:**
> **[huggingface.co/Jezyk43/f1-overtake-predictor](https://huggingface.co/Jezyk43/f1-overtake-predictor)**
> **Interactive browser demo (ONNX WebAssembly, all 4 architectures + Hybrid):**
> **[huggingface.co/spaces/Jezyk43/f1-overtake-predictor](https://huggingface.co/spaces/Jezyk43/f1-overtake-predictor)** *(or run locally via Gradio: `python app.py`)*

---

## Project Overview

During a Formula 1 race, the raw time gap between two cars (`gap`) is not enough to predict an overtake. Lap-to-lap closing rate, sector deltas, tyre age and compound advantage, whether the defending car is stuck in a DRS/slipstream train, recent team/driver form, and circuit geometry all play decisive roles.

The task is formulated as **binary classification** for every close (`gap <= 2.0 s`) adjacent battle pair ($P+1$ attacker vs. $P$ defender) for laps $t \ge 6$:
- **`1` (overtake):** the attacking driver passes the defender on track within the next 3 laps (`[t+1, t+3]`).
- **`0` (defense):** the defender holds position throughout the entire 3-lap horizon.
- **Right-censoring:** pairs interrupted before an overtake by a pit stop of either car, mechanical DNF, Safety Car, VSC, or red flag are removed so the models learn pure wheel-to-wheel racing dynamics.

### Core Research Hypothesis
> *Does feeding a short 5-lap sequence of battle dynamics (`GRU`) predict overtakes more accurately than a single-lap snapshot (`MLP` and `Tabular ResNet`) — and how do models trained on the DRS era (2023–2025) generalize after the major 2026 regulation overhaul (Active Aero & Boost)?*

---

## Tested Architectures (PyTorch From Scratch)

All architectures output raw logits and were tuned using multi-seed Optuna TPE HPO v2 (60 trials/model × 3 seeds = 720 training runs) strictly on `val`, optimizing `PR-AUC` with power-scaled class weights (`pos_weight_power` $\alpha \in \{0.5, 0.75\}$ over base `4.98`):

| Model | Input | Winning Architecture (HPO v2) | Parameters | Role |
| :--- | :--- | :--- | :---: | :--- |
| **`F1MLP`** | 1-lap snapshot (`26` features) | `Linear → BatchNorm1d → GELU → Dropout(0.4)` (`[192, 96]`, `pw^0.75`) | `24,385` | Lightweight **baseline** |
| **`F1TabularResNet`** | 1-lap snapshot (`26` features) | Projection `160` + 2 Pre-Norm residual blocks (`Dropout=0.35`, `pw^0.5`) | `108,481` | Depth, skip connections & regularization test |
| **`F1TabularResNet + PCA`** | `20` features (`15` PCA + `5` bin) | Projection `160` + 3 residual blocks (PCA retains **96.72%** variance) | `159,361` | Controlled **PCA ablation** |
| **`F1BattleGRU`** | Sequence `(5, 12)` + static `(14)` | 1-layer causal `GRU(96)` + `LayerNorm` + static branch (`16`) + head (`16`) | `34,001` | Core test: **5-lap temporal dynamics** |
| **`Hybrid GRU + MLP`** | Sequence + 1-lap snapshot | 50/50 soft-voting fusion of calibrated 3-seed ensembles (`GRU` + `MLP` + Platt) | `58,386` | Combines temporal memory with OOD robustness |

---

## Data & Anti-Leakage Protocol

The pipeline merges **three data sources** across the **2023–2026** seasons (**93/93 Grands Prix**, **104,322 laps**):
1. **`FastF1`** — lap and sector times, precise gaps (`gap_to_front`, `gap_ahead`), tyre age & compounds, weather, track neutralization flags, and Saturday qualifying pace (`quali_pct_off_pole`).
2. **`Jolpica-F1 API`** — rolling 3-GP driver and constructor form (`driver_form_last3`, `constructor_form_last3`), strictly shifted by `.shift(1)` (100% match rate, zero current-round leakage).
3. **FIA Circuit Metadata (`data/metadata/circuits.csv`)** — verified physical parameters of 26 circuits, including properly separated 2026 venues (`madring` R14, `sepang` R16, `catalunya` R7).

### Chronological Dataset Splits (`25,407` clean pairs; `4,985` censored)

| Split | Grands Prix | Chronological Range | Pairs | Overtakes (`y=1`) | Positive Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`train`** (DRS era) | 49 | 2023 R1 → 2025 R3 | 13,401 | 2,242 | 16.7% |
| **`val`** (DRS era) | 10 | 2025 R4 → 2025 R13 | 3,027 | 469 | 15.5% |
| **`test_id`** (DRS era) | 11 | 2025 R14 → 2025 R24 | 3,590 | 494 | 13.8% |
| **`ood_adapt`** (Active Aero 2026) | 11 | 2026 R1 → 2026 R11 | 2,337 | 441 | 18.9% |
| **`ood_eval`** (Active Aero 2026) | 12 | 2026 R12 → 2026 R23 | 3,052 | 725 | 23.8% |

**Strict data hygiene guarantees:**
- **Zero future leakage:** splits are performed strictly by complete GP weekends; median imputation, `StandardScaler`, `PCA`, HPO, and F1 decision thresholds are fitted exclusively on `train`/`val` and verified by automated `assert` checks (0 overlapping GPs, strict chronology, 0 `NaN`/`Inf`).
- **No driver IDs or championship standings:** models remain driver-agnostic and generalize seamlessly to rookies and team transfers.
- **Strict 2026 OOD isolation:** both *zero-shot* and post-adaptation evaluations run on the untouched `ood_eval` split (2026 R12–R23). Domain adaptation (`L2-SP + experience replay`) and Platt Scaling use only `ood_adapt` (2026 R1–R11).

---

## Quick Start (Pretrained Weights from Hugging Face)

```python
from src.inference import F1OvertakePredictor

predictor = F1OvertakePredictor.from_pretrained("Jezyk43/f1-overtake-predictor")
# predictor.predict_from_raw(raw_tab, raw_seq=raw_seq, raw_static=raw_static, model="hybrid")
```

For standalone usage without cloning this repository, see the Model Card at **[Jezyk43/f1-overtake-predictor](https://huggingface.co/Jezyk43/f1-overtake-predictor)**.

---

## Reproducing the Full Pipeline

```bash
git clone [https://github.com/Jezykai2/f1-overtake-predictor.git](https://github.com/Jezykai2/f1-overtake-predictor.git)
cd f1-overtake-predictor
python -m venv .venv && pip install -r requirements.txt

# 1. Data ingestion & feature engineering
python src/ingest_fastf1.py --mode full
python src/ingest_jolpica.py
python src/features.py --mode full

# 2. Baseline training, multi-seed HPO v2, evaluation, XAI & 2026 adaptation
python -m src.train --mode full
python -m src.hpo --mode full --n-trials 60 --retrain-best
python -m src.evaluate --mode full
python -m src.xai --mode full
python -m src.adapt --mode full --freeze-gru --lr 1e-4

# 3. Inference smoke test & Hugging Face bundle export
python -m src.inference
python -m src.export_hf --repo-id Jezyk43/f1-overtake-predictor
```

---

## Experimental Results

### 1. Zero-Shot Evaluation (HPO v2 models, mean ± SD across 3 seeds `[42, 123, 777]`, frozen `val` threshold)

| Model (HPO v2) | Params | Test ID (2025) PR-AUC | Test ID ROC-AUC | Test ID Macro F1 | Test OOD (2026) PR-AUC | Test OOD ROC-AUC | Test OOD Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`F1BattleGRU`** | `34,001` | **`0.7136 ± 0.0049`** | **`0.9078 ± 0.0012`** | **`0.7716 ± 0.0115`** | `0.6653 ± 0.0035` | `0.8419 ± 0.0032` | `0.7289 ± 0.0067` |
| **`F1MLP`** | `24,385` | `0.6981 ± 0.0031` | `0.9058 ± 0.0034` | `0.7657 ± 0.0210` | **`0.6809 ± 0.0074`** | **`0.8546 ± 0.0054`** | `0.7484 ± 0.0036` |
| **`F1TabularResNet + PCA`** | `159,361` | `0.6975 ± 0.0114` | `0.9046 ± 0.0050` | `0.7679 ± 0.0104` | `0.6694 ± 0.0120` | `0.8460 ± 0.0077` | `0.7434 ± 0.0084` |
| **`F1TabularResNet`** | `108,481` | `0.6930 ± 0.0047` | `0.9025 ± 0.0045` | `0.7694 ± 0.0100` | `0.6736 ± 0.0050` | `0.8499 ± 0.0066` | **`0.7487 ± 0.0021`** |

### 2. 3-Seed Ensembles, Domain Adaptation (`L2-SP + Platt Scaling`) & `GRU + MLP` Hybrid

| Model (3-Seed Ensemble) | Test ID PR-AUC | Test ID Macro F1 | Test ID ECE | Test OOD PR-AUC | Test OOD ROC-AUC | Test OOD Macro F1 | Test OOD Brier / ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `F1BattleGRU` (Zero-Shot) | `0.7189` | `0.7802` | `0.1276` | `0.6700` | `0.8451` | `0.7385` | `0.1333` / `0.0788` |
| `F1MLP` (Zero-Shot) | `0.7037` | `0.7708` | `0.1668` | `0.6861` | `0.8575` | `0.7545` | `0.1371` / `0.0997` |
| `F1BattleGRU` (Adapted + Platt) | `0.7177` | `0.7884` | **`0.0304`** | `0.6713` | `0.8464` | `0.7355` | `0.1265` / `0.0454` |
| `F1MLP` (Adapted + Platt) | `0.7027` | `0.7820` | `0.0459` | `0.6865` | **`0.8591`** | `0.7548` | `0.1212` / `0.0326` |
| `F1TabularResNet` (Adapted + Platt) | `0.6973` | `0.7800` | `0.0497` | `0.6783` | `0.8543` | `0.7461` | `0.1230` / `0.0342` |
| `F1TabularResNet + PCA` (Adapted + Platt) | `0.6944` | `0.7625` | `0.0482` | `0.6719` | `0.8513` | `0.7493` | `0.1237` / **`0.0279`** |
| **`Hybrid GRU + MLP (50/50, Adapted)`** | **`0.7223`** | **`0.7929`** | `0.0381` | **`0.6940`** | `0.8589` | **`0.7552`** | **`0.1203`** / `0.0325` |

### Key Research Findings (Evaluation + XAI)
1. **Hypothesis confirmed in the DRS era (2025 ID):** `F1BattleGRU` outperforms all single-lap baselines (`PR-AUC = 0.7189` vs `0.7006–0.7037`) with nearly 5× fewer parameters than `ResNet+PCA`.
2. **Ranking inversion under the 2026 regulation shock (*Active Aero & Boost*):** overtake rate surged by **+73%** (`13.8% → 23.8%`), tyre advantage (`tyre_life_diff`) dropped sharply in predictive power (`ROC-AUC: 0.807 → 0.621`), while constructor performance gap (`constructor_form_diff`) rose from `0.565` to `0.680` alongside ~30% higher lap-time volatility. Zero-shot `MLP` (`0.6861`) overtook `GRU` (`0.6700`).
3. **XAI diagnostics (`src/xai.py`):** 5-lap temporal memory still provides strong signal in 2026 (ablating past steps drops `GRU` `PR-AUC` from `0.6700` to `0.6072`), but its narrow static branch (`dim=16`) underweighted `constructor_form_diff` and sector-time spikes triggered excess false positives (143 exclusive `FP` vs 33 `FN`) — mainly on extreme venues (Madring, Monza). On classic circuits (Baku, Mexico, São Paulo, Qatar, Zandvoort, Silverstone/Spa/Hungary), `GRU` still beats `MLP`.
4. **Platt Scaling & Hybrid `GRU + MLP` victory:** monotonic calibration cuts `ECE` 3–4× (down to **`0.028–0.045`** across both eras with no catastrophic forgetting on 2025). The simple **`Hybrid GRU + MLP (50/50)`** wins both eras simultaneously — statistically outperforming `MLP` on 2025 (`+0.0196` PR-AUC, `p = 0.001`) and `GRU` on 2026 (`+0.0240` PR-AUC vs zero-shot, `p < 0.0001`, paired bootstrap $B=2000$).

---

## Author & Attribution

- **Author:** Kamil Różański
- **Course:** Future of Deep Learning (2026/2027)
- **AI Tool Disclosure:** AI tools (Google Gemini) were used as an assistant for project planning, documentation drafting, and code review. All methodological decisions, implementation, experiments, and conclusions were independently verified by the author.
