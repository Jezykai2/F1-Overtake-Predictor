**🇵🇱 Polski** | [🇬🇧 English](./README_EN.md)

# F1 Overtake Predictor

[![Live Demo](https://img.shields.io/badge/Live%20Demo-HF%20Space%20(ONNX)-E10600.svg)](https://huggingface.co/spaces/Jezyk43/f1-overtake-predictor)
![Status](https://img.shields.io/badge/Status-Live%20Demo%20%26%20Models%20Published-brightgreen.svg)
![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-From%20Scratch-ee4c2c.svg)
![Data](https://img.shields.io/badge/Data-FastF1%20%7C%20Jolpica--F1-red.svg)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E.svg)](https://huggingface.co/Jezyk43/f1-overtake-predictor)
![Status](https://img.shields.io/badge/Status-Models%20Published%20on%20HF-brightgreen.svg)

Projekt indywidualny z głębokiego uczenia (PyTorch), którego celem jest przewidywanie **czystych wyprzedzeń na torze w Formule 1 w horyzoncie najbliższych 3 okrążeń**.

Wszystkie sieci neuronowe budowane są **od zera** (bez gotowych modeli z fine-tuningu), a cały pipeline danych został zaprojektowany ściśle przyczynowo (`bidirectional=False`, zero wycieku z przyszłości), aby można go było podpiąć pod wyścigi na żywo (LIVE 2027).

> **Wytrenowane wagi i samowystarczalna paczka inferencyjna (wszystkie 4 architektury + Hybryda `GRU + MLP`) są opublikowane na Hugging Face:**
> **[huggingface.co/Jezyk43/f1-overtake-predictor](https://huggingface.co/Jezyk43/f1-overtake-predictor)**
> **Interaktywne demo w przeglądarce (ONNX WebAssembly, wszystkie 4 architektury + Hybryda):**
> **[huggingface.co/spaces/Jezyk43/f1-overtake-predictor](https://huggingface.co/spaces/Jezyk43/f1-overtake-predictor)** *(lokalnie także w Gradio: `python app.py`)*

---

## O co chodzi w projekcie?

W trakcie wyścigu sama strata czasowa między dwoma bolidami (`gap`) nie wystarcza, żeby ocenić, czy dojdzie do wyprzedzenia. Liczy się m.in. tempo odrabiania straty, przewaga w sektorach, zużycie i mieszanka opon, to czy kierowca z przodu sam nie utknął w „pociągu” za innym bolidem, świeża forma oraz charakterystyka samego toru.

Model rozwiązuje zadanie **klasyfikacji binarnej** dla każdej bliskiej (`gap <= 2.0 s`) pary sąsiadujących na torze kierowców ($P+1$ atakujący vs. $P$ broniący się) dla okrążeń $t \ge 6$:
- **`1` (wyprzedzenie):** kierowca z tyłu wyprzedza rywala na torze w ciągu najbliższych 3 okrążeń (`[t+1, t+3]`).
- **`0` (obrona):** kierowca z przodu utrzymuje pozycję przez całe okno 3 okrążeń.
- **Czyste dane (cenzurowanie):** przypadki przerwane przed manewrem przez pit-stop któregokolwiek z dwójki, awarię (DNF), Safety Car, VSC lub czerwoną flagę są usuwane, żeby model uczył się wyłącznie realnej walki koło w koło.

### Główna hipoteza badawcza
> *Czy pokazanie sieci krótkiej historii ostatnich 5 okrążeń walki (`GRU`) pozwala przewidywać wyprzedzenia skuteczniej niż spojrzenie wyłącznie na jedno, bieżące okrążenie (`MLP` i `Tabular ResNet`) — oraz jak modele uczone na erze DRS (2023–2025) radzą sobie po zmianie przepisów w sezonie 2026 (Active Aero & Boost)?*

---

## Testowane architektury (PyTorch od zera)

Wszystkie architektury zwracają surowe logity i były strojone wieloziarnowo (Optuna TPE, 60 prób/model × 3 seedy = 720 treningów) wyłącznie na `val` z optymalizacją `PR-AUC` i skalowaniem potęgowym wagi klasy `pos_weight_power` ($\alpha \in \{0.5, 0.75\}$ wobec bazowego `4.98`):

| Model | Wejście | Zwycięska architektura (HPO v2) | Parametry | Rola w projekcie |
| :--- | :--- | :--- | :---: | :--- |
| **`F1MLP`** | 1 okrążenie (`26` cech) | `Linear → BatchNorm1d → GELU → Dropout(0.4)` (`[192, 96]`, `pw^0.75`) | `24 385` | Lekki punkt odniesienia (**baseline**) |
| **`F1TabularResNet`** | 1 okrążenie (`26` cech) | Projekcja `160` + 2 bloki rezydualne Pre-Norm (`Dropout=0.35`, `pw^0.5`) | `108 481` | Wpływ głębi, połączeń rezydualnych i regularyzacji |
| **`F1TabularResNet + PCA`** | `20` cech (`15` PCA + `5` bin.) | Projekcja `160` + 3 bloki rezydualne (PCA zachowuje **96.72%** wariancji) | `159 361` | Kontrolowany eksperyment **ablacyjny PCA** |
| **`F1BattleGRU`** | Sekwencja `(5, 12)` + statyczne `(14)` | 1-warstwowy przyczynowy `GRU(96)` + `LayerNorm` + gałąź statyczna (`16`) + głowica (`16`) | `34 001` | Główny test: czy **dynamika 5 okrążeń** daje przewagę |
| **`Hybryda GRU + MLP`** | Sekwencja + 1 okrążenie | Fuzja `50/50` skalibrowanych 3-seedowych ensemble (`GRU` + `MLP` + Platt Scaling) | `58 386` | Łączy pamięć temporalną z odpornością OOD |

---

## Dane i zasady rzetelności (Anti-Leakage)

Projekt łączy **trzy spójne źródła danych** z pełnego zakresu sezonów **2023–2026** (**93/93 wyścigi GP**, **104 322 okrążenia**):
1. **`FastF1`** – czasy okrążeń i 3 sektorów, dokładne odstępy (`gap_to_front`, `gap_ahead`), wiek i mieszanki opon, pogoda, status neutralizacji toru oraz sobotnie tempo kwalifikacyjne (`quali_pct_off_pole`).
2. **`Jolpica-F1 API`** – krocząca forma kierowcy i konstruktora z ostatnich 3 GP (`driver_form_last3`, `constructor_form_last3`) liczona ściśle z przesunięciem `.shift(1)` (100% dopasowania, brak wycieku z bieżącej rundy).
3. **Metadane torów FIA (`data/metadata/circuits.csv`)** – zweryfikowane fizyczne parametry 26 obiektów, w tym poprawnie rozdzielone tory z kalendarza 2026 (`madring` R14, `sepang` R16, `catalunya` R7).

### Podział chronologiczny gotowego zbioru (`25 407` czystych par; ocenzurowano `4 985`)

| Podzbiór | Liczba GP | Zakres chronologiczny | Liczba par | Wyprzedzenia (`y=1`) | Udział `y=1` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`train`** (era DRS) | 49 | 2023 R1 → 2025 R3 | 13 401 | 2 242 | 16.7% |
| **`val`** (era DRS) | 10 | 2025 R4 → 2025 R13 | 3 027 | 469 | 15.5% |
| **`test_id`** (era DRS) | 11 | 2025 R14 → 2025 R24 | 3 590 | 494 | 13.8% |
| **`ood_adapt`** (Active Aero 2026) | 11 | 2026 R1 → 2026 R11 | 2 337 | 441 | 18.9% |
| **`ood_eval`** (Active Aero 2026) | 12 | 2026 R12 → 2026 R23 | 3 052 | 725 | 23.8% |

**Kluczowe zasady higieny danych:**
- **Brak wycieku z przyszłości (*Anti-Leakage*):** podział wyłącznie całymi weekendami GP; imputacja medianami, `StandardScaler`, `PCA`, HPO oraz dobór progów decyzyjnych F1 są zamrożone wyłącznie na `train`/`val`. Poprawność weryfikują automatyczne testy `assert` (0 wspólnych GP, ścisła chronologia, 0 `NaN`/`Inf`).
- **Brak ID kierowców i tabeli sezonu:** model nie widzi nazwisk ani całorocznej punktacji, dzięki czemu generalizuje na debiutantów i zmiany zespołów.
- **Czysta izolacja OOD 2026:** ewaluacja *zero-shot* oraz końcowe porównanie po adaptacji odbywają się na nietkniętym zbiorze `ood_eval` (R12–R23 2026). Split `ood_adapt` (R1–R11 2026) służy wyłącznie do chronologicznego fine-tuningu (`L2-SP + experience replay`) i kalibracji Platta.

---

## Struktura repozytorium

```text
f1-overtake-predictor/
├── README.md                    # Dokumentacja projektu (PL)
├── README_EN.md                 # Dokumentacja projektu (EN)
├── requirements.txt             # Lista wymaganych bibliotek Pythona
├── configs/
│   └── config.yaml              # Centralna konfiguracja (sezony, progi, architektury, trening, HPO)
├── data/
│   ├── fastf1_cache/            # Lokalny cache FastF1 (ignorowany przez Git)
│   ├── raw_laps/                # Pobrane tabele okrążeń i formy Jolpica-F1 (.parquet, poza Git)
│   ├── metadata/
│   │   └── circuits.csv         # Fizyczne parametry 26 torów FIA (w repo)
│   └── processed/               # Gotowe macierze (.npz), metadane (.parquet), skalery (.pkl), raport (.json)
├── src/
│   ├── models/                  # Modułowy pakiet architektur PyTorch (od zera)
│   │   ├── __init__.py          # Fabryka build_model(), count_parameters() + smoke test
│   │   ├── mlp.py               # F1MLP (baseline)
│   │   ├── resnet.py            # TabularResBlock + F1TabularResNet
│   │   └── gru.py               # F1BattleGRU (okno 5 okrążeń + kontekst statyczny)
│   ├── ingest_fastf1.py         # Pobieranie danych z FastF1 (tryb pilot i full)
│   ├── ingest_jolpica.py        # Pobieranie 2. źródła danych (Jolpica-F1)
│   ├── features.py              # Łączenie źródeł, okna 5-okr., PCA i testy Anti-Leakage
│   ├── dataset.py               # Klasy PyTorch Dataset i deterministyczne DataLoadery
│   ├── train.py                 # Pętla treningowa multi-seed (AdamW, Early Stopping po PR-AUC)
│   ├── hpo.py                   # Wieloziarnowe HPO v2 (Optuna TPE, SQLite, 3 seedy/próba)
│   ├── evaluate.py              # Ewaluacja zero-shot (test_id & ood_eval), kalibracja, bootstrap
│   ├── xai.py                   # Diagnostyka OOD: przesunięcie cech, Permutation Importance, ablacja GRU, SHAP
│   ├── adapt.py                 # Adaptacja 2026 (L2-SP + experience replay), kalibracja Platta i Hybryda GRU+MLP
│   ├── inference.py             # Samowystarczalny silnik inferencji (lokalnie oraz z Hugging Face Hub)
│   └── export_hf.py             # Budowa, weryfikacja w izolacji i publikacja paczki na Hugging Face
├── notebooks/                   # Eksploracja danych (EDA) i analiza błędów
├── results/
│   ├── metrics/                 # Logi treningu, bazy HPO i raporty CSV/NPZ
│   ├── figures/                 # Wykresy (Loss, PR/ROC, kalibracja, CM, XAI, adaptacja OOD)
│   └── checkpoints/             # Lokalne wagi modeli (.pt, opublikowane na Hugging Face)
└── paper/                       # Finalny artykuł naukowy (PDF)
```

---

## Szybki start z gotowymi wagami (Hugging Face)

Nie musisz pobierać 93 wyścigów ani trenować sieci od zera — gotową, skalibrowaną paczkę (Hybryda `GRU + MLP` + wszystkie 4 architektury) możesz załadować bezpośrednio z Hugging Face Hub:

```python
from src.inference import F1OvertakePredictor

predictor = F1OvertakePredictor.from_pretrained("Jezyk43/f1-overtake-predictor")
# predictor.predict_from_raw(raw_tab, raw_seq=raw_seq, raw_static=raw_static, model="hybrid")
```

Pełny przykład uruchomienia bez klonowania repozytorium znajduje się w karcie modelu: **[Jezyk43/f1-overtake-predictor](https://huggingface.co/Jezyk43/f1-overtake-predictor)**.

---

## Pełne odtworzenie eksperymentów (od zera)

### 1. Przygotowanie środowiska

```bash
git clone [https://github.com/Jezykai2/f1-overtake-predictor.git](https://github.com/Jezykai2/f1-overtake-predictor.git)
cd f1-overtake-predictor

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Pobranie danych i inżynieria cech (Etap 1 & 2)

```bash
python src/ingest_fastf1.py --mode full
python src/ingest_jolpica.py
python src/features.py --mode full
python src/dataset.py --mode full
python -m src.models.__init__
```

### 3. Trening, HPO v2, ewaluacja, XAI, adaptacja 2026 i eksport HF (Etap 3–5)

```bash
# Trening modeli baseline (3 seedy: 42, 123, 777):
python -m src.train --mode full

# Wieloziarnowe HPO v2 (Optuna TPE, 60 prób/model) + zapis najlepszych checkpointów:
python -m src.hpo --mode full --n-trials 60 --retrain-best

# Końcowa ewaluacja zero-shot na test_id (2025) i ood_eval (2026) + test bootstrapowy:
python -m src.evaluate --mode full

# Analiza XAI (przesunięcie cech, Permutation Importance, ablacja historii GRU, SHAP):
python -m src.xai --mode full

# Adaptacja domenowa na ood_adapt (L2-SP + replay), kalibracja Platta i Hybryda GRU+MLP:
python -m src.adapt --mode full --freeze-gru --lr 1e-4

# Smoke test silnika inferencji i budowa paczki Hugging Face:
python -m src.inference
python -m src.export_hf --repo-id Jezyk43/f1-overtake-predictor
```

---

## Wyniki eksperymentów

### 1. Ewaluacja *zero-shot* (modele po HPO v2, średnia ± SD z 3 seedów `[42, 123, 777]`, zamrożony próg z `val`)

| Model (HPO v2) | Parametry | Test ID (2025) PR-AUC | Test ID ROC-AUC | Test ID Macro F1 | Test OOD (2026) PR-AUC | Test OOD ROC-AUC | Test OOD Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`F1BattleGRU`** | `34 001` | **`0.7136 ± 0.0049`** | **`0.9078 ± 0.0012`** | **`0.7716 ± 0.0115`** | `0.6653 ± 0.0035` | `0.8419 ± 0.0032` | `0.7289 ± 0.0067` |
| **`F1MLP`** | `24 385` | `0.6981 ± 0.0031` | `0.9058 ± 0.0034` | `0.7657 ± 0.0210` | **`0.6809 ± 0.0074`** | **`0.8546 ± 0.0054`** | `0.7484 ± 0.0036` |
| **`F1TabularResNet + PCA`** | `159 361` | `0.6975 ± 0.0114` | `0.9046 ± 0.0050` | `0.7679 ± 0.0104` | `0.6694 ± 0.0120` | `0.8460 ± 0.0077` | `0.7434 ± 0.0084` |
| **`F1TabularResNet`** | `108 481` | `0.6930 ± 0.0047` | `0.9025 ± 0.0045` | `0.7694 ± 0.0100` | `0.6736 ± 0.0050` | `0.8499 ± 0.0066` | **`0.7487 ± 0.0021`** |

### 2. Ensemble 3-seedowy, adaptacja domenowa (`L2-SP + Platt Scaling`) i Hybryda `GRU + MLP`

| Model (3-seed Ensemble) | Test ID PR-AUC | Test ID Macro F1 | Test ID ECE | Test OOD PR-AUC | Test OOD ROC-AUC | Test OOD Macro F1 | Test OOD Brier / ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `F1BattleGRU` (Zero-Shot) | `0.7189` | `0.7802` | `0.1276` | `0.6700` | `0.8451` | `0.7385` | `0.1333` / `0.0788` |
| `F1MLP` (Zero-Shot) | `0.7037` | `0.7708` | `0.1668` | `0.6861` | `0.8575` | `0.7545` | `0.1371` / `0.0997` |
| `F1BattleGRU` (Adapted + Platt) | `0.7177` | `0.7884` | **`0.0304`** | `0.6713` | `0.8464` | `0.7355` | `0.1265` / `0.0454` |
| `F1MLP` (Adapted + Platt) | `0.7027` | `0.7820` | `0.0459` | `0.6865` | **`0.8591`** | `0.7548` | `0.1212` / `0.0326` |
| `F1TabularResNet` (Adapted + Platt) | `0.6973` | `0.7800` | `0.0497` | `0.6783` | `0.8543` | `0.7461` | `0.1230` / `0.0342` |
| `F1TabularResNet + PCA` (Adapted + Platt) | `0.6944` | `0.7625` | `0.0482` | `0.6719` | `0.8513` | `0.7493` | `0.1237` / **`0.0279`** |
| **`Hybryda GRU + MLP (50/50, Adapted)`** | **`0.7223`** | **`0.7929`** | `0.0381` | **`0.6940`** | `0.8589` | **`0.7552`** | **`0.1203`** / `0.0325` |

### Kluczowe odkrycia badawcze (Ewaluacja + XAI)
1. **Potwierdzenie hipotezy w erze DRS (2025 ID):** `F1BattleGRU` wyraźnie dominuje nad wszystkimi modelami 1-okrążeniowymi (`PR-AUC = 0.7189` vs `0.7006–0.7037`), mimo prawie 5× mniejszej liczby parametrów niż `ResNet+PCA`.
2. **Odwrócenie rankingu w szoku regulaminowym 2026 (*Active Aero & Boost*):** udział wyprzedzeń skoczył o **+73%** (`13.8% → 23.8%`), siła przewagi opon (`tyre_life_diff`) runęła (`ROC-AUC: 0.807 → 0.621`), a siła różnicy klasy bolidu (`constructor_form_diff`) skoczyła z `0.565` na `0.680` przy jednoczesnym wzroście zmienności tempa o ~30%. W trybie *zero-shot* proste `MLP` (`0.6861`) wyprzedziło `GRU` (`0.6700`).
3. **Diagnostyka XAI (`src/xai.py`):** pamięć czasowa `GRU` nadal silnie pomaga w 2026 (jej wyłączenie zbija `PR-AUC` z `0.6700` do `0.6072`), jednak wąska gałąź statyczna (`dim=16`) ograniczyła wpływ `constructor_form_diff`, a skoki czasów sektorów wywołały przewagę fałszywych alarmów (143 wyłączne `FP` vs 33 `FN`) — szczególnie na skrajnych torach (Madring, Monza). Na klasycznych torach wyścigowych (Baku, Meksyk, São Paulo, Katar, Zandvoort oraz Silverstone/Spa/Węgry) `GRU` nadal wygrywa z `MLP`.
4. **Kalibracja Platta i zwycięstwo Hybrydy `GRU + MLP`:** kalibracja zbiła błąd `ECE` 3–4-krotnie (do **`0.028–0.045`** w obu erach bez zapominania katastroficznego na 2025). Prosta fuzja **`Hybryda GRU + MLP (50/50)`** osiąga najlepszy wynik w obu erach jednocześnie — istotnie statystycznie bije `MLP` na 2025 (`+0.0196` PR-AUC, `p = 0.001`) oraz `GRU` na 2026 (`+0.0240` PR-AUC vs zero-shot, `p < 0.0001`, paired bootstrap $B=2000$).

---

## Status realizacji (Roadmap)

- [x] **Etap 0:** Struktura repozytorium, plan badawczy i dokumentacja startowa (`README.md`)
- [x] **Etap 1:** Konfiguracja (`config.yaml`), pobieranie danych z `FastF1` (93/93 GP), `Jolpica-F1` i metadanych torów FIA
- [x] **Etap 2:** Inżynieria cech (`25 407` par), okna 5-okrążeniowe, PCA (96.72% wariancji), testy *Anti-Leakage* i `src/dataset.py`
- [x] **Etap 3:** Architektury w `src/models/`, wieloziarnowe HPO v2 (`Optuna TPE` na `val`) i trening multi-seed (`24/24` checkpointy)
- [x] **Etap 4:** Ewaluacja *zero-shot* (`test_id` 2025 & `ood_eval` 2026), testy bootstrapowe, analiza XAI (Permutation Importance, ablacja historii `GRU`, SHAP) oraz adaptacja domenowa `2026` (`L2-SP`, Platt Scaling, Hybryda `GRU + MLP`)
- [x] **Etap 5a:** Silnik inferencji (`src/inference.py`) i publikacja wag na Hugging Face ([`Jezyk43/f1-overtake-predictor`](https://huggingface.co/Jezyk43/f1-overtake-predictor))
- [x] **Etap 5b:** Interaktywne demo — lokalny panel Gradio (`app.py`), eksport ONNX (`src/export_onnx.py`) i publiczny [Hugging Face Static Space](https://huggingface.co/spaces/Jezyk43/f1-overtake-predictor)
- [ ] **Etap 5c:** Finalny artykuł naukowy (4–5 stron A4) i prezentacja z obrony

---

## Autor i informacje formalne

- **Autor:** Kamil Różański
- **Przedmiot:** Future of deep learning (projekt zaliczeniowy, 2026/2027)
- **Wykorzystanie narzędzi AI:** narzędzia AI (Google Gemini) były używane pomocniczo przy planowaniu architektury projektu, redakcji dokumentacji oraz konsultacjach kodu. Wszystkie decyzje metodologiczne, implementacja, eksperymenty i wnioski zostały zweryfikowane samodzielnie (szczegółowy wykaz znajduje się w artykule naukowym).
