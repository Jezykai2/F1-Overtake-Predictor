# F1 Overtake Predictor

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-From%20Scratch-ee4c2c.svg)
![Data](https://img.shields.io/badge/Data-FastF1%20%7C%20Jolpica--F1-red.svg)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow.svg)

Projekt indywidualny z głębokiego uczenia (PyTorch), którego celem jest przewidywanie **czystych wyprzedzeń na torze w Formule 1 w horyzoncie najbliższych 3 okrążeń**.

Wszystkie sieci neuronowe budowane są **od zera** (bez gotowych modeli z fine-tuningu), a cały pipeline danych został zaprojektowany ściśle przyczynowo, aby w przyszłości można go było podpiąć pod wyścigi na żywo (LIVE 2027).

---

## O co chodzi w projekcie?

W trakcie wyścigu sama strata czasowa między dwoma bolidami (`gap`) nie wystarcza, żeby ocenić, czy dojdzie do wyprzedzenia. Liczy się m.in. tempo odrabiania straty, przewaga w sektorach, zużycie i mieszanka opon, to czy kierowca z przodu sam nie utknął w „pociągu” za innym bolidem, świeża forma oraz charakterystyka samego toru.

Model rozwiązuje zadanie **klasyfikacji binarnej** dla każdej bliskiej (`gap <= 2.0 s`) pary sąsiadujących na torze kierowców ($P+1$ atakujący vs. $P$ broniący się) dla okrążeń $t \ge 6$:
- **`1` (wyprzedzenie):** kierowca z tyłu wyprzedza rywala na torze w ciągu najbliższych 3 okrążeń (`[t+1, t+3]`).
- **`0` (obrona):** kierowca z przodu utrzymuje pozycję przez całe okno 3 okrążeń.
- **Czyste dane (cenzurowanie):** przypadki przerwane przed manewrem przez pit-stop któregokolwiek z dwójki, awarię (DNF), Safety Car, VSC lub czerwoną flagę są usuwane, żeby model uczył się wyłącznie realnej walki koło w koło.

### Główna hipoteza badawcza
> *Czy pokazanie sieci krótkiej historii ostatnich 5 okrążeń walki (`GRU`) pozwala przewidywać wyprzedzenia skuteczniej niż spojrzenie wyłącznie na jedno, bieżące okrążenie (`MLP` i `Tabular ResNet`) — oraz jak modele uczone na erze DRS (2023–2025) radzą sobie po zmianie przepisów w sezonie 2026?*

---

## Testowane architektury (PyTorch od zera)

Wszystkie architektury zwracają surowe logity (trening z `BCEWithLogitsLoss(pos_weight=4.98)`), a ich hiperparametry są sterowane wyłącznie z pliku `configs/config.yaml`:

| Model | Wejście | Architektura (PyTorch od zera) | Rola w projekcie |
| :--- | :--- | :--- | :--- |
| **`F1MLP`** | 1 okrążenie (`26` cech) | `Linear → BatchNorm1d → GELU → Dropout` (`[64, 32]`) | Lekki punkt odniesienia (**baseline**) |
| **`F1TabularResNet`** | 1 okrążenie (`26` cech) | Projekcja `128` + 2 bloki rezydualne Pre-Norm (`BN → Linear → GELU → Dropout → Linear → Dropout + skip`) | Wpływ głębi, połączeń rezydualnych i regularyzacji |
| **`F1TabularResNet + PCA`** | `20` cech (`15` PCA + `5` binarnych) | Identyczna architektura ResNet (PCA zachowuje **96.72%** wariancji z 21 cech ciągłych) | Kontrolowany eksperyment **ablacyjny PCA** |
| **`F1BattleGRU`** | Sekwencja `(5, 12)` + kontekst `(14)` | 2-warstwowy jednokierunkowy `GRU (64)` + `LayerNorm` + gałąź statyczna (`32`) + głowica fuzyjna | Główny test: czy **dynamika w czasie** daje przewagę |

---

## Dane i zasady rzetelności (Anti-Leakage)

Projekt łączy **trzy spójne źródła danych** z pełnego zakresu sezonów **2023–2026** (**93/93 wyścigi GP**, **104 322 okrążenia**):
1. **`FastF1`** – czasy okrążeń i 3 sektorów, dokładne odstępy (`gap_to_front`, `gap_ahead`), wiek i mieszanki opon, pogoda, status neutralizacji toru oraz sobotnie tempo kwalifikacyjne (`quali_pct_off_pole`).
2. **`Jolpica-F1 API`** – krocząca forma kierowcy i konstruktora z ostatnich 3 GP (`driver_form_last3`, `constructor_form_last3`) liczona ściśle z przesunięciem `.shift(1)` (100% dopasowania, brak wycieku z bieżącej rundy).
3. **Metadane torów FIA (`data/metadata/circuits.csv`)** – statyczne parametry 26 obiektów (długość okrążenia, liczba zakrętów, wskaźnik krętości `turns_per_km`, flaga toru ulicznego).

### Podział chronologiczny gotowego zbioru (`25 407` czystych par; ocenzurowano `4 985`)

| Podzbiór | Liczba GP | Zakres chronologiczny | Liczba par | Wyprzedzenia (`y=1`) | Udział `y=1` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`train`** (era DRS) | 49 | 2023 R1 → 2025 R3 | 13 401 | 2 242 | 16.7% |
| **`val`** (era DRS) | 10 | 2025 R4 → 2025 R13 | 3 027 | 469 | 15.5% |
| **`test_id`** (era DRS) | 11 | 2025 R14 → 2025 R24 | 3 590 | 494 | 13.8% |
| **`ood_adapt`** (Active Aero 2026) | 11 | 2026 R1 → 2026 R11 | 2 337 | 441 | 18.9% |
| **`ood_eval`** (Active Aero 2026) | 12 | 2026 R12 → 2026 R23 | 3 052 | 725 | 23.8% |

**Kluczowe zasady higieny danych:**
- **Brak wycieku z przyszłości (*Anti-Leakage*):** podział wyłącznie całymi weekendami GP; imputacja medianami, `StandardScaler`, `PCA` oraz `pos_weight = 4.98` są dopasowywane wyłącznie na `train`. Poprawność weryfikują automatyczne testy `assert` (0 wspólnych GP, ścisła chronologia, 0 `NaN`/`Inf`).
- **Brak ID kierowców i tabeli sezonu:** model nie widzi nazwisk ani całorocznej punktacji, dzięki czemu generalizuje na debiutantów i zmiany zespołów.
- **Strategia 2026 (Opcja C):** najpierw test *zero-shot* na całym sezonie 2026 (`ood_adapt + ood_eval`), a następnie adaptacja najlepszego modelu na 1. połowie 2026 (`ood_adapt`) i porównanie przed/po na nietkniętej 2. połowie 2026 (`ood_eval`).

---

## Struktura repozytorium

```text
f1-overtake-predictor/
├── README.md                    # Opis projektu, statystyki zbioru i instrukcja uruchomienia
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
│   ├── hpo.py                   # Strojenie hiperparametrów (Optuna wyłącznie na Val) [Etap 3]
│   ├── train.py                 # Pętla treningowa (multi-seed, Early Stopping, adaptacja 2026) [Etap 3]
│   └── evaluate.py              # Ewaluacja ID/OOD, Confusion Matrix, wykresy i XAI (SHAP) [Etap 4]
├── notebooks/                   # Eksploracja danych (EDA) i analiza błędów
├── results/
│   ├── metrics/                 # Logi treningu i tabele porównawcze (JSON / CSV)
│   ├── figures/                 # Wykresy 300 DPI do artykułu naukowego (Loss, PR/ROC, CM, SHAP)
│   └── checkpoints/             # Lokalne wagi modeli (.pt, finalny model publikowany na Hugging Face)
└── paper/                       # Finalny artykuł naukowy (PDF)
```

---

## Instalacja i uruchomienie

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

### 2. Pobranie danych (Etap 1)

```bash
# Okrążenia, sektory, opony, pogoda i kwalifikacje z FastF1 (tryb pilot lub full: 93 GP):
python src/ingest_fastf1.py --mode full

# Forma kierowców i konstruktorów z ostatnich 3 GP (Jolpica-F1 API):
python src/ingest_jolpica.py
```

### 3. Inżynieria cech, DataLoadery i weryfikacja architektur (Etap 2 & 3)

```bash
# Budowa macierzy X_tab, X_tab_pca, X_seq (5 okr.), X_static + automatyczne testy Anti-Leakage:
python src/features.py --mode full

# Smoke test klas PyTorch Dataset i DataLoader:
python src/dataset.py --mode full

# Smoke test wszystkich 4 wariantów architektur (batch z config.yaml + tryb LIVE):
python -m src.models.__init__
```

### 4. HPO, trening i ewaluacja *(kolejne kroki)*

```bash
# python src/hpo.py --config configs/config.yaml
# python src/train.py --config configs/config.yaml
# python src/evaluate.py --config configs/config.yaml
```

---

## Wyniki eksperymentów

*(Tabela zostanie uzupełniona po zakończeniu treningu w Etapie 3 i jednorazowej ewaluacji w Etapie 4. Wartości raportowane jako średnia ± odchylenie standardowe z 3 seedów: `[42, 123, 777]`.)*

| Model | Test ID PR-AUC | Test ID ROC-AUC | Test ID F1 (klasa 1) | Test OOD 2026 PR-AUC | Test OOD 2026 ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `F1MLP` (baseline) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `F1TabularResNet` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `F1TabularResNet + PCA` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `F1BattleGRU` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## Status realizacji (Roadmap)

- [x] **Etap 0:** Struktura repozytorium, plan badawczy i dokumentacja startowa (`README.md`)
- [x] **Etap 1:** Konfiguracja (`config.yaml`), pobieranie danych z `FastF1` (93/93 GP), `Jolpica-F1` i metadanych torów FIA
- [x] **Etap 2:** Inżynieria cech (`25 407` par), okna 5-okrążeniowe, PCA (96.72% wariancji), testy *Anti-Leakage* i `src/dataset.py`
- [ ] **Etap 3:** Architektury w `src/models/` *(gotowe)*, HPO (`Optuna` na `val`), trening multi-seed i adaptacja OOD 2026
- [ ] **Etap 4:** Jednorazowa ewaluacja na `test_id` (2025) i `test_ood` (2026), wykresy, analiza XAI (SHAP) i publikacja na Hugging Face
- [ ] **Etap 5:** Artykuł naukowy (4–5 stron A4) i prezentacja z obrony

---

## Autor i informacje formalne

- **Autor:** Kamil Różański
- **Przedmiot:** Podstawy Głębokiego Uczenia (projekt zaliczeniowy, 2026/2027)
- **Wykorzystanie narzędzi AI:** narzędzia AI (Google Gemini) były używane pomocniczo przy planowaniu architektury projektu, redakcji dokumentacji oraz konsultacjach kodu. Wszystkie decyzje metodologiczne, implementacja, eksperymenty i wnioski zostały zweryfikowane samodzielnie (szczegółowy wykaz znajduje się w artykule naukowym).
