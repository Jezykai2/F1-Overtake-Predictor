# F1 Overtake Predictor

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-From%20Scratch-ee4c2c.svg)
![Data](https://img.shields.io/badge/Data-FastF1%20%7C%20Jolpica--F1-red.svg)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow.svg)

Projekt indywidualny z głębokiego uczenia (PyTorch), którego celem jest przewidywanie **czystych wyprzedzeń na torze w Formule 1 w horyzoncie najbliższych 3 okrążeń**.

Wszystkie sieci neuronowe budowane są **od zera** (bez gotowych modeli z fine-tuningu), a cały pipeline danych został zaprojektowany tak, aby w przyszłości można go było podpiąć pod wyścigi na żywo (LIVE 2027).

---

## O co chodzi w projekcie?

W trakcie wyścigu sama strata czasowa między dwoma bolidami (`gap`) nie wystarcza, żeby ocenić, czy dojdzie do wyprzedzenia. Liczy się m.in. tempo odrabiania straty, zużycie i mieszanka opon, to czy kierowca z przodu sam nie utknął w „pociągu” za innym bolidem oraz charakterystyka samego toru.

Model rozwiązuje zadanie **klasyfikacji binarnej** dla każdej pary sąsiadujących na torze kierowców ($P+1$ atakujący vs. $P$ broniący się):
- **`1` (wyprzedzenie):** kierowca z tyłu wyprzedza rywala na torze w ciągu najbliższych 3 okrążeń.
- **`0` (obrona):** kierowca z przodu utrzymuje pozycję przez kolejne 3 okrążenia.
- **Czyste dane (cenzurowanie):** przypadki przerwane przez pit-stop, awarię (DNF), Safety Car, VSC lub czerwoną flagę są usuwane, żeby model uczył się wyłącznie realnej walki na torze.

### Główna hipoteza badawcza
> *Czy pokazanie sieci krótkiej historii ostatnich 5 okrążeń walki (`GRU`) pozwala przewidywać wyprzedzenia skuteczniej niż spojrzenie wyłącznie na jedno, bieżące okrążenie (`MLP` i `Tabular ResNet`) — oraz jak modele uczone na erze DRS (2023–2025) radzą sobie po zmianie przepisów w sezonie 2026?*

---

## Testowane architektury (PyTorch od zera)

W projekcie porównujemy 3 różne podejścia do sieci neuronowych oraz dodatkowy test redukcji wymiarowości (PCA):

| Model | Co widzi na wejściu? | Jak działa (w skrócie) | Rola w projekcie |
| :--- | :--- | :--- | :--- |
| **`F1MLP`** | 1 okrążenie (tabela) | Klasyczna sieć wielowarstwowa (`Linear` + `ReLU`) | Prosty punkt odniesienia (**baseline**) |
| **`F1TabularResNet`** | 1 okrążenie (tabela) | Sieć z blokami rezydualnymi (*skip connections*), `BatchNorm` i `Dropout` | Sprawdzenie wpływu głębi i **regularyzacji** |
| **`F1TabularResNet + PCA`** | Cechy ciągłe po **PCA** (95% wariancji) + kategoryczne | Ta sama architektura co wyżej na skompresowanych cechach | Kontrolowany eksperyment **ablacyjny PCA** |
| **`F1BattleGRU`** | Sekwencja **5 ostatnich okrążeń** + parametry toru | Jednokierunkowa sieć rekurencyjna `GRU` z pamięcią przebiegu walki | Główny test: czy **dynamika w czasie** daje przewagę |

---

## Dane i zasady rzetelności (Anti-Leakage)

Projekt łączy **dwa niezależne źródła danych** z sezonów **2023–2026**:
1. **`FastF1`** – czasy okrążeń i sektorów, dokładne odstępy (`gap`), wiek i mieszanki opon, pogoda, status toru oraz sobotnie tempo z kwalifikacji (procentowa strata do Pole Position).
2. **`Jolpica-F1 API` + metadane torów FIA** – statyczna charakterystyka obiektu (długość toru, liczba zakrętów, tor uliczny vs. stały) oraz krótka, bieżąca forma z ostatnich 3 GP.

**Kluczowe zasady higieny danych:**
- **Brak wycieku z przyszłości (*Anti-Leakage*):** zbiór dzielony jest wyłącznie **chronologicznie po całych weekendach Grand Prix** (nigdy losowo po wierszach). Skalery (`StandardScaler`) i `PCA` są dopasowywane wyłącznie na zbiorze treningowym.
- **Brak ID kierowców i tabeli sezonu:** model nie dostaje nazwisk zawodników ani całorocznej punktacji, żeby nie mylić umiejętności kierowcy z dominacją bolidu i bez problemu działać dla debiutantów oraz po zmianach zespołów.
- **Test zmiany przepisów 2026 (Opcja C):** modele są najpierw trenowane na erze DRS (2023–2025) i sprawdzane na całym sezonie 2026 (era Active Aero / Overtake Mode) jako test przesunięcia domenowego (`Test_OOD`). Następnie najlepszy model jest douczany na 1. połowie 2026 i porównywany na 2. połowie 2026.

---

## Struktura repozytorium

```text
f1-overtake-predictor/
├── README.md                    # Ten plik — opis projektu i instrukcja uruchomienia
├── requirements.txt             # Lista wymaganych bibliotek Pythona
├── configs/
│   └── config.yaml              # Centralne ustawienia (lata, progi, hiperparametry, seedy)
├── data/
│   ├── fastf1_cache/            # Lokalny cache FastF1 (ignorowany przez Git)
│   ├── raw_laps/                # Pobrane, ustandaryzowane tabele okrążeń (.parquet)
│   ├── metadata/                # Parametry statyczne torów FIA (.csv)
│   └── processed/               # Gotowe zbiory train / val / test_id / test_ood (.parquet)
├── src/
│   └── models/
│   │   ├── __init__.py              # fabryka build_model(), count_parameters() + wspólny smoke test
│   │   ├── mlp.py                   # F1MLP
│   │   ├── resnet.py                # TabularResBlock + F1TabularResNet
│   │   ├── gru.py                   # F1BattleGRU
│   ├── ingest_fastf1.py         # Pobieranie danych z FastF1 (tryb pilot i full)
│   ├── ingest_jolpica.py        # Pobieranie 2. źródła danych (Jolpica-F1)
│   ├── features.py              # Budowa par, etykietowanie, okna 5-okrążeniowe, PCA
│   ├── dataset.py               # Klasy PyTorch Dataset (tabelaryczny i sekwencyjny)
│   ├── models.py                # Implementacje F1MLP, F1TabularResNet i F1BattleGRU
│   ├── train.py                 # Trening, logowanie Loss/Acc, Early Stopping
│   └── evaluate.py              # Ewaluacja, Confusion Matrix, wykresy i analiza XAI (SHAP)
├── notebooks/                   # Eksploracja danych (EDA), dobór progu gap i analiza błędów
├── results/
│   ├── metrics/                 # Logi treningu i tabele porównawcze (JSON / CSV)
│   ├── figures/                 # Wykresy do artykułu naukowego (Loss, Acc, CM, SHAP)
│   └── checkpoints/             # Lokalne wagi modeli (.pt, finalny model na Hugging Face)
└── paper/                       # Finalny artykuł naukowy (PDF)
```

---

## Instalacja i uruchomienie

### 1. Przygotowanie środowiska

```bash
git clone [https://github.com/](https://github.com/)Jezykai2/f1-overtake-predictor.git
cd f1-overtake-predictor

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Pobranie danych (`FastF1`)

Na początek zalecany jest szybki tryb pilotażowy (5 wyścigów testowych: Monaco, Silverstone, Monza 2025 oraz Monza i Las Vegas 2026):

```bash
python src/ingest_fastf1.py --mode pilot
```

Pobranie pełnego zakresu sezonów 2023–2026 (pierwsze uruchomienie zapisuje cache lokalnie):

```bash
python src/ingest_fastf1.py --mode full
```

### 3. Przygotowanie cech, trening i ewaluacja *(kolejne etapy)*

```bash
python src/features.py --mode pilot
# Kolejne skrypty zostaną dodane w Etapach 2–4:
# python src/train.py --config configs/config.yaml
# python src/evaluate.py --config configs/config.yaml
```

---

## Wyniki eksperymentów

*(Tabela zostanie uzupełniona po zakończeniu treningu w Etapie 3 i ewaluacji w Etapie 4. Wartości raportowane jako średnia ± odchylenie standardowe z 3 losowych seedów.)*

| Model | Test ID Accuracy | Test ID F1 (klasa 1) | Test ID ROC-AUC | Test OOD 2026 ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| `F1MLP` (baseline) | *TBD* | *TBD* | *TBD* | *TBD* |
| `F1TabularResNet` | *TBD* | *TBD* | *TBD* | *TBD* |
| `F1TabularResNet + PCA` | *TBD* | *TBD* | *TBD* | *TBD* |
| `F1BattleGRU` | *TBD* | *TBD* | *TBD* | *TBD* |

---

## Status realizacji (Roadmap)

- [x] **Etap 0:** Struktura repozytorium, plan badawczy i dokumentacja startowa (`README.md`)
- [x] **Etap 1:** Konfiguracja (`config.yaml`), pobieranie danych z `FastF1` i `Jolpica-F1`, testy balansu klas
- [x] **Etap 2:** Inżynieria cech, budowa okien 5-okrążeniowych, podział chronologiczny i testy *Anti-Leakage*
- [ ] **Etap 3:** Implementacja i trening `F1MLP`, `F1TabularResNet` (+ PCA) oraz `F1BattleGRU`
- [ ] **Etap 4:** Ewaluacja na 2025 (`Test_ID`) i 2026 (`Test_OOD`), analiza SHAP i publikacja modelu na Hugging Face
- [ ] **Etap 5:** Artykuł naukowy (4–5 stron A4) i przygotowanie prezentacji

---

## Autor i informacje formalne

- **Autor:** Kamil Różański
- **Przedmiot:** Podstawy Głębokiego Uczenia (projekt zaliczeniowy, 2026/2027)
- **Wykorzystanie narzędzi AI:** narzędzia AI (Google Gemini) były używane pomocniczo przy planowaniu architektury projektu, redakcji dokumentacji oraz konsultacjach kodu. Wszystkie decyzje metodologiczne, implementacja, eksperymenty i wnioski zostały zweryfikowane samodzielnie (szczegółowy wykaz znajduje się w artykule naukowym).
