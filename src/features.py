import argparse
import json
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Skala miękkości dla opon slick (wyższa liczba = bardziej miękka, przyczepniejsza opona)
SLICK_SOFTNESS = {"SOFT": 3, "MEDIUM": 2, "HARD": 1}
WET_COMPOUNDS = {"INTERMEDIATE", "WET"}

# --- DEFINICJE ZESTAWÓW CECH (ZERO ID KIEROWCÓW, ZERO TABELI SEZONU) ---

# 1. Cechy ciągłe i binarne dla modeli tabelarycznych (F1MLP, F1TabularResNet)
TAB_CONT_FEATURES = [
    "gap_to_front",
    "gap_ahead",
    "closing_rate_1lap",
    "closing_rate_3laps",
    "lap_time_diff",
    "sector1_diff",
    "sector2_diff",
    "sector3_diff",
    "tyre_life_att",
    "tyre_life_def",
    "tyre_life_diff",
    "compound_softness_diff",
    "quali_pace_diff",
    "driver_form_diff",
    "constructor_form_diff",
    "position_att",
    "laps_remaining_pct",
    "track_temp",
    "track_length_km",
    "num_turns",
    "turns_per_km",
]
TAB_BIN_FEATURES = [
    "in_1s_window",
    "defender_in_train",
    "is_wet_compound",
    "rainfall",
    "is_street_circuit",
]
TAB_FEATURES = TAB_CONT_FEATURES + TAB_BIN_FEATURES

# 2. Cechy dynamiczne w każdym kroku 5-okrążeniowej sekwencji dla F1BattleGRU
SEQ_CONT_FEATURES = [
    "seq_gap_to_front",
    "seq_delta_gap",
    "seq_lap_time_diff",
    "seq_sector1_diff",
    "seq_sector2_diff",
    "seq_sector3_diff",
    "seq_gap_ahead",
    "seq_tyre_life_diff",
    "seq_compound_softness_diff",
]
SEQ_BIN_FEATURES = [
    "seq_in_1s_window",
    "seq_is_neutralized",
    "seq_had_pit",
]
SEQ_FEATURES = SEQ_CONT_FEATURES + SEQ_BIN_FEATURES

# 3. Cechy statyczne / kontekstowe doklejane do stanu ukrytego F1BattleGRU
STATIC_CONT_FEATURES = [
    "tyre_life_att",
    "tyre_life_def",
    "quali_pace_diff",
    "driver_form_diff",
    "constructor_form_diff",
    "position_att",
    "laps_remaining_pct",
    "track_temp",
    "track_length_km",
    "num_turns",
    "turns_per_km",
]
STATIC_BIN_FEATURES = [
    "is_wet_compound",
    "rainfall",
    "is_street_circuit",
]
STATIC_FEATURES = STATIC_CONT_FEATURES + STATIC_BIN_FEATURES


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_external_sources(df_laps: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Łączy okrążenia FastF1 z formą z 3 GP (Jolpica-F1) oraz parametrami torów (circuits.csv)."""
    raw_dir = Path(cfg["paths"]["raw_laps_dir"])
    meta_dir = Path(cfg["paths"]["metadata_dir"])

    jolpica_path = raw_dir / "jolpica_form.parquet"
    circuits_path = meta_dir / "circuits.csv"

    if not jolpica_path.exists():
        raise FileNotFoundError(f"Brak pliku {jolpica_path}. Uruchom najpierw src/ingest_jolpica.py")
    if not circuits_path.exists():
        raise FileNotFoundError(f"Brak pliku {circuits_path}.")

    df = df_laps.copy()
    df["driver"] = df["driver"].astype(str).str.strip().str.upper()

    df_jolpica = pd.read_parquet(jolpica_path)
    df_jolpica["driver"] = df_jolpica["driver"].astype(str).str.strip().str.upper()

    # 1. Mapowanie circuit_id po (season, round_number)
    race_circuits = (
        df_jolpica[["season", "round_number", "circuit_id"]]
        .drop_duplicates(subset=["season", "round_number"])
    )
    df = df.merge(race_circuits, on=["season", "round_number"], how="left")

    # 2. Dołączenie fizycznych parametrów toru z circuits.csv
    df_circuits = pd.read_csv(circuits_path)
    df_circuits["turns_per_km"] = df_circuits["num_turns"] / df_circuits["track_length_km"]
    df = df.merge(
        df_circuits[["circuit_id", "track_length_km", "num_turns", "turns_per_km", "is_street_circuit"]],
        on="circuit_id",
        how="left",
    )

    missing_circuits = df["track_length_km"].isna().sum()
    if missing_circuits > 0:
        bad = df[df["track_length_km"].isna()][["season", "round_number", "event_name"]].drop_duplicates()
        raise ValueError(f"Brak dopasowania w circuits.csv dla:\n{bad}")

    # 3. Dołączenie formy kierowcy i zespołu z 3 ostatnich GP (już z .shift(1) w ingest_jolpica)
    driver_form = df_jolpica[
        ["season", "round_number", "driver", "driver_form_last3", "constructor_form_last3"]
    ].drop_duplicates(subset=["season", "round_number", "driver"])

    df = df.merge(driver_form, on=["season", "round_number", "driver"], how="left")
    match_pct = df["driver_form_last3"].notna().mean() * 100.0
    logger.info(f"Scalono 3 źródła danych | dopasowanie formy Jolpica-F1: {match_pct:.2f}% okrążeń")
    return df


def compute_compound_softness_diff(comp_att: str, comp_def: str) -> float:
    """Różnica miękkości slicków (dodatnia = atakujący ma bardziej miękkie opony)."""
    if comp_att in SLICK_SOFTNESS and comp_def in SLICK_SOFTNESS:
        return float(SLICK_SOFTNESS[comp_att] - SLICK_SOFTNESS[comp_def])
    return 0.0


def determine_overtake_label(
    att: str,
    defn: str,
    lap_t: int,
    horizon: int,
    lookup: dict,
) -> Optional[int]:
    """
    Zwraca etykietę czystego wyprzedzenia w oknie [t+1, t+horizon]:
      1    -> czysta zamiana pozycji na torze bez pit-stopu / SC / VSC / DNF
      0    -> broniący utrzymał pozycję przez całe okno bez zakłóceń
      None -> obserwacja ocenzurowana (odrzucona)
    """
    for h in range(1, horizon + 1):
        fut_lap = lap_t + h
        att_row = lookup.get((att, fut_lap))
        def_row = lookup.get((defn, fut_lap))

        if att_row is None or def_row is None:
            return None
        if att_row["is_neutralized"] or def_row["is_neutralized"]:
            return None
        if (
            att_row["is_pit_in"]
            or att_row["is_pit_out"]
            or def_row["is_pit_in"]
            or def_row["is_pit_out"]
        ):
            return None
        if att_row["position"] < def_row["position"]:
            return 1

    return 0


def build_sequence_window(
    att: str,
    defn: str,
    lap_t: int,
    window_size: int,
    lookup: dict,
    pos_lookup: dict,
) -> np.ndarray:
    """
    Buduje macierz sekwencji (window_size, len(SEQ_FEATURES)) dla okrążeń [t - window_size + 1, ..., t].
    Ściśle przyczynowa (nigdy nie zagląda poza lap_t) — w 100% kompatybilna z trybem LIVE.
    """
    seq_rows = []
    start_lap = lap_t - window_size + 1

    for s in range(start_lap, lap_t + 1):
        a = lookup.get((att, s))
        d = lookup.get((defn, s))

        if a is None or d is None:
            seq_rows.append([np.nan] * len(SEQ_CONT_FEATURES) + [0.0, 0.0, 0.0])
            continue

        raw_gap = a["race_time_s"] - d["race_time_s"]
        gap_step = float(np.clip(raw_gap, -5.0, 10.0))

        # Zmiana odstępu względem kroku s-1 (dodatnia = atakujący odrabia stratę)
        a_prev = lookup.get((att, s - 1))
        d_prev = lookup.get((defn, s - 1))
        if a_prev is not None and d_prev is not None:
            prev_gap = a_prev["race_time_s"] - d_prev["race_time_s"]
            delta_gap = float(np.clip(prev_gap - raw_gap, -5.0, 5.0))
        else:
            delta_gap = np.nan

        def safe_diff(val_def: float, val_att: float, clip_lim: float) -> float:
            if pd.notna(val_def) and pd.notna(val_att):
                return float(np.clip(val_def - val_att, -clip_lim, clip_lim))
            return np.nan

        lap_diff = safe_diff(d["lap_time_s"], a["lap_time_s"], 5.0)
        s1_diff = safe_diff(d["sector1_s"], a["sector1_s"], 3.0)
        s2_diff = safe_diff(d["sector2_s"], a["sector2_s"], 3.0)
        s3_diff = safe_diff(d["sector3_s"], a["sector3_s"], 3.0)

        # Czy broniący się jechał w pociągu za bolidem (P-1) w kroku s?
        if d["position"] > 1:
            ahead_time = pos_lookup.get((s, d["position"] - 1))
            gap_ahead_step = (
                float(np.clip(d["race_time_s"] - ahead_time, 0.0, 10.0))
                if ahead_time is not None
                else 10.0
            )
        else:
            gap_ahead_step = 10.0

        tyre_diff = (
            float(d["tyre_life"] - a["tyre_life"])
            if pd.notna(d["tyre_life"]) and pd.notna(a["tyre_life"])
            else np.nan
        )
        soft_diff = compute_compound_softness_diff(a["compound"], d["compound"])

        in_1s = 1.0 if (0.0 < raw_gap <= 1.0) else 0.0
        neut = 1.0 if (a["is_neutralized"] or d["is_neutralized"]) else 0.0
        had_pit = 1.0 if (a["is_pit_in"] or a["is_pit_out"] or d["is_pit_in"] or d["is_pit_out"]) else 0.0

        seq_rows.append([
            gap_step,
            delta_gap,
            lap_diff,
            s1_diff,
            s2_diff,
            s3_diff,
            gap_ahead_step,
            tyre_diff,
            soft_diff,
            in_1s,
            neut,
            had_pit,
        ])

    return np.asarray(seq_rows, dtype=np.float32)


def build_race_samples(
    df_race: pd.DataFrame,
    min_lap: int,
    window_size: int,
    horizon: int,
    gap_threshold: float,
) -> tuple[list[dict], list[np.ndarray], int]:
    """Buduje zsynchronizowane pary (tabela + okno 5-okrążeniowe) dla jednego GP."""
    df = df_race.dropna(subset=["lap_number", "position", "race_time_s"]).copy()
    df["lap_number"] = df["lap_number"].astype(int)
    df["position"] = df["position"].astype(int)
    df = df.drop_duplicates(subset=["driver", "lap_number"], keep="last")

    if df.empty:
        return [], [], 0

    max_lap = int(df["lap_number"].max())
    total_laps = int(df["total_laps"].iloc[0])

    # Szybkie słowniki O(1) dla jednego wyścigu
    lookup = {}
    pos_lookup = {}
    for row in df.itertuples(index=False):
        lookup[(row.driver, row.lap_number)] = {
            "position": row.position,
            "race_time_s": float(row.race_time_s),
            "lap_time_s": row.lap_time_s,
            "sector1_s": row.sector1_s,
            "sector2_s": row.sector2_s,
            "sector3_s": row.sector3_s,
            "tyre_life": row.tyre_life,
            "compound": str(row.compound).upper(),
            "is_pit_in": bool(row.is_pit_in),
            "is_pit_out": bool(row.is_pit_out),
            "is_neutralized": bool(row.is_neutralized),
        }
        pos_lookup[(row.lap_number, row.position)] = float(row.race_time_s)

    records = []
    sequences = []
    censored_count = 0

    for lap_t in range(min_lap, max_lap - horizon + 1):
        lap_df = df[df["lap_number"] == lap_t].sort_values("position")
        if len(lap_df) < 2 or lap_df["is_neutralized"].any():
            continue

        rows = list(lap_df.itertuples(index=False))

        for i in range(len(rows) - 1):
            defn = rows[i]
            att = rows[i + 1]

            if att.position != defn.position + 1:
                continue
            if att.is_pit_in or att.is_pit_out or defn.is_pit_in or defn.is_pit_out:
                continue

            gap_to_front = float(att.race_time_s - defn.race_time_s)
            if gap_to_front <= 0.0 or gap_to_front > gap_threshold:
                continue

            label = determine_overtake_label(att.driver, defn.driver, lap_t, horizon, lookup)
            if label is None:
                censored_count += 1
                continue

            # Sekwencja 5 ostatnich okrążeń [t-4 .. t]
            seq_arr = build_sequence_window(att.driver, defn.driver, lap_t, window_size, lookup, pos_lookup)

            # Cechy bieżącego okrążenia t (konwencja: dodatnie = przewaga atakującego)
            if i > 0:
                gap_ahead = float(np.clip(defn.race_time_s - rows[i - 1].race_time_s, 0.0, 10.0))
            else:
                gap_ahead = 10.0

            def calc_closing_rate(k: int) -> float:
                a_p = lookup.get((att.driver, lap_t - k))
                d_p = lookup.get((defn.driver, lap_t - k))
                if a_p is None or d_p is None:
                    return np.nan
                prev_gap = a_p["race_time_s"] - d_p["race_time_s"]
                return float(np.clip((prev_gap - gap_to_front) / k, -5.0, 5.0))

            def safe_diff(v_def, v_att, clip_lim: Optional[float] = None) -> float:
                if pd.notna(v_def) and pd.notna(v_att):
                    val = float(v_def - v_att)
                    return float(np.clip(val, -clip_lim, clip_lim)) if clip_lim else val
                return np.nan

            comp_att = str(att.compound).upper()
            comp_def = str(defn.compound).upper()

            rec = {
                # Metadane (NIE trafiają jako wejścia do sieci)
                "season": int(att.season),
                "round_number": int(att.round_number),
                "event_name": str(att.event_name),
                "circuit_id": str(att.circuit_id),
                "lap_number": lap_t,
                "attacker": str(att.driver),
                "defender": str(defn.driver),
                "target": int(label),

                # Cechy ciągłe
                "gap_to_front": gap_to_front,
                "gap_ahead": gap_ahead,
                "closing_rate_1lap": calc_closing_rate(1),
                "closing_rate_3laps": calc_closing_rate(3),
                "lap_time_diff": safe_diff(defn.lap_time_s, att.lap_time_s, 5.0),
                "sector1_diff": safe_diff(defn.sector1_s, att.sector1_s, 3.0),
                "sector2_diff": safe_diff(defn.sector2_s, att.sector2_s, 3.0),
                "sector3_diff": safe_diff(defn.sector3_s, att.sector3_s, 3.0),
                "tyre_life_att": float(att.tyre_life) if pd.notna(att.tyre_life) else np.nan,
                "tyre_life_def": float(defn.tyre_life) if pd.notna(defn.tyre_life) else np.nan,
                "tyre_life_diff": safe_diff(defn.tyre_life, att.tyre_life),
                "compound_softness_diff": compute_compound_softness_diff(comp_att, comp_def),
                "quali_pace_diff": safe_diff(defn.quali_pct_off_pole, att.quali_pct_off_pole),
                "driver_form_diff": safe_diff(att.driver_form_last3, defn.driver_form_last3),
                "constructor_form_diff": safe_diff(att.constructor_form_last3, defn.constructor_form_last3),
                "position_att": float(att.position),
                "laps_remaining_pct": float(max(0.0, (total_laps - lap_t) / max(total_laps, 1))),
                "track_temp": float(att.track_temp) if pd.notna(att.track_temp) else np.nan,
                "track_length_km": float(att.track_length_km),
                "num_turns": float(att.num_turns),
                "turns_per_km": float(att.turns_per_km),

                # Cechy binarne (0 / 1)
                "in_1s_window": int(gap_to_front <= 1.0),
                "defender_in_train": int(gap_ahead <= 1.5),
                "is_wet_compound": int(comp_att in WET_COMPOUNDS or comp_def in WET_COMPOUNDS),
                "rainfall": int(bool(att.rainfall)),
                "is_street_circuit": int(att.is_street_circuit),
            }

            records.append(rec)
            sequences.append(seq_arr)

    return records, sequences, censored_count


def assign_chronological_splits(df_pairs: pd.DataFrame, cfg: dict) -> pd.Series:
    """
    Przypisuje każdemu pełnemu weekendowi GP podzbiór w ścisłej kolejności chronologicznej:
      - Era ID (2023-2025): train -> val -> test_id
      - Era OOD (2026):     ood_adapt (1. połowa) -> ood_eval (2. połowa)
    """
    seasons_id = set(cfg["data"]["seasons_id"])
    season_ood = int(cfg["data"]["season_ood"])
    splits_cfg = cfg["data"]["splits"]

    races = (
        df_pairs[["season", "round_number"]]
        .drop_duplicates()
        .sort_values(["season", "round_number"])
        .reset_index(drop=True)
    )

    id_races = races[races["season"].isin(seasons_id)].reset_index(drop=True)
    ood_races = races[races["season"] == season_ood].reset_index(drop=True)

    n_id = len(id_races)
    n_train = max(1, int(round(n_id * splits_cfg["train_ratio"])))
    n_val = max(1, int(round(n_id * splits_cfg["val_ratio"])))
    if n_train + n_val >= n_id:
        n_val = max(1, n_id - n_train - 1)

    race_to_split = {}
    for idx, row in id_races.iterrows():
        key = (int(row["season"]), int(row["round_number"]))
        if idx < n_train:
            race_to_split[key] = "train"
        elif idx < n_train + n_val:
            race_to_split[key] = "val"
        else:
            race_to_split[key] = "test_id"

    n_ood = len(ood_races)
    n_adapt = max(1, int(n_ood * splits_cfg["ood_adapt_ratio"]))
    for idx, row in ood_races.iterrows():
        key = (int(row["season"]), int(row["round_number"]))
        race_to_split[key] = "ood_adapt" if idx < n_adapt else "ood_eval"

    return pd.Series(
        [race_to_split[(s, r)] for s, r in zip(df_pairs["season"], df_pairs["round_number"])],
        index=df_pairs.index,
        dtype="object",
    )


def fit_transform_anti_leakage(
    df_pairs: pd.DataFrame,
    X_seq_raw: np.ndarray,
    cfg: dict,
) -> tuple[dict, dict, dict]:
    """
    Dopasowuje mediany (imputacja), StandardScaler i PCA WYŁĄCZNIE na podzbiorze 'train',
    a następnie transformuje wszystkie podzbiory bez wycieku z przyszłości.
    """
    splits = df_pairs["split"].values
    train_mask = splits == "train"
    if train_mask.sum() == 0:
        raise RuntimeError("Podzbiór 'train' jest pusty!")

    seed = int(cfg["project"]["seed"])
    pca_var = float(cfg["features"]["pca_variance_ratio"])

    # --- A. Dane tabelaryczne (X_tab i X_tab_pca) ---
    tab_cont_raw = df_pairs[TAB_CONT_FEATURES].to_numpy(dtype=np.float32)
    tab_bin = df_pairs[TAB_BIN_FEATURES].to_numpy(dtype=np.float32)

    tab_medians = np.nanmedian(tab_cont_raw[train_mask], axis=0)
    tab_cont_imp = np.where(np.isnan(tab_cont_raw), tab_medians, tab_cont_raw)

    tab_scaler = StandardScaler()
    tab_scaler.fit(tab_cont_imp[train_mask])
    tab_cont_scaled = tab_scaler.transform(tab_cont_imp).astype(np.float32)

    # PCA wyłącznie na ustandaryzowanych cechach ciągłych (dopasowane na train)
    pca = PCA(n_components=pca_var, random_state=seed)
    pca.fit(tab_cont_scaled[train_mask])
    tab_cont_pca = pca.transform(tab_cont_scaled).astype(np.float32)

    X_tab = np.concatenate([tab_cont_scaled, tab_bin], axis=1).astype(np.float32)
    X_tab_pca = np.concatenate([tab_cont_pca, tab_bin], axis=1).astype(np.float32)

    # --- B. Dane statyczne pod F1BattleGRU (X_static) ---
    stat_cont_raw = df_pairs[STATIC_CONT_FEATURES].to_numpy(dtype=np.float32)
    stat_bin = df_pairs[STATIC_BIN_FEATURES].to_numpy(dtype=np.float32)

    stat_medians = np.nanmedian(stat_cont_raw[train_mask], axis=0)
    stat_cont_imp = np.where(np.isnan(stat_cont_raw), stat_medians, stat_cont_raw)

    stat_scaler = StandardScaler()
    stat_scaler.fit(stat_cont_imp[train_mask])
    stat_cont_scaled = stat_scaler.transform(stat_cont_imp).astype(np.float32)
    X_static = np.concatenate([stat_cont_scaled, stat_bin], axis=1).astype(np.float32)

    # --- C. Sekwencje 5-okrążeniowe pod F1BattleGRU (X_seq) ---
    n_seq_cont = len(SEQ_CONT_FEATURES)
    seq_cont_raw = X_seq_raw[:, :, :n_seq_cont]
    seq_bin = X_seq_raw[:, :, n_seq_cont:]

    # Mediany i StandardScaler liczone na spłaszczonych krokach czasu WYŁĄCZNIE z 'train'
    seq_medians = np.nanmedian(seq_cont_raw[train_mask].reshape(-1, n_seq_cont), axis=0)
    seq_cont_imp = np.where(np.isnan(seq_cont_raw), seq_medians, seq_cont_raw)

    seq_scaler = StandardScaler()
    seq_scaler.fit(seq_cont_imp[train_mask].reshape(-1, n_seq_cont))
    n_samples, win_len, _ = seq_cont_imp.shape
    seq_cont_scaled = (
        seq_scaler.transform(seq_cont_imp.reshape(-1, n_seq_cont))
        .reshape(n_samples, win_len, n_seq_cont)
        .astype(np.float32)
    )
    X_seq = np.concatenate([seq_cont_scaled, seq_bin], axis=2).astype(np.float32)

    y = df_pairs["target"].to_numpy(dtype=np.int64)

    # Waga klasy pozytywnej (pos_weight) liczona ściśle na 'train'
    n_pos_train = int((y[train_mask] == 1).sum())
    n_neg_train = int((y[train_mask] == 0).sum())
    pos_weight = float(n_neg_train / max(n_pos_train, 1))

    arrays = {
        "X_tab": X_tab,
        "X_tab_pca": X_tab_pca,
        "X_seq": X_seq,
        "X_static": X_static,
        "y": y,
        "split": splits.astype(str),
    }
    preprocessors = {
        "tab_medians": tab_medians,
        "tab_scaler": tab_scaler,
        "pca": pca,
        "stat_medians": stat_medians,
        "stat_scaler": stat_scaler,
        "seq_medians": seq_medians,
        "seq_scaler": seq_scaler,
    }
    artifacts = {
        "tab_features": TAB_FEATURES,
        "tab_cont_features": TAB_CONT_FEATURES,
        "tab_bin_features": TAB_BIN_FEATURES,
        "seq_features": SEQ_FEATURES,
        "static_features": STATIC_FEATURES,
        "pca_n_components": int(pca.n_components_),
        "pca_explained_variance_sum": float(np.sum(pca.explained_variance_ratio_)),
        "pca_input_cont_dim": len(TAB_CONT_FEATURES),
        "pca_total_output_dim": int(X_tab_pca.shape[1]),
        "train_pos_weight": round(pos_weight, 4),
    }
    return arrays, preprocessors, artifacts


def run_anti_leakage_checks(df_pairs: pd.DataFrame, arrays: dict) -> None:
    """Automatyczna weryfikacja braku wycieku danych (Anti-Leakage) i poprawności kształtów."""
    # 1. Sprawdzenie braku NaN i Inf w każdej macierzy
    for name in ["X_tab", "X_tab_pca", "X_seq", "X_static", "y"]:
        arr = arrays[name]
        assert not np.isnan(arr).any(), f"Wykryto NaN w macierzy {name}!"
        assert not np.isinf(arr).any(), f"Wykryto Inf w macierzy {name}!"

    # 2. Sprawdzenie idealnego wyrównania długości
    n = len(df_pairs)
    for name, arr in arrays.items():
        assert len(arr) == n, f"Niezgodna liczba próbek w {name}: {len(arr)} vs {n}"

    # 3. Sprawdzenie rozłączności wyścigów i ścisłej chronologii między podzbiorami
    order = ["train", "val", "test_id", "ood_adapt", "ood_eval"]
    race_sets = {}
    race_ranges = {}

    for sp in order:
        sub = df_pairs[df_pairs["split"] == sp]
        if sub.empty:
            continue
        keys = set(zip(sub["season"], sub["round_number"]))
        race_sets[sp] = keys
        race_ranges[sp] = (min(keys), max(keys))

    present = list(race_sets.keys())
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            s1, s2 = present[i], present[j]
            overlap = race_sets[s1].intersection(race_sets[s2])
            assert len(overlap) == 0, f"WYCIEK DANYCH! Wspólne wyścigi między {s1} i {s2}: {overlap}"
            assert race_ranges[s1][1] < race_ranges[s2][0], (
                f"NARUSZONA CHRONOLOGIA! {s1} kończy się na {race_ranges[s1][1]}, "
                f"a {s2} zaczyna od {race_ranges[s2][0]}"
            )

    logger.info("TESTY ANTI-LEAKAGE ZALICZONE (0 wspólnych GP, ścisła chronologia, 0 NaN/Inf).")


def print_dataset_report(df_pairs: pd.DataFrame, arrays: dict, artifacts: dict, censored_total: int) -> None:
    print("\n" + "=" * 78)
    print(f"RAPORT GOTOWEGO ZBIORU DANYCH (ocenzurowano łącznie: {censored_total} par)")
    print("=" * 78)
    order = ["train", "val", "test_id", "ood_adapt", "ood_eval"]
    rows = []
    for sp in order:
        sub = df_pairs[df_pairs["split"] == sp]
        if sub.empty:
            continue
        races = sub.groupby(["season", "round_number"]).ngroups
        first_gp = f"{sub['season'].min()} R{sub[sub['season'] == sub['season'].min()]['round_number'].min()}"
        last_gp = f"{sub['season'].max()} R{sub[sub['season'] == sub['season'].max()]['round_number'].max()}"
        rows.append({
            "split": sp,
            "wyscigi_GP": races,
            "zakres": f"{first_gp} -> {last_gp}",
            "probki": len(sub),
            "y=1": int(sub["target"].sum()),
            "procent_y1": round(sub["target"].mean() * 100.0, 1),
        })
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n" + "-" * 78)
    print("KSZTAŁTY MACIERZY WEJŚCIOWYCH (PyTorch):")
    print(f"  X_tab     (MLP / ResNet)     : {arrays['X_tab'].shape}")
    print(
        f"  X_tab_pca (ResNet + PCA 95%) : {arrays['X_tab_pca'].shape} "
        f"(skompresowano {artifacts['pca_input_cont_dim']} cech ciągłych -> {artifacts['pca_n_components']} składowych, "
        f"wariancja: {artifacts['pca_explained_variance_sum']*100:.2f}%)"
    )
    print(f"  X_seq     (BattleGRU okno 5) : {arrays['X_seq'].shape}  [próbki, T=5 okrążeń, cechy kroku]")
    print(f"  X_static  (BattleGRU kontekst): {arrays['X_static'].shape}")
    print(f"  pos_weight (z samego train)  : {artifacts['train_pos_weight']:.2f}")
    print("=" * 78 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Etap 2: pełna inżynieria cech, okna 5-okrążeniowe i podział Anti-Leakage.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_path = Path(cfg["paths"]["raw_laps_dir"]) / f"combined_{args.mode}.parquet"
    out_dir = Path(cfg["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        raise FileNotFoundError(f"Brak pliku {raw_path}. Najpierw uruchom ingest_fastf1.py --mode {args.mode}")

    df_raw = pd.read_parquet(raw_path)
    df_merged = merge_external_sources(df_raw, cfg)

    min_lap = int(cfg["data"]["min_lap"])
    window_size = int(cfg["data"]["window_size"])
    horizon = int(cfg["data"]["horizon_laps"])
    gap_threshold = float(cfg["data"]["default_gap_threshold"])

    all_records = []
    all_sequences = []
    censored_total = 0

    for (_, _), df_race in df_merged.groupby(["season", "round_number"], sort=True):
        recs, seqs, cens = build_race_samples(
            df_race,
            min_lap=min_lap,
            window_size=window_size,
            horizon=horizon,
            gap_threshold=gap_threshold,
        )
        all_records.extend(recs)
        all_sequences.extend(seqs)
        censored_total += cens

    df_pairs = pd.DataFrame(all_records)
    X_seq_raw = np.stack(all_sequences, axis=0)

    # Podział chronologiczny po pełnych weekendach GP
    df_pairs["split"] = assign_chronological_splits(df_pairs, cfg)

    # Imputacja, skalowanie i PCA dopasowane wyłącznie na 'train'
    arrays, preprocessors, artifacts = fit_transform_anti_leakage(df_pairs, X_seq_raw, cfg)

    # Automatyczne testy Anti-Leakage
    run_anti_leakage_checks(df_pairs, arrays)

    # Zapis gotowych zbiorów i artefaktów
    npz_path = out_dir / f"dataset_{args.mode}.npz"
    meta_path = out_dir / f"pairs_{args.mode}_meta.parquet"
    prep_path = out_dir / f"preprocessors_{args.mode}.pkl"
    art_path = out_dir / f"feature_artifacts_{args.mode}.json"

    np.savez_compressed(npz_path, **arrays)
    df_pairs.to_parquet(meta_path, index=False)
    with open(prep_path, "wb") as f:
        pickle.dump(preprocessors, f)
    with open(art_path, "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2, ensure_ascii=False)

    logger.info(f"Zapisano macierze PyTorch do: {npz_path}")
    logger.info(f"Zapisano metadane i cechy surowe do: {meta_path}")
    print_dataset_report(df_pairs, arrays, artifacts, censored_total)


if __name__ == "__main__":
    main()