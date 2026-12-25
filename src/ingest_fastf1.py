import argparse
import logging
from pathlib import Path
from typing import Optional

import fastf1
import numpy as np
import pandas as pd
import yaml


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_quali_pace(year: int, gp_identifier) -> pd.DataFrame:
    """
    Pobiera oficjalne wyniki kwalifikacji (Q1/Q2/Q3) i oblicza dla każdego kierowcy
    stratę procentową do czasu Pole Position (quali_pct_off_pole).
    Użycie procentu zamiast sekund normalizuje różne długości torów (np. Austria vs Spa).
    """
    try:
        q_session = fastf1.get_session(year, gp_identifier, "Q")
        q_session.load(laps=False, telemetry=False, weather=False, messages=False)
        res = q_session.results
        if res is None or res.empty:
            return pd.DataFrame(columns=["driver", "quali_pos", "quali_pct_off_pole"])

        # Najlepszy oficjalny czas z Q1/Q2/Q3 (już po usunięciu czasów za limity toru)
        q_times = res[["Q1", "Q2", "Q3"]].apply(lambda col: col.dt.total_seconds())
        best_q_s = q_times.min(axis=1)
        pole_s = best_q_s.min()

        out = pd.DataFrame({
            "driver": res["Abbreviation"].astype(str),
            "quali_pos": pd.to_numeric(res["Position"], errors="coerce"),
            "quali_pct_off_pole": ((best_q_s - pole_s) / pole_s) * 100.0 if pd.notna(pole_s) else np.nan,
        })
        return out.drop_duplicates(subset=["driver"])
    except Exception as e:
        logger.warning(f"Brak danych kwalifikacji dla {year} {gp_identifier}: {e}")
        return pd.DataFrame(columns=["driver", "quali_pos", "quali_pct_off_pole"])


def fetch_single_race(year: int, gp_identifier) -> Optional[pd.DataFrame]:
    """
    Pobiera pojedynczy wyścig z FastF1 i przekształca go do płaskiego schematu
    (wszystkie czasy w sekundach float, dołączona pogoda i tempo kwalifikacyjne).
    """
    logger.info(f"Pobieranie wyścigu: {year} | {gp_identifier}")
    session = fastf1.get_session(year, gp_identifier, "R")

    # KLUCZOWA OPTYMALIZACJA: telemetry=False i messages=False przyspieszają pobieranie ~10x
    session.load(laps=True, telemetry=False, weather=True, messages=False)

    laps = session.laps.copy()
    if laps is None or laps.empty:
        logger.warning(f"Puste dane okrążeń dla {year} {gp_identifier}")
        return None

    # Dopasowanie pogody do każdego okrążenia (reset_index zapewnia idealne wyrównanie wierszy)
    weather = laps.get_weather_data().reset_index(drop=True)
    laps = laps.reset_index(drop=True)

    # Konwersja kolumn Timedelta na czyste sekundy (float)
    def td_to_sec(series: pd.Series) -> pd.Series:
        return pd.to_timedelta(series, errors="coerce").dt.total_seconds()

    track_status = laps["TrackStatus"].astype(str).fillna("1")
    # Kody FIA w FastF1: 4=SC, 5=Red Flag, 6=VSC, 7=VSC Ending
    is_neutralized = track_status.str.contains(r"[4567]", regex=True)

    total_laps = session.total_laps if getattr(session, "total_laps", None) else int(laps["LapNumber"].max())

    df = pd.DataFrame({
        # Metadane wyścigu
        "season": int(year),
        "round_number": int(session.event["RoundNumber"]),
        "event_name": str(session.event["EventName"]),
        "location": str(session.event["Location"]),
        "total_laps": int(total_laps),

        # Identyfikacja okrążenia i kierowcy (ID tylko do grupowania par, NIE jako cecha modelu!)
        "driver": laps["Driver"].astype(str),
        "team": laps["Team"].astype(str),
        "lap_number": pd.to_numeric(laps["LapNumber"], errors="coerce"),
        "position": pd.to_numeric(laps["Position"], errors="coerce"),

        # Czasy (wszystkie w sekundach)
        "race_time_s": td_to_sec(laps["Time"]),           # skumulowany czas przekroczenia linii mety
        "lap_time_s": td_to_sec(laps["LapTime"]),
        "sector1_s": td_to_sec(laps["Sector1Time"]),
        "sector2_s": td_to_sec(laps["Sector2Time"]),
        "sector3_s": td_to_sec(laps["Sector3Time"]),

        # Opony i pit-stopy
        "compound": laps["Compound"].astype(str).str.upper(),
        "tyre_life": pd.to_numeric(laps["TyreLife"], errors="coerce"),
        "fresh_tyre": laps["FreshTyre"].fillna(False).astype(bool),
        "stint": pd.to_numeric(laps["Stint"], errors="coerce"),
        "is_pit_in": laps["PitInTime"].notna(),
        "is_pit_out": laps["PitOutTime"].notna(),

        # Status toru i flaga dokładności pomiaru
        "track_status": track_status,
        "is_neutralized": is_neutralized,
        "is_accurate": laps["IsAccurate"].fillna(False).astype(bool),

        # Pogoda na danym okrążeniu
        "track_temp": pd.to_numeric(weather["TrackTemp"], errors="coerce"),
        "air_temp": pd.to_numeric(weather["AirTemp"], errors="coerce"),
        "rainfall": weather["Rainfall"].fillna(False).astype(bool),
    })

    # Dołączenie sobotniego tempa kwalifikacyjnego (świeża forma bolidu + kierowcy na tym torze)
    quali_df = extract_quali_pace(year, gp_identifier)
    df = df.merge(quali_df, on="driver", how="left")

    return df


def build_race_list(cfg: dict, mode: str) -> list[tuple[int, object]]:
    """Buduje listę wyścigów do pobrania: 4 wyścigi (pilot) lub pełne sezony 2023-2026 (full)."""
    if mode == "pilot":
        return [(r["season"], r["gp"]) for r in cfg["data"]["pilot_races"]]

    races = []
    all_seasons = cfg["data"]["seasons_id"] + [cfg["data"]["season_ood"]]
    for year in all_seasons:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        # Dodatkowy filtr: pomijamy eventy bez numeru rundy (np. testy przedsezonowe)
        schedule = schedule[schedule["RoundNumber"] > 0]
        for _, row in schedule.iterrows():
            races.append((year, int(row["RoundNumber"])))
    return races


def main():
    parser = argparse.ArgumentParser(description="Pobieranie danych wyścigowych z FastF1.")
    parser.add_argument("--config", default="configs/config.yaml", help="Ścieżka do pliku config.yaml")
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot", help="pilot (4 GP) lub full (2023-2026)")
    parser.add_argument("--overwrite", action="store_true", help="Nadpisz już zapisane pliki .parquet")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Włączenie lokalnego cache'u FastF1
    cache_dir = Path(cfg["paths"]["fastf1_cache"])
    out_dir = Path(cfg["paths"]["raw_laps_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))

    races = build_race_list(cfg, args.mode)
    logger.info(f"Tryb '{args.mode}': zaplanowano {len(races)} wyścigów.")

    saved_files = []
    for year, gp_id in races:
        safe_name = str(gp_id).replace(" ", "_")
        race_file = out_dir / f"{year}_{safe_name}.parquet"

        if race_file.exists() and not args.overwrite:
            logger.info(f"Pomijam (już pobrano): {race_file.name}")
            saved_files.append(race_file)
            continue

        try:
            df_race = fetch_single_race(year, gp_id)
            if df_race is not None and not df_race.empty:
                df_race.to_parquet(race_file, index=False)
                saved_files.append(race_file)
                logger.info(f"Zapisano {race_file.name} ({len(df_race)} okrążeń)")
        except Exception as e:
            logger.error(f"Błąd podczas pobierania {year} {gp_id}: {e}")

    # Scalenie pobranych wyścigów do jednego pliku roboczego
    if saved_files:
        combined = pd.concat([pd.read_parquet(p) for p in saved_files], ignore_index=True)
        merged_path = out_dir / f"combined_{args.mode}.parquet"
        combined.to_parquet(merged_path, index=False)
        logger.info(f"GOTOWE! Zapisano scalony zbiór: {merged_path} ({len(combined)} wierszy, {combined['event_name'].nunique()} unikalnych GP)")


if __name__ == "__main__":
    main()