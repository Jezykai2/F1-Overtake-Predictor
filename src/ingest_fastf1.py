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
    Pobiera kwalifikacje (sesja 'Q') czysto z FastF1 i oblicza stratę procentową
    do Pole Position (quali_pct_off_pole).
    Najpierw próbuje oficjalnych kolumn Q1/Q2/Q3, a jeśli są puste — liczy najlepsze
    ważne okrążenie każdego kierowcy bezpośrednio z okrążeń sesji Q.
    """
    empty_df = pd.DataFrame(columns=["driver", "quali_pos", "quali_pct_off_pole"])
    try:
        q_session = fastf1.get_session(year, gp_identifier, "Q")
        q_session.load(laps=True, telemetry=False, weather=False, messages=False)

        res = q_session.results
        best_q_map = pd.Series(dtype=float)

        # Próba 1: oficjalna tabela wyników Q1/Q2/Q3
        if res is not None and not res.empty and all(c in res.columns for c in ["Q1", "Q2", "Q3"]):
            q_times = res[["Q1", "Q2", "Q3"]].apply(lambda col: pd.to_timedelta(col, errors="coerce").dt.total_seconds())
            best_from_res = q_times.min(axis=1)
            if best_from_res.notna().any():
                best_q_map = pd.Series(best_from_res.values, index=res["Abbreviation"].astype(str).values)

        # Próba 2 (fallback na czyste okrążenia F1TV): jeśli Q1/Q2/Q3 były puste
        if best_q_map.empty or not best_q_map.notna().any():
            q_laps = q_session.laps
            if q_laps is not None and not q_laps.empty:
                valid = q_laps[q_laps["LapTime"].notna()].copy()
                if "Deleted" in valid.columns:
                    valid = valid[~valid["Deleted"].eq(True)]
                if not valid.empty:
                    best_q_map = (
                        valid.groupby("Driver")["LapTime"]
                        .min()
                        .dt.total_seconds()
                    )

        if best_q_map.empty or not best_q_map.notna().any():
            return empty_df

        best_q_map = best_q_map.groupby(level=0).min()
        pole_s = best_q_map.min()

        out = pd.DataFrame({
            "driver": best_q_map.index.astype(str),
            "quali_pct_off_pole": ((best_q_map.values - pole_s) / pole_s) * 100.0,
        })

        # Dołączenie pozycji startowej/kwalifikacyjnej
        if res is not None and not res.empty and "Position" in res.columns:
            pos_df = pd.DataFrame({
                "driver": res["Abbreviation"].astype(str),
                "quali_pos": pd.to_numeric(res["Position"], errors="coerce"),
            }).drop_duplicates(subset=["driver"])
            out = pos_df.merge(out, on="driver", how="outer")
        else:
            out["quali_pos"] = out["quali_pct_off_pole"].rank(method="min")

        return out[["driver", "quali_pos", "quali_pct_off_pole"]].drop_duplicates(subset=["driver"])
    except Exception as e:
        if "500 calls" in str(e) or "RateLimit" in type(e).__name__:
            raise
        logger.warning(f"Brak danych kwalifikacji dla {year} {gp_identifier}: {e}")
        return empty_df


def fetch_single_race(year: int, gp_identifier) -> Optional[pd.DataFrame]:
    """
    Pobiera pojedynczy wyścig (sesja 'R') oraz kwalifikacje ('Q') z FastF1
    (treningi FP1-FP3 są pomijane).
    """
    logger.info(f"Pobieranie wyścigu: {year} | {gp_identifier}")
    session = fastf1.get_session(year, gp_identifier, "R")
    session.load(laps=True, telemetry=False, weather=True, messages=False)

    laps = session.laps.copy()
    if laps is None or laps.empty:
        logger.warning(f"Puste dane okrążeń dla {year} {gp_identifier}")
        return None

    weather = laps.get_weather_data().reset_index(drop=True)
    laps = laps.reset_index(drop=True)

    def td_to_sec(series: pd.Series) -> pd.Series:
        return pd.to_timedelta(series, errors="coerce").dt.total_seconds()

    track_status = laps["TrackStatus"].astype(str).fillna("1")
    is_neutralized = track_status.str.contains(r"[4567]", regex=True)

    total_laps = session.total_laps if getattr(session, "total_laps", None) else int(laps["LapNumber"].max())

    df = pd.DataFrame({
        "season": int(year),
        "round_number": int(session.event["RoundNumber"]),
        "event_name": str(session.event["EventName"]),
        "location": str(session.event["Location"]),
        "total_laps": int(total_laps),

        "driver": laps["Driver"].astype(str),
        "team": laps["Team"].astype(str),
        "lap_number": pd.to_numeric(laps["LapNumber"], errors="coerce"),
        "position": pd.to_numeric(laps["Position"], errors="coerce"),

        "race_time_s": td_to_sec(laps["Time"]),
        "lap_time_s": td_to_sec(laps["LapTime"]),
        "sector1_s": td_to_sec(laps["Sector1Time"]),
        "sector2_s": td_to_sec(laps["Sector2Time"]),
        "sector3_s": td_to_sec(laps["Sector3Time"]),

        "compound": laps["Compound"].astype(str).str.upper(),
        "tyre_life": pd.to_numeric(laps["TyreLife"], errors="coerce"),
        "fresh_tyre": laps["FreshTyre"].fillna(False).astype(bool),
        "stint": pd.to_numeric(laps["Stint"], errors="coerce"),
        "is_pit_in": laps["PitInTime"].notna(),
        "is_pit_out": laps["PitOutTime"].notna(),

        "track_status": track_status,
        "is_neutralized": is_neutralized,
        "is_accurate": laps["IsAccurate"].fillna(False).astype(bool),

        "track_temp": pd.to_numeric(weather["TrackTemp"], errors="coerce"),
        "air_temp": pd.to_numeric(weather["AirTemp"], errors="coerce"),
        "rainfall": weather["Rainfall"].fillna(False).astype(bool),
    })

    quali_df = extract_quali_pace(year, gp_identifier)
    df = df.merge(quali_df, on="driver", how="left")

    return df


def repair_missing_quali(race_file: Path, year: int, gp_id) -> None:
    """Jeśli zapisany plik wyścigu ma 100% braków w kwalifikacjach, dociąga tylko sesję 'Q'."""
    df_existing = pd.read_parquet(race_file)
    if "quali_pct_off_pole" in df_existing.columns and df_existing["quali_pct_off_pole"].notna().any():
        logger.info(f"Pomijam (kompletny): {race_file.name}")
        return

    logger.info(f"Naprawiam brakujące kwalifikacje (sesja Q) dla: {race_file.name}")
    quali_df = extract_quali_pace(year, gp_id)
    if quali_df.empty or not quali_df["quali_pct_off_pole"].notna().any():
        logger.warning(f"Nadal brak kwalifikacji dla {race_file.name}")
        return

    df_clean = df_existing.drop(columns=[c for c in ["quali_pos", "quali_pct_off_pole"] if c in df_existing.columns])
    df_fixed = df_clean.merge(quali_df, on="driver", how="left")
    df_fixed.to_parquet(race_file, index=False)
    logger.info(f"Naprawiono kwalifikacje w: {race_file.name}")


def build_race_list(cfg: dict, mode: str) -> list[tuple[int, object]]:
    if mode == "pilot":
        return [(r["season"], r["gp"]) for r in cfg["data"]["pilot_races"]]

    races = []
    all_seasons = cfg["data"]["seasons_id"] + [cfg["data"]["season_ood"]]
    for year in all_seasons:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        schedule = schedule[schedule["RoundNumber"] > 0]
        for _, row in schedule.iterrows():
            races.append((year, int(row["RoundNumber"])))
    return races


def main():
    parser = argparse.ArgumentParser(description="Pobieranie wyścigów (R) i kwalifikacji (Q) z FastF1.")
    parser.add_argument("--config", default="configs/config.yaml", help="Ścieżka do pliku config.yaml")
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot", help="pilot lub full (2023-2026)")
    parser.add_argument("--overwrite", action="store_true", help="Nadpisz już zapisane pliki .parquet")
    args = parser.parse_args()

    cfg = load_config(args.config)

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

        try:
            if race_file.exists() and not args.overwrite:
                repair_missing_quali(race_file, year, gp_id)
                saved_files.append(race_file)
                continue

            df_race = fetch_single_race(year, gp_id)
            if df_race is not None and not df_race.empty:
                df_race.to_parquet(race_file, index=False)
                saved_files.append(race_file)
                logger.info(f"Zapisano {race_file.name} ({len(df_race)} okrążeń)")
        except Exception as e:
            logger.error(f"Błąd podczas pobierania {year} {gp_id}: {e}")
            if "500 calls" in str(e) or "RateLimit" in type(e).__name__:
                logger.warning("Osiągnięto limit zapytań FastF1 (500/h) — przerywam czysto. Uruchom skrypt ponownie, aby dokończyć resztę.")
                break

    # Scalenie wszystkich zapisanych plików pasujących do listy wyścigów
    existing_files = [
        out_dir / f"{year}_{str(gp_id).replace(' ', '_')}.parquet"
        for year, gp_id in races
        if (out_dir / f"{year}_{str(gp_id).replace(' ', '_')}.parquet").exists()
    ]
    if existing_files:
        combined = pd.concat([pd.read_parquet(p) for p in existing_files], ignore_index=True)
        merged_path = out_dir / f"combined_{args.mode}.parquet"
        combined.to_parquet(merged_path, index=False)
        n_races = combined.groupby(["season", "round_number"]).ngroups
        logger.info(f"GOTOWE! Zapisano scalony zbiór: {merged_path} ({len(combined)} wierszy, {n_races} wyścigów GP)")


if __name__ == "__main__":
    main()