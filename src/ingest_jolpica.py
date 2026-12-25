import argparse
import logging
import time
from pathlib import Path

import pandas as pd
import requests
import yaml


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

BASE_URL = "https://api.jolpi.ca/ergast/f1"


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_json_with_retry(url: str, params: dict, max_retries: int = 4) -> dict:
    """Wysyła zapytanie GET z obsługą limitu zapytań (HTTP 429) w Jolpica-F1."""
    for attempt in range(1, max_retries + 1):
        resp = requests.get(url, params=params, timeout=20)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 429:
            wait_s = 2.0 * attempt
            logger.warning(f"Limit API (429) — czekam {wait_s:.1f}s (próba {attempt}/{max_retries})")
            time.sleep(wait_s)
            continue
        resp.raise_for_status()
    raise RuntimeError(f"Nie udało się pobrać danych po {max_retries} próbach: {url}")


def fetch_season_results(season: int) -> pd.DataFrame:
    """
    Pobiera wszystkie wyniki wyścigów dla jednego sezonu z obsługą paginacji
    (API zwraca maksymalnie 100 wyników na jedną stronę).
    """
    url = f"{BASE_URL}/{season}/results.json"
    limit = 100
    offset = 0
    rows = []

    logger.info(f"Pobieranie wyników z Jolpica-F1 dla sezonu {season}...")

    while True:
        payload = fetch_json_with_retry(url, params={"limit": limit, "offset": offset})
        mrdata = payload["MRData"]
        total = int(mrdata["total"])
        races = mrdata["RaceTable"]["Races"]

        for race in races:
            round_num = int(race["round"])
            circuit = race["Circuit"]
            circuit_id = str(circuit["circuitId"])
            circuit_name = str(circuit["circuitName"])

            for res in race.get("Results", []):
                drv = res["Driver"]
                # Trzyliterowy kod kierowcy (np. VER, NOR, ANT) do łączenia z FastF1
                code = drv.get("code") or drv["familyName"][:3].upper()
                rows.append({
                    "season": int(season),
                    "round_number": round_num,
                    "circuit_id": circuit_id,
                    "circuit_name": circuit_name,
                    "driver": str(code).upper(),
                    "constructor_id": str(res["Constructor"]["constructorId"]),
                    "points": float(res.get("points", 0.0)),
                })

        offset += limit
        if offset >= total or total == 0:
            break

        # Delikatna pauza, żeby nie przekroczyć limitu 4 zapytań/sekundę
        time.sleep(0.35)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["season", "round_number", "driver"], keep="last")
    return df


def compute_rolling_form(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    Oblicza kroczącą formę z ostatnich `window` wyścigów ŚCIŚLE PRZED daną rundą (.shift(1)).
    Brak wycieku z bieżącego wyścigu i brak przenoszenia formy między sezonami.
    """
    df = df.sort_values(["season", "driver", "round_number"]).copy()

    # 1. Świeża forma kierowcy (średnia pkt z ostatnich 3 GP w tym sezonie)
    df["driver_form_last3"] = (
        df.groupby(["season", "driver"])["points"]
        .transform(lambda s: s.shift(1).rolling(window=window, min_periods=1).mean())
        .fillna(0.0)
    )

    # 2. Świeża forma zespołu (średnia sumy pkt obu aut z ostatnich 3 GP)
    team_race = (
        df.groupby(["season", "round_number", "constructor_id"], as_index=False)["points"]
        .sum()
        .sort_values(["season", "constructor_id", "round_number"])
    )
    team_race["constructor_form_last3"] = (
        team_race.groupby(["season", "constructor_id"])["points"]
        .transform(lambda s: s.shift(1).rolling(window=window, min_periods=1).mean())
        .fillna(0.0)
    )

    df = df.merge(
        team_race[["season", "round_number", "constructor_id", "constructor_form_last3"]],
        on=["season", "round_number", "constructor_id"],
        how="left",
    )
    return df


def main():
    parser = argparse.ArgumentParser(description="Pobieranie 2. źródła danych z Jolpica-F1 API.")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    all_seasons = cfg["data"]["seasons_id"] + [cfg["data"]["season_ood"]]
    window = int(cfg["features"]["rolling_form_races"])
    out_dir = Path(cfg["paths"]["raw_laps_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for year in all_seasons:
        df_year = fetch_season_results(year)
        if df_year.empty:
            logger.warning(f"Brak wyników w Jolpica-F1 dla sezonu {year}!")
        else:
            frames.append(df_year)
            logger.info(
                f"Sezon {year}: {df_year['round_number'].nunique()} rund, "
                f"{len(df_year)} wierszy wyników."
            )

    if not frames:
        raise RuntimeError("Nie pobrano żadnych danych z Jolpica-F1.")

    full_df = pd.concat(frames, ignore_index=True)
    full_df = compute_rolling_form(full_df, window=window)

    out_path = out_dir / "jolpica_form.parquet"
    full_df.to_parquet(out_path, index=False)
    logger.info(f"GOTOWE! Zapisano 2. źródło danych do: {out_path}")

    print("\n" + "=" * 68)
    print("PODSUMOWANIE JOLPICA-F1 (2023–2026)")
    print("=" * 68)
    summary = full_df.groupby("season").agg(
        rundy=("round_number", "nunique"),
        wiersze=("driver", "count"),
        unikalne_tory=("circuit_id", "nunique"),
    )
    print(summary.to_string())
    print("\nUnikalne circuit_id w całym zbiorze:")
    print(sorted(full_df["circuit_id"].unique().tolist()))
    print("=" * 68 + "\n")


if __name__ == "__main__":
    main()