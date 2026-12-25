import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Skala miękkości mieszanek (wyższa liczba = bardziej miękka, przyczepniejsza opona)
COMPOUND_SOFTNESS = {
    "SOFT": 3,
    "MEDIUM": 2,
    "HARD": 1,
}


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def determine_overtake_label(
    att: str,
    defn: str,
    lap_t: int,
    horizon: int,
    lookup: dict,
) -> Optional[int]:
    """
    Zwraca etykietę czystego wyprzedzenia na torze w oknie [t+1, t+horizon]:
      1    -> atakujący znalazł się przed broniącym bez udziału pit-stopu / SC / VSC / DNF
      0    -> broniący utrzymał pozycję przez całe okno bez zakłóceń
      None -> obserwacja ocenzurowana (pit-stop, DNF lub SC/VSC przed rozstrzygnięciem)
    """
    for h in range(1, horizon + 1):
        fut_lap = lap_t + h
        att_row = lookup.get((att, fut_lap))
        def_row = lookup.get((defn, fut_lap))

        # Jeśli którykolwiek zniknął (DNF / zdublowanie przed metą) -> cenzurujemy
        if att_row is None or def_row is None:
            return None

        # Jeśli na torze jest SC / VSC / czerwona flaga -> cenzurujemy
        if att_row["is_neutralized"] or def_row["is_neutralized"]:
            return None

        # Jeśli którykolwiek zjechał lub wyjechał z boksu -> to nie jest czyste wyprzedzenie
        if (
            att_row["is_pit_in"]
            or att_row["is_pit_out"]
            or def_row["is_pit_in"]
            or def_row["is_pit_out"]
        ):
            return None

        # Czysta zamiana pozycji przed jakimkolwiek zakłóceniem
        if att_row["position"] < def_row["position"]:
            return 1

    return 0


def build_race_pairs(
    df_race: pd.DataFrame,
    min_lap: int,
    horizon: int,
    max_gap: float,
) -> tuple[list[dict], int]:
    """Buduje wiersze par (atakujący, broniący) dla jednego wyścigu."""
    df = df_race.dropna(subset=["lap_number", "position", "race_time_s"]).copy()
    df["lap_number"] = df["lap_number"].astype(int)
    df["position"] = df["position"].astype(int)
    df = df.drop_duplicates(subset=["driver", "lap_number"], keep="last")

    if df.empty:
        return [], 0

    max_lap = int(df["lap_number"].max())
    total_laps = int(df["total_laps"].iloc[0])

    # Szybki słownik wyszukiwania: (kierowca, numer_okrążenia) -> słownik pól
    lookup = {
        (row.driver, row.lap_number): {
            "position": row.position,
            "race_time_s": row.race_time_s,
            "lap_time_s": row.lap_time_s,
            "is_pit_in": bool(row.is_pit_in),
            "is_pit_out": bool(row.is_pit_out),
            "is_neutralized": bool(row.is_neutralized),
        }
        for row in df.itertuples(index=False)
    }

    records = []
    censored_count = 0

    for lap_t in range(min_lap, max_lap - horizon + 1):
        lap_df = df[df["lap_number"] == lap_t].sort_values("position")
        if len(lap_df) < 2:
            continue

        # Pomijamy samo okrążenie t, jeśli trwa neutralizacja (SC / VSC / Red Flag)
        if lap_df["is_neutralized"].any():
            continue

        rows = list(lap_df.itertuples(index=False))

        for i in range(len(rows) - 1):
            defn = rows[i]       # kierowca z przodu (pozycja P)
            att = rows[i + 1]    # kierowca atakujący (pozycja P+1)

            # Upewniamy się, że faktycznie jadą bezpośrednio jeden za drugim
            if att.position != defn.position + 1:
                continue

            # Pomijamy, jeśli któryś zjeżdża lub wyjeżdża z boksu na bieżącym okrążeniu
            if att.is_pit_in or att.is_pit_out or defn.is_pit_in or defn.is_pit_out:
                continue

            gap_to_front = float(att.race_time_s - defn.race_time_s)
            if gap_to_front <= 0.0 or gap_to_front > max_gap:
                continue

            # Wyznaczenie etykiety z regułami cenzurowania
            label = determine_overtake_label(att.driver, defn.driver, lap_t, horizon, lookup)
            if label is None:
                censored_count += 1
                continue

            # Walka wielobolidowa: strata broniącego się do bolidu przed nim (P-1)
            if i > 0:
                car_ahead = rows[i - 1]
                gap_ahead = float(np.clip(defn.race_time_s - car_ahead.race_time_s, 0.0, 10.0))
            else:
                gap_ahead = 10.0  # lider jedzie w czystym powietrzu

            # Tempo odrabiania straty z poprzedniego 1 i 3 okrążeń (dodatnie = atakujący dogania)
            def calc_closing_rate(k: int) -> float:
                att_prev = lookup.get((att.driver, lap_t - k))
                def_prev = lookup.get((defn.driver, lap_t - k))
                if att_prev is None or def_prev is None:
                    return np.nan
                prev_gap = att_prev["race_time_s"] - def_prev["race_time_s"]
                rate = (prev_gap - gap_to_front) / k
                # Clip chroni przed skokami rzędu 20s po pit-stopie kilka okrążeń wcześniej
                return float(np.clip(rate, -5.0, 5.0))

            closing_1 = calc_closing_rate(1)
            closing_3 = calc_closing_rate(3)

            # Konwencja znaku: wartość dodatnia = przewaga atakującego
            lap_time_diff = (
                float(np.clip(defn.lap_time_s - att.lap_time_s, -5.0, 5.0))
                if pd.notna(defn.lap_time_s) and pd.notna(att.lap_time_s)
                else np.nan
            )
            tyre_life_diff = (
                float(defn.tyre_life - att.tyre_life)
                if pd.notna(defn.tyre_life) and pd.notna(att.tyre_life)
                else np.nan
            )
            soft_att = COMPOUND_SOFTNESS.get(str(att.compound), 0)
            soft_def = COMPOUND_SOFTNESS.get(str(defn.compound), 0)
            quali_pace_diff = (
                float(defn.quali_pct_off_pole - att.quali_pct_off_pole)
                if pd.notna(defn.quali_pct_off_pole) and pd.notna(att.quali_pct_off_pole)
                else np.nan
            )

            records.append({
                # Metadane (NIE wchodzą jako cechy do sieci)
                "season": int(att.season),
                "round_number": int(att.round_number),
                "event_name": str(att.event_name),
                "lap_number": lap_t,
                "attacker": str(att.driver),
                "defender": str(defn.driver),
                "target": int(label),

                # Cechy dystansu i dynamiki
                "gap_to_front": gap_to_front,
                "in_1s_window": int(gap_to_front <= 1.0),
                "gap_ahead": gap_ahead,
                "defender_in_train": int(gap_ahead <= 1.5),
                "closing_rate_1lap": closing_1,
                "closing_rate_3laps": closing_3,
                "lap_time_diff": lap_time_diff,

                # Cechy opon i tempa weekendowego
                "tyre_life_att": float(att.tyre_life) if pd.notna(att.tyre_life) else np.nan,
                "tyre_life_def": float(defn.tyre_life) if pd.notna(defn.tyre_life) else np.nan,
                "tyre_life_diff": tyre_life_diff,
                "compound_softness_diff": int(soft_att - soft_def),
                "quali_pace_diff": quali_pace_diff,

                # Kontekst wyścigu
                "position_att": int(att.position),
                "laps_remaining_pct": float(max(0.0, (total_laps - lap_t) / max(total_laps, 1))),
                "track_temp": float(att.track_temp) if pd.notna(att.track_temp) else np.nan,
                "rainfall": int(bool(att.rainfall)),
            })

    return records, censored_count


def print_balance_report(df_pairs: pd.DataFrame, thresholds: list[float], censored_total: int):
    print("\n" + "=" * 68)
    print(f"RAPORT BALANSU KLAS (odrzucono / ocenzurowano łącznie: {censored_total} par)")
    print("=" * 68)
    for thr in thresholds:
        sub = df_pairs[df_pairs["gap_to_front"] <= thr]
        n = len(sub)
        pos = int(sub["target"].sum())
        pct = (pos / n * 100.0) if n > 0 else 0.0
        print(f"Próg gap <= {thr:.1f} s | próbek: {n:5d} | wyprzedzeń (y=1): {pos:4d} ({pct:5.1f}%)")

    print("\n" + "-" * 68)
    print("ROZKŁAD NA POSZCZEGÓLNE WYŚCIGI (dla progu gap <= 2.0 s)")
    print("-" * 68)
    sub2 = df_pairs[df_pairs["gap_to_front"] <= 2.0]
    summary = (
        sub2.groupby(["season", "event_name"])["target"]
        .agg(probki="count", wyprzedzenia="sum", procent_y1=lambda s: round(s.mean() * 100, 1))
    )
    print(summary.to_string())
    print("=" * 68 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Budowa par kierowców i analiza balansu klas.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_path = Path(cfg["paths"]["raw_laps_dir"]) / f"combined_{args.mode}.parquet"
    out_dir = Path(cfg["paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        raise FileNotFoundError(f"Brak pliku {raw_path}. Najpierw uruchom ingest_fastf1.py --mode {args.mode}")

    df_raw = pd.read_parquet(raw_path)
    min_lap = int(cfg["data"]["min_lap"])
    horizon = int(cfg["data"]["horizon_laps"])
    thresholds = [float(x) for x in cfg["data"]["gap_thresholds_to_test"]]
    max_gap = max(thresholds)

    all_records = []
    censored_total = 0

    for (season, round_num), df_race in df_raw.groupby(["season", "round_number"], sort=True):
        recs, cens = build_race_pairs(df_race, min_lap=min_lap, horizon=horizon, max_gap=max_gap)
        all_records.extend(recs)
        censored_total += cens

    df_pairs = pd.DataFrame(all_records)
    out_path = out_dir / f"pairs_{args.mode}.parquet"
    df_pairs.to_parquet(out_path, index=False)
    logger.info(f"Zapisano {len(df_pairs)} czystych par do: {out_path}")

    print_balance_report(df_pairs, thresholds, censored_total)


if __name__ == "__main__":
    main()