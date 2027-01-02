import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    npz = np.load(ROOT_DIR / "data" / "processed" / "dataset_full.npz", allow_pickle=True)
    meta = pd.read_parquet(ROOT_DIR / "data" / "processed" / "pairs_full_meta.parquet")
    circuits = pd.read_csv(ROOT_DIR / "data" / "metadata" / "circuits.csv")
    artifacts = json.loads((ROOT_DIR / "data" / "processed" / "feature_artifacts_full.json").read_text(encoding="utf-8"))
    with open(ROOT_DIR / "data" / "processed" / "preprocessors_full.pkl", "rb") as f:
        prep = pickle.load(f)

    # 1. Automatyczna weryfikacja znaku seq_delta_gap względem closing_rate_1lap
    idx_close = artifacts["tab_features"].index("closing_rate_1lap")
    idx_dgap = artifacts["seq_features"].index("seq_delta_gap")
    corr = float(np.corrcoef(npz["X_tab"][:, idx_close], npz["X_seq"][:, -1, idx_dgap])[0, 1])
    seq_delta_gap_sign = 1 if corr >= 0 else -1
    print(f"Korelacja closing_rate_1lap vs seq_delta_gap(t): {corr:+.4f} -> znak={seq_delta_gap_sign:+d}")

    # 2. Selekcja różnorodnych, autentycznych pojedynków z ood_eval (2026 R12-R23)
    ood_mask = npz["split"] == "ood_eval"
    ood_indices = np.where(ood_mask)[0]
    ood_meta = meta.iloc[ood_indices].copy()
    ood_meta["_npz_idx"] = ood_indices

    rng = np.random.default_rng(42)
    selected_rows = []
    for (_, _), grp in ood_meta.groupby(["round_number", "event_name"], sort=True):
        pos = grp[grp["target"] == 1]
        neg = grp[grp["target"] == 0]
        # Po 3 wyprzedzenia i 3 obrony z każdego wyścigu (z naciskiem na bliskie walki)
        take_pos = pos.sample(n=min(3, len(pos)), random_state=42)
        take_neg = neg.sample(n=min(3, len(neg)), random_state=42)
        selected_rows.append(pd.concat([take_pos, take_neg]))

    sel_df = pd.concat(selected_rows, ignore_index=True)
    sel_df = sel_df.sort_values(["round_number", "lap_number", "position_att"]).reset_index(drop=True)
    sel_idx = sel_df["_npz_idx"].to_numpy(dtype=int)

    # 3. Odtworzenie surowej 5-okrążeniowej historii straty (gap_to_front) do wykresu
    x_seq_sel = npz["X_seq"][sel_idx]
    n_seq_cont = 9  # pierwsze 9 cech sekwencyjnych jest ciągłych i skalowanych przez seq_scaler
    seq_cont_raw = prep["seq_scaler"].inverse_transform(
        x_seq_sel[:, :, :n_seq_cont].reshape(-1, n_seq_cont)
    ).reshape(len(sel_idx), 5, n_seq_cont)
    gap_idx = artifacts["seq_features"].index("seq_gap_to_front")
    gap_histories = np.round(seq_cont_raw[:, :, gap_idx], 3)

    # 4. Zapis lekkiej paczki pod demo (data/demo/)
    out_dir = ROOT_DIR / "data" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_dir / "ood_2026_samples.npz",
        X_tab=npz["X_tab"][sel_idx].astype(np.float32),
        X_tab_pca=npz["X_tab_pca"][sel_idx].astype(np.float32),
        X_seq=npz["X_seq"][sel_idx].astype(np.float32),
        X_static=npz["X_static"][sel_idx].astype(np.float32),
        y=npz["y"][sel_idx].astype(np.int64),
    )

    samples_meta = []
    for i, row in sel_df.iterrows():
        samples_meta.append({
            "idx": int(i),
            "round_number": int(row["round_number"]),
            "event_name": str(row["event_name"]),
            "circuit_id": str(row["circuit_id"]),
            "lap_number": int(row["lap_number"]),
            "attacker": str(row["attacker"]),
            "defender": str(row["defender"]),
            "position_att": int(round(float(row["position_att"]))),
            "target": int(row["target"]),
            "gap_to_front": round(float(row["gap_to_front"]), 3),
            "gap_ahead": round(float(row["gap_ahead"]), 3),
            "closing_rate_1lap": round(float(row["closing_rate_1lap"]), 3),
            "tyre_life_diff": round(float(row["tyre_life_diff"]), 1),
            "compound_softness_diff": round(float(row["compound_softness_diff"]), 1),
            "constructor_form_diff": round(float(row["constructor_form_diff"]), 2),
            "driver_form_diff": round(float(row["driver_form_diff"]), 2),
            "quali_pace_diff": round(float(row["quali_pace_diff"]), 3),
            "rainfall": int(round(float(row["rainfall"]))),
            "gap_history": [float(v) for v in gap_histories[i]],
        })

    circuits_records = []
    for _, c in circuits.sort_values("circuit_name").iterrows():
        length = float(c["track_length_km"])
        turns = float(c["num_turns"])
        circuits_records.append({
            "circuit_id": str(c["circuit_id"]),
            "circuit_name": str(c["circuit_name"]),
            "track_length_km": length,
            "num_turns": turns,
            "turns_per_km": round(turns / length, 4),
            "is_street_circuit": int(c["is_street_circuit"]),
        })

    demo_meta = {
        "seq_delta_gap_sign": seq_delta_gap_sign,
        "circuits": circuits_records,
        "samples": samples_meta,
    }
    (out_dir / "demo_meta.json").write_text(json.dumps(demo_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    size_kb = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file()) / 1024
    print(f"Zapisano {len(samples_meta)} prawdziwych pojedynków 2026 OOD w {out_dir} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()