import json
import sys
from pathlib import Path

import importlib
import gradio as gr
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent
HF_REPO_ID = "Jezyk43/f1-overtake-predictor"
ALL_MODELS = ("gru", "mlp", "resnet", "resnet_pca")

MODEL_DISPLAY = [
    ("hybrid", "Hybryda GRU + MLP (50/50)", "#E10600"),
    ("gru", "F1BattleGRU (5 okrążeń)", "#1E88E5"),
    ("mlp", "F1MLP (1 okrążenie)", "#43A047"),
    ("resnet", "F1TabularResNet", "#FB8C00"),
    ("resnet_pca", "F1TabularResNet + PCA", "#8E24AA"),
]


def load_predictor():
    """Lokalnie ładuje wagi z repo; w chmurze (HF Space) pobiera paczkę z Hugging Face Hub."""
    local_ckpts = ROOT_DIR / "results" / "checkpoints" / "gru_hpo_adapted_seed42.pt"
    if local_ckpts.exists() and (ROOT_DIR / "src" / "inference.py").exists():
        from src.inference import F1OvertakePredictor

        return F1OvertakePredictor.from_local_repo(ROOT_DIR, models_to_load=ALL_MODELS)

    from huggingface_hub import snapshot_download

    bundle_dir = snapshot_download(repo_id=HF_REPO_ID)
    if bundle_dir not in sys.path:
        sys.path.insert(0, bundle_dir)
    inference_mod = importlib.import_module("inference")
    return inference_mod.F1OvertakePredictor.from_bundle_dir(bundle_dir, models_to_load=ALL_MODELS)

    return F1OvertakePredictor.from_bundle_dir(bundle_dir, models_to_load=ALL_MODELS)


PREDICTOR = load_predictor()
DEMO_DIR = ROOT_DIR / "data" / "demo"
DEMO_META = json.loads((DEMO_DIR / "demo_meta.json").read_text(encoding="utf-8"))
OOD_NPZ = np.load(DEMO_DIR / "ood_2026_samples.npz")

SEQ_DGAP_SIGN = int(DEMO_META["seq_delta_gap_sign"])
CIRCUITS_BY_NAME = {c["circuit_name"]: c for c in DEMO_META["circuits"]}
CIRCUIT_NAMES = list(CIRCUITS_BY_NAME.keys())
DEFAULT_CIRCUIT = "Autodromo Nazionale Monza" if "Autodromo Nazionale Monza" in CIRCUITS_BY_NAME else CIRCUIT_NAMES[0]

SAMPLES = DEMO_META["samples"]
EVENTS_2026 = sorted({(s["round_number"], s["event_name"]) for s in SAMPLES})
EVENT_LABELS = [f"R{r:02d} — {name}" for r, name in EVENTS_2026]


def _make_battle_figure(gaps_5: list[float], probs: dict[str, float], title_suffix: str = ""):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=110)
    fig.patch.set_facecolor("#FFFFFF")

    # Lewy panel: trajektoria straty (5 ostatnich okrążeń)
    steps = ["t-4", "t-3", "t-2", "t-1", "t (teraz)"]
    x = np.arange(5)
    ax1.axhspan(0.0, 1.0, color="#FFE5E5", alpha=0.65, label="Strefa ataku (<= 1.0 s)")
    ax1.plot(x, gaps_5, marker="o", linewidth=2.6, markersize=7, color="#E10600")
    for xi, yi in zip(x, gaps_5):
        ax1.annotate(f"{yi:.2f}s", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(steps)
    ax1.set_ylabel("Strata czasowa gap_to_front [s]")
    ax1.set_ylim(0.0, max(2.2, max(gaps_5) + 0.35))
    ax1.set_title(f"Dynamika zbliżania (wejście dla GRU){title_suffix}", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Prawy panel: porównanie skalibrowanych prawdopodobieństw wszystkich 5 modeli
    labels = [disp for _, disp, _ in MODEL_DISPLAY][::-1]
    vals = [100.0 * probs[key] for key, _, _ in MODEL_DISPLAY][::-1]
    colors = [col for _, _, col in MODEL_DISPLAY][::-1]
    thrs = [100.0 * PREDICTOR.thresholds[key] for key, _, _ in MODEL_DISPLAY][::-1]

    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, vals, color=colors, height=0.58, alpha=0.92)
    for yp, thr in zip(y_pos, thrs):
        ax2.plot([thr, thr], [yp - 0.34, yp + 0.34], color="#222222", linestyle="--", linewidth=1.6)
    for bar, v in zip(bars, vals):
        ax2.text(min(v + 1.8, 92.0), bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9.5, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.set_xlim(0, 105)
    ax2.set_xlabel("Skalibrowana szansa wyprzedzenia w [t+1..t+3] [%]")
    ax2.set_title("Porównanie modeli (kreska = próg decyzyjny)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    return fig


def _format_verdict(probs: dict[str, float], extra_line: str = "") -> str:
    p_hyb = probs["hybrid"]
    thr_hyb = PREDICTOR.thresholds["hybrid"]
    verdict = "WYPRZEDZENIE (w ciągu 3 okrążeń)" if p_hyb >= thr_hyb else "OBRONA POZYCJI"
    badge = "[ATAK]" if p_hyb >= thr_hyb else "[OBRONA]"

    rows = []
    for key, disp, _ in MODEL_DISPLAY:
        pk = probs[key]
        tk = PREDICTOR.thresholds[key]
        dec = "Wyprzedzenie" if pk >= tk else "Obrona"
        rows.append(f"| **{disp}** | **{100 * pk:.1f}%** | `{100 * tk:.1f}%` | {dec} |")
    table = "\n".join(rows)

    return (
        f"### {badge} Werdykt Hybrydy GRU + MLP: **{verdict}** — `{100 * p_hyb:.1f}%`\n"
        f"{extra_line}\n\n"
        f"| Model (3-seed Ensemble + Platt) | Szansa `[t+1..t+3]` | Próg | Decyzja |\n"
        f"| :--- | :---: | :---: | :---: |\n"
        f"{table}"
    )


# ------------------------------------------------------------------
# Zakładka 1: Symulator LIVE (Własny pojedynek)
# ------------------------------------------------------------------
def run_live_simulator(
    circuit_name: str,
    gap_m4: float,
    gap_m3: float,
    gap_m2: float,
    gap_m1: float,
    gap_0: float,
    tyre_life_diff: float,
    compound_softness_diff: int,
    constructor_form_diff: float,
    driver_form_diff: float,
    quali_pace_diff: float,
    gap_ahead: float,
    position_att: int,
    laps_remaining_pct: float,
    rainfall: bool,
):
    c = CIRCUITS_BY_NAME[circuit_name]
    gaps = [float(gap_m4), float(gap_m3), float(gap_m2), float(gap_m1), float(gap_0)]

    # Konsekwentne wyliczenie dynamiki 1-okrążeniowej i 3-okrążeniowej z 5 punktów gap
    closing_1 = gaps[3] - gaps[4]               # >0 oznacza odrabianie straty
    closing_3 = (gaps[1] - gaps[4]) / 3.0
    lap_diffs = [gaps[0] - gaps[1]] + [gaps[i - 1] - gaps[i] for i in range(1, 5)]
    lap_diff_now = lap_diffs[-1]

    tyre_life_att = max(1.0, 15.0 - 0.5 * tyre_life_diff)
    tyre_life_def = max(1.0, tyre_life_att + tyre_life_diff)
    in_1s = 1.0 if gap_0 <= 1.0 else 0.0
    def_in_train = 1.0 if gap_ahead <= 1.0 else 0.0
    rain_f = 1.0 if rainfall else 0.0
    track_temp = 24.0 if rainfall else 35.0

    # 1. Wektor tabelaryczny (26 cech)
    tab_map = {
        "gap_to_front": gap_0,
        "gap_ahead": gap_ahead,
        "closing_rate_1lap": closing_1,
        "closing_rate_3laps": closing_3,
        "lap_time_diff": lap_diff_now,
        "sector1_diff": lap_diff_now / 3.0,
        "sector2_diff": lap_diff_now / 3.0,
        "sector3_diff": lap_diff_now / 3.0,
        "tyre_life_att": tyre_life_att,
        "tyre_life_def": tyre_life_def,
        "tyre_life_diff": tyre_life_diff,
        "compound_softness_diff": float(compound_softness_diff),
        "quali_pace_diff": quali_pace_diff,
        "driver_form_diff": driver_form_diff,
        "constructor_form_diff": constructor_form_diff,
        "position_att": float(position_att),
        "laps_remaining_pct": laps_remaining_pct / 100.0,
        "track_temp": track_temp,
        "track_length_km": c["track_length_km"],
        "num_turns": c["num_turns"],
        "turns_per_km": c["turns_per_km"],
        "in_1s_window": in_1s,
        "defender_in_train": def_in_train,
        "is_wet_compound": rain_f,
        "rainfall": rain_f,
        "is_street_circuit": float(c["is_street_circuit"]),
    }
    raw_tab = np.array([[tab_map[f] for f in PREDICTOR.tab_features]], dtype=np.float64)

    # 2. Wektor statyczny (14 cech)
    raw_static = np.array([[tab_map[f] for f in PREDICTOR.static_features]], dtype=np.float64)

    # 3. Sekwencja 5 okrążeń (1, 5, 12)
    raw_seq = np.zeros((1, 5, len(PREDICTOR.seq_features)), dtype=np.float64)
    for t in range(5):
        ld = lap_diffs[t]
        seq_map = {
            "seq_gap_to_front": gaps[t],
            "seq_delta_gap": SEQ_DGAP_SIGN * ld,
            "seq_lap_time_diff": ld,
            "seq_sector1_diff": ld / 3.0,
            "seq_sector2_diff": ld / 3.0,
            "seq_sector3_diff": ld / 3.0,
            "seq_gap_ahead": gap_ahead,
            "seq_tyre_life_diff": tyre_life_diff,
            "seq_compound_softness_diff": float(compound_softness_diff),
            "seq_in_1s_window": 1.0 if gaps[t] <= 1.0 else 0.0,
            "seq_is_neutralized": 0.0,
            "seq_had_pit": 0.0,
        }
        raw_seq[0, t, :] = [seq_map[f] for f in PREDICTOR.seq_features]

    probs = {}
    for key, _, _ in MODEL_DISPLAY:
        out = PREDICTOR.predict_from_raw(raw_tab, raw_seq=raw_seq, raw_static=raw_static, model=key)
        probs[key] = float(out["prob"][0])

    extra = (
        f"*Tor: **{circuit_name}** (`{c['track_length_km']:.2f} km`, {'uliczny' if c['is_street_circuit'] else 'klasyczny'}) | "
        f"Ostatnie okr.: `gap={gap_0:.2f}s`, odrabianie `{closing_1:+.2f}s/okr.`, Δopon `{tyre_life_diff:+.0f} okr.`, "
        f"Δkonstruktora `{constructor_form_diff:+.0f} pkt`*"
    )
    return _format_verdict(probs, extra), _make_battle_figure(gaps, probs)


# Gotowe presety pod prezentację / szybką zabawę
def preset_monza_attack():
    return ("Autodromo Nazionale Monza", 1.85, 1.50, 1.18, 0.86, 0.52, 12.0, 1, 18.0, 6.0, 0.35, 3.8, 5, 40.0, False)


def preset_monaco_train():
    name = "Circuit de Monaco" if "Circuit de Monaco" in CIRCUITS_BY_NAME else CIRCUIT_NAMES[0]
    return (name, 0.82, 0.85, 0.80, 0.84, 0.81, 1.0, 0, -2.0, 0.0, -0.05, 0.7, 8, 55.0, False)


def preset_madring_2026():
    name = next((n for n in CIRCUIT_NAMES if "Madring" in n or "Madrid" in n), CIRCUIT_NAMES[0])
    return (name, 1.65, 1.48, 1.25, 0.96, 0.68, 4.0, 0, 28.0, 10.0, 0.55, 2.5, 4, 30.0, False)


# ------------------------------------------------------------------
# Zakładka 2: Prawdziwe pojedynki 2026 (Test OOD)
# ------------------------------------------------------------------
def _duels_for_event(event_label: str) -> list[tuple[str, int]]:
    round_num = int(event_label.split("—")[0].replace("R", "").strip())
    items = []
    for s in SAMPLES:
        if s["round_number"] == round_num:
            lbl = (
                f"Okr. {s['lap_number']:02d} (P{s['position_att']}): "
                f"{s['attacker']} goni {s['defender']} | gap={s['gap_to_front']:.2f}s, Δopon={s['tyre_life_diff']:+.0f}"
            )
            items.append((lbl, s["idx"]))
    return items


def on_event_change(event_label: str):
    choices = _duels_for_event(event_label)
    first_val = choices[0][1] if choices else None
    return gr.Dropdown(choices=choices, value=first_val)


def evaluate_real_duel(sample_idx: int):
    if sample_idx is None:
        return "Wybierz pojedynek z listy.", None
    idx = int(sample_idx)
    s = SAMPLES[idx]

    x_tab = OOD_NPZ["X_tab"][idx : idx + 1]
    x_pca = OOD_NPZ["X_tab_pca"][idx : idx + 1]
    x_seq = OOD_NPZ["X_seq"][idx : idx + 1]
    x_stat = OOD_NPZ["X_static"][idx : idx + 1]

    probs = {}
    for key, _, _ in MODEL_DISPLAY:
        out = PREDICTOR.predict_proba(
            model=key, x_tab=x_tab, x_tab_pca=x_pca, x_seq=x_seq, x_static=x_stat
        )
        probs[key] = float(out["prob"][0])

    hyb_pred = int(probs["hybrid"] >= PREDICTOR.thresholds["hybrid"])
    truth = int(s["target"])
    truth_txt = "WYPRZEDZENIE" if truth == 1 else "OBRONA"
    hit_txt = "TRAFIONA PREDYKCJA HYBRYDY" if hyb_pred == truth else "POMYŁKA HYBRYDY"

    extra = (
        f"#### Prawda z toru (2026 OOD): **`{truth_txt}`** — **{hit_txt}**\n"
        f"*{s['event_name']} (R{s['round_number']}, okr. {s['lap_number']}): **{s['attacker']}** (P{s['position_att']}) "
        f"vs **{s['defender']}** | `gap={s['gap_to_front']:.2f}s`, `gap_ahead={s['gap_ahead']:.2f}s`, "
        f"`closing_1lap={s['closing_rate_1lap']:+.2f}s`, `Δopon={s['tyre_life_diff']:+.0f} okr.`, "
        f"`Δkonstruktora={s['constructor_form_diff']:+.1f} pkt`*"
    )
    fig = _make_battle_figure(
        s["gap_history"],
        probs,
        title_suffix=f" — {s['attacker']} vs {s['defender']}",
    )
    return _format_verdict(probs, extra), fig


# ------------------------------------------------------------------
# Interfejs Gradio
# ------------------------------------------------------------------
with gr.Blocks(title="F1 Overtake Predictor — Interactive Demo") as demo:
    gr.Markdown(
        "#F1 Overtake Predictor — Interaktywne Demo (PyTorch)\n"
        "Przewidywanie czystych wyprzedzeń na torze w oknie najbliższych **3 okrążeń (`[t+1, t+3]`)** "
        "za pomocą skalibrowanej **Hybrydy `GRU + MLP` (50/50)** oraz wszystkich 4 architektur wytrenowanych od zera. "
        f"Wagi: [`{HF_REPO_ID}`](https://huggingface.co/{HF_REPO_ID})."
    )

    with gr.Tabs():
        # --- ZAKŁADKA 1 ---
        with gr.Tab("Symulator LIVE (Własny pojedynek)"):
            gr.Markdown(
                "Ustaw 5-okrążeniową historię zbliżania się bolidów oraz kontekst wyścigu — zobacz, jak **5-okrążeniowe `GRU`** "
                "reaguje na dynamikę ataku w porównaniu z **1-okrążeniowymi `MLP` i `ResNet`**."
            )
            with gr.Row():
                btn_p1 = gr.Button("Preset: Atak na świeżych oponach (Monza)")
                btn_p2 = gr.Button("Preset: Pociąg w Monako (Obrona)")
                btn_p3 = gr.Button("Preset: Mocny bolid na Madring 2026")

            with gr.Row():
                with gr.Column(scale=1):
                    in_circuit = gr.Dropdown(choices=CIRCUIT_NAMES, value=DEFAULT_CIRCUIT, label="Tor FIA (26 obiektów, w tym 2026)")
                    gr.Markdown("**Historia straty czasowej `gap_to_front` [s] (wejście sekwencji dla `GRU`):**")
                    with gr.Row():
                        in_g4 = gr.Slider(0.1, 3.5, value=1.80, step=0.05, label="t-4")
                        in_g3 = gr.Slider(0.1, 3.5, value=1.50, step=0.05, label="t-3")
                        in_g2 = gr.Slider(0.1, 3.5, value=1.20, step=0.05, label="t-2")
                        in_g1 = gr.Slider(0.1, 3.5, value=0.90, step=0.05, label="t-1")
                        in_g0 = gr.Slider(0.1, 2.0, value=0.60, step=0.05, label="t (teraz)")

                    gr.Markdown("**Opony, forma i kontekst taktyczny (+ = przewaga atakującego):**")
                    with gr.Row():
                        in_tyre = gr.Slider(-20, 25, value=8.0, step=1.0, label="Δ wieku opon (świeższe u atakującego)")
                        in_comp = gr.Slider(-2, 2, value=1, step=1, label="Δ miękkości mieszanki (+1 = miększa)")
                    with gr.Row():
                        in_cform = gr.Slider(-45, 45, value=12.0, step=1.0, label="Δ formy konstruktora (pkt / 3 GP)")
                        in_dform = gr.Slider(-30, 30, value=4.0, step=1.0, label="Δ formy kierowcy (pkt / 3 GP)")
                    with gr.Row():
                        in_quali = gr.Slider(-1.5, 1.5, value=0.25, step=0.05, label="Δ tempa kwalifikacyjnego [% do pole]")
                        in_gahead = gr.Slider(0.3, 8.0, value=3.2, step=0.1, label="Odstęp przed broniącym (<=1s = pociąg)")
                    with gr.Row():
                        in_pos = gr.Slider(2, 20, value=6, step=1, label="Pozycja atakującego")
                        in_laps_rem = gr.Slider(5, 90, value=45, step=5, label="Pozostały dystans wyścigu [%]")
                        in_rain = gr.Checkbox(value=False, label="Deszcz / mokry tor")

                    btn_run = gr.Button("Oblicz prawdopodobieństwo wyprzedzenia", variant="primary")

                with gr.Column(scale=1):
                    out_md = gr.Markdown()
                    out_plot = gr.Plot(show_label=False)


            sim_inputs = [
                in_circuit, in_g4, in_g3, in_g2, in_g1, in_g0,
                in_tyre, in_comp, in_cform, in_dform, in_quali,
                in_gahead, in_pos, in_laps_rem, in_rain,
            ]
            btn_run.click(run_live_simulator, inputs=sim_inputs, outputs=[out_md, out_plot])
            btn_p1.click(preset_monza_attack, outputs=sim_inputs).then(run_live_simulator, inputs=sim_inputs, outputs=[out_md, out_plot])
            btn_p2.click(preset_monaco_train, outputs=sim_inputs).then(run_live_simulator, inputs=sim_inputs, outputs=[out_md, out_plot])
            btn_p3.click(preset_madring_2026, outputs=sim_inputs).then(run_live_simulator, inputs=sim_inputs, outputs=[out_md, out_plot])
            demo.load(run_live_simulator, inputs=sim_inputs, outputs=[out_md, out_plot])

        # --- ZAKŁADKA 2 ---
        with gr.Tab("Prawdziwe pojedynki 2026 (Test OOD)"):
            gr.Markdown(
                "Autentyczne walki z nietkniętego zbioru testowego **2026 OOD (`R12–R23`, era Active Aero & Boost)** — "
                "sprawdź przewidywania wszystkich modeli na tle prawdziwego wyniku z toru."
            )
            init_event = EVENT_LABELS[0]
            init_duels = _duels_for_event(init_event)
            init_idx = init_duels[0][1] if init_duels else None

            with gr.Row():
                dd_event = gr.Dropdown(choices=EVENT_LABELS, value=init_event, label="Grand Prix 2026 (Test OOD)")
                dd_duel = gr.Dropdown(choices=init_duels, value=init_idx, label="Pojedynek z wyścigu")

            out_ood_md = gr.Markdown()
            out_ood_plot = gr.Plot(show_label=False)

            dd_event.change(on_event_change, inputs=dd_event, outputs=dd_duel).then(
                evaluate_real_duel, inputs=dd_duel, outputs=[out_ood_md, out_ood_plot]
            )
            dd_duel.change(evaluate_real_duel, inputs=dd_duel, outputs=[out_ood_md, out_ood_plot])
            demo.load(evaluate_real_duel, inputs=dd_duel, outputs=[out_ood_md, out_ood_plot])


if __name__ == "__main__":
    demo.launch()