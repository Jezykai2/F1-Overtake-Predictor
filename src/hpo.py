import argparse
import copy
from datetime import datetime
import logging
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import load_config
from src.train import (
    get_device,
    plot_training_curves,
    summarize_val_results,
    train_single_run,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

MLP_ARCH_MAP = {
    "64_32": [64, 32],
    "96_48": [96, 48],
    "128_64": [128, 64],
    "128_64_32": [128, 64, 32],
    "192_96": [192, 96],
    "256_128_64": [256, 128, 64],
}


def build_trial_config(base_cfg: dict, model_name: str, trial: optuna.Trial) -> dict:
    """Tworzy kopię konfiguracji YAML z rozszerzoną przestrzenią hiperparametrów (HPO v2)."""
    cfg = copy.deepcopy(base_cfg)

    # Wspólne parametry treningu, regularyzacji i harmonogramu LR
    cfg["training"]["learning_rate"] = float(trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True))
    cfg["training"]["weight_decay"] = float(trial.suggest_float("weight_decay", 1e-5, 5e-2, log=True))
    cfg["training"]["batch_size"] = int(trial.suggest_categorical("batch_size", [64, 128, 256]))
    cfg["training"]["scheduler_type"] = str(trial.suggest_categorical("scheduler_type", ["plateau", "cosine"]))
    cfg["training"]["pos_weight_power"] = float(trial.suggest_categorical("pos_weight_power", [0.5, 0.75, 1.0]))

    # Parametry specyficzne dla danej architektury
    if model_name == "mlp":
        arch_key = trial.suggest_categorical("mlp_arch", list(MLP_ARCH_MAP.keys()))
        cfg["models"]["mlp"]["hidden_dims"] = MLP_ARCH_MAP[arch_key]
        cfg["models"]["mlp"]["dropout"] = float(trial.suggest_float("dropout", 0.05, 0.50, step=0.05))

    elif model_name in ("resnet", "resnet_pca"):
        cfg["models"]["tabular_resnet"]["hidden_dim"] = int(
            trial.suggest_categorical("resnet_hidden_dim", [32, 48, 64, 96, 128, 160])
        )
        cfg["models"]["tabular_resnet"]["num_blocks"] = int(trial.suggest_int("resnet_num_blocks", 1, 4))
        cfg["models"]["tabular_resnet"]["dropout"] = float(trial.suggest_float("dropout", 0.10, 0.55, step=0.05))

    elif model_name == "gru":
        cfg["models"]["battle_gru"]["hidden_dim"] = int(
            trial.suggest_categorical("gru_hidden_dim", [48, 64, 96, 128, 160])
        )
        cfg["models"]["battle_gru"]["num_layers"] = int(trial.suggest_int("gru_num_layers", 1, 2))
        cfg["models"]["battle_gru"]["static_hidden_dim"] = int(
            trial.suggest_categorical("static_hidden_dim", [16, 32, 64, 96])
        )
        cfg["models"]["battle_gru"]["head_hidden_dim"] = int(
            trial.suggest_categorical("head_hidden_dim", [16, 32, 64, 96])
        )
        cfg["models"]["battle_gru"]["dropout"] = float(trial.suggest_float("dropout", 0.05, 0.50, step=0.05))
        cfg["models"]["battle_gru"]["bidirectional"] = False

    else:
        raise ValueError(f"Nieznany model: {model_name}")

    return cfg


def baseline_params_for_enqueue(base_cfg: dict, model_name: str) -> dict:
    """Buduje zestaw parametrów Trial 0 odpowiadający dokładnie bazowemu config.yaml."""
    params = {
        "learning_rate": float(base_cfg["training"]["learning_rate"]),
        "weight_decay": float(base_cfg["training"]["weight_decay"]),
        "batch_size": int(base_cfg["training"]["batch_size"]),
        "scheduler_type": "plateau",
        "pos_weight_power": 1.0,
    }

    if model_name == "mlp":
        dims = list(base_cfg["models"]["mlp"]["hidden_dims"])
        arch_key = next((k for k, v in MLP_ARCH_MAP.items() if v == dims), "64_32")
        params["mlp_arch"] = arch_key
        params["dropout"] = float(base_cfg["models"]["mlp"]["dropout"])

    elif model_name in ("resnet", "resnet_pca"):
        c = base_cfg["models"]["tabular_resnet"]
        params["resnet_hidden_dim"] = int(c["hidden_dim"])
        params["resnet_num_blocks"] = int(c["num_blocks"])
        params["dropout"] = float(c["dropout"])

    elif model_name == "gru":
        c = base_cfg["models"]["battle_gru"]
        params["gru_hidden_dim"] = int(c["hidden_dim"])
        params["gru_num_layers"] = int(c["num_layers"])
        params["static_hidden_dim"] = int(c["static_hidden_dim"])
        params["head_hidden_dim"] = int(c["head_hidden_dim"])
        params["dropout"] = float(c["dropout"])

    return params


def materialize_best_config(base_cfg: dict, model_name: str, best_params: dict) -> dict:
    """Tworzy finalny słownik YAML na podstawie zwycięskich parametrów Optuny."""
    cfg = copy.deepcopy(base_cfg)
    cfg["training"]["learning_rate"] = float(best_params["learning_rate"])
    cfg["training"]["weight_decay"] = float(best_params["weight_decay"])
    cfg["training"]["batch_size"] = int(best_params["batch_size"])
    cfg["training"]["scheduler_type"] = str(best_params["scheduler_type"])
    cfg["training"]["pos_weight_power"] = float(best_params["pos_weight_power"])

    if model_name == "mlp":
        cfg["models"]["mlp"]["hidden_dims"] = MLP_ARCH_MAP[best_params["mlp_arch"]]
        cfg["models"]["mlp"]["dropout"] = float(best_params["dropout"])
    elif model_name in ("resnet", "resnet_pca"):
        cfg["models"]["tabular_resnet"]["hidden_dim"] = int(best_params["resnet_hidden_dim"])
        cfg["models"]["tabular_resnet"]["num_blocks"] = int(best_params["resnet_num_blocks"])
        cfg["models"]["tabular_resnet"]["dropout"] = float(best_params["dropout"])
    elif model_name == "gru":
        cfg["models"]["battle_gru"]["hidden_dim"] = int(best_params["gru_hidden_dim"])
        cfg["models"]["battle_gru"]["num_layers"] = int(best_params["gru_num_layers"])
        cfg["models"]["battle_gru"]["static_hidden_dim"] = int(best_params["static_hidden_dim"])
        cfg["models"]["battle_gru"]["head_hidden_dim"] = int(best_params["head_hidden_dim"])
        cfg["models"]["battle_gru"]["dropout"] = float(best_params["dropout"])
        cfg["models"]["battle_gru"]["bidirectional"] = False

    return cfg


def run_hpo_for_model(
    model_name: str,
    base_cfg: dict,
    mode: str,
    target_trials: int,
    metric: str,
    multi_seeds: list[int],
    sampler_seed: int,
    storage_url: str,
) -> tuple[optuna.Study, dict]:
    """
    Przeprowadza pancerne strojenie TPE (Optuna) ze wznawialną bazą SQLite.
    Każda próba jest oceniana jako ŚREDNIA ze wszystkich multi_seeds wyłącznie na 'val'.
    """
    sampler = optuna.samplers.TPESampler(seed=sampler_seed, multivariate=True)
    study = optuna.create_study(
        study_name=f"hpo_v2_{model_name}",
        storage=storage_url,
        direction="maximize",
        sampler=sampler,
        load_if_exists=True,
    )

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(study.trials) == 0:
        study.enqueue_trial(baseline_params_for_enqueue(base_cfg, model_name))

    remaining = max(0, target_trials - len(completed))
    best_so_far = float(study.best_value) if completed else -1.0

    logger.info(
        f"\n--- HPO v2: {model_name} | ukończone w DB: {len(completed)}/{target_trials} "
        f"| do wykonania: {remaining} | cel: średnia val {metric} z seedów {multi_seeds} ---"
    )

    if remaining == 0:
        bt = study.best_trial
        logger.info(
            f"[{model_name:10s}] Cel prób już osiągnięty w bazie SQLite. "
            f"Najlepszy wynik: {bt.value:.4f} (Trial #{bt.number + 1})"
        )
        return study, materialize_best_config(base_cfg, model_name, bt.params)

    t_model_start = time.time()

    def objective(trial: optuna.Trial) -> float:
        nonlocal best_so_far
        t0 = time.time()
        trial_cfg = build_trial_config(base_cfg, model_name, trial)

        scores = []
        roc_aucs = []
        f1s = []
        best_epochs = []
        n_params = 0

        for s in multi_seeds:
            res = train_single_run(
                model_name=model_name,
                cfg=trial_cfg,
                seed=s,
                mode=mode,
                save_artifacts=False,
                verbose=False,
            )
            scores.append(float(res["val_metrics"][metric]))
            roc_aucs.append(float(res["val_metrics"]["roc_auc"]))
            f1s.append(float(res["val_metrics"]["f1"]))
            best_epochs.append(int(res["best_epoch"]))
            n_params = int(res["n_params"])

        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
        mean_roc = float(np.mean(roc_aucs))
        mean_f1 = float(np.mean(f1s))
        std_f1 = float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0
        mean_ep = float(np.mean(best_epochs))
        elapsed = time.time() - t0

        trial.set_user_attr("val_metric_std", std_score)
        trial.set_user_attr("val_roc_auc", mean_roc)
        trial.set_user_attr("val_f1", mean_f1)
        trial.set_user_attr("val_f1_std", std_f1)
        trial.set_user_attr("best_epoch_mean", mean_ep)
        trial.set_user_attr("n_params", n_params)

        is_record = mean_score > best_so_far
        if is_record:
            best_so_far = mean_score
        marker = " <<< NOWY REKORD!" if is_record else ""

        logger.info(
            f"  [{model_name:10s}] Trial {trial.number + 1:3d}/{target_trials} ({elapsed:4.1f}s) | "
            f"val {metric}={mean_score:.4f} ± {std_score:.4f} | ROC={mean_roc:.4f} | "
            f"F1={mean_f1:.4f} | ep={mean_ep:4.1f} | params={n_params:7,d}{marker}"
        )
        return mean_score

    study.optimize(objective, n_trials=remaining, show_progress_bar=False)
    elapsed_total = time.time() - t_model_start

    bt = study.best_trial
    logger.info(
        f"KONIEC HPO v2 [{model_name:10s}] ({elapsed_total / 60:.1f} min) | "
        f"NAJLEPSZY val {metric}={bt.value:.4f} ± {bt.user_attrs['val_metric_std']:.4f} "
        f"(Trial #{bt.number + 1}, śr. ep={bt.user_attrs['best_epoch_mean']:.1f}) | "
        f"parametry: {bt.params}"
    )

    best_cfg = materialize_best_config(base_cfg, model_name, bt.params)
    return study, best_cfg


def main():
    parser = argparse.ArgumentParser(
        description="Etap 3 (v2): pancerne HPO multi-seed (Optuna TPE + SQLite) wyłącznie na 'val'."
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["mlp", "resnet", "resnet_pca", "gru"],
        choices=["mlp", "resnet", "resnet_pca", "gru"],
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=60,
        help="Docelowa liczba ukończonych prób na model w bazie SQLite (domyślnie: 60)",
    )
    parser.add_argument(
        "--db-name",
        default="hpo_v2_study.db",
        help="Nazwa pliku bazy SQLite w results/metrics/",
    )
    parser.add_argument(
        "--retrain-best",
        action="store_true",
        help="Po HPO zapisz finalne checkpointy (tag='hpo'), tabele i wykresy dla zwycięskich modeli",
    )
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    metric = str(base_cfg["hpo"]["metric"])
    sampler_seed = int(base_cfg["project"]["seed"])
    multi_seeds = [int(s) for s in base_cfg["project"]["multi_seeds"]]

    results_dir = Path(base_cfg["paths"]["results_dir"])
    metrics_dir = results_dir / "metrics"
    hpo_cfg_dir = metrics_dir / "hpo_configs"
    hpo_cfg_dir.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    db_path = (metrics_dir / args.db_name).resolve()
    storage_url = f"sqlite:///{db_path.as_posix()}"

    logger.info("=" * 86)
    logger.info(
        f"START PANCERNEGO HPO v2 | urządzenie: {get_device()} | modele: {args.models} | "
        f"docelowo {args.n_trials} prób/model | seedy w próbie: {multi_seeds}"
    )
    logger.info(f"Baza SQLite (wznawialna): {db_path}")
    logger.info("=" * 86)

    hpo_summary_rows = []
    best_configs: dict[str, dict] = {}

    for model_name in args.models:
        study, best_cfg = run_hpo_for_model(
            model_name=model_name,
            base_cfg=base_cfg,
            mode=args.mode,
            target_trials=args.n_trials,
            metric=metric,
            multi_seeds=multi_seeds,
            sampler_seed=sampler_seed,
            storage_url=storage_url,
        )
        best_configs[model_name] = best_cfg

        best_yaml_path = hpo_cfg_dir / f"best_{model_name}.yaml"
        with open(best_yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(best_cfg, f, sort_keys=False, allow_unicode=True)

        study.trials_dataframe().to_csv(metrics_dir / f"hpo_v2_trials_{model_name}_{run_ts}.csv", index=False)

        bt = study.best_trial
        hpo_summary_rows.append({
            "model": model_name,
            "best_trial": bt.number + 1,
            f"val_{metric}": f"{bt.value:.4f} ± {bt.user_attrs['val_metric_std']:.4f}",
            "val_roc_auc": round(float(bt.user_attrs["val_roc_auc"]), 4),
            "val_f1": f"{bt.user_attrs['val_f1']:.4f} ± {bt.user_attrs['val_f1_std']:.4f}",
            "mean_ep": round(float(bt.user_attrs["best_epoch_mean"]), 1),
            "params": int(bt.user_attrs["n_params"]),
            "sched": bt.params["scheduler_type"],
            "pw_pow": bt.params["pos_weight_power"],
            "lr": round(float(bt.params["learning_rate"]), 6),
            "wd": round(float(bt.params["weight_decay"]), 6),
            "bs": int(bt.params["batch_size"]),
            "drop": float(bt.params["dropout"]),
            "_sort": float(bt.value),
        })

    df_hpo = (
        pd.DataFrame(hpo_summary_rows)
        .sort_values("_sort", ascending=False)
        .drop(columns=["_sort"])
        .reset_index(drop=True)
    )
    df_hpo.to_csv(metrics_dir / f"hpo_v2_summary_{run_ts}.csv", index=False)

    print("\n" + "=" * 116)
    print(f"PODSUMOWANIE PANCERNEGO HPO v2 (3 SEEDY W KAŻDEJ PRÓBIE, TYLKO VAL) — YAML-e w {hpo_cfg_dir}")
    print("=" * 116)
    print(df_hpo.to_string(index=False))
    print("=" * 116 + "\n")

    if args.retrain_best:
        logger.info("=" * 86)
        logger.info(f"ZAPIS FINALNYCH CHECKPOINTÓW HPO v2 | seedy: {multi_seeds} | tag='hpo'")
        logger.info("=" * 86)

        all_hpo_runs = []
        for model_name in args.models:
            for seed in multi_seeds:
                run_info = train_single_run(
                    model_name=model_name,
                    cfg=best_configs[model_name],
                    seed=seed,
                    mode=args.mode,
                    save_artifacts=True,
                    tag="hpo",
                    verbose=True,
                )
                all_hpo_runs.append(run_info)

        report_tag = f"hpo_v2_{run_ts}"
        df_val_hpo = summarize_val_results(all_hpo_runs, metrics_dir, tag=report_tag)
        plot_training_curves(all_hpo_runs, results_dir / "figures" / f"train_val_curves_{report_tag}.png")

        print("\n" + "=" * 96)
        print("FINALNA TABELA WALIDACJI PO HPO v2 (VAL: 2025 R4 -> R13, 3 SEEDY) — POSORTOWANE WG PR-AUC")
        print("=" * 96)
        print(df_val_hpo.to_string(index=False))
        print("=" * 96 + "\n")


if __name__ == "__main__":
    main()