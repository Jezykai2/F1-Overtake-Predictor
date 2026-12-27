import argparse
import copy
from datetime import datetime
import logging
import sys
import time
from pathlib import Path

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
}


def build_trial_config(base_cfg: dict, model_name: str, trial: optuna.Trial) -> dict:
    """Tworzy kopię konfiguracji YAML z hiperparametrami zaproponowanymi przez Optunę."""
    cfg = copy.deepcopy(base_cfg)

    # Wspólne parametry treningu i regularyzacji
    cfg["training"]["learning_rate"] = float(trial.suggest_float("learning_rate", 1e-4, 2e-3, log=True))
    cfg["training"]["weight_decay"] = float(trial.suggest_float("weight_decay", 1e-5, 2e-2, log=True))
    cfg["training"]["batch_size"] = int(trial.suggest_categorical("batch_size", [128, 256, 512]))

    # Parametry specyficzne dla danej architektury
    if model_name == "mlp":
        arch_key = trial.suggest_categorical("mlp_arch", list(MLP_ARCH_MAP.keys()))
        cfg["models"]["mlp"]["hidden_dims"] = MLP_ARCH_MAP[arch_key]
        cfg["models"]["mlp"]["dropout"] = float(trial.suggest_float("dropout", 0.10, 0.50, step=0.05))

    elif model_name in ("resnet", "resnet_pca"):
        cfg["models"]["tabular_resnet"]["hidden_dim"] = int(
            trial.suggest_categorical("resnet_hidden_dim", [32, 64, 96, 128])
        )
        cfg["models"]["tabular_resnet"]["num_blocks"] = int(trial.suggest_int("resnet_num_blocks", 1, 3))
        cfg["models"]["tabular_resnet"]["dropout"] = float(trial.suggest_float("dropout", 0.15, 0.55, step=0.05))

    elif model_name == "gru":
        cfg["models"]["battle_gru"]["hidden_dim"] = int(
            trial.suggest_categorical("gru_hidden_dim", [32, 64, 96])
        )
        cfg["models"]["battle_gru"]["num_layers"] = int(trial.suggest_int("gru_num_layers", 1, 2))
        cfg["models"]["battle_gru"]["static_hidden_dim"] = int(
            trial.suggest_categorical("static_hidden_dim", [16, 32, 64])
        )
        cfg["models"]["battle_gru"]["head_hidden_dim"] = int(
            trial.suggest_categorical("head_hidden_dim", [32, 64, 96])
        )
        cfg["models"]["battle_gru"]["dropout"] = float(trial.suggest_float("dropout", 0.15, 0.50, step=0.05))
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
    n_trials: int,
    metric: str,
    seed: int,
) -> tuple[optuna.Study, dict]:
    """Przeprowadza pełne strojenie TPE (Optuna) dla jednej architektury wyłącznie na zbiorze 'val'."""
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler, study_name=f"hpo_{model_name}")
    study.enqueue_trial(baseline_params_for_enqueue(base_cfg, model_name))

    best_so_far = -1.0
    t0 = time.time()

    def objective(trial: optuna.Trial) -> float:
        nonlocal best_so_far
        trial_cfg = build_trial_config(base_cfg, model_name, trial)
        res = train_single_run(
            model_name=model_name,
            cfg=trial_cfg,
            seed=seed,
            mode=mode,
            save_artifacts=False,
            verbose=False,
        )
        score = float(res["val_metrics"][metric])
        trial.set_user_attr("best_epoch", res["best_epoch"])
        trial.set_user_attr("val_roc_auc", res["val_metrics"]["roc_auc"])
        trial.set_user_attr("val_f1", res["val_metrics"]["f1"])
        trial.set_user_attr("val_loss", res["val_metrics"]["loss"])
        trial.set_user_attr("n_params", res["n_params"])

        if score > best_so_far:
            best_so_far = score
            logger.info(
                f"  [{model_name:10s}] Trial {trial.number + 1:2d}/{n_trials} -> NOWY REKORD "
                f"val {metric}={score:.4f} | ROC-AUC={res['val_metrics']['roc_auc']:.4f} | "
                f"F1={res['val_metrics']['f1']:.4f} | ep={res['best_epoch']:2d} | params={res['n_params']:,d}"
            )
        return score

    logger.info(f"\n--- START HPO: {model_name} ({n_trials} prób, cel: val {metric}, seed={seed}) ---")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    elapsed = time.time() - t0

    best_trial = study.best_trial
    logger.info(
        f"KONIEC HPO [{model_name:10s}] ({elapsed:.1f}s) | najlepszy val {metric}={best_trial.value:.4f} "
        f"(Trial #{best_trial.number + 1}, ep={best_trial.user_attrs['best_epoch']}) | "
        f"parametry: {best_trial.params}"
    )

    best_cfg = materialize_best_config(base_cfg, model_name, best_trial.params)
    return study, best_cfg


def main():
    parser = argparse.ArgumentParser(description="Etap 3: strojenie hiperparametrów (Optuna wyłącznie na 'val').")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["mlp", "resnet", "resnet_pca", "gru"],
        choices=["mlp", "resnet", "resnet_pca", "gru"],
    )
    parser.add_argument("--n-trials", type=int, default=None, help="Nadpisz liczbę prób (domyślnie z config.yaml)")
    parser.add_argument(
        "--retrain-best",
        action="store_true",
        help="Po HPO od razu dotrenuj zwycięskie konfiguracje na wszystkich multi_seeds (tag='hpo')",
    )
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    n_trials = int(args.n_trials) if args.n_trials is not None else int(base_cfg["hpo"]["n_trials"])
    metric = str(base_cfg["hpo"]["metric"])
    hpo_seed = int(base_cfg["project"]["seed"])
    multi_seeds = [int(s) for s in base_cfg["project"]["multi_seeds"]]

    results_dir = Path(base_cfg["paths"]["results_dir"])
    metrics_dir = results_dir / "metrics"
    hpo_cfg_dir = metrics_dir / "hpo_configs"
    hpo_cfg_dir.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    logger.info("=" * 78)
    logger.info(
        f"START HPO (OPTUNA TPE) | urządzenie: {get_device()} | "
        f"modele: {args.models} | n_trials={n_trials} | metryka: val {metric}"
    )
    logger.info("=" * 78)

    hpo_summary_rows = []
    best_configs: dict[str, dict] = {}

    for model_name in args.models:
        study, best_cfg = run_hpo_for_model(
            model_name=model_name,
            base_cfg=base_cfg,
            mode=args.mode,
            n_trials=n_trials,
            metric=metric,
            seed=hpo_seed,
        )
        best_configs[model_name] = best_cfg

        # Zapis pełnego zwycięskiego YAML-a dla danej architektury
        best_yaml_path = hpo_cfg_dir / f"best_{model_name}.yaml"
        with open(best_yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(best_cfg, f, sort_keys=False, allow_unicode=True)

        # Zapis historii wszystkich prób Optuny do CSV
        trials_df = study.trials_dataframe()
        trials_df.to_csv(metrics_dir / f"hpo_trials_{model_name}_{run_ts}.csv", index=False)

        bt = study.best_trial
        hpo_summary_rows.append({
            "model": model_name,
            "best_trial": bt.number + 1,
            f"val_{metric}": round(float(bt.value), 4),
            "val_roc_auc": round(float(bt.user_attrs["val_roc_auc"]), 4),
            "val_f1": round(float(bt.user_attrs["val_f1"]), 4),
            "best_epoch": int(bt.user_attrs["best_epoch"]),
            "params": int(bt.user_attrs["n_params"]),
            "lr": round(float(bt.params["learning_rate"]), 6),
            "wd": round(float(bt.params["weight_decay"]), 6),
            "bs": int(bt.params["batch_size"]),
            "dropout": float(bt.params["dropout"]),
            "yaml_path": str(best_yaml_path),
        })

    df_hpo = pd.DataFrame(hpo_summary_rows).sort_values(f"val_{metric}", ascending=False).reset_index(drop=True)
    df_hpo.to_csv(metrics_dir / f"hpo_summary_{run_ts}.csv", index=False)

    print("\n" + "=" * 100)
    print(f"PODSUMOWANIE HPO (OPTUNA, seed={hpo_seed}, tylko VAL) — zapisano YAML-e w {hpo_cfg_dir}")
    print("=" * 100)
    print(df_hpo.drop(columns=["yaml_path"]).to_string(index=False))
    print("=" * 100 + "\n")

    if args.retrain_best:
        logger.info("=" * 78)
        logger.info(f"MULTI-SEED RETRAIN ZWYCIĘSKICH KONFIGURACJI HPO | seedy: {multi_seeds} | tag='hpo'")
        logger.info("=" * 78)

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

        report_tag = f"hpo_{run_ts}"
        df_val_hpo = summarize_val_results(all_hpo_runs, metrics_dir, tag=report_tag)
        plot_training_curves(all_hpo_runs, results_dir / "figures" / f"train_val_curves_{report_tag}.png")

        print("\n" + "=" * 92)
        print("PODSUMOWANIE WALIDACJI PO HPO (VAL: 2025 R4 -> R13, 3 SEEDY) — POSORTOWANE WG PR-AUC")
        print("=" * 92)
        print(df_val_hpo.to_string(index=False))
        print("=" * 92 + "\n")


if __name__ == "__main__":
    main()