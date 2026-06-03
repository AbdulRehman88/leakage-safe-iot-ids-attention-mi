import time
from pathlib import Path

import pandas as pd

from src.utils.config import load_config, make_output_dirs
from src.utils.seed import set_seed
from src.data.loader import load_dataset
from src.data.preprocess import make_train_val_test, apply_mi_feature_selection
from src.training.trainer import train_model


def flatten_result_row(
    dataset_name,
    task_mode,
    seed,
    variant,
    hidden_dim,
    mi_k,
    input_dim,
    num_classes,
    result,
    elapsed,
):
    row = {
        "dataset": dataset_name,
        "task_mode": task_mode,
        "seed": seed,
        "variant": variant,
        "hidden_dim": hidden_dim,
        "mi_k": mi_k,
        "input_dim": input_dim,
        "num_classes": num_classes,
        "best_epoch": result["best_epoch"],
        "runtime_sec": elapsed,
    }

    for split_name in ["train_metrics", "val_metrics", "test_metrics"]:
        prefix = split_name.replace("_metrics", "")
        for metric_name, metric_value in result[split_name].items():
            row[f"{prefix}_{metric_name}"] = metric_value

    return row


def save_summary(raw_df: pd.DataFrame, group_cols: list, summary_fp: Path):
    metric_cols = [
        "test_accuracy",
        "test_balanced_accuracy",
        "test_macro_precision",
        "test_macro_recall",
        "test_macro_f1",
        "test_weighted_f1",
        "test_roc_auc",
        "runtime_sec",
        "best_epoch",
    ]

    agg_dict = {col: ["mean", "std"] for col in metric_cols if col in raw_df.columns}

    summary = raw_df.groupby(group_cols, as_index=False).agg(agg_dict)

    summary.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else col
        for col in summary.columns
    ]

    summary.to_csv(summary_fp, index=False)
    return summary


def run_mi_feature_size_ablation(cfg: dict):
    results = []

    datasets = list(cfg["datasets"].keys())
    task_modes = cfg["experiment"]["task_modes"]
    seeds = cfg["project"]["seed_list"]

    mi_values = cfg["ablations"]["mi_feature_sizes"]["values"]

    # Keep this focused: final MI model only
    variants = cfg["ablations"]["mi_feature_sizes"].get(
        "variants",
        ["SHAT_CA_MI"]
    )

    hidden_dim = cfg["model"]["hidden_dim"]

    raw_fp = Path(cfg["paths"]["results_dir"]) / "mi_feature_size_ablation_raw.csv"
    summary_fp = Path(cfg["paths"]["results_dir"]) / "mi_feature_size_ablation_summary.csv"

    for dataset_name in datasets:
        df = load_dataset(cfg, dataset_name)
        label_col = cfg["datasets"][dataset_name]["label_column"]

        for task_mode in task_modes:
            for seed in seeds:
                set_seed(seed)

                print("\n" + "=" * 100)
                print(f"MI ablation | Dataset={dataset_name} | Task={task_mode} | Seed={seed}")

                cfg["current_dataset_cfg"] = cfg["datasets"][dataset_name]

                data = make_train_val_test(
                    df=df,
                    label_col=label_col,
                    task_mode=task_mode,
                    cfg=cfg,
                    seed=seed,
                )

                for variant in variants:
                    for mi_k in mi_values:
                        start_time = time.time()

                        print(f"\nRunning MI ablation: variant={variant}, mi_k={mi_k}")

                        X_train, X_val, X_test, selected_features = apply_mi_feature_selection(
                            X_train=data["X_train"],
                            y_train=data["y_train"],
                            X_val=data["X_val"],
                            X_test=data["X_test"],
                            feature_names=data["artifacts"]["feature_names"],
                            k=mi_k,
                            seed=seed,
                        )

                        result = train_model(
                            X_train=X_train,
                            y_train=data["y_train"],
                            X_val=X_val,
                            y_val=data["y_val"],
                            X_test=X_test,
                            y_test=data["y_test"],
                            variant=variant,
                            cfg=cfg,
                            hidden_dim=hidden_dim,
                            seed=seed,
                        )

                        elapsed = time.time() - start_time

                        row = flatten_result_row(
                            dataset_name=dataset_name,
                            task_mode=task_mode,
                            seed=seed,
                            variant=variant,
                            hidden_dim=hidden_dim,
                            mi_k=mi_k,
                            input_dim=X_train.shape[1],
                            num_classes=len(data["label_encoder"].classes_),
                            result=result,
                            elapsed=elapsed,
                        )

                        results.append(row)
                        pd.DataFrame(results).to_csv(raw_fp, index=False)

                        print(
                            f"Done MI: {dataset_name} | {task_mode} | {variant} | "
                            f"k={mi_k} | Acc={row['test_accuracy']:.4f} | "
                            f"Macro-F1={row['test_macro_f1']:.4f} | "
                            f"AUC={row['test_roc_auc']:.4f} | "
                            f"Time={elapsed:.1f}s"
                        )

    raw_df = pd.DataFrame(results)
    raw_df.to_csv(raw_fp, index=False)

    save_summary(
        raw_df=raw_df,
        group_cols=["dataset", "task_mode", "variant", "mi_k"],
        summary_fp=summary_fp,
    )

    print("\nMI feature-size ablation saved:")
    print(raw_fp)
    print(summary_fp)


def run_hidden_dim_ablation(cfg: dict):
    results = []

    datasets = list(cfg["datasets"].keys())
    task_modes = cfg["experiment"]["task_modes"]
    seeds = cfg["project"]["seed_list"]

    hidden_values = cfg["ablations"]["hidden_dims"]["values"]

    # Focus on attention variants only
    variants = cfg["ablations"]["hidden_dims"].get(
        "variants",
        ["SHAT", "SHAT_CA", "SHAT_CA_MI"]
    )

    # Default MI size for MI-based variant
    default_mi_k = 50

    raw_fp = Path(cfg["paths"]["results_dir"]) / "hidden_dim_ablation_raw.csv"
    summary_fp = Path(cfg["paths"]["results_dir"]) / "hidden_dim_ablation_summary.csv"

    for dataset_name in datasets:
        df = load_dataset(cfg, dataset_name)
        label_col = cfg["datasets"][dataset_name]["label_column"]

        for task_mode in task_modes:
            for seed in seeds:
                set_seed(seed)

                print("\n" + "=" * 100)
                print(f"Hidden-dim ablation | Dataset={dataset_name} | Task={task_mode} | Seed={seed}")

                cfg["current_dataset_cfg"] = cfg["datasets"][dataset_name]

                data = make_train_val_test(
                    df=df,
                    label_col=label_col,
                    task_mode=task_mode,
                    cfg=cfg,
                    seed=seed,
                )

                for variant in variants:
                    for hidden_dim in hidden_values:
                        start_time = time.time()

                        print(f"\nRunning hidden-dim ablation: variant={variant}, hidden_dim={hidden_dim}")

                        X_train = data["X_train"]
                        X_val = data["X_val"]
                        X_test = data["X_test"]
                        mi_k = "none"

                        if variant.upper().endswith("_MI"):
                            X_train, X_val, X_test, selected_features = apply_mi_feature_selection(
                                X_train=data["X_train"],
                                y_train=data["y_train"],
                                X_val=data["X_val"],
                                X_test=data["X_test"],
                                feature_names=data["artifacts"]["feature_names"],
                                k=default_mi_k,
                                seed=seed,
                            )
                            mi_k = default_mi_k

                        result = train_model(
                            X_train=X_train,
                            y_train=data["y_train"],
                            X_val=X_val,
                            y_val=data["y_val"],
                            X_test=X_test,
                            y_test=data["y_test"],
                            variant=variant,
                            cfg=cfg,
                            hidden_dim=hidden_dim,
                            seed=seed,
                        )

                        elapsed = time.time() - start_time

                        row = flatten_result_row(
                            dataset_name=dataset_name,
                            task_mode=task_mode,
                            seed=seed,
                            variant=variant,
                            hidden_dim=hidden_dim,
                            mi_k=mi_k,
                            input_dim=X_train.shape[1],
                            num_classes=len(data["label_encoder"].classes_),
                            result=result,
                            elapsed=elapsed,
                        )

                        results.append(row)
                        pd.DataFrame(results).to_csv(raw_fp, index=False)

                        print(
                            f"Done Hidden: {dataset_name} | {task_mode} | {variant} | "
                            f"h={hidden_dim} | Acc={row['test_accuracy']:.4f} | "
                            f"Macro-F1={row['test_macro_f1']:.4f} | "
                            f"AUC={row['test_roc_auc']:.4f} | "
                            f"Time={elapsed:.1f}s"
                        )

    raw_df = pd.DataFrame(results)
    raw_df.to_csv(raw_fp, index=False)

    save_summary(
        raw_df=raw_df,
        group_cols=["dataset", "task_mode", "variant", "hidden_dim"],
        summary_fp=summary_fp,
    )

    print("\nHidden-dim ablation saved:")
    print(raw_fp)
    print(summary_fp)


def main():
    cfg = load_config("configs/config.yaml")
    make_output_dirs(cfg)

    run_mi_feature_size_ablation(cfg)
    run_hidden_dim_ablation(cfg)


if __name__ == "__main__":
    main()