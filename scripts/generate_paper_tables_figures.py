import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.utils.config import load_config, make_output_dirs
from src.data.loader import load_dataset
from src.data.preprocess import make_train_val_test


def ensure_dirs(cfg):
    paper_dir = Path(cfg["paths"]["output_dir"]) / "paper_ready"
    table_dir = paper_dir / "tables"
    fig_dir = paper_dir / "figures"

    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    return paper_dir, table_dir, fig_dir


def fmt_mean_std(mean, std, decimals=4):
    if pd.isna(mean):
        return ""
    if pd.isna(std):
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def save_table(df, table_dir, name):
    csv_path = table_dir / f"{name}.csv"
    tex_path = table_dir / f"{name}.tex"
    df.to_csv(csv_path, index=False)
    df.to_latex(tex_path, index=False, escape=False)
    print(f"Saved table: {csv_path}")
    print(f"Saved LaTeX: {tex_path}")


def plot_and_save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {path}")


def make_dataset_summary(cfg, table_dir, fig_dir):
    rows = []

    for dataset_name, dataset_cfg in cfg["datasets"].items():
        df = load_dataset(cfg, dataset_name)
        label_col = dataset_cfg["label_column"]

        cfg["current_dataset_cfg"] = dataset_cfg

        # Use multiclass split to get post-clean count and feature dimension.
        data = make_train_val_test(
            df=df,
            label_col=label_col,
            task_mode="multiclass",
            cfg=cfg,
            seed=42,
        )

        raw_rows = len(df)
        clean_rows = (
            len(data["y_train"])
            + len(data["y_val"])
            + len(data["y_test"])
        )

        classes = [str(c) for c in data["label_encoder"].classes_]
        class_counts = df[label_col].value_counts(dropna=False)

        rows.append({
            "Dataset": dataset_name,
            "Raw samples": raw_rows,
            "Post-clean samples": clean_rows,
            "Original columns": df.shape[1],
            "Final input features": data["X_train"].shape[1],
            "Multiclass labels": len(classes),
            "Label column": label_col,
            "Normal labels for binary task": str(dataset_cfg.get("normal_labels", "")),
            "Class labels": "; ".join(classes),
        })

        # Per-dataset class distribution figure
        fig, ax = plt.subplots(figsize=(8, 4.8))
        class_counts.plot(kind="bar", ax=ax)
        ax.set_title(f"{dataset_name}: class distribution")
        ax.set_xlabel("Class")
        ax.set_ylabel("Number of samples")
        ax.set_yscale("log")
        ax.tick_params(axis="x", labelrotation=45)
        plot_and_save(fig, fig_dir / f"fig_class_distribution_{dataset_name}.png")

    dataset_summary = pd.DataFrame(rows)
    save_table(dataset_summary, table_dir, "table_01_dataset_summary")

    return dataset_summary


def make_protocol_table(cfg, table_dir):
    rows = [
        ("Evaluation setting", "Independent train/validation/test evaluation per dataset"),
        ("Task settings", ", ".join(cfg["experiment"]["task_modes"])),
        ("Train/validation/test split", f"{1 - cfg['experiment']['test_size'] - cfg['experiment']['val_size']:.2f}/"
                                        f"{cfg['experiment']['val_size']:.2f}/"
                                        f"{cfg['experiment']['test_size']:.2f}"),
        ("Random seeds", ", ".join(map(str, cfg["project"]["seed_list"]))),
        ("Maximum epochs", cfg["model"]["epochs"]),
        ("Early stopping", f"Validation loss, patience={cfg['model']['early_stopping_patience']}, "
                           f"min_delta={cfg['model'].get('early_stopping_min_delta', 0.0001)}"),
        ("Batch size", cfg["model"]["batch_size"]),
        ("Learning rate", cfg["model"]["learning_rate"]),
        ("Weight decay", cfg["model"]["weight_decay"]),
        ("Dropout", cfg["model"]["dropout"]),
        ("Scaling", f"Train-only {cfg['experiment']['scale_method']} scaling"),
        ("Missing values", f"Train-only {cfg['preprocessing']['missing_strategy']} imputation"),
        ("Categorical variables", "Train-only ordinal encoding with unknown-category handling"),
        ("MI feature selection", "Training split only, applied to validation/test after feature ranking"),
        ("Primary metric", "Macro-F1"),
        ("Additional metrics", "Accuracy, balanced accuracy, macro precision/recall, weighted-F1, ROC-AUC"),
        ("Python", ".".join(map(str, tuple(__import__('sys').version_info[:3])))),
        ("PyTorch", torch.__version__),
        ("CUDA available", str(torch.cuda.is_available())),
        ("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"),
    ]

    df = pd.DataFrame(rows, columns=["Setting", "Value"])
    save_table(df, table_dir, "table_02_experimental_protocol")


def make_architecture_ablation_tables_figures(cfg, table_dir, fig_dir):
    fp = Path(cfg["paths"]["results_dir"]) / "architecture_ablation_summary.csv"
    df = pd.read_csv(fp)

    # Table: macro-F1 mean ± std by model variant.
    df["dataset_task"] = df["dataset"] + " (" + df["task_mode"] + ")"
    df["macro_f1"] = [
        fmt_mean_std(m, s)
        for m, s in zip(df["test_macro_f1_mean"], df["test_macro_f1_std"])
    ]

    pivot = df.pivot_table(
        index="dataset_task",
        columns="variant",
        values="macro_f1",
        aggfunc="first",
    ).reset_index()

    wanted_cols = ["dataset_task", "MLP", "SHAT", "SHAT_MI", "SHAT_CA", "SHAT_CA_MI"]
    pivot = pivot[[c for c in wanted_cols if c in pivot.columns]]
    save_table(pivot, table_dir, "table_03_architecture_ablation_macro_f1")

    # Figure: grouped macro-F1 with std.
    variants = ["MLP", "SHAT", "SHAT_MI", "SHAT_CA", "SHAT_CA_MI"]
    dataset_tasks = list(df["dataset_task"].drop_duplicates())

    x = np.arange(len(dataset_tasks))
    width = 0.15

    fig, ax = plt.subplots(figsize=(13, 6))

    for i, variant in enumerate(variants):
        sub = df[df["variant"] == variant].set_index("dataset_task").reindex(dataset_tasks)
        means = sub["test_macro_f1_mean"].values
        stds = sub["test_macro_f1_std"].values
        ax.bar(x + (i - 2) * width, means, width, yerr=stds, capsize=2, label=variant)

    ax.set_title("Architecture ablation: macro-F1 across datasets and tasks")
    ax.set_xlabel("Dataset and task")
    ax.set_ylabel("Macro-F1")
    ax.set_xticks(x)
    ax.set_xticklabels(dataset_tasks, rotation=45, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=3, fontsize=8)

    plot_and_save(fig, fig_dir / "fig_03_architecture_ablation_macro_f1.png")


def make_final_selected_tables_figures(cfg, table_dir, fig_dir):
    fp = Path(cfg["paths"]["results_dir"]) / "final_selected_attention_summary.csv"
    df = pd.read_csv(fp)

    final_table = pd.DataFrame({
        "Dataset": df["dataset"],
        "Task": df["task_mode"],
        "Selected model": df["variant"],
        "Hidden dim": df["hidden_dim"],
        "MI top-k": df["mi_k"],
        "Accuracy": [fmt_mean_std(m, s) for m, s in zip(df["test_accuracy_mean"], df["test_accuracy_std"])],
        "Balanced accuracy": [fmt_mean_std(m, s) for m, s in zip(df["test_balanced_accuracy_mean"], df["test_balanced_accuracy_std"])],
        "Macro-F1": [fmt_mean_std(m, s) for m, s in zip(df["test_macro_f1_mean"], df["test_macro_f1_std"])],
        "Weighted-F1": [fmt_mean_std(m, s) for m, s in zip(df["test_weighted_f1_mean"], df["test_weighted_f1_std"])],
        "ROC-AUC": [fmt_mean_std(m, s) for m, s in zip(df["test_roc_auc_mean"], df["test_roc_auc_std"])],
        "Runtime (s)": [fmt_mean_std(m, s, decimals=2) for m, s in zip(df["runtime_sec_mean"], df["runtime_sec_std"])],
        "Parameters": [fmt_mean_std(m, s, decimals=0) for m, s in zip(df["param_count_mean"], df["param_count_std"])],
    })

    save_table(final_table, table_dir, "table_04_final_selected_attention_results")

    # Runtime/parameter table
    runtime_table = final_table[[
        "Dataset", "Task", "Selected model", "Hidden dim", "MI top-k", "Runtime (s)", "Parameters"
    ]]
    save_table(runtime_table, table_dir, "table_08_runtime_parameter_summary")

    # Heatmap of final selected metrics
    heat_df = df.copy()
    heat_df["dataset_task"] = heat_df["dataset"] + " (" + heat_df["task_mode"] + ")"

    metrics = [
        "test_accuracy_mean",
        "test_balanced_accuracy_mean",
        "test_macro_f1_mean",
        "test_weighted_f1_mean",
        "test_roc_auc_mean",
    ]

    metric_labels = ["Accuracy", "Balanced Acc.", "Macro-F1", "Weighted-F1", "ROC-AUC"]
    heat = heat_df.set_index("dataset_task")[metrics]

    fig, ax = plt.subplots(figsize=(8, 5.8))
    im = ax.imshow(heat.values, aspect="auto", vmin=0, vmax=1)

    ax.set_title("Final selected attention models: performance summary")
    ax.set_xticks(np.arange(len(metric_labels)))
    ax.set_xticklabels(metric_labels, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(heat.index)))
    ax.set_yticklabels(heat.index)

    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            ax.text(j, i, f"{heat.values[i, j]:.3f}", ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax)
    plot_and_save(fig, fig_dir / "fig_06_final_selected_performance_heatmap.png")


def make_mi_sensitivity_tables_figures(cfg, table_dir, fig_dir):
    fp = Path(cfg["paths"]["results_dir"]) / "mi_feature_size_ablation_summary.csv"
    df = pd.read_csv(fp)

    df["dataset_task"] = df["dataset"] + " (" + df["task_mode"] + ")"
    df["macro_f1"] = [
        fmt_mean_std(m, s)
        for m, s in zip(df["test_macro_f1_mean"], df["test_macro_f1_std"])
    ]

    pivot = df.pivot_table(
        index="dataset_task",
        columns="mi_k",
        values="macro_f1",
        aggfunc="first",
    ).reset_index()

    pivot.columns = [f"Top-{c}" if isinstance(c, int) or str(c).isdigit() else c for c in pivot.columns]

    # Add best k by mean macro-F1
    best_rows = []
    for dataset_task, sub in df.groupby("dataset_task"):
        best = sub.sort_values("test_macro_f1_mean", ascending=False).iloc[0]
        best_rows.append({
            "dataset_task": dataset_task,
            "Best MI top-k": int(best["mi_k"]),
            "Best macro-F1": fmt_mean_std(best["test_macro_f1_mean"], best["test_macro_f1_std"]),
        })

    best_df = pd.DataFrame(best_rows)
    table = pivot.merge(best_df, on="dataset_task", how="left")
    save_table(table, table_dir, "table_05_mi_feature_size_sensitivity")

    # Figure
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for dataset_task, sub in df.groupby("dataset_task"):
        sub = sub.sort_values("mi_k")
        ax.plot(sub["mi_k"], sub["test_macro_f1_mean"], marker="o", label=dataset_task)

    ax.set_title("MI feature-size sensitivity")
    ax.set_xlabel("Top-k MI-selected features")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, linestyle="--", alpha=0.4)

    plot_and_save(fig, fig_dir / "fig_04_mi_feature_size_sensitivity.png")


def make_hidden_dim_tables_figures(cfg, table_dir, fig_dir):
    fp = Path(cfg["paths"]["results_dir"]) / "hidden_dim_ablation_summary.csv"
    df = pd.read_csv(fp)

    df["dataset_task"] = df["dataset"] + " (" + df["task_mode"] + ")"

    # Compact best table
    best_rows = []
    for dataset_task, sub in df.groupby("dataset_task"):
        best = sub.sort_values("test_macro_f1_mean", ascending=False).iloc[0]
        best_rows.append({
            "Dataset task": dataset_task,
            "Best variant": best["variant"],
            "Best hidden dim": int(best["hidden_dim"]),
            "Macro-F1": fmt_mean_std(best["test_macro_f1_mean"], best["test_macro_f1_std"]),
            "Accuracy": fmt_mean_std(best["test_accuracy_mean"], best["test_accuracy_std"]),
            "ROC-AUC": fmt_mean_std(best["test_roc_auc_mean"], best["test_roc_auc_std"]),
        })

    best_table = pd.DataFrame(best_rows)
    save_table(best_table, table_dir, "table_06_hidden_dimension_best_settings")

    # Full sensitivity table: mean macro-F1 by hidden dim and variant
    full = df.copy()
    full["Macro-F1"] = [
        fmt_mean_std(m, s)
        for m, s in zip(full["test_macro_f1_mean"], full["test_macro_f1_std"])
    ]

    sensitivity_table = full[[
        "dataset", "task_mode", "variant", "hidden_dim", "Macro-F1"
    ]].sort_values(["dataset", "task_mode", "variant", "hidden_dim"])

    save_table(sensitivity_table, table_dir, "table_06b_hidden_dimension_full_sensitivity")

    # Figure: one combined plot per variant averaged across dataset-task
    avg = (
        df.groupby(["variant", "hidden_dim"], as_index=False)
        .agg({"test_macro_f1_mean": "mean", "test_macro_f1_std": "mean"})
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    for variant, sub in avg.groupby("variant"):
        sub = sub.sort_values("hidden_dim")
        ax.plot(sub["hidden_dim"], sub["test_macro_f1_mean"], marker="o", label=variant)

    ax.set_title("Hidden-dimension sensitivity averaged across datasets/tasks")
    ax.set_xlabel("Attention hidden dimension")
    ax.set_ylabel("Macro-F1")
    ax.set_xticks(sorted(df["hidden_dim"].unique()))
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    plot_and_save(fig, fig_dir / "fig_05_hidden_dimension_sensitivity_overall.png")

    # Per-dataset-task figures
    for dataset_task, sub_dt in df.groupby("dataset_task"):
        safe_name = dataset_task.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")

        fig, ax = plt.subplots(figsize=(7, 4.5))

        for variant, sub in sub_dt.groupby("variant"):
            sub = sub.sort_values("hidden_dim")
            ax.plot(sub["hidden_dim"], sub["test_macro_f1_mean"], marker="o", label=variant)

        ax.set_title(f"Hidden-dimension sensitivity: {dataset_task}")
        ax.set_xlabel("Hidden dimension")
        ax.set_ylabel("Macro-F1")
        ax.set_xticks(sorted(sub_dt["hidden_dim"].unique()))
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)

        plot_and_save(fig, fig_dir / f"fig_05_hidden_dimension_{safe_name}.png")


def make_per_class_weakness_table(cfg, table_dir):
    fp = Path(cfg["paths"]["results_dir"]) / "final_selected_attention_class_report_summary.csv"
    df = pd.read_csv(fp)

    exclude = {"macro avg", "weighted avg", "accuracy"}
    df = df[~df["class"].astype(str).isin(exclude)].copy()

    df = df.sort_values("f1-score_mean", ascending=True)

    weak = df.head(15).copy()

    table = pd.DataFrame({
        "Dataset": weak["dataset"],
        "Task": weak["task_mode"],
        "Class": weak["class"],
        "Model": weak["variant"],
        "Precision": [fmt_mean_std(m, s) for m, s in zip(weak["precision_mean"], weak["precision_std"])],
        "Recall": [fmt_mean_std(m, s) for m, s in zip(weak["recall_mean"], weak["recall_std"])],
        "F1-score": [fmt_mean_std(m, s) for m, s in zip(weak["f1-score_mean"], weak["f1-score_std"])],
        "Support": [fmt_mean_std(m, s, decimals=1) for m, s in zip(weak["support_mean"], weak["support_std"])],
    })

    save_table(table, table_dir, "table_07_per_class_weakness_diagnosis")


def make_average_confusion_matrices(cfg, fig_dir):
    results_dir = Path(cfg["paths"]["results_dir"])
    cm_out_dir = fig_dir / "average_confusion_matrices"
    cm_out_dir.mkdir(parents=True, exist_ok=True)

    selected_multiclass = [
        ("CICIDS", "multiclass", "SHAT_CA_MI", 64, 100),
        ("Edge", "multiclass", "SHAT_CA_MI", 64, 10),
        ("MQTT", "multiclass", "SHAT_CA", 32, None),
        ("X_IIOTID", "multiclass", "SHAT", 128, None),
    ]

    for dataset, task, variant, hidden_dim, mi_k in selected_multiclass:
        pattern = f"cm_norm_{dataset}_{task}_{variant}_h{hidden_dim}_k{mi_k}_seed*.csv"
        files = sorted(results_dir.glob(pattern))

        if not files:
            print(f"No confusion matrices found for pattern: {pattern}")
            continue

        mats = []
        labels = None

        for fp in files:
            cm_df = pd.read_csv(fp, index_col=0)
            labels = list(cm_df.index)
            mats.append(cm_df.values.astype(float))

        avg_cm = np.mean(mats, axis=0)

        avg_csv = cm_out_dir / f"avg_cm_norm_{dataset}_{task}_{variant}_h{hidden_dim}_k{mi_k}.csv"
        pd.DataFrame(avg_cm, index=labels, columns=labels).to_csv(avg_csv)

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(avg_cm, vmin=0, vmax=1)

        ax.set_title(f"Average normalized confusion matrix: {dataset} {task}")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)

        for i in range(avg_cm.shape[0]):
            for j in range(avg_cm.shape[1]):
                ax.text(
                    j, i, f"{avg_cm[i, j]:.2f}",
                    ha="center", va="center",
                    fontsize=7,
                    color="white" if avg_cm[i, j] > 0.5 else "black"
                )

        fig.colorbar(im, ax=ax)
        plot_and_save(fig, cm_out_dir / f"avg_cm_norm_{dataset}_{task}_{variant}_h{hidden_dim}_k{mi_k}.png")


def main():
    cfg = load_config("configs/config.yaml")
    make_output_dirs(cfg)

    paper_dir, table_dir, fig_dir = ensure_dirs(cfg)

    print("\nGenerating paper-ready tables and figures...")
    print(f"Output folder: {paper_dir}")

    make_dataset_summary(cfg, table_dir, fig_dir)
    make_protocol_table(cfg, table_dir)
    make_architecture_ablation_tables_figures(cfg, table_dir, fig_dir)
    make_final_selected_tables_figures(cfg, table_dir, fig_dir)
    make_mi_sensitivity_tables_figures(cfg, table_dir, fig_dir)
    make_hidden_dim_tables_figures(cfg, table_dir, fig_dir)
    make_per_class_weakness_table(cfg, table_dir)
    make_average_confusion_matrices(cfg, fig_dir)

    print("\nDone. Paper-ready outputs saved in:")
    print(paper_dir)


if __name__ == "__main__":
    main()