import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

from src.utils.config import load_config, make_output_dirs
from src.utils.seed import set_seed
from src.data.loader import load_dataset
from src.data.preprocess import make_train_val_test, apply_mi_feature_selection
from src.training.trainer import train_model


SELECTED_ATTENTION_CONFIGS = [
    # dataset, task_mode, variant, hidden_dim, mi_k
    ("CICIDS", "binary", "SHAT_CA", 64, None),
    ("CICIDS", "multiclass", "SHAT_CA_MI", 64, 100),

    ("Edge", "binary", "SHAT_CA_MI", 64, 10),
    ("Edge", "multiclass", "SHAT_CA_MI", 64, 10),

    ("MQTT", "binary", "SHAT_CA_MI", 32, 50),
    ("MQTT", "multiclass", "SHAT_CA", 32, None),

    ("X_IIOTID", "binary", "SHAT_CA", 128, None),
    ("X_IIOTID", "multiclass", "SHAT", 128, None),
]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_confusion_matrix_png(cm, class_names, title, output_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest")

    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))

    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)

    fig.colorbar(im, ax=ax)

    threshold = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def summarize_raw(raw_df, group_cols, output_path):
    metric_cols = [
        "test_accuracy",
        "test_balanced_accuracy",
        "test_macro_precision",
        "test_macro_recall",
        "test_macro_f1",
        "test_weighted_precision",
        "test_weighted_recall",
        "test_weighted_f1",
        "test_roc_auc",
        "runtime_sec",
        "param_count",
        "best_epoch",
    ]

    agg_dict = {c: ["mean", "std"] for c in metric_cols if c in raw_df.columns}

    summary = raw_df.groupby(group_cols, as_index=False).agg(agg_dict)

    summary.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else col
        for col in summary.columns
    ]

    summary.to_csv(output_path, index=False)
    return summary


def run_final_selected_artifacts(cfg):
    results_dir = Path(cfg["paths"]["results_dir"])
    figures_dir = Path(cfg["paths"]["figures_dir"])

    cm_dir = figures_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = []
    class_report_rows = []

    for dataset_name, task_mode, variant, hidden_dim, mi_k in SELECTED_ATTENTION_CONFIGS:
        df = load_dataset(cfg, dataset_name)
        label_col = cfg["datasets"][dataset_name]["label_column"]

        for seed in cfg["project"]["seed_list"]:
            set_seed(seed)

            print("\n" + "=" * 100)
            print(
                f"Final selected model | Dataset={dataset_name} | Task={task_mode} | "
                f"Variant={variant} | hidden_dim={hidden_dim} | mi_k={mi_k} | seed={seed}"
            )

            cfg["current_dataset_cfg"] = cfg["datasets"][dataset_name]

            data = make_train_val_test(
                df=df,
                label_col=label_col,
                task_mode=task_mode,
                cfg=cfg,
                seed=seed,
            )

            X_train = data["X_train"]
            X_val = data["X_val"]
            X_test = data["X_test"]

            if mi_k is not None:
                X_train, X_val, X_test, selected_features = apply_mi_feature_selection(
                    X_train=data["X_train"],
                    y_train=data["y_train"],
                    X_val=data["X_val"],
                    X_test=data["X_test"],
                    feature_names=data["artifacts"]["feature_names"],
                    k=mi_k,
                    seed=seed,
                )

            start = time.time()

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

            elapsed = time.time() - start
            param_count = count_parameters(result["model"])

            class_names = [str(c) for c in data["label_encoder"].classes_]
            labels = list(range(len(class_names)))

            cm = confusion_matrix(
                result["y_true"],
                result["y_pred"],
                labels=labels,
            )

            cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

            cm_csv = results_dir / f"cm_{dataset_name}_{task_mode}_{variant}_h{hidden_dim}_k{mi_k}_seed{seed}.csv"
            cm_png = cm_dir / f"cm_{dataset_name}_{task_mode}_{variant}_h{hidden_dim}_k{mi_k}_seed{seed}.png"
            cm_norm_csv = results_dir / f"cm_norm_{dataset_name}_{task_mode}_{variant}_h{hidden_dim}_k{mi_k}_seed{seed}.csv"
            cm_norm_png = cm_dir / f"cm_norm_{dataset_name}_{task_mode}_{variant}_h{hidden_dim}_k{mi_k}_seed{seed}.png"

            pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(cm_csv)
            pd.DataFrame(cm_norm, index=class_names, columns=class_names).to_csv(cm_norm_csv)

            save_confusion_matrix_png(
                cm_norm,
                class_names,
                f"{dataset_name} {task_mode} {variant} normalized CM",
                cm_norm_png,
            )

            report = classification_report(
                result["y_true"],
                result["y_pred"],
                labels=labels,
                target_names=class_names,
                output_dict=True,
                zero_division=0,
            )

            for label_name, values in report.items():
                if isinstance(values, dict):
                    row = {
                        "dataset": dataset_name,
                        "task_mode": task_mode,
                        "variant": variant,
                        "hidden_dim": hidden_dim,
                        "mi_k": mi_k if mi_k is not None else "none",
                        "seed": seed,
                        "class": label_name,
                    }
                    row.update(values)
                    class_report_rows.append(row)

            row = {
                "dataset": dataset_name,
                "task_mode": task_mode,
                "seed": seed,
                "variant": variant,
                "hidden_dim": hidden_dim,
                "mi_k": mi_k if mi_k is not None else "none",
                "input_dim": X_train.shape[1],
                "num_classes": len(class_names),
                "best_epoch": result["best_epoch"],
                "runtime_sec": elapsed,
                "param_count": param_count,
            }

            for split_name in ["train_metrics", "val_metrics", "test_metrics"]:
                prefix = split_name.replace("_metrics", "")
                for metric_name, metric_value in result[split_name].items():
                    row[f"{prefix}_{metric_name}"] = metric_value

            raw_rows.append(row)

            raw_fp = results_dir / "final_selected_attention_raw.csv"
            pd.DataFrame(raw_rows).to_csv(raw_fp, index=False)

            report_fp = results_dir / "final_selected_attention_class_report_raw.csv"
            pd.DataFrame(class_report_rows).to_csv(report_fp, index=False)

            print(
                f"Done | Acc={row['test_accuracy']:.4f} | "
                f"Macro-F1={row['test_macro_f1']:.4f} | "
                f"AUC={row['test_roc_auc']:.4f} | "
                f"Params={param_count} | Time={elapsed:.1f}s"
            )

    raw_df = pd.DataFrame(raw_rows)
    raw_fp = results_dir / "final_selected_attention_raw.csv"
    raw_df.to_csv(raw_fp, index=False)

    summary_fp = results_dir / "final_selected_attention_summary.csv"
    summarize_raw(
        raw_df,
        group_cols=["dataset", "task_mode", "variant", "hidden_dim", "mi_k"],
        output_path=summary_fp,
    )

    class_report_df = pd.DataFrame(class_report_rows)
    class_report_raw_fp = results_dir / "final_selected_attention_class_report_raw.csv"
    class_report_df.to_csv(class_report_raw_fp, index=False)

    class_summary = (
        class_report_df
        .groupby(["dataset", "task_mode", "variant", "hidden_dim", "mi_k", "class"], as_index=False)
        .agg({
            "precision": ["mean", "std"],
            "recall": ["mean", "std"],
            "f1-score": ["mean", "std"],
            "support": ["mean", "std"],
        })
    )

    class_summary.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else col
        for col in class_summary.columns
    ]

    class_summary_fp = results_dir / "final_selected_attention_class_report_summary.csv"
    class_summary.to_csv(class_summary_fp, index=False)

    print("\nSaved final selected attention artifacts:")
    print(raw_fp)
    print(summary_fp)
    print(class_report_raw_fp)
    print(class_summary_fp)
    print(cm_dir)


def main():
    cfg = load_config("configs/config.yaml")
    make_output_dirs(cfg)
    run_final_selected_artifacts(cfg)


if __name__ == "__main__":
    main()