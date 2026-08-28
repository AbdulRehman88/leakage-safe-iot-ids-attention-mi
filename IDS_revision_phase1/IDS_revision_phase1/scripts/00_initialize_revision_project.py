from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml


DATASETS = {
    "CICIDS": {
        "file": "CICIDS.csv",
        "sha256": "506ba82539eef380c4b687be70210d77a969ad91add1883f39637bd9ad85328c",
        "label_column": "Label",
        "normal_labels": [1],
    },
    "Edge": {
        "file": "Edge_Dataset.csv",
        "sha256": "e7921b8df1acc7db7c179000a8b9d893741ab3efe14576d3d5be516c45ea2539",
        "label_column": "Attack_type",
        "secondary_label_columns": ["Attack_label"],
        "normal_labels": ["Normal"],
    },
    "MQTT": {
        "file": "MQTT_IOT_IDS2020.csv",
        "sha256": "80fd3ad4a3c4a95bd239150b1aef2bc457b86dd5dcdc468413e46b9548da9da4",
        "label_column": "target",
        "normal_labels": ["Benign"],
        "primary_split_policy": "group_contained_feature_fingerprint",
        "sensitivity_policy": "exclude_conflicting_feature_groups",
    },
    "X_IIOTID": {
        "file": "X-IIOTID dataset.csv",
        "sha256": "619278b247e17966c6fd4d11cb17ca4702e04c321309bd19f271f6f5a6d15123",
        "label_column": "class1",
        "normal_labels": ["Normal"],
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--legacy-project-dir", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]
    data_dir = args.data_dir.resolve()
    legacy_dir = args.legacy_project_dir.resolve()

    directories = [
        "configs",
        "src/ids_revision/audits",
        "src/ids_revision/data",
        "src/ids_revision/models",
        "src/ids_revision/training",
        "src/ids_revision/evaluation",
        "src/ids_revision/explainability",
        "src/ids_revision/profiling",
        "src/ids_revision/statistics",
        "src/ids_revision/utils",
        "scripts",
        "artifacts/manifests",
        "artifacts/splits",
        "artifacts/preprocessors",
        "artifacts/mi_rankings",
        "artifacts/checkpoints",
        "outputs/audits",
        "outputs/results",
        "outputs/predictions",
        "outputs/explainability",
        "outputs/profiling",
        "outputs/statistics",
        "outputs/paper",
        "outputs/logs",
        "docs",
        "tests",
    ]

    for directory in directories:
        (project_root / directory).mkdir(parents=True, exist_ok=True)

    local_config = {
        "project": {
            "name": "Leakage-Controlled-IoT-IIoT-IDS",
            "paper_id": "IoT-68481-2026",
            "revision_version": "2.0.0",
            "python_required": "3.11",
            "seeds": [42, 123, 2024, 3407, 7777],
            "device": "cuda",
            "deterministic": True,
        },
        "paths": {
            "data_dir": str(data_dir),
            "legacy_project_dir": str(legacy_dir),
            "output_dir": "outputs",
            "artifact_dir": "artifacts",
            "log_dir": "outputs/logs",
        },
        "datasets": DATASETS,
        "tasks": ["binary", "multiclass"],
        "splitting": {
            "train_fraction": 0.70,
            "validation_fraction": 0.10,
            "test_fraction": 0.20,
            "stratified": True,
            "save_indices": True,
            "primary_policy": "group_contained_identical_features",
            "mqtt_sensitivity_policy": "exclude_conflicting_feature_groups",
            "test_used_for_selection": False,
        },
        "preprocessing": {
            "remove_exact_full_row_duplicates": True,
            "convert_infinity_to_missing": True,
            "drop_all_missing_columns": True,
            "numeric_imputation": "median",
            "categorical_imputation": "most_frequent",
            "categorical_encoding": "ordinal",
            "unknown_category_value": -1,
            "scaling": "minmax",
            "drop_high_cardinality_text": True,
            "max_categorical_unique": 100,
            "high_cardinality_ratio": 0.50,
            "fit_on_training_only": True,
        },
        "models": {
            "neural_variants": [
                "MLP",
                "SHAT",
                "SHAT_MI",
                "SHAT_CA",
                "SHAT_CA_MI",
            ],
            "tree_baselines": ["RandomForest", "XGBoost"],
            "batch_size": 128,
            "epochs": 100,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "dropout": 0.2,
            "default_hidden_dim": 64,
            "num_workers": 0,
            "early_stopping": {
                "metric": "validation_loss",
                "patience": 10,
                "min_delta": 0.0001,
                "restore_best_checkpoint": True,
            },
        },
        "ablations": {
            "architecture": {
                "hidden_dim": 64,
                "mi_top_k": 50,
            },
            "mi_top_k_values": [10, 20, 30, 50, 100],
            "hidden_dim_values": [16, 32, 64, 128],
        },
        "selection": {
            "metric": "validation_macro_f1",
            "maximize": True,
            "tie_breakers": [
                "lower_parameter_count",
                "lower_effective_feature_count",
                "lexicographic_configuration_name",
            ],
            "evaluate_test_once_after_selection": True,
            "save_selection_log": True,
        },
        "metrics": {
            "primary": "macro_f1",
            "additional": [
                "accuracy",
                "balanced_accuracy",
                "macro_precision",
                "macro_recall",
                "weighted_f1",
                "roc_auc",
            ],
            "save_predictions": True,
            "save_confusion_matrices": True,
            "save_classification_reports": True,
        },
        "profiling": {
            "batch_sizes": [1, 32, 128],
            "warmup_iterations": 100,
            "timed_iterations": 1000,
            "report_mean_median_p95": True,
            "measure_throughput": True,
            "measure_peak_memory": True,
            "measure_serialized_model_size": True,
        },
        "reproducibility": {
            "save_dataset_manifest": True,
            "save_environment_manifest": True,
            "save_split_registry": True,
            "save_preprocessors": True,
            "save_mi_scores_and_rankings": True,
            "save_checkpoints": True,
            "save_per_seed_outputs": True,
            "preserve_legacy_outputs": True,
        },
    }

    example_config = json.loads(json.dumps(local_config))
    example_config["paths"]["data_dir"] = "${IDS_DATA_DIR}"
    example_config["paths"]["legacy_project_dir"] = "${IDS_LEGACY_PROJECT_DIR}"

    files_to_write = {
        project_root / "configs" / "config.local.yaml":
            yaml.safe_dump(local_config, sort_keys=False),
        project_root / "configs" / "config.example.yaml":
            yaml.safe_dump(example_config, sort_keys=False),
        project_root / ".gitignore": """
.idea/
.vscode/
venv/
.venv/
__pycache__/
*.py[cod]
*.egg-info/
configs/config.local.yaml
data/
outputs/logs/
outputs/tmp/
artifacts/checkpoints/
.env
""",
        project_root / "pyproject.toml": """
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "ids-revision"
version = "2.0.0"
description = "Leakage-controlled IoT and IIoT intrusion-detection evaluation pipeline"
requires-python = ">=3.11"

[tool.setuptools.packages.find]
where = ["src"]
""",
        project_root / "requirements-revision.txt": """
numpy
pandas
scikit-learn
scipy
torch
xgboost
PyYAML
joblib
psutil
matplotlib
""",
        project_root / "src" / "ids_revision" / "__init__.py":
            '__version__ = "2.0.0"\n',
    }

    package_dirs = [
        "audits",
        "data",
        "models",
        "training",
        "evaluation",
        "explainability",
        "profiling",
        "statistics",
        "utils",
    ]

    for package_dir in package_dirs:
        files_to_write[
            project_root / "src" / "ids_revision" / package_dir / "__init__.py"
        ] = ""

    for path, content in files_to_write.items():
        if path.exists() and not args.force:
            print(f"[keep] Existing file not overwritten: {path}")
        else:
            write_text(path, content)
            print(f"[write] {path}")

    dataset_manifest = []

    for dataset_name, dataset_cfg in DATASETS.items():
        dataset_path = data_dir / dataset_cfg["file"]

        if not dataset_path.exists():
            raise FileNotFoundError(f"Missing dataset: {dataset_path}")

        actual_hash = sha256_file(dataset_path)
        expected_hash = dataset_cfg["sha256"]

        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Hash mismatch for {dataset_name}: "
                f"expected={expected_hash}, actual={actual_hash}"
            )

        dataset_manifest.append({
            "dataset": dataset_name,
            "file": dataset_cfg["file"],
            "absolute_path": str(dataset_path),
            "sha256": actual_hash,
            "hash_verified": True,
        })

        print(f"[verified] {dataset_name}: {actual_hash}")

    bootstrap_manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "data_dir": str(data_dir),
        "legacy_project_dir": str(legacy_dir),
        "python": sys.version,
        "platform": platform.platform(),
        "datasets": dataset_manifest,
    }

    manifest_path = (
        project_root
        / "artifacts"
        / "manifests"
        / "bootstrap_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(bootstrap_manifest, indent=2),
        encoding="utf-8",
    )

    print(f"[write] {manifest_path}")
    print("\nInitialization completed successfully.")
    print("Local configuration: configs/config.local.yaml")
    print("Public template: configs/config.example.yaml")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
