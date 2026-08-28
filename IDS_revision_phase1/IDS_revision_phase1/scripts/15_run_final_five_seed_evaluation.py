from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from ids_revision.data.preprocessing import prepare_dataset
from ids_revision.models.classical import (
    canonical_baseline_name,
    fit_classical_model,
    predict_classical_model,
)
from ids_revision.models.neural import (
    build_neural_model,
    canonical_variant_name,
    variant_uses_mi,
)
from ids_revision.training.neural_trainer import (
    classification_metrics,
    predict_neural_model,
    train_neural_model,
)
from ids_revision.utils.config import load_config
from ids_revision.utils.seeding import (
    derive_seed,
    seed_everything,
)


NEURAL_MODELS = {
    "MLP",
    "SHAT",
    "SHAT+MI",
    "SHAT+CA",
    "SHAT+CA+MI",
}

CLASSICAL_MODELS = {
    "RandomForest",
    "XGBoost",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the locked five-seed final evaluation. "
            "Each held-out test split is evaluated once."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )

    parser.add_argument(
        "--dataset",
        default=None,
    )

    parser.add_argument(
        "--task",
        choices=["binary", "multiclass"],
        default=None,
    )

    parser.add_argument(
        "--model",
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
    )

    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def write_json_atomic(
    path: Path,
    content: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            content,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)


def verify_lock(
    manifest: dict[str, Any],
) -> str:
    expected_digest = str(
        manifest["lock_sha256"]
    )

    core_manifest = {
        key: value
        for key, value in manifest.items()
        if key not in {
            "generated_utc",
            "lock_sha256",
        }
    }

    canonical_payload = json.dumps(
        core_manifest,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    actual_digest = hashlib.sha256(
        canonical_payload
    ).hexdigest()

    if actual_digest != expected_digest:
        raise RuntimeError(
            "Locked configuration manifest digest mismatch. "
            "The lock may have been modified."
        )

    if bool(
        manifest.get(
            "test_metrics_used_for_selection",
            True,
        )
    ):
        raise RuntimeError(
            "Locked configurations used test metrics "
            "during selection."
        )

    return actual_digest


def canonical_model_name(
    value: str,
) -> str:
    try:
        return canonical_variant_name(value)
    except ValueError:
        return canonical_baseline_name(value)


def safe_component(value: str) -> str:
    normalized = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        str(value),
    )

    return normalized.strip("_")


def final_run_directory(
    config: dict[str, Any],
    lock_digest: str,
    record: dict[str, Any],
    seed: int,
) -> Path:
    return (
        Path(config["paths"]["artifact_dir"])
        / "final_evaluation"
        / lock_digest[:16]
        / record["split_policy"]
        / record["dataset"]
        / record["task_mode"]
        / safe_component(
            record["model_name"]
        )
        / f"seed_{seed}"
    )


def summary_directory(
    config: dict[str, Any],
    lock_digest: str,
) -> Path:
    return (
        Path(config["paths"]["output_dir"])
        / "final_evaluation"
        / lock_digest[:16]
    )


def completed_manifest(
    run_directory: Path,
    lock_digest: str,
) -> dict[str, Any] | None:
    manifest_path = (
        run_directory
        / "final_run_manifest.json"
    )

    if not manifest_path.exists():
        return None

    try:
        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )
    except Exception:
        return None

    if manifest.get("status") != "completed":
        return None

    if manifest.get("lock_sha256") != lock_digest:
        return None

    if int(
        manifest.get(
            "test_evaluations_performed",
            0,
        )
    ) != 1:
        return None

    required_files = [
        run_directory
        / "test_predictions.csv",
    ]

    if (
        manifest["model_family"]
        == "neural"
    ):
        required_files.extend([
            run_directory
            / "model_checkpoint.pt",
            run_directory
            / "training_history.csv",
        ])
    else:
        required_files.append(
            run_directory
            / "model.joblib"
        )

    if not all(
        path.exists()
        for path in required_files
    ):
        return None

    return manifest


def create_test_guard(
    run_directory: Path,
    content: dict[str, Any],
) -> Path:
    guard_path = (
        run_directory
        / "test_access_guard.json"
    )

    if guard_path.exists():
        raise RuntimeError(
            "An incomplete test-access guard already exists: "
            f"{guard_path}. Do not rerun this job until it "
            "has been manually audited."
        )

    guard_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with guard_path.open(
        "x",
        encoding="utf-8",
    ) as handle:
        json.dump(
            content,
            handle,
            indent=2,
        )

    return guard_path


def complete_test_guard(
    guard_path: Path,
    completed_utc: str,
) -> None:
    guard = json.loads(
        guard_path.read_text(
            encoding="utf-8"
        )
    )

    guard["status"] = "completed"
    guard["completed_utc"] = completed_utc

    write_json_atomic(
        guard_path,
        guard,
    )


def neural_seed_family(
    model_name: str,
) -> str:
    canonical_name = canonical_variant_name(
        model_name
    )

    if canonical_name == "MLP":
        return "MLP"

    if "CA" in canonical_name:
        return "SHAT_CA"

    return "SHAT"


def neural_seed_values(
    base_seed: int,
    record: dict[str, Any],
) -> tuple[int, int]:
    hidden_dim = int(
        record["hyperparameters"][
            "hidden_dim"
        ]
    )

    family = neural_seed_family(
        record["model_name"]
    )

    common_parts = (
        record["dataset"],
        record["task_mode"],
        record["split_policy"],
        family,
        hidden_dim,
    )

    model_seed = derive_seed(
        base_seed,
        *common_parts,
        "model",
    )

    loader_seed = derive_seed(
        base_seed,
        *common_parts,
        "loader",
    )

    return model_seed, loader_seed


def classical_tree_seed(
    base_seed: int,
    record: dict[str, Any],
) -> int:
    return derive_seed(
        base_seed,
        record["dataset"],
        record["task_mode"],
        record["split_policy"],
        record["model_name"],
        "classical_validation_search",
    )


def load_seed_mi_selection(
    config: dict[str, Any],
    record: dict[str, Any],
    seed: int,
    feature_names: list[str],
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    effective_k = int(
        record["hyperparameters"][
            "effective_k"
        ]
    )

    manifest_path = (
        Path(config["paths"]["artifact_dir"])
        / "feature_selection"
        / "mutual_information"
        / record["split_policy"]
        / record["dataset"]
        / record["task_mode"]
        / f"seed_{seed}"
        / "mi_manifest.json"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing MI manifest: {manifest_path}"
        )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if manifest.get("fit_scope") != "training_only":
        raise RuntimeError(
            "MI ranking was not fitted on training data only."
        )

    if int(
        manifest["number_of_features"]
    ) != len(feature_names):
        raise RuntimeError(
            "MI manifest feature count does not match "
            "the prepared model feature count."
        )

    canonical_matches = [
        selection
        for selection in manifest["selections"]
        if (
            int(
                selection["effective_k"]
            )
            == effective_k
            and not bool(
                selection[
                    "is_duplicate_effective_k"
                ]
            )
        )
    ]

    if len(canonical_matches) != 1:
        raise RuntimeError(
            "Could not resolve one canonical MI selection "
            f"for effective k={effective_k}."
        )

    selection = canonical_matches[0]

    indices = np.asarray(
        selection["selected_indices"],
        dtype=np.int64,
    )

    selected_names = [
        str(value)
        for value in selection[
            "selected_feature_names"
        ]
    ]

    expected_names = [
        feature_names[index]
        for index in indices
    ]

    if expected_names != selected_names:
        raise RuntimeError(
            "MI selected feature names do not match "
            "the prepared feature order."
        )

    return indices, selected_names, {
        "mi_manifest_path": str(
            manifest_path
        ),
        "mi_seed": int(
            manifest["random_state"]
        ),
        "requested_k": int(
            selection["requested_k"]
        ),
        "effective_k": effective_k,
    }


def make_prediction_frame(
    row_ids: np.ndarray,
    y_true: np.ndarray,
    y_predicted: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    frame = pd.DataFrame({
        "clean_row_id":
            np.asarray(
                row_ids,
                dtype=np.int64,
            ),
        "true_label":
            np.asarray(
                y_true,
                dtype=np.int64,
            ),
        "predicted_label":
            np.asarray(
                y_predicted,
                dtype=np.int64,
            ),
    })

    for class_index in range(
        probabilities.shape[1]
    ):
        class_name = (
            class_names[class_index]
            if class_index < len(class_names)
            else str(class_index)
        )

        frame[
            f"probability_{class_index}_"
            f"{safe_component(class_name)}"
        ] = probabilities[:, class_index]

    return frame


def write_summary(
    rows: list[dict[str, Any]],
    path: Path,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = pd.DataFrame(rows)

    if not summary.empty:
        summary = summary.sort_values(
            [
                "dataset",
                "task_mode",
                "model_name",
                "seed",
            ],
            kind="stable",
        )

    summary.to_csv(
        path,
        index=False,
    )


def filter_records(
    records: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    selected = records

    if args.dataset is not None:
        selected = [
            record
            for record in selected
            if record["dataset"]
            == args.dataset
        ]

    if args.task is not None:
        selected = [
            record
            for record in selected
            if record["task_mode"]
            == args.task
        ]

    if args.model is not None:
        requested_model = (
            canonical_model_name(
                args.model
            )
        )

        selected = [
            record
            for record in selected
            if canonical_model_name(
                record["model_name"]
            )
            == requested_model
        ]

    return selected


def evaluate_neural_run(
    config: dict[str, Any],
    record: dict[str, Any],
    seed: int,
    lock_digest: str,
    run_directory: Path,
) -> dict[str, Any]:
    prepared = prepare_dataset(
        config=config,
        dataset_name=record["dataset"],
        task_mode=record["task_mode"],
        seed=seed,
        policy=record["split_policy"],
        save_artifacts=True,
        fail_on_transformed_overlap=False,
    )

    model_name = canonical_variant_name(
        record["model_name"]
    )

    if variant_uses_mi(model_name):
        (
            selected_indices,
            selected_feature_names,
            mi_metadata,
        ) = load_seed_mi_selection(
            config=config,
            record=record,
            seed=seed,
            feature_names=
                prepared.feature_names,
        )
    else:
        selected_indices = np.arange(
            prepared.X_train.shape[1],
            dtype=np.int64,
        )

        selected_feature_names = list(
            prepared.feature_names
        )

        mi_metadata = {
            "mi_manifest_path": None,
            "mi_seed": None,
            "requested_k": None,
            "effective_k": None,
        }

    X_train = np.ascontiguousarray(
        prepared.X_train[
            :,
            selected_indices,
        ],
        dtype=np.float32,
    )

    X_validation = np.ascontiguousarray(
        prepared.X_validation[
            :,
            selected_indices,
        ],
        dtype=np.float32,
    )

    X_test = np.ascontiguousarray(
        prepared.X_test[
            :,
            selected_indices,
        ],
        dtype=np.float32,
    )

    model_seed, loader_seed = (
        neural_seed_values(
            base_seed=seed,
            record=record,
        )
    )

    seed_everything(
        model_seed,
        deterministic=True,
    )

    hyperparameters = record[
        "hyperparameters"
    ]

    model, model_specification = (
        build_neural_model(
            variant=model_name,
            input_dim=X_train.shape[1],
            number_of_classes=len(
                prepared.class_names
            ),
            hidden_dim=int(
                hyperparameters[
                    "hidden_dim"
                ]
            ),
            dropout=float(
                hyperparameters["dropout"]
            ),
            channel_reduction=int(
                hyperparameters[
                    "channel_reduction"
                ]
            ),
        )
    )

    training_result = train_neural_model(
        model=model,
        X_train=X_train,
        y_train=prepared.y_train,
        X_validation=X_validation,
        y_validation=
            prepared.y_validation,
        number_of_classes=len(
            prepared.class_names
        ),
        model_seed=model_seed,
        loader_seed=loader_seed,
        training_config=
            config["training"],
    )

    checkpoint_path = (
        run_directory
        / "model_checkpoint.pt"
    )

    torch.save(
        {
            "lock_sha256": lock_digest,
            "dataset": record["dataset"],
            "task_mode":
                record["task_mode"],
            "seed": seed,
            "model_name": model_name,
            "model_specification":
                model_specification.to_dict(),
            "model_state_dict": {
                key: value.detach()
                .cpu()
                .clone()
                for key, value
                in training_result.model
                .state_dict().items()
            },
            "selected_indices":
                selected_indices.tolist(),
            "selected_feature_names":
                selected_feature_names,
            "class_names":
                prepared.class_names,
            "model_seed": model_seed,
            "loader_seed": loader_seed,
            "best_epoch":
                training_result.best_epoch,
        },
        checkpoint_path,
    )

    training_result.history.to_csv(
        run_directory
        / "training_history.csv",
        index=False,
    )

    guard_path = create_test_guard(
        run_directory=run_directory,
        content={
            "created_utc": utc_now(),
            "status": "started",
            "lock_sha256": lock_digest,
            "dataset": record["dataset"],
            "task_mode":
                record["task_mode"],
            "model_name": model_name,
            "seed": seed,
            "purpose":
                "single held-out test evaluation",
        },
    )

    inference_start = time.perf_counter()

    test_predictions, test_probabilities = (
        predict_neural_model(
            model=training_result.model,
            X=X_test,
            batch_size=int(
                config["training"][
                    "batch_size"
                ]
            ),
            device=
                training_result.device,
        )
    )

    inference_seconds = (
        time.perf_counter()
        - inference_start
    )

    test_metrics = classification_metrics(
        y_true=prepared.y_test,
        y_predicted=test_predictions,
    )

    prediction_frame = make_prediction_frame(
        row_ids=prepared.test_row_ids,
        y_true=prepared.y_test,
        y_predicted=test_predictions,
        probabilities=test_probabilities,
        class_names=prepared.class_names,
    )

    prediction_frame.to_csv(
        run_directory
        / "test_predictions.csv",
        index=False,
    )

    model_size_bytes = int(
        checkpoint_path.stat().st_size
    )

    completed_utc = utc_now()

    complete_test_guard(
        guard_path=guard_path,
        completed_utc=completed_utc,
    )

    return {
        "completed_utc": completed_utc,
        "model_family": "neural",
        "model_name": model_name,
        "input_feature_count":
            int(X_train.shape[1]),
        "selected_feature_names":
            selected_feature_names,
        "model_seed": model_seed,
        "loader_seed": loader_seed,
        "tree_seed": None,
        "best_epoch":
            int(training_result.best_epoch),
        "epochs_completed":
            int(
                training_result
                .epochs_completed
            ),
        "stopped_early":
            bool(
                training_result
                .stopped_early
            ),
        "validation_metrics":
            training_result
            .validation_metrics,
        "test_metrics": test_metrics,
        "class_weights":
            training_result
            .class_weights.tolist(),
        "training_runtime_seconds":
            float(
                training_result
                .runtime_seconds
            ),
        "test_inference_seconds":
            float(inference_seconds),
        "test_rows":
            int(len(prepared.y_test)),
        "test_rows_per_second":
            float(
                len(prepared.y_test)
                / max(
                    inference_seconds,
                    1e-12,
                )
            ),
        "model_size_bytes":
            model_size_bytes,
        "device":
            training_result.device,
        "mi_metadata": mi_metadata,
        "train_row_ids_sha256":
            prepared.metadata[
                "train_row_ids_sha256"
            ],
        "validation_row_ids_sha256":
            prepared.metadata[
                "validation_row_ids_sha256"
            ],
        "test_row_ids_sha256":
            prepared.metadata[
                "test_row_ids_sha256"
            ],
    }


def evaluate_classical_run(
    config: dict[str, Any],
    record: dict[str, Any],
    seed: int,
    lock_digest: str,
    run_directory: Path,
) -> dict[str, Any]:
    prepared = prepare_dataset(
        config=config,
        dataset_name=record["dataset"],
        task_mode=record["task_mode"],
        seed=seed,
        policy=record["split_policy"],
        save_artifacts=True,
        fail_on_transformed_overlap=False,
    )

    model_name = canonical_baseline_name(
        record["model_name"]
    )

    tree_seed = classical_tree_seed(
        base_seed=seed,
        record=record,
    )

    training_result = (
        fit_classical_model(
            model_name=model_name,
            parameters=
                record["hyperparameters"],
            X_train=prepared.X_train,
            y_train=prepared.y_train,
            X_validation=
                prepared.X_validation,
            y_validation=
                prepared.y_validation,
            number_of_classes=len(
                prepared.class_names
            ),
            tree_seed=tree_seed,
            n_jobs=int(
                config["models"][
                    "classical_n_jobs"
                ]
            ),
        )
    )

    model_path = (
        run_directory
        / "model.joblib"
    )

    joblib.dump(
        training_result.model,
        model_path,
        compress=3,
    )

    guard_path = create_test_guard(
        run_directory=run_directory,
        content={
            "created_utc": utc_now(),
            "status": "started",
            "lock_sha256": lock_digest,
            "dataset": record["dataset"],
            "task_mode":
                record["task_mode"],
            "model_name": model_name,
            "seed": seed,
            "purpose":
                "single held-out test evaluation",
        },
    )

    inference_start = time.perf_counter()

    test_predictions, test_probabilities = (
        predict_classical_model(
            model=training_result.model,
            X=prepared.X_test,
        )
    )

    inference_seconds = (
        time.perf_counter()
        - inference_start
    )

    test_metrics = classification_metrics(
        y_true=prepared.y_test,
        y_predicted=test_predictions,
    )

    prediction_frame = make_prediction_frame(
        row_ids=prepared.test_row_ids,
        y_true=prepared.y_test,
        y_predicted=test_predictions,
        probabilities=test_probabilities,
        class_names=prepared.class_names,
    )

    prediction_frame.to_csv(
        run_directory
        / "test_predictions.csv",
        index=False,
    )

    model_size_bytes = int(
        model_path.stat().st_size
    )

    completed_utc = utc_now()

    complete_test_guard(
        guard_path=guard_path,
        completed_utc=completed_utc,
    )

    return {
        "completed_utc": completed_utc,
        "model_family": "classical",
        "model_name": model_name,
        "input_feature_count":
            int(
                prepared.X_train.shape[1]
            ),
        "selected_feature_names":
            list(prepared.feature_names),
        "model_seed": None,
        "loader_seed": None,
        "tree_seed": tree_seed,
        "best_epoch": None,
        "epochs_completed": None,
        "stopped_early": None,
        "validation_metrics":
            training_result
            .validation_metrics,
        "test_metrics": test_metrics,
        "class_weights":
            training_result
            .class_weights.tolist(),
        "training_runtime_seconds":
            float(
                training_result
                .runtime_seconds
            ),
        "test_inference_seconds":
            float(inference_seconds),
        "test_rows":
            int(len(prepared.y_test)),
        "test_rows_per_second":
            float(
                len(prepared.y_test)
                / max(
                    inference_seconds,
                    1e-12,
                )
            ),
        "model_size_bytes":
            model_size_bytes,
        "device": "cpu",
        "mi_metadata": {
            "mi_manifest_path": None,
            "mi_seed": None,
            "requested_k": None,
            "effective_k": None,
        },
        "train_row_ids_sha256":
            prepared.metadata[
                "train_row_ids_sha256"
            ],
        "validation_row_ids_sha256":
            prepared.metadata[
                "validation_row_ids_sha256"
            ],
        "test_row_ids_sha256":
            prepared.metadata[
                "test_row_ids_sha256"
            ],
    }


def build_summary_row(
    record: dict[str, Any],
    seed: int,
    lock_digest: str,
    result: dict[str, Any],
    run_directory: Path,
) -> dict[str, Any]:
    validation = result[
        "validation_metrics"
    ]

    test = result["test_metrics"]

    return {
        "lock_sha256": lock_digest,
        "dataset": record["dataset"],
        "task_mode":
            record["task_mode"],
        "split_policy":
            record["split_policy"],
        "model_family":
            result["model_family"],
        "model_name":
            result["model_name"],
        "development_candidate_id":
            record["candidate_id"],
        "seed": int(seed),
        "input_feature_count":
            result[
                "input_feature_count"
            ],
        "best_epoch":
            result["best_epoch"],
        "epochs_completed":
            result[
                "epochs_completed"
            ],
        "validation_accuracy":
            validation["accuracy"],
        "validation_balanced_accuracy":
            validation[
                "balanced_accuracy"
            ],
        "validation_macro_f1":
            validation["macro_f1"],
        "test_accuracy":
            test["accuracy"],
        "test_balanced_accuracy":
            test[
                "balanced_accuracy"
            ],
        "test_macro_f1":
            test["macro_f1"],
        "test_weighted_f1":
            test["weighted_f1"],
        "test_macro_precision":
            test["macro_precision"],
        "test_macro_recall":
            test["macro_recall"],
        "training_runtime_seconds":
            result[
                "training_runtime_seconds"
            ],
        "test_inference_seconds":
            result[
                "test_inference_seconds"
            ],
        "test_rows_per_second":
            result[
                "test_rows_per_second"
            ],
        "model_size_bytes":
            result["model_size_bytes"],
        "device": result["device"],
        "status": "completed",
        "test_evaluations_performed": 1,
        "artifact_directory":
            str(run_directory),
        "error": "",
    }


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    lock_path = (
        Path(config["paths"]["artifact_dir"])
        / "manifests"
        / "locked_final_configurations.json"
    )

    if not lock_path.exists():
        raise FileNotFoundError(
            f"Missing configuration lock: {lock_path}"
        )

    lock_manifest = json.loads(
        lock_path.read_text(
            encoding="utf-8"
        )
    )

    lock_digest = verify_lock(
        lock_manifest
    )

    locked_records = filter_records(
        records=lock_manifest[
            "configurations"
        ],
        args=args,
    )

    seeds = [
        int(value)
        for value in lock_manifest[
            "final_seeds"
        ]
    ]

    if args.seed is not None:
        if int(args.seed) not in seeds:
            raise ValueError(
                f"Seed is not locked: {args.seed}"
            )

        seeds = [int(args.seed)]

    jobs = [
        (record, seed)
        for record in locked_records
        for seed in seeds
    ]

    if args.max_runs is not None:
        jobs = jobs[
            :int(args.max_runs)
        ]

    if not jobs:
        raise RuntimeError(
            "No final evaluation jobs match the filters."
        )

    output_directory = summary_directory(
        config=config,
        lock_digest=lock_digest,
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        output_directory
        / "final_run_summary.csv"
    )

    run_status_path = (
        output_directory
        / "final_evaluation_status.json"
    )

    summary_rows: list[
        dict[str, Any]
    ] = []

    completed_now = 0
    skipped_existing = 0
    failed = 0

    print(
        f"Lock SHA-256: {lock_digest}\n"
        f"Locked configurations: "
        f"{len(lock_manifest['configurations'])}\n"
        f"Selected jobs: {len(jobs)}"
    )

    progress = tqdm(
        jobs,
        total=len(jobs),
        desc="Final evaluation",
        unit="run",
        dynamic_ncols=True,
    )

    for run_number, (
        record,
        seed,
    ) in enumerate(
        progress,
        start=1,
    ):
        model_name = canonical_model_name(
            record["model_name"]
        )

        progress.set_postfix(
            dataset=record["dataset"],
            task=record["task_mode"],
            model=model_name,
            seed=seed,
            completed=completed_now,
            skipped=skipped_existing,
            failed=failed,
            refresh=False,
        )

        run_directory = (
            final_run_directory(
                config=config,
                lock_digest=lock_digest,
                record=record,
                seed=seed,
            )
        )

        run_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        manifest_path = (
            run_directory
            / "final_run_manifest.json"
        )

        existing = completed_manifest(
            run_directory=run_directory,
            lock_digest=lock_digest,
        )

        if existing is not None:
            summary_rows.append(
                existing["summary_row"]
            )

            skipped_existing += 1

            print(
                f"[{run_number}/{len(jobs)}] skipped | "
                f"{record['dataset']} | "
                f"{record['task_mode']} | "
                f"{model_name} | seed={seed}"
            )

            write_summary(
                summary_rows,
                summary_path,
            )

            continue

        guard_path = (
            run_directory
            / "test_access_guard.json"
        )

        if guard_path.exists():
            raise RuntimeError(
                "An incomplete final run has already opened "
                f"the test guard: {guard_path}. Manual audit "
                "is required before continuing."
            )

        print(
            f"[{run_number}/{len(jobs)}] running | "
            f"{record['dataset']} | "
            f"{record['task_mode']} | "
            f"{model_name} | seed={seed}"
        )

        start_time = time.perf_counter()

        try:
            if (
                record["model_family"]
                == "neural"
            ):
                result = evaluate_neural_run(
                    config=config,
                    record=record,
                    seed=seed,
                    lock_digest=
                        lock_digest,
                    run_directory=
                        run_directory,
                )
            elif (
                record["model_family"]
                == "classical"
            ):
                result = (
                    evaluate_classical_run(
                        config=config,
                        record=record,
                        seed=seed,
                        lock_digest=
                            lock_digest,
                        run_directory=
                            run_directory,
                    )
                )
            else:
                raise ValueError(
                    "Unknown locked model family: "
                    f"{record['model_family']}"
                )

            total_runtime_seconds = (
                time.perf_counter()
                - start_time
            )

            summary_row = build_summary_row(
                record=record,
                seed=seed,
                lock_digest=lock_digest,
                result=result,
                run_directory=run_directory,
            )

            summary_row[
                "total_runtime_seconds"
            ] = total_runtime_seconds

            final_manifest = {
                "generated_utc":
                    result["completed_utc"],
                "status": "completed",
                "lock_sha256":
                    lock_digest,
                "model_family":
                    result["model_family"],
                "dataset":
                    record["dataset"],
                "task_mode":
                    record["task_mode"],
                "split_policy":
                    record["split_policy"],
                "model_name":
                    result["model_name"],
                "development_candidate_id":
                    record["candidate_id"],
                "locked_hyperparameters":
                    record[
                        "hyperparameters"
                    ],
                "seed": seed,
                "input_feature_count":
                    result[
                        "input_feature_count"
                    ],
                "selected_feature_names":
                    result[
                        "selected_feature_names"
                    ],
                "model_seed":
                    result["model_seed"],
                "loader_seed":
                    result["loader_seed"],
                "tree_seed":
                    result["tree_seed"],
                "best_epoch":
                    result["best_epoch"],
                "epochs_completed":
                    result[
                        "epochs_completed"
                    ],
                "stopped_early":
                    result[
                        "stopped_early"
                    ],
                "class_weights":
                    result[
                        "class_weights"
                    ],
                "validation_metrics":
                    result[
                        "validation_metrics"
                    ],
                "test_metrics":
                    result["test_metrics"],
                "training_runtime_seconds":
                    result[
                        "training_runtime_seconds"
                    ],
                "test_inference_seconds":
                    result[
                        "test_inference_seconds"
                    ],
                "test_rows":
                    result["test_rows"],
                "test_rows_per_second":
                    result[
                        "test_rows_per_second"
                    ],
                "model_size_bytes":
                    result[
                        "model_size_bytes"
                    ],
                "device":
                    result["device"],
                "mi_metadata":
                    result["mi_metadata"],
                "train_row_ids_sha256":
                    result[
                        "train_row_ids_sha256"
                    ],
                "validation_row_ids_sha256":
                    result[
                        "validation_row_ids_sha256"
                    ],
                "test_row_ids_sha256":
                    result[
                        "test_row_ids_sha256"
                    ],
                "configuration_selection_scope":
                    "development_validation_only",
                "test_used_for_selection":
                    False,
                "test_evaluations_performed":
                    1,
                "summary_row":
                    summary_row,
            }

            write_json_atomic(
                manifest_path,
                final_manifest,
            )

            summary_rows.append(
                summary_row
            )

            completed_now += 1

            print(
                "     completed | "
                f"test macro-F1="
                f"{result['test_metrics']['macro_f1']:.6f} | "
                f"test balanced accuracy="
                f"{result['test_metrics']['balanced_accuracy']:.6f}"
            )

        except Exception as error:
            failed += 1

            failure_manifest = {
                "generated_utc":
                    utc_now(),
                "status": "failed",
                "lock_sha256":
                    lock_digest,
                "dataset":
                    record["dataset"],
                "task_mode":
                    record["task_mode"],
                "model_name":
                    model_name,
                "seed": seed,
                "test_guard_exists":
                    guard_path.exists(),
                "error": repr(error),
            }

            write_json_atomic(
                run_directory
                / "failure_manifest.json",
                failure_manifest,
            )

            print(
                f"     failed: {error}"
            )

            if guard_path.exists():
                raise RuntimeError(
                    "A failure occurred after the test-access "
                    "guard was created. Execution stopped to "
                    "prevent an automatic second test evaluation."
                ) from error

        finally:
            write_summary(
                summary_rows,
                summary_path,
            )

            write_json_atomic(
                run_status_path,
                {
                    "updated_utc":
                        utc_now(),
                    "lock_sha256":
                        lock_digest,
                    "selected_jobs":
                        len(jobs),
                    "completed_now":
                        completed_now,
                    "skipped_existing":
                        skipped_existing,
                    "failed":
                        failed,
                    "summary_path":
                        str(summary_path),
                },
            )

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(
        "\nFinal evaluation stage finished.\n"
        f"Completed now: {completed_now}\n"
        f"Skipped existing: {skipped_existing}\n"
        f"Failed: {failed}\n"
        f"Summary: {summary_path}"
    )

    if failed:
        raise RuntimeError(
            "One or more final evaluation runs failed."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())