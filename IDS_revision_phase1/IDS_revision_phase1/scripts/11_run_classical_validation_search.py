from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from ids_revision.data.preprocessing import prepare_dataset
from ids_revision.models.classical import (
    canonical_baseline_name,
    fit_classical_model,
    predict_classical_model,
)
from ids_revision.utils.config import load_config
from ids_revision.utils.seeding import derive_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run restart-safe classical-baseline validation "
            "search without accessing test data."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )

    parser.add_argument(
        "--dataset",
        required=True,
    )

    parser.add_argument(
        "--task",
        required=True,
        choices=["binary", "multiclass"],
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--policy",
        default=None,
    )

    parser.add_argument(
        "--model",
        default=None,
        help="Optional RandomForest or XGBoost filter.",
    )

    parser.add_argument(
        "--max-candidates",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def stable_identifier(
    payload: dict[str, Any],
) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(
        encoded
    ).hexdigest()[:16]


def expand_grid(
    grid: dict[str, list[Any]],
) -> list[dict[str, Any]]:
    keys = list(grid)

    values = [
        list(grid[key])
        for key in keys
    ]

    return [
        dict(zip(keys, combination))
        for combination
        in itertools.product(*values)
    ]


def build_candidate_grid(
    config: dict[str, Any],
    dataset_name: str,
    task_mode: str,
    seed: int,
    policy: str,
    model_filter: str | None,
) -> list[dict[str, Any]]:
    configured_models = [
        canonical_baseline_name(value)
        for value in config["models"][
            "classical_baselines"
        ]
    ]

    if model_filter is not None:
        requested_model = (
            canonical_baseline_name(
                model_filter
            )
        )

        if requested_model not in configured_models:
            raise ValueError(
                f"Baseline is not enabled: {model_filter}"
            )

        configured_models = [
            requested_model
        ]

    candidates: list[dict[str, Any]] = []

    for model_name in configured_models:
        grid_name = (
            "random_forest_grid"
            if model_name == "RandomForest"
            else "xgboost_grid"
        )

        parameter_grid = expand_grid(
            config["models"][grid_name]
        )

        for parameters in parameter_grid:
            candidate_core = {
                "dataset": dataset_name,
                "task_mode": task_mode,
                "seed": int(seed),
                "policy": policy,
                "model_name": model_name,
                "parameters": parameters,
            }

            candidates.append({
                **candidate_core,
                "candidate_id":
                    stable_identifier(
                        candidate_core
                    ),
            })

    return candidates


def candidate_tree_seed(
    candidate: dict[str, Any],
) -> int:
    # All hyperparameter candidates within the same model
    # family share the same deterministic seed. This reduces
    # selection noise and enables a fair parameter comparison.
    return derive_seed(
        int(candidate["seed"]),
        candidate["dataset"],
        candidate["task_mode"],
        candidate["policy"],
        candidate["model_name"],
        "classical_validation_search",
    )


def artifact_directory(
    config: dict[str, Any],
    candidate: dict[str, Any],
) -> Path:
    return (
        Path(config["paths"]["artifact_dir"])
        / "models"
        / "classical_validation_search"
        / candidate["policy"]
        / candidate["dataset"]
        / candidate["task_mode"]
        / f"development_seed_{candidate['seed']}"
        / candidate["candidate_id"]
    )


def summary_directory(
    config: dict[str, Any],
    dataset_name: str,
    task_mode: str,
    seed: int,
    policy: str,
) -> Path:
    return (
        Path(config["paths"]["output_dir"])
        / "validation_search"
        / "classical"
        / policy
        / dataset_name
        / task_mode
        / f"development_seed_{seed}"
    )


def completed_manifest(
    manifest_path: Path,
) -> dict[str, Any] | None:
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

    required_files = [
        manifest_path.parent / "model.joblib",
        manifest_path.parent
        / "validation_predictions.csv",
    ]

    if not all(
        path.exists()
        for path in required_files
    ):
        return None

    return manifest


def make_prediction_frame(
    row_ids: np.ndarray,
    y_true: np.ndarray,
    y_predicted: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    frame = pd.DataFrame({
        "clean_row_id": row_ids,
        "true_label": y_true,
        "predicted_label": y_predicted,
    })

    for class_index in range(
        probabilities.shape[1]
    ):
        class_name = (
            class_names[class_index]
            if class_index < len(class_names)
            else str(class_index)
        )

        safe_name = (
            str(class_name)
            .replace(" ", "_")
            .replace("/", "_")
        )

        frame[
            f"probability_{class_index}_{safe_name}"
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
                "model_name",
                "candidate_id",
            ],
            kind="stable",
        )

    summary.to_csv(
        path,
        index=False,
    )


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    dataset_name = str(args.dataset)

    if dataset_name not in config["datasets"]:
        raise KeyError(
            f"Unknown dataset: {dataset_name}"
        )

    development_seed = int(
        config["selection"][
            "development_seed"
        ]
    )

    seed = (
        development_seed
        if args.seed is None
        else int(args.seed)
    )

    if seed != development_seed:
        raise ValueError(
            "Classical validation search must use "
            f"development seed {development_seed}."
        )

    policy = (
        str(
            config["selection"][
                "primary_policy"
            ]
        )
        if args.policy is None
        else str(args.policy)
    )

    candidates = build_candidate_grid(
        config=config,
        dataset_name=dataset_name,
        task_mode=args.task,
        seed=seed,
        policy=policy,
        model_filter=args.model,
    )

    if args.max_candidates is not None:
        candidates = candidates[
            :int(args.max_candidates)
        ]

    print(
        f"Dataset: {dataset_name}\n"
        f"Task: {args.task}\n"
        f"Development seed: {seed}\n"
        f"Policy: {policy}\n"
        f"Candidates: {len(candidates)}"
    )

    prepared = prepare_dataset(
        config=config,
        dataset_name=dataset_name,
        task_mode=args.task,
        seed=seed,
        policy=policy,
        save_artifacts=False,
        fail_on_transformed_overlap=False,
    )

    number_of_classes = len(
        prepared.class_names
    )

    output_directory = summary_directory(
        config=config,
        dataset_name=dataset_name,
        task_mode=args.task,
        seed=seed,
        policy=policy,
    )

    summary_path = (
        output_directory
        / "candidate_summary.csv"
    )

    summary_rows: list[dict[str, Any]] = []
    completed_count = 0
    skipped_count = 0
    failed_count = 0

    progress = tqdm(
        candidates,
        total=len(candidates),
        desc=f"{dataset_name}/{args.task}",
        unit="candidate",
        dynamic_ncols=True,
    )

    for candidate_number, candidate in enumerate(
        progress,
        start=1,
    ):
        progress.set_postfix(
            model=candidate["model_name"],
            completed=completed_count,
            skipped=skipped_count,
            failed=failed_count,
            refresh=False,
        )

        candidate_directory = artifact_directory(
            config=config,
            candidate=candidate,
        )

        manifest_path = (
            candidate_directory
            / "candidate_manifest.json"
        )

        existing = (
            None
            if args.overwrite
            else completed_manifest(
                manifest_path
            )
        )

        if existing is not None:
            summary_rows.append(
                existing["summary_row"]
            )

            skipped_count += 1

            print(
                f"[{candidate_number}/"
                f"{len(candidates)}] skipped "
                f"{candidate['candidate_id']} | "
                f"{candidate['model_name']}"
            )

            write_summary(
                summary_rows,
                summary_path,
            )

            continue

        candidate_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        print(
            f"[{candidate_number}/"
            f"{len(candidates)}] training "
            f"{candidate['candidate_id']} | "
            f"{candidate['model_name']} | "
            f"{candidate['parameters']}"
        )

        start_time = time.perf_counter()

        try:
            tree_seed = candidate_tree_seed(
                candidate
            )

            training_result = (
                fit_classical_model(
                    model_name=
                        candidate["model_name"],
                    parameters=
                        candidate["parameters"],
                    X_train=
                        prepared.X_train,
                    y_train=
                        prepared.y_train,
                    X_validation=
                        prepared.X_validation,
                    y_validation=
                        prepared.y_validation,
                    number_of_classes=
                        number_of_classes,
                    tree_seed=tree_seed,
                    n_jobs=int(
                        config["models"][
                            "classical_n_jobs"
                        ]
                    ),
                )
            )

            (
                validation_predictions,
                validation_probabilities,
            ) = predict_classical_model(
                model=
                    training_result.model,
                X=
                    prepared.X_validation,
            )

            candidate_model_path = (
                candidate_directory
                / "model.joblib"
            )

            joblib.dump(
                training_result.model,
                candidate_model_path,
                compress=3,
            )

            model_size_bytes = int(
                candidate_model_path.stat().st_size
            )

            prediction_frame = (
                make_prediction_frame(
                    row_ids=
                        prepared
                        .validation_row_ids,
                    y_true=
                        prepared.y_validation,
                    y_predicted=
                        validation_predictions,
                    probabilities=
                        validation_probabilities,
                    class_names=
                        prepared.class_names,
                )
            )

            prediction_frame.to_csv(
                candidate_directory
                / "validation_predictions.csv",
                index=False,
            )

            total_runtime = (
                time.perf_counter()
                - start_time
            )

            metrics = (
                training_result
                .validation_metrics
            )

            summary_row = {
                "candidate_id":
                    candidate["candidate_id"],
                "dataset":
                    dataset_name,
                "task_mode":
                    args.task,
                "development_seed":
                    seed,
                "policy":
                    policy,
                "model_name":
                    candidate["model_name"],
                "parameters_json":
                    json.dumps(
                        candidate["parameters"],
                        sort_keys=True,
                    ),
                "tree_seed":
                    tree_seed,
                "input_feature_count":
                    prepared.X_train.shape[1],
                "training_rows":
                    len(prepared.y_train),
                "validation_rows":
                    len(
                        prepared.y_validation
                    ),
                "validation_accuracy":
                    metrics["accuracy"],
                "validation_balanced_accuracy":
                    metrics[
                        "balanced_accuracy"
                    ],
                "validation_macro_f1":
                    metrics["macro_f1"],
                "validation_weighted_f1":
                    metrics["weighted_f1"],
                "validation_macro_precision":
                    metrics[
                        "macro_precision"
                    ],
                "validation_macro_recall":
                    metrics["macro_recall"],
                "fit_runtime_seconds":
                    training_result
                    .runtime_seconds,
                "total_runtime_seconds":
                    total_runtime,
                "model_size_bytes":
                    model_size_bytes,
                "status":
                    "completed",
                "test_metrics_computed":
                    False,
                "artifact_directory":
                    str(
                        candidate_directory
                    ),
                "error":
                    "",
            }

            manifest = {
                "generated_utc":
                    utc_now(),
                "status":
                    "completed",
                "candidate":
                    candidate,
                "tree_seed":
                    tree_seed,
                "training_rows":
                    len(prepared.y_train),
                "validation_rows":
                    len(
                        prepared.y_validation
                    ),
                "train_row_ids_sha256":
                    prepared.metadata[
                        "train_row_ids_sha256"
                    ],
                "validation_row_ids_sha256":
                    prepared.metadata[
                        "validation_row_ids_sha256"
                    ],
                "preprocessor_fit_scope":
                    "training_only",
                "class_weight_scope":
                    "training_only",
                "candidate_selection_metric":
                    "validation_macro_f1",
                "test_metrics_computed":
                    False,
                "validation_metrics":
                    metrics,
                "class_weights":
                    training_result
                    .class_weights
                    .tolist(),
                "model_size_bytes":
                    model_size_bytes,
                "summary_row":
                    summary_row,
            }

            manifest_path.write_text(
                json.dumps(
                    manifest,
                    indent=2,
                ),
                encoding="utf-8",
            )

            summary_rows.append(
                summary_row
            )

            completed_count += 1

            print(
                "     completed | "
                f"macro-F1="
                f"{metrics['macro_f1']:.6f} | "
                f"balanced accuracy="
                f"{metrics['balanced_accuracy']:.6f}"
            )

        except Exception as error:
            failed_count += 1

            total_runtime = (
                time.perf_counter()
                - start_time
            )

            failure_row = {
                "candidate_id":
                    candidate["candidate_id"],
                "dataset":
                    dataset_name,
                "task_mode":
                    args.task,
                "development_seed":
                    seed,
                "policy":
                    policy,
                "model_name":
                    candidate["model_name"],
                "parameters_json":
                    json.dumps(
                        candidate["parameters"],
                        sort_keys=True,
                    ),
                "tree_seed":
                    np.nan,
                "input_feature_count":
                    prepared.X_train.shape[1],
                "training_rows":
                    len(prepared.y_train),
                "validation_rows":
                    len(
                        prepared.y_validation
                    ),
                "validation_accuracy":
                    np.nan,
                "validation_balanced_accuracy":
                    np.nan,
                "validation_macro_f1":
                    np.nan,
                "validation_weighted_f1":
                    np.nan,
                "validation_macro_precision":
                    np.nan,
                "validation_macro_recall":
                    np.nan,
                "fit_runtime_seconds":
                    np.nan,
                "total_runtime_seconds":
                    total_runtime,
                "model_size_bytes":
                    np.nan,
                "status":
                    "failed",
                "test_metrics_computed":
                    False,
                "artifact_directory":
                    str(
                        candidate_directory
                    ),
                "error":
                    repr(error),
            }

            manifest_path.write_text(
                json.dumps(
                    {
                        "generated_utc":
                            utc_now(),
                        "status":
                            "failed",
                        "candidate":
                            candidate,
                        "test_metrics_computed":
                            False,
                        "error":
                            repr(error),
                        "summary_row":
                            failure_row,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            summary_rows.append(
                failure_row
            )

            print(
                f"     failed: {error}"
            )

        finally:
            write_summary(
                summary_rows,
                summary_path,
            )

            gc.collect()

    run_manifest = {
        "generated_utc":
            utc_now(),
        "dataset":
            dataset_name,
        "task_mode":
            args.task,
        "development_seed":
            seed,
        "policy":
            policy,
        "candidate_count":
            len(candidates),
        "completed_in_this_run":
            completed_count,
        "skipped_completed":
            skipped_count,
        "failed":
            failed_count,
        "summary_path":
            str(summary_path),
        "test_metrics_computed":
            False,
    }

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        output_directory
        / "run_manifest.json"
    ).write_text(
        json.dumps(
            run_manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\nClassical validation search finished.\n"
        f"Completed now: {completed_count}\n"
        f"Skipped existing: {skipped_count}\n"
        f"Failed: {failed_count}\n"
        f"Summary: {summary_path}"
    )

    if failed_count:
        raise RuntimeError(
            "One or more classical candidates failed."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())