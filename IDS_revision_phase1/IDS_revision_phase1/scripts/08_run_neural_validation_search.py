from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from ids_revision.data.preprocessing import prepare_dataset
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run restart-safe neural validation candidates. "
            "No test metrics are computed."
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
        "--variant",
        default=None,
        help=(
            "Optional single variant, for example MLP, "
            "SHAT, SHAT_MI, SHAT_CA, or SHAT_CA_MI."
        ),
    )

    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--mi-k",
        type=int,
        default=None,
        help=(
            "Optional requested or effective MI feature count."
        ),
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


def load_mi_manifest(
    config: dict[str, Any],
    dataset_name: str,
    task_mode: str,
    seed: int,
    policy: str,
) -> dict[str, Any]:
    path = (
        Path(config["paths"]["artifact_dir"])
        / "feature_selection"
        / "mutual_information"
        / policy
        / dataset_name
        / task_mode
        / f"seed_{seed}"
        / "mi_manifest.json"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Missing MI manifest: {path}"
        )

    manifest = json.loads(
        path.read_text(encoding="utf-8")
    )

    if manifest.get("fit_scope") != "training_only":
        raise RuntimeError(
            "MI manifest is not training-only."
        )

    return manifest


def canonical_mi_selections(
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    selections = []

    for selection in manifest["selections"]:
        if bool(
            selection["is_duplicate_effective_k"]
        ):
            continue

        selections.append(selection)

    if not selections:
        raise RuntimeError(
            "No canonical MI selections were found."
        )

    return selections


def filter_mi_selections(
    selections: list[dict[str, Any]],
    requested_value: int | None,
) -> list[dict[str, Any]]:
    if requested_value is None:
        return selections

    requested_value = int(requested_value)

    exact_requested = [
        selection
        for selection in selections
        if int(selection["requested_k"])
        == requested_value
    ]

    if exact_requested:
        return exact_requested

    exact_effective = [
        selection
        for selection in selections
        if int(selection["effective_k"])
        == requested_value
    ]

    if len(exact_effective) == 1:
        return exact_effective

    raise ValueError(
        f"No unique canonical MI selection matches "
        f"k={requested_value}."
    )


def seed_family(
    canonical_variant: str,
) -> str:
    if canonical_variant == "MLP":
        return "MLP"

    if "CA" in canonical_variant:
        return "SHAT_CA"

    return "SHAT"


def build_candidate_grid(
    config: dict[str, Any],
    dataset_name: str,
    task_mode: str,
    seed: int,
    policy: str,
    variant_filter: str | None,
    hidden_dim_filter: int | None,
    mi_k_filter: int | None,
) -> list[dict[str, Any]]:
    configured_variants = list(
        config["models"]["neural_variants"]
    )

    if variant_filter is not None:
        requested_variant = canonical_variant_name(
            variant_filter
        )

        configured_variants = [
            variant
            for variant in configured_variants
            if canonical_variant_name(variant)
            == requested_variant
        ]

        if not configured_variants:
            raise ValueError(
                f"Variant is not enabled: {variant_filter}"
            )

    hidden_dims = [
        int(value)
        for value in config["models"]["hidden_dims"]
    ]

    if hidden_dim_filter is not None:
        if int(hidden_dim_filter) not in hidden_dims:
            raise ValueError(
                f"Hidden dimension is not configured: "
                f"{hidden_dim_filter}"
            )

        hidden_dims = [int(hidden_dim_filter)]

    mi_manifest = None
    mi_selections: list[dict[str, Any]] = []

    if any(
        variant_uses_mi(variant)
        for variant in configured_variants
    ):
        mi_manifest = load_mi_manifest(
            config=config,
            dataset_name=dataset_name,
            task_mode=task_mode,
            seed=seed,
            policy=policy,
        )

        mi_selections = filter_mi_selections(
            selections=canonical_mi_selections(
                mi_manifest
            ),
            requested_value=mi_k_filter,
        )
    elif mi_k_filter is not None:
        raise ValueError(
            "--mi-k can only be used with an MI variant."
        )

    candidates: list[dict[str, Any]] = []

    for configured_variant in configured_variants:
        canonical_variant = canonical_variant_name(
            configured_variant
        )

        uses_mi = variant_uses_mi(
            canonical_variant
        )

        feature_options: list[
            dict[str, Any] | None
        ] = (
            mi_selections
            if uses_mi
            else [None]
        )

        for hidden_dim in hidden_dims:
            for feature_selection in feature_options:
                if feature_selection is None:
                    requested_k = None
                    effective_k = None
                    selected_indices = None
                    selected_feature_names = None
                else:
                    requested_k = int(
                        feature_selection["requested_k"]
                    )
                    effective_k = int(
                        feature_selection["effective_k"]
                    )
                    selected_indices = [
                        int(value)
                        for value in feature_selection[
                            "selected_indices"
                        ]
                    ]
                    selected_feature_names = [
                        str(value)
                        for value in feature_selection[
                            "selected_feature_names"
                        ]
                    ]

                candidate_core = {
                    "dataset": dataset_name,
                    "task_mode": task_mode,
                    "seed": int(seed),
                    "policy": policy,
                    "variant": canonical_variant,
                    "hidden_dim": int(hidden_dim),
                    "requested_k": requested_k,
                    "effective_k": effective_k,
                }

                candidates.append({
                    **candidate_core,
                    "candidate_id":
                        stable_identifier(
                            candidate_core
                        ),
                    "selected_indices":
                        selected_indices,
                    "selected_feature_names":
                        selected_feature_names,
                    "mi_manifest_feature_count": (
                        int(
                            mi_manifest[
                                "number_of_features"
                            ]
                        )
                        if uses_mi
                        else None
                    ),
                })

    return candidates


def candidate_seed_values(
    candidate: dict[str, Any],
) -> tuple[int, int]:
    family = seed_family(
        candidate["variant"]
    )

    common_parts = (
        candidate["dataset"],
        candidate["task_mode"],
        candidate["policy"],
        family,
        candidate["hidden_dim"],
    )

    model_seed = derive_seed(
        int(candidate["seed"]),
        *common_parts,
        "model",
    )

    loader_seed = derive_seed(
        int(candidate["seed"]),
        *common_parts,
        "loader",
    )

    return model_seed, loader_seed


def candidate_artifact_directory(
    config: dict[str, Any],
    candidate: dict[str, Any],
) -> Path:
    return (
        Path(config["paths"]["artifact_dir"])
        / "models"
        / "neural_validation_search"
        / candidate["policy"]
        / candidate["dataset"]
        / candidate["task_mode"]
        / f"development_seed_{candidate['seed']}"
        / candidate["candidate_id"]
    )


def candidate_summary_directory(
    config: dict[str, Any],
    dataset_name: str,
    task_mode: str,
    seed: int,
    policy: str,
) -> Path:
    return (
        Path(config["paths"]["output_dir"])
        / "validation_search"
        / "neural"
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
        manifest_path.parent
        / "model_checkpoint.pt",
        manifest_path.parent
        / "training_history.csv",
        manifest_path.parent
        / "validation_predictions.csv",
    ]

    if not all(
        path.exists()
        for path in required_files
    ):
        return None

    return manifest


def write_summary(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = pd.DataFrame(rows)

    if not summary.empty:
        summary = summary.sort_values(
            [
                "variant",
                "hidden_dim",
                "effective_k",
                "candidate_id",
            ],
            kind="stable",
            na_position="last",
        )

    summary.to_csv(
        output_path,
        index=False,
    )


def make_validation_predictions(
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

        safe_class_name = (
            str(class_name)
            .replace(" ", "_")
            .replace("/", "_")
        )

        frame[
            f"probability_{class_index}_"
            f"{safe_class_name}"
        ] = probabilities[:, class_index]

    return frame


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    dataset_name = str(args.dataset)

    if dataset_name not in config["datasets"]:
        raise KeyError(
            f"Unknown dataset: {dataset_name}"
        )

    development_seed = int(
        config["selection"]["development_seed"]
    )

    seed = (
        development_seed
        if args.seed is None
        else int(args.seed)
    )

    if seed != development_seed:
        raise ValueError(
            "Validation search must use the configured "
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

    if (
        config["selection"][
            "candidate_selection_metric"
        ]
        != "validation_macro_f1"
    ):
        raise ValueError(
            "Candidate selection must use "
            "validation_macro_f1."
        )

    candidates = build_candidate_grid(
        config=config,
        dataset_name=dataset_name,
        task_mode=args.task,
        seed=seed,
        policy=policy,
        variant_filter=args.variant,
        hidden_dim_filter=args.hidden_dim,
        mi_k_filter=args.mi_k,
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

    summary_directory = (
        candidate_summary_directory(
            config=config,
            dataset_name=dataset_name,
            task_mode=args.task,
            seed=seed,
            policy=policy,
        )
    )

    summary_path = (
        summary_directory
        / "candidate_summary.csv"
    )

    summary_rows: list[dict[str, Any]] = []
    failed_candidates = 0
    completed_candidates = 0
    skipped_candidates = 0

    progress = tqdm(
        candidates,
        total=len(candidates),
        desc=f"{dataset_name}/{args.task}",
        unit="candidate",
        dynamic_ncols=True,
        leave=True,
    )

    for candidate_number, candidate in enumerate(
        progress,
        start=1,
    ):
        progress.set_postfix(
            variant=candidate["variant"],
            hidden=candidate["hidden_dim"],
            k=(
                candidate["effective_k"]
                if candidate["effective_k"] is not None
                else "all"
            ),
            completed=completed_candidates,
            skipped=skipped_candidates,
            failed=failed_candidates,
            refresh=False,
        )
        artifact_directory = (
            candidate_artifact_directory(
                config=config,
                candidate=candidate,
            )
        )

        manifest_path = (
            artifact_directory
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

            skipped_candidates += 1

            print(
                f"[{candidate_number}/"
                f"{len(candidates)}] skipped "
                f"{candidate['candidate_id']} | "
                f"{candidate['variant']} | "
                f"h={candidate['hidden_dim']} | "
                f"k={candidate['effective_k']}"
            )

            write_summary(
                rows=summary_rows,
                output_path=summary_path,
            )

            continue

        artifact_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        start_time = time.perf_counter()

        print(
            f"[{candidate_number}/"
            f"{len(candidates)}] training "
            f"{candidate['candidate_id']} | "
            f"{candidate['variant']} | "
            f"h={candidate['hidden_dim']} | "
            f"k={candidate['effective_k']}"
        )

        try:
            if candidate[
                "selected_indices"
            ] is None:
                selected_indices = np.arange(
                    prepared.X_train.shape[1],
                    dtype=np.int64,
                )

                selected_feature_names = list(
                    prepared.feature_names
                )
            else:
                selected_indices = np.asarray(
                    candidate[
                        "selected_indices"
                    ],
                    dtype=np.int64,
                )

                selected_feature_names = list(
                    candidate[
                        "selected_feature_names"
                    ]
                )

            X_train = np.ascontiguousarray(
                prepared.X_train[
                    :,
                    selected_indices,
                ],
                dtype=np.float32,
            )

            X_validation = (
                np.ascontiguousarray(
                    prepared.X_validation[
                        :,
                        selected_indices,
                    ],
                    dtype=np.float32,
                )
            )

            if (
                X_train.shape[1]
                != len(selected_feature_names)
            ):
                raise RuntimeError(
                    "Selected feature-name count does not "
                    "match the selected matrix width."
                )

            model_seed, loader_seed = (
                candidate_seed_values(
                    candidate
                )
            )

            seed_everything(
                model_seed,
                deterministic=True,
            )

            model, model_specification = (
                build_neural_model(
                    variant=candidate["variant"],
                    input_dim=X_train.shape[1],
                    number_of_classes=
                        number_of_classes,
                    hidden_dim=
                        candidate["hidden_dim"],
                    dropout=float(
                        config["models"][
                            "dropout"
                        ]
                    ),
                    channel_reduction=int(
                        config["models"][
                            "channel_reduction"
                        ]
                    ),
                )
            )

            training_result = (
                train_neural_model(
                    model=model,
                    X_train=X_train,
                    y_train=prepared.y_train,
                    X_validation=X_validation,
                    y_validation=
                        prepared.y_validation,
                    number_of_classes=
                        number_of_classes,
                    model_seed=model_seed,
                    loader_seed=loader_seed,
                    training_config=
                        config["training"],
                )
            )

            (
                validation_predictions,
                validation_probabilities,
            ) = predict_neural_model(
                model=training_result.model,
                X=X_validation,
                batch_size=int(
                    config["training"][
                        "batch_size"
                    ]
                ),
                device=
                    training_result.device,
            )

            recomputed_metrics = (
                classification_metrics(
                    y_true=
                        prepared.y_validation,
                    y_predicted=
                        validation_predictions,
                )
            )

            validation_metrics = {
                "validation_accuracy":
                    recomputed_metrics[
                        "accuracy"
                    ],
                "validation_balanced_accuracy":
                    recomputed_metrics[
                        "balanced_accuracy"
                    ],
                "validation_macro_f1":
                    recomputed_metrics[
                        "macro_f1"
                    ],
                "validation_weighted_f1":
                    recomputed_metrics[
                        "weighted_f1"
                    ],
                "validation_macro_precision":
                    recomputed_metrics[
                        "macro_precision"
                    ],
                "validation_macro_recall":
                    recomputed_metrics[
                        "macro_recall"
                    ],
                "validation_loss":
                    training_result
                    .validation_metrics[
                        "validation_loss"
                    ],
            }

            runtime_seconds = (
                time.perf_counter()
                - start_time
            )

            summary_row = {
                "candidate_id":
                    candidate[
                        "candidate_id"
                    ],
                "dataset":
                    dataset_name,
                "task_mode":
                    args.task,
                "development_seed":
                    seed,
                "policy":
                    policy,
                "variant":
                    candidate["variant"],
                "hidden_dim":
                    int(
                        candidate[
                            "hidden_dim"
                        ]
                    ),
                "requested_k":
                    candidate[
                        "requested_k"
                    ],
                "effective_k":
                    candidate[
                        "effective_k"
                    ],
                "input_feature_count":
                    int(X_train.shape[1]),
                "trainable_parameters":
                    int(
                        model_specification
                        .trainable_parameters
                    ),
                "model_seed":
                    model_seed,
                "loader_seed":
                    loader_seed,
                "best_epoch":
                    int(
                        training_result
                        .best_epoch
                    ),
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
                "runtime_seconds":
                    float(
                        runtime_seconds
                    ),
                "device":
                    training_result.device,
                **validation_metrics,
                "status":
                    "completed",
                "test_metrics_computed":
                    False,
                "artifact_directory":
                    str(
                        artifact_directory
                    ),
                "error":
                    "",
            }

            checkpoint = {
                "candidate_id":
                    candidate[
                        "candidate_id"
                    ],
                "model_specification":
                    model_specification
                    .to_dict(),
                "model_state_dict": {
                    key: value.detach()
                    .cpu()
                    .clone()
                    for key, value
                    in training_result
                    .model
                    .state_dict()
                    .items()
                },
                "selected_indices":
                    selected_indices.tolist(),
                "selected_feature_names":
                    selected_feature_names,
                "class_names":
                    prepared.class_names,
                "model_seed":
                    model_seed,
                "loader_seed":
                    loader_seed,
                "best_epoch":
                    training_result
                    .best_epoch,
                "validation_metrics":
                    validation_metrics,
                "test_metrics_computed":
                    False,
            }

            torch.save(
                checkpoint,
                artifact_directory
                / "model_checkpoint.pt",
            )

            training_result.history.to_csv(
                artifact_directory
                / "training_history.csv",
                index=False,
            )

            prediction_frame = (
                make_validation_predictions(
                    row_ids=
                        prepared
                        .validation_row_ids,
                    y_true=
                        prepared
                        .y_validation,
                    y_predicted=
                        validation_predictions,
                    probabilities=
                        validation_probabilities,
                    class_names=
                        prepared.class_names,
                )
            )

            prediction_frame.to_csv(
                artifact_directory
                / "validation_predictions.csv",
                index=False,
            )

            manifest = {
                "generated_utc":
                    utc_now(),
                "status":
                    "completed",
                "candidate":
                    candidate,
                "model_specification":
                    model_specification
                    .to_dict(),
                "model_seed":
                    model_seed,
                "loader_seed":
                    loader_seed,
                "seed_family":
                    seed_family(
                        candidate["variant"]
                    ),
                "selected_feature_names":
                    selected_feature_names,
                "selected_feature_count":
                    len(
                        selected_feature_names
                    ),
                "training_rows":
                    len(
                        prepared.y_train
                    ),
                "validation_rows":
                    len(
                        prepared
                        .y_validation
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
                "mi_fit_scope": (
                    "training_only"
                    if variant_uses_mi(
                        candidate["variant"]
                    )
                    else "not_applicable"
                ),
                "class_weight_scope":
                    "training_only",
                "checkpoint_selection_metric":
                    "validation_loss",
                "candidate_selection_metric":
                    "validation_macro_f1",
                "test_metrics_computed":
                    False,
                "validation_metrics":
                    validation_metrics,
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

            completed_candidates += 1

            print(
                "     completed | "
                f"macro-F1="
                f"{validation_metrics['validation_macro_f1']:.6f} | "
                f"balanced accuracy="
                f"{validation_metrics['validation_balanced_accuracy']:.6f} | "
                f"best epoch="
                f"{training_result.best_epoch}"
            )

        except Exception as error:
            runtime_seconds = (
                time.perf_counter()
                - start_time
            )

            failed_candidates += 1

            failure_row = {
                "candidate_id":
                    candidate[
                        "candidate_id"
                    ],
                "dataset":
                    dataset_name,
                "task_mode":
                    args.task,
                "development_seed":
                    seed,
                "policy":
                    policy,
                "variant":
                    candidate["variant"],
                "hidden_dim":
                    candidate[
                        "hidden_dim"
                    ],
                "requested_k":
                    candidate[
                        "requested_k"
                    ],
                "effective_k":
                    candidate[
                        "effective_k"
                    ],
                "input_feature_count":
                    np.nan,
                "trainable_parameters":
                    np.nan,
                "model_seed":
                    np.nan,
                "loader_seed":
                    np.nan,
                "best_epoch":
                    np.nan,
                "epochs_completed":
                    np.nan,
                "stopped_early":
                    np.nan,
                "runtime_seconds":
                    runtime_seconds,
                "device":
                    "",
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
                "validation_loss":
                    np.nan,
                "status":
                    "failed",
                "test_metrics_computed":
                    False,
                "artifact_directory":
                    str(
                        artifact_directory
                    ),
                "error":
                    repr(error),
            }

            failure_manifest = {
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
            }

            manifest_path.write_text(
                json.dumps(
                    failure_manifest,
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
                rows=summary_rows,
                output_path=summary_path,
            )

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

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
            completed_candidates,
        "skipped_completed":
            skipped_candidates,
        "failed":
            failed_candidates,
        "summary_path":
            str(summary_path),
        "test_metrics_computed":
            False,
    }

    (
        summary_directory
        / "run_manifest.json"
    ).write_text(
        json.dumps(
            run_manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\nValidation search finished.\n"
        f"Completed now: {completed_candidates}\n"
        f"Skipped existing: {skipped_candidates}\n"
        f"Failed: {failed_candidates}\n"
        f"Summary: {summary_path}"
    )

    if failed_candidates:
        raise RuntimeError(
            "One or more candidates failed. "
            "Inspect candidate_summary.csv."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())