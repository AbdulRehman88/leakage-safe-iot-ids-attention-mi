from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ids_revision.models.neural import (
    canonical_variant_name,
    variant_uses_mi,
)
from ids_revision.utils.config import load_config


EXPECTED_TIE_BREAKERS = [
    "validation_macro_f1_desc",
    "validation_balanced_accuracy_desc",
    "trainable_parameters_asc",
    "validation_loss_asc",
    "effective_k_asc",
    "hidden_dim_asc",
    "candidate_id_asc",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select one neural configuration per variant "
            "using validation information only."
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

    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def robust_boolean(
    values: pd.Series,
) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)

    normalized = (
        values.astype(str)
        .str.strip()
        .str.lower()
    )

    mapping = {
        "true": True,
        "1": True,
        "yes": True,
        "false": False,
        "0": False,
        "no": False,
    }

    unknown = set(normalized) - set(mapping)

    if unknown:
        raise ValueError(
            "Unrecognized Boolean values: "
            f"{sorted(unknown)}"
        )

    return normalized.map(mapping).astype(bool)


def load_mi_manifest(
    config: dict[str, Any],
    dataset_name: str,
    task_mode: str,
    seed: int,
    policy: str,
) -> dict[str, Any]:
    manifest_path = (
        Path(config["paths"]["artifact_dir"])
        / "feature_selection"
        / "mutual_information"
        / policy
        / dataset_name
        / task_mode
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
            "MI manifest is not training-only."
        )

    return manifest


def expected_candidate_count(
    config: dict[str, Any],
    dataset_name: str,
    task_mode: str,
    seed: int,
    policy: str,
) -> int:
    variants = [
        canonical_variant_name(value)
        for value in config["models"][
            "neural_variants"
        ]
    ]

    hidden_dimension_count = len(
        config["models"]["hidden_dims"]
    )

    non_mi_variant_count = sum(
        not variant_uses_mi(variant)
        for variant in variants
    )

    mi_variant_count = sum(
        variant_uses_mi(variant)
        for variant in variants
    )

    mi_selection_count = 0

    if mi_variant_count:
        manifest = load_mi_manifest(
            config=config,
            dataset_name=dataset_name,
            task_mode=task_mode,
            seed=seed,
            policy=policy,
        )

        mi_selection_count = sum(
            not bool(
                selection[
                    "is_duplicate_effective_k"
                ]
            )
            for selection in manifest[
                "selections"
            ]
        )

    return hidden_dimension_count * (
        non_mi_variant_count
        + mi_variant_count
        * mi_selection_count
    )


def verify_candidate_artifacts(
    row: pd.Series,
) -> tuple[str, str]:
    artifact_directory = Path(
        str(row["artifact_directory"])
    )

    manifest_path = (
        artifact_directory
        / "candidate_manifest.json"
    )

    checkpoint_path = (
        artifact_directory
        / "model_checkpoint.pt"
    )

    history_path = (
        artifact_directory
        / "training_history.csv"
    )

    predictions_path = (
        artifact_directory
        / "validation_predictions.csv"
    )

    required_paths = [
        manifest_path,
        checkpoint_path,
        history_path,
        predictions_path,
    ]

    missing_paths = [
        str(path)
        for path in required_paths
        if not path.exists()
    ]

    if missing_paths:
        raise FileNotFoundError(
            "Candidate artifacts are missing: "
            f"{missing_paths}"
        )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if manifest.get("status") != "completed":
        raise RuntimeError(
            f"Candidate {row['candidate_id']} "
            "is not marked completed."
        )

    if bool(
        manifest.get(
            "test_metrics_computed",
            True,
        )
    ):
        raise RuntimeError(
            f"Candidate {row['candidate_id']} "
            "contains test metrics."
        )

    if (
        manifest.get("candidate", {})
        .get("candidate_id")
        != row["candidate_id"]
    ):
        raise RuntimeError(
            "Candidate manifest identifier mismatch."
        )

    return (
        str(manifest_path),
        str(checkpoint_path),
    )


def dataframe_records(
    frame: pd.DataFrame,
) -> list[dict[str, Any]]:
    return json.loads(
        frame.to_json(
            orient="records",
            double_precision=15,
        )
    )


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    dataset_name = str(args.dataset)

    if dataset_name not in config["datasets"]:
        raise KeyError(
            f"Unknown dataset: {dataset_name}"
        )

    seed = (
        int(
            config["selection"][
                "development_seed"
            ]
        )
        if args.seed is None
        else int(args.seed)
    )

    expected_seed = int(
        config["selection"][
            "development_seed"
        ]
    )

    if seed != expected_seed:
        raise ValueError(
            "Configuration selection must use the "
            f"development seed {expected_seed}."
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
        config["selection"]["metric"]
        != "validation_macro_f1"
    ):
        raise ValueError(
            "Primary selection metric must be "
            "validation_macro_f1."
        )

    if not bool(
        config["selection"].get(
            "select_one_configuration_per_variant",
            False,
        )
    ):
        raise ValueError(
            "Selection must retain one configuration "
            "for every neural variant."
        )

    configured_tie_breakers = list(
        config["selection"].get(
            "neural_tie_breakers",
            [],
        )
    )

    if (
        configured_tie_breakers
        != EXPECTED_TIE_BREAKERS
    ):
        raise ValueError(
            "Unexpected neural tie-breaking policy: "
            f"{configured_tie_breakers}"
        )

    summary_path = (
        Path(config["paths"]["output_dir"])
        / "validation_search"
        / "neural"
        / policy
        / dataset_name
        / args.task
        / f"development_seed_{seed}"
        / "candidate_summary.csv"
    )

    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing candidate summary: {summary_path}"
        )

    candidates = pd.read_csv(
        summary_path
    )

    required_columns = {
        "candidate_id",
        "dataset",
        "task_mode",
        "development_seed",
        "policy",
        "variant",
        "hidden_dim",
        "requested_k",
        "effective_k",
        "input_feature_count",
        "trainable_parameters",
        "validation_macro_f1",
        "validation_balanced_accuracy",
        "validation_loss",
        "status",
        "test_metrics_computed",
        "artifact_directory",
    }

    missing_columns = (
        required_columns
        - set(candidates.columns)
    )

    if missing_columns:
        raise KeyError(
            "Candidate summary is missing columns: "
            f"{sorted(missing_columns)}"
        )

    if candidates.empty:
        raise RuntimeError(
            "Candidate summary is empty."
        )

    if candidates[
        "candidate_id"
    ].duplicated().any():
        duplicated = candidates.loc[
            candidates[
                "candidate_id"
            ].duplicated(
                keep=False
            ),
            "candidate_id",
        ].tolist()

        raise RuntimeError(
            "Duplicate candidate identifiers: "
            f"{duplicated}"
        )

    if not candidates[
        "status"
    ].eq("completed").all():
        incomplete = candidates.loc[
            ~candidates[
                "status"
            ].eq("completed"),
            [
                "candidate_id",
                "variant",
                "status",
            ],
        ]

        raise RuntimeError(
            "Incomplete candidates detected:\n"
            + incomplete.to_string(
                index=False
            )
        )

    test_flags = robust_boolean(
        candidates[
            "test_metrics_computed"
        ]
    )

    if test_flags.any():
        raise RuntimeError(
            "Test metrics were computed during "
            "validation search."
        )

    expected_count = expected_candidate_count(
        config=config,
        dataset_name=dataset_name,
        task_mode=args.task,
        seed=seed,
        policy=policy,
    )

    if len(candidates) != expected_count:
        raise RuntimeError(
            "Candidate-count mismatch: expected "
            f"{expected_count}, received "
            f"{len(candidates)}."
        )

    candidates[
        "canonical_variant"
    ] = candidates[
        "variant"
    ].map(
        canonical_variant_name
    )

    configured_variants = [
        canonical_variant_name(value)
        for value in config["models"][
            "neural_variants"
        ]
    ]

    actual_variants = set(
        candidates[
            "canonical_variant"
        ]
    )

    missing_variants = (
        set(configured_variants)
        - actual_variants
    )

    unexpected_variants = (
        actual_variants
        - set(configured_variants)
    )

    if missing_variants or unexpected_variants:
        raise RuntimeError(
            "Variant mismatch. Missing="
            f"{sorted(missing_variants)}, "
            "unexpected="
            f"{sorted(unexpected_variants)}"
        )

    numeric_selection_columns = [
        "validation_macro_f1",
        "validation_balanced_accuracy",
        "trainable_parameters",
        "validation_loss",
        "hidden_dim",
    ]

    for column in numeric_selection_columns:
        candidates[column] = pd.to_numeric(
            candidates[column],
            errors="raise",
        )

    candidates[
        "_effective_k_sort"
    ] = pd.to_numeric(
        candidates["effective_k"],
        errors="coerce",
    ).fillna(np.inf)

    ranked = candidates.sort_values(
        [
            "canonical_variant",
            "validation_macro_f1",
            "validation_balanced_accuracy",
            "trainable_parameters",
            "validation_loss",
            "_effective_k_sort",
            "hidden_dim",
            "candidate_id",
        ],
        ascending=[
            True,
            False,
            False,
            True,
            True,
            True,
            True,
            True,
        ],
        kind="stable",
    ).copy()

    ranked[
        "selection_rank_within_variant"
    ] = (
        ranked.groupby(
            "canonical_variant",
            sort=False,
        )
        .cumcount()
        + 1
    )

    selected = ranked.loc[
        ranked[
            "selection_rank_within_variant"
        ].eq(1)
    ].copy()

    if len(selected) != len(
        configured_variants
    ):
        raise RuntimeError(
            "Selection did not produce exactly one "
            "configuration per variant."
        )

    selected[
        "candidate_manifest_path"
    ] = ""

    selected[
        "checkpoint_path"
    ] = ""

    for index, row in selected.iterrows():
        (
            manifest_path,
            checkpoint_path,
        ) = verify_candidate_artifacts(
            row
        )

        selected.at[
            index,
            "candidate_manifest_path",
        ] = manifest_path

        selected.at[
            index,
            "checkpoint_path",
        ] = checkpoint_path

    variant_order = {
        variant: position
        for position, variant
        in enumerate(configured_variants)
    }

    selected[
        "_variant_order"
    ] = selected[
        "canonical_variant"
    ].map(variant_order)

    selected = selected.sort_values(
        "_variant_order",
        kind="stable",
    )

    selection_directory = (
        Path(config["paths"]["output_dir"])
        / "selection"
        / "neural"
        / policy
        / dataset_name
        / args.task
        / f"development_seed_{seed}"
    )

    selection_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_csv_path = (
        selection_directory
        / "selected_configurations.csv"
    )

    ranked_csv_path = (
        selection_directory
        / "ranked_validation_candidates.csv"
    )

    manifest_path = (
        selection_directory
        / "selection_manifest.json"
    )

    helper_columns = [
        "_effective_k_sort",
        "_variant_order",
    ]

    selected_output = selected.drop(
        columns=[
            column
            for column in helper_columns
            if column in selected.columns
        ]
    )

    ranked_output = ranked.drop(
        columns=[
            column
            for column in helper_columns
            if column in ranked.columns
        ]
    )

    selected_output.to_csv(
        selected_csv_path,
        index=False,
    )

    ranked_output.to_csv(
        ranked_csv_path,
        index=False,
    )

    manifest = {
        "generated_utc": utc_now(),
        "dataset": dataset_name,
        "task_mode": args.task,
        "development_seed": seed,
        "split_policy": policy,
        "selection_scope":
            "one_configuration_per_neural_variant",
        "primary_metric":
            "validation_macro_f1_desc",
        "tie_breakers":
            EXPECTED_TIE_BREAKERS[1:],
        "candidate_count":
            len(candidates),
        "selected_configuration_count":
            len(selected_output),
        "test_metrics_computed": False,
        "source_candidate_summary":
            str(summary_path),
        "selected_configurations_path":
            str(selected_csv_path),
        "ranked_candidates_path":
            str(ranked_csv_path),
        "selected_configurations":
            dataframe_records(
                selected_output
            ),
    }

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    display_columns = [
        "canonical_variant",
        "candidate_id",
        "hidden_dim",
        "requested_k",
        "effective_k",
        "trainable_parameters",
        "validation_macro_f1",
        "validation_balanced_accuracy",
        "validation_loss",
    ]

    print(
        "\nSelected validation-only configurations:\n"
    )

    print(
        selected_output[
            display_columns
        ].to_string(
            index=False
        )
    )

    print(
        f"\nSaved: {selected_csv_path}"
    )
    print(
        f"Saved: {ranked_csv_path}"
    )
    print(
        f"Saved: {manifest_path}"
    )
    print(
        "Test metrics computed: False"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())