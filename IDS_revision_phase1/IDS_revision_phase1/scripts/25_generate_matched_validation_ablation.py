from __future__ import annotations

import argparse
import hashlib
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


REQUIRED_COLUMNS = {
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
    "model_seed",
    "loader_seed",
    "best_epoch",
    "epochs_completed",
    "stopped_early",
    "runtime_seconds",
    "device",
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_macro_f1",
    "validation_weighted_f1",
    "validation_macro_precision",
    "validation_macro_recall",
    "validation_loss",
    "status",
    "test_metrics_computed",
    "artifact_directory",
    "error",
}

VALIDATION_METRICS = [
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_macro_f1",
    "validation_weighted_f1",
    "validation_macro_precision",
    "validation_macro_recall",
    "validation_loss",
]

EXPECTED_VARIANTS = [
    "MLP",
    "SHAT",
    "SHAT+MI",
    "SHAT+CA",
    "SHAT+CA+MI",
]

# Positive metric differences favor model A, except for
# validation_loss, where negative differences favor model A.
MATCHED_CONTRASTS = [
    {
        "contrast": "SHAT_vs_MLP",
        "model_a": "SHAT",
        "model_b": "MLP",
        "requires_effective_k_match": False,
        "interpretation": (
            "SHAT relative to the MLP backbone at the same "
            "hidden dimension."
        ),
    },
    {
        "contrast": "SHAT_CA_vs_SHAT",
        "model_a": "SHAT+CA",
        "model_b": "SHAT",
        "requires_effective_k_match": False,
        "interpretation": (
            "Channel attention relative to SHAT at the same "
            "hidden dimension and without MI."
        ),
    },
    {
        "contrast": "SHAT_MI_vs_SHAT",
        "model_a": "SHAT+MI",
        "model_b": "SHAT",
        "requires_effective_k_match": False,
        "interpretation": (
            "Each MI feature subset relative to SHAT at the "
            "same hidden dimension."
        ),
    },
    {
        "contrast": "SHAT_CA_MI_vs_SHAT_CA",
        "model_a": "SHAT+CA+MI",
        "model_b": "SHAT+CA",
        "requires_effective_k_match": False,
        "interpretation": (
            "Each MI feature subset relative to SHAT+CA at "
            "the same hidden dimension."
        ),
    },
    {
        "contrast": "SHAT_CA_MI_vs_SHAT_MI",
        "model_a": "SHAT+CA+MI",
        "model_b": "SHAT+MI",
        "requires_effective_k_match": True,
        "interpretation": (
            "Channel attention under MI at the same hidden "
            "dimension and the same effective k."
        ),
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate matched-hidden-dimension validation "
            "ablations from completed neural validation-search "
            "candidates. No training or test access is performed."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )

    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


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

    payload = json.dumps(
        core_manifest,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    actual_digest = hashlib.sha256(
        payload
    ).hexdigest()

    if actual_digest != expected_digest:
        raise RuntimeError(
            "Locked final-configuration digest mismatch."
        )

    if bool(
        manifest.get(
            "test_metrics_used_for_selection",
            True,
        )
    ):
        raise RuntimeError(
            "The final lock indicates test-informed selection."
        )

    return actual_digest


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


def optional_integer(
    value: Any,
) -> int | None:
    if pd.isna(value):
        return None

    return int(value)


def candidate_summary_path(
    config: dict[str, Any],
    dataset_name: str,
    task_mode: str,
    policy: str,
    development_seed: int,
) -> Path:
    return (
        Path(config["paths"]["output_dir"])
        / "validation_search"
        / "neural"
        / policy
        / dataset_name
        / task_mode
        / f"development_seed_{development_seed}"
        / "candidate_summary.csv"
    )


def verify_candidate_manifest(
    row: pd.Series,
) -> dict[str, Any]:
    artifact_directory = Path(
        str(row["artifact_directory"])
    )

    manifest_path = (
        artifact_directory
        / "candidate_manifest.json"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing candidate manifest: {manifest_path}"
        )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if manifest.get("status") != "completed":
        raise RuntimeError(
            "Candidate manifest is not completed: "
            f"{row['candidate_id']}"
        )

    manifest_candidate_id = (
        manifest.get("candidate", {})
        .get("candidate_id")
    )

    if (
        manifest_candidate_id is not None
        and str(manifest_candidate_id)
        != str(row["candidate_id"])
    ):
        raise RuntimeError(
            "Candidate identifier mismatch: "
            f"{row['candidate_id']}"
        )

    if bool(
        manifest.get(
            "test_metrics_computed",
            True,
        )
    ):
        raise RuntimeError(
            "Test metrics found in validation candidate: "
            f"{row['candidate_id']}"
        )

    return {
        "candidate_manifest_path":
            str(manifest_path),
        "candidate_manifest_sha256":
            sha256_file(manifest_path),
    }


def validate_candidate_summary(
    frame: pd.DataFrame,
    dataset_name: str,
    task_mode: str,
    policy: str,
    development_seed: int,
    expected_hidden_dims: list[int],
) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(
        frame.columns
    )

    if missing:
        raise KeyError(
            f"{dataset_name}/{task_mode} is missing columns: "
            f"{sorted(missing)}"
        )

    if frame.empty:
        raise RuntimeError(
            f"{dataset_name}/{task_mode}: empty candidate summary."
        )

    if frame[
        "candidate_id"
    ].duplicated().any():
        raise RuntimeError(
            f"{dataset_name}/{task_mode}: duplicate candidate IDs."
        )

    if not frame[
        "status"
    ].eq("completed").all():
        raise RuntimeError(
            f"{dataset_name}/{task_mode}: incomplete candidates."
        )

    if robust_boolean(
        frame["test_metrics_computed"]
    ).any():
        raise RuntimeError(
            f"{dataset_name}/{task_mode}: test metrics detected."
        )

    if not frame[
        "dataset"
    ].eq(dataset_name).all():
        raise RuntimeError(
            f"{dataset_name}/{task_mode}: dataset mismatch."
        )

    if not frame[
        "task_mode"
    ].eq(task_mode).all():
        raise RuntimeError(
            f"{dataset_name}/{task_mode}: task mismatch."
        )

    if not frame[
        "policy"
    ].eq(policy).all():
        raise RuntimeError(
            f"{dataset_name}/{task_mode}: policy mismatch."
        )

    if not frame[
        "development_seed"
    ].eq(development_seed).all():
        raise RuntimeError(
            f"{dataset_name}/{task_mode}: development-seed mismatch."
        )

    frame = frame.copy()

    frame["canonical_variant"] = (
        frame["variant"].map(
            canonical_variant_name
        )
    )

    observed_variants = set(
        frame["canonical_variant"]
    )

    if observed_variants != set(
        EXPECTED_VARIANTS
    ):
        raise RuntimeError(
            f"{dataset_name}/{task_mode}: expected variants "
            f"{EXPECTED_VARIANTS}, observed "
            f"{sorted(observed_variants)}."
        )

    integer_columns = [
        "hidden_dim",
        "input_feature_count",
        "trainable_parameters",
        "model_seed",
        "loader_seed",
        "best_epoch",
        "epochs_completed",
    ]

    for column in integer_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise",
        ).astype(int)

    numeric_columns = [
        "runtime_seconds",
        *VALIDATION_METRICS,
    ]

    for column in numeric_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise",
        )

        if not np.isfinite(
            frame[column].to_numpy(
                dtype=np.float64
            )
        ).all():
            raise RuntimeError(
                f"{dataset_name}/{task_mode}/{column}: "
                "non-finite values detected."
            )

    observed_hidden_dims = sorted(
        int(value)
        for value in frame[
            "hidden_dim"
        ].unique()
    )

    if observed_hidden_dims != sorted(
        expected_hidden_dims
    ):
        raise RuntimeError(
            f"{dataset_name}/{task_mode}: expected hidden dims "
            f"{expected_hidden_dims}, observed "
            f"{observed_hidden_dims}."
        )

    for variant in [
        "MLP",
        "SHAT",
        "SHAT+CA",
    ]:
        subset = frame.loc[
            frame[
                "canonical_variant"
            ].eq(variant)
        ]

        if len(subset) != len(
            expected_hidden_dims
        ):
            raise RuntimeError(
                f"{dataset_name}/{task_mode}/{variant}: "
                "expected one candidate per hidden dimension."
            )

        if subset[
            "hidden_dim"
        ].duplicated().any():
            raise RuntimeError(
                f"{dataset_name}/{task_mode}/{variant}: "
                "duplicate hidden dimension."
            )

        if (
            subset["requested_k"].notna().any()
            or subset["effective_k"].notna().any()
        ):
            raise RuntimeError(
                f"{dataset_name}/{task_mode}/{variant}: "
                "non-MI variant unexpectedly contains k."
            )

    mi_k_sets: dict[
        str,
        list[int],
    ] = {}

    for variant in [
        "SHAT+MI",
        "SHAT+CA+MI",
    ]:
        subset = frame.loc[
            frame[
                "canonical_variant"
            ].eq(variant)
        ].copy()

        if (
            subset["effective_k"].isna().any()
            or subset["requested_k"].isna().any()
        ):
            raise RuntimeError(
                f"{dataset_name}/{task_mode}/{variant}: "
                "missing requested or effective k."
            )

        subset["effective_k"] = (
            pd.to_numeric(
                subset["effective_k"],
                errors="raise",
            ).astype(int)
        )

        subset["requested_k"] = (
            pd.to_numeric(
                subset["requested_k"],
                errors="raise",
            ).astype(int)
        )

        if subset[
            [
                "hidden_dim",
                "effective_k",
            ]
        ].duplicated().any():
            raise RuntimeError(
                f"{dataset_name}/{task_mode}/{variant}: "
                "duplicate hidden-dimension/effective-k candidate."
            )

        per_hidden_k_sets = {
            hidden_dim: sorted(
                int(value)
                for value in hidden_group[
                    "effective_k"
                ].unique()
            )
            for hidden_dim, hidden_group
            in subset.groupby(
                "hidden_dim",
                sort=True,
            )
        }

        first_k_set = next(
            iter(per_hidden_k_sets.values())
        )

        if any(
            values != first_k_set
            for values in per_hidden_k_sets.values()
        ):
            raise RuntimeError(
                f"{dataset_name}/{task_mode}/{variant}: "
                "effective-k grid differs by hidden dimension."
            )

        if set(
            per_hidden_k_sets
        ) != set(expected_hidden_dims):
            raise RuntimeError(
                f"{dataset_name}/{task_mode}/{variant}: "
                "one or more hidden dimensions are missing."
            )

        mi_k_sets[variant] = first_k_set

    if (
        mi_k_sets["SHAT+MI"]
        != mi_k_sets["SHAT+CA+MI"]
    ):
        raise RuntimeError(
            f"{dataset_name}/{task_mode}: MI variants use "
            "different effective-k grids."
        )

    expected_count = (
        3 * len(expected_hidden_dims)
        + 2
        * len(expected_hidden_dims)
        * len(mi_k_sets["SHAT+MI"])
    )

    if len(frame) != expected_count:
        raise RuntimeError(
            f"{dataset_name}/{task_mode}: expected "
            f"{expected_count} candidates, observed {len(frame)}."
        )

    return frame


def single_candidate(
    frame: pd.DataFrame,
    variant: str,
    hidden_dim: int,
    effective_k: int | None = None,
) -> pd.Series:
    mask = (
        frame[
            "canonical_variant"
        ].eq(variant)
        & frame[
            "hidden_dim"
        ].eq(hidden_dim)
    )

    if variant_uses_mi(variant):
        if effective_k is None:
            raise ValueError(
                f"effective_k is required for {variant}."
            )

        mask = (
            mask
            & pd.to_numeric(
                frame["effective_k"],
                errors="coerce",
            ).eq(effective_k)
        )

    subset = frame.loc[mask]

    if len(subset) != 1:
        raise RuntimeError(
            "Expected exactly one candidate for "
            f"variant={variant}, hidden_dim={hidden_dim}, "
            f"effective_k={effective_k}; observed {len(subset)}."
        )

    return subset.iloc[0]


def add_metric_values(
    output: dict[str, Any],
    model_a: pd.Series,
    model_b: pd.Series,
) -> None:
    for metric in VALIDATION_METRICS:
        model_a_value = float(
            model_a[metric]
        )

        model_b_value = float(
            model_b[metric]
        )

        output[
            f"model_a_{metric}"
        ] = model_a_value

        output[
            f"model_b_{metric}"
        ] = model_b_value

        output[
            f"{metric}_difference"
        ] = (
            model_a_value
            - model_b_value
        )


def build_matched_rows(
    frame: pd.DataFrame,
    dataset_name: str,
    task_mode: str,
    hidden_dims: list[int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    mi_k_values = sorted(
        int(value)
        for value in frame.loc[
            frame[
                "canonical_variant"
            ].eq("SHAT+MI"),
            "effective_k",
        ].unique()
    )

    for contrast in MATCHED_CONTRASTS:
        model_a_name = contrast[
            "model_a"
        ]

        model_b_name = contrast[
            "model_b"
        ]

        model_a_uses_mi = (
            variant_uses_mi(
                model_a_name
            )
        )

        model_b_uses_mi = (
            variant_uses_mi(
                model_b_name
            )
        )

        contrast_k_values: list[
            int | None
        ] = (
            mi_k_values
            if (
                model_a_uses_mi
                or model_b_uses_mi
            )
            else [None]
        )

        for hidden_dim in hidden_dims:
            for effective_k in contrast_k_values:
                model_a = single_candidate(
                    frame=frame,
                    variant=model_a_name,
                    hidden_dim=hidden_dim,
                    effective_k=(
                        effective_k
                        if model_a_uses_mi
                        else None
                    ),
                )

                model_b = single_candidate(
                    frame=frame,
                    variant=model_b_name,
                    hidden_dim=hidden_dim,
                    effective_k=(
                        effective_k
                        if model_b_uses_mi
                        else None
                    ),
                )

                row: dict[str, Any] = {
                    "dataset":
                        dataset_name,
                    "task_mode":
                        task_mode,
                    "contrast":
                        contrast["contrast"],
                    "interpretation":
                        contrast[
                            "interpretation"
                        ],
                    "model_a":
                        model_a_name,
                    "model_b":
                        model_b_name,
                    "hidden_dim":
                        hidden_dim,
                    "effective_k":
                        effective_k,
                    "hidden_dimension_matched":
                        True,
                    "effective_k_matched_when_required":
                        bool(
                            not contrast[
                                "requires_effective_k_match"
                            ]
                            or (
                                model_a_uses_mi
                                and model_b_uses_mi
                                and optional_integer(
                                    model_a[
                                        "effective_k"
                                    ]
                                )
                                == optional_integer(
                                    model_b[
                                        "effective_k"
                                    ]
                                )
                            )
                        ),
                    "model_a_candidate_id":
                        str(
                            model_a[
                                "candidate_id"
                            ]
                        ),
                    "model_b_candidate_id":
                        str(
                            model_b[
                                "candidate_id"
                            ]
                        ),
                    "model_a_requested_k":
                        optional_integer(
                            model_a[
                                "requested_k"
                            ]
                        ),
                    "model_b_requested_k":
                        optional_integer(
                            model_b[
                                "requested_k"
                            ]
                        ),
                    "model_a_effective_k":
                        optional_integer(
                            model_a[
                                "effective_k"
                            ]
                        ),
                    "model_b_effective_k":
                        optional_integer(
                            model_b[
                                "effective_k"
                            ]
                        ),
                    "model_a_input_feature_count":
                        int(
                            model_a[
                                "input_feature_count"
                            ]
                        ),
                    "model_b_input_feature_count":
                        int(
                            model_b[
                                "input_feature_count"
                            ]
                        ),
                    "model_a_trainable_parameters":
                        int(
                            model_a[
                                "trainable_parameters"
                            ]
                        ),
                    "model_b_trainable_parameters":
                        int(
                            model_b[
                                "trainable_parameters"
                            ]
                        ),
                    "trainable_parameter_difference":
                        int(
                            model_a[
                                "trainable_parameters"
                            ]
                        )
                        - int(
                            model_b[
                                "trainable_parameters"
                            ]
                        ),
                    "model_a_runtime_seconds":
                        float(
                            model_a[
                                "runtime_seconds"
                            ]
                        ),
                    "model_b_runtime_seconds":
                        float(
                            model_b[
                                "runtime_seconds"
                            ]
                        ),
                    "runtime_seconds_difference":
                        float(
                            model_a[
                                "runtime_seconds"
                            ]
                        )
                        - float(
                            model_b[
                                "runtime_seconds"
                            ]
                        ),
                    "development_seed":
                        int(
                            model_a[
                                "development_seed"
                            ]
                        ),
                    "test_metrics_computed":
                        False,
                }

                add_metric_values(
                    output=row,
                    model_a=model_a,
                    model_b=model_b,
                )

                rows.append(row)

    return rows


def summarize_differences(
    frame: pd.DataFrame,
    grouping_columns: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    tolerance = 1e-12

    for group_key, group in frame.groupby(
        grouping_columns,
        sort=True,
        dropna=False,
    ):
        if not isinstance(
            group_key,
            tuple,
        ):
            group_key = (
                group_key,
            )

        row = {
            column: value
            for column, value in zip(
                grouping_columns,
                group_key,
            )
        }

        row["pair_count"] = len(group)

        for metric in VALIDATION_METRICS:
            difference_column = (
                f"{metric}_difference"
            )

            values = pd.to_numeric(
                group[difference_column],
                errors="raise",
            ).to_numpy(
                dtype=np.float64
            )

            if not np.isfinite(values).all():
                raise RuntimeError(
                    f"Non-finite values detected for "
                    f"{difference_column}."
                )

            row[
                f"{difference_column}_mean"
            ] = float(
                np.mean(values)
            )

            row[
                f"{difference_column}_std"
            ] = float(
                np.std(
                    values,
                    ddof=1,
                )
            )

            row[
                f"{difference_column}_minimum"
            ] = float(
                np.min(values)
            )

            row[
                f"{difference_column}_maximum"
            ] = float(
                np.max(values)
            )

            if metric == "validation_loss":
                wins = int(
                    np.sum(
                        values
                        < -tolerance
                    )
                )

                losses = int(
                    np.sum(
                        values
                        > tolerance
                    )
                )

            else:
                wins = int(
                    np.sum(
                        values
                        > tolerance
                    )
                )

                losses = int(
                    np.sum(
                        values
                        < -tolerance
                    )
                )

            ties = int(
                len(values)
                - wins
                - losses
            )

            row[
                f"{metric}_model_a_wins"
            ] = wins

            row[
                f"{metric}_ties"
            ] = ties

            row[
                f"{metric}_model_b_wins"
            ] = losses

        rows.append(row)

    return pd.DataFrame(
        rows
    )


def select_best_k_within_hidden(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    mi_candidates = candidates.loc[
        candidates[
            "canonical_variant"
        ].isin(
            [
                "SHAT+MI",
                "SHAT+CA+MI",
            ]
        )
    ].copy()

    mi_candidates[
        "effective_k"
    ] = pd.to_numeric(
        mi_candidates["effective_k"],
        errors="raise",
    ).astype(int)

    ranked = mi_candidates.sort_values(
        [
            "dataset",
            "task_mode",
            "canonical_variant",
            "hidden_dim",
            "validation_macro_f1",
            "validation_balanced_accuracy",
            "validation_loss",
            "effective_k",
            "trainable_parameters",
            "candidate_id",
        ],
        ascending=[
            True,
            True,
            True,
            True,
            False,
            False,
            True,
            True,
            True,
            True,
        ],
        kind="stable",
    ).copy()

    ranked[
        "best_k_rank_within_hidden"
    ] = (
        ranked.groupby(
            [
                "dataset",
                "task_mode",
                "canonical_variant",
                "hidden_dim",
            ],
            sort=False,
        )
        .cumcount()
        + 1
    )

    selected = ranked.loc[
        ranked[
            "best_k_rank_within_hidden"
        ].eq(1)
    ].copy()

    expected_rows = (
        candidates[
            [
                "dataset",
                "task_mode",
            ]
        ]
        .drop_duplicates()
        .shape[0]
        * 2
        * candidates[
            "hidden_dim"
        ].nunique()
    )

    if len(selected) != expected_rows:
        raise RuntimeError(
            "Unexpected number of best-k-within-hidden "
            f"selections: expected={expected_rows}, "
            f"observed={len(selected)}."
        )

    return selected.sort_values(
        [
            "dataset",
            "task_mode",
            "canonical_variant",
            "hidden_dim",
        ],
        kind="stable",
    ).reset_index(drop=True)


def selected_pipeline_matching_audit(
    lock_manifest: dict[str, Any],
) -> pd.DataFrame:
    neural_records = [
        record
        for record in lock_manifest[
            "configurations"
        ]
        if record["model_family"]
        == "neural"
    ]

    index = {
        (
            record["dataset"],
            record["task_mode"],
            canonical_variant_name(
                record["model_name"]
            ),
        ): record
        for record in neural_records
    }

    rows: list[dict[str, Any]] = []

    datasets_and_tasks = sorted({
        (
            record["dataset"],
            record["task_mode"],
        )
        for record in neural_records
    })

    for dataset_name, task_mode in (
        datasets_and_tasks
    ):
        for contrast in MATCHED_CONTRASTS:
            model_a_name = contrast[
                "model_a"
            ]

            model_b_name = contrast[
                "model_b"
            ]

            model_a = index[
                (
                    dataset_name,
                    task_mode,
                    model_a_name,
                )
            ]

            model_b = index[
                (
                    dataset_name,
                    task_mode,
                    model_b_name,
                )
            ]

            model_a_hyperparameters = (
                model_a["hyperparameters"]
            )

            model_b_hyperparameters = (
                model_b["hyperparameters"]
            )

            model_a_hidden_dim = int(
                model_a_hyperparameters[
                    "hidden_dim"
                ]
            )

            model_b_hidden_dim = int(
                model_b_hyperparameters[
                    "hidden_dim"
                ]
            )

            model_a_k = (
                optional_integer(
                    model_a_hyperparameters.get(
                        "effective_k"
                    )
                )
            )

            model_b_k = (
                optional_integer(
                    model_b_hyperparameters.get(
                        "effective_k"
                    )
                )
            )

            hidden_match = (
                model_a_hidden_dim
                == model_b_hidden_dim
            )

            if contrast[
                "requires_effective_k_match"
            ]:
                effective_k_match = (
                    model_a_k is not None
                    and model_b_k is not None
                    and model_a_k
                    == model_b_k
                )
            else:
                effective_k_match = True

            fully_matched = bool(
                hidden_match
                and effective_k_match
            )

            rows.append({
                "dataset":
                    dataset_name,
                "task_mode":
                    task_mode,
                "contrast":
                    contrast["contrast"],
                "model_a":
                    model_a_name,
                "model_b":
                    model_b_name,
                "model_a_hidden_dim":
                    model_a_hidden_dim,
                "model_b_hidden_dim":
                    model_b_hidden_dim,
                "hidden_dimension_matched":
                    hidden_match,
                "model_a_effective_k":
                    model_a_k,
                "model_b_effective_k":
                    model_b_k,
                "effective_k_matched_when_required":
                    effective_k_match,
                "selected_pipeline_comparison_fully_matched":
                    fully_matched,
                "interpretation_status": (
                    "matched_selected_pipeline_comparison"
                    if fully_matched
                    else (
                        "selected_pipeline_comparison_is_"
                        "confounded_by_selected_hyperparameters"
                    )
                ),
            })

    return pd.DataFrame(
        rows
    ).sort_values(
        [
            "dataset",
            "task_mode",
            "contrast",
        ],
        kind="stable",
    ).reset_index(drop=True)


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    policy = str(
        config["selection"][
            "primary_policy"
        ]
    )

    development_seed = int(
        config["selection"][
            "development_seed"
        ]
    )

    hidden_dims = sorted(
        int(value)
        for value in config["models"][
            "hidden_dims"
        ]
    )

    lock_path = (
        Path(config["paths"]["artifact_dir"])
        / "manifests"
        / "locked_final_configurations.json"
    )

    if not lock_path.exists():
        raise FileNotFoundError(
            f"Missing final configuration lock: {lock_path}"
        )

    lock_manifest = json.loads(
        lock_path.read_text(
            encoding="utf-8"
        )
    )

    lock_digest = verify_lock(
        lock_manifest
    )

    all_candidate_frames: list[
        pd.DataFrame
    ] = []

    matched_rows: list[
        dict[str, Any]
    ] = []

    source_summary_rows: list[
        dict[str, Any]
    ] = []

    candidate_manifest_rows: list[
        dict[str, Any]
    ] = []

    for dataset_name in config["datasets"]:
        for task_mode in config["tasks"]:
            summary_path = (
                candidate_summary_path(
                    config=config,
                    dataset_name=dataset_name,
                    task_mode=task_mode,
                    policy=policy,
                    development_seed=
                        development_seed,
                )
            )

            if not summary_path.exists():
                raise FileNotFoundError(
                    f"Missing neural candidate summary: "
                    f"{summary_path}"
                )

            frame = pd.read_csv(
                summary_path
            )

            frame = validate_candidate_summary(
                frame=frame,
                dataset_name=dataset_name,
                task_mode=task_mode,
                policy=policy,
                development_seed=
                    development_seed,
                expected_hidden_dims=
                    hidden_dims,
            )

            source_summary_rows.append({
                "dataset":
                    dataset_name,
                "task_mode":
                    task_mode,
                "candidate_summary_path":
                    str(summary_path),
                "candidate_summary_sha256":
                    sha256_file(
                        summary_path
                    ),
                "candidate_count":
                    len(frame),
                "test_metrics_computed":
                    False,
            })

            for _, candidate in frame.iterrows():
                manifest_information = (
                    verify_candidate_manifest(
                        candidate
                    )
                )

                candidate_manifest_rows.append({
                    "dataset":
                        dataset_name,
                    "task_mode":
                        task_mode,
                    "candidate_id":
                        str(
                            candidate[
                                "candidate_id"
                            ]
                        ),
                    "canonical_variant":
                        str(
                            candidate[
                                "canonical_variant"
                            ]
                        ),
                    "hidden_dim":
                        int(
                            candidate[
                                "hidden_dim"
                            ]
                        ),
                    "effective_k":
                        optional_integer(
                            candidate[
                                "effective_k"
                            ]
                        ),
                    **manifest_information,
                    "test_metrics_computed":
                        False,
                })

            matched_rows.extend(
                build_matched_rows(
                    frame=frame,
                    dataset_name=
                        dataset_name,
                    task_mode=
                        task_mode,
                    hidden_dims=
                        hidden_dims,
                )
            )

            all_candidate_frames.append(
                frame
            )

    candidates = pd.concat(
        all_candidate_frames,
        ignore_index=True,
    )

    if len(candidates) != 400:
        raise RuntimeError(
            "Expected 400 completed neural validation "
            f"candidates, observed {len(candidates)}."
        )

    matched = pd.DataFrame(
        matched_rows
    ).sort_values(
        [
            "dataset",
            "task_mode",
            "contrast",
            "effective_k",
            "hidden_dim",
        ],
        kind="stable",
        na_position="first",
    ).reset_index(drop=True)

    if len(matched) != 520:
        raise RuntimeError(
            "Expected 520 matched candidate comparisons, "
            f"observed {len(matched)}."
        )

    if not matched[
        "hidden_dimension_matched"
    ].all():
        raise RuntimeError(
            "One or more candidate comparisons are not "
            "matched by hidden dimension."
        )

    if not matched[
        "effective_k_matched_when_required"
    ].all():
        raise RuntimeError(
            "One or more CA-with-MI comparisons do not "
            "match effective k."
        )

    summary_by_k = summarize_differences(
        frame=matched,
        grouping_columns=[
            "dataset",
            "task_mode",
            "contrast",
            "model_a",
            "model_b",
            "effective_k",
        ],
    ).sort_values(
        [
            "dataset",
            "task_mode",
            "contrast",
            "effective_k",
        ],
        kind="stable",
        na_position="first",
    ).reset_index(drop=True)

    if len(summary_by_k) != 130:
        raise RuntimeError(
            "Expected 130 matched-ablation summary groups "
            f"by effective k, observed {len(summary_by_k)}."
        )

    summary_overall = summarize_differences(
        frame=matched,
        grouping_columns=[
            "dataset",
            "task_mode",
            "contrast",
            "model_a",
            "model_b",
        ],
    ).sort_values(
        [
            "dataset",
            "task_mode",
            "contrast",
        ],
        kind="stable",
    ).reset_index(drop=True)

    if len(summary_overall) != 40:
        raise RuntimeError(
            "Expected 40 overall contrast summaries, "
            f"observed {len(summary_overall)}."
        )

    best_k_within_hidden = (
        select_best_k_within_hidden(
            candidates
        )
    )

    selected_matching_audit = (
        selected_pipeline_matching_audit(
            lock_manifest
        )
    )

    if len(
        selected_matching_audit
    ) != 40:
        raise RuntimeError(
            "Expected 40 selected-pipeline matching "
            f"audits, observed "
            f"{len(selected_matching_audit)}."
        )

    output_directory = (
        Path(config["paths"]["output_dir"])
        / "final_results"
        / lock_digest[:16]
        / "matched_validation_ablation"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    matched_path = (
        output_directory
        / "matched_validation_ablation_by_candidate.csv"
    )

    summary_by_k_path = (
        output_directory
        / "matched_validation_ablation_summary_by_k.csv"
    )

    summary_overall_path = (
        output_directory
        / "matched_validation_ablation_summary_overall.csv"
    )

    best_k_path = (
        output_directory
        / "best_validation_k_within_hidden_dimension.csv"
    )

    selected_matching_path = (
        output_directory
        / "selected_pipeline_matching_audit.csv"
    )

    source_inventory_path = (
        output_directory
        / "validation_candidate_summary_inventory.csv"
    )

    candidate_manifest_inventory_path = (
        output_directory
        / "validation_candidate_manifest_inventory.csv"
    )

    manifest_path = (
        output_directory
        / "matched_validation_ablation_manifest.json"
    )

    matched.to_csv(
        matched_path,
        index=False,
    )

    summary_by_k.to_csv(
        summary_by_k_path,
        index=False,
    )

    summary_overall.to_csv(
        summary_overall_path,
        index=False,
    )

    best_k_within_hidden.to_csv(
        best_k_path,
        index=False,
    )

    selected_matching_audit.to_csv(
        selected_matching_path,
        index=False,
    )

    pd.DataFrame(
        source_summary_rows
    ).to_csv(
        source_inventory_path,
        index=False,
    )

    pd.DataFrame(
        candidate_manifest_rows
    ).to_csv(
        candidate_manifest_inventory_path,
        index=False,
    )

    matched_selected_count = int(
        selected_matching_audit[
            "selected_pipeline_comparison_fully_matched"
        ].sum()
    )

    unmatched_selected_count = int(
        len(selected_matching_audit)
        - matched_selected_count
    )

    report = {
        "generated_utc":
            utc_now(),
        "analysis_scope":
            "development_validation_matched_ablation",
        "source_primary_lock_path":
            str(lock_path),
        "source_primary_lock_sha256":
            lock_digest,
        "split_policy":
            policy,
        "development_seed":
            development_seed,
        "hidden_dimensions":
            hidden_dims,
        "source_candidate_count":
            len(candidates),
        "matched_candidate_comparison_count":
            len(matched),
        "summary_by_k_group_count":
            len(summary_by_k),
        "overall_contrast_group_count":
            len(summary_overall),
        "best_k_within_hidden_count":
            len(best_k_within_hidden),
        "selected_pipeline_audit_count":
            len(selected_matching_audit),
        "selected_pipeline_fully_matched_count":
            matched_selected_count,
        "selected_pipeline_unmatched_count":
            unmatched_selected_count,
        "component_comparisons": [
            contrast["contrast"]
            for contrast in MATCHED_CONTRASTS
        ],
        "matching_constraints": {
            "all_comparisons":
                "same hidden dimension",
            "channel_attention_under_mi":
                "same hidden dimension and same effective k",
        },
        "selection_of_best_k_within_hidden": {
            "scope":
                "descriptive validation diagnostic only",
            "primary":
                "validation_macro_f1_desc",
            "tie_breakers": [
                "validation_balanced_accuracy_desc",
                "validation_loss_asc",
                "effective_k_asc",
                "trainable_parameters_asc",
                "candidate_id_asc",
            ],
        },
        "interpretive_constraint": (
            "These comparisons use the development validation "
            "split and multiple searched hyperparameter candidates. "
            "They are descriptive ablation diagnostics, not "
            "independent confirmatory test estimates or causal "
            "statistical tests."
        ),
        "new_training_performed":
            False,
        "new_model_selection_for_final_test":
            False,
        "test_metrics_accessed":
            False,
        "test_predictions_accessed":
            False,
        "new_test_inference_performed":
            False,
        "matched_candidate_path":
            str(matched_path),
        "summary_by_k_path":
            str(summary_by_k_path),
        "summary_overall_path":
            str(summary_overall_path),
        "best_k_within_hidden_path":
            str(best_k_path),
        "selected_pipeline_matching_audit_path":
            str(selected_matching_path),
        "source_inventory_path":
            str(source_inventory_path),
        "candidate_manifest_inventory_path":
            str(candidate_manifest_inventory_path),
        "matched_candidate_sha256":
            sha256_file(
                matched_path
            ),
        "summary_by_k_sha256":
            sha256_file(
                summary_by_k_path
            ),
        "all_checks_passed":
            True,
    }

    manifest_path.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    strongest = (
        summary_by_k.assign(
            absolute_macro_f1_difference=lambda frame:
                frame[
                    "validation_macro_f1_difference_mean"
                ].abs()
        )
        .sort_values(
            "absolute_macro_f1_difference",
            ascending=False,
            kind="stable",
        )
        .head(15)
    )

    print(
        "\nLargest matched validation macro-F1 differences:\n"
    )

    print(
        strongest[
            [
                "dataset",
                "task_mode",
                "contrast",
                "effective_k",
                "pair_count",
                "validation_macro_f1_difference_mean",
                "validation_macro_f1_model_a_wins",
                "validation_macro_f1_ties",
                "validation_macro_f1_model_b_wins",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nSelected-pipeline matching audit:"
    )

    print(
        f"Fully matched comparisons: "
        f"{matched_selected_count}/"
        f"{len(selected_matching_audit)}"
    )

    print(
        f"Confounded by selected hidden dimension or k: "
        f"{unmatched_selected_count}/"
        f"{len(selected_matching_audit)}"
    )

    print(
        f"\nSource validation candidates: "
        f"{len(candidates)}"
    )

    print(
        f"Matched candidate comparisons: "
        f"{len(matched)}"
    )

    print(
        f"Summary groups by k: "
        f"{len(summary_by_k)}"
    )

    print(
        "New training performed: False"
    )

    print(
        "Test metrics accessed: False"
    )

    print(
        "New test inference performed: False"
    )

    print(f"Saved: {matched_path}")
    print(f"Saved: {summary_by_k_path}")
    print(f"Saved: {summary_overall_path}")
    print(f"Saved: {best_k_path}")
    print(f"Saved: {selected_matching_path}")
    print(f"Saved: {source_inventory_path}")
    print(
        f"Saved: "
        f"{candidate_manifest_inventory_path}"
    )
    print(f"Saved: {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())