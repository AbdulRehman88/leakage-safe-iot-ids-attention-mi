from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t

from ids_revision.utils.config import load_config


METRICS = [
    "test_accuracy",
    "test_balanced_accuracy",
    "test_macro_f1",
    "test_weighted_f1",
    "test_macro_precision",
    "test_macro_recall",
]

EFFICIENCY_COLUMNS = [
    "training_runtime_seconds",
    "test_inference_seconds",
    "test_rows_per_second",
    "model_size_bytes",
]

COMPARISON_METRICS = [
    "test_macro_f1",
    "test_balanced_accuracy",
    "test_accuracy",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate the integrity-verified conflict-exclusion "
            "sensitivity results and compare them descriptively "
            "with the primary group-contained analysis."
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
            "Configuration-lock digest mismatch."
        )

    if bool(
        manifest.get(
            "test_metrics_used_for_selection",
            True,
        )
    ):
        raise RuntimeError(
            "Configuration lock indicates test-informed selection."
        )

    return actual_digest


def summarize_numeric(
    values: pd.Series | np.ndarray,
    prefix: str,
) -> dict[str, float]:
    array = np.asarray(
        pd.to_numeric(
            values,
            errors="raise",
        ),
        dtype=np.float64,
    )

    if array.ndim != 1:
        raise ValueError(
            f"{prefix} must be one-dimensional."
        )

    if len(array) < 2:
        raise ValueError(
            f"{prefix} requires at least two observations."
        )

    if not np.isfinite(array).all():
        raise RuntimeError(
            f"Non-finite values detected for {prefix}."
        )

    count = len(array)

    mean = float(
        np.mean(array)
    )

    standard_deviation = float(
        np.std(
            array,
            ddof=1,
        )
    )

    standard_error = (
        standard_deviation
        / np.sqrt(count)
    )

    critical_value = float(
        t.ppf(
            0.975,
            df=count - 1,
        )
    )

    margin = (
        critical_value
        * standard_error
    )

    return {
        f"{prefix}_mean":
            mean,
        f"{prefix}_std":
            standard_deviation,
        f"{prefix}_median":
            float(
                np.median(array)
            ),
        f"{prefix}_minimum":
            float(
                np.min(array)
            ),
        f"{prefix}_maximum":
            float(
                np.max(array)
            ),
        f"{prefix}_ci95_lower":
            float(
                mean - margin
            ),
        f"{prefix}_ci95_upper":
            float(
                mean + margin
            ),
    }


def validate_summary(
    frame: pd.DataFrame,
    expected_rows: int,
    expected_lock: str,
    label: str,
) -> None:
    required_columns = {
        "lock_sha256",
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
        "seed",
        "status",
        *METRICS,
        *EFFICIENCY_COLUMNS,
    }

    missing = required_columns - set(
        frame.columns
    )

    if missing:
        raise KeyError(
            f"{label} summary is missing columns: "
            f"{sorted(missing)}"
        )

    if len(frame) != expected_rows:
        raise RuntimeError(
            f"{label} summary row-count mismatch: "
            f"expected={expected_rows}, observed={len(frame)}"
        )

    key_columns = [
        "dataset",
        "task_mode",
        "model_name",
        "seed",
    ]

    if frame[
        key_columns
    ].duplicated().any():
        raise RuntimeError(
            f"{label} summary contains duplicate run keys."
        )

    if not frame[
        "status"
    ].eq("completed").all():
        raise RuntimeError(
            f"{label} summary contains incomplete runs."
        )

    if not frame[
        "lock_sha256"
    ].eq(expected_lock).all():
        raise RuntimeError(
            f"{label} summary contains a lock-digest mismatch."
        )

    for column in (
        METRICS
        + EFFICIENCY_COLUMNS
    ):
        values = pd.to_numeric(
            frame[column],
            errors="raise",
        )

        if not np.isfinite(
            values.to_numpy(
                dtype=np.float64
            )
        ).all():
            raise RuntimeError(
                f"{label}/{column} contains non-finite values."
            )


def aggregate_results(
    results: pd.DataFrame,
    expected_seeds: list[int],
) -> pd.DataFrame:
    group_columns = [
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
    ]

    rows: list[
        dict[str, Any]
    ] = []

    for group_key, group in results.groupby(
        group_columns,
        sort=True,
    ):
        (
            dataset_name,
            task_mode,
            model_family,
            model_name,
        ) = group_key

        observed_seeds = sorted(
            int(value)
            for value in group["seed"]
        )

        if observed_seeds != expected_seeds:
            raise RuntimeError(
                f"{dataset_name}/{task_mode}/{model_name}: "
                f"expected seeds {expected_seeds}, "
                f"observed {observed_seeds}."
            )

        row: dict[str, Any] = {
            "dataset":
                dataset_name,
            "task_mode":
                task_mode,
            "model_family":
                model_family,
            "model_name":
                model_name,
            "seed_count":
                len(group),
            "seeds":
                json.dumps(
                    observed_seeds
                ),
            "input_feature_count_min":
                int(
                    group[
                        "input_feature_count"
                    ].min()
                ),
            "input_feature_count_max":
                int(
                    group[
                        "input_feature_count"
                    ].max()
                ),
        }

        for metric in METRICS:
            row.update(
                summarize_numeric(
                    group[metric],
                    metric,
                )
            )

        for column in EFFICIENCY_COLUMNS:
            row.update(
                summarize_numeric(
                    group[column],
                    column,
                )
            )

        rows.append(row)

    aggregate = pd.DataFrame(
        rows
    )

    aggregate[
        "macro_f1_rank"
    ] = (
        aggregate.groupby(
            [
                "dataset",
                "task_mode",
            ]
        )[
            "test_macro_f1_mean"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    aggregate[
        "balanced_accuracy_rank"
    ] = (
        aggregate.groupby(
            [
                "dataset",
                "task_mode",
            ]
        )[
            "test_balanced_accuracy_mean"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    return aggregate.sort_values(
        [
            "dataset",
            "task_mode",
            "macro_f1_rank",
            "balanced_accuracy_rank",
            "model_name",
        ],
        kind="stable",
    ).reset_index(drop=True)


def create_seed_shift_table(
    primary: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> pd.DataFrame:
    identity_columns = [
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
        "seed",
    ]

    primary_columns = (
        identity_columns
        + COMPARISON_METRICS
    )

    sensitivity_columns = (
        identity_columns
        + COMPARISON_METRICS
    )

    merged = primary[
        primary_columns
    ].merge(
        sensitivity[
            sensitivity_columns
        ],
        on=identity_columns,
        how="outer",
        suffixes=(
            "_primary",
            "_sensitivity",
        ),
        indicator=True,
        validate="one_to_one",
    )

    if not merged[
        "_merge"
    ].eq("both").all():
        unmatched = merged.loc[
            ~merged["_merge"].eq("both"),
            identity_columns + ["_merge"],
        ]

        raise RuntimeError(
            "Primary and sensitivity run keys do not match:\n"
            + unmatched.to_string(index=False)
        )

    merged = merged.drop(
        columns=["_merge"]
    )

    for metric in COMPARISON_METRICS:
        merged[
            f"{metric}_shift"
        ] = (
            merged[
                f"{metric}_sensitivity"
            ]
            - merged[
                f"{metric}_primary"
            ]
        )

    return merged.sort_values(
        identity_columns,
        kind="stable",
    ).reset_index(drop=True)


def aggregate_shifts(
    seed_shifts: pd.DataFrame,
    primary_aggregate: pd.DataFrame,
    sensitivity_aggregate: pd.DataFrame,
) -> pd.DataFrame:
    group_columns = [
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
    ]

    rows: list[
        dict[str, Any]
    ] = []

    for group_key, group in seed_shifts.groupby(
        group_columns,
        sort=True,
    ):
        (
            dataset_name,
            task_mode,
            model_family,
            model_name,
        ) = group_key

        row: dict[str, Any] = {
            "dataset":
                dataset_name,
            "task_mode":
                task_mode,
            "model_family":
                model_family,
            "model_name":
                model_name,
            "seed_count":
                len(group),
        }

        for metric in COMPARISON_METRICS:
            shift_column = (
                f"{metric}_shift"
            )

            shifts = pd.to_numeric(
                group[shift_column],
                errors="raise",
            ).to_numpy(
                dtype=np.float64
            )

            row.update(
                summarize_numeric(
                    shifts,
                    shift_column,
                )
            )

            tolerance = 1e-12

            row[
                f"{metric}_sensitivity_better_seeds"
            ] = int(
                np.sum(
                    shifts > tolerance
                )
            )

            row[
                f"{metric}_approximately_equal_seeds"
            ] = int(
                np.sum(
                    np.abs(shifts)
                    <= tolerance
                )
            )

            row[
                f"{metric}_primary_better_seeds"
            ] = int(
                np.sum(
                    shifts < -tolerance
                )
            )

        rows.append(row)

    shifts = pd.DataFrame(
        rows
    )

    primary_ranks = primary_aggregate[
        [
            "dataset",
            "task_mode",
            "model_name",
            "macro_f1_rank",
            "balanced_accuracy_rank",
            "test_macro_f1_mean",
            "test_balanced_accuracy_mean",
        ]
    ].rename(
        columns={
            "macro_f1_rank":
                "primary_macro_f1_rank",
            "balanced_accuracy_rank":
                "primary_balanced_accuracy_rank",
            "test_macro_f1_mean":
                "primary_test_macro_f1_mean",
            "test_balanced_accuracy_mean":
                "primary_test_balanced_accuracy_mean",
        }
    )

    sensitivity_ranks = sensitivity_aggregate[
        [
            "dataset",
            "task_mode",
            "model_name",
            "macro_f1_rank",
            "balanced_accuracy_rank",
            "test_macro_f1_mean",
            "test_balanced_accuracy_mean",
        ]
    ].rename(
        columns={
            "macro_f1_rank":
                "sensitivity_macro_f1_rank",
            "balanced_accuracy_rank":
                "sensitivity_balanced_accuracy_rank",
            "test_macro_f1_mean":
                "sensitivity_test_macro_f1_mean",
            "test_balanced_accuracy_mean":
                "sensitivity_test_balanced_accuracy_mean",
        }
    )

    shifts = shifts.merge(
        primary_ranks,
        on=[
            "dataset",
            "task_mode",
            "model_name",
        ],
        how="left",
        validate="one_to_one",
    ).merge(
        sensitivity_ranks,
        on=[
            "dataset",
            "task_mode",
            "model_name",
        ],
        how="left",
        validate="one_to_one",
    )

    shifts[
        "macro_f1_rank_change"
    ] = (
        shifts[
            "sensitivity_macro_f1_rank"
        ]
        - shifts[
            "primary_macro_f1_rank"
        ]
    )

    shifts[
        "balanced_accuracy_rank_change"
    ] = (
        shifts[
            "sensitivity_balanced_accuracy_rank"
        ]
        - shifts[
            "primary_balanced_accuracy_rank"
        ]
    )

    return shifts.sort_values(
        [
            "dataset",
            "task_mode",
            "sensitivity_macro_f1_rank",
            "model_name",
        ],
        kind="stable",
    ).reset_index(drop=True)


def best_model_stability(
    primary_aggregate: pd.DataFrame,
    sensitivity_aggregate: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    task_keys = (
        sensitivity_aggregate[
            [
                "dataset",
                "task_mode",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "dataset",
                "task_mode",
            ],
            kind="stable",
        )
    )

    for task_key in task_keys.itertuples(
        index=False
    ):
        dataset_name = task_key.dataset
        task_mode = task_key.task_mode

        primary_task = primary_aggregate.loc[
            primary_aggregate[
                "dataset"
            ].eq(dataset_name)
            & primary_aggregate[
                "task_mode"
            ].eq(task_mode)
        ]

        sensitivity_task = (
            sensitivity_aggregate.loc[
                sensitivity_aggregate[
                    "dataset"
                ].eq(dataset_name)
                & sensitivity_aggregate[
                    "task_mode"
                ].eq(task_mode)
            ]
        )

        primary_best = sorted(
            primary_task.loc[
                primary_task[
                    "macro_f1_rank"
                ].eq(1),
                "model_name",
            ].astype(str)
        )

        sensitivity_best = sorted(
            sensitivity_task.loc[
                sensitivity_task[
                    "macro_f1_rank"
                ].eq(1),
                "model_name",
            ].astype(str)
        )

        rows.append({
            "dataset":
                dataset_name,
            "task_mode":
                task_mode,
            "primary_best_model":
                "; ".join(
                    primary_best
                ),
            "sensitivity_best_model":
                "; ".join(
                    sensitivity_best
                ),
            "best_model_preserved":
                primary_best
                == sensitivity_best,
        })

    return pd.DataFrame(
        rows
    )


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    artifact_directory = Path(
        config["paths"]["artifact_dir"]
    )

    output_directory = Path(
        config["paths"]["output_dir"]
    )

    sensitivity_lock_path = (
        artifact_directory
        / "manifests"
        / "locked_conflict_sensitivity_configurations.json"
    )

    sensitivity_audit_path = (
        output_directory
        / "audits"
        / "conflict_sensitivity_integrity_summary.json"
    )

    primary_audit_path = (
        output_directory
        / "audits"
        / "final_evaluation_integrity_summary.json"
    )

    for required_path in [
        sensitivity_lock_path,
        sensitivity_audit_path,
        primary_audit_path,
    ]:
        if not required_path.exists():
            raise FileNotFoundError(
                f"Missing required artifact: {required_path}"
            )

    sensitivity_lock = json.loads(
        sensitivity_lock_path.read_text(
            encoding="utf-8"
        )
    )

    sensitivity_digest = verify_lock(
        sensitivity_lock
    )

    primary_lock_path = Path(
        sensitivity_lock[
            "source_primary_lock_path"
        ]
    )

    if not primary_lock_path.exists():
        raise FileNotFoundError(
            f"Missing primary lock: {primary_lock_path}"
        )

    primary_lock = json.loads(
        primary_lock_path.read_text(
            encoding="utf-8"
        )
    )

    primary_digest = verify_lock(
        primary_lock
    )

    if (
        primary_digest
        != sensitivity_lock[
            "source_primary_lock_sha256"
        ]
    ):
        raise RuntimeError(
            "Sensitivity and primary lock linkage failed."
        )

    sensitivity_audit = json.loads(
        sensitivity_audit_path.read_text(
            encoding="utf-8"
        )
    )

    primary_audit = json.loads(
        primary_audit_path.read_text(
            encoding="utf-8"
        )
    )

    if not bool(
        sensitivity_audit.get(
            "all_passed",
            False,
        )
    ):
        raise RuntimeError(
            "Sensitivity integrity audit did not pass."
        )

    if int(
        sensitivity_audit.get(
            "passed_runs",
            0,
        )
    ) != 140:
        raise RuntimeError(
            "Expected 140 verified sensitivity runs."
        )

    if bool(
        sensitivity_audit.get(
            "retuning_performed",
            True,
        )
    ):
        raise RuntimeError(
            "Sensitivity audit indicates retuning."
        )

    if not bool(
        primary_audit.get(
            "all_passed",
            False,
        )
    ):
        raise RuntimeError(
            "Primary integrity audit did not pass."
        )

    if int(
        primary_audit.get(
            "passed_runs",
            0,
        )
    ) != 280:
        raise RuntimeError(
            "Expected 280 verified primary runs."
        )

    sensitivity_summary_path = (
        output_directory
        / "conflict_sensitivity_evaluation"
        / sensitivity_digest[:16]
        / "sensitivity_run_summary.csv"
    )

    primary_summary_path = (
        output_directory
        / "final_evaluation"
        / primary_digest[:16]
        / "final_run_summary.csv"
    )

    if not sensitivity_summary_path.exists():
        raise FileNotFoundError(
            f"Missing sensitivity summary: "
            f"{sensitivity_summary_path}"
        )

    if not primary_summary_path.exists():
        raise FileNotFoundError(
            f"Missing primary summary: "
            f"{primary_summary_path}"
        )

    if (
        sha256_file(
            sensitivity_summary_path
        )
        != sensitivity_audit[
            "sensitivity_summary_sha256"
        ]
    ):
        raise RuntimeError(
            "Sensitivity summary SHA-256 does not match "
            "the integrity audit."
        )

    sensitivity = pd.read_csv(
        sensitivity_summary_path
    )

    primary_all = pd.read_csv(
        primary_summary_path
    )

    validate_summary(
        frame=sensitivity,
        expected_rows=140,
        expected_lock=
            sensitivity_digest,
        label="Sensitivity",
    )

    sensitivity_datasets = list(
        sensitivity_lock[
            "sensitivity_datasets"
        ]
    )

    primary = primary_all.loc[
        primary_all[
            "dataset"
        ].isin(
            sensitivity_datasets
        )
    ].copy()

    validate_summary(
        frame=primary,
        expected_rows=140,
        expected_lock=
            primary_digest,
        label="Primary subset",
    )

    expected_seeds = sorted(
        int(value)
        for value in sensitivity_lock[
            "seeds"
        ]
    )

    sensitivity_aggregate = (
        aggregate_results(
            results=sensitivity,
            expected_seeds=
                expected_seeds,
        )
    )

    primary_aggregate = (
        aggregate_results(
            results=primary,
            expected_seeds=
                expected_seeds,
        )
    )

    expected_groups = (
        len(sensitivity_datasets)
        * len(config["tasks"])
        * 7
    )

    if len(
        sensitivity_aggregate
    ) != expected_groups:
        raise RuntimeError(
            "Unexpected sensitivity aggregate-group count: "
            f"expected={expected_groups}, "
            f"observed={len(sensitivity_aggregate)}"
        )

    if len(
        primary_aggregate
    ) != expected_groups:
        raise RuntimeError(
            "Unexpected primary subset aggregate-group count."
        )

    leaderboard = (
        sensitivity_aggregate[
            [
                "dataset",
                "task_mode",
                "macro_f1_rank",
                "balanced_accuracy_rank",
                "model_family",
                "model_name",
                "seed_count",
                "test_macro_f1_mean",
                "test_macro_f1_std",
                "test_macro_f1_ci95_lower",
                "test_macro_f1_ci95_upper",
                "test_balanced_accuracy_mean",
                "test_balanced_accuracy_std",
                "test_accuracy_mean",
                "test_accuracy_std",
                "training_runtime_seconds_mean",
                "test_rows_per_second_mean",
                "model_size_bytes_mean",
            ]
        ]
        .copy()
    )

    best_models = leaderboard.loc[
        leaderboard[
            "macro_f1_rank"
        ].eq(1)
    ].sort_values(
        [
            "dataset",
            "task_mode",
            "model_name",
        ],
        kind="stable",
    ).reset_index(drop=True)

    seed_shifts = (
        create_seed_shift_table(
            primary=primary,
            sensitivity=sensitivity,
        )
    )

    aggregate_shift_table = (
        aggregate_shifts(
            seed_shifts=
                seed_shifts,
            primary_aggregate=
                primary_aggregate,
            sensitivity_aggregate=
                sensitivity_aggregate,
        )
    )

    stability = best_model_stability(
        primary_aggregate=
            primary_aggregate,
        sensitivity_aggregate=
            sensitivity_aggregate,
    )

    result_directory = (
        output_directory
        / "conflict_sensitivity_results"
        / sensitivity_digest[:16]
    )

    result_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    aggregate_path = (
        result_directory
        / "sensitivity_five_seed_aggregate.csv"
    )

    leaderboard_path = (
        result_directory
        / "sensitivity_model_leaderboard.csv"
    )

    best_models_path = (
        result_directory
        / "sensitivity_best_models_by_task.csv"
    )

    seed_shifts_path = (
        result_directory
        / "primary_vs_sensitivity_seed_shifts.csv"
    )

    aggregate_shifts_path = (
        result_directory
        / "primary_vs_sensitivity_aggregate_shifts.csv"
    )

    stability_path = (
        result_directory
        / "best_model_stability.csv"
    )

    manifest_path = (
        result_directory
        / "sensitivity_aggregation_manifest.json"
    )

    sensitivity_aggregate.to_csv(
        aggregate_path,
        index=False,
    )

    leaderboard.to_csv(
        leaderboard_path,
        index=False,
    )

    best_models.to_csv(
        best_models_path,
        index=False,
    )

    seed_shifts.to_csv(
        seed_shifts_path,
        index=False,
    )

    aggregate_shift_table.to_csv(
        aggregate_shifts_path,
        index=False,
    )

    stability.to_csv(
        stability_path,
        index=False,
    )

    report = {
        "generated_utc":
            utc_now(),
        "analysis_scope":
            "conflicting_group_exclusion_sensitivity",
        "sensitivity_policy":
            "exclude_conflicting_groups",
        "primary_policy":
            "group_contained_identical_features",
        "sensitivity_lock_sha256":
            sensitivity_digest,
        "primary_lock_sha256":
            primary_digest,
        "sensitivity_run_count":
            len(sensitivity),
        "primary_comparison_run_count":
            len(primary),
        "aggregate_group_count":
            len(sensitivity_aggregate),
        "expected_group_count":
            expected_groups,
        "datasets":
            sensitivity_datasets,
        "tasks":
            list(config["tasks"]),
        "seeds":
            expected_seeds,
        "retuning_performed":
            False,
        "test_metrics_used_for_selection":
            False,
        "comparison_interpretation": (
            "Sensitivity-minus-primary shifts are descriptive "
            "robustness diagnostics. The policies retain different "
            "sample sets, so these shifts are not treated as paired "
            "sample-level significance tests."
        ),
        "aggregate_path":
            str(aggregate_path),
        "leaderboard_path":
            str(leaderboard_path),
        "best_models_path":
            str(best_models_path),
        "seed_shifts_path":
            str(seed_shifts_path),
        "aggregate_shifts_path":
            str(aggregate_shifts_path),
        "best_model_stability_path":
            str(stability_path),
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

    print(
        "\nBest model(s) under conflicting-group exclusion:\n"
    )

    print(
        best_models[
            [
                "dataset",
                "task_mode",
                "model_name",
                "test_macro_f1_mean",
                "test_macro_f1_std",
                "test_balanced_accuracy_mean",
            ]
        ].to_string(
            index=False
        )
    )

    largest_shifts = (
        aggregate_shift_table
        .assign(
            absolute_macro_f1_shift=lambda frame:
                frame[
                    "test_macro_f1_shift_mean"
                ].abs()
        )
        .sort_values(
            "absolute_macro_f1_shift",
            ascending=False,
            kind="stable",
        )
        .head(12)
    )

    print(
        "\nLargest sensitivity-minus-primary "
        "macro-F1 shifts:\n"
    )

    print(
        largest_shifts[
            [
                "dataset",
                "task_mode",
                "model_name",
                "primary_test_macro_f1_mean",
                "sensitivity_test_macro_f1_mean",
                "test_macro_f1_shift_mean",
                "test_macro_f1_sensitivity_better_seeds",
                "test_macro_f1_approximately_equal_seeds",
                "test_macro_f1_primary_better_seeds",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        f"\nAggregated sensitivity groups: "
        f"{len(sensitivity_aggregate)}"
    )

    print(f"Saved: {aggregate_path}")
    print(f"Saved: {leaderboard_path}")
    print(f"Saved: {best_models_path}")
    print(f"Saved: {seed_shifts_path}")
    print(f"Saved: {aggregate_shifts_path}")
    print(f"Saved: {stability_path}")
    print(f"Saved: {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())