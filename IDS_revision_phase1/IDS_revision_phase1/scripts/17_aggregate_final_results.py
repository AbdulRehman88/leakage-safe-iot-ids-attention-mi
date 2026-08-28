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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate the integrity-verified five-seed "
            "final evaluation."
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
            "Locked configuration manifest digest mismatch."
        )

    return actual_digest


def summarize_numeric(
    values: pd.Series,
    prefix: str,
) -> dict[str, float]:
    array = pd.to_numeric(
        values,
        errors="raise",
    ).to_numpy(dtype=np.float64)

    if not np.isfinite(array).all():
        raise RuntimeError(
            f"Non-finite values detected for {prefix}."
        )

    count = len(array)
    mean = float(np.mean(array))
    standard_deviation = float(
        np.std(array, ddof=1)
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
        f"{prefix}_mean": mean,
        f"{prefix}_std":
            standard_deviation,
        f"{prefix}_median":
            float(np.median(array)),
        f"{prefix}_minimum":
            float(np.min(array)),
        f"{prefix}_maximum":
            float(np.max(array)),
        f"{prefix}_ci95_lower":
            float(mean - margin),
        f"{prefix}_ci95_upper":
            float(mean + margin),
    }


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    lock_path = (
        Path(config["paths"]["artifact_dir"])
        / "manifests"
        / "locked_final_configurations.json"
    )

    audit_path = (
        Path(config["paths"]["output_dir"])
        / "audits"
        / "final_evaluation_integrity_summary.json"
    )

    if not lock_path.exists():
        raise FileNotFoundError(
            f"Missing configuration lock: {lock_path}"
        )

    if not audit_path.exists():
        raise FileNotFoundError(
            f"Missing final integrity audit: {audit_path}"
        )

    lock_manifest = json.loads(
        lock_path.read_text(
            encoding="utf-8"
        )
    )

    lock_digest = verify_lock(
        lock_manifest
    )

    audit = json.loads(
        audit_path.read_text(
            encoding="utf-8"
        )
    )

    if not bool(
        audit.get("all_passed", False)
    ):
        raise RuntimeError(
            "Final evaluation integrity audit did not pass."
        )

    if int(
        audit.get("audited_runs", 0)
    ) != 280:
        raise RuntimeError(
            "Expected 280 audited final runs."
        )

    summary_path = (
        Path(config["paths"]["output_dir"])
        / "final_evaluation"
        / lock_digest[:16]
        / "final_run_summary.csv"
    )

    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing final summary: {summary_path}"
        )

    results = pd.read_csv(
        summary_path
    )

    expected_seeds = sorted(
        int(value)
        for value in lock_manifest[
            "final_seeds"
        ]
    )

    expected_models = 7
    expected_groups = (
        len(config["datasets"])
        * len(config["tasks"])
        * expected_models
    )

    key_columns = [
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
        "seed",
    ]

    if results[key_columns].duplicated().any():
        raise RuntimeError(
            "Duplicate final-result keys detected."
        )

    if len(results) != 280:
        raise RuntimeError(
            f"Expected 280 result rows, received "
            f"{len(results)}."
        )

    if not results[
        "status"
    ].eq("completed").all():
        raise RuntimeError(
            "One or more final runs are incomplete."
        )

    if not results[
        "lock_sha256"
    ].eq(lock_digest).all():
        raise RuntimeError(
            "Final results contain a lock-digest mismatch."
        )

    group_columns = [
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
    ]

    aggregate_rows: list[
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
                f"received {observed_seeds}."
            )

        row: dict[str, Any] = {
            "dataset": dataset_name,
            "task_mode": task_mode,
            "model_family": model_family,
            "model_name": model_name,
            "seed_count": len(group),
            "seeds": json.dumps(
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

        aggregate_rows.append(row)

    aggregate = pd.DataFrame(
        aggregate_rows
    )

    if len(aggregate) != expected_groups:
        raise RuntimeError(
            f"Expected {expected_groups} aggregate groups, "
            f"received {len(aggregate)}."
        )

    aggregate[
        "macro_f1_rank"
    ] = (
        aggregate.groupby(
            ["dataset", "task_mode"]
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
            ["dataset", "task_mode"]
        )[
            "test_balanced_accuracy_mean"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    aggregate = aggregate.sort_values(
        [
            "dataset",
            "task_mode",
            "macro_f1_rank",
            "balanced_accuracy_rank",
            "model_name",
        ],
        kind="stable",
    ).reset_index(drop=True)

    leaderboard = aggregate[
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
    ].copy()

    best_models = (
        leaderboard.loc[
            leaderboard[
                "macro_f1_rank"
            ].eq(1)
        ]
        .sort_values(
            [
                "dataset",
                "task_mode",
                "model_name",
            ],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    output_directory = (
        Path(config["paths"]["output_dir"])
        / "final_results"
        / lock_digest[:16]
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    aggregate_path = (
        output_directory
        / "five_seed_aggregate.csv"
    )

    leaderboard_path = (
        output_directory
        / "model_leaderboard.csv"
    )

    best_models_path = (
        output_directory
        / "best_models_by_task.csv"
    )

    report_path = (
        output_directory
        / "aggregation_manifest.json"
    )

    aggregate.to_csv(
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

    report = {
        "generated_utc": utc_now(),
        "lock_sha256": lock_digest,
        "source_summary_path":
            str(summary_path),
        "source_summary_sha256":
            sha256_file(summary_path),
        "integrity_audit_path":
            str(audit_path),
        "input_run_count":
            len(results),
        "aggregate_group_count":
            len(aggregate),
        "expected_group_count":
            expected_groups,
        "seeds": expected_seeds,
        "metrics": METRICS,
        "confidence_interval":
            "two-sided 95% Student-t interval across five seeds",
        "primary_ranking_metric":
            "test_macro_f1_mean",
        "secondary_ranking_metric":
            "test_balanced_accuracy_mean",
        "aggregate_path":
            str(aggregate_path),
        "leaderboard_path":
            str(leaderboard_path),
        "best_models_path":
            str(best_models_path),
        "all_checks_passed": True,
    }

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    display = best_models[
        [
            "dataset",
            "task_mode",
            "model_name",
            "test_macro_f1_mean",
            "test_macro_f1_std",
            "test_balanced_accuracy_mean",
        ]
    ]

    print(
        "\nBest model(s) by mean test macro-F1:\n"
    )

    print(
        display.to_string(
            index=False
        )
    )

    print(
        f"\nAggregated groups: {len(aggregate)}"
    )
    print(f"Saved: {aggregate_path}")
    print(f"Saved: {leaderboard_path}")
    print(f"Saved: {best_models_path}")
    print(f"Saved: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())