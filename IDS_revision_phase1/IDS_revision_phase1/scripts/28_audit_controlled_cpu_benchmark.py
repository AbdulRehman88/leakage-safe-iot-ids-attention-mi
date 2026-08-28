from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ids_revision.utils.config import load_config


SUMMARY_METRICS = [
    "latency_milliseconds_mean",
    "latency_milliseconds_std",
    "latency_milliseconds_median",
    "latency_milliseconds_p95",
    "latency_milliseconds_minimum",
    "latency_milliseconds_maximum",
    "latency_microseconds_per_row_median",
    "rows_per_second_median",
]

AGGREGATED_METRICS = [
    "latency_milliseconds_median",
    "latency_milliseconds_p95",
    "latency_microseconds_per_row_median",
    "rows_per_second_median",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit all controlled single-thread CPU benchmark "
            "artifacts and independently reproduce their summaries."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )

    parser.add_argument(
        "--benchmark-id",
        default=None,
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
            "Final configuration-lock digest mismatch."
        )

    if bool(
        manifest.get(
            "test_metrics_used_for_selection",
            True,
        )
    ):
        raise RuntimeError(
            "The configuration lock indicates "
            "test-informed selection."
        )

    return actual_digest


def safe_component(value: str) -> str:
    normalized = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        str(value),
    )

    return normalized.strip("_")


def resolve_benchmark_id(
    result_root: Path,
    requested_id: str | None,
) -> str:
    if requested_id is not None:
        directory = (
            result_root
            / requested_id
        )

        if not directory.exists():
            raise FileNotFoundError(
                f"Unknown benchmark directory: {directory}"
            )

        return requested_id

    candidates = sorted(
        directory.name
        for directory in result_root.iterdir()
        if (
            directory.is_dir()
            and (
                directory
                / "controlled_cpu_benchmark_manifest.json"
            ).exists()
        )
    )

    if len(candidates) != 1:
        raise RuntimeError(
            "Could not resolve exactly one benchmark ID. "
            f"Available completed candidates: {candidates}. "
            "Supply --benchmark-id explicitly."
        )

    return candidates[0]


def run_directory(
    config: dict[str, Any],
    lock_digest: str,
    benchmark_id: str,
    record: dict[str, Any],
    seed: int,
) -> Path:
    return (
        Path(config["paths"]["artifact_dir"])
        / "controlled_cpu_benchmark"
        / lock_digest[:16]
        / benchmark_id
        / record["dataset"]
        / record["task_mode"]
        / safe_component(
            record["model_name"]
        )
        / f"seed_{seed}"
    )


def run_key(
    dataset: str,
    task_mode: str,
    model_name: str,
    seed: int,
) -> tuple[str, str, str, int]:
    return (
        str(dataset),
        str(task_mode),
        str(model_name),
        int(seed),
    )


def summary_key(
    dataset: str,
    task_mode: str,
    model_name: str,
    seed: int,
    batch_size: int,
) -> tuple[str, str, str, int, int]:
    return (
        str(dataset),
        str(task_mode),
        str(model_name),
        int(seed),
        int(batch_size),
    )


def repeat_key(
    dataset: str,
    task_mode: str,
    model_name: str,
    seed: int,
    batch_size: int,
    repetition: int,
) -> tuple[str, str, str, int, int, int]:
    return (
        str(dataset),
        str(task_mode),
        str(model_name),
        int(seed),
        int(batch_size),
        int(repetition),
    )


def assert_close(
    observed: float,
    expected: float,
    context: str,
    atol: float = 1e-9,
) -> None:
    if not np.isclose(
        float(observed),
        float(expected),
        rtol=0.0,
        atol=atol,
    ):
        raise RuntimeError(
            f"{context} mismatch: "
            f"observed={observed}, expected={expected}"
        )


def recompute_batch_summary(
    repeats: pd.DataFrame,
) -> dict[str, float]:
    latency = pd.to_numeric(
        repeats[
            "latency_milliseconds"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    )

    latency_per_row = pd.to_numeric(
        repeats[
            "latency_microseconds_per_row"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    )

    throughput = pd.to_numeric(
        repeats[
            "rows_per_second"
        ],
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    )

    for name, values in [
        ("latency", latency),
        (
            "latency_microseconds_per_row",
            latency_per_row,
        ),
        ("rows_per_second", throughput),
    ]:
        if not np.isfinite(values).all():
            raise RuntimeError(
                f"{name} contains non-finite values."
            )

        if np.any(values <= 0):
            raise RuntimeError(
                f"{name} contains non-positive values."
            )

    return {
        "latency_milliseconds_mean":
            float(np.mean(latency)),
        "latency_milliseconds_std":
            float(
                np.std(
                    latency,
                    ddof=1,
                )
            ),
        "latency_milliseconds_median":
            float(np.median(latency)),
        "latency_milliseconds_p95":
            float(
                np.percentile(
                    latency,
                    95,
                )
            ),
        "latency_milliseconds_minimum":
            float(np.min(latency)),
        "latency_milliseconds_maximum":
            float(np.max(latency)),
        "latency_microseconds_per_row_median":
            float(
                np.median(
                    latency_per_row
                )
            ),
        "rows_per_second_median":
            float(
                np.median(
                    throughput
                )
            ),
    }


def recompute_aggregate(
    artifact_summary: pd.DataFrame,
) -> pd.DataFrame:
    group_columns = [
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
        "batch_size",
    ]

    rows: list[
        dict[str, Any]
    ] = []

    for group_key, group in artifact_summary.groupby(
        group_columns,
        sort=True,
    ):
        row = {
            column: value
            for column, value in zip(
                group_columns,
                group_key,
            )
        }

        row["seed_count"] = int(
            group["seed"].nunique()
        )

        row["input_feature_count"] = int(
            group[
                "input_feature_count"
            ].iloc[0]
        )

        for metric in AGGREGATED_METRICS:
            values = pd.to_numeric(
                group[metric],
                errors="raise",
            ).to_numpy(
                dtype=np.float64
            )

            if not np.isfinite(values).all():
                raise RuntimeError(
                    f"Non-finite aggregate values: {metric}"
                )

            row[
                f"{metric}_mean_across_seeds"
            ] = float(
                np.mean(values)
            )

            row[
                f"{metric}_std_across_seeds"
            ] = float(
                np.std(
                    values,
                    ddof=1,
                )
            )

            row[
                f"{metric}_minimum_across_seeds"
            ] = float(
                np.min(values)
            )

            row[
                f"{metric}_maximum_across_seeds"
            ] = float(
                np.max(values)
            )

        rows.append(row)

    aggregate = pd.DataFrame(
        rows
    )

    aggregate["latency_rank"] = (
        aggregate.groupby(
            [
                "dataset",
                "task_mode",
                "batch_size",
            ]
        )[
            "latency_milliseconds_median_mean_across_seeds"
        ]
        .rank(
            method="min",
            ascending=True,
        )
        .astype(int)
    )

    return aggregate.sort_values(
        [
            "dataset",
            "task_mode",
            "batch_size",
            "latency_rank",
            "model_name",
        ],
        kind="stable",
    ).reset_index(drop=True)


def compare_dataframes(
    observed: pd.DataFrame,
    expected: pd.DataFrame,
    key_columns: list[str],
    numeric_columns: list[str],
    label: str,
) -> None:
    observed_keys = observed[
        key_columns
    ].astype(str)

    expected_keys = expected[
        key_columns
    ].astype(str)

    if observed_keys.duplicated().any():
        raise RuntimeError(
            f"{label}: duplicate observed keys."
        )

    if expected_keys.duplicated().any():
        raise RuntimeError(
            f"{label}: duplicate expected keys."
        )

    observed_sorted = observed.sort_values(
        key_columns,
        kind="stable",
    ).reset_index(drop=True)

    expected_sorted = expected.sort_values(
        key_columns,
        kind="stable",
    ).reset_index(drop=True)

    if len(observed_sorted) != len(
        expected_sorted
    ):
        raise RuntimeError(
            f"{label}: row-count mismatch."
        )

    if not observed_sorted[
        key_columns
    ].astype(str).equals(
        expected_sorted[
            key_columns
        ].astype(str)
    ):
        raise RuntimeError(
            f"{label}: identity-key mismatch."
        )

    for column in numeric_columns:
        observed_values = pd.to_numeric(
            observed_sorted[column],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )

        expected_values = pd.to_numeric(
            expected_sorted[column],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )

        if not np.allclose(
            observed_values,
            expected_values,
            rtol=0.0,
            atol=1e-9,
            equal_nan=True,
        ):
            maximum_difference = float(
                np.nanmax(
                    np.abs(
                        observed_values
                        - expected_values
                    )
                )
            )

            raise RuntimeError(
                f"{label}/{column} mismatch; "
                f"maximum absolute difference="
                f"{maximum_difference}"
            )


def main() -> int:
    args = parse_args()
    config = load_config(
        args.config
    )

    artifact_root = Path(
        config["paths"]["artifact_dir"]
    )

    output_root = Path(
        config["paths"]["output_dir"]
    )

    lock_path = (
        artifact_root
        / "manifests"
        / "locked_final_configurations.json"
    )

    evaluation_audit_path = (
        output_root
        / "audits"
        / "final_evaluation_integrity_summary.json"
    )

    if not lock_path.exists():
        raise FileNotFoundError(
            f"Missing final configuration lock: {lock_path}"
        )

    if not evaluation_audit_path.exists():
        raise FileNotFoundError(
            f"Missing final evaluation audit: "
            f"{evaluation_audit_path}"
        )

    lock_manifest = json.loads(
        lock_path.read_text(
            encoding="utf-8"
        )
    )

    lock_digest = verify_lock(
        lock_manifest
    )

    evaluation_audit = json.loads(
        evaluation_audit_path.read_text(
            encoding="utf-8"
        )
    )

    if not bool(
        evaluation_audit.get(
            "all_passed",
            False,
        )
    ):
        raise RuntimeError(
            "The final evaluation audit did not pass."
        )

    if int(
        evaluation_audit.get(
            "passed_runs",
            0,
        )
    ) != 280:
        raise RuntimeError(
            "Expected 280 verified final model runs."
        )

    benchmark_result_root = (
        output_root
        / "final_results"
        / lock_digest[:16]
        / "controlled_cpu_benchmark"
    )

    if not benchmark_result_root.exists():
        raise FileNotFoundError(
            f"Missing benchmark result root: "
            f"{benchmark_result_root}"
        )

    benchmark_id = resolve_benchmark_id(
        result_root=
            benchmark_result_root,
        requested_id=
            args.benchmark_id,
    )

    result_directory = (
        benchmark_result_root
        / benchmark_id
    )

    global_manifest_path = (
        result_directory
        / "controlled_cpu_benchmark_manifest.json"
    )

    global_repeats_path = (
        result_directory
        / "controlled_cpu_latency_repeats.csv"
    )

    global_artifact_summary_path = (
        result_directory
        / "controlled_cpu_artifact_summary.csv"
    )

    global_aggregate_path = (
        result_directory
        / "controlled_cpu_five_seed_aggregate.csv"
    )

    global_fastest_path = (
        result_directory
        / "fastest_model_by_task_and_batch.csv"
    )

    required_global_paths = [
        global_manifest_path,
        global_repeats_path,
        global_artifact_summary_path,
        global_aggregate_path,
        global_fastest_path,
    ]

    missing_global = [
        str(path)
        for path in required_global_paths
        if not path.exists()
    ]

    if missing_global:
        raise FileNotFoundError(
            "Missing global benchmark artifacts:\n"
            + "\n".join(missing_global)
        )

    global_manifest = json.loads(
        global_manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if (
        global_manifest.get("status")
        != "completed"
    ):
        raise RuntimeError(
            "Global benchmark manifest is incomplete."
        )

    if (
        global_manifest.get("lock_sha256")
        != lock_digest
    ):
        raise RuntimeError(
            "Global benchmark lock digest mismatch."
        )

    if (
        global_manifest.get("benchmark_id")
        != benchmark_id
    ):
        raise RuntimeError(
            "Global benchmark identifier mismatch."
        )

    settings = dict(
        global_manifest[
            "benchmark_settings"
        ]
    )

    if settings.get("device") != "cpu":
        raise RuntimeError(
            "Controlled benchmark did not use CPU."
        )

    if int(
        settings.get(
            "cpu_threads",
            0,
        )
    ) != 1:
        raise RuntimeError(
            "Controlled benchmark was not single-threaded."
        )

    if not bool(
        settings.get(
            "model_call_only",
            False,
        )
    ):
        raise RuntimeError(
            "Benchmark was not restricted to model calls."
        )

    for field in [
        "preprocessing_timed",
        "feature_extraction_timed",
        "disk_io_timed",
        "input_conversion_timed",
    ]:
        if bool(
            settings.get(
                field,
                True,
            )
        ):
            raise RuntimeError(
                f"Unexpected timed component: {field}"
            )

    for field in [
        "training_performed",
        "test_data_accessed",
        "test_predictions_accessed",
        "test_metrics_accessed",
        "test_inference_performed",
    ]:
        if bool(
            global_manifest.get(
                field,
                True,
            )
        ):
            raise RuntimeError(
                f"Global benchmark indicates {field}=True."
            )

    if not bool(
        global_manifest.get(
            "synthetic_input_only",
            False,
        )
    ):
        raise RuntimeError(
            "Benchmark did not use synthetic inputs only."
        )

    batch_sizes = sorted(
        int(value)
        for value in settings[
            "batch_sizes"
        ]
    )

    repeats_per_batch = int(
        settings[
            "measured_repetitions"
        ]
    )

    seeds = [
        int(value)
        for value in lock_manifest[
            "final_seeds"
        ]
    ]

    configurations = list(
        lock_manifest[
            "configurations"
        ]
    )

    expected_model_artifacts = (
        len(configurations)
        * len(seeds)
    )

    expected_batch_rows = (
        expected_model_artifacts
        * len(batch_sizes)
    )

    expected_repeat_rows = (
        expected_batch_rows
        * repeats_per_batch
    )

    if expected_model_artifacts != 280:
        raise RuntimeError(
            "Unexpected locked model-artifact count."
        )

    if int(
        global_manifest.get(
            "selected_model_artifacts",
            0,
        )
    ) != expected_model_artifacts:
        raise RuntimeError(
            "Global selected-model count mismatch."
        )

    if int(
        global_manifest.get(
            "completed_model_artifacts",
            0,
        )
    ) != expected_model_artifacts:
        raise RuntimeError(
            "Global completed-model count mismatch."
        )

    if int(
        global_manifest.get(
            "batch_summary_rows",
            0,
        )
    ) != expected_batch_rows:
        raise RuntimeError(
            "Global batch-summary count mismatch."
        )

    if int(
        global_manifest.get(
            "repeat_rows",
            0,
        )
    ) != expected_repeat_rows:
        raise RuntimeError(
            "Global measured-repeat count mismatch."
        )

    audit_rows: list[
        dict[str, Any]
    ] = []

    all_artifact_summaries: list[
        pd.DataFrame
    ] = []

    all_repeats: list[
        pd.DataFrame
    ] = []

    seen_runs: set[
        tuple[str, str, str, int]
    ] = set()

    for record in configurations:
        for seed in seeds:
            directory = run_directory(
                config=config,
                lock_digest=
                    lock_digest,
                benchmark_id=
                    benchmark_id,
                record=record,
                seed=seed,
            )

            manifest_path = (
                directory
                / "benchmark_manifest.json"
            )

            batch_summary_path = (
                directory
                / "batch_summary.csv"
            )

            repeats_path = (
                directory
                / "latency_repeats.csv"
            )

            failure_path = (
                directory
                / "failure_manifest.json"
            )

            required_paths = [
                manifest_path,
                batch_summary_path,
                repeats_path,
            ]

            missing_paths = [
                str(path)
                for path in required_paths
                if not path.exists()
            ]

            if missing_paths:
                raise FileNotFoundError(
                    "Missing per-model benchmark artifacts:\n"
                    + "\n".join(missing_paths)
                )

            if failure_path.exists():
                raise RuntimeError(
                    "Completed benchmark directory contains "
                    f"a failure manifest: {failure_path}"
                )

            manifest = json.loads(
                manifest_path.read_text(
                    encoding="utf-8"
                )
            )

            expected_key = run_key(
                dataset=record["dataset"],
                task_mode=
                    record["task_mode"],
                model_name=
                    record["model_name"],
                seed=seed,
            )

            if expected_key in seen_runs:
                raise RuntimeError(
                    f"Duplicate benchmark run: {expected_key}"
                )

            seen_runs.add(expected_key)

            observed_key = run_key(
                dataset=manifest["dataset"],
                task_mode=
                    manifest["task_mode"],
                model_name=
                    manifest["model_name"],
                seed=manifest["seed"],
            )

            if observed_key != expected_key:
                raise RuntimeError(
                    "Benchmark manifest identity mismatch: "
                    f"expected={expected_key}, "
                    f"observed={observed_key}"
                )

            if (
                manifest.get("status")
                != "completed"
            ):
                raise RuntimeError(
                    f"Incomplete benchmark: {expected_key}"
                )

            if (
                manifest.get("lock_sha256")
                != lock_digest
            ):
                raise RuntimeError(
                    f"Benchmark lock mismatch: {expected_key}"
                )

            if (
                manifest.get("benchmark_id")
                != benchmark_id
            ):
                raise RuntimeError(
                    f"Benchmark ID mismatch: {expected_key}"
                )

            if (
                manifest.get(
                    "benchmark_settings"
                )
                != settings
            ):
                raise RuntimeError(
                    f"Benchmark settings mismatch: {expected_key}"
                )

            for field in [
                "training_performed",
                "test_data_accessed",
                "test_predictions_accessed",
                "test_metrics_accessed",
                "test_inference_performed",
            ]:
                if bool(
                    manifest.get(
                        field,
                        True,
                    )
                ):
                    raise RuntimeError(
                        f"{expected_key}: {field}=True"
                    )

            if not bool(
                manifest.get(
                    "synthetic_input_only",
                    False,
                )
            ):
                raise RuntimeError(
                    f"{expected_key}: non-synthetic input indicated."
                )

            source_model_path = Path(
                manifest[
                    "source_model_path"
                ]
            )

            source_final_manifest_path = Path(
                manifest[
                    "source_final_manifest_path"
                ]
            )

            if not source_model_path.exists():
                raise FileNotFoundError(
                    f"Missing source model: {source_model_path}"
                )

            if not source_final_manifest_path.exists():
                raise FileNotFoundError(
                    "Missing source final-run manifest: "
                    f"{source_final_manifest_path}"
                )

            batch_summary = pd.read_csv(
                batch_summary_path
            )

            repeats = pd.read_csv(
                repeats_path
            )

            if len(
                batch_summary
            ) != len(batch_sizes):
                raise RuntimeError(
                    f"{expected_key}: batch-summary row mismatch."
                )

            if len(
                repeats
            ) != (
                len(batch_sizes)
                * repeats_per_batch
            ):
                raise RuntimeError(
                    f"{expected_key}: repeat-row mismatch."
                )

            observed_batch_sizes = sorted(
                int(value)
                for value in batch_summary[
                    "batch_size"
                ]
            )

            if observed_batch_sizes != batch_sizes:
                raise RuntimeError(
                    f"{expected_key}: batch-size mismatch."
                )

            for batch_size in batch_sizes:
                batch_repeats = repeats.loc[
                    pd.to_numeric(
                        repeats["batch_size"],
                        errors="raise",
                    ).eq(batch_size)
                ].copy()

                if len(
                    batch_repeats
                ) != repeats_per_batch:
                    raise RuntimeError(
                        f"{expected_key}/batch={batch_size}: "
                        "repeat-count mismatch."
                    )

                expected_repetitions = list(
                    range(
                        1,
                        repeats_per_batch + 1,
                    )
                )

                observed_repetitions = sorted(
                    int(value)
                    for value in batch_repeats[
                        "repetition"
                    ]
                )

                if (
                    observed_repetitions
                    != expected_repetitions
                ):
                    raise RuntimeError(
                        f"{expected_key}/batch={batch_size}: "
                        "repetition identifiers are incomplete."
                    )

                batch_row = batch_summary.loc[
                    pd.to_numeric(
                        batch_summary[
                            "batch_size"
                        ],
                        errors="raise",
                    ).eq(batch_size)
                ]

                if len(batch_row) != 1:
                    raise RuntimeError(
                        f"{expected_key}/batch={batch_size}: "
                        "expected one summary row."
                    )

                batch_row = batch_row.iloc[0]

                recomputed = (
                    recompute_batch_summary(
                        batch_repeats
                    )
                )

                for metric in SUMMARY_METRICS:
                    assert_close(
                        observed=float(
                            batch_row[
                                metric
                            ]
                        ),
                        expected=float(
                            recomputed[
                                metric
                            ]
                        ),
                        context=(
                            f"{expected_key}/"
                            f"batch={batch_size}/"
                            f"{metric}"
                        ),
                    )

                identity = summary_key(
                    dataset=
                        batch_row["dataset"],
                    task_mode=
                        batch_row[
                            "task_mode"
                        ],
                    model_name=
                        batch_row[
                            "model_name"
                        ],
                    seed=batch_row["seed"],
                    batch_size=batch_size,
                )

                expected_summary_identity = (
                    summary_key(
                        dataset=
                            record["dataset"],
                        task_mode=
                            record[
                                "task_mode"
                            ],
                        model_name=
                            record[
                                "model_name"
                            ],
                        seed=seed,
                        batch_size=
                            batch_size,
                    )
                )

                if (
                    identity
                    != expected_summary_identity
                ):
                    raise RuntimeError(
                        "Per-run batch summary identity mismatch."
                    )

            repeat_keys = {
                repeat_key(
                    dataset=row.dataset,
                    task_mode=row.task_mode,
                    model_name=row.model_name,
                    seed=row.seed,
                    batch_size=row.batch_size,
                    repetition=row.repetition,
                )
                for row in repeats.itertuples(
                    index=False
                )
            }

            if len(repeat_keys) != len(
                repeats
            ):
                raise RuntimeError(
                    f"{expected_key}: duplicate repeat keys."
                )

            all_artifact_summaries.append(
                batch_summary
            )

            all_repeats.append(
                repeats
            )

            audit_rows.append({
                "dataset":
                    record["dataset"],
                "task_mode":
                    record["task_mode"],
                "model_family":
                    record["model_family"],
                "model_name":
                    record["model_name"],
                "seed":
                    seed,
                "status":
                    "passed",
                "batch_size_count":
                    len(batch_sizes),
                "repeat_count":
                    len(repeats),
                "training_performed":
                    False,
                "test_data_accessed":
                    False,
                "test_predictions_accessed":
                    False,
                "synthetic_input_only":
                    True,
                "benchmark_manifest_sha256":
                    sha256_file(
                        manifest_path
                    ),
                "batch_summary_sha256":
                    sha256_file(
                        batch_summary_path
                    ),
                "latency_repeats_sha256":
                    sha256_file(
                        repeats_path
                    ),
                "artifact_directory":
                    str(directory),
            })

    if len(seen_runs) != expected_model_artifacts:
        raise RuntimeError(
            "Benchmark run identities are incomplete."
        )

    artifact_summary = pd.concat(
        all_artifact_summaries,
        ignore_index=True,
    )

    repeat_results = pd.concat(
        all_repeats,
        ignore_index=True,
    )

    if len(
        artifact_summary
    ) != expected_batch_rows:
        raise RuntimeError(
            "Reconstructed batch-summary row mismatch."
        )

    if len(
        repeat_results
    ) != expected_repeat_rows:
        raise RuntimeError(
            "Reconstructed repeat-row mismatch."
        )

    global_artifact_summary = pd.read_csv(
        global_artifact_summary_path
    )

    global_repeats = pd.read_csv(
        global_repeats_path
    )

    compare_dataframes(
        observed=global_artifact_summary,
        expected=artifact_summary,
        key_columns=[
            "dataset",
            "task_mode",
            "model_name",
            "seed",
            "batch_size",
        ],
        numeric_columns=SUMMARY_METRICS,
        label="Global artifact summary",
    )

    compare_dataframes(
        observed=global_repeats,
        expected=repeat_results,
        key_columns=[
            "dataset",
            "task_mode",
            "model_name",
            "seed",
            "batch_size",
            "repetition",
        ],
        numeric_columns=[
            "latency_seconds",
            "latency_milliseconds",
            "latency_microseconds_per_row",
            "rows_per_second",
        ],
        label="Global repeat table",
    )

    recomputed_aggregate = (
        recompute_aggregate(
            artifact_summary
        )
    )

    global_aggregate = pd.read_csv(
        global_aggregate_path
    )

    aggregate_numeric_columns: list[
        str
    ] = [
        "seed_count",
        "input_feature_count",
        "latency_rank",
    ]

    for metric in AGGREGATED_METRICS:
        aggregate_numeric_columns.extend([
            f"{metric}_mean_across_seeds",
            f"{metric}_std_across_seeds",
            f"{metric}_minimum_across_seeds",
            f"{metric}_maximum_across_seeds",
        ])

    compare_dataframes(
        observed=global_aggregate,
        expected=recomputed_aggregate,
        key_columns=[
            "dataset",
            "task_mode",
            "model_family",
            "model_name",
            "batch_size",
        ],
        numeric_columns=
            aggregate_numeric_columns,
        label="Five-seed aggregate",
    )

    recomputed_fastest = (
        recomputed_aggregate.sort_values(
            [
                "dataset",
                "task_mode",
                "batch_size",
                "latency_milliseconds_median_mean_across_seeds",
                "model_name",
            ],
            kind="stable",
        )
        .groupby(
            [
                "dataset",
                "task_mode",
                "batch_size",
            ],
            sort=False,
            group_keys=False,
        )
        .head(1)
        .reset_index(drop=True)
    )

    global_fastest = pd.read_csv(
        global_fastest_path
    )

    compare_dataframes(
        observed=global_fastest,
        expected=recomputed_fastest,
        key_columns=[
            "dataset",
            "task_mode",
            "batch_size",
            "model_name",
        ],
        numeric_columns=[
            "input_feature_count",
            "latency_milliseconds_median_mean_across_seeds",
            "latency_milliseconds_p95_mean_across_seeds",
            "rows_per_second_median_mean_across_seeds",
            "latency_rank",
        ],
        label="Fastest-model table",
    )

    expected_aggregate_groups = (
        len(config["datasets"])
        * len(config["tasks"])
        * 7
        * len(batch_sizes)
    )

    if len(
        recomputed_aggregate
    ) != expected_aggregate_groups:
        raise RuntimeError(
            "Unexpected aggregate benchmark-group count."
        )

    expected_fastest_rows = (
        len(config["datasets"])
        * len(config["tasks"])
        * len(batch_sizes)
    )

    if len(
        recomputed_fastest
    ) != expected_fastest_rows:
        raise RuntimeError(
            "Unexpected fastest-model row count."
        )

    audit_directory = (
        output_root
        / "audits"
    )

    audit_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    audit_csv_path = (
        audit_directory
        / "controlled_cpu_benchmark_integrity_summary.csv"
    )

    audit_json_path = (
        audit_directory
        / "controlled_cpu_benchmark_integrity_summary.json"
    )

    audit_frame = pd.DataFrame(
        audit_rows
    ).sort_values(
        [
            "dataset",
            "task_mode",
            "model_name",
            "seed",
        ],
        kind="stable",
    ).reset_index(drop=True)

    audit_frame.to_csv(
        audit_csv_path,
        index=False,
    )

    report = {
        "generated_utc":
            utc_now(),
        "lock_sha256":
            lock_digest,
        "benchmark_id":
            benchmark_id,
        "benchmark_settings":
            settings,
        "expected_model_artifacts":
            expected_model_artifacts,
        "audited_model_artifacts":
            len(audit_frame),
        "passed_model_artifacts":
            int(
                audit_frame[
                    "status"
                ].eq("passed").sum()
            ),
        "failed_model_artifacts":
            0,
        "batch_summary_rows":
            len(artifact_summary),
        "repeat_rows":
            len(repeat_results),
        "aggregate_group_count":
            len(recomputed_aggregate),
        "fastest_model_row_count":
            len(recomputed_fastest),
        "per_run_summaries_reproduced":
            True,
        "global_repeat_table_reproduced":
            True,
        "global_artifact_summary_reproduced":
            True,
        "five_seed_aggregate_reproduced":
            True,
        "fastest_model_table_reproduced":
            True,
        "training_performed":
            False,
        "test_data_accessed":
            False,
        "test_predictions_accessed":
            False,
        "test_metrics_accessed":
            False,
        "test_inference_performed":
            False,
        "synthetic_input_only":
            True,
        "single_thread_cpu":
            True,
        "source_global_manifest":
            str(global_manifest_path),
        "source_global_manifest_sha256":
            sha256_file(
                global_manifest_path
            ),
        "source_global_repeats_sha256":
            sha256_file(
                global_repeats_path
            ),
        "source_global_artifact_summary_sha256":
            sha256_file(
                global_artifact_summary_path
            ),
        "source_global_aggregate_sha256":
            sha256_file(
                global_aggregate_path
            ),
        "source_global_fastest_sha256":
            sha256_file(
                global_fastest_path
            ),
        "audit_csv_path":
            str(audit_csv_path),
        "all_checks_passed":
            True,
    }

    audit_json_path.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    batch_one_fastest = (
        recomputed_fastest.loc[
            recomputed_fastest[
                "batch_size"
            ].eq(1)
        ]
    )

    batch_256_fastest = (
        recomputed_fastest.loc[
            recomputed_fastest[
                "batch_size"
            ].eq(256)
        ]
    )

    print(
        f"Lock SHA-256: {lock_digest}"
    )
    print(
        f"Benchmark ID: {benchmark_id}"
    )
    print(
        f"Expected model artifacts: "
        f"{expected_model_artifacts}"
    )
    print(
        f"Audited model artifacts: "
        f"{len(audit_frame)}"
    )
    print(
        f"Passed model artifacts: "
        f"{report['passed_model_artifacts']}"
    )
    print("Failed model artifacts: 0")
    print(
        f"Batch summary rows: "
        f"{len(artifact_summary)}"
    )
    print(
        f"Measured repeat rows: "
        f"{len(repeat_results)}"
    )
    print(
        f"Aggregate groups: "
        f"{len(recomputed_aggregate)}"
    )
    print(
        f"Fastest-model rows: "
        f"{len(recomputed_fastest)}"
    )
    print(
        "Per-run summaries reproduced: True"
    )
    print(
        "Five-seed aggregate reproduced: True"
    )
    print(
        "Fastest-model table reproduced: True"
    )
    print(
        "Training performed: False"
    )
    print(
        "Test data accessed: False"
    )
    print(
        "Test predictions accessed: False"
    )
    print(
        "Synthetic transformed inputs only: True"
    )

    print(
        "\nBatch-size-1 fastest model counts:"
    )

    print(
        batch_one_fastest[
            "model_name"
        ].value_counts().to_string()
    )

    print(
        "\nBatch-size-256 fastest model counts:"
    )

    print(
        batch_256_fastest[
            "model_name"
        ].value_counts().to_string()
    )

    print(f"\nSaved: {audit_csv_path}")
    print(f"Saved: {audit_json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())