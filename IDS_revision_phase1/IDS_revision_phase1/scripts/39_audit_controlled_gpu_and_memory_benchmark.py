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

from ids_revision.models.classical import canonical_baseline_name
from ids_revision.models.neural import canonical_variant_name
from ids_revision.utils.config import load_config


GPU_SUMMARY_METRICS = [
    "latency_milliseconds_mean",
    "latency_milliseconds_std",
    "latency_milliseconds_median",
    "latency_milliseconds_p95",
    "latency_milliseconds_minimum",
    "latency_milliseconds_maximum",
    "latency_microseconds_per_row_median",
    "rows_per_second_median",
]

GPU_AGGREGATE_METRICS = [
    "latency_milliseconds_median",
    "latency_milliseconds_p95",
    "latency_microseconds_per_row_median",
    "rows_per_second_median",
    "gpu_baseline_allocated_mib",
    "gpu_peak_allocated_mib",
    "gpu_peak_reserved_mib",
    "gpu_incremental_peak_allocated_mib",
    "gpu_incremental_peak_reserved_mib",
]

CPU_AGGREGATE_METRICS = [
    "cpu_rss_baseline_mib",
    "cpu_observed_peak_rss_mib",
    "cpu_observed_incremental_peak_rss_mib",
    "cpu_process_lifetime_peak_working_set_after_mib",
]

EXPECTED_BATCH_SIZES = [1, 256]
EXPECTED_SEED_COUNT = 5
EXPECTED_GPU_MODEL_ARTIFACTS = 200
EXPECTED_GPU_BATCH_ROWS = 400
EXPECTED_GPU_REPEAT_ROWS = 12000
EXPECTED_GPU_AGGREGATE_ROWS = 80
EXPECTED_CPU_MEMORY_ROWS = 560
EXPECTED_CPU_AGGREGATE_ROWS = 112
EXPECTED_TASK_BATCH_ROWS = 16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Independently audit the full controlled GPU latency/CUDA-memory "
            "and isolated-process CPU-memory efficiency extension. The audit "
            "reads only benchmark/result artifacts and the locked final-run "
            "manifests; it does not train, retune, or access test data."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )
    parser.add_argument(
        "--benchmark-id",
        default=None,
        help=(
            "Optional full-scope benchmark ID. If omitted, exactly one "
            "completed full-unfiltered benchmark is resolved automatically."
        ),
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_lock(manifest: dict[str, Any]) -> str:
    expected_digest = str(manifest["lock_sha256"])
    core = {
        key: value
        for key, value in manifest.items()
        if key not in {"generated_utc", "lock_sha256"}
    }
    payload = json.dumps(
        core,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    actual_digest = hashlib.sha256(payload).hexdigest()

    if actual_digest != expected_digest:
        raise RuntimeError("Final configuration-lock digest mismatch.")

    if bool(manifest.get("test_metrics_used_for_selection", True)):
        raise RuntimeError(
            "The configuration lock indicates test-informed selection."
        )

    return actual_digest


def canonical_model_name(value: str) -> str:
    try:
        return canonical_variant_name(value)
    except ValueError:
        return canonical_baseline_name(value)


def safe_component(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value))
    return normalized.strip("_")


def gpu_run_directory(
    config: dict[str, Any],
    lock_digest: str,
    benchmark_id: str,
    record: dict[str, Any],
    seed: int,
) -> Path:
    return (
        Path(config["paths"]["artifact_dir"])
        / "controlled_gpu_memory_benchmark"
        / lock_digest[:16]
        / benchmark_id
        / "gpu"
        / record["dataset"]
        / record["task_mode"]
        / safe_component(record["model_name"])
        / f"seed_{seed}"
    )


def cpu_memory_run_directory(
    config: dict[str, Any],
    lock_digest: str,
    benchmark_id: str,
    record: dict[str, Any],
    seed: int,
    batch_size: int,
) -> Path:
    return (
        Path(config["paths"]["artifact_dir"])
        / "controlled_gpu_memory_benchmark"
        / lock_digest[:16]
        / benchmark_id
        / "cpu_memory"
        / record["dataset"]
        / record["task_mode"]
        / safe_component(record["model_name"])
        / f"seed_{seed}"
        / f"batch_{batch_size}"
    )


def result_root(
    config: dict[str, Any],
    lock_digest: str,
) -> Path:
    return (
        Path(config["paths"]["output_dir"])
        / "final_results"
        / lock_digest[:16]
        / "controlled_gpu_memory_benchmark"
    )


def resolve_full_benchmark_id(
    root: Path,
    requested_id: str | None,
) -> str:
    if not root.exists():
        raise FileNotFoundError(f"Missing benchmark result root: {root}")

    def is_full_candidate(directory: Path) -> bool:
        manifest_path = directory / "controlled_gpu_memory_benchmark_manifest.json"
        if not manifest_path.exists():
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        return bool(
            manifest.get("status") == "completed"
            and manifest.get("full_unfiltered_scope") is True
            and manifest.get("all_checks_passed") is True
        )

    if requested_id is not None:
        directory = root / requested_id
        if not directory.exists():
            raise FileNotFoundError(f"Unknown benchmark directory: {directory}")
        if not is_full_candidate(directory):
            raise RuntimeError(
                "Requested benchmark is not a completed full-unfiltered "
                f"benchmark: {requested_id}"
            )
        return requested_id

    candidates = sorted(
        directory.name
        for directory in root.iterdir()
        if directory.is_dir() and is_full_candidate(directory)
    )

    if len(candidates) != 1:
        raise RuntimeError(
            "Could not resolve exactly one completed full-unfiltered "
            f"benchmark. Candidates: {candidates}. Supply --benchmark-id."
        )

    return candidates[0]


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
        equal_nan=True,
    ):
        raise RuntimeError(
            f"{context} mismatch: observed={observed}, expected={expected}"
        )


def recompute_gpu_batch_summary(repeats: pd.DataFrame) -> dict[str, float]:
    latency = pd.to_numeric(
        repeats["latency_milliseconds"], errors="raise"
    ).to_numpy(dtype=np.float64)
    latency_per_row = pd.to_numeric(
        repeats["latency_microseconds_per_row"], errors="raise"
    ).to_numpy(dtype=np.float64)
    throughput = pd.to_numeric(
        repeats["rows_per_second"], errors="raise"
    ).to_numpy(dtype=np.float64)

    for label, values in [
        ("latency", latency),
        ("latency_per_row", latency_per_row),
        ("throughput", throughput),
    ]:
        if not np.isfinite(values).all():
            raise RuntimeError(f"{label} contains non-finite values.")
        if np.any(values <= 0):
            raise RuntimeError(f"{label} contains non-positive values.")

    return {
        "latency_milliseconds_mean": float(np.mean(latency)),
        "latency_milliseconds_std": float(np.std(latency, ddof=1)),
        "latency_milliseconds_median": float(np.median(latency)),
        "latency_milliseconds_p95": float(np.percentile(latency, 95)),
        "latency_milliseconds_minimum": float(np.min(latency)),
        "latency_milliseconds_maximum": float(np.max(latency)),
        "latency_microseconds_per_row_median": float(
            np.median(latency_per_row)
        ),
        "rows_per_second_median": float(np.median(throughput)),
    }


def aggregate_across_seeds(
    frame: pd.DataFrame,
    metric_columns: list[str],
) -> pd.DataFrame:
    group_columns = [
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
        "batch_size",
    ]

    rows: list[dict[str, Any]] = []

    for group_key, group in frame.groupby(group_columns, sort=True):
        row = {
            column: value
            for column, value in zip(group_columns, group_key)
        }
        row["seed_count"] = int(group["seed"].nunique())
        row["input_feature_count"] = int(
            group["input_feature_count"].iloc[0]
        )

        if "model_file_size_bytes" in group.columns:
            sizes = pd.to_numeric(
                group["model_file_size_bytes"], errors="raise"
            ).to_numpy(dtype=np.float64)
            row["model_file_size_bytes_mean_across_seeds"] = float(
                np.mean(sizes)
            )
            row["model_file_size_mib_mean_across_seeds"] = float(
                np.mean(sizes) / (1024.0 ** 2)
            )

        for column in metric_columns:
            values = pd.to_numeric(
                group[column], errors="raise"
            ).to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise RuntimeError(
                    f"Non-finite aggregate values detected in {column}."
                )
            row[f"{column}_mean_across_seeds"] = float(np.mean(values))
            row[f"{column}_std_across_seeds"] = float(
                np.std(values, ddof=1)
            )
            row[f"{column}_minimum_across_seeds"] = float(np.min(values))
            row[f"{column}_maximum_across_seeds"] = float(np.max(values))

        rows.append(row)

    return pd.DataFrame(rows).sort_values(
        ["dataset", "task_mode", "batch_size", "model_name"],
        kind="stable",
    ).reset_index(drop=True)


def compare_dataframes(
    observed: pd.DataFrame,
    expected: pd.DataFrame,
    key_columns: list[str],
    numeric_columns: list[str],
    label: str,
    atol: float = 1e-9,
) -> None:
    observed_sorted = observed.sort_values(
        key_columns, kind="stable"
    ).reset_index(drop=True)
    expected_sorted = expected.sort_values(
        key_columns, kind="stable"
    ).reset_index(drop=True)

    if len(observed_sorted) != len(expected_sorted):
        raise RuntimeError(
            f"{label}: row-count mismatch: observed={len(observed_sorted)}, "
            f"expected={len(expected_sorted)}"
        )

    if observed_sorted[key_columns].astype(str).duplicated().any():
        raise RuntimeError(f"{label}: duplicate observed identity keys.")
    if expected_sorted[key_columns].astype(str).duplicated().any():
        raise RuntimeError(f"{label}: duplicate expected identity keys.")

    if not observed_sorted[key_columns].astype(str).equals(
        expected_sorted[key_columns].astype(str)
    ):
        raise RuntimeError(f"{label}: identity-key mismatch.")

    for column in numeric_columns:
        observed_values = pd.to_numeric(
            observed_sorted[column], errors="raise"
        ).to_numpy(dtype=np.float64)
        expected_values = pd.to_numeric(
            expected_sorted[column], errors="raise"
        ).to_numpy(dtype=np.float64)

        if not np.allclose(
            observed_values,
            expected_values,
            rtol=0.0,
            atol=atol,
            equal_nan=True,
        ):
            maximum_difference = float(
                np.nanmax(np.abs(observed_values - expected_values))
            )
            raise RuntimeError(
                f"{label}/{column} mismatch; maximum absolute difference="
                f"{maximum_difference}"
            )


def verify_common_false_flags(payload: dict[str, Any], context: str) -> None:
    for field in [
        "training_performed",
        "retuning_performed",
        "test_data_accessed",
        "test_predictions_accessed",
        "test_metrics_accessed",
        "test_inference_performed",
    ]:
        if bool(payload.get(field, True)):
            raise RuntimeError(f"{context}: {field}=True")

    if not bool(payload.get("synthetic_input_only", False)):
        raise RuntimeError(f"{context}: synthetic_input_only is not True.")


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    artifact_root = Path(config["paths"]["artifact_dir"])
    output_root = Path(config["paths"]["output_dir"])

    lock_path = artifact_root / "manifests" / "locked_final_configurations.json"
    final_audit_path = (
        output_root / "audits" / "final_evaluation_integrity_summary.json"
    )

    if not lock_path.exists():
        raise FileNotFoundError(f"Missing final configuration lock: {lock_path}")
    if not final_audit_path.exists():
        raise FileNotFoundError(
            f"Missing final evaluation integrity audit: {final_audit_path}"
        )

    lock_manifest = json.loads(lock_path.read_text(encoding="utf-8"))
    lock_digest = verify_lock(lock_manifest)

    final_audit = json.loads(final_audit_path.read_text(encoding="utf-8"))
    if not bool(final_audit.get("all_passed", False)):
        raise RuntimeError("Final evaluation integrity audit did not pass.")
    if int(final_audit.get("passed_runs", 0)) != 280:
        raise RuntimeError("Expected 280 integrity-verified final runs.")

    configurations = list(lock_manifest["configurations"])
    seeds = [int(value) for value in lock_manifest["final_seeds"]]

    if len(configurations) != 56:
        raise RuntimeError(
            f"Expected 56 locked configurations, observed {len(configurations)}."
        )
    if len(seeds) != EXPECTED_SEED_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_SEED_COUNT} locked seeds, observed {len(seeds)}."
        )

    root = result_root(config=config, lock_digest=lock_digest)
    benchmark_id = resolve_full_benchmark_id(root, args.benchmark_id)
    result_directory = root / benchmark_id

    global_manifest_path = (
        result_directory / "controlled_gpu_memory_benchmark_manifest.json"
    )
    gpu_repeats_path = result_directory / "gpu_latency_repeats.csv"
    gpu_summary_path = result_directory / "gpu_seed_batch_summary.csv"
    gpu_aggregate_path = result_directory / "gpu_five_seed_aggregate.csv"
    gpu_fastest_path = (
        result_directory / "gpu_fastest_neural_by_task_and_batch.csv"
    )
    gpu_lowest_memory_path = (
        result_directory / "gpu_lowest_peak_memory_neural_by_task_and_batch.csv"
    )
    cpu_summary_path = result_directory / "cpu_memory_seed_batch_summary.csv"
    cpu_aggregate_path = result_directory / "cpu_memory_five_seed_aggregate.csv"
    cpu_lowest_memory_path = (
        result_directory / "cpu_lowest_observed_peak_memory_by_task_and_batch.csv"
    )

    required_global_paths = [
        global_manifest_path,
        gpu_repeats_path,
        gpu_summary_path,
        gpu_aggregate_path,
        gpu_fastest_path,
        gpu_lowest_memory_path,
        cpu_summary_path,
        cpu_aggregate_path,
        cpu_lowest_memory_path,
    ]
    missing = [str(path) for path in required_global_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing global extended-efficiency artifacts:\n" + "\n".join(missing)
        )

    global_manifest = json.loads(
        global_manifest_path.read_text(encoding="utf-8")
    )

    if global_manifest.get("status") != "completed":
        raise RuntimeError("Global extended-efficiency manifest is incomplete.")
    if global_manifest.get("lock_sha256") != lock_digest:
        raise RuntimeError("Global benchmark lock digest mismatch.")
    if global_manifest.get("benchmark_id") != benchmark_id:
        raise RuntimeError("Global benchmark ID mismatch.")
    if global_manifest.get("full_unfiltered_scope") is not True:
        raise RuntimeError("Benchmark is not full-unfiltered scope.")
    if global_manifest.get("all_checks_passed") is not True:
        raise RuntimeError("Global benchmark internal checks did not pass.")

    verify_common_false_flags(global_manifest, "global manifest")

    settings = dict(global_manifest["benchmark_settings"])
    expected_settings = {
        "batch_sizes": EXPECTED_BATCH_SIZES,
        "warmup_iterations": 5,
        "gpu_timed_repetitions": 30,
        "memory_repetitions": 30,
        "gpu_enabled": True,
        "cpu_memory_enabled": True,
        "host_to_device_transfer_timed": False,
        "input_conversion_timed": False,
        "preprocessing_timed": False,
        "feature_extraction_timed": False,
        "disk_io_timed": False,
        "model_call_only": True,
        "training_performed": False,
        "retuning_performed": False,
        "test_data_accessed": False,
        "test_predictions_accessed": False,
        "test_metrics_accessed": False,
        "test_inference_performed": False,
        "synthetic_input_only": True,
    }
    for field, expected_value in expected_settings.items():
        if settings.get(field) != expected_value:
            raise RuntimeError(
                f"Benchmark setting mismatch for {field}: "
                f"observed={settings.get(field)!r}, expected={expected_value!r}"
            )

    scope = settings.get("scope", {})
    for field in ["dataset_filter", "task_filter", "model_filter", "seed_filter"]:
        if scope.get(field) is not None:
            raise RuntimeError(
                f"Full benchmark unexpectedly contains {field}={scope.get(field)!r}."
            )

    count_expectations = {
        "selected_configuration_count": 56,
        "selected_seed_count": 5,
        "gpu_model_artifacts": EXPECTED_GPU_MODEL_ARTIFACTS,
        "gpu_batch_summary_rows": EXPECTED_GPU_BATCH_ROWS,
        "gpu_repeat_rows": EXPECTED_GPU_REPEAT_ROWS,
        "cpu_memory_rows": EXPECTED_CPU_MEMORY_ROWS,
    }
    for field, expected_value in count_expectations.items():
        if int(global_manifest.get(field, -1)) != expected_value:
            raise RuntimeError(
                f"Global count mismatch for {field}: "
                f"observed={global_manifest.get(field)}, expected={expected_value}"
            )

    if sorted(int(v) for v in global_manifest["selected_batch_sizes"]) != EXPECTED_BATCH_SIZES:
        raise RuntimeError("Global selected batch-size grid mismatch.")

    gpu_device = global_manifest.get("gpu_device")
    if not isinstance(gpu_device, dict) or not gpu_device.get("device_name"):
        raise RuntimeError("GPU metadata are missing from the global manifest.")

    if global_manifest.get("classical_gpu_benchmark_performed") is not False:
        raise RuntimeError(
            "Global manifest unexpectedly indicates classical GPU benchmarking."
        )

    # ------------------------------------------------------------------
    # Per-neural-model GPU artifact audit and independent summary rebuild.
    # ------------------------------------------------------------------
    neural_records = [
        record for record in configurations if record["model_family"] == "neural"
    ]
    if len(neural_records) != 40:
        raise RuntimeError(
            f"Expected 40 locked neural configurations, observed {len(neural_records)}."
        )

    gpu_audit_rows: list[dict[str, Any]] = []
    all_gpu_summaries: list[pd.DataFrame] = []
    all_gpu_repeats: list[pd.DataFrame] = []

    for record in neural_records:
        expected_model_name = canonical_model_name(record["model_name"])
        for seed in seeds:
            directory = gpu_run_directory(
                config=config,
                lock_digest=lock_digest,
                benchmark_id=benchmark_id,
                record=record,
                seed=seed,
            )
            manifest_path = directory / "gpu_benchmark_manifest.json"
            summary_path = directory / "gpu_batch_summary.csv"
            repeats_path = directory / "gpu_latency_repeats.csv"
            failure_path = directory / "gpu_failure_manifest.json"

            for path in [manifest_path, summary_path, repeats_path]:
                if not path.exists():
                    raise FileNotFoundError(
                        f"Missing per-model GPU artifact: {path}"
                    )
            if failure_path.exists():
                raise RuntimeError(
                    f"Completed GPU directory contains failure manifest: {failure_path}"
                )

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            context = (
                f"GPU/{record['dataset']}/{record['task_mode']}/"
                f"{expected_model_name}/seed={seed}"
            )

            if manifest.get("status") != "completed":
                raise RuntimeError(f"{context}: incomplete manifest.")
            if manifest.get("lock_sha256") != lock_digest:
                raise RuntimeError(f"{context}: lock mismatch.")
            if manifest.get("benchmark_id") != benchmark_id:
                raise RuntimeError(f"{context}: benchmark ID mismatch.")
            if manifest.get("dataset") != record["dataset"]:
                raise RuntimeError(f"{context}: dataset mismatch.")
            if manifest.get("task_mode") != record["task_mode"]:
                raise RuntimeError(f"{context}: task mismatch.")
            if canonical_model_name(manifest.get("model_name", "")) != expected_model_name:
                raise RuntimeError(f"{context}: model-name mismatch.")
            if int(manifest.get("seed", -1)) != seed:
                raise RuntimeError(f"{context}: seed mismatch.")
            if manifest.get("model_family") != "neural":
                raise RuntimeError(f"{context}: non-neural family in GPU path.")
            verify_common_false_flags(manifest, context)

            required_true = [
                "input_resident_on_gpu_before_timing",
                "model_call_only",
                "cuda_synchronize_before_and_after_timing",
            ]
            for field in required_true:
                if manifest.get(field) is not True:
                    raise RuntimeError(f"{context}: expected {field}=True.")

            for field in [
                "host_to_device_transfer_timed",
                "preprocessing_timed",
                "feature_extraction_timed",
                "disk_io_timed",
            ]:
                if manifest.get(field) is not False:
                    raise RuntimeError(f"{context}: expected {field}=False.")

            if sorted(int(v) for v in manifest["batch_sizes"]) != EXPECTED_BATCH_SIZES:
                raise RuntimeError(f"{context}: batch-size mismatch.")
            if int(manifest.get("warmup_iterations", -1)) != 5:
                raise RuntimeError(f"{context}: warmup count mismatch.")
            if int(manifest.get("measured_repetitions", -1)) != 30:
                raise RuntimeError(f"{context}: timed repetition count mismatch.")
            if int(manifest.get("memory_repetitions", -1)) != 30:
                raise RuntimeError(f"{context}: memory repetition count mismatch.")

            source_model = Path(manifest["source_model_path"])
            source_final_manifest = Path(manifest["source_final_manifest_path"])
            if not source_model.exists():
                raise FileNotFoundError(f"{context}: missing source model {source_model}")
            if not source_final_manifest.exists():
                raise FileNotFoundError(
                    f"{context}: missing source final manifest {source_final_manifest}"
                )
            if int(manifest["model_file_size_bytes"]) != int(source_model.stat().st_size):
                raise RuntimeError(f"{context}: model-file-size mismatch.")

            summary = pd.read_csv(summary_path)
            repeats = pd.read_csv(repeats_path)

            if len(summary) != 2:
                raise RuntimeError(f"{context}: expected 2 GPU summary rows.")
            if len(repeats) != 60:
                raise RuntimeError(f"{context}: expected 60 GPU repeat rows.")

            observed_batches = sorted(
                int(value) for value in summary["batch_size"].tolist()
            )
            if observed_batches != EXPECTED_BATCH_SIZES:
                raise RuntimeError(f"{context}: summary batch sizes mismatch.")

            for batch_size in EXPECTED_BATCH_SIZES:
                batch_repeats = repeats.loc[
                    pd.to_numeric(repeats["batch_size"], errors="raise").eq(batch_size)
                ].copy()
                if len(batch_repeats) != 30:
                    raise RuntimeError(
                        f"{context}/batch={batch_size}: expected 30 repeats."
                    )
                repetitions = sorted(
                    int(value) for value in batch_repeats["repetition"]
                )
                if repetitions != list(range(1, 31)):
                    raise RuntimeError(
                        f"{context}/batch={batch_size}: repetition IDs incomplete."
                    )

                summary_row = summary.loc[
                    pd.to_numeric(summary["batch_size"], errors="raise").eq(batch_size)
                ]
                if len(summary_row) != 1:
                    raise RuntimeError(
                        f"{context}/batch={batch_size}: expected one summary row."
                    )
                summary_row = summary_row.iloc[0]

                for field, expected_value in [
                    ("dataset", record["dataset"]),
                    ("task_mode", record["task_mode"]),
                    ("model_name", expected_model_name),
                    ("model_family", "neural"),
                ]:
                    if str(summary_row[field]) != str(expected_value):
                        raise RuntimeError(
                            f"{context}/batch={batch_size}: {field} mismatch."
                        )
                if int(summary_row["seed"]) != seed:
                    raise RuntimeError(
                        f"{context}/batch={batch_size}: seed mismatch."
                    )

                recomputed = recompute_gpu_batch_summary(batch_repeats)
                for metric in GPU_SUMMARY_METRICS:
                    assert_close(
                        observed=float(summary_row[metric]),
                        expected=float(recomputed[metric]),
                        context=f"{context}/batch={batch_size}/{metric}",
                    )

                # Independent memory-consistency checks.
                baseline_alloc = float(summary_row["gpu_baseline_allocated_mib"])
                peak_alloc = float(summary_row["gpu_peak_allocated_mib"])
                peak_reserved = float(summary_row["gpu_peak_reserved_mib"])
                baseline_reserved = float(summary_row["gpu_baseline_reserved_mib"])
                inc_alloc = float(summary_row["gpu_incremental_peak_allocated_mib"])
                inc_reserved = float(summary_row["gpu_incremental_peak_reserved_mib"])

                for label, value in [
                    ("baseline_allocated", baseline_alloc),
                    ("peak_allocated", peak_alloc),
                    ("baseline_reserved", baseline_reserved),
                    ("peak_reserved", peak_reserved),
                    ("incremental_allocated", inc_alloc),
                    ("incremental_reserved", inc_reserved),
                ]:
                    if not np.isfinite(value) or value < 0:
                        raise RuntimeError(
                            f"{context}/batch={batch_size}: invalid {label}={value}."
                        )

                if peak_alloc + 1e-12 < baseline_alloc:
                    raise RuntimeError(
                        f"{context}/batch={batch_size}: peak allocated < baseline."
                    )
                if peak_reserved + 1e-12 < baseline_reserved:
                    raise RuntimeError(
                        f"{context}/batch={batch_size}: peak reserved < baseline."
                    )
                if peak_reserved + 1e-12 < peak_alloc:
                    raise RuntimeError(
                        f"{context}/batch={batch_size}: peak reserved < peak allocated."
                    )
                assert_close(
                    inc_alloc,
                    max(0.0, peak_alloc - baseline_alloc),
                    f"{context}/batch={batch_size}/incremental allocated",
                    atol=1e-6,
                )
                assert_close(
                    inc_reserved,
                    max(0.0, peak_reserved - baseline_reserved),
                    f"{context}/batch={batch_size}/incremental reserved",
                    atol=1e-6,
                )

            all_gpu_summaries.append(summary)
            all_gpu_repeats.append(repeats)
            gpu_audit_rows.append(
                {
                    "dataset": record["dataset"],
                    "task_mode": record["task_mode"],
                    "model_name": expected_model_name,
                    "seed": seed,
                    "status": "passed",
                    "gpu_device_name": manifest["gpu_device"]["device_name"],
                    "summary_rows": len(summary),
                    "repeat_rows": len(repeats),
                    "manifest_sha256": sha256_file(manifest_path),
                    "summary_sha256": sha256_file(summary_path),
                    "repeats_sha256": sha256_file(repeats_path),
                    "artifact_directory": str(directory),
                }
            )

    rebuilt_gpu_summary = pd.concat(all_gpu_summaries, ignore_index=True)
    rebuilt_gpu_repeats = pd.concat(all_gpu_repeats, ignore_index=True)

    if len(rebuilt_gpu_summary) != EXPECTED_GPU_BATCH_ROWS:
        raise RuntimeError("Rebuilt GPU summary row count mismatch.")
    if len(rebuilt_gpu_repeats) != EXPECTED_GPU_REPEAT_ROWS:
        raise RuntimeError("Rebuilt GPU repeat row count mismatch.")

    global_gpu_summary = pd.read_csv(gpu_summary_path)
    global_gpu_repeats = pd.read_csv(gpu_repeats_path)

    compare_dataframes(
        global_gpu_summary,
        rebuilt_gpu_summary,
        key_columns=["dataset", "task_mode", "model_name", "seed", "batch_size"],
        numeric_columns=(
            GPU_SUMMARY_METRICS
            + [
                "input_feature_count",
                "class_count",
                "model_file_size_bytes",
                "model_file_size_mib",
                "gpu_baseline_allocated_mib",
                "gpu_baseline_reserved_mib",
                "gpu_peak_allocated_mib",
                "gpu_peak_reserved_mib",
                "gpu_incremental_peak_allocated_mib",
                "gpu_incremental_peak_reserved_mib",
            ]
        ),
        label="Global GPU seed/batch summary",
    )

    compare_dataframes(
        global_gpu_repeats,
        rebuilt_gpu_repeats,
        key_columns=[
            "dataset",
            "task_mode",
            "model_name",
            "seed",
            "batch_size",
            "repetition",
        ],
        numeric_columns=[
            "input_feature_count",
            "class_count",
            "latency_seconds",
            "latency_milliseconds",
            "latency_microseconds_per_row",
            "rows_per_second",
        ],
        label="Global GPU repeat table",
    )

    rebuilt_gpu_aggregate = aggregate_across_seeds(
        rebuilt_gpu_summary,
        GPU_AGGREGATE_METRICS,
    )
    if len(rebuilt_gpu_aggregate) != EXPECTED_GPU_AGGREGATE_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_GPU_AGGREGATE_ROWS} GPU aggregate rows, "
            f"observed {len(rebuilt_gpu_aggregate)}."
        )

    rebuilt_gpu_aggregate["gpu_latency_rank"] = (
        rebuilt_gpu_aggregate.groupby(
            ["dataset", "task_mode", "batch_size"]
        )["latency_milliseconds_median_mean_across_seeds"]
        .rank(method="min", ascending=True)
        .astype(int)
    )
    rebuilt_gpu_aggregate["gpu_peak_allocated_memory_rank"] = (
        rebuilt_gpu_aggregate.groupby(
            ["dataset", "task_mode", "batch_size"]
        )["gpu_peak_allocated_mib_mean_across_seeds"]
        .rank(method="min", ascending=True)
        .astype(int)
    )
    rebuilt_gpu_aggregate = rebuilt_gpu_aggregate.sort_values(
        ["dataset", "task_mode", "batch_size", "gpu_latency_rank", "model_name"],
        kind="stable",
    ).reset_index(drop=True)

    global_gpu_aggregate = pd.read_csv(gpu_aggregate_path)
    aggregate_numeric_columns = [
        "seed_count",
        "input_feature_count",
        "model_file_size_bytes_mean_across_seeds",
        "model_file_size_mib_mean_across_seeds",
        "gpu_latency_rank",
        "gpu_peak_allocated_memory_rank",
    ]
    for metric in GPU_AGGREGATE_METRICS:
        aggregate_numeric_columns.extend(
            [
                f"{metric}_mean_across_seeds",
                f"{metric}_std_across_seeds",
                f"{metric}_minimum_across_seeds",
                f"{metric}_maximum_across_seeds",
            ]
        )

    compare_dataframes(
        global_gpu_aggregate,
        rebuilt_gpu_aggregate,
        key_columns=["dataset", "task_mode", "model_family", "model_name", "batch_size"],
        numeric_columns=aggregate_numeric_columns,
        label="GPU five-seed aggregate",
    )

    rebuilt_gpu_fastest = (
        rebuilt_gpu_aggregate.sort_values(
            [
                "dataset",
                "task_mode",
                "batch_size",
                "latency_milliseconds_median_mean_across_seeds",
                "model_name",
            ],
            kind="stable",
        )
        .groupby(["dataset", "task_mode", "batch_size"], sort=False, group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )
    rebuilt_gpu_lowest_memory = (
        rebuilt_gpu_aggregate.sort_values(
            [
                "dataset",
                "task_mode",
                "batch_size",
                "gpu_peak_allocated_mib_mean_across_seeds",
                "model_name",
            ],
            kind="stable",
        )
        .groupby(["dataset", "task_mode", "batch_size"], sort=False, group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )

    if len(rebuilt_gpu_fastest) != EXPECTED_TASK_BATCH_ROWS:
        raise RuntimeError("GPU fastest-model table row-count mismatch.")
    if len(rebuilt_gpu_lowest_memory) != EXPECTED_TASK_BATCH_ROWS:
        raise RuntimeError("GPU lowest-memory table row-count mismatch.")

    global_gpu_fastest = pd.read_csv(gpu_fastest_path)
    global_gpu_lowest_memory = pd.read_csv(gpu_lowest_memory_path)

    compare_dataframes(
        global_gpu_fastest,
        rebuilt_gpu_fastest,
        key_columns=["dataset", "task_mode", "batch_size", "model_name"],
        numeric_columns=[
            "latency_milliseconds_median_mean_across_seeds",
            "rows_per_second_median_mean_across_seeds",
            "gpu_peak_allocated_mib_mean_across_seeds",
            "gpu_latency_rank",
        ],
        label="GPU fastest-neural table",
    )
    compare_dataframes(
        global_gpu_lowest_memory,
        rebuilt_gpu_lowest_memory,
        key_columns=["dataset", "task_mode", "batch_size", "model_name"],
        numeric_columns=[
            "gpu_peak_allocated_mib_mean_across_seeds",
            "gpu_peak_allocated_memory_rank",
        ],
        label="GPU lowest-peak-memory table",
    )

    # ------------------------------------------------------------------
    # Per-condition isolated CPU-memory artifact audit and aggregate rebuild.
    # ------------------------------------------------------------------
    cpu_rows: list[dict[str, Any]] = []
    cpu_audit_rows: list[dict[str, Any]] = []

    for record in configurations:
        expected_model_name = canonical_model_name(record["model_name"])
        for seed in seeds:
            for batch_size in EXPECTED_BATCH_SIZES:
                directory = cpu_memory_run_directory(
                    config=config,
                    lock_digest=lock_digest,
                    benchmark_id=benchmark_id,
                    record=record,
                    seed=seed,
                    batch_size=batch_size,
                )
                result_path = directory / "cpu_memory_result.json"
                failure_path = directory / "cpu_memory_failure_manifest.json"

                if not result_path.exists():
                    raise FileNotFoundError(
                        f"Missing CPU-memory result: {result_path}"
                    )
                if failure_path.exists():
                    raise RuntimeError(
                        f"Completed CPU-memory directory contains failure manifest: {failure_path}"
                    )

                row = json.loads(result_path.read_text(encoding="utf-8"))
                context = (
                    f"CPU-memory/{record['dataset']}/{record['task_mode']}/"
                    f"{expected_model_name}/seed={seed}/batch={batch_size}"
                )

                if row.get("status") != "completed":
                    raise RuntimeError(f"{context}: result not completed.")
                if row.get("lock_sha256") != lock_digest:
                    raise RuntimeError(f"{context}: lock mismatch.")
                if row.get("benchmark_id") != benchmark_id:
                    raise RuntimeError(f"{context}: benchmark ID mismatch.")
                if row.get("dataset") != record["dataset"]:
                    raise RuntimeError(f"{context}: dataset mismatch.")
                if row.get("task_mode") != record["task_mode"]:
                    raise RuntimeError(f"{context}: task mismatch.")
                if canonical_model_name(row.get("model_name", "")) != expected_model_name:
                    raise RuntimeError(f"{context}: model mismatch.")
                if int(row.get("seed", -1)) != seed:
                    raise RuntimeError(f"{context}: seed mismatch.")
                if int(row.get("batch_size", -1)) != batch_size:
                    raise RuntimeError(f"{context}: batch-size mismatch.")
                if row.get("model_family") != record["model_family"]:
                    raise RuntimeError(f"{context}: model-family mismatch.")

                verify_common_false_flags(row, context)

                if int(row.get("cpu_threads", 0)) != 1:
                    raise RuntimeError(f"{context}: CPU thread count is not one.")
                if row.get("model_call_memory_window_only") is not True:
                    raise RuntimeError(f"{context}: memory window is not model-call only.")
                for field in [
                    "input_conversion_timed",
                    "preprocessing_timed",
                    "feature_extraction_timed",
                    "disk_io_timed",
                ]:
                    if row.get(field) is not False:
                        raise RuntimeError(f"{context}: expected {field}=False.")

                source_model = Path(row["source_model_path"])
                source_final_manifest = Path(row["source_final_manifest_path"])
                if not source_model.exists():
                    raise FileNotFoundError(f"{context}: source model missing.")
                if not source_final_manifest.exists():
                    raise FileNotFoundError(
                        f"{context}: source final-run manifest missing."
                    )
                if int(row["model_file_size_bytes"]) != int(source_model.stat().st_size):
                    raise RuntimeError(f"{context}: model-file-size mismatch.")

                numeric_nonnegative = [
                    "cpu_rss_baseline_mib",
                    "cpu_observed_peak_rss_mib",
                    "cpu_observed_incremental_peak_rss_mib",
                    "cpu_rss_after_inference_mib",
                    "cpu_process_lifetime_peak_working_set_after_mib",
                ]
                for field in numeric_nonnegative:
                    value = float(row[field])
                    if not np.isfinite(value) or value < 0:
                        raise RuntimeError(
                            f"{context}: invalid {field}={value}."
                        )

                baseline = float(row["cpu_rss_baseline_mib"])
                observed_peak = float(row["cpu_observed_peak_rss_mib"])
                incremental = float(row["cpu_observed_incremental_peak_rss_mib"])
                if observed_peak + 1e-12 < baseline:
                    raise RuntimeError(f"{context}: observed peak RSS < baseline RSS.")
                assert_close(
                    incremental,
                    max(0.0, observed_peak - baseline),
                    f"{context}/incremental RSS",
                    atol=1e-6,
                )
                if int(row.get("cpu_rss_sample_count", 0)) < 1:
                    raise RuntimeError(f"{context}: no RSS samples were recorded.")
                if int(row.get("cpu_memory_repetitions", -1)) != 30:
                    raise RuntimeError(f"{context}: memory repetition count mismatch.")
                if float(row.get("cpu_rss_sample_interval_ms", -1)) <= 0:
                    raise RuntimeError(f"{context}: invalid RSS sampling interval.")

                cpu_rows.append(row)
                cpu_audit_rows.append(
                    {
                        "dataset": record["dataset"],
                        "task_mode": record["task_mode"],
                        "model_name": expected_model_name,
                        "seed": seed,
                        "batch_size": batch_size,
                        "status": "passed",
                        "cpu_rss_sample_count": int(row["cpu_rss_sample_count"]),
                        "result_sha256": sha256_file(result_path),
                        "artifact_directory": str(directory),
                    }
                )

    rebuilt_cpu_summary = pd.DataFrame(cpu_rows)
    if len(rebuilt_cpu_summary) != EXPECTED_CPU_MEMORY_ROWS:
        raise RuntimeError("Rebuilt CPU-memory row count mismatch.")

    global_cpu_summary = pd.read_csv(cpu_summary_path)
    compare_dataframes(
        global_cpu_summary,
        rebuilt_cpu_summary,
        key_columns=["dataset", "task_mode", "model_name", "seed", "batch_size"],
        numeric_columns=[
            "input_feature_count",
            "class_count",
            "model_file_size_bytes",
            "model_file_size_mib",
            "cpu_rss_baseline_mib",
            "cpu_observed_peak_rss_mib",
            "cpu_observed_incremental_peak_rss_mib",
            "cpu_rss_after_inference_mib",
            "cpu_process_lifetime_peak_working_set_after_mib",
            "cpu_rss_sample_count",
            "cpu_rss_sample_interval_ms",
            "cpu_memory_repetitions",
        ],
        label="Global CPU-memory seed/batch summary",
        atol=1e-6,
    )

    rebuilt_cpu_aggregate = aggregate_across_seeds(
        rebuilt_cpu_summary,
        CPU_AGGREGATE_METRICS,
    )
    if len(rebuilt_cpu_aggregate) != EXPECTED_CPU_AGGREGATE_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_CPU_AGGREGATE_ROWS} CPU aggregate rows, "
            f"observed {len(rebuilt_cpu_aggregate)}."
        )

    rebuilt_cpu_aggregate["cpu_observed_peak_rss_rank"] = (
        rebuilt_cpu_aggregate.groupby(
            ["dataset", "task_mode", "batch_size"]
        )["cpu_observed_peak_rss_mib_mean_across_seeds"]
        .rank(method="min", ascending=True)
        .astype(int)
    )
    rebuilt_cpu_aggregate = rebuilt_cpu_aggregate.sort_values(
        [
            "dataset",
            "task_mode",
            "batch_size",
            "cpu_observed_peak_rss_rank",
            "model_name",
        ],
        kind="stable",
    ).reset_index(drop=True)

    global_cpu_aggregate = pd.read_csv(cpu_aggregate_path)
    cpu_aggregate_numeric_columns = [
        "seed_count",
        "input_feature_count",
        "model_file_size_bytes_mean_across_seeds",
        "model_file_size_mib_mean_across_seeds",
        "cpu_observed_peak_rss_rank",
    ]
    for metric in CPU_AGGREGATE_METRICS:
        cpu_aggregate_numeric_columns.extend(
            [
                f"{metric}_mean_across_seeds",
                f"{metric}_std_across_seeds",
                f"{metric}_minimum_across_seeds",
                f"{metric}_maximum_across_seeds",
            ]
        )

    compare_dataframes(
        global_cpu_aggregate,
        rebuilt_cpu_aggregate,
        key_columns=["dataset", "task_mode", "model_family", "model_name", "batch_size"],
        numeric_columns=cpu_aggregate_numeric_columns,
        label="CPU-memory five-seed aggregate",
        atol=1e-6,
    )

    rebuilt_cpu_lowest_memory = (
        rebuilt_cpu_aggregate.sort_values(
            [
                "dataset",
                "task_mode",
                "batch_size",
                "cpu_observed_peak_rss_mib_mean_across_seeds",
                "model_name",
            ],
            kind="stable",
        )
        .groupby(["dataset", "task_mode", "batch_size"], sort=False, group_keys=False)
        .head(1)
        .reset_index(drop=True)
    )
    if len(rebuilt_cpu_lowest_memory) != EXPECTED_TASK_BATCH_ROWS:
        raise RuntimeError("CPU lowest-memory table row-count mismatch.")

    global_cpu_lowest_memory = pd.read_csv(cpu_lowest_memory_path)
    compare_dataframes(
        global_cpu_lowest_memory,
        rebuilt_cpu_lowest_memory,
        key_columns=["dataset", "task_mode", "batch_size", "model_name"],
        numeric_columns=[
            "cpu_observed_peak_rss_mib_mean_across_seeds",
            "cpu_observed_incremental_peak_rss_mib_mean_across_seeds",
            "model_file_size_mib_mean_across_seeds",
            "cpu_observed_peak_rss_rank",
        ],
        label="CPU lowest-observed-peak-memory table",
        atol=1e-6,
    )

    # ------------------------------------------------------------------
    # Save independent audit evidence.
    # ------------------------------------------------------------------
    audit_directory = output_root / "audits"
    audit_directory.mkdir(parents=True, exist_ok=True)

    gpu_audit_csv = (
        audit_directory / "controlled_gpu_benchmark_integrity_summary.csv"
    )
    cpu_audit_csv = (
        audit_directory / "controlled_cpu_memory_integrity_summary.csv"
    )
    audit_json_path = (
        audit_directory / "controlled_gpu_memory_benchmark_integrity_summary.json"
    )

    gpu_audit_frame = pd.DataFrame(gpu_audit_rows).sort_values(
        ["dataset", "task_mode", "model_name", "seed"],
        kind="stable",
    ).reset_index(drop=True)
    cpu_audit_frame = pd.DataFrame(cpu_audit_rows).sort_values(
        ["dataset", "task_mode", "model_name", "seed", "batch_size"],
        kind="stable",
    ).reset_index(drop=True)

    gpu_audit_frame.to_csv(gpu_audit_csv, index=False)
    cpu_audit_frame.to_csv(cpu_audit_csv, index=False)

    report = {
        "generated_utc": utc_now(),
        "lock_sha256": lock_digest,
        "benchmark_id": benchmark_id,
        "full_unfiltered_scope": True,
        "gpu_device": gpu_device,
        "locked_configuration_count": len(configurations),
        "locked_seed_count": len(seeds),
        "gpu_expected_model_artifacts": EXPECTED_GPU_MODEL_ARTIFACTS,
        "gpu_audited_model_artifacts": len(gpu_audit_frame),
        "gpu_passed_model_artifacts": int(
            gpu_audit_frame["status"].eq("passed").sum()
        ),
        "gpu_failed_model_artifacts": 0,
        "gpu_batch_summary_rows": len(rebuilt_gpu_summary),
        "gpu_repeat_rows": len(rebuilt_gpu_repeats),
        "gpu_aggregate_rows": len(rebuilt_gpu_aggregate),
        "gpu_fastest_rows": len(rebuilt_gpu_fastest),
        "gpu_lowest_memory_rows": len(rebuilt_gpu_lowest_memory),
        "cpu_expected_memory_conditions": EXPECTED_CPU_MEMORY_ROWS,
        "cpu_audited_memory_conditions": len(cpu_audit_frame),
        "cpu_passed_memory_conditions": int(
            cpu_audit_frame["status"].eq("passed").sum()
        ),
        "cpu_failed_memory_conditions": 0,
        "cpu_memory_rows": len(rebuilt_cpu_summary),
        "cpu_aggregate_rows": len(rebuilt_cpu_aggregate),
        "cpu_lowest_memory_rows": len(rebuilt_cpu_lowest_memory),
        "gpu_per_run_summaries_recomputed": True,
        "gpu_global_repeat_table_reproduced": True,
        "gpu_global_seed_batch_summary_reproduced": True,
        "gpu_five_seed_aggregate_reproduced": True,
        "gpu_fastest_table_reproduced": True,
        "gpu_lowest_memory_table_reproduced": True,
        "cpu_global_seed_batch_summary_reproduced": True,
        "cpu_five_seed_aggregate_reproduced": True,
        "cpu_lowest_memory_table_reproduced": True,
        "cuda_memory_consistency_checks_passed": True,
        "cpu_memory_consistency_checks_passed": True,
        "training_performed": False,
        "retuning_performed": False,
        "test_data_accessed": False,
        "test_predictions_accessed": False,
        "test_metrics_accessed": False,
        "test_inference_performed": False,
        "synthetic_input_only": True,
        "classical_gpu_benchmark_performed": False,
        "source_global_manifest": str(global_manifest_path),
        "source_global_manifest_sha256": sha256_file(global_manifest_path),
        "source_gpu_repeats_sha256": sha256_file(gpu_repeats_path),
        "source_gpu_summary_sha256": sha256_file(gpu_summary_path),
        "source_gpu_aggregate_sha256": sha256_file(gpu_aggregate_path),
        "source_gpu_fastest_sha256": sha256_file(gpu_fastest_path),
        "source_gpu_lowest_memory_sha256": sha256_file(gpu_lowest_memory_path),
        "source_cpu_summary_sha256": sha256_file(cpu_summary_path),
        "source_cpu_aggregate_sha256": sha256_file(cpu_aggregate_path),
        "source_cpu_lowest_memory_sha256": sha256_file(cpu_lowest_memory_path),
        "gpu_audit_csv_path": str(gpu_audit_csv),
        "cpu_audit_csv_path": str(cpu_audit_csv),
        "all_checks_passed": True,
    }

    audit_json_path.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(f"Lock SHA-256: {lock_digest}")
    print(f"Benchmark ID: {benchmark_id}")
    print(f"GPU device: {gpu_device['device_name']}")
    print(f"GPU audited model artifacts: {len(gpu_audit_frame)}/{EXPECTED_GPU_MODEL_ARTIFACTS}")
    print(f"GPU batch-summary rows: {len(rebuilt_gpu_summary)}")
    print(f"GPU timed repeat rows: {len(rebuilt_gpu_repeats)}")
    print(f"GPU aggregate rows: {len(rebuilt_gpu_aggregate)}")
    print(f"CPU audited memory conditions: {len(cpu_audit_frame)}/{EXPECTED_CPU_MEMORY_ROWS}")
    print(f"CPU memory rows: {len(rebuilt_cpu_summary)}")
    print(f"CPU aggregate rows: {len(rebuilt_cpu_aggregate)}")
    print("GPU per-run timing summaries recomputed: True")
    print("GPU global tables reproduced: True")
    print("CPU global tables reproduced: True")
    print("CUDA memory consistency checks passed: True")
    print("CPU memory consistency checks passed: True")
    print("Training performed: False")
    print("Retuning performed: False")
    print("Test data accessed: False")
    print("Test predictions accessed: False")
    print("Test metrics accessed: False")
    print("Synthetic transformed inputs only: True")
    print("All checks passed: True")
    print(f"Saved GPU audit CSV: {gpu_audit_csv}")
    print(f"Saved CPU audit CSV: {cpu_audit_csv}")
    print(f"Saved audit JSON: {audit_json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())