from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# Set thread controls before importing numerical libraries.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import joblib
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from ids_revision.models.classical import canonical_baseline_name
from ids_revision.models.neural import (
    build_neural_model,
    canonical_variant_name,
)
from ids_revision.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark all locked final models on the same "
            "single-thread CPU using synthetic transformed inputs. "
            "No training, test-data access, or test inference occurs."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )

    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 256],
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=30,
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

    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def write_json_atomic(
    path: Path,
    payload: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def verify_lock(
    manifest: dict[str, Any],
) -> str:
    expected_digest = str(
        manifest["lock_sha256"]
    )

    core = {
        key: value
        for key, value in manifest.items()
        if key not in {
            "generated_utc",
            "lock_sha256",
        }
    }

    payload = json.dumps(
        core,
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


def canonical_model_name(
    value: str,
) -> str:
    try:
        return canonical_variant_name(value)
    except ValueError:
        return canonical_baseline_name(value)


def safe_component(
    value: str,
) -> str:
    normalized = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        str(value),
    )

    return normalized.strip("_")


def stable_seed(
    *parts: Any,
) -> int:
    payload = "|".join(
        str(part)
        for part in parts
    ).encode("utf-8")

    digest = hashlib.sha256(
        payload
    ).digest()

    return int.from_bytes(
        digest[:4],
        byteorder="big",
        signed=False,
    )


def benchmark_identifier(
    settings: dict[str, Any],
) -> str:
    payload = json.dumps(
        settings,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(
        payload
    ).hexdigest()[:16]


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


def benchmark_run_directory(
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


def filter_records(
    records: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    selected = list(records)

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
        requested = canonical_model_name(
            args.model
        )

        selected = [
            record
            for record in selected
            if canonical_model_name(
                record["model_name"]
            )
            == requested
        ]

    return selected


def set_single_thread_model(
    model: Any,
) -> None:
    if not hasattr(
        model,
        "get_params",
    ):
        return

    parameters = model.get_params(
        deep=False
    )

    updates: dict[str, Any] = {}

    if "n_jobs" in parameters:
        updates["n_jobs"] = 1

    if updates:
        model.set_params(
            **updates
        )


def normalize_neural_output(
    output: Any,
) -> torch.Tensor:
    if isinstance(
        output,
        (tuple, list),
    ):
        if not output:
            raise RuntimeError(
                "Neural model returned an empty sequence."
            )

        output = output[0]

    if not isinstance(
        output,
        torch.Tensor,
    ):
        raise TypeError(
            "Neural model output is not a tensor."
        )

    return output


def load_benchmark_target(
    config: dict[str, Any],
    lock_digest: str,
    record: dict[str, Any],
    seed: int,
) -> tuple[
    Any,
    Callable[[Any], Any],
    int,
    int,
    Path,
    Path,
]:
    source_directory = final_run_directory(
        config=config,
        lock_digest=lock_digest,
        record=record,
        seed=seed,
    )

    final_manifest_path = (
        source_directory
        / "final_run_manifest.json"
    )

    if not final_manifest_path.exists():
        raise FileNotFoundError(
            f"Missing final-run manifest: "
            f"{final_manifest_path}"
        )

    final_manifest = json.loads(
        final_manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if (
        final_manifest.get("status")
        != "completed"
    ):
        raise RuntimeError(
            f"Final run is not completed: "
            f"{final_manifest_path}"
        )

    if (
        final_manifest.get("lock_sha256")
        != lock_digest
    ):
        raise RuntimeError(
            f"Final-run lock mismatch: "
            f"{final_manifest_path}"
        )

    if bool(
        final_manifest.get(
            "test_used_for_selection",
            True,
        )
    ):
        raise RuntimeError(
            "Test-informed configuration selection detected."
        )

    input_dim = int(
        final_manifest[
            "input_feature_count"
        ]
    )

    class_count = len(
        final_manifest[
            "class_weights"
        ]
    )

    if input_dim < 1:
        raise RuntimeError(
            "Invalid input-feature count."
        )

    if class_count < 2:
        raise RuntimeError(
            "Invalid class count."
        )

    model_family = str(
        record["model_family"]
    )

    if model_family == "neural":
        model_path = (
            source_directory
            / "model_checkpoint.pt"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Missing neural checkpoint: {model_path}"
            )

        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=False,
        )

        if (
            checkpoint.get("lock_sha256")
            != lock_digest
        ):
            raise RuntimeError(
                f"Neural checkpoint lock mismatch: "
                f"{model_path}"
            )

        checkpoint_input_dim = len(
            checkpoint[
                "selected_indices"
            ]
        )

        checkpoint_class_count = len(
            checkpoint[
                "class_names"
            ]
        )

        if checkpoint_input_dim != input_dim:
            raise RuntimeError(
                "Checkpoint input dimension does not match "
                "the final-run manifest."
            )

        if checkpoint_class_count != class_count:
            raise RuntimeError(
                "Checkpoint class count does not match "
                "the final-run manifest."
            )

        hyperparameters = record[
            "hyperparameters"
        ]

        model, _ = build_neural_model(
            variant=record["model_name"],
            input_dim=input_dim,
            number_of_classes=
                class_count,
            hidden_dim=int(
                hyperparameters[
                    "hidden_dim"
                ]
            ),
            dropout=float(
                hyperparameters[
                    "dropout"
                ]
            ),
            channel_reduction=int(
                hyperparameters[
                    "channel_reduction"
                ]
            ),
        )

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ],
            strict=True,
        )

        model.to("cpu")
        model.eval()

        def invoke(
            input_value: torch.Tensor,
        ) -> torch.Tensor:
            with torch.inference_mode():
                output = model(
                    input_value
                )

                return normalize_neural_output(
                    output
                )

        return (
            model,
            invoke,
            input_dim,
            class_count,
            model_path,
            final_manifest_path,
        )

    if model_family == "classical":
        model_path = (
            source_directory
            / "model.joblib"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Missing classical model: {model_path}"
            )

        model = joblib.load(
            model_path
        )

        set_single_thread_model(
            model
        )

        if hasattr(
            model,
            "predict_proba",
        ):
            def invoke(
                input_value: np.ndarray,
            ) -> np.ndarray:
                return model.predict_proba(
                    input_value
                )
        else:
            def invoke(
                input_value: np.ndarray,
            ) -> np.ndarray:
                return model.predict(
                    input_value
                )

        return (
            model,
            invoke,
            input_dim,
            class_count,
            model_path,
            final_manifest_path,
        )

    raise ValueError(
        f"Unknown model family: {model_family}"
    )


def make_synthetic_input(
    model_family: str,
    input_dim: int,
    batch_size: int,
    random_seed: int,
) -> np.ndarray | torch.Tensor:
    generator = np.random.default_rng(
        random_seed
    )

    array = generator.uniform(
        low=0.0,
        high=1.0,
        size=(
            batch_size,
            input_dim,
        ),
    ).astype(
        np.float32
    )

    if model_family == "neural":
        return torch.from_numpy(
            array
        )

    return array


def validate_output(
    output: Any,
    batch_size: int,
) -> None:
    if isinstance(
        output,
        torch.Tensor,
    ):
        observed_rows = int(
            output.shape[0]
        )

    elif isinstance(
        output,
        np.ndarray,
    ):
        observed_rows = int(
            output.shape[0]
        )

    elif isinstance(
        output,
        list,
    ):
        if not output:
            raise RuntimeError(
                "Model returned an empty list."
            )

        observed_rows = int(
            np.asarray(
                output[0]
            ).shape[0]
        )

    else:
        observed_rows = int(
            np.asarray(
                output
            ).shape[0]
        )

    if observed_rows != batch_size:
        raise RuntimeError(
            "Benchmark output row count does not match "
            f"the batch size: expected={batch_size}, "
            f"observed={observed_rows}."
        )


def benchmark_batch(
    invoke: Callable[[Any], Any],
    input_value: Any,
    batch_size: int,
    warmup: int,
    repeats: int,
) -> tuple[
    list[dict[str, Any]],
    dict[str, float],
]:
    for _ in range(warmup):
        output = invoke(
            input_value
        )

    validate_output(
        output=output,
        batch_size=batch_size,
    )

    garbage_collection_enabled = (
        gc.isenabled()
    )

    gc.disable()

    latency_rows: list[
        dict[str, Any]
    ] = []

    try:
        for repetition in range(
            1,
            repeats + 1,
        ):
            start = time.perf_counter_ns()

            output = invoke(
                input_value
            )

            end = time.perf_counter_ns()

            elapsed_seconds = (
                end - start
            ) / 1_000_000_000.0

            latency_rows.append({
                "repetition":
                    repetition,
                "latency_seconds":
                    elapsed_seconds,
                "latency_milliseconds":
                    elapsed_seconds
                    * 1000.0,
                "latency_microseconds_per_row":
                    elapsed_seconds
                    * 1_000_000.0
                    / batch_size,
                "rows_per_second":
                    batch_size
                    / max(
                        elapsed_seconds,
                        1e-15,
                    ),
            })

    finally:
        if garbage_collection_enabled:
            gc.enable()

    validate_output(
        output=output,
        batch_size=batch_size,
    )

    latencies = np.asarray(
        [
            row[
                "latency_milliseconds"
            ]
            for row in latency_rows
        ],
        dtype=np.float64,
    )

    per_row = np.asarray(
        [
            row[
                "latency_microseconds_per_row"
            ]
            for row in latency_rows
        ],
        dtype=np.float64,
    )

    throughput = np.asarray(
        [
            row[
                "rows_per_second"
            ]
            for row in latency_rows
        ],
        dtype=np.float64,
    )

    summary = {
        "latency_milliseconds_mean":
            float(
                np.mean(latencies)
            ),
        "latency_milliseconds_std":
            float(
                np.std(
                    latencies,
                    ddof=1,
                )
            ),
        "latency_milliseconds_median":
            float(
                np.median(latencies)
            ),
        "latency_milliseconds_p95":
            float(
                np.percentile(
                    latencies,
                    95,
                )
            ),
        "latency_milliseconds_minimum":
            float(
                np.min(latencies)
            ),
        "latency_milliseconds_maximum":
            float(
                np.max(latencies)
            ),
        "latency_microseconds_per_row_median":
            float(
                np.median(per_row)
            ),
        "rows_per_second_median":
            float(
                np.median(
                    throughput
                )
            ),
    }

    return latency_rows, summary


def existing_benchmark_is_complete(
    directory: Path,
    lock_digest: str,
    benchmark_id: str,
) -> bool:
    manifest_path = (
        directory
        / "benchmark_manifest.json"
    )

    repeats_path = (
        directory
        / "latency_repeats.csv"
    )

    summary_path = (
        directory
        / "batch_summary.csv"
    )

    if not all(
        path.exists()
        for path in [
            manifest_path,
            repeats_path,
            summary_path,
        ]
    ):
        return False

    try:
        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )
    except Exception:
        return False

    return bool(
        manifest.get("status")
        == "completed"
        and manifest.get(
            "lock_sha256"
        )
        == lock_digest
        and manifest.get(
            "benchmark_id"
        )
        == benchmark_id
        and manifest.get(
            "test_data_accessed"
        )
        is False
        and manifest.get(
            "test_predictions_accessed"
        )
        is False
    )


def aggregate_across_seeds(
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

        for column in [
            "latency_milliseconds_median",
            "latency_milliseconds_p95",
            "latency_microseconds_per_row_median",
            "rows_per_second_median",
        ]:
            values = pd.to_numeric(
                group[column],
                errors="raise",
            ).to_numpy(
                dtype=np.float64
            )

            row[
                f"{column}_mean_across_seeds"
            ] = float(
                np.mean(values)
            )

            row[
                f"{column}_std_across_seeds"
            ] = float(
                np.std(
                    values,
                    ddof=1,
                )
            )

            row[
                f"{column}_minimum_across_seeds"
            ] = float(
                np.min(values)
            )

            row[
                f"{column}_maximum_across_seeds"
            ] = float(
                np.max(values)
            )

        rows.append(row)

    aggregate = pd.DataFrame(
        rows
    )

    aggregate[
        "latency_rank"
    ] = (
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


def main() -> int:
    args = parse_args()
    config = load_config(
        args.config
    )

    batch_sizes = sorted(
        set(
            int(value)
            for value in args.batch_sizes
        )
    )

    if any(
        value < 1
        for value in batch_sizes
    ):
        raise ValueError(
            "Batch sizes must be positive integers."
        )

    if args.warmup < 1:
        raise ValueError(
            "Warmup must be at least one."
        )

    if args.repeats < 2:
        raise ValueError(
            "Repeats must be at least two."
        )

    torch.set_num_threads(1)

    try:
        torch.set_num_interop_threads(
            1
        )
    except RuntimeError:
        pass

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
            f"Missing final lock: {lock_path}"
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
        audit.get(
            "all_passed",
            False,
        )
    ):
        raise RuntimeError(
            "Final evaluation integrity audit did not pass."
        )

    if int(
        audit.get(
            "passed_runs",
            0,
        )
    ) != 280:
        raise RuntimeError(
            "Expected 280 integrity-verified final runs."
        )

    benchmark_settings = {
        "schema_version": 1,
        "device": "cpu",
        "cpu_threads": 1,
        "batch_sizes": batch_sizes,
        "warmup_iterations":
            int(args.warmup),
        "measured_repetitions":
            int(args.repeats),
        "input_distribution":
            "deterministic_uniform_0_1_float32",
        "input_conversion_timed":
            False,
        "preprocessing_timed":
            False,
        "feature_extraction_timed":
            False,
        "disk_io_timed":
            False,
        "model_call_only":
            True,
    }

    benchmark_id = benchmark_identifier(
        benchmark_settings
    )

    records = filter_records(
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

        seeds = [
            int(args.seed)
        ]

    jobs = [
        (record, seed)
        for record in records
        for seed in seeds
    ]

    if not jobs:
        raise RuntimeError(
            "No benchmark jobs match the supplied filters."
        )

    completed_now = 0
    skipped_existing = 0
    failed = 0

    print(
        f"Lock SHA-256: {lock_digest}\n"
        f"Benchmark ID: {benchmark_id}\n"
        f"CPU threads: 1\n"
        f"Batch sizes: {batch_sizes}\n"
        f"Warmup iterations: {args.warmup}\n"
        f"Measured repetitions: {args.repeats}\n"
        f"Selected model artifacts: {len(jobs)}\n"
        "Test data accessed: False"
    )

    progress = tqdm(
        jobs,
        total=len(jobs),
        desc="Controlled CPU benchmark",
        unit="model",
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

        output_directory = (
            benchmark_run_directory(
                config=config,
                lock_digest=lock_digest,
                benchmark_id=
                    benchmark_id,
                record=record,
                seed=seed,
            )
        )

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        if existing_benchmark_is_complete(
            directory=
                output_directory,
            lock_digest=
                lock_digest,
            benchmark_id=
                benchmark_id,
        ):
            skipped_existing += 1

            print(
                f"[{run_number}/{len(jobs)}] skipped | "
                f"{record['dataset']} | "
                f"{record['task_mode']} | "
                f"{model_name} | seed={seed}"
            )

            continue

        failure_path = (
            output_directory
            / "failure_manifest.json"
        )

        try:
            (
                model,
                invoke,
                input_dim,
                class_count,
                model_path,
                final_manifest_path,
            ) = load_benchmark_target(
                config=config,
                lock_digest=lock_digest,
                record=record,
                seed=seed,
            )

            repeat_rows: list[
                dict[str, Any]
            ] = []

            batch_summary_rows: list[
                dict[str, Any]
            ] = []

            for batch_size in batch_sizes:
                input_seed = stable_seed(
                    lock_digest,
                    benchmark_id,
                    record["dataset"],
                    record["task_mode"],
                    model_name,
                    seed,
                    input_dim,
                    batch_size,
                )

                input_value = (
                    make_synthetic_input(
                        model_family=
                            record[
                                "model_family"
                            ],
                        input_dim=
                            input_dim,
                        batch_size=
                            batch_size,
                        random_seed=
                            input_seed,
                    )
                )

                (
                    batch_repeats,
                    batch_summary,
                ) = benchmark_batch(
                    invoke=invoke,
                    input_value=
                        input_value,
                    batch_size=
                        batch_size,
                    warmup=
                        int(args.warmup),
                    repeats=
                        int(args.repeats),
                )

                for repeat_row in batch_repeats:
                    repeat_rows.append({
                        "lock_sha256":
                            lock_digest,
                        "benchmark_id":
                            benchmark_id,
                        "dataset":
                            record[
                                "dataset"
                            ],
                        "task_mode":
                            record[
                                "task_mode"
                            ],
                        "model_family":
                            record[
                                "model_family"
                            ],
                        "model_name":
                            model_name,
                        "seed":
                            seed,
                        "input_feature_count":
                            input_dim,
                        "class_count":
                            class_count,
                        "batch_size":
                            batch_size,
                        **repeat_row,
                    })

                batch_summary_rows.append({
                    "lock_sha256":
                        lock_digest,
                    "benchmark_id":
                        benchmark_id,
                    "dataset":
                        record[
                            "dataset"
                        ],
                    "task_mode":
                        record[
                            "task_mode"
                        ],
                    "model_family":
                        record[
                            "model_family"
                        ],
                    "model_name":
                        model_name,
                    "seed":
                        seed,
                    "input_feature_count":
                        input_dim,
                    "class_count":
                        class_count,
                    "batch_size":
                        batch_size,
                    **batch_summary,
                })

            repeats_path = (
                output_directory
                / "latency_repeats.csv"
            )

            batch_summary_path = (
                output_directory
                / "batch_summary.csv"
            )

            pd.DataFrame(
                repeat_rows
            ).to_csv(
                repeats_path,
                index=False,
            )

            pd.DataFrame(
                batch_summary_rows
            ).to_csv(
                batch_summary_path,
                index=False,
            )

            write_json_atomic(
                output_directory
                / "benchmark_manifest.json",
                {
                    "generated_utc":
                        utc_now(),
                    "status":
                        "completed",
                    "lock_sha256":
                        lock_digest,
                    "benchmark_id":
                        benchmark_id,
                    "benchmark_settings":
                        benchmark_settings,
                    "dataset":
                        record["dataset"],
                    "task_mode":
                        record["task_mode"],
                    "model_family":
                        record[
                            "model_family"
                        ],
                    "model_name":
                        model_name,
                    "seed":
                        seed,
                    "input_feature_count":
                        input_dim,
                    "class_count":
                        class_count,
                    "source_model_path":
                        str(model_path),
                    "source_final_manifest_path":
                        str(
                            final_manifest_path
                        ),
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
                    "repeats_path":
                        str(repeats_path),
                    "batch_summary_path":
                        str(
                            batch_summary_path
                        ),
                },
            )

            if failure_path.exists():
                failure_path.unlink()

            completed_now += 1

            del model
            del invoke

            gc.collect()

        except Exception as error:
            failed += 1

            write_json_atomic(
                failure_path,
                {
                    "generated_utc":
                        utc_now(),
                    "status":
                        "failed",
                    "lock_sha256":
                        lock_digest,
                    "benchmark_id":
                        benchmark_id,
                    "dataset":
                        record["dataset"],
                    "task_mode":
                        record["task_mode"],
                    "model_name":
                        model_name,
                    "seed":
                        seed,
                    "test_data_accessed":
                        False,
                    "error":
                        repr(error),
                },
            )

            print(
                f"     failed: {error}"
            )

    artifact_summary_frames: list[
        pd.DataFrame
    ] = []

    repeat_frames: list[
        pd.DataFrame
    ] = []

    complete_jobs = 0

    for record, seed in jobs:
        directory = (
            benchmark_run_directory(
                config=config,
                lock_digest=lock_digest,
                benchmark_id=
                    benchmark_id,
                record=record,
                seed=seed,
            )
        )

        if not existing_benchmark_is_complete(
            directory=directory,
            lock_digest=lock_digest,
            benchmark_id=benchmark_id,
        ):
            continue

        artifact_summary_frames.append(
            pd.read_csv(
                directory
                / "batch_summary.csv"
            )
        )

        repeat_frames.append(
            pd.read_csv(
                directory
                / "latency_repeats.csv"
            )
        )

        complete_jobs += 1

    if complete_jobs != len(jobs):
        raise RuntimeError(
            f"Expected {len(jobs)} completed benchmark "
            f"artifacts, observed {complete_jobs}."
        )

    artifact_summary = pd.concat(
        artifact_summary_frames,
        ignore_index=True,
    )

    repeat_results = pd.concat(
        repeat_frames,
        ignore_index=True,
    )

    expected_summary_rows = (
        len(jobs)
        * len(batch_sizes)
    )

    expected_repeat_rows = (
        expected_summary_rows
        * int(args.repeats)
    )

    if len(
        artifact_summary
    ) != expected_summary_rows:
        raise RuntimeError(
            "Controlled benchmark summary-row mismatch."
        )

    if len(
        repeat_results
    ) != expected_repeat_rows:
        raise RuntimeError(
            "Controlled benchmark repeat-row mismatch."
        )

    aggregate = aggregate_across_seeds(
        artifact_summary
    )

    fastest = (
        aggregate.sort_values(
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

    result_directory = (
        Path(config["paths"]["output_dir"])
        / "final_results"
        / lock_digest[:16]
        / "controlled_cpu_benchmark"
        / benchmark_id
    )

    result_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    repeats_path = (
        result_directory
        / "controlled_cpu_latency_repeats.csv"
    )

    artifact_summary_path = (
        result_directory
        / "controlled_cpu_artifact_summary.csv"
    )

    aggregate_path = (
        result_directory
        / "controlled_cpu_five_seed_aggregate.csv"
    )

    fastest_path = (
        result_directory
        / "fastest_model_by_task_and_batch.csv"
    )

    manifest_path = (
        result_directory
        / "controlled_cpu_benchmark_manifest.json"
    )

    repeat_results.to_csv(
        repeats_path,
        index=False,
    )

    artifact_summary.to_csv(
        artifact_summary_path,
        index=False,
    )

    aggregate.to_csv(
        aggregate_path,
        index=False,
    )

    fastest.to_csv(
        fastest_path,
        index=False,
    )

    write_json_atomic(
        manifest_path,
        {
            "generated_utc":
                utc_now(),
            "status":
                "completed",
            "lock_sha256":
                lock_digest,
            "benchmark_id":
                benchmark_id,
            "benchmark_settings":
                benchmark_settings,
            "selected_model_artifacts":
                len(jobs),
            "completed_model_artifacts":
                complete_jobs,
            "batch_summary_rows":
                len(artifact_summary),
            "repeat_rows":
                len(repeat_results),
            "aggregate_group_count":
                len(aggregate),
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
            "interpretation": (
                "Single-thread CPU model-call latency on "
                "deterministic synthetic transformed feature "
                "vectors. Input conversion, preprocessing, "
                "feature extraction, disk I/O, and network "
                "transport are excluded."
            ),
            "repeats_path":
                str(repeats_path),
            "artifact_summary_path":
                str(
                    artifact_summary_path
                ),
            "aggregate_path":
                str(aggregate_path),
            "fastest_path":
                str(fastest_path),
            "all_checks_passed":
                True,
        },
    )

    print(
        "\nFastest model by dataset-task and batch size:\n"
    )

    print(
        fastest[
            [
                "dataset",
                "task_mode",
                "batch_size",
                "model_name",
                "input_feature_count",
                "latency_milliseconds_median_mean_across_seeds",
                "latency_milliseconds_p95_mean_across_seeds",
                "rows_per_second_median_mean_across_seeds",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nControlled CPU benchmark finished."
    )

    print(
        f"Completed now: {completed_now}"
    )

    print(
        f"Skipped existing: {skipped_existing}"
    )

    print(
        f"Failed: {failed}"
    )

    print(
        f"Completed model artifacts: "
        f"{complete_jobs}/{len(jobs)}"
    )

    print(
        f"Batch summary rows: "
        f"{len(artifact_summary)}"
    )

    print(
        f"Measured repeat rows: "
        f"{len(repeat_results)}"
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

    print(f"Saved: {repeats_path}")
    print(f"Saved: {artifact_summary_path}")
    print(f"Saved: {aggregate_path}")
    print(f"Saved: {fastest_path}")
    print(f"Saved: {manifest_path}")

    if failed:
        raise RuntimeError(
            "One or more controlled CPU benchmark "
            "jobs failed."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())