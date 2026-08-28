from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# Keep CPU-side classical inference controlled and reproducible.
# These environment variables must be set before importing numerical libraries.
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


INPUT_SEED_NAMESPACE = "controlled_extended_efficiency_v1"
SCHEMA_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extend the locked-model efficiency evidence with controlled "
            "GPU model-call latency/throughput and peak CUDA memory for the "
            "five PyTorch neural models, plus isolated-process CPU working-"
            "set memory for all seven evaluated model families. No training, "
            "retuning, test-data access, test-prediction access, or test "
            "inference is performed."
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
        help="Timed GPU repetitions per model/batch condition.",
    )

    parser.add_argument(
        "--memory-repeats",
        type=int,
        default=30,
        help=(
            "Inference calls used for GPU peak-memory capture and for the "
            "isolated-process CPU memory observation window."
        ),
    )

    parser.add_argument(
        "--cpu-memory-sample-ms",
        type=float,
        default=1.0,
        help=(
            "Sampling interval in milliseconds for observed CPU RSS during "
            "the isolated inference window."
        ),
    )

    parser.add_argument(
        "--gpu-index",
        type=int,
        default=0,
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
        "--skip-gpu",
        action="store_true",
        help="Skip the neural GPU latency/throughput/CUDA-memory benchmark.",
    )

    parser.add_argument(
        "--skip-cpu-memory",
        action="store_true",
        help="Skip isolated-process CPU working-set memory measurement.",
    )

    # Internal worker mode. Do not invoke directly during normal use.
    parser.add_argument(
        "--_cpu-memory-worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    parser.add_argument(
        "--_worker-batch-size",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )

    parser.add_argument(
        "--_worker-output",
        default=None,
        help=argparse.SUPPRESS,
    )

    parser.add_argument(
        "--_benchmark-id",
        default=None,
        help=argparse.SUPPRESS,
    )

    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(
    path: Path,
    payload: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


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


def stable_seed(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def benchmark_identifier(settings: dict[str, Any]) -> str:
    payload = json.dumps(
        settings,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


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
        / safe_component(record["model_name"])
        / f"seed_{seed}"
    )


def benchmark_artifact_root(
    config: dict[str, Any],
    lock_digest: str,
    benchmark_id: str,
) -> Path:
    return (
        Path(config["paths"]["artifact_dir"])
        / "controlled_gpu_memory_benchmark"
        / lock_digest[:16]
        / benchmark_id
    )


def gpu_run_directory(
    config: dict[str, Any],
    lock_digest: str,
    benchmark_id: str,
    record: dict[str, Any],
    seed: int,
) -> Path:
    return (
        benchmark_artifact_root(
            config=config,
            lock_digest=lock_digest,
            benchmark_id=benchmark_id,
        )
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
        benchmark_artifact_root(
            config=config,
            lock_digest=lock_digest,
            benchmark_id=benchmark_id,
        )
        / "cpu_memory"
        / record["dataset"]
        / record["task_mode"]
        / safe_component(record["model_name"])
        / f"seed_{seed}"
        / f"batch_{batch_size}"
    )


def result_directory(
    config: dict[str, Any],
    lock_digest: str,
    benchmark_id: str,
) -> Path:
    return (
        Path(config["paths"]["output_dir"])
        / "final_results"
        / lock_digest[:16]
        / "controlled_gpu_memory_benchmark"
        / benchmark_id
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
            if record["dataset"] == args.dataset
        ]

    if args.task is not None:
        selected = [
            record
            for record in selected
            if record["task_mode"] == args.task
        ]

    if args.model is not None:
        requested = canonical_model_name(args.model)
        selected = [
            record
            for record in selected
            if canonical_model_name(record["model_name"]) == requested
        ]

    return selected


def set_single_thread_model(model: Any) -> None:
    if not hasattr(model, "get_params"):
        return

    parameters = model.get_params(deep=False)
    updates: dict[str, Any] = {}

    if "n_jobs" in parameters:
        updates["n_jobs"] = 1

    if updates:
        model.set_params(**updates)


def normalize_neural_output(output: Any) -> torch.Tensor:
    if isinstance(output, (tuple, list)):
        if not output:
            raise RuntimeError("Neural model returned an empty sequence.")
        output = output[0]

    if not isinstance(output, torch.Tensor):
        raise TypeError("Neural model output is not a tensor.")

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
    """
    Load the already-trained locked model artifact only.

    This deliberately mirrors the validated loading path in
    scripts/27_run_controlled_cpu_benchmark.py. It never trains, tunes,
    reads test features/labels, or performs predictive test inference.
    """
    source_directory = final_run_directory(
        config=config,
        lock_digest=lock_digest,
        record=record,
        seed=seed,
    )

    final_manifest_path = source_directory / "final_run_manifest.json"

    if not final_manifest_path.exists():
        raise FileNotFoundError(
            f"Missing final-run manifest: {final_manifest_path}"
        )

    final_manifest = json.loads(
        final_manifest_path.read_text(encoding="utf-8")
    )

    if final_manifest.get("status") != "completed":
        raise RuntimeError(
            f"Final run is not completed: {final_manifest_path}"
        )

    if final_manifest.get("lock_sha256") != lock_digest:
        raise RuntimeError(
            f"Final-run lock mismatch: {final_manifest_path}"
        )

    if bool(final_manifest.get("test_used_for_selection", True)):
        raise RuntimeError("Test-informed configuration selection detected.")

    input_dim = int(final_manifest["input_feature_count"])
    class_count = len(final_manifest["class_weights"])

    if input_dim < 1:
        raise RuntimeError("Invalid input-feature count.")

    if class_count < 2:
        raise RuntimeError("Invalid class count.")

    model_family = str(record["model_family"])

    if model_family == "neural":
        model_path = source_directory / "model_checkpoint.pt"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Missing neural checkpoint: {model_path}"
            )

        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=False,
        )

        if checkpoint.get("lock_sha256") != lock_digest:
            raise RuntimeError(
                f"Neural checkpoint lock mismatch: {model_path}"
            )

        checkpoint_input_dim = len(checkpoint["selected_indices"])
        checkpoint_class_count = len(checkpoint["class_names"])

        if checkpoint_input_dim != input_dim:
            raise RuntimeError(
                "Checkpoint input dimension does not match the final-run "
                "manifest."
            )

        if checkpoint_class_count != class_count:
            raise RuntimeError(
                "Checkpoint class count does not match the final-run manifest."
            )

        hyperparameters = record["hyperparameters"]

        model, _ = build_neural_model(
            variant=record["model_name"],
            input_dim=input_dim,
            number_of_classes=class_count,
            hidden_dim=int(hyperparameters["hidden_dim"]),
            dropout=float(hyperparameters["dropout"]),
            channel_reduction=int(hyperparameters["channel_reduction"]),
        )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        model.to("cpu")
        model.eval()

        def invoke(input_value: torch.Tensor) -> torch.Tensor:
            with torch.inference_mode():
                output = model(input_value)
                return normalize_neural_output(output)

        return (
            model,
            invoke,
            input_dim,
            class_count,
            model_path,
            final_manifest_path,
        )

    if model_family == "classical":
        model_path = source_directory / "model.joblib"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Missing classical model: {model_path}"
            )

        model = joblib.load(model_path)
        set_single_thread_model(model)

        if hasattr(model, "predict_proba"):

            def invoke(input_value: np.ndarray) -> np.ndarray:
                return model.predict_proba(input_value)

        else:

            def invoke(input_value: np.ndarray) -> np.ndarray:
                return model.predict(input_value)

        return (
            model,
            invoke,
            input_dim,
            class_count,
            model_path,
            final_manifest_path,
        )

    raise ValueError(f"Unknown model family: {model_family}")


def make_synthetic_input(
    model_family: str,
    input_dim: int,
    batch_size: int,
    random_seed: int,
) -> np.ndarray | torch.Tensor:
    generator = np.random.default_rng(random_seed)

    array = generator.uniform(
        low=0.0,
        high=1.0,
        size=(batch_size, input_dim),
    ).astype(np.float32)

    if model_family == "neural":
        return torch.from_numpy(array)

    return array


def validate_output(output: Any, batch_size: int) -> None:
    if isinstance(output, torch.Tensor):
        observed_rows = int(output.shape[0])
    elif isinstance(output, np.ndarray):
        observed_rows = int(output.shape[0])
    elif isinstance(output, list):
        if not output:
            raise RuntimeError("Model returned an empty list.")
        observed_rows = int(np.asarray(output[0]).shape[0])
    else:
        observed_rows = int(np.asarray(output).shape[0])

    if observed_rows != batch_size:
        raise RuntimeError(
            "Benchmark output row count does not match the batch size: "
            f"expected={batch_size}, observed={observed_rows}."
        )


def gpu_device_metadata(gpu_index: int) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in the active PyTorch environment."
        )

    device_count = int(torch.cuda.device_count())

    if gpu_index < 0 or gpu_index >= device_count:
        raise ValueError(
            f"Invalid --gpu-index {gpu_index}; available CUDA device count="
            f"{device_count}."
        )

    properties = torch.cuda.get_device_properties(gpu_index)

    return {
        "gpu_index": int(gpu_index),
        "device_name": str(properties.name),
        "total_memory_bytes": int(properties.total_memory),
        "total_memory_mib": float(properties.total_memory / (1024.0 ** 2)),
        "compute_capability_major": int(properties.major),
        "compute_capability_minor": int(properties.minor),
        "torch_version": str(torch.__version__),
        "torch_cuda_runtime": (
            None if torch.version.cuda is None else str(torch.version.cuda)
        ),
        "cudnn_version": (
            None
            if torch.backends.cudnn.version() is None
            else int(torch.backends.cudnn.version())
        ),
    }


def measure_gpu_peak_memory(
    invoke: Callable[[Any], Any],
    input_value: torch.Tensor,
    batch_size: int,
    device: torch.device,
    memory_repeats: int,
) -> dict[str, float]:
    # Remove only unused cached blocks. Model parameters and the input tensor
    # remain allocated and are therefore included in the baseline footprint.
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    baseline_allocated = int(torch.cuda.memory_allocated(device))
    baseline_reserved = int(torch.cuda.memory_reserved(device))

    torch.cuda.reset_peak_memory_stats(device)

    output: Any = None

    for _ in range(memory_repeats):
        output = invoke(input_value)

    torch.cuda.synchronize(device)

    validate_output(output=output, batch_size=batch_size)

    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))

    current_allocated = int(torch.cuda.memory_allocated(device))
    current_reserved = int(torch.cuda.memory_reserved(device))

    del output
    torch.cuda.synchronize(device)

    mib = 1024.0 ** 2

    return {
        "gpu_baseline_allocated_bytes": baseline_allocated,
        "gpu_baseline_allocated_mib": baseline_allocated / mib,
        "gpu_baseline_reserved_bytes": baseline_reserved,
        "gpu_baseline_reserved_mib": baseline_reserved / mib,
        "gpu_peak_allocated_bytes": peak_allocated,
        "gpu_peak_allocated_mib": peak_allocated / mib,
        "gpu_peak_reserved_bytes": peak_reserved,
        "gpu_peak_reserved_mib": peak_reserved / mib,
        "gpu_incremental_peak_allocated_bytes": max(
            0, peak_allocated - baseline_allocated
        ),
        "gpu_incremental_peak_allocated_mib": max(
            0, peak_allocated - baseline_allocated
        )
        / mib,
        "gpu_incremental_peak_reserved_bytes": max(
            0, peak_reserved - baseline_reserved
        ),
        "gpu_incremental_peak_reserved_mib": max(
            0, peak_reserved - baseline_reserved
        )
        / mib,
        "gpu_current_allocated_after_measurement_bytes": current_allocated,
        "gpu_current_reserved_after_measurement_bytes": current_reserved,
    }


def benchmark_gpu_batch(
    invoke: Callable[[Any], Any],
    input_value: torch.Tensor,
    batch_size: int,
    warmup: int,
    repeats: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    output: Any = None

    for _ in range(warmup):
        output = invoke(input_value)

    torch.cuda.synchronize(device)
    validate_output(output=output, batch_size=batch_size)

    garbage_collection_enabled = gc.isenabled()
    gc.disable()

    latency_rows: list[dict[str, Any]] = []

    try:
        for repetition in range(1, repeats + 1):
            # Explicit synchronization is required because CUDA kernels launch
            # asynchronously relative to the host timer.
            torch.cuda.synchronize(device)
            start = time.perf_counter_ns()

            output = invoke(input_value)

            torch.cuda.synchronize(device)
            end = time.perf_counter_ns()

            elapsed_seconds = (end - start) / 1_000_000_000.0

            latency_rows.append(
                {
                    "repetition": repetition,
                    "latency_seconds": elapsed_seconds,
                    "latency_milliseconds": elapsed_seconds * 1000.0,
                    "latency_microseconds_per_row": (
                        elapsed_seconds * 1_000_000.0 / batch_size
                    ),
                    "rows_per_second": batch_size
                    / max(elapsed_seconds, 1e-15),
                }
            )

    finally:
        if garbage_collection_enabled:
            gc.enable()

    validate_output(output=output, batch_size=batch_size)

    latencies = np.asarray(
        [row["latency_milliseconds"] for row in latency_rows],
        dtype=np.float64,
    )

    per_row = np.asarray(
        [row["latency_microseconds_per_row"] for row in latency_rows],
        dtype=np.float64,
    )

    throughput = np.asarray(
        [row["rows_per_second"] for row in latency_rows],
        dtype=np.float64,
    )

    summary = {
        "latency_milliseconds_mean": float(np.mean(latencies)),
        "latency_milliseconds_std": float(np.std(latencies, ddof=1)),
        "latency_milliseconds_median": float(np.median(latencies)),
        "latency_milliseconds_p95": float(np.percentile(latencies, 95)),
        "latency_milliseconds_minimum": float(np.min(latencies)),
        "latency_milliseconds_maximum": float(np.max(latencies)),
        "latency_microseconds_per_row_median": float(np.median(per_row)),
        "rows_per_second_median": float(np.median(throughput)),
    }

    del output

    return latency_rows, summary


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
                group["model_file_size_bytes"],
                errors="raise",
            ).to_numpy(dtype=np.float64)

            row["model_file_size_bytes_mean_across_seeds"] = float(
                np.mean(sizes)
            )
            row["model_file_size_mib_mean_across_seeds"] = float(
                np.mean(sizes) / (1024.0 ** 2)
            )

        for column in metric_columns:
            values = pd.to_numeric(
                group[column],
                errors="raise",
            ).to_numpy(dtype=np.float64)

            if not np.isfinite(values).all():
                raise RuntimeError(
                    f"Non-finite values detected in aggregate metric {column}."
                )

            row[f"{column}_mean_across_seeds"] = float(np.mean(values))
            row[f"{column}_std_across_seeds"] = float(
                np.std(values, ddof=1)
            )
            row[f"{column}_minimum_across_seeds"] = float(np.min(values))
            row[f"{column}_maximum_across_seeds"] = float(np.max(values))

        rows.append(row)

    return pd.DataFrame(rows).sort_values(
        [
            "dataset",
            "task_mode",
            "batch_size",
            "model_name",
        ],
        kind="stable",
    ).reset_index(drop=True)


def gpu_existing_is_complete(
    directory: Path,
    lock_digest: str,
    benchmark_id: str,
    expected_batch_sizes: list[int],
    expected_repeats: int,
) -> bool:
    manifest_path = directory / "gpu_benchmark_manifest.json"
    repeats_path = directory / "gpu_latency_repeats.csv"
    summary_path = directory / "gpu_batch_summary.csv"

    if not all(
        path.exists()
        for path in [manifest_path, repeats_path, summary_path]
    ):
        return False

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary = pd.read_csv(summary_path)
        repeats = pd.read_csv(repeats_path)
    except Exception:
        return False

    if not bool(
        manifest.get("status") == "completed"
        and manifest.get("lock_sha256") == lock_digest
        and manifest.get("benchmark_id") == benchmark_id
        and manifest.get("training_performed") is False
        and manifest.get("test_data_accessed") is False
        and manifest.get("test_predictions_accessed") is False
        and manifest.get("test_metrics_accessed") is False
        and manifest.get("test_inference_performed") is False
        and manifest.get("synthetic_input_only") is True
    ):
        return False

    observed_batches = sorted(
        int(value) for value in summary["batch_size"].tolist()
    )

    if observed_batches != sorted(expected_batch_sizes):
        return False

    expected_repeat_rows = len(expected_batch_sizes) * expected_repeats

    return len(repeats) == expected_repeat_rows


def cpu_memory_existing_is_complete(
    directory: Path,
    lock_digest: str,
    benchmark_id: str,
    batch_size: int,
) -> bool:
    result_path = directory / "cpu_memory_result.json"

    if not result_path.exists():
        return False

    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception:
        return False

    return bool(
        result.get("status") == "completed"
        and result.get("lock_sha256") == lock_digest
        and result.get("benchmark_id") == benchmark_id
        and int(result.get("batch_size", -1)) == int(batch_size)
        and result.get("training_performed") is False
        and result.get("test_data_accessed") is False
        and result.get("test_predictions_accessed") is False
        and result.get("test_metrics_accessed") is False
        and result.get("test_inference_performed") is False
        and result.get("synthetic_input_only") is True
    )


# ---------------------------------------------------------------------------
# CPU working-set measurement helpers
# ---------------------------------------------------------------------------


def _windows_memory_snapshot() -> tuple[int, int]:
    """Return (current_working_set_bytes, lifetime_peak_working_set_bytes)."""

    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    get_current_process = ctypes.windll.kernel32.GetCurrentProcess
    get_current_process.argtypes = []
    get_current_process.restype = wintypes.HANDLE

    get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_process_memory_info.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
        wintypes.DWORD,
    ]
    get_process_memory_info.restype = wintypes.BOOL

    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)

    process_handle = get_current_process()

    success = get_process_memory_info(
        process_handle,
        ctypes.byref(counters),
        counters.cb,
    )

    if not success:
        raise OSError("GetProcessMemoryInfo failed.")

    return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)


def _psutil_memory_snapshot() -> tuple[int, int]:
    try:
        import psutil  # type: ignore
    except ImportError as error:
        raise RuntimeError(
            "Non-Windows CPU memory measurement requires psutil. "
            "Install it with: pip install psutil"
        ) from error

    info = psutil.Process(os.getpid()).memory_info()
    current = int(info.rss)
    peak = int(getattr(info, "peak_wset", current))
    return current, peak


def process_memory_snapshot() -> tuple[int, int]:
    if os.name == "nt":
        return _windows_memory_snapshot()
    return _psutil_memory_snapshot()


def observe_cpu_inference_memory(
    invoke: Callable[[Any], Any],
    input_value: Any,
    batch_size: int,
    warmup: int,
    memory_repeats: int,
    sample_interval_ms: float,
) -> dict[str, Any]:
    output: Any = None

    for _ in range(warmup):
        output = invoke(input_value)

    validate_output(output=output, batch_size=batch_size)

    # Stabilize Python-managed objects before the observation window.
    gc.collect()

    baseline_rss, lifetime_peak_before = process_memory_snapshot()

    samples: list[int] = [int(baseline_rss)]
    stop_event = threading.Event()
    sampling_error: list[str] = []

    interval_seconds = max(sample_interval_ms / 1000.0, 0.0001)

    def sampler() -> None:
        try:
            while not stop_event.is_set():
                current_rss, _ = process_memory_snapshot()
                samples.append(int(current_rss))
                stop_event.wait(interval_seconds)
        except Exception as error:  # pragma: no cover - defensive
            sampling_error.append(repr(error))
            stop_event.set()

    thread = threading.Thread(
        target=sampler,
        name="cpu-rss-sampler",
        daemon=True,
    )

    garbage_collection_enabled = gc.isenabled()
    gc.disable()

    thread.start()

    try:
        for _ in range(memory_repeats):
            output = invoke(input_value)
    finally:
        stop_event.set()
        thread.join(timeout=10.0)

        if garbage_collection_enabled:
            gc.enable()

    if thread.is_alive():
        raise RuntimeError("CPU RSS sampler thread did not terminate.")

    if sampling_error:
        raise RuntimeError(
            "CPU RSS sampling failed: " + sampling_error[0]
        )

    validate_output(output=output, batch_size=batch_size)

    final_rss, lifetime_peak_after = process_memory_snapshot()
    samples.append(int(final_rss))

    observed_peak = int(max(samples))
    observed_increment = max(0, observed_peak - int(baseline_rss))

    mib = 1024.0 ** 2

    return {
        "cpu_memory_measurement": (
            "isolated_process_observed_rss_during_repeated_model_calls"
        ),
        "cpu_rss_baseline_bytes": int(baseline_rss),
        "cpu_rss_baseline_mib": float(baseline_rss / mib),
        "cpu_observed_peak_rss_bytes": observed_peak,
        "cpu_observed_peak_rss_mib": float(observed_peak / mib),
        "cpu_observed_incremental_peak_rss_bytes": observed_increment,
        "cpu_observed_incremental_peak_rss_mib": float(
            observed_increment / mib
        ),
        "cpu_rss_after_inference_bytes": int(final_rss),
        "cpu_rss_after_inference_mib": float(final_rss / mib),
        "cpu_process_lifetime_peak_working_set_before_bytes": int(
            lifetime_peak_before
        ),
        "cpu_process_lifetime_peak_working_set_after_bytes": int(
            lifetime_peak_after
        ),
        "cpu_process_lifetime_peak_working_set_after_mib": float(
            lifetime_peak_after / mib
        ),
        "cpu_rss_sample_count": int(len(samples)),
        "cpu_rss_sample_interval_ms": float(sample_interval_ms),
        "cpu_memory_repetitions": int(memory_repeats),
    }


def resolve_exact_record(
    lock_manifest: dict[str, Any],
    dataset: str,
    task: str,
    model: str,
) -> dict[str, Any]:
    canonical_requested = canonical_model_name(model)

    matches = [
        record
        for record in lock_manifest["configurations"]
        if record["dataset"] == dataset
        and record["task_mode"] == task
        and canonical_model_name(record["model_name"])
        == canonical_requested
    ]

    if len(matches) != 1:
        raise RuntimeError(
            "Could not resolve exactly one locked configuration for "
            f"dataset={dataset}, task={task}, model={model}. "
            f"Matches={len(matches)}"
        )

    return matches[0]


def run_cpu_memory_worker(args: argparse.Namespace) -> int:
    if args.dataset is None:
        raise ValueError("CPU memory worker requires --dataset.")
    if args.task is None:
        raise ValueError("CPU memory worker requires --task.")
    if args.model is None:
        raise ValueError("CPU memory worker requires --model.")
    if args.seed is None:
        raise ValueError("CPU memory worker requires --seed.")
    if args._worker_batch_size is None:
        raise ValueError("CPU memory worker requires --_worker-batch-size.")
    if args._worker_output is None:
        raise ValueError("CPU memory worker requires --_worker-output.")
    if args._benchmark_id is None:
        raise ValueError("CPU memory worker requires --_benchmark-id.")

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
        raise FileNotFoundError(f"Missing final lock: {lock_path}")

    if not audit_path.exists():
        raise FileNotFoundError(
            f"Missing final integrity audit: {audit_path}"
        )

    lock_manifest = json.loads(lock_path.read_text(encoding="utf-8"))
    lock_digest = verify_lock(lock_manifest)

    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    if not bool(audit.get("all_passed", False)):
        raise RuntimeError("Final evaluation integrity audit did not pass.")

    if int(audit.get("passed_runs", 0)) != 280:
        raise RuntimeError("Expected 280 integrity-verified final runs.")

    seed = int(args.seed)

    if seed not in [int(value) for value in lock_manifest["final_seeds"]]:
        raise ValueError(f"Seed is not locked: {seed}")

    record = resolve_exact_record(
        lock_manifest=lock_manifest,
        dataset=str(args.dataset),
        task=str(args.task),
        model=str(args.model),
    )

    batch_size = int(args._worker_batch_size)

    if batch_size < 1:
        raise ValueError("Worker batch size must be positive.")

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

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

    model_name = canonical_model_name(record["model_name"])

    input_seed = stable_seed(
        lock_digest,
        INPUT_SEED_NAMESPACE,
        record["dataset"],
        record["task_mode"],
        model_name,
        seed,
        input_dim,
        batch_size,
    )

    input_value = make_synthetic_input(
        model_family=record["model_family"],
        input_dim=input_dim,
        batch_size=batch_size,
        random_seed=input_seed,
    )

    memory = observe_cpu_inference_memory(
        invoke=invoke,
        input_value=input_value,
        batch_size=batch_size,
        warmup=int(args.warmup),
        memory_repeats=int(args.memory_repeats),
        sample_interval_ms=float(args.cpu_memory_sample_ms),
    )

    model_file_size_bytes = int(model_path.stat().st_size)

    payload = {
        "generated_utc": utc_now(),
        "status": "completed",
        "schema_version": SCHEMA_VERSION,
        "lock_sha256": lock_digest,
        "benchmark_id": str(args._benchmark_id),
        "dataset": record["dataset"],
        "task_mode": record["task_mode"],
        "model_family": record["model_family"],
        "model_name": model_name,
        "seed": seed,
        "batch_size": batch_size,
        "input_feature_count": input_dim,
        "class_count": class_count,
        "source_model_path": str(model_path),
        "source_final_manifest_path": str(final_manifest_path),
        "model_file_size_bytes": model_file_size_bytes,
        "model_file_size_mib": float(
            model_file_size_bytes / (1024.0 ** 2)
        ),
        "cpu_threads": 1,
        "synthetic_input_distribution": (
            "deterministic_uniform_0_1_float32"
        ),
        "input_conversion_timed": False,
        "preprocessing_timed": False,
        "feature_extraction_timed": False,
        "disk_io_timed": False,
        "model_call_memory_window_only": True,
        "training_performed": False,
        "retuning_performed": False,
        "test_data_accessed": False,
        "test_predictions_accessed": False,
        "test_metrics_accessed": False,
        "test_inference_performed": False,
        "synthetic_input_only": True,
        **memory,
    }

    output_path = Path(args._worker_output)
    write_json_atomic(output_path, payload)

    del model
    del invoke
    gc.collect()

    return 0


def run_gpu_jobs(
    args: argparse.Namespace,
    config: dict[str, Any],
    lock_digest: str,
    benchmark_id: str,
    records: list[dict[str, Any]],
    seeds: list[int],
    batch_sizes: list[int],
    device_metadata: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    neural_records = [
        record for record in records if record["model_family"] == "neural"
    ]

    jobs = [
        (record, seed)
        for record in neural_records
        for seed in seeds
    ]

    if not jobs:
        print("No neural GPU jobs match the selected filters.")
        return pd.DataFrame(), pd.DataFrame()

    device = torch.device(f"cuda:{int(args.gpu_index)}")

    completed_now = 0
    skipped_existing = 0
    failed = 0

    print(
        "\nGPU benchmark scope:\n"
        f"  Device: {device_metadata['device_name']}\n"
        f"  GPU index: {args.gpu_index}\n"
        f"  Neural model artifacts: {len(jobs)}\n"
        f"  Batch sizes: {batch_sizes}\n"
        f"  Warmup iterations: {args.warmup}\n"
        f"  Timed repetitions: {args.repeats}\n"
        f"  Peak-memory repetitions: {args.memory_repeats}\n"
        "  Host-to-device input transfer timed: False\n"
        "  Training performed: False\n"
        "  Test data accessed: False"
    )

    progress = tqdm(
        jobs,
        total=len(jobs),
        desc="Controlled GPU benchmark",
        unit="model",
        dynamic_ncols=True,
    )

    for run_number, (record, seed) in enumerate(progress, start=1):
        model_name = canonical_model_name(record["model_name"])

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

        output_directory = gpu_run_directory(
            config=config,
            lock_digest=lock_digest,
            benchmark_id=benchmark_id,
            record=record,
            seed=seed,
        )
        output_directory.mkdir(parents=True, exist_ok=True)

        if gpu_existing_is_complete(
            directory=output_directory,
            lock_digest=lock_digest,
            benchmark_id=benchmark_id,
            expected_batch_sizes=batch_sizes,
            expected_repeats=int(args.repeats),
        ):
            skipped_existing += 1
            print(
                f"[{run_number}/{len(jobs)}] skipped GPU | "
                f"{record['dataset']} | {record['task_mode']} | "
                f"{model_name} | seed={seed}"
            )
            continue

        failure_path = output_directory / "gpu_failure_manifest.json"

        model: Any = None
        invoke: Any = None
        input_value: Any = None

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

            if record["model_family"] != "neural":
                raise RuntimeError(
                    "A non-neural model reached the GPU benchmark path."
                )

            model.to(device)
            model.eval()
            torch.cuda.synchronize(device)

            repeat_rows: list[dict[str, Any]] = []
            batch_summary_rows: list[dict[str, Any]] = []

            model_file_size_bytes = int(model_path.stat().st_size)

            for batch_size in batch_sizes:
                input_seed = stable_seed(
                    lock_digest,
                    INPUT_SEED_NAMESPACE,
                    record["dataset"],
                    record["task_mode"],
                    model_name,
                    seed,
                    input_dim,
                    batch_size,
                )

                cpu_input = make_synthetic_input(
                    model_family="neural",
                    input_dim=input_dim,
                    batch_size=batch_size,
                    random_seed=input_seed,
                )

                if not isinstance(cpu_input, torch.Tensor):
                    raise TypeError(
                        "Neural synthetic input was not a torch.Tensor."
                    )

                input_value = cpu_input.to(
                    device=device,
                    dtype=torch.float32,
                    non_blocking=False,
                )

                del cpu_input
                torch.cuda.synchronize(device)

                memory_summary = measure_gpu_peak_memory(
                    invoke=invoke,
                    input_value=input_value,
                    batch_size=batch_size,
                    device=device,
                    memory_repeats=int(args.memory_repeats),
                )

                batch_repeats, latency_summary = benchmark_gpu_batch(
                    invoke=invoke,
                    input_value=input_value,
                    batch_size=batch_size,
                    warmup=int(args.warmup),
                    repeats=int(args.repeats),
                    device=device,
                )

                for repeat_row in batch_repeats:
                    repeat_rows.append(
                        {
                            "lock_sha256": lock_digest,
                            "benchmark_id": benchmark_id,
                            "dataset": record["dataset"],
                            "task_mode": record["task_mode"],
                            "model_family": record["model_family"],
                            "model_name": model_name,
                            "seed": seed,
                            "input_feature_count": input_dim,
                            "class_count": class_count,
                            "batch_size": batch_size,
                            "gpu_index": int(args.gpu_index),
                            "gpu_device_name": device_metadata[
                                "device_name"
                            ],
                            **repeat_row,
                        }
                    )

                batch_summary_rows.append(
                    {
                        "lock_sha256": lock_digest,
                        "benchmark_id": benchmark_id,
                        "dataset": record["dataset"],
                        "task_mode": record["task_mode"],
                        "model_family": record["model_family"],
                        "model_name": model_name,
                        "seed": seed,
                        "input_feature_count": input_dim,
                        "class_count": class_count,
                        "batch_size": batch_size,
                        "gpu_index": int(args.gpu_index),
                        "gpu_device_name": device_metadata["device_name"],
                        "model_file_size_bytes": model_file_size_bytes,
                        "model_file_size_mib": float(
                            model_file_size_bytes / (1024.0 ** 2)
                        ),
                        **latency_summary,
                        **memory_summary,
                    }
                )

                del input_value
                input_value = None
                gc.collect()
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
                torch.cuda.synchronize(device)

            repeats_path = output_directory / "gpu_latency_repeats.csv"
            summary_path = output_directory / "gpu_batch_summary.csv"

            pd.DataFrame(repeat_rows).to_csv(repeats_path, index=False)
            pd.DataFrame(batch_summary_rows).to_csv(
                summary_path,
                index=False,
            )

            write_json_atomic(
                output_directory / "gpu_benchmark_manifest.json",
                {
                    "generated_utc": utc_now(),
                    "status": "completed",
                    "schema_version": SCHEMA_VERSION,
                    "lock_sha256": lock_digest,
                    "benchmark_id": benchmark_id,
                    "dataset": record["dataset"],
                    "task_mode": record["task_mode"],
                    "model_family": record["model_family"],
                    "model_name": model_name,
                    "seed": seed,
                    "input_feature_count": input_dim,
                    "class_count": class_count,
                    "source_model_path": str(model_path),
                    "source_final_manifest_path": str(final_manifest_path),
                    "model_file_size_bytes": model_file_size_bytes,
                    "gpu_device": device_metadata,
                    "batch_sizes": batch_sizes,
                    "warmup_iterations": int(args.warmup),
                    "measured_repetitions": int(args.repeats),
                    "memory_repetitions": int(args.memory_repeats),
                    "synthetic_input_distribution": (
                        "deterministic_uniform_0_1_float32"
                    ),
                    "input_resident_on_gpu_before_timing": True,
                    "host_to_device_transfer_timed": False,
                    "preprocessing_timed": False,
                    "feature_extraction_timed": False,
                    "disk_io_timed": False,
                    "model_call_only": True,
                    "cuda_synchronize_before_and_after_timing": True,
                    "training_performed": False,
                    "retuning_performed": False,
                    "test_data_accessed": False,
                    "test_predictions_accessed": False,
                    "test_metrics_accessed": False,
                    "test_inference_performed": False,
                    "synthetic_input_only": True,
                    "repeats_path": str(repeats_path),
                    "batch_summary_path": str(summary_path),
                },
            )

            if failure_path.exists():
                failure_path.unlink()

            completed_now += 1

        except Exception as error:
            failed += 1

            write_json_atomic(
                failure_path,
                {
                    "generated_utc": utc_now(),
                    "status": "failed",
                    "schema_version": SCHEMA_VERSION,
                    "lock_sha256": lock_digest,
                    "benchmark_id": benchmark_id,
                    "dataset": record["dataset"],
                    "task_mode": record["task_mode"],
                    "model_name": model_name,
                    "seed": seed,
                    "training_performed": False,
                    "retuning_performed": False,
                    "test_data_accessed": False,
                    "error": repr(error),
                },
            )

            print(f"     GPU failed: {error}")

        finally:
            if input_value is not None:
                del input_value
            if invoke is not None:
                del invoke
            if model is not None:
                del model

            gc.collect()

            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize(device)
                except Exception:
                    pass

    summary_frames: list[pd.DataFrame] = []
    repeat_frames: list[pd.DataFrame] = []
    complete_jobs = 0

    for record, seed in jobs:
        directory = gpu_run_directory(
            config=config,
            lock_digest=lock_digest,
            benchmark_id=benchmark_id,
            record=record,
            seed=seed,
        )

        if not gpu_existing_is_complete(
            directory=directory,
            lock_digest=lock_digest,
            benchmark_id=benchmark_id,
            expected_batch_sizes=batch_sizes,
            expected_repeats=int(args.repeats),
        ):
            continue

        summary_frames.append(pd.read_csv(directory / "gpu_batch_summary.csv"))
        repeat_frames.append(pd.read_csv(directory / "gpu_latency_repeats.csv"))
        complete_jobs += 1

    if complete_jobs != len(jobs):
        raise RuntimeError(
            f"Expected {len(jobs)} completed GPU model artifacts, "
            f"observed {complete_jobs}."
        )

    artifact_summary = pd.concat(summary_frames, ignore_index=True)
    repeat_results = pd.concat(repeat_frames, ignore_index=True)

    expected_summary_rows = len(jobs) * len(batch_sizes)
    expected_repeat_rows = expected_summary_rows * int(args.repeats)

    if len(artifact_summary) != expected_summary_rows:
        raise RuntimeError("GPU benchmark summary-row mismatch.")

    if len(repeat_results) != expected_repeat_rows:
        raise RuntimeError("GPU benchmark repeat-row mismatch.")

    print(
        "\nGPU benchmark finished.\n"
        f"  Completed now: {completed_now}\n"
        f"  Skipped existing: {skipped_existing}\n"
        f"  Failed: {failed}\n"
        f"  Completed neural model artifacts: {complete_jobs}/{len(jobs)}\n"
        f"  Batch-summary rows: {len(artifact_summary)}\n"
        f"  Timed repeat rows: {len(repeat_results)}"
    )

    if failed:
        raise RuntimeError("One or more controlled GPU benchmark jobs failed.")

    return artifact_summary, repeat_results


def run_cpu_memory_jobs(
    args: argparse.Namespace,
    config: dict[str, Any],
    lock_digest: str,
    benchmark_id: str,
    records: list[dict[str, Any]],
    seeds: list[int],
    batch_sizes: list[int],
) -> pd.DataFrame:
    jobs = [
        (record, seed, batch_size)
        for record in records
        for seed in seeds
        for batch_size in batch_sizes
    ]

    if not jobs:
        print("No CPU-memory jobs match the selected filters.")
        return pd.DataFrame()

    completed_now = 0
    skipped_existing = 0
    failed = 0

    print(
        "\nCPU memory benchmark scope:\n"
        f"  Isolated model/batch processes: {len(jobs)}\n"
        f"  Batch sizes: {batch_sizes}\n"
        f"  Warmup iterations: {args.warmup}\n"
        f"  Memory-window repetitions: {args.memory_repeats}\n"
        f"  RSS sampling interval: {args.cpu_memory_sample_ms} ms\n"
        "  CPU threads: 1\n"
        "  Training performed: False\n"
        "  Test data accessed: False"
    )

    progress = tqdm(
        jobs,
        total=len(jobs),
        desc="Isolated CPU memory benchmark",
        unit="condition",
        dynamic_ncols=True,
    )

    script_path = Path(__file__).resolve()

    for run_number, (record, seed, batch_size) in enumerate(
        progress,
        start=1,
    ):
        model_name = canonical_model_name(record["model_name"])

        progress.set_postfix(
            dataset=record["dataset"],
            task=record["task_mode"],
            model=model_name,
            seed=seed,
            batch=batch_size,
            completed=completed_now,
            skipped=skipped_existing,
            failed=failed,
            refresh=False,
        )

        directory = cpu_memory_run_directory(
            config=config,
            lock_digest=lock_digest,
            benchmark_id=benchmark_id,
            record=record,
            seed=seed,
            batch_size=batch_size,
        )
        directory.mkdir(parents=True, exist_ok=True)

        result_path = directory / "cpu_memory_result.json"
        failure_path = directory / "cpu_memory_failure_manifest.json"

        if cpu_memory_existing_is_complete(
            directory=directory,
            lock_digest=lock_digest,
            benchmark_id=benchmark_id,
            batch_size=batch_size,
        ):
            skipped_existing += 1
            print(
                f"[{run_number}/{len(jobs)}] skipped CPU memory | "
                f"{record['dataset']} | {record['task_mode']} | "
                f"{model_name} | seed={seed} | batch={batch_size}"
            )
            continue

        command = [
            sys.executable,
            str(script_path),
            "--config",
            str(args.config),
            "--dataset",
            str(record["dataset"]),
            "--task",
            str(record["task_mode"]),
            "--model",
            str(model_name),
            "--seed",
            str(seed),
            "--warmup",
            str(int(args.warmup)),
            "--memory-repeats",
            str(int(args.memory_repeats)),
            "--cpu-memory-sample-ms",
            str(float(args.cpu_memory_sample_ms)),
            "--_cpu-memory-worker",
            "--_worker-batch-size",
            str(int(batch_size)),
            "--_worker-output",
            str(result_path),
            "--_benchmark-id",
            str(benchmark_id),
        ]

        process = subprocess.run(
            command,
            cwd=str(Path.cwd()),
            capture_output=True,
            text=True,
            check=False,
        )

        if process.returncode != 0:
            failed += 1

            write_json_atomic(
                failure_path,
                {
                    "generated_utc": utc_now(),
                    "status": "failed",
                    "schema_version": SCHEMA_VERSION,
                    "lock_sha256": lock_digest,
                    "benchmark_id": benchmark_id,
                    "dataset": record["dataset"],
                    "task_mode": record["task_mode"],
                    "model_name": model_name,
                    "seed": seed,
                    "batch_size": batch_size,
                    "return_code": int(process.returncode),
                    "stdout": process.stdout[-4000:],
                    "stderr": process.stderr[-4000:],
                    "training_performed": False,
                    "retuning_performed": False,
                    "test_data_accessed": False,
                },
            )

            print(
                f"     CPU memory failed | {record['dataset']} | "
                f"{record['task_mode']} | {model_name} | seed={seed} | "
                f"batch={batch_size} | return_code={process.returncode}"
            )

            if process.stderr:
                print(process.stderr[-1500:])

            continue

        if not cpu_memory_existing_is_complete(
            directory=directory,
            lock_digest=lock_digest,
            benchmark_id=benchmark_id,
            batch_size=batch_size,
        ):
            failed += 1
            print(
                "     CPU memory worker returned success but did not create "
                f"a valid completed result: {result_path}"
            )
            continue

        if failure_path.exists():
            failure_path.unlink()

        completed_now += 1

    rows: list[dict[str, Any]] = []
    complete_jobs = 0

    for record, seed, batch_size in jobs:
        directory = cpu_memory_run_directory(
            config=config,
            lock_digest=lock_digest,
            benchmark_id=benchmark_id,
            record=record,
            seed=seed,
            batch_size=batch_size,
        )

        if not cpu_memory_existing_is_complete(
            directory=directory,
            lock_digest=lock_digest,
            benchmark_id=benchmark_id,
            batch_size=batch_size,
        ):
            continue

        rows.append(
            json.loads(
                (directory / "cpu_memory_result.json").read_text(
                    encoding="utf-8"
                )
            )
        )
        complete_jobs += 1

    if complete_jobs != len(jobs):
        raise RuntimeError(
            f"Expected {len(jobs)} completed CPU-memory conditions, "
            f"observed {complete_jobs}."
        )

    frame = pd.DataFrame(rows)

    print(
        "\nCPU memory benchmark finished.\n"
        f"  Completed now: {completed_now}\n"
        f"  Skipped existing: {skipped_existing}\n"
        f"  Failed: {failed}\n"
        f"  Completed conditions: {complete_jobs}/{len(jobs)}"
    )

    if failed:
        raise RuntimeError("One or more CPU-memory benchmark jobs failed.")

    return frame


def main() -> int:
    args = parse_args()

    if args._cpu_memory_worker:
        return run_cpu_memory_worker(args)

    config = load_config(args.config)

    batch_sizes = sorted(set(int(value) for value in args.batch_sizes))

    if any(value < 1 for value in batch_sizes):
        raise ValueError("Batch sizes must be positive integers.")

    if args.warmup < 1:
        raise ValueError("Warmup must be at least one.")

    if args.repeats < 2:
        raise ValueError("GPU timing repeats must be at least two.")

    if args.memory_repeats < 1:
        raise ValueError("Memory repeats must be at least one.")

    if args.cpu_memory_sample_ms <= 0:
        raise ValueError("CPU memory sample interval must be positive.")

    if args.skip_gpu and args.skip_cpu_memory:
        raise ValueError(
            "Both --skip-gpu and --skip-cpu-memory were supplied; "
            "nothing would be measured."
        )

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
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
        raise FileNotFoundError(f"Missing final lock: {lock_path}")

    if not audit_path.exists():
        raise FileNotFoundError(
            f"Missing final integrity audit: {audit_path}"
        )

    lock_manifest = json.loads(lock_path.read_text(encoding="utf-8"))
    lock_digest = verify_lock(lock_manifest)

    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    if not bool(audit.get("all_passed", False)):
        raise RuntimeError("Final evaluation integrity audit did not pass.")

    if int(audit.get("passed_runs", 0)) != 280:
        raise RuntimeError("Expected 280 integrity-verified final runs.")

    records = filter_records(
        records=lock_manifest["configurations"],
        args=args,
    )

    seeds = [int(value) for value in lock_manifest["final_seeds"]]

    if args.seed is not None:
        if int(args.seed) not in seeds:
            raise ValueError(f"Seed is not locked: {args.seed}")
        seeds = [int(args.seed)]

    if not records:
        raise RuntimeError("No locked configurations match the filters.")

    device_metadata: dict[str, Any] | None = None

    if not args.skip_gpu:
        device_metadata = gpu_device_metadata(int(args.gpu_index))

    scope = {
        "dataset_filter": args.dataset,
        "task_filter": args.task,
        "model_filter": (
            None if args.model is None else canonical_model_name(args.model)
        ),
        "seed_filter": args.seed,
    }

    benchmark_settings: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark_type": "controlled_gpu_latency_and_peak_memory_extension",
        "primary_lock_sha256": lock_digest,
        "batch_sizes": batch_sizes,
        "warmup_iterations": int(args.warmup),
        "gpu_timed_repetitions": int(args.repeats),
        "memory_repetitions": int(args.memory_repeats),
        "cpu_memory_sample_interval_ms": float(args.cpu_memory_sample_ms),
        "input_distribution": "deterministic_uniform_0_1_float32",
        "input_seed_namespace": INPUT_SEED_NAMESPACE,
        "gpu_enabled": not bool(args.skip_gpu),
        "cpu_memory_enabled": not bool(args.skip_cpu_memory),
        "gpu_index": (
            None if args.skip_gpu else int(args.gpu_index)
        ),
        "gpu_device_name": (
            None
            if device_metadata is None
            else str(device_metadata["device_name"])
        ),
        "gpu_model_families": ["neural"],
        "cpu_memory_model_families": ["neural", "classical"],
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
        "scope": scope,
    }

    benchmark_id = benchmark_identifier(benchmark_settings)

    print(
        f"Lock SHA-256: {lock_digest}\n"
        f"Extended-efficiency benchmark ID: {benchmark_id}\n"
        f"Selected locked configurations: {len(records)}\n"
        f"Selected seeds: {seeds}\n"
        f"Batch sizes: {batch_sizes}\n"
        "Training performed: False\n"
        "Retuning performed: False\n"
        "Test data accessed: False\n"
        "Test predictions accessed: False\n"
        "Test metrics accessed: False\n"
        "Synthetic transformed inputs only: True"
    )

    gpu_summary = pd.DataFrame()
    gpu_repeats = pd.DataFrame()
    cpu_memory = pd.DataFrame()

    if not args.skip_gpu:
        if device_metadata is None:
            raise RuntimeError("GPU metadata was not initialized.")

        gpu_summary, gpu_repeats = run_gpu_jobs(
            args=args,
            config=config,
            lock_digest=lock_digest,
            benchmark_id=benchmark_id,
            records=records,
            seeds=seeds,
            batch_sizes=batch_sizes,
            device_metadata=device_metadata,
        )

    if not args.skip_cpu_memory:
        cpu_memory = run_cpu_memory_jobs(
            args=args,
            config=config,
            lock_digest=lock_digest,
            benchmark_id=benchmark_id,
            records=records,
            seeds=seeds,
            batch_sizes=batch_sizes,
        )

    output_directory = result_directory(
        config=config,
        lock_digest=lock_digest,
        benchmark_id=benchmark_id,
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    generated_paths: dict[str, str] = {}

    if not gpu_summary.empty:
        gpu_repeats_path = output_directory / "gpu_latency_repeats.csv"
        gpu_summary_path = output_directory / "gpu_seed_batch_summary.csv"

        gpu_repeats.to_csv(gpu_repeats_path, index=False)
        gpu_summary.to_csv(gpu_summary_path, index=False)

        gpu_metric_columns = [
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

        gpu_aggregate = aggregate_across_seeds(
            frame=gpu_summary,
            metric_columns=gpu_metric_columns,
        )

        gpu_aggregate["gpu_latency_rank"] = (
            gpu_aggregate.groupby(
                ["dataset", "task_mode", "batch_size"]
            )["latency_milliseconds_median_mean_across_seeds"]
            .rank(method="min", ascending=True)
            .astype(int)
        )

        gpu_aggregate["gpu_peak_allocated_memory_rank"] = (
            gpu_aggregate.groupby(
                ["dataset", "task_mode", "batch_size"]
            )["gpu_peak_allocated_mib_mean_across_seeds"]
            .rank(method="min", ascending=True)
            .astype(int)
        )

        gpu_aggregate = gpu_aggregate.sort_values(
            [
                "dataset",
                "task_mode",
                "batch_size",
                "gpu_latency_rank",
                "model_name",
            ],
            kind="stable",
        ).reset_index(drop=True)

        gpu_aggregate_path = output_directory / "gpu_five_seed_aggregate.csv"
        gpu_aggregate.to_csv(gpu_aggregate_path, index=False)

        gpu_fastest = (
            gpu_aggregate.sort_values(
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
                ["dataset", "task_mode", "batch_size"],
                sort=False,
                group_keys=False,
            )
            .head(1)
            .reset_index(drop=True)
        )

        gpu_lowest_memory = (
            gpu_aggregate.sort_values(
                [
                    "dataset",
                    "task_mode",
                    "batch_size",
                    "gpu_peak_allocated_mib_mean_across_seeds",
                    "model_name",
                ],
                kind="stable",
            )
            .groupby(
                ["dataset", "task_mode", "batch_size"],
                sort=False,
                group_keys=False,
            )
            .head(1)
            .reset_index(drop=True)
        )

        gpu_fastest_path = output_directory / "gpu_fastest_neural_by_task_and_batch.csv"
        gpu_lowest_memory_path = output_directory / "gpu_lowest_peak_memory_neural_by_task_and_batch.csv"

        gpu_fastest.to_csv(gpu_fastest_path, index=False)
        gpu_lowest_memory.to_csv(gpu_lowest_memory_path, index=False)

        generated_paths.update(
            {
                "gpu_repeats_path": str(gpu_repeats_path),
                "gpu_seed_batch_summary_path": str(gpu_summary_path),
                "gpu_aggregate_path": str(gpu_aggregate_path),
                "gpu_fastest_path": str(gpu_fastest_path),
                "gpu_lowest_memory_path": str(gpu_lowest_memory_path),
            }
        )

        print("\nFastest neural GPU model by dataset-task and batch size:\n")
        print(
            gpu_fastest[
                [
                    "dataset",
                    "task_mode",
                    "batch_size",
                    "model_name",
                    "latency_milliseconds_median_mean_across_seeds",
                    "rows_per_second_median_mean_across_seeds",
                    "gpu_peak_allocated_mib_mean_across_seeds",
                ]
            ].to_string(index=False)
        )

    if not cpu_memory.empty:
        cpu_memory_path = output_directory / "cpu_memory_seed_batch_summary.csv"
        cpu_memory.to_csv(cpu_memory_path, index=False)

        cpu_metric_columns = [
            "cpu_rss_baseline_mib",
            "cpu_observed_peak_rss_mib",
            "cpu_observed_incremental_peak_rss_mib",
            "cpu_process_lifetime_peak_working_set_after_mib",
        ]

        cpu_aggregate = aggregate_across_seeds(
            frame=cpu_memory,
            metric_columns=cpu_metric_columns,
        )

        cpu_aggregate["cpu_observed_peak_rss_rank"] = (
            cpu_aggregate.groupby(
                ["dataset", "task_mode", "batch_size"]
            )["cpu_observed_peak_rss_mib_mean_across_seeds"]
            .rank(method="min", ascending=True)
            .astype(int)
        )

        cpu_aggregate = cpu_aggregate.sort_values(
            [
                "dataset",
                "task_mode",
                "batch_size",
                "cpu_observed_peak_rss_rank",
                "model_name",
            ],
            kind="stable",
        ).reset_index(drop=True)

        cpu_aggregate_path = output_directory / "cpu_memory_five_seed_aggregate.csv"
        cpu_aggregate.to_csv(cpu_aggregate_path, index=False)

        cpu_lowest_memory = (
            cpu_aggregate.sort_values(
                [
                    "dataset",
                    "task_mode",
                    "batch_size",
                    "cpu_observed_peak_rss_mib_mean_across_seeds",
                    "model_name",
                ],
                kind="stable",
            )
            .groupby(
                ["dataset", "task_mode", "batch_size"],
                sort=False,
                group_keys=False,
            )
            .head(1)
            .reset_index(drop=True)
        )

        cpu_lowest_memory_path = output_directory / "cpu_lowest_observed_peak_memory_by_task_and_batch.csv"
        cpu_lowest_memory.to_csv(cpu_lowest_memory_path, index=False)

        generated_paths.update(
            {
                "cpu_memory_seed_batch_summary_path": str(cpu_memory_path),
                "cpu_memory_aggregate_path": str(cpu_aggregate_path),
                "cpu_lowest_memory_path": str(cpu_lowest_memory_path),
            }
        )

        print("\nLowest observed CPU peak RSS model by dataset-task and batch size:\n")
        print(
            cpu_lowest_memory[
                [
                    "dataset",
                    "task_mode",
                    "batch_size",
                    "model_name",
                    "cpu_observed_peak_rss_mib_mean_across_seeds",
                    "cpu_observed_incremental_peak_rss_mib_mean_across_seeds",
                    "model_file_size_mib_mean_across_seeds",
                ]
            ].to_string(index=False)
        )

    full_scope = (
        args.dataset is None
        and args.task is None
        and args.model is None
        and args.seed is None
    )

    expected_full_gpu_model_artifacts = 200
    expected_full_gpu_batch_rows = 400
    expected_full_gpu_repeat_rows = 12000
    expected_full_cpu_memory_rows = 560

    observed_gpu_model_artifacts = (
        0
        if gpu_summary.empty
        else int(
            gpu_summary[
                ["dataset", "task_mode", "model_name", "seed"]
            ].drop_duplicates().shape[0]
        )
    )

    global_manifest = {
        "generated_utc": utc_now(),
        "status": "completed",
        "schema_version": SCHEMA_VERSION,
        "lock_sha256": lock_digest,
        "benchmark_id": benchmark_id,
        "benchmark_settings": benchmark_settings,
        "full_unfiltered_scope": bool(full_scope),
        "selected_configuration_count": len(records),
        "selected_seed_count": len(seeds),
        "selected_batch_sizes": batch_sizes,
        "gpu_device": device_metadata,
        "gpu_model_artifacts": observed_gpu_model_artifacts,
        "gpu_batch_summary_rows": int(len(gpu_summary)),
        "gpu_repeat_rows": int(len(gpu_repeats)),
        "cpu_memory_rows": int(len(cpu_memory)),
        "expected_full_gpu_model_artifacts": expected_full_gpu_model_artifacts,
        "expected_full_gpu_batch_rows": expected_full_gpu_batch_rows,
        "expected_full_gpu_repeat_rows": expected_full_gpu_repeat_rows,
        "expected_full_cpu_memory_rows": expected_full_cpu_memory_rows,
        "training_performed": False,
        "retuning_performed": False,
        "test_data_accessed": False,
        "test_predictions_accessed": False,
        "test_metrics_accessed": False,
        "test_inference_performed": False,
        "synthetic_input_only": True,
        "classical_gpu_benchmark_performed": False,
        "classical_gpu_benchmark_rationale": (
            "The evaluated Random Forest and XGBoost artifacts are the locked "
            "CPU-oriented classical implementations loaded from joblib. No "
            "alternative GPU implementation is substituted solely for the "
            "efficiency extension. GPU latency/throughput/CUDA-memory evidence "
            "is therefore restricted to the five evaluated PyTorch neural "
            "model families, while CPU working-set memory covers all seven "
            "model families."
        ),
        "cpu_memory_interpretation": (
            "Each CPU model/batch condition is measured in a fresh isolated "
            "Python process. The primary CPU memory quantity is the observed "
            "process RSS peak during a repeated model-call inference window "
            "after warmup; baseline RSS and the process lifetime peak working "
            "set are also retained."
        ),
        "gpu_memory_interpretation": (
            "CUDA peak allocated and reserved memory are measured after the "
            "locked model and deterministic synthetic input are resident on "
            "the selected GPU. Peak counters are reset immediately before a "
            "repeated inference window. Host-to-device input transfer is not "
            "timed."
        ),
        "generated_paths": generated_paths,
        "all_checks_passed": True,
    }

    if full_scope:
        if not args.skip_gpu:
            if observed_gpu_model_artifacts != expected_full_gpu_model_artifacts:
                raise RuntimeError(
                    "Full-scope GPU model-artifact count mismatch: "
                    f"expected={expected_full_gpu_model_artifacts}, "
                    f"observed={observed_gpu_model_artifacts}."
                )
            if len(gpu_summary) != expected_full_gpu_batch_rows:
                raise RuntimeError(
                    "Full-scope GPU batch-summary count mismatch."
                )
            if len(gpu_repeats) != expected_full_gpu_repeat_rows:
                raise RuntimeError(
                    "Full-scope GPU repeat-row count mismatch."
                )

        if not args.skip_cpu_memory:
            if len(cpu_memory) != expected_full_cpu_memory_rows:
                raise RuntimeError(
                    "Full-scope CPU-memory row-count mismatch: "
                    f"expected={expected_full_cpu_memory_rows}, "
                    f"observed={len(cpu_memory)}."
                )

    manifest_path = output_directory / "controlled_gpu_memory_benchmark_manifest.json"
    write_json_atomic(manifest_path, global_manifest)

    print("\nControlled GPU + memory efficiency extension finished.")
    print(f"Benchmark ID: {benchmark_id}")
    print(f"Full unfiltered scope: {full_scope}")
    print(f"GPU model artifacts: {observed_gpu_model_artifacts}")
    print(f"GPU batch-summary rows: {len(gpu_summary)}")
    print(f"GPU timed repeat rows: {len(gpu_repeats)}")
    print(f"CPU memory rows: {len(cpu_memory)}")
    print("Training performed: False")
    print("Retuning performed: False")
    print("Test data accessed: False")
    print("Test predictions accessed: False")
    print("Test metrics accessed: False")
    print("Synthetic transformed inputs only: True")
    print(f"Saved manifest: {manifest_path}")

    for label, path in generated_paths.items():
        print(f"Saved {label}: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())