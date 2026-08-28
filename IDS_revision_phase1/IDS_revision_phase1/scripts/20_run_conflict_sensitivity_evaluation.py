from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from tqdm.auto import tqdm

from ids_revision.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the locked conflicting-group exclusion "
            "sensitivity evaluation using the audited primary "
            "final-evaluation engine."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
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
        "--max-runs",
        type=int,
        default=None,
    )

    return parser.parse_args()


def load_primary_evaluation_engine(
    project_root: Path,
) -> ModuleType:
    """
    Reuse Script 15 as the single audited implementation of
    model fitting, MI application, prediction, metric computation,
    and one-time test-access guarding.
    """
    engine_path = (
        project_root
        / "scripts"
        / "15_run_final_five_seed_evaluation.py"
    )

    if not engine_path.exists():
        raise FileNotFoundError(
            f"Missing primary evaluation engine: {engine_path}"
        )

    specification = (
        importlib.util.spec_from_file_location(
            "ids_revision_locked_evaluation_engine",
            engine_path,
        )
    )

    if (
        specification is None
        or specification.loader is None
    ):
        raise ImportError(
            f"Could not load evaluation engine: {engine_path}"
        )

    module = importlib.util.module_from_spec(
        specification
    )

    specification.loader.exec_module(
        module
    )

    return module


def sensitivity_run_directory(
    config: dict[str, Any],
    lock_digest: str,
    record: dict[str, Any],
    seed: int,
    engine: ModuleType,
) -> Path:
    return (
        Path(config["paths"]["artifact_dir"])
        / "conflict_sensitivity_evaluation"
        / lock_digest[:16]
        / record["split_policy"]
        / record["dataset"]
        / record["task_mode"]
        / engine.safe_component(
            record["model_name"]
        )
        / f"seed_{seed}"
    )


def sensitivity_summary_directory(
    config: dict[str, Any],
    lock_digest: str,
) -> Path:
    return (
        Path(config["paths"]["output_dir"])
        / "conflict_sensitivity_evaluation"
        / lock_digest[:16]
    )


def verify_sensitivity_lock(
    manifest: dict[str, Any],
    engine: ModuleType,
    config: dict[str, Any],
) -> str:
    lock_digest = engine.verify_lock(
        manifest
    )

    if (
        manifest.get("sensitivity_policy")
        != "exclude_conflicting_groups"
    ):
        raise RuntimeError(
            "Unexpected sensitivity split policy."
        )

    if bool(
        manifest.get(
            "additional_validation_search_performed",
            True,
        )
    ):
        raise RuntimeError(
            "The sensitivity analysis performed an "
            "additional validation search."
        )

    if bool(
        manifest.get(
            "retuning_performed",
            True,
        )
    ):
        raise RuntimeError(
            "The sensitivity analysis indicates retuning."
        )

    if (
        manifest.get("hyperparameter_source")
        != "primary_validation_selected_configurations"
    ):
        raise RuntimeError(
            "Sensitivity hyperparameters are not linked to "
            "the primary validation-selected configurations."
        )

    primary_lock_path = Path(
        manifest["source_primary_lock_path"]
    )

    if not primary_lock_path.exists():
        raise FileNotFoundError(
            f"Missing source primary lock: {primary_lock_path}"
        )

    primary_lock = json.loads(
        primary_lock_path.read_text(
            encoding="utf-8"
        )
    )

    primary_digest = engine.verify_lock(
        primary_lock
    )

    if (
        primary_digest
        != manifest[
            "source_primary_lock_sha256"
        ]
    ):
        raise RuntimeError(
            "Sensitivity lock does not match the verified "
            "primary configuration lock."
        )

    configured_datasets = set(
        config["splitting"].get(
            "conflict_sensitivity_datasets",
            [],
        )
    )

    locked_datasets = set(
        manifest["sensitivity_datasets"]
    )

    if locked_datasets != configured_datasets:
        raise RuntimeError(
            "Configured and locked sensitivity datasets differ."
        )

    expected_configuration_count = (
        len(locked_datasets)
        * len(config["tasks"])
        * 7
    )

    if int(
        manifest["configuration_count"]
    ) != expected_configuration_count:
        raise RuntimeError(
            "Unexpected sensitivity configuration count."
        )

    expected_run_count = (
        expected_configuration_count
        * len(manifest["seeds"])
    )

    if int(
        manifest["expected_run_count"]
    ) != expected_run_count:
        raise RuntimeError(
            "Unexpected locked sensitivity run count."
        )

    return lock_digest


def filter_records(
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    engine: ModuleType,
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
        requested_model = (
            engine.canonical_model_name(
                args.model
            )
        )

        selected = [
            record
            for record in selected
            if engine.canonical_model_name(
                record["model_name"]
            )
            == requested_model
        ]

    return selected


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    project_root = Path(
        config["_meta"]["project_root"]
    ).resolve()

    engine = load_primary_evaluation_engine(
        project_root=project_root
    )

    lock_path = (
        Path(config["paths"]["artifact_dir"])
        / "manifests"
        / "locked_conflict_sensitivity_configurations.json"
    )

    if not lock_path.exists():
        raise FileNotFoundError(
            f"Missing sensitivity lock: {lock_path}"
        )

    lock_manifest = json.loads(
        lock_path.read_text(
            encoding="utf-8"
        )
    )

    lock_digest = verify_sensitivity_lock(
        manifest=lock_manifest,
        engine=engine,
        config=config,
    )

    locked_records = filter_records(
        records=lock_manifest[
            "configurations"
        ],
        args=args,
        engine=engine,
    )

    seeds = [
        int(value)
        for value in lock_manifest["seeds"]
    ]

    if args.seed is not None:
        requested_seed = int(args.seed)

        if requested_seed not in seeds:
            raise ValueError(
                f"Seed is not locked: {requested_seed}"
            )

        seeds = [requested_seed]

    jobs = [
        (record, seed)
        for record in locked_records
        for seed in seeds
    ]

    if args.max_runs is not None:
        jobs = jobs[
            :int(args.max_runs)
        ]

    if not jobs:
        raise RuntimeError(
            "No sensitivity jobs match the supplied filters."
        )

    output_directory = (
        sensitivity_summary_directory(
            config=config,
            lock_digest=lock_digest,
        )
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        output_directory
        / "sensitivity_run_summary.csv"
    )

    status_path = (
        output_directory
        / "sensitivity_evaluation_status.json"
    )

    summary_rows: list[dict[str, Any]] = []

    completed_now = 0
    skipped_existing = 0
    failed = 0

    print(
        f"Sensitivity lock SHA-256: {lock_digest}\n"
        f"Locked configurations: "
        f"{len(lock_manifest['configurations'])}\n"
        f"Selected jobs: {len(jobs)}\n"
        "Retuning performed: False"
    )

    progress = tqdm(
        jobs,
        total=len(jobs),
        desc="Conflict sensitivity",
        unit="run",
        dynamic_ncols=True,
    )

    for run_number, (
        record,
        seed,
    ) in enumerate(
        progress,
        start=1,
    ):
        model_name = (
            engine.canonical_model_name(
                record["model_name"]
            )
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

        run_directory = (
            sensitivity_run_directory(
                config=config,
                lock_digest=lock_digest,
                record=record,
                seed=seed,
                engine=engine,
            )
        )

        run_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        manifest_path = (
            run_directory
            / "final_run_manifest.json"
        )

        existing = engine.completed_manifest(
            run_directory=run_directory,
            lock_digest=lock_digest,
        )

        if existing is not None:
            summary_rows.append(
                existing["summary_row"]
            )

            skipped_existing += 1

            print(
                f"[{run_number}/{len(jobs)}] skipped | "
                f"{record['dataset']} | "
                f"{record['task_mode']} | "
                f"{model_name} | seed={seed}"
            )

            engine.write_summary(
                summary_rows,
                summary_path,
            )

            continue

        guard_path = (
            run_directory
            / "test_access_guard.json"
        )

        if guard_path.exists():
            raise RuntimeError(
                "An incomplete sensitivity run has already "
                "opened its test-access guard: "
                f"{guard_path}. Manual audit is required."
            )

        print(
            f"[{run_number}/{len(jobs)}] running | "
            f"{record['dataset']} | "
            f"{record['task_mode']} | "
            f"{model_name} | seed={seed}"
        )

        start_time = time.perf_counter()

        try:
            if (
                record["model_family"]
                == "neural"
            ):
                result = engine.evaluate_neural_run(
                    config=config,
                    record=record,
                    seed=seed,
                    lock_digest=lock_digest,
                    run_directory=run_directory,
                )

            elif (
                record["model_family"]
                == "classical"
            ):
                result = (
                    engine.evaluate_classical_run(
                        config=config,
                        record=record,
                        seed=seed,
                        lock_digest=lock_digest,
                        run_directory=run_directory,
                    )
                )

            else:
                raise ValueError(
                    "Unknown sensitivity model family: "
                    f"{record['model_family']}"
                )

            total_runtime_seconds = (
                time.perf_counter()
                - start_time
            )

            summary_row = (
                engine.build_summary_row(
                    record=record,
                    seed=seed,
                    lock_digest=lock_digest,
                    result=result,
                    run_directory=run_directory,
                )
            )

            summary_row.update({
                "analysis_scope":
                    "conflicting_group_exclusion_sensitivity",
                "source_primary_lock_sha256":
                    lock_manifest[
                        "source_primary_lock_sha256"
                    ],
                "retuning_performed":
                    False,
                "total_runtime_seconds":
                    total_runtime_seconds,
            })

            final_manifest = {
                "generated_utc":
                    result["completed_utc"],
                "status":
                    "completed",
                "analysis_scope":
                    "conflicting_group_exclusion_sensitivity",
                "lock_sha256":
                    lock_digest,
                "source_primary_lock_sha256":
                    lock_manifest[
                        "source_primary_lock_sha256"
                    ],
                "model_family":
                    result["model_family"],
                "dataset":
                    record["dataset"],
                "task_mode":
                    record["task_mode"],
                "split_policy":
                    record["split_policy"],
                "model_name":
                    result["model_name"],
                "development_candidate_id":
                    record["candidate_id"],
                "locked_hyperparameters":
                    record["hyperparameters"],
                "hyperparameter_source":
                    "primary_validation_selected_configurations",
                "retuning_performed":
                    False,
                "additional_validation_search_performed":
                    False,
                "seed":
                    seed,
                "input_feature_count":
                    result[
                        "input_feature_count"
                    ],
                "selected_feature_names":
                    result[
                        "selected_feature_names"
                    ],
                "model_seed":
                    result["model_seed"],
                "loader_seed":
                    result["loader_seed"],
                "tree_seed":
                    result["tree_seed"],
                "best_epoch":
                    result["best_epoch"],
                "epochs_completed":
                    result[
                        "epochs_completed"
                    ],
                "stopped_early":
                    result["stopped_early"],
                "class_weights":
                    result["class_weights"],
                "validation_metrics":
                    result[
                        "validation_metrics"
                    ],
                "test_metrics":
                    result["test_metrics"],
                "training_runtime_seconds":
                    result[
                        "training_runtime_seconds"
                    ],
                "test_inference_seconds":
                    result[
                        "test_inference_seconds"
                    ],
                "test_rows":
                    result["test_rows"],
                "test_rows_per_second":
                    result[
                        "test_rows_per_second"
                    ],
                "model_size_bytes":
                    result[
                        "model_size_bytes"
                    ],
                "device":
                    result["device"],
                "mi_metadata":
                    result["mi_metadata"],
                "train_row_ids_sha256":
                    result[
                        "train_row_ids_sha256"
                    ],
                "validation_row_ids_sha256":
                    result[
                        "validation_row_ids_sha256"
                    ],
                "test_row_ids_sha256":
                    result[
                        "test_row_ids_sha256"
                    ],
                "configuration_selection_scope":
                    "primary_development_validation_only",
                "test_used_for_selection":
                    False,
                "test_evaluations_performed":
                    1,
                "summary_row":
                    summary_row,
            }

            engine.write_json_atomic(
                manifest_path,
                final_manifest,
            )

            summary_rows.append(
                summary_row
            )

            completed_now += 1

            print(
                "     completed | "
                f"test macro-F1="
                f"{result['test_metrics']['macro_f1']:.6f} | "
                f"test balanced accuracy="
                f"{result['test_metrics']['balanced_accuracy']:.6f}"
            )

        except Exception as error:
            failed += 1

            engine.write_json_atomic(
                run_directory
                / "failure_manifest.json",
                {
                    "generated_utc":
                        engine.utc_now(),
                    "status":
                        "failed",
                    "analysis_scope":
                        "conflicting_group_exclusion_sensitivity",
                    "lock_sha256":
                        lock_digest,
                    "dataset":
                        record["dataset"],
                    "task_mode":
                        record["task_mode"],
                    "model_name":
                        model_name,
                    "seed":
                        seed,
                    "retuning_performed":
                        False,
                    "test_guard_exists":
                        guard_path.exists(),
                    "error":
                        repr(error),
                },
            )

            print(
                f"     failed: {error}"
            )

            if guard_path.exists():
                raise RuntimeError(
                    "A sensitivity failure occurred after the "
                    "test-access guard was created. Execution "
                    "stopped to prevent a second test evaluation."
                ) from error

        finally:
            engine.write_summary(
                summary_rows,
                summary_path,
            )

            engine.write_json_atomic(
                status_path,
                {
                    "updated_utc":
                        engine.utc_now(),
                    "analysis_scope":
                        "conflicting_group_exclusion_sensitivity",
                    "lock_sha256":
                        lock_digest,
                    "selected_jobs":
                        len(jobs),
                    "completed_now":
                        completed_now,
                    "skipped_existing":
                        skipped_existing,
                    "failed":
                        failed,
                    "retuning_performed":
                        False,
                    "summary_path":
                        str(summary_path),
                },
            )

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(
        "\nConflict sensitivity evaluation finished.\n"
        f"Completed now: {completed_now}\n"
        f"Skipped existing: {skipped_existing}\n"
        f"Failed: {failed}\n"
        f"Summary: {summary_path}"
    )

    if failed:
        raise RuntimeError(
            "One or more sensitivity runs failed."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())