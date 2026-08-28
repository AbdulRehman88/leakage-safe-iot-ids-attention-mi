from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ids_revision.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate efficiency and complexity diagnostics from "
            "integrity-verified final-evaluation artifacts. "
            "No training or inference is performed."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
            "The configuration lock indicates test-informed selection."
        )

    return actual_digest


def summarize(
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

    return {
        f"{prefix}_mean":
            float(np.mean(array)),
        f"{prefix}_std":
            float(np.std(array, ddof=1)),
        f"{prefix}_minimum":
            float(np.min(array)),
        f"{prefix}_maximum":
            float(np.max(array)),
    }


def load_candidate_parameter_map(
    config: dict[str, Any],
    policy: str,
    development_seed: int,
) -> tuple[
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
]:
    mapping: dict[
        str,
        dict[str, Any],
    ] = {}

    inventory: list[
        dict[str, Any]
    ] = []

    for dataset_name in config["datasets"]:
        for task_mode in config["tasks"]:
            path = (
                Path(config["paths"]["output_dir"])
                / "validation_search"
                / "neural"
                / policy
                / dataset_name
                / task_mode
                / f"development_seed_{development_seed}"
                / "candidate_summary.csv"
            )

            if not path.exists():
                raise FileNotFoundError(
                    f"Missing neural candidate summary: {path}"
                )

            frame = pd.read_csv(path)

            required = {
                "candidate_id",
                "trainable_parameters",
                "input_feature_count",
                "status",
                "test_metrics_computed",
            }

            missing = required - set(
                frame.columns
            )

            if missing:
                raise KeyError(
                    f"{path} is missing columns: {sorted(missing)}"
                )

            if not frame[
                "status"
            ].eq("completed").all():
                raise RuntimeError(
                    f"Incomplete neural candidates detected: {path}"
                )

            test_flags = (
                frame["test_metrics_computed"]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            if test_flags.isin(
                ["true", "1", "yes"]
            ).any():
                raise RuntimeError(
                    f"Test metrics detected in validation search: {path}"
                )

            for row in frame.itertuples(
                index=False
            ):
                candidate_id = str(
                    row.candidate_id
                )

                if candidate_id in mapping:
                    raise RuntimeError(
                        f"Duplicate candidate ID: {candidate_id}"
                    )

                mapping[candidate_id] = {
                    "trainable_parameters":
                        int(
                            row.trainable_parameters
                        ),
                    "development_input_feature_count":
                        int(
                            row.input_feature_count
                        ),
                }

            inventory.append({
                "dataset":
                    dataset_name,
                "task_mode":
                    task_mode,
                "path":
                    str(path),
                "sha256":
                    sha256_file(path),
                "candidate_count":
                    len(frame),
            })

    if len(mapping) != 400:
        raise RuntimeError(
            f"Expected 400 neural validation candidates, "
            f"observed {len(mapping)}."
        )

    return mapping, inventory


def derive_structural_complexity(
    model_family: str,
    model_name: str,
    hyperparameters: dict[str, Any],
    class_count: int,
) -> dict[str, Any]:
    result = {
        "trainable_parameters":
            None,
        "configured_tree_count":
            None,
        "configured_boosting_rounds":
            None,
        "derived_xgboost_tree_count":
            None,
    }

    if model_family == "classical":
        n_estimators = int(
            hyperparameters[
                "n_estimators"
            ]
        )

        if model_name == "RandomForest":
            result[
                "configured_tree_count"
            ] = n_estimators

        elif model_name == "XGBoost":
            trees_per_round = (
                1
                if class_count <= 2
                else class_count
            )

            result[
                "configured_boosting_rounds"
            ] = n_estimators

            result[
                "derived_xgboost_tree_count"
            ] = (
                n_estimators
                * trees_per_round
            )

        else:
            raise ValueError(
                f"Unknown classical model: {model_name}"
            )

    return result


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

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

    audit_path = (
        output_root
        / "audits"
        / "final_evaluation_integrity_summary.json"
    )

    if not lock_path.exists():
        raise FileNotFoundError(
            f"Missing final configuration lock: {lock_path}"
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
            "Expected 280 verified final runs."
        )

    final_summary_path = (
        output_root
        / "final_evaluation"
        / lock_digest[:16]
        / "final_run_summary.csv"
    )

    if not final_summary_path.exists():
        raise FileNotFoundError(
            f"Missing final summary: {final_summary_path}"
        )

    results = pd.read_csv(
        final_summary_path
    )

    if len(results) != 280:
        raise RuntimeError(
            f"Expected 280 final-result rows, "
            f"observed {len(results)}."
        )

    required_summary_columns = {
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
        "development_candidate_id",
        "seed",
        "input_feature_count",
        "training_runtime_seconds",
        "test_inference_seconds",
        "test_rows_per_second",
        "model_size_bytes",
        "device",
        "artifact_directory",
        "status",
        "test_evaluations_performed",
    }

    missing = required_summary_columns - set(
        results.columns
    )

    if missing:
        raise KeyError(
            "Final summary is missing columns: "
            f"{sorted(missing)}"
        )

    if not results[
        "status"
    ].eq("completed").all():
        raise RuntimeError(
            "One or more final runs are incomplete."
        )

    if not results[
        "test_evaluations_performed"
    ].eq(1).all():
        raise RuntimeError(
            "One or more final runs were not evaluated exactly once."
        )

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

    (
        neural_parameter_map,
        candidate_inventory,
    ) = load_candidate_parameter_map(
        config=config,
        policy=policy,
        development_seed=
            development_seed,
    )

    locked_index = {
        (
            record["dataset"],
            record["task_mode"],
            record["model_name"],
        ): record
        for record in lock_manifest[
            "configurations"
        ]
    }

    if len(locked_index) != 56:
        raise RuntimeError(
            "Expected 56 unique locked configurations."
        )

    run_rows: list[
        dict[str, Any]
    ] = []

    for row in results.itertuples(
        index=False
    ):
        key = (
            str(row.dataset),
            str(row.task_mode),
            str(row.model_name),
        )

        if key not in locked_index:
            raise RuntimeError(
                f"Final result is absent from the lock: {key}"
            )

        locked_record = locked_index[key]

        if (
            str(row.development_candidate_id)
            != str(
                locked_record[
                    "candidate_id"
                ]
            )
        ):
            raise RuntimeError(
                f"Candidate mismatch for {key}."
            )

        run_directory = Path(
            str(row.artifact_directory)
        )

        manifest_path = (
            run_directory
            / "final_run_manifest.json"
        )

        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Missing final-run manifest: {manifest_path}"
            )

        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

        if (
            manifest.get("status")
            != "completed"
        ):
            raise RuntimeError(
                f"Incomplete final-run manifest: {manifest_path}"
            )

        if (
            manifest.get("lock_sha256")
            != lock_digest
        ):
            raise RuntimeError(
                f"Lock mismatch: {manifest_path}"
            )

        test_rows = int(
            manifest["test_rows"]
        )

        if test_rows < 1:
            raise RuntimeError(
                f"Invalid test-row count: {manifest_path}"
            )

        class_count = len(
            manifest["class_weights"]
        )

        if class_count < 2:
            raise RuntimeError(
                f"Invalid class count: {manifest_path}"
            )

        inference_seconds = float(
            row.test_inference_seconds
        )

        if inference_seconds <= 0:
            raise RuntimeError(
                f"Non-positive inference time: {manifest_path}"
            )

        model_family = str(
            row.model_family
        )

        model_name = str(
            row.model_name
        )

        complexity = (
            derive_structural_complexity(
                model_family=model_family,
                model_name=model_name,
                hyperparameters=
                    locked_record[
                        "hyperparameters"
                    ],
                class_count=class_count,
            )
        )

        if model_family == "neural":
            candidate_id = str(
                locked_record[
                    "candidate_id"
                ]
            )

            if (
                candidate_id
                not in neural_parameter_map
            ):
                raise RuntimeError(
                    "Locked neural candidate is absent from "
                    f"validation summaries: {candidate_id}"
                )

            complexity[
                "trainable_parameters"
            ] = neural_parameter_map[
                candidate_id
            ][
                "trainable_parameters"
            ]

        run_rows.append({
            "lock_sha256":
                lock_digest,
            "dataset":
                row.dataset,
            "task_mode":
                row.task_mode,
            "model_family":
                model_family,
            "model_name":
                model_name,
            "seed":
                int(row.seed),
            "development_candidate_id":
                row.development_candidate_id,
            "device":
                row.device,
            "class_count":
                class_count,
            "input_feature_count":
                int(
                    row.input_feature_count
                ),
            "test_rows":
                test_rows,
            "trainable_parameters":
                complexity[
                    "trainable_parameters"
                ],
            "configured_tree_count":
                complexity[
                    "configured_tree_count"
                ],
            "configured_boosting_rounds":
                complexity[
                    "configured_boosting_rounds"
                ],
            "derived_xgboost_tree_count":
                complexity[
                    "derived_xgboost_tree_count"
                ],
            "training_runtime_seconds":
                float(
                    row.training_runtime_seconds
                ),
            "inference_seconds":
                inference_seconds,
            "inference_microseconds_per_row":
                float(
                    inference_seconds
                    / test_rows
                    * 1_000_000.0
                ),
            "inference_milliseconds_per_1000_rows":
                float(
                    inference_seconds
                    / test_rows
                    * 1000.0
                    * 1000.0
                ),
            "rows_per_second":
                float(
                    row.test_rows_per_second
                ),
            "model_size_bytes":
                int(
                    row.model_size_bytes
                ),
            "model_size_mib":
                float(
                    row.model_size_bytes
                    / (1024.0 ** 2)
                ),
            "artifact_directory":
                str(run_directory),
            "manifest_sha256":
                sha256_file(
                    manifest_path
                ),
        })

    by_seed = pd.DataFrame(
        run_rows
    )

    if len(by_seed) != 280:
        raise RuntimeError(
            "Efficiency extraction did not produce 280 rows."
        )

    aggregate_rows: list[
        dict[str, Any]
    ] = []

    group_columns = [
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
    ]

    for group_key, group in by_seed.groupby(
        group_columns,
        sort=True,
    ):
        (
            dataset_name,
            task_mode,
            model_family,
            model_name,
        ) = group_key

        if sorted(
            group["seed"].astype(int)
        ) != sorted(
            int(value)
            for value in lock_manifest[
                "final_seeds"
            ]
        ):
            raise RuntimeError(
                "Seed mismatch for "
                f"{dataset_name}/{task_mode}/{model_name}."
            )

        devices = sorted(
            set(
                group["device"].astype(str)
            )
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
            "device_set":
                ";".join(devices),
            "class_count":
                int(
                    group["class_count"].iloc[0]
                ),
            "input_feature_count":
                int(
                    group[
                        "input_feature_count"
                    ].iloc[0]
                ),
            "trainable_parameters":
                (
                    int(
                        group[
                            "trainable_parameters"
                        ].dropna().iloc[0]
                    )
                    if group[
                        "trainable_parameters"
                    ].notna().any()
                    else None
                ),
            "configured_tree_count":
                (
                    int(
                        group[
                            "configured_tree_count"
                        ].dropna().iloc[0]
                    )
                    if group[
                        "configured_tree_count"
                    ].notna().any()
                    else None
                ),
            "configured_boosting_rounds":
                (
                    int(
                        group[
                            "configured_boosting_rounds"
                        ].dropna().iloc[0]
                    )
                    if group[
                        "configured_boosting_rounds"
                    ].notna().any()
                    else None
                ),
            "derived_xgboost_tree_count":
                (
                    int(
                        group[
                            "derived_xgboost_tree_count"
                        ].dropna().iloc[0]
                    )
                    if group[
                        "derived_xgboost_tree_count"
                    ].notna().any()
                    else None
                ),
        }

        for column in [
            "training_runtime_seconds",
            "inference_seconds",
            "inference_microseconds_per_row",
            "inference_milliseconds_per_1000_rows",
            "rows_per_second",
            "model_size_bytes",
            "model_size_mib",
        ]:
            row.update(
                summarize(
                    group[column],
                    column,
                )
            )

        aggregate_rows.append(row)

    aggregate = pd.DataFrame(
        aggregate_rows
    ).sort_values(
        [
            "dataset",
            "task_mode",
            "model_name",
        ],
        kind="stable",
    ).reset_index(drop=True)

    if len(aggregate) != 56:
        raise RuntimeError(
            f"Expected 56 aggregate efficiency rows, "
            f"observed {len(aggregate)}."
        )

    compact = aggregate[
        [
            "dataset",
            "task_mode",
            "model_family",
            "model_name",
            "device_set",
            "input_feature_count",
            "trainable_parameters",
            "configured_tree_count",
            "configured_boosting_rounds",
            "derived_xgboost_tree_count",
            "model_size_mib_mean",
            "model_size_mib_std",
            "training_runtime_seconds_mean",
            "training_runtime_seconds_std",
            "inference_microseconds_per_row_mean",
            "inference_microseconds_per_row_std",
            "rows_per_second_mean",
            "rows_per_second_std",
        ]
    ].copy()

    matched_ablation_path = (
        output_root
        / "final_results"
        / lock_digest[:16]
        / "matched_validation_ablation"
        / "matched_validation_ablation_by_candidate.csv"
    )

    if not matched_ablation_path.exists():
        raise FileNotFoundError(
            f"Missing matched ablation: {matched_ablation_path}"
        )

    matched = pd.read_csv(
        matched_ablation_path
    )

    parameter_rows: list[
        dict[str, Any]
    ] = []

    parameter_group_columns = [
        "dataset",
        "task_mode",
        "contrast",
        "model_a",
        "model_b",
        "effective_k",
    ]

    for group_key, group in matched.groupby(
        parameter_group_columns,
        sort=True,
        dropna=False,
    ):
        row = {
            column: value
            for column, value in zip(
                parameter_group_columns,
                group_key,
            )
        }

        differences = pd.to_numeric(
            group[
                "trainable_parameter_difference"
            ],
            errors="raise",
        ).to_numpy(dtype=np.float64)

        row.update({
            "hidden_dimension_count":
                int(
                    group[
                        "hidden_dim"
                    ].nunique()
                ),
            "trainable_parameter_difference_mean":
                float(
                    np.mean(differences)
                ),
            "trainable_parameter_difference_minimum":
                int(
                    np.min(differences)
                ),
            "trainable_parameter_difference_maximum":
                int(
                    np.max(differences)
                ),
            "model_a_smaller_count":
                int(
                    np.sum(
                        differences < 0
                    )
                ),
            "equal_parameter_count":
                int(
                    np.sum(
                        differences == 0
                    )
                ),
            "model_b_smaller_count":
                int(
                    np.sum(
                        differences > 0
                    )
                ),
        })

        parameter_rows.append(row)

    matched_parameter_overhead = (
        pd.DataFrame(
            parameter_rows
        )
        .sort_values(
            [
                "dataset",
                "task_mode",
                "contrast",
                "effective_k",
            ],
            kind="stable",
            na_position="first",
        )
        .reset_index(drop=True)
    )

    result_directory = (
        output_root
        / "final_results"
        / lock_digest[:16]
        / "efficiency_diagnostics"
    )

    result_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    by_seed_path = (
        result_directory
        / "efficiency_by_seed.csv"
    )

    aggregate_path = (
        result_directory
        / "efficiency_five_seed_aggregate.csv"
    )

    compact_path = (
        result_directory
        / "manuscript_efficiency_table.csv"
    )

    parameter_path = (
        result_directory
        / "matched_parameter_overhead.csv"
    )

    candidate_inventory_path = (
        result_directory
        / "candidate_summary_inventory.csv"
    )

    manifest_path = (
        result_directory
        / "efficiency_diagnostics_manifest.json"
    )

    by_seed.to_csv(
        by_seed_path,
        index=False,
    )

    aggregate.to_csv(
        aggregate_path,
        index=False,
    )

    compact.to_csv(
        compact_path,
        index=False,
    )

    matched_parameter_overhead.to_csv(
        parameter_path,
        index=False,
    )

    pd.DataFrame(
        candidate_inventory
    ).to_csv(
        candidate_inventory_path,
        index=False,
    )

    devices_by_family = (
        by_seed.groupby(
            "model_family"
        )["device"]
        .agg(
            lambda values:
                sorted(
                    set(
                        values.astype(str)
                    )
                )
        )
        .to_dict()
    )

    direct_latency_comparison_safe = (
        len({
            device
            for devices
            in devices_by_family.values()
            for device in devices
        })
        == 1
    )

    report = {
        "generated_utc":
            utc_now(),
        "analysis_scope":
            "existing_final_artifact_efficiency_diagnostics",
        "lock_sha256":
            lock_digest,
        "source_final_summary":
            str(final_summary_path),
        "source_final_summary_sha256":
            sha256_file(
                final_summary_path
            ),
        "source_integrity_audit":
            str(audit_path),
        "run_count":
            len(by_seed),
        "aggregate_group_count":
            len(aggregate),
        "devices_by_model_family":
            devices_by_family,
        "direct_cross_family_latency_comparison_safe":
            direct_latency_comparison_safe,
        "runtime_definition": (
            "Model prediction time on already transformed held-out "
            "features; preprocessing, disk I/O, and feature extraction "
            "are excluded."
        ),
        "latency_interpretation": (
            "Observed throughput is descriptive only because neural "
            "and classical models used different devices and prediction "
            "execution paths. It is not a hardware-controlled latency "
            "benchmark."
        ),
        "model_size_interpretation": (
            "Serialized artifact size is a storage proxy. Neural "
            "checkpoints and compressed classical joblib artifacts use "
            "different serialization formats."
        ),
        "new_training_performed":
            False,
        "new_inference_performed":
            False,
        "test_predictions_accessed":
            False,
        "test_metrics_used_for_selection":
            False,
        "efficiency_by_seed_path":
            str(by_seed_path),
        "aggregate_path":
            str(aggregate_path),
        "compact_table_path":
            str(compact_path),
        "matched_parameter_overhead_path":
            str(parameter_path),
        "candidate_inventory_path":
            str(candidate_inventory_path),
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

    smallest = (
        compact.sort_values(
            [
                "dataset",
                "task_mode",
                "model_size_mib_mean",
                "model_name",
            ],
            kind="stable",
        )
        .groupby(
            [
                "dataset",
                "task_mode",
            ],
            sort=False,
            group_keys=False,
        )
        .head(1)
        .reset_index(drop=True)
    )

    print(
        "\nSmallest serialized model by dataset-task:\n"
    )

    print(
        smallest[
            [
                "dataset",
                "task_mode",
                "model_name",
                "device_set",
                "model_size_mib_mean",
                "trainable_parameters",
                "configured_tree_count",
                "derived_xgboost_tree_count",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        f"\nEfficiency run rows: {len(by_seed)}"
    )
    print(
        f"Aggregate model groups: {len(aggregate)}"
    )
    print(
        "New training performed: False"
    )
    print(
        "New inference performed: False"
    )
    print(
        "Test predictions accessed: False"
    )
    print(
        "Direct cross-family latency comparison safe: "
        f"{direct_latency_comparison_safe}"
    )
    print(f"Saved: {by_seed_path}")
    print(f"Saved: {aggregate_path}")
    print(f"Saved: {compact_path}")
    print(f"Saved: {parameter_path}")
    print(f"Saved: {candidate_inventory_path}")
    print(f"Saved: {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())