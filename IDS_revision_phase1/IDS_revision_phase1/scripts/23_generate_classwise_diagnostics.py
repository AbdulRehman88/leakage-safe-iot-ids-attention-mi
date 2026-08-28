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
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)

from ids_revision.utils.config import load_config


ANALYSIS_SPECS = {
    "primary": {
        "lock_filename":
            "locked_final_configurations.json",
        "audit_filename":
            "final_evaluation_integrity_summary.json",
        "artifact_subdirectory":
            "final_evaluation",
        "output_subdirectory":
            "final_results",
        "seed_key":
            "final_seeds",
        "expected_runs":
            280,
    },
    "sensitivity": {
        "lock_filename":
            "locked_conflict_sensitivity_configurations.json",
        "audit_filename":
            "conflict_sensitivity_integrity_summary.json",
        "artifact_subdirectory":
            "conflict_sensitivity_evaluation",
        "output_subdirectory":
            "conflict_sensitivity_results",
        "seed_key":
            "seeds",
        "expected_runs":
            140,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate class-wise metrics and confusion-matrix "
            "diagnostics from saved held-out predictions. "
            "No models are trained or evaluated."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )

    parser.add_argument(
        "--analysis",
        choices=[
            "primary",
            "sensitivity",
            "both",
        ],
        default="both",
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
            "Configuration lock indicates "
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


def run_directory(
    config: dict[str, Any],
    analysis_name: str,
    lock_digest: str,
    record: dict[str, Any],
    seed: int,
) -> Path:
    specification = ANALYSIS_SPECS[
        analysis_name
    ]

    return (
        Path(config["paths"]["artifact_dir"])
        / specification[
            "artifact_subdirectory"
        ]
        / lock_digest[:16]
        / record["split_policy"]
        / record["dataset"]
        / record["task_mode"]
        / safe_component(
            record["model_name"]
        )
        / f"seed_{seed}"
    )


def parse_probability_columns(
    frame: pd.DataFrame,
) -> tuple[list[int], dict[int, str]]:
    pattern = re.compile(
        r"^probability_(\d+)_(.*)$"
    )

    mapping: dict[int, str] = {}

    for column in frame.columns:
        match = pattern.match(
            str(column)
        )

        if match is None:
            continue

        class_index = int(
            match.group(1)
        )

        class_name = str(
            match.group(2)
        )

        if class_index in mapping:
            raise RuntimeError(
                "Duplicate probability column for "
                f"class index {class_index}."
            )

        mapping[class_index] = (
            class_name
            if class_name
            else str(class_index)
        )

    if not mapping:
        raise RuntimeError(
            "No probability columns were found."
        )

    class_indices = sorted(
        mapping
    )

    if class_indices != list(
        range(len(class_indices))
    ):
        raise RuntimeError(
            "Probability class indices are not "
            "contiguous from zero."
        )

    return class_indices, mapping


def validate_prediction_frame(
    frame: pd.DataFrame,
    expected_rows: int,
) -> None:
    required_columns = {
        "clean_row_id",
        "true_label",
        "predicted_label",
    }

    missing = required_columns - set(
        frame.columns
    )

    if missing:
        raise KeyError(
            "Prediction file is missing columns: "
            f"{sorted(missing)}"
        )

    if len(frame) != expected_rows:
        raise RuntimeError(
            "Prediction row count does not match "
            f"the run manifest: expected={expected_rows}, "
            f"observed={len(frame)}."
        )

    if frame[
        "clean_row_id"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate clean_row_id values detected "
            "within one test prediction file."
        )


def summarize_series(
    values: pd.Series,
    prefix: str,
) -> dict[str, float]:
    array = pd.to_numeric(
        values,
        errors="raise",
    ).to_numpy(
        dtype=np.float64
    )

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


def process_analysis(
    config: dict[str, Any],
    analysis_name: str,
) -> dict[str, Any]:
    specification = ANALYSIS_SPECS[
        analysis_name
    ]

    artifact_root = Path(
        config["paths"]["artifact_dir"]
    )

    output_root = Path(
        config["paths"]["output_dir"]
    )

    lock_path = (
        artifact_root
        / "manifests"
        / specification[
            "lock_filename"
        ]
    )

    audit_path = (
        output_root
        / "audits"
        / specification[
            "audit_filename"
        ]
    )

    if not lock_path.exists():
        raise FileNotFoundError(
            f"Missing lock: {lock_path}"
        )

    if not audit_path.exists():
        raise FileNotFoundError(
            f"Missing integrity audit: {audit_path}"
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
            f"{analysis_name} integrity audit "
            "did not pass."
        )

    expected_runs = int(
        specification["expected_runs"]
    )

    if int(
        audit.get(
            "passed_runs",
            0,
        )
    ) != expected_runs:
        raise RuntimeError(
            f"{analysis_name}: expected "
            f"{expected_runs} verified runs."
        )

    configurations = list(
        lock_manifest[
            "configurations"
        ]
    )

    seeds = [
        int(value)
        for value in lock_manifest[
            specification["seed_key"]
        ]
    ]

    calculated_runs = (
        len(configurations)
        * len(seeds)
    )

    if calculated_runs != expected_runs:
        raise RuntimeError(
            f"{analysis_name}: configuration and "
            "seed counts do not produce the "
            "expected run count."
        )

    class_rows: list[
        dict[str, Any]
    ] = []

    confusion_rows: list[
        dict[str, Any]
    ] = []

    processed_runs = 0

    for record in configurations:
        for seed in seeds:
            directory = run_directory(
                config=config,
                analysis_name=analysis_name,
                lock_digest=lock_digest,
                record=record,
                seed=seed,
            )

            manifest_path = (
                directory
                / "final_run_manifest.json"
            )

            prediction_path = (
                directory
                / "test_predictions.csv"
            )

            if not manifest_path.exists():
                raise FileNotFoundError(
                    f"Missing run manifest: "
                    f"{manifest_path}"
                )

            if not prediction_path.exists():
                raise FileNotFoundError(
                    f"Missing prediction file: "
                    f"{prediction_path}"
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
                    f"Incomplete run: {manifest_path}"
                )

            if (
                manifest.get("lock_sha256")
                != lock_digest
            ):
                raise RuntimeError(
                    f"Run lock mismatch: "
                    f"{manifest_path}"
                )

            if bool(
                manifest.get(
                    "test_used_for_selection",
                    True,
                )
            ):
                raise RuntimeError(
                    "Test-informed selection detected."
                )

            if int(
                manifest.get(
                    "test_evaluations_performed",
                    0,
                )
            ) != 1:
                raise RuntimeError(
                    "Test evaluation count is not one."
                )

            predictions = pd.read_csv(
                prediction_path
            )

            validate_prediction_frame(
                frame=predictions,
                expected_rows=int(
                    manifest["test_rows"]
                ),
            )

            (
                class_indices,
                class_name_mapping,
            ) = parse_probability_columns(
                predictions
            )

            y_true = pd.to_numeric(
                predictions["true_label"],
                errors="raise",
            ).to_numpy(
                dtype=np.int64
            )

            y_predicted = pd.to_numeric(
                predictions[
                    "predicted_label"
                ],
                errors="raise",
            ).to_numpy(
                dtype=np.int64
            )

            valid_labels = set(
                class_indices
            )

            if not set(
                np.unique(y_true)
            ).issubset(valid_labels):
                raise RuntimeError(
                    "True labels are inconsistent with "
                    "probability columns."
                )

            if not set(
                np.unique(y_predicted)
            ).issubset(valid_labels):
                raise RuntimeError(
                    "Predicted labels are inconsistent "
                    "with probability columns."
                )

            (
                precision,
                recall,
                f1,
                support,
            ) = precision_recall_fscore_support(
                y_true=y_true,
                y_pred=y_predicted,
                labels=class_indices,
                zero_division=0,
            )

            computed_macro_f1 = float(
                np.mean(f1)
            )

            manifest_macro_f1 = float(
                manifest[
                    "test_metrics"
                ]["macro_f1"]
            )

            if not np.isclose(
                computed_macro_f1,
                manifest_macro_f1,
                rtol=0.0,
                atol=1e-12,
            ):
                raise RuntimeError(
                    "Recomputed macro-F1 does not match "
                    f"the run manifest for "
                    f"{record['dataset']}/"
                    f"{record['task_mode']}/"
                    f"{record['model_name']}/"
                    f"seed={seed}."
                )

            confusion_counts = confusion_matrix(
                y_true=y_true,
                y_pred=y_predicted,
                labels=class_indices,
            )

            row_totals = confusion_counts.sum(
                axis=1,
                keepdims=True,
            )

            confusion_normalized = (
                np.divide(
                    confusion_counts,
                    row_totals,
                    out=np.zeros_like(
                        confusion_counts,
                        dtype=np.float64,
                    ),
                    where=row_totals != 0,
                )
            )

            for position, class_index in enumerate(
                class_indices
            ):
                class_rows.append({
                    "analysis":
                        analysis_name,
                    "lock_sha256":
                        lock_digest,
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
                    "class_index":
                        class_index,
                    "class_name":
                        class_name_mapping[
                            class_index
                        ],
                    "precision":
                        float(
                            precision[position]
                        ),
                    "recall":
                        float(
                            recall[position]
                        ),
                    "f1":
                        float(
                            f1[position]
                        ),
                    "support":
                        int(
                            support[position]
                        ),
                })

            for true_position, true_index in enumerate(
                class_indices
            ):
                for (
                    predicted_position,
                    predicted_index,
                ) in enumerate(
                    class_indices
                ):
                    confusion_rows.append({
                        "analysis":
                            analysis_name,
                        "lock_sha256":
                            lock_digest,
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
                        "true_class_index":
                            true_index,
                        "true_class_name":
                            class_name_mapping[
                                true_index
                            ],
                        "predicted_class_index":
                            predicted_index,
                        "predicted_class_name":
                            class_name_mapping[
                                predicted_index
                            ],
                        "count":
                            int(
                                confusion_counts[
                                    true_position,
                                    predicted_position,
                                ]
                            ),
                        "row_normalized_rate":
                            float(
                                confusion_normalized[
                                    true_position,
                                    predicted_position,
                                ]
                            ),
                    })

            processed_runs += 1

    if processed_runs != expected_runs:
        raise RuntimeError(
            f"{analysis_name}: expected "
            f"{expected_runs} processed runs, "
            f"received {processed_runs}."
        )

    class_by_seed = pd.DataFrame(
        class_rows
    )

    confusion_by_seed = pd.DataFrame(
        confusion_rows
    )

    class_group_columns = [
        "analysis",
        "lock_sha256",
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
        "class_index",
        "class_name",
    ]

    aggregate_class_rows: list[
        dict[str, Any]
    ] = []

    for group_key, group in class_by_seed.groupby(
        class_group_columns,
        sort=True,
    ):
        row = {
            column: value
            for column, value in zip(
                class_group_columns,
                group_key,
            )
        }

        row["seed_count"] = int(
            group["seed"].nunique()
        )

        for metric in [
            "precision",
            "recall",
            "f1",
        ]:
            row.update(
                summarize_series(
                    group[metric],
                    metric,
                )
            )

        row["support_total_across_seeds"] = int(
            group["support"].sum()
        )

        row["support_mean"] = float(
            group["support"].mean()
        )

        row["support_minimum"] = int(
            group["support"].min()
        )

        row["support_maximum"] = int(
            group["support"].max()
        )

        aggregate_class_rows.append(
            row
        )

    class_aggregate = pd.DataFrame(
        aggregate_class_rows
    ).sort_values(
        [
            "dataset",
            "task_mode",
            "model_name",
            "class_index",
        ],
        kind="stable",
    ).reset_index(drop=True)

    confusion_group_columns = [
        "analysis",
        "lock_sha256",
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
        "true_class_index",
        "true_class_name",
        "predicted_class_index",
        "predicted_class_name",
    ]

    aggregate_confusion_rows: list[
        dict[str, Any]
    ] = []

    for group_key, group in confusion_by_seed.groupby(
        confusion_group_columns,
        sort=True,
    ):
        row = {
            column: value
            for column, value in zip(
                confusion_group_columns,
                group_key,
            )
        }

        row["seed_count"] = int(
            group["seed"].nunique()
        )

        row["count_total_across_seeds"] = int(
            group["count"].sum()
        )

        row.update(
            summarize_series(
                group["count"],
                "count",
            )
        )

        row.update(
            summarize_series(
                group[
                    "row_normalized_rate"
                ],
                "row_normalized_rate",
            )
        )

        aggregate_confusion_rows.append(
            row
        )

    confusion_aggregate = pd.DataFrame(
        aggregate_confusion_rows
    ).sort_values(
        [
            "dataset",
            "task_mode",
            "model_name",
            "true_class_index",
            "predicted_class_index",
        ],
        kind="stable",
    ).reset_index(drop=True)

    worst_recall_rows = (
        class_aggregate.sort_values(
            [
                "dataset",
                "task_mode",
                "model_name",
                "recall_mean",
                "class_index",
            ],
            ascending=[
                True,
                True,
                True,
                True,
                True,
            ],
            kind="stable",
        )
        .groupby(
            [
                "dataset",
                "task_mode",
                "model_name",
            ],
            as_index=False,
            sort=False,
        )
        .first()
    )

    worst_recall = worst_recall_rows[
        [
            "analysis",
            "dataset",
            "task_mode",
            "model_family",
            "model_name",
            "class_index",
            "class_name",
            "recall_mean",
            "recall_std",
            "f1_mean",
            "f1_std",
            "support_mean",
            "support_total_across_seeds",
        ]
    ].copy()

    result_directory = (
        output_root
        / specification[
            "output_subdirectory"
        ]
        / lock_digest[:16]
        / "classwise_diagnostics"
    )

    result_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    class_by_seed_path = (
        result_directory
        / "class_metrics_by_seed.csv"
    )

    class_aggregate_path = (
        result_directory
        / "class_metrics_five_seed_aggregate.csv"
    )

    confusion_by_seed_path = (
        result_directory
        / "confusion_matrices_by_seed.csv"
    )

    confusion_aggregate_path = (
        result_directory
        / "confusion_matrix_five_seed_aggregate.csv"
    )

    worst_recall_path = (
        result_directory
        / "worst_recall_class_by_model.csv"
    )

    manifest_path = (
        result_directory
        / "classwise_diagnostics_manifest.json"
    )

    class_by_seed.to_csv(
        class_by_seed_path,
        index=False,
    )

    class_aggregate.to_csv(
        class_aggregate_path,
        index=False,
    )

    confusion_by_seed.to_csv(
        confusion_by_seed_path,
        index=False,
    )

    confusion_aggregate.to_csv(
        confusion_aggregate_path,
        index=False,
    )

    worst_recall.to_csv(
        worst_recall_path,
        index=False,
    )

    report = {
        "generated_utc":
            utc_now(),
        "analysis":
            analysis_name,
        "lock_sha256":
            lock_digest,
        "source_lock_path":
            str(lock_path),
        "source_integrity_audit_path":
            str(audit_path),
        "processed_run_count":
            processed_runs,
        "class_metric_rows_by_seed":
            len(class_by_seed),
        "class_metric_aggregate_rows":
            len(class_aggregate),
        "confusion_rows_by_seed":
            len(confusion_by_seed),
        "confusion_aggregate_rows":
            len(confusion_aggregate),
        "model_training_performed":
            False,
        "model_selection_performed":
            False,
        "new_test_inference_performed":
            False,
        "source_predictions_only":
            True,
        "macro_f1_reproduced_for_every_run":
            True,
        "class_by_seed_path":
            str(class_by_seed_path),
        "class_aggregate_path":
            str(class_aggregate_path),
        "confusion_by_seed_path":
            str(confusion_by_seed_path),
        "confusion_aggregate_path":
            str(confusion_aggregate_path),
        "worst_recall_path":
            str(worst_recall_path),
        "class_by_seed_sha256":
            sha256_file(
                class_by_seed_path
            ),
        "class_aggregate_sha256":
            sha256_file(
                class_aggregate_path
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

    multiclass_worst = (
        worst_recall.loc[
            worst_recall[
                "task_mode"
            ].eq("multiclass")
        ]
        .sort_values(
            [
                "dataset",
                "recall_mean",
                "model_name",
            ],
            kind="stable",
        )
    )

    print(
        f"\n{analysis_name.upper()} multiclass "
        "worst-recall classes:\n"
    )

    print(
        multiclass_worst[
            [
                "dataset",
                "model_name",
                "class_index",
                "class_name",
                "recall_mean",
                "f1_mean",
                "support_mean",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        f"\n{analysis_name.capitalize()} "
        f"processed runs: {processed_runs}"
    )

    print(
        "New training performed: False"
    )

    print(
        "New test inference performed: False"
    )

    print(
        "Macro-F1 reproduced for every run: True"
    )

    print(f"Saved: {class_by_seed_path}")
    print(f"Saved: {class_aggregate_path}")
    print(f"Saved: {confusion_by_seed_path}")
    print(f"Saved: {confusion_aggregate_path}")
    print(f"Saved: {worst_recall_path}")
    print(f"Saved: {manifest_path}")

    return report


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    analyses = (
        ["primary", "sensitivity"]
        if args.analysis == "both"
        else [args.analysis]
    )

    completed: list[str] = []

    for analysis_name in analyses:
        process_analysis(
            config=config,
            analysis_name=analysis_name,
        )

        completed.append(
            analysis_name
        )

    print(
        "\nClass-wise diagnostic analyses completed: "
        + ", ".join(completed)
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())