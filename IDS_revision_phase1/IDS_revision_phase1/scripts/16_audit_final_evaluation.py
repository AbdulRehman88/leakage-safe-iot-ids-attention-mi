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


REQUIRED_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_precision",
    "macro_recall",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit completeness and integrity of the locked "
            "five-seed final evaluation."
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

    canonical_payload = json.dumps(
        core_manifest,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    actual_digest = hashlib.sha256(
        canonical_payload
    ).hexdigest()

    if actual_digest != expected_digest:
        raise RuntimeError(
            "Locked configuration manifest digest mismatch."
        )

    if bool(
        manifest.get(
            "test_metrics_used_for_selection",
            True,
        )
    ):
        raise RuntimeError(
            "The locked configuration manifest indicates "
            "test-informed model selection."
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def validate_metric_dictionary(
    metrics: dict[str, Any],
    context: str,
) -> None:
    missing = set(REQUIRED_METRICS) - set(
        metrics
    )

    if missing:
        raise RuntimeError(
            f"{context} is missing metrics: "
            f"{sorted(missing)}"
        )

    for metric_name in REQUIRED_METRICS:
        value = float(
            metrics[metric_name]
        )

        if not np.isfinite(value):
            raise RuntimeError(
                f"{context}/{metric_name} is non-finite."
            )

        if not 0.0 <= value <= 1.0:
            raise RuntimeError(
                f"{context}/{metric_name} lies outside [0,1]: "
                f"{value}"
            )


def manifest_key(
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


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    lock_path = (
        Path(config["paths"]["artifact_dir"])
        / "manifests"
        / "locked_final_configurations.json"
    )

    if not lock_path.exists():
        raise FileNotFoundError(
            f"Missing configuration lock: {lock_path}"
        )

    lock_manifest = json.loads(
        lock_path.read_text(
            encoding="utf-8"
        )
    )

    lock_digest = verify_lock(
        lock_manifest
    )

    configurations = list(
        lock_manifest["configurations"]
    )

    seeds = [
        int(value)
        for value in lock_manifest[
            "final_seeds"
        ]
    ]

    expected_runs = (
        len(configurations)
        * len(seeds)
    )

    output_root = (
        Path(config["paths"]["output_dir"])
        / "final_evaluation"
        / lock_digest[:16]
    )

    final_summary_path = (
        output_root
        / "final_run_summary.csv"
    )

    if not final_summary_path.exists():
        raise FileNotFoundError(
            f"Missing final summary: {final_summary_path}"
        )

    audit_rows: list[dict[str, Any]] = []
    manifest_summary_rows: list[
        dict[str, Any]
    ] = []

    seen_keys: set[
        tuple[str, str, str, int]
    ] = set()

    for record in configurations:
        for seed in seeds:
            directory = run_directory(
                config=config,
                lock_digest=lock_digest,
                record=record,
                seed=seed,
            )

            manifest_path = (
                directory
                / "final_run_manifest.json"
            )

            guard_path = (
                directory
                / "test_access_guard.json"
            )

            prediction_path = (
                directory
                / "test_predictions.csv"
            )

            failure_path = (
                directory
                / "failure_manifest.json"
            )

            required_paths = [
                manifest_path,
                guard_path,
                prediction_path,
            ]

            if record["model_family"] == "neural":
                required_paths.extend([
                    directory
                    / "model_checkpoint.pt",
                    directory
                    / "training_history.csv",
                ])
            elif (
                record["model_family"]
                == "classical"
            ):
                required_paths.append(
                    directory
                    / "model.joblib"
                )
            else:
                raise RuntimeError(
                    "Unknown locked model family: "
                    f"{record['model_family']}"
                )

            missing_paths = [
                str(path)
                for path in required_paths
                if not path.exists()
            ]

            if missing_paths:
                raise FileNotFoundError(
                    "Missing final-run artifacts:\n"
                    + "\n".join(missing_paths)
                )

            empty_paths = [
                str(path)
                for path in required_paths
                if path.stat().st_size == 0
            ]

            if empty_paths:
                raise RuntimeError(
                    "Empty final-run artifacts:\n"
                    + "\n".join(empty_paths)
                )

            if failure_path.exists():
                raise RuntimeError(
                    "A completed run still contains a failure "
                    f"manifest: {failure_path}"
                )

            manifest = json.loads(
                manifest_path.read_text(
                    encoding="utf-8"
                )
            )

            guard = json.loads(
                guard_path.read_text(
                    encoding="utf-8"
                )
            )

            expected_key = manifest_key(
                dataset=record["dataset"],
                task_mode=record["task_mode"],
                model_name=record["model_name"],
                seed=seed,
            )

            if expected_key in seen_keys:
                raise RuntimeError(
                    f"Duplicate final-run key: {expected_key}"
                )

            seen_keys.add(expected_key)

            observed_key = manifest_key(
                dataset=manifest["dataset"],
                task_mode=manifest["task_mode"],
                model_name=manifest["model_name"],
                seed=manifest["seed"],
            )

            if observed_key != expected_key:
                raise RuntimeError(
                    "Final-run manifest identity mismatch: "
                    f"expected={expected_key}, "
                    f"observed={observed_key}"
                )

            if manifest.get("status") != "completed":
                raise RuntimeError(
                    f"Run is not completed: {expected_key}"
                )

            if (
                manifest.get("lock_sha256")
                != lock_digest
            ):
                raise RuntimeError(
                    f"Lock digest mismatch: {expected_key}"
                )

            if (
                manifest.get(
                    "development_candidate_id"
                )
                != record["candidate_id"]
            ):
                raise RuntimeError(
                    "Development candidate mismatch: "
                    f"{expected_key}"
                )

            if (
                manifest.get(
                    "locked_hyperparameters"
                )
                != record["hyperparameters"]
            ):
                raise RuntimeError(
                    "Locked hyperparameter mismatch: "
                    f"{expected_key}"
                )

            if bool(
                manifest.get(
                    "test_used_for_selection",
                    True,
                )
            ):
                raise RuntimeError(
                    "Test-informed selection detected: "
                    f"{expected_key}"
                )

            if (
                manifest.get(
                    "configuration_selection_scope"
                )
                != "development_validation_only"
            ):
                raise RuntimeError(
                    "Invalid selection scope: "
                    f"{expected_key}"
                )

            if int(
                manifest.get(
                    "test_evaluations_performed",
                    0,
                )
            ) != 1:
                raise RuntimeError(
                    "Test evaluation count is not exactly one: "
                    f"{expected_key}"
                )

            if guard.get("status") != "completed":
                raise RuntimeError(
                    f"Test guard is incomplete: {expected_key}"
                )

            if (
                guard.get("lock_sha256")
                != lock_digest
            ):
                raise RuntimeError(
                    f"Test-guard lock mismatch: {expected_key}"
                )

            guard_key = manifest_key(
                dataset=guard["dataset"],
                task_mode=guard["task_mode"],
                model_name=guard["model_name"],
                seed=guard["seed"],
            )

            if guard_key != expected_key:
                raise RuntimeError(
                    f"Test-guard identity mismatch: {expected_key}"
                )

            validate_metric_dictionary(
                manifest["validation_metrics"],
                context=(
                    f"{expected_key}/validation"
                ),
            )

            validate_metric_dictionary(
                manifest["test_metrics"],
                context=(
                    f"{expected_key}/test"
                ),
            )

            test_rows = int(
                manifest["test_rows"]
            )

            if test_rows < 1:
                raise RuntimeError(
                    f"Invalid test-row count: {expected_key}"
                )

            if float(
                manifest[
                    "training_runtime_seconds"
                ]
            ) < 0:
                raise RuntimeError(
                    f"Negative training runtime: {expected_key}"
                )

            if float(
                manifest[
                    "test_inference_seconds"
                ]
            ) < 0:
                raise RuntimeError(
                    f"Negative inference runtime: {expected_key}"
                )

            summary_row = dict(
                manifest["summary_row"]
            )

            summary_key = manifest_key(
                dataset=summary_row["dataset"],
                task_mode=summary_row["task_mode"],
                model_name=summary_row["model_name"],
                seed=summary_row["seed"],
            )

            if summary_key != expected_key:
                raise RuntimeError(
                    f"Embedded summary mismatch: {expected_key}"
                )

            manifest_summary_rows.append(
                summary_row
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
                    int(seed),
                "candidate_id":
                    record["candidate_id"],
                "status":
                    "passed",
                "test_evaluations_performed":
                    1,
                "test_rows":
                    test_rows,
                "input_feature_count":
                    int(
                        manifest[
                            "input_feature_count"
                        ]
                    ),
                "test_macro_f1":
                    float(
                        manifest[
                            "test_metrics"
                        ]["macro_f1"]
                    ),
                "test_balanced_accuracy":
                    float(
                        manifest[
                            "test_metrics"
                        ][
                            "balanced_accuracy"
                        ]
                    ),
                "manifest_sha256":
                    sha256_file(
                        manifest_path
                    ),
                "guard_sha256":
                    sha256_file(
                        guard_path
                    ),
                "prediction_size_bytes":
                    int(
                        prediction_path
                        .stat()
                        .st_size
                    ),
                "artifact_directory":
                    str(directory),
            })

    if len(audit_rows) != expected_runs:
        raise RuntimeError(
            f"Expected {expected_runs} audited runs, "
            f"received {len(audit_rows)}."
        )

    if len(seen_keys) != expected_runs:
        raise RuntimeError(
            "Final-run keys are not complete and unique."
        )

    existing_summary = pd.read_csv(
        final_summary_path
    )

    if len(existing_summary) != expected_runs:
        raise RuntimeError(
            "Final summary row count mismatch: "
            f"expected={expected_runs}, "
            f"observed={len(existing_summary)}"
        )

    if existing_summary[
        [
            "dataset",
            "task_mode",
            "model_name",
            "seed",
        ]
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate keys exist in final_run_summary.csv."
        )

    existing_keys = {
        manifest_key(
            dataset=row.dataset,
            task_mode=row.task_mode,
            model_name=row.model_name,
            seed=row.seed,
        )
        for row in existing_summary.itertuples(
            index=False
        )
    }

    if existing_keys != seen_keys:
        missing_from_summary = (
            seen_keys - existing_keys
        )

        unexpected_in_summary = (
            existing_keys - seen_keys
        )

        raise RuntimeError(
            "Final summary key mismatch. "
            f"Missing={sorted(missing_from_summary)}, "
            f"unexpected={sorted(unexpected_in_summary)}"
        )

    embedded_summary = pd.DataFrame(
        manifest_summary_rows
    )

    metric_columns = [
        "test_accuracy",
        "test_balanced_accuracy",
        "test_macro_f1",
        "test_weighted_f1",
        "test_macro_precision",
        "test_macro_recall",
    ]

    comparison_keys = [
        "dataset",
        "task_mode",
        "model_name",
        "seed",
    ]

    existing_comparison = (
        existing_summary[
            comparison_keys
            + metric_columns
        ]
        .sort_values(
            comparison_keys,
            kind="stable",
        )
        .reset_index(drop=True)
    )

    embedded_comparison = (
        embedded_summary[
            comparison_keys
            + metric_columns
        ]
        .sort_values(
            comparison_keys,
            kind="stable",
        )
        .reset_index(drop=True)
    )

    if not np.allclose(
        existing_comparison[
            metric_columns
        ].to_numpy(dtype=float),
        embedded_comparison[
            metric_columns
        ].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            "Final summary metrics do not reproduce the "
            "per-run manifest metrics."
        )

    audit_directory = (
        Path(config["paths"]["output_dir"])
        / "audits"
    )

    audit_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    audit_csv_path = (
        audit_directory
        / "final_evaluation_integrity_summary.csv"
    )

    audit_json_path = (
        audit_directory
        / "final_evaluation_integrity_summary.json"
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
    )

    audit_frame.to_csv(
        audit_csv_path,
        index=False,
    )

    report = {
        "generated_utc": utc_now(),
        "lock_sha256": lock_digest,
        "locked_configurations":
            len(configurations),
        "locked_seeds": seeds,
        "expected_runs": expected_runs,
        "audited_runs":
            len(audit_rows),
        "passed_runs":
            int(
                audit_frame[
                    "status"
                ].eq("passed").sum()
            ),
        "failed_runs": 0,
        "all_passed": True,
        "test_evaluations_per_run": 1,
        "test_used_for_selection": False,
        "final_summary_path":
            str(final_summary_path),
        "final_summary_sha256":
            sha256_file(
                final_summary_path
            ),
        "audit_csv_path":
            str(audit_csv_path),
    }

    audit_json_path.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"Lock SHA-256: {lock_digest}"
    )
    print(
        f"Expected runs: {expected_runs}"
    )
    print(
        f"Audited runs: {len(audit_rows)}"
    )
    print(
        f"Passed runs: {report['passed_runs']}"
    )
    print("Failed runs: 0")
    print("Test evaluations per run: 1")
    print("Test used for selection: False")
    print(f"Saved: {audit_csv_path}")
    print(f"Saved: {audit_json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())