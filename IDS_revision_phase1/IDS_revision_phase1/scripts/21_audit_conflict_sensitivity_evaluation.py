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

SENSITIVITY_POLICY = "exclude_conflicting_groups"
ANALYSIS_SCOPE = "conflicting_group_exclusion_sensitivity"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit completeness, provenance, and one-time test "
            "access for the conflict-exclusion sensitivity runs."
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
            "Sensitivity configuration-lock digest mismatch."
        )

    if bool(
        manifest.get(
            "test_metrics_used_for_selection",
            True,
        )
    ):
        raise RuntimeError(
            "Sensitivity lock indicates test-informed selection."
        )

    if bool(
        manifest.get(
            "retuning_performed",
            True,
        )
    ):
        raise RuntimeError(
            "Sensitivity lock indicates additional retuning."
        )

    if bool(
        manifest.get(
            "additional_validation_search_performed",
            True,
        )
    ):
        raise RuntimeError(
            "Sensitivity lock indicates an additional "
            "validation search."
        )

    if (
        manifest.get("sensitivity_policy")
        != SENSITIVITY_POLICY
    ):
        raise RuntimeError(
            "Unexpected sensitivity split policy."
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
        / "conflict_sensitivity_evaluation"
        / lock_digest[:16]
        / record["split_policy"]
        / record["dataset"]
        / record["task_mode"]
        / safe_component(
            record["model_name"]
        )
        / f"seed_{seed}"
    )


def validate_metrics(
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
                f"{context}/{metric_name} is outside [0,1]: "
                f"{value}"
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


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    sensitivity_lock_path = (
        Path(config["paths"]["artifact_dir"])
        / "manifests"
        / "locked_conflict_sensitivity_configurations.json"
    )

    if not sensitivity_lock_path.exists():
        raise FileNotFoundError(
            f"Missing sensitivity lock: {sensitivity_lock_path}"
        )

    sensitivity_lock = json.loads(
        sensitivity_lock_path.read_text(
            encoding="utf-8"
        )
    )

    lock_digest = verify_lock(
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

    primary_digest = str(
        primary_lock["lock_sha256"]
    )

    if (
        primary_digest
        != sensitivity_lock[
            "source_primary_lock_sha256"
        ]
    ):
        raise RuntimeError(
            "Sensitivity lock is not linked to the expected "
            "primary configuration lock."
        )

    configurations = list(
        sensitivity_lock[
            "configurations"
        ]
    )

    seeds = [
        int(value)
        for value in sensitivity_lock[
            "seeds"
        ]
    ]

    expected_runs = (
        len(configurations)
        * len(seeds)
    )

    if expected_runs != int(
        sensitivity_lock[
            "expected_run_count"
        ]
    ):
        raise RuntimeError(
            "Sensitivity expected-run count is inconsistent."
        )

    summary_path = (
        Path(config["paths"]["output_dir"])
        / "conflict_sensitivity_evaluation"
        / lock_digest[:16]
        / "sensitivity_run_summary.csv"
    )

    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing sensitivity summary: {summary_path}"
        )

    audit_rows: list[dict[str, Any]] = []
    embedded_summary_rows: list[
        dict[str, Any]
    ] = []

    seen_keys: set[
        tuple[str, str, str, int]
    ] = set()

    for record in configurations:
        if (
            record["split_policy"]
            != SENSITIVITY_POLICY
        ):
            raise RuntimeError(
                "Locked record does not use the sensitivity policy."
            )

        if bool(
            record.get(
                "retuning_performed",
                True,
            )
        ):
            raise RuntimeError(
                "Locked record indicates retuning."
            )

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

            elif record["model_family"] == "classical":
                required_paths.append(
                    directory
                    / "model.joblib"
                )

            else:
                raise RuntimeError(
                    "Unknown sensitivity model family: "
                    f"{record['model_family']}"
                )

            missing_paths = [
                str(path)
                for path in required_paths
                if not path.exists()
            ]

            if missing_paths:
                raise FileNotFoundError(
                    "Missing sensitivity artifacts:\n"
                    + "\n".join(missing_paths)
                )

            empty_paths = [
                str(path)
                for path in required_paths
                if path.stat().st_size == 0
            ]

            if empty_paths:
                raise RuntimeError(
                    "Empty sensitivity artifacts:\n"
                    + "\n".join(empty_paths)
                )

            if failure_path.exists():
                raise RuntimeError(
                    "Completed sensitivity run contains a "
                    f"failure manifest: {failure_path}"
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

            expected_key = run_key(
                dataset=record["dataset"],
                task_mode=record["task_mode"],
                model_name=record["model_name"],
                seed=seed,
            )

            if expected_key in seen_keys:
                raise RuntimeError(
                    f"Duplicate sensitivity run: {expected_key}"
                )

            seen_keys.add(expected_key)

            observed_key = run_key(
                dataset=manifest["dataset"],
                task_mode=manifest["task_mode"],
                model_name=manifest["model_name"],
                seed=manifest["seed"],
            )

            if observed_key != expected_key:
                raise RuntimeError(
                    "Sensitivity manifest identity mismatch: "
                    f"expected={expected_key}, "
                    f"observed={observed_key}"
                )

            if manifest.get("status") != "completed":
                raise RuntimeError(
                    f"Incomplete sensitivity run: {expected_key}"
                )

            if (
                manifest.get("analysis_scope")
                != ANALYSIS_SCOPE
            ):
                raise RuntimeError(
                    f"Invalid analysis scope: {expected_key}"
                )

            if (
                manifest.get("lock_sha256")
                != lock_digest
            ):
                raise RuntimeError(
                    f"Sensitivity lock mismatch: {expected_key}"
                )

            if (
                manifest.get(
                    "source_primary_lock_sha256"
                )
                != primary_digest
            ):
                raise RuntimeError(
                    f"Primary-lock mismatch: {expected_key}"
                )

            if (
                manifest.get("split_policy")
                != SENSITIVITY_POLICY
            ):
                raise RuntimeError(
                    f"Incorrect split policy: {expected_key}"
                )

            if (
                manifest.get(
                    "development_candidate_id"
                )
                != record["candidate_id"]
            ):
                raise RuntimeError(
                    f"Candidate mismatch: {expected_key}"
                )

            if (
                manifest.get(
                    "locked_hyperparameters"
                )
                != record["hyperparameters"]
            ):
                raise RuntimeError(
                    f"Hyperparameter mismatch: {expected_key}"
                )

            if bool(
                manifest.get(
                    "retuning_performed",
                    True,
                )
            ):
                raise RuntimeError(
                    f"Retuning detected: {expected_key}"
                )

            if bool(
                manifest.get(
                    "additional_validation_search_performed",
                    True,
                )
            ):
                raise RuntimeError(
                    "Additional sensitivity validation search "
                    f"detected: {expected_key}"
                )

            if (
                manifest.get(
                    "hyperparameter_source"
                )
                != "primary_validation_selected_configurations"
            ):
                raise RuntimeError(
                    "Unexpected hyperparameter source: "
                    f"{expected_key}"
                )

            if bool(
                manifest.get(
                    "test_used_for_selection",
                    True,
                )
            ):
                raise RuntimeError(
                    f"Test-informed selection detected: {expected_key}"
                )

            if int(
                manifest.get(
                    "test_evaluations_performed",
                    0,
                )
            ) != 1:
                raise RuntimeError(
                    "Test was not evaluated exactly once: "
                    f"{expected_key}"
                )

            if guard.get("status") != "completed":
                raise RuntimeError(
                    f"Incomplete test guard: {expected_key}"
                )

            if (
                guard.get("lock_sha256")
                != lock_digest
            ):
                raise RuntimeError(
                    f"Guard lock mismatch: {expected_key}"
                )

            guard_key = run_key(
                dataset=guard["dataset"],
                task_mode=guard["task_mode"],
                model_name=guard["model_name"],
                seed=guard["seed"],
            )

            if guard_key != expected_key:
                raise RuntimeError(
                    f"Guard identity mismatch: {expected_key}"
                )

            validate_metrics(
                manifest["validation_metrics"],
                context=(
                    f"{expected_key}/validation"
                ),
            )

            validate_metrics(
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

            embedded_summary = dict(
                manifest["summary_row"]
            )

            embedded_key = run_key(
                dataset=embedded_summary[
                    "dataset"
                ],
                task_mode=embedded_summary[
                    "task_mode"
                ],
                model_name=embedded_summary[
                    "model_name"
                ],
                seed=embedded_summary[
                    "seed"
                ],
            )

            if embedded_key != expected_key:
                raise RuntimeError(
                    "Embedded sensitivity summary mismatch: "
                    f"{expected_key}"
                )

            if bool(
                embedded_summary.get(
                    "retuning_performed",
                    True,
                )
            ):
                raise RuntimeError(
                    "Embedded summary indicates retuning: "
                    f"{expected_key}"
                )

            embedded_summary_rows.append(
                embedded_summary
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
                "split_policy":
                    SENSITIVITY_POLICY,
                "status":
                    "passed",
                "retuning_performed":
                    False,
                "test_evaluations_performed":
                    1,
                "test_rows":
                    test_rows,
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
            "Sensitivity run keys are incomplete or duplicated."
        )

    existing_summary = pd.read_csv(
        summary_path
    )

    if len(existing_summary) != expected_runs:
        raise RuntimeError(
            "Sensitivity summary row-count mismatch: "
            f"expected={expected_runs}, "
            f"observed={len(existing_summary)}"
        )

    summary_key_columns = [
        "dataset",
        "task_mode",
        "model_name",
        "seed",
    ]

    if existing_summary[
        summary_key_columns
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate sensitivity summary keys detected."
        )

    existing_keys = {
        run_key(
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
        raise RuntimeError(
            "Sensitivity summary keys do not match the "
            "per-run manifests."
        )

    embedded_summary = pd.DataFrame(
        embedded_summary_rows
    )

    metric_columns = [
        "test_accuracy",
        "test_balanced_accuracy",
        "test_macro_f1",
        "test_weighted_f1",
        "test_macro_precision",
        "test_macro_recall",
    ]

    existing_comparison = (
        existing_summary[
            summary_key_columns
            + metric_columns
        ]
        .sort_values(
            summary_key_columns,
            kind="stable",
        )
        .reset_index(drop=True)
    )

    embedded_comparison = (
        embedded_summary[
            summary_key_columns
            + metric_columns
        ]
        .sort_values(
            summary_key_columns,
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
            "Sensitivity summary metrics do not reproduce "
            "the per-run manifest metrics."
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
        / "conflict_sensitivity_integrity_summary.csv"
    )

    audit_json_path = (
        audit_directory
        / "conflict_sensitivity_integrity_summary.json"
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
        "generated_utc":
            utc_now(),
        "analysis_scope":
            ANALYSIS_SCOPE,
        "sensitivity_policy":
            SENSITIVITY_POLICY,
        "sensitivity_lock_sha256":
            lock_digest,
        "source_primary_lock_sha256":
            primary_digest,
        "locked_configurations":
            len(configurations),
        "locked_seeds":
            seeds,
        "expected_runs":
            expected_runs,
        "audited_runs":
            len(audit_rows),
        "passed_runs":
            int(
                audit_frame[
                    "status"
                ].eq("passed").sum()
            ),
        "failed_runs":
            0,
        "all_passed":
            True,
        "retuning_performed":
            False,
        "additional_validation_search_performed":
            False,
        "test_evaluations_per_run":
            1,
        "test_used_for_selection":
            False,
        "sensitivity_summary_path":
            str(summary_path),
        "sensitivity_summary_sha256":
            sha256_file(
                summary_path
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
        f"Sensitivity lock SHA-256: {lock_digest}"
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
    print("Retuning performed: False")
    print("Test evaluations per run: 1")
    print("Test used for selection: False")
    print(f"Saved: {audit_csv_path}")
    print(f"Saved: {audit_json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())