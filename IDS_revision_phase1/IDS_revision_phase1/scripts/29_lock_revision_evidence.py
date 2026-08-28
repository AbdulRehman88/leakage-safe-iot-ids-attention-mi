from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from ids_revision.utils.config import load_config


TEXT_SUFFIXES = {
    ".csv",
    ".json",
    ".py",
    ".yaml",
    ".yml",
    ".toml",
    ".md",
    ".txt",
}

FINAL_RUN_FILENAMES = {
    "final_run_manifest.json",
    "test_access_guard.json",
    "test_predictions.csv",
    "training_history.csv",
}

BENCHMARK_RUN_FILENAMES = {
    "benchmark_manifest.json",
    "batch_summary.csv",
    "latency_repeats.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a SHA-256 evidence lock covering the code, "
            "configuration, split and MI artifacts, selected "
            "configurations, held-out predictions, statistical "
            "analyses, sensitivity analyses, and controlled CPU "
            "benchmark outputs used for manuscript revision."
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
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def verify_digest_lock(
    manifest: dict[str, Any],
    label: str,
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
            f"{label} digest mismatch."
        )

    if bool(
        manifest.get(
            "test_metrics_used_for_selection",
            True,
        )
    ):
        raise RuntimeError(
            f"{label} indicates test-informed selection."
        )

    return actual_digest


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required JSON file: {path}"
        )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def require_equal(
    observed: Any,
    expected: Any,
    context: str,
) -> None:
    if observed != expected:
        raise RuntimeError(
            f"{context}: expected={expected!r}, "
            f"observed={observed!r}"
        )


def require_true(
    value: Any,
    context: str,
) -> None:
    if not bool(value):
        raise RuntimeError(
            f"{context}: expected True."
        )


def project_relative(
    path: Path,
    project_root: Path,
) -> str:
    resolved = path.resolve()

    try:
        return str(
            resolved.relative_to(
                project_root
            )
        ).replace("\\", "/")

    except ValueError:
        return str(
            resolved
        ).replace("\\", "/")


def main() -> int:
    args = parse_args()
    config = load_config(
        args.config
    )

    project_root = Path(
        config["_meta"]["project_root"]
    ).resolve()

    artifact_root = Path(
        config["paths"]["artifact_dir"]
    ).resolve()

    output_root = Path(
        config["paths"]["output_dir"]
    ).resolve()

    primary_lock_path = (
        artifact_root
        / "manifests"
        / "locked_final_configurations.json"
    )

    sensitivity_lock_path = (
        artifact_root
        / "manifests"
        / "locked_conflict_sensitivity_configurations.json"
    )

    primary_lock = load_json(
        primary_lock_path
    )

    sensitivity_lock = load_json(
        sensitivity_lock_path
    )

    primary_digest = verify_digest_lock(
        primary_lock,
        "Primary configuration lock",
    )

    sensitivity_digest = verify_digest_lock(
        sensitivity_lock,
        "Sensitivity configuration lock",
    )

    require_equal(
        sensitivity_lock[
            "source_primary_lock_sha256"
        ],
        primary_digest,
        "Sensitivity-to-primary lock linkage",
    )

    primary_result_root = (
        output_root
        / "final_results"
        / primary_digest[:16]
    )

    sensitivity_result_root = (
        output_root
        / "conflict_sensitivity_results"
        / sensitivity_digest[:16]
    )

    primary_evaluation_root = (
        artifact_root
        / "final_evaluation"
        / primary_digest[:16]
    )

    sensitivity_evaluation_root = (
        artifact_root
        / "conflict_sensitivity_evaluation"
        / sensitivity_digest[:16]
    )

    primary_evaluation_output_root = (
        output_root
        / "final_evaluation"
        / primary_digest[:16]
    )

    sensitivity_evaluation_output_root = (
        output_root
        / "conflict_sensitivity_evaluation"
        / sensitivity_digest[:16]
    )

    primary_audit_path = (
        output_root
        / "audits"
        / "final_evaluation_integrity_summary.json"
    )

    sensitivity_audit_path = (
        output_root
        / "audits"
        / "conflict_sensitivity_integrity_summary.json"
    )

    benchmark_audit_path = (
        output_root
        / "audits"
        / "controlled_cpu_benchmark_integrity_summary.json"
    )

    primary_audit = load_json(
        primary_audit_path
    )

    sensitivity_audit = load_json(
        sensitivity_audit_path
    )

    benchmark_audit = load_json(
        benchmark_audit_path
    )

    require_true(
        primary_audit.get(
            "all_passed"
        ),
        "Primary evaluation audit",
    )

    require_equal(
        int(
            primary_audit[
                "passed_runs"
            ]
        ),
        280,
        "Primary passed-run count",
    )

    require_true(
        sensitivity_audit.get(
            "all_passed"
        ),
        "Sensitivity audit",
    )

    require_equal(
        int(
            sensitivity_audit[
                "passed_runs"
            ]
        ),
        140,
        "Sensitivity passed-run count",
    )

    require_equal(
        bool(
            sensitivity_audit[
                "retuning_performed"
            ]
        ),
        False,
        "Sensitivity retuning status",
    )

    require_true(
        benchmark_audit.get(
            "all_checks_passed"
        ),
        "Controlled CPU benchmark audit",
    )

    require_equal(
        int(
            benchmark_audit[
                "passed_model_artifacts"
            ]
        ),
        280,
        "Controlled benchmark model count",
    )

    require_equal(
        int(
            benchmark_audit[
                "batch_summary_rows"
            ]
        ),
        560,
        "Controlled benchmark batch rows",
    )

    require_equal(
        int(
            benchmark_audit[
                "repeat_rows"
            ]
        ),
        16800,
        "Controlled benchmark repeat rows",
    )

    require_equal(
        bool(
            benchmark_audit[
                "single_thread_cpu"
            ]
        ),
        True,
        "Controlled benchmark CPU policy",
    )

    require_equal(
        bool(
            benchmark_audit[
                "test_data_accessed"
            ]
        ),
        False,
        "Controlled benchmark test-data access",
    )

    benchmark_id = str(
        benchmark_audit[
            "benchmark_id"
        ]
    )

    benchmark_artifact_root = (
        artifact_root
        / "controlled_cpu_benchmark"
        / primary_digest[:16]
        / benchmark_id
    )

    benchmark_result_root = (
        primary_result_root
        / "controlled_cpu_benchmark"
        / benchmark_id
    )

    analysis_manifests = {
        "primary_aggregation": (
            primary_result_root
            / "aggregation_manifest.json"
        ),
        "primary_statistics": (
            primary_result_root
            / "statistical_analysis"
            / "statistical_analysis_manifest.json"
        ),
        "primary_classwise": (
            primary_result_root
            / "classwise_diagnostics"
            / "classwise_diagnostics_manifest.json"
        ),
        "primary_mi_stability": (
            primary_result_root
            / "mi_stability"
            / "mi_stability_manifest.json"
        ),
        "matched_validation_ablation": (
            primary_result_root
            / "matched_validation_ablation"
            / "matched_validation_ablation_manifest.json"
        ),
        "efficiency_diagnostics": (
            primary_result_root
            / "efficiency_diagnostics"
            / "efficiency_diagnostics_manifest.json"
        ),
        "controlled_cpu_benchmark": (
            benchmark_result_root
            / "controlled_cpu_benchmark_manifest.json"
        ),
        "sensitivity_aggregation": (
            sensitivity_result_root
            / "sensitivity_aggregation_manifest.json"
        ),
        "sensitivity_classwise": (
            sensitivity_result_root
            / "classwise_diagnostics"
            / "classwise_diagnostics_manifest.json"
        ),
        "sensitivity_mi_stability": (
            sensitivity_result_root
            / "mi_stability"
            / "mi_stability_manifest.json"
        ),
    }

    manifests = {
        name: load_json(path)
        for name, path
        in analysis_manifests.items()
    }

    require_true(
        manifests[
            "primary_aggregation"
        ].get("all_checks_passed"),
        "Primary aggregation",
    )

    require_equal(
        int(
            manifests[
                "primary_aggregation"
            ]["input_run_count"]
        ),
        280,
        "Primary aggregation run count",
    )

    require_equal(
        int(
            manifests[
                "primary_aggregation"
            ]["aggregate_group_count"]
        ),
        56,
        "Primary aggregation group count",
    )

    require_true(
        manifests[
            "primary_statistics"
        ].get("all_checks_passed"),
        "Statistical analysis",
    )

    require_equal(
        int(
            manifests[
                "primary_statistics"
            ]["comparison_row_count"]
        ),
        144,
        "Statistical comparison count",
    )

    require_true(
        manifests[
            "primary_classwise"
        ].get("all_checks_passed"),
        "Primary class-wise diagnostics",
    )

    require_equal(
        int(
            manifests[
                "primary_classwise"
            ]["processed_run_count"]
        ),
        280,
        "Primary class-wise run count",
    )

    require_true(
        manifests[
            "primary_mi_stability"
        ].get("all_checks_passed"),
        "Primary MI stability",
    )

    require_equal(
        int(
            manifests[
                "primary_mi_stability"
            ][
                "mi_configuration_group_count"
            ]
        ),
        16,
        "Primary MI stability group count",
    )

    require_true(
        manifests[
            "matched_validation_ablation"
        ].get("all_checks_passed"),
        "Matched validation ablation",
    )

    require_equal(
        int(
            manifests[
                "matched_validation_ablation"
            ]["source_candidate_count"]
        ),
        400,
        "Matched-ablation candidate count",
    )

    require_equal(
        int(
            manifests[
                "matched_validation_ablation"
            ][
                "matched_candidate_comparison_count"
            ]
        ),
        520,
        "Matched-ablation comparison count",
    )

    require_equal(
        int(
            manifests[
                "matched_validation_ablation"
            ]["summary_by_k_group_count"]
        ),
        130,
        "Matched-ablation summary count",
    )

    require_true(
        manifests[
            "efficiency_diagnostics"
        ].get("all_checks_passed"),
        "Efficiency diagnostics",
    )

    require_equal(
        int(
            manifests[
                "efficiency_diagnostics"
            ]["run_count"]
        ),
        280,
        "Efficiency run count",
    )

    require_equal(
        int(
            manifests[
                "efficiency_diagnostics"
            ]["aggregate_group_count"]
        ),
        56,
        "Efficiency group count",
    )

    require_true(
        manifests[
            "controlled_cpu_benchmark"
        ].get("all_checks_passed"),
        "Controlled benchmark manifest",
    )

    require_equal(
        manifests[
            "controlled_cpu_benchmark"
        ]["benchmark_id"],
        benchmark_id,
        "Controlled benchmark ID",
    )

    require_equal(
        int(
            manifests[
                "controlled_cpu_benchmark"
            ]["completed_model_artifacts"]
        ),
        280,
        "Controlled benchmark completed models",
    )

    require_true(
        manifests[
            "sensitivity_aggregation"
        ].get("all_checks_passed"),
        "Sensitivity aggregation",
    )

    require_equal(
        int(
            manifests[
                "sensitivity_aggregation"
            ]["sensitivity_run_count"]
        ),
        140,
        "Sensitivity aggregation run count",
    )

    require_equal(
        int(
            manifests[
                "sensitivity_aggregation"
            ]["aggregate_group_count"]
        ),
        28,
        "Sensitivity aggregation group count",
    )

    require_true(
        manifests[
            "sensitivity_classwise"
        ].get("all_checks_passed"),
        "Sensitivity class-wise diagnostics",
    )

    require_equal(
        int(
            manifests[
                "sensitivity_classwise"
            ]["processed_run_count"]
        ),
        140,
        "Sensitivity class-wise run count",
    )

    require_true(
        manifests[
            "sensitivity_mi_stability"
        ].get("all_checks_passed"),
        "Sensitivity MI stability",
    )

    require_equal(
        int(
            manifests[
                "sensitivity_mi_stability"
            ][
                "mi_configuration_group_count"
            ]
        ),
        8,
        "Sensitivity MI stability group count",
    )

    output_json_path = (
        artifact_root
        / "manifests"
        / "locked_revision_evidence.json"
    )

    output_csv_path = (
        artifact_root
        / "manifests"
        / "locked_revision_evidence.csv"
    )

    collected: dict[
        Path,
        set[str],
    ] = {}

    def add_file(
        path: Path,
        category: str,
        required: bool = True,
    ) -> None:
        resolved = path.resolve()

        if resolved in {
            output_json_path.resolve(),
            output_csv_path.resolve(),
        }:
            return

        if not resolved.exists():
            if required:
                raise FileNotFoundError(
                    f"Missing evidence file: {resolved}"
                )

            return

        if not resolved.is_file():
            raise RuntimeError(
                f"Evidence path is not a file: {resolved}"
            )

        collected.setdefault(
            resolved,
            set(),
        ).add(category)

    def add_tree(
        root: Path,
        category: str,
        suffixes: set[str] | None = None,
        allowed_names: set[str] | None = None,
        required: bool = True,
    ) -> None:
        if not root.exists():
            if required:
                raise FileNotFoundError(
                    f"Missing evidence directory: {root}"
                )

            return

        matched = 0

        for path in root.rglob("*"):
            if not path.is_file():
                continue

            if (
                suffixes is not None
                and path.suffix.lower()
                not in suffixes
            ):
                continue

            if (
                allowed_names is not None
                and path.name
                not in allowed_names
            ):
                continue

            if path.name.endswith(
                ".tmp"
            ):
                continue

            add_file(
                path,
                category,
            )

            matched += 1

        if required and matched == 0:
            raise RuntimeError(
                f"No evidence files found under: {root}"
            )

    add_file(
        primary_lock_path,
        "configuration_locks",
    )

    add_file(
        sensitivity_lock_path,
        "configuration_locks",
    )

    primary_lock_csv = (
        primary_lock_path.with_suffix(
            ".csv"
        )
    )

    sensitivity_lock_csv = (
        sensitivity_lock_path.with_suffix(
            ".csv"
        )
    )

    add_file(
        primary_lock_csv,
        "configuration_locks",
    )

    add_file(
        sensitivity_lock_csv,
        "configuration_locks",
    )

    for path in [
        primary_audit_path,
        sensitivity_audit_path,
        benchmark_audit_path,
    ]:
        add_file(
            path,
            "integrity_audits",
        )

        csv_counterpart = (
            path.with_suffix(
                ".csv"
            )
        )

        add_file(
            csv_counterpart,
            "integrity_audits",
        )

    add_tree(
        output_root / "audits",
        "integrity_audits",
        suffixes={
            ".csv",
            ".json",
        },
    )

    add_tree(
        primary_result_root,
        "primary_result_summaries",
        suffixes={
            ".csv",
            ".json",
        },
    )

    add_tree(
        sensitivity_result_root,
        "sensitivity_result_summaries",
        suffixes={
            ".csv",
            ".json",
        },
    )

    add_tree(
        primary_evaluation_output_root,
        "primary_evaluation_summaries",
        suffixes={
            ".csv",
            ".json",
        },
    )

    add_tree(
        sensitivity_evaluation_output_root,
        "sensitivity_evaluation_summaries",
        suffixes={
            ".csv",
            ".json",
        },
    )

    add_tree(
        primary_evaluation_root,
        "primary_per_run_evidence",
        allowed_names=
            FINAL_RUN_FILENAMES,
    )

    add_tree(
        sensitivity_evaluation_root,
        "sensitivity_per_run_evidence",
        allowed_names=
            FINAL_RUN_FILENAMES,
    )

    primary_failures = list(
        primary_evaluation_root.rglob(
            "failure_manifest.json"
        )
    )

    sensitivity_failures = list(
        sensitivity_evaluation_root.rglob(
            "failure_manifest.json"
        )
    )

    if primary_failures:
        raise RuntimeError(
            "Failure manifests remain in primary evaluation."
        )

    if sensitivity_failures:
        raise RuntimeError(
            "Failure manifests remain in sensitivity evaluation."
        )

    add_tree(
        benchmark_artifact_root,
        "controlled_cpu_per_run_evidence",
        allowed_names=
            BENCHMARK_RUN_FILENAMES,
    )

    benchmark_failures = list(
        benchmark_artifact_root.rglob(
            "failure_manifest.json"
        )
    )

    if benchmark_failures:
        raise RuntimeError(
            "Failure manifests remain in controlled benchmark."
        )

    add_tree(
        benchmark_result_root,
        "controlled_cpu_summary_evidence",
        suffixes={
            ".csv",
            ".json",
        },
    )

    add_tree(
        output_root
        / "selection",
        "validation_selected_configurations",
        suffixes={
            ".csv",
            ".json",
        },
    )

    validation_search_root = (
        output_root
        / "validation_search"
    )

    if validation_search_root.exists():
        for path in (
            validation_search_root.rglob(
                "candidate_summary.csv"
            )
        ):
            add_file(
                path,
                "validation_candidate_summaries",
            )

    add_tree(
        artifact_root
        / "feature_selection"
        / "mutual_information",
        "mutual_information_artifacts",
        suffixes={
            ".csv",
            ".json",
        },
    )

    add_tree(
        artifact_root
        / "splits",
        "split_registries",
        suffixes={
            ".csv",
            ".json",
        },
    )

    optional_integrity_root = (
        output_root
        / "revision"
        / "integrity_audit"
    )

    add_tree(
        optional_integrity_root,
        "dataset_integrity_audits",
        suffixes={
            ".csv",
            ".json",
            ".txt",
        },
        required=False,
    )

    add_tree(
        project_root
        / "src"
        / "ids_revision",
        "source_code",
        suffixes={
            ".py",
        },
    )

    add_tree(
        project_root
        / "scripts",
        "source_code",
        suffixes={
            ".py",
        },
    )

    for optional_path in [
        project_root
        / "configs"
        / "config.local.yaml",
        project_root
        / "configs"
        / "config.example.yaml",
        project_root
        / "pyproject.toml",
        project_root
        / "requirements-revision.txt",
        project_root
        / "README.md",
        artifact_root
        / "manifests"
        / "resolved_config.json",
    ]:
        add_file(
            optional_path,
            "configuration_and_environment",
            required=False,
        )

    evidence_rows: list[
        dict[str, Any]
    ] = []

    category_counter: Counter[
        str
    ] = Counter()

    total_bytes = 0

    sorted_files = sorted(
        collected,
        key=lambda value:
            project_relative(
                value,
                project_root,
            ),
    )

    for path in sorted_files:
        categories = sorted(
            collected[path]
        )

        for category in categories:
            category_counter[
                category
            ] += 1

        size_bytes = int(
            path.stat().st_size
        )

        total_bytes += size_bytes

        evidence_rows.append({
            "relative_path":
                project_relative(
                    path,
                    project_root,
                ),
            "sha256":
                sha256_file(path),
            "size_bytes":
                size_bytes,
            "categories":
                ";".join(categories),
        })

    if not evidence_rows:
        raise RuntimeError(
            "No evidence files were collected."
        )

    evidence_frame = pd.DataFrame(
        evidence_rows
    )

    if evidence_frame[
        "relative_path"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate paths exist in the evidence inventory."
        )

    inventory_records = (
        evidence_frame.to_dict(
            orient="records"
        )
    )

    core_manifest = {
        "schema_version": 1,
        "purpose": (
            "SHA-256 lock for the code and scientific evidence "
            "used in the leakage-safe multi-dataset IDS revision"
        ),
        "primary_configuration_lock_sha256":
            primary_digest,
        "sensitivity_configuration_lock_sha256":
            sensitivity_digest,
        "controlled_cpu_benchmark_id":
            benchmark_id,
        "verified_scientific_counts": {
            "primary_final_runs": 280,
            "sensitivity_final_runs": 140,
            "validation_neural_candidates": 400,
            "primary_aggregate_groups": 56,
            "sensitivity_aggregate_groups": 28,
            "planned_statistical_comparisons": 144,
            "matched_validation_comparisons": 520,
            "matched_validation_groups_by_k": 130,
            "primary_mi_stability_groups": 16,
            "sensitivity_mi_stability_groups": 8,
            "controlled_cpu_model_artifacts": 280,
            "controlled_cpu_batch_rows": 560,
            "controlled_cpu_repeat_rows": 16800,
        },
        "scientific_safeguards": {
            "test_metrics_used_for_selection":
                False,
            "test_evaluations_per_primary_run":
                1,
            "test_evaluations_per_sensitivity_run":
                1,
            "sensitivity_retuning_performed":
                False,
            "controlled_cpu_training_performed":
                False,
            "controlled_cpu_test_data_accessed":
                False,
            "controlled_cpu_synthetic_inputs_only":
                True,
        },
        "evidence_file_count":
            len(evidence_rows),
        "evidence_total_bytes":
            total_bytes,
        "category_file_counts":
            dict(
                sorted(
                    category_counter.items()
                )
            ),
        "files":
            inventory_records,
    }

    canonical_payload = json.dumps(
        core_manifest,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    evidence_lock_sha256 = (
        hashlib.sha256(
            canonical_payload
        ).hexdigest()
    )

    final_manifest = {
        "generated_utc":
            utc_now(),
        "evidence_lock_sha256":
            evidence_lock_sha256,
        **core_manifest,
    }

    temporary_json = (
        output_json_path.with_suffix(
            ".json.tmp"
        )
    )

    temporary_json.write_text(
        json.dumps(
            final_manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary_json.replace(
        output_json_path
    )

    evidence_frame.to_csv(
        output_csv_path,
        index=False,
    )

    print(
        f"Primary lock SHA-256: "
        f"{primary_digest}"
    )

    print(
        f"Sensitivity lock SHA-256: "
        f"{sensitivity_digest}"
    )

    print(
        f"Controlled benchmark ID: "
        f"{benchmark_id}"
    )

    print(
        f"Evidence files locked: "
        f"{len(evidence_rows)}"
    )

    print(
        f"Evidence bytes locked: "
        f"{total_bytes}"
    )

    print(
        "Primary final runs verified: 280"
    )

    print(
        "Sensitivity final runs verified: 140"
    )

    print(
        "Controlled CPU model artifacts verified: 280"
    )

    print(
        "Test metrics used for selection: False"
    )

    print(
        "Sensitivity retuning performed: False"
    )

    print(
        f"Evidence lock SHA-256: "
        f"{evidence_lock_sha256}"
    )

    print(
        "\nEvidence files by category:"
    )

    for category, count in sorted(
        category_counter.items()
    ):
        print(
            f"  {category}: {count}"
        )

    print(
        f"\nSaved: {output_json_path}"
    )

    print(
        f"Saved: {output_csv_path}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())