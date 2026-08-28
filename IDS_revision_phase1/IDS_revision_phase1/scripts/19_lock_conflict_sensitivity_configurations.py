from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ids_revision.models.neural import variant_uses_mi
from ids_revision.utils.config import load_config


SENSITIVITY_POLICY = "exclude_conflicting_groups"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Lock the conflicting-group exclusion sensitivity "
            "analysis without additional model selection."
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


def verify_manifest_lock(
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
            "Primary configuration-lock digest mismatch."
        )

    if bool(
        manifest.get(
            "test_metrics_used_for_selection",
            True,
        )
    ):
        raise RuntimeError(
            "Primary configurations used test information."
        )

    return actual_digest


def verify_split_artifacts(
    config: dict[str, Any],
    dataset_name: str,
    task_mode: str,
    seed: int,
) -> tuple[Path, Path]:
    directory = (
        Path(config["paths"]["artifact_dir"])
        / "splits"
        / SENSITIVITY_POLICY
        / dataset_name
        / task_mode
    )

    csv_path = (
        directory
        / f"split_seed_{seed}.csv"
    )

    json_path = (
        directory
        / f"split_seed_{seed}.json"
    )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing sensitivity split: {csv_path}"
        )

    if not json_path.exists():
        raise FileNotFoundError(
            f"Missing sensitivity metadata: {json_path}"
        )

    metadata = json.loads(
        json_path.read_text(
            encoding="utf-8"
        )
    )

    if (
        metadata.get("policy")
        != SENSITIVITY_POLICY
    ):
        raise RuntimeError(
            f"Unexpected split policy in {json_path}"
        )

    if int(
        metadata.get(
            "cross_split_feature_groups",
            -1,
        )
    ) != 0:
        raise RuntimeError(
            f"Cross-split feature groups detected: {json_path}"
        )

    return csv_path, json_path


def verify_mi_artifact(
    config: dict[str, Any],
    record: dict[str, Any],
    seed: int,
) -> Path:
    effective_k = int(
        record["hyperparameters"][
            "effective_k"
        ]
    )

    path = (
        Path(config["paths"]["artifact_dir"])
        / "feature_selection"
        / "mutual_information"
        / SENSITIVITY_POLICY
        / record["dataset"]
        / record["task_mode"]
        / f"seed_{seed}"
        / "mi_manifest.json"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Missing sensitivity MI manifest: {path}"
        )

    manifest = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if (
        manifest.get("fit_scope")
        != "training_only"
    ):
        raise RuntimeError(
            f"MI fitting is not training-only: {path}"
        )

    matches = [
        selection
        for selection in manifest[
            "selections"
        ]
        if (
            int(
                selection["effective_k"]
            )
            == effective_k
            and not bool(
                selection[
                    "is_duplicate_effective_k"
                ]
            )
        )
    ]

    if len(matches) != 1:
        raise RuntimeError(
            "Could not resolve one canonical sensitivity MI "
            f"selection for {record['dataset']}/"
            f"{record['task_mode']}/{record['model_name']}/"
            f"seed={seed}/k={effective_k}."
        )

    return path


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    primary_lock_path = (
        Path(config["paths"]["artifact_dir"])
        / "manifests"
        / "locked_final_configurations.json"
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

    primary_lock_digest = verify_manifest_lock(
        primary_lock
    )

    sensitivity_datasets = list(
        config["splitting"].get(
            "conflict_sensitivity_datasets",
            [],
        )
    )

    if not sensitivity_datasets:
        raise RuntimeError(
            "No conflict-sensitivity datasets are configured."
        )

    unknown_datasets = (
        set(sensitivity_datasets)
        - set(config["datasets"])
    )

    if unknown_datasets:
        raise KeyError(
            "Unknown sensitivity datasets: "
            f"{sorted(unknown_datasets)}"
        )

    seeds = [
        int(value)
        for value in primary_lock[
            "final_seeds"
        ]
    ]

    primary_records = [
        record
        for record in primary_lock[
            "configurations"
        ]
        if record["dataset"]
        in sensitivity_datasets
    ]

    expected_configuration_count = (
        len(sensitivity_datasets)
        * len(config["tasks"])
        * 7
    )

    if (
        len(primary_records)
        != expected_configuration_count
    ):
        raise RuntimeError(
            "Unexpected number of primary configurations for "
            "the sensitivity datasets: expected "
            f"{expected_configuration_count}, received "
            f"{len(primary_records)}."
        )

    locked_records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    source_artifacts: list[dict[str, str]] = []

    for dataset_name in sensitivity_datasets:
        for task_mode in config["tasks"]:
            for seed in seeds:
                split_csv, split_json = (
                    verify_split_artifacts(
                        config=config,
                        dataset_name=dataset_name,
                        task_mode=task_mode,
                        seed=seed,
                    )
                )

                source_artifacts.extend([
                    {
                        "path": str(split_csv),
                        "sha256":
                            sha256_file(split_csv),
                    },
                    {
                        "path": str(split_json),
                        "sha256":
                            sha256_file(split_json),
                    },
                ])

    for primary_record in primary_records:
        sensitivity_record = {
            **primary_record,
            "split_policy":
                SENSITIVITY_POLICY,
            "source_primary_split_policy":
                primary_record[
                    "split_policy"
                ],
            "source_primary_lock_sha256":
                primary_lock_digest,
            "selection_scope":
                "reuse_primary_selected_hyperparameters",
            "retuning_performed":
                False,
            "sensitivity_purpose": (
                "Assess robustness after excluding identical-"
                "feature groups with conflicting labels."
            ),
        }

        if (
            sensitivity_record[
                "model_family"
            ]
            == "neural"
            and variant_uses_mi(
                sensitivity_record[
                    "model_name"
                ]
            )
        ):
            for seed in seeds:
                mi_path = verify_mi_artifact(
                    config=config,
                    record=sensitivity_record,
                    seed=seed,
                )

                source_artifacts.append({
                    "path": str(mi_path),
                    "sha256":
                        sha256_file(mi_path),
                })

        locked_records.append(
            sensitivity_record
        )

        hyperparameters = (
            sensitivity_record[
                "hyperparameters"
            ]
        )

        csv_rows.append({
            "dataset":
                sensitivity_record[
                    "dataset"
                ],
            "task_mode":
                sensitivity_record[
                    "task_mode"
                ],
            "model_family":
                sensitivity_record[
                    "model_family"
                ],
            "model_name":
                sensitivity_record[
                    "model_name"
                ],
            "candidate_id":
                sensitivity_record[
                    "candidate_id"
                ],
            "sensitivity_policy":
                SENSITIVITY_POLICY,
            "source_primary_policy":
                primary_record[
                    "split_policy"
                ],
            "retuning_performed":
                False,
            "hyperparameters_json":
                json.dumps(
                    hyperparameters,
                    sort_keys=True,
                ),
        })

    expected_runs = (
        len(locked_records)
        * len(seeds)
    )

    core_manifest = {
        "schema_version": 1,
        "purpose": (
            "Locked conflicting-label feature-group exclusion "
            "sensitivity analysis"
        ),
        "source_primary_lock_path":
            str(primary_lock_path),
        "source_primary_lock_sha256":
            primary_lock_digest,
        "sensitivity_policy":
            SENSITIVITY_POLICY,
        "sensitivity_datasets":
            sensitivity_datasets,
        "tasks":
            list(config["tasks"]),
        "seeds":
            seeds,
        "configuration_count":
            len(locked_records),
        "expected_run_count":
            expected_runs,
        "hyperparameter_source":
            "primary_validation_selected_configurations",
        "additional_validation_search_performed":
            False,
        "retuning_performed":
            False,
        "test_metrics_used_for_selection":
            False,
        "source_artifacts":
            sorted(
                source_artifacts,
                key=lambda item: item["path"],
            ),
        "configurations":
            locked_records,
    }

    canonical_payload = json.dumps(
        core_manifest,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    sensitivity_lock_digest = (
        hashlib.sha256(
            canonical_payload
        ).hexdigest()
    )

    final_manifest = {
        "generated_utc": utc_now(),
        "lock_sha256":
            sensitivity_lock_digest,
        **core_manifest,
    }

    output_directory = (
        Path(config["paths"]["artifact_dir"])
        / "manifests"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        output_directory
        / "locked_conflict_sensitivity_configurations.json"
    )

    csv_path = (
        output_directory
        / "locked_conflict_sensitivity_configurations.csv"
    )

    temporary_path = json_path.with_suffix(
        ".json.tmp"
    )

    temporary_path.write_text(
        json.dumps(
            final_manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(
        json_path
    )

    pd.DataFrame(
        csv_rows
    ).to_csv(
        csv_path,
        index=False,
    )

    print(
        f"Sensitivity datasets: "
        f"{sensitivity_datasets}"
    )
    print(
        f"Locked configurations: "
        f"{len(locked_records)}"
    )
    print(
        f"Expected sensitivity runs: "
        f"{expected_runs}"
    )
    print("Additional retuning performed: False")
    print("Test metrics used for selection: False")
    print(
        f"Sensitivity lock SHA-256: "
        f"{sensitivity_lock_digest}"
    )
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())