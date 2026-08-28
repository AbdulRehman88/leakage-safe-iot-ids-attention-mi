from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ids_revision.models.classical import (
    canonical_baseline_name,
)
from ids_revision.models.neural import (
    canonical_variant_name,
    variant_uses_mi,
)
from ids_revision.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze all validation-selected neural and classical "
            "configurations before final test evaluation."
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


def relative_path(
    path: str | Path,
    project_root: Path,
) -> str:
    resolved = Path(path).resolve()

    try:
        return str(
            resolved.relative_to(project_root)
        ).replace("\\", "/")
    except ValueError:
        return str(resolved).replace("\\", "/")


def robust_false(value: Any) -> bool:
    normalized = str(value).strip().lower()

    if normalized in {"false", "0", "no"}:
        return True

    if normalized in {"true", "1", "yes"}:
        return False

    if isinstance(value, bool):
        return value is False

    raise ValueError(
        f"Unrecognized Boolean value: {value}"
    )


def optional_integer(value: Any) -> int | None:
    if pd.isna(value):
        return None

    return int(value)


def verify_selection_manifest(
    path: Path,
    expected_count: int,
) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing selection manifest: {path}"
        )

    manifest = json.loads(
        path.read_text(encoding="utf-8")
    )

    if int(
        manifest.get(
            "selected_configuration_count",
            -1,
        )
    ) != expected_count:
        raise RuntimeError(
            f"Unexpected selection count in {path}"
        )

    if bool(
        manifest.get(
            "test_metrics_computed",
            True,
        )
    ):
        raise RuntimeError(
            f"Test metrics are present in {path}"
        )

    return manifest


def verify_candidate_manifest(
    path: Path,
    candidate_id: str,
) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing candidate manifest: {path}"
        )

    manifest = json.loads(
        path.read_text(encoding="utf-8")
    )

    if manifest.get("status") != "completed":
        raise RuntimeError(
            f"Candidate is incomplete: {candidate_id}"
        )

    manifest_candidate_id = (
        manifest.get("candidate", {})
        .get("candidate_id")
    )

    if manifest_candidate_id != candidate_id:
        raise RuntimeError(
            f"Candidate identifier mismatch: {candidate_id}"
        )

    if bool(
        manifest.get(
            "test_metrics_computed",
            True,
        )
    ):
        raise RuntimeError(
            f"Candidate contains test metrics: {candidate_id}"
        )

    return manifest


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    project_root = Path(
        config["_meta"]["project_root"]
    ).resolve()

    policy = str(
        config["selection"]["primary_policy"]
    )

    development_seed = int(
        config["selection"]["development_seed"]
    )

    expected_neural_variants = [
        canonical_variant_name(value)
        for value in config["models"][
            "neural_variants"
        ]
    ]

    expected_classical_models = [
        canonical_baseline_name(value)
        for value in config["models"][
            "classical_baselines"
        ]
    ]

    locked_records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    source_files: list[dict[str, str]] = []

    for dataset_name in config["datasets"]:
        for task_mode in config["tasks"]:
            neural_directory = (
                Path(config["paths"]["output_dir"])
                / "selection"
                / "neural"
                / policy
                / dataset_name
                / task_mode
                / f"development_seed_{development_seed}"
            )

            neural_csv = (
                neural_directory
                / "selected_configurations.csv"
            )

            neural_manifest_path = (
                neural_directory
                / "selection_manifest.json"
            )

            verify_selection_manifest(
                path=neural_manifest_path,
                expected_count=5,
            )

            if not neural_csv.exists():
                raise FileNotFoundError(
                    f"Missing neural selection: {neural_csv}"
                )

            neural = pd.read_csv(neural_csv)

            if len(neural) != 5:
                raise RuntimeError(
                    f"{dataset_name}/{task_mode}: "
                    "expected five neural selections."
                )

            neural[
                "canonical_variant"
            ] = neural[
                "canonical_variant"
            ].map(canonical_variant_name)

            if set(
                neural["canonical_variant"]
            ) != set(expected_neural_variants):
                raise RuntimeError(
                    f"{dataset_name}/{task_mode}: "
                    "neural variant mismatch."
                )

            source_files.extend([
                {
                    "path": relative_path(
                        neural_csv,
                        project_root,
                    ),
                    "sha256": sha256_file(
                        neural_csv
                    ),
                },
                {
                    "path": relative_path(
                        neural_manifest_path,
                        project_root,
                    ),
                    "sha256": sha256_file(
                        neural_manifest_path
                    ),
                },
            ])

            for row in neural.to_dict(
                orient="records"
            ):
                candidate_id = str(
                    row["candidate_id"]
                )

                candidate_manifest_path = Path(
                    str(
                        row[
                            "candidate_manifest_path"
                        ]
                    )
                )

                checkpoint_path = Path(
                    str(row["checkpoint_path"])
                )

                verify_candidate_manifest(
                    path=candidate_manifest_path,
                    candidate_id=candidate_id,
                )

                if not checkpoint_path.exists():
                    raise FileNotFoundError(
                        f"Missing checkpoint: {checkpoint_path}"
                    )

                variant = canonical_variant_name(
                    row["canonical_variant"]
                )

                requested_k = optional_integer(
                    row["requested_k"]
                )

                effective_k = optional_integer(
                    row["effective_k"]
                )

                if variant_uses_mi(variant):
                    if (
                        requested_k is None
                        or effective_k is None
                    ):
                        raise RuntimeError(
                            f"{candidate_id}: MI configuration "
                            "is missing k."
                        )
                elif (
                    requested_k is not None
                    or effective_k is not None
                ):
                    raise RuntimeError(
                        f"{candidate_id}: non-MI model "
                        "unexpectedly contains k."
                    )

                record = {
                    "dataset": dataset_name,
                    "task_mode": task_mode,
                    "split_policy": policy,
                    "model_family": "neural",
                    "model_name": variant,
                    "candidate_id": candidate_id,
                    "hyperparameters": {
                        "hidden_dim": int(
                            row["hidden_dim"]
                        ),
                        "dropout": float(
                            config["models"][
                                "dropout"
                            ]
                        ),
                        "channel_reduction": int(
                            config["models"][
                                "channel_reduction"
                            ]
                        ),
                        "requested_k": requested_k,
                        "effective_k": effective_k,
                    },
                    "development_validation": {
                        "macro_f1": float(
                            row[
                                "validation_macro_f1"
                            ]
                        ),
                        "balanced_accuracy": float(
                            row[
                                "validation_balanced_accuracy"
                            ]
                        ),
                        "validation_loss": float(
                            row["validation_loss"]
                        ),
                    },
                    "development_artifacts": {
                        "candidate_manifest":
                            relative_path(
                                candidate_manifest_path,
                                project_root,
                            ),
                        "checkpoint":
                            relative_path(
                                checkpoint_path,
                                project_root,
                            ),
                    },
                }

                locked_records.append(record)

                csv_rows.append({
                    "dataset": dataset_name,
                    "task_mode": task_mode,
                    "model_family": "neural",
                    "model_name": variant,
                    "candidate_id": candidate_id,
                    "hidden_dim": int(
                        row["hidden_dim"]
                    ),
                    "requested_k": requested_k,
                    "effective_k": effective_k,
                    "parameters_json": "",
                    "development_validation_macro_f1":
                        float(
                            row[
                                "validation_macro_f1"
                            ]
                        ),
                    "development_validation_balanced_accuracy":
                        float(
                            row[
                                "validation_balanced_accuracy"
                            ]
                        ),
                })

            classical_directory = (
                Path(config["paths"]["output_dir"])
                / "selection"
                / "classical"
                / policy
                / dataset_name
                / task_mode
                / f"development_seed_{development_seed}"
            )

            classical_csv = (
                classical_directory
                / "selected_configurations.csv"
            )

            classical_manifest_path = (
                classical_directory
                / "selection_manifest.json"
            )

            verify_selection_manifest(
                path=classical_manifest_path,
                expected_count=2,
            )

            if not classical_csv.exists():
                raise FileNotFoundError(
                    f"Missing classical selection: "
                    f"{classical_csv}"
                )

            classical = pd.read_csv(
                classical_csv
            )

            if len(classical) != 2:
                raise RuntimeError(
                    f"{dataset_name}/{task_mode}: "
                    "expected two classical selections."
                )

            classical[
                "canonical_model_name"
            ] = classical[
                "canonical_model_name"
            ].map(canonical_baseline_name)

            if set(
                classical[
                    "canonical_model_name"
                ]
            ) != set(expected_classical_models):
                raise RuntimeError(
                    f"{dataset_name}/{task_mode}: "
                    "classical model mismatch."
                )

            source_files.extend([
                {
                    "path": relative_path(
                        classical_csv,
                        project_root,
                    ),
                    "sha256": sha256_file(
                        classical_csv
                    ),
                },
                {
                    "path": relative_path(
                        classical_manifest_path,
                        project_root,
                    ),
                    "sha256": sha256_file(
                        classical_manifest_path
                    ),
                },
            ])

            for row in classical.to_dict(
                orient="records"
            ):
                candidate_id = str(
                    row["candidate_id"]
                )

                candidate_manifest_path = Path(
                    str(
                        row[
                            "candidate_manifest_path"
                        ]
                    )
                )

                model_path = Path(
                    str(row["model_path"])
                )

                verify_candidate_manifest(
                    path=candidate_manifest_path,
                    candidate_id=candidate_id,
                )

                if not model_path.exists():
                    raise FileNotFoundError(
                        f"Missing model artifact: {model_path}"
                    )

                model_name = canonical_baseline_name(
                    row["canonical_model_name"]
                )

                parameters = json.loads(
                    str(row["parameters_json"])
                )

                record = {
                    "dataset": dataset_name,
                    "task_mode": task_mode,
                    "split_policy": policy,
                    "model_family": "classical",
                    "model_name": model_name,
                    "candidate_id": candidate_id,
                    "hyperparameters": parameters,
                    "development_validation": {
                        "macro_f1": float(
                            row[
                                "validation_macro_f1"
                            ]
                        ),
                        "balanced_accuracy": float(
                            row[
                                "validation_balanced_accuracy"
                            ]
                        ),
                    },
                    "development_artifacts": {
                        "candidate_manifest":
                            relative_path(
                                candidate_manifest_path,
                                project_root,
                            ),
                        "model":
                            relative_path(
                                model_path,
                                project_root,
                            ),
                    },
                }

                locked_records.append(record)

                csv_rows.append({
                    "dataset": dataset_name,
                    "task_mode": task_mode,
                    "model_family": "classical",
                    "model_name": model_name,
                    "candidate_id": candidate_id,
                    "hidden_dim": None,
                    "requested_k": None,
                    "effective_k": None,
                    "parameters_json":
                        json.dumps(
                            parameters,
                            sort_keys=True,
                        ),
                    "development_validation_macro_f1":
                        float(
                            row[
                                "validation_macro_f1"
                            ]
                        ),
                    "development_validation_balanced_accuracy":
                        float(
                            row[
                                "validation_balanced_accuracy"
                            ]
                        ),
                })

    expected_total = (
        len(config["datasets"])
        * len(config["tasks"])
        * (
            len(expected_neural_variants)
            + len(expected_classical_models)
        )
    )

    if len(locked_records) != expected_total:
        raise RuntimeError(
            f"Expected {expected_total} locked configurations, "
            f"received {len(locked_records)}."
        )

    core_manifest = {
        "schema_version": 1,
        "purpose": (
            "Immutable validation-selected configurations "
            "for final five-seed evaluation"
        ),
        "development_seed": development_seed,
        "split_policy": policy,
        "selection_metric":
            "validation_macro_f1",
        "test_metrics_used_for_selection": False,
        "final_seeds": [
            int(value)
            for value in config["project"]["seeds"]
        ],
        "neural_training_protocol":
            config["training"],
        "configuration_count":
            len(locked_records),
        "source_files": sorted(
            source_files,
            key=lambda item: item["path"],
        ),
        "configurations": locked_records,
    }

    canonical_payload = json.dumps(
        core_manifest,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    lock_sha256 = hashlib.sha256(
        canonical_payload
    ).hexdigest()

    final_manifest = {
        "generated_utc": utc_now(),
        "lock_sha256": lock_sha256,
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
        / "locked_final_configurations.json"
    )

    csv_path = (
        output_directory
        / "locked_final_configurations.csv"
    )

    temporary_json = json_path.with_suffix(
        ".json.tmp"
    )

    temporary_json.write_text(
        json.dumps(
            final_manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary_json.replace(json_path)

    pd.DataFrame(csv_rows).to_csv(
        csv_path,
        index=False,
    )

    print(f"Locked configurations: {len(locked_records)}")
    print(f"Expected configurations: {expected_total}")
    print(f"Test metrics used for selection: False")
    print(f"Lock SHA-256: {lock_sha256}")
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())