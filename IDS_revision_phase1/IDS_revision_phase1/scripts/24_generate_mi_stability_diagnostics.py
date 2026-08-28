from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ids_revision.models.neural import variant_uses_mi
from ids_revision.utils.config import load_config


ANALYSIS_SPECS = {
    "primary": {
        "lock_filename": "locked_final_configurations.json",
        "audit_filename": "final_evaluation_integrity_summary.json",
        "seed_key": "final_seeds",
        "expected_passed_runs": 280,
        "result_subdirectory": "final_results",
    },
    "sensitivity": {
        "lock_filename":
            "locked_conflict_sensitivity_configurations.json",
        "audit_filename":
            "conflict_sensitivity_integrity_summary.json",
        "seed_key": "seeds",
        "expected_passed_runs": 140,
        "result_subdirectory":
            "conflict_sensitivity_results",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure cross-seed stability of training-only "
            "mutual-information feature selection."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )

    parser.add_argument(
        "--analysis",
        choices=["primary", "sensitivity", "both"],
        default="both",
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
            "Configuration-lock digest mismatch."
        )

    if bool(
        manifest.get(
            "test_metrics_used_for_selection",
            True,
        )
    ):
        raise RuntimeError(
            "Configuration lock indicates test-informed selection."
        )

    return actual_digest


def load_selected_features(
    config: dict[str, Any],
    record: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    effective_k = int(
        record["hyperparameters"]["effective_k"]
    )

    manifest_path = (
        Path(config["paths"]["artifact_dir"])
        / "feature_selection"
        / "mutual_information"
        / record["split_policy"]
        / record["dataset"]
        / record["task_mode"]
        / f"seed_{seed}"
        / "mi_manifest.json"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing MI manifest: {manifest_path}"
        )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if manifest.get("fit_scope") != "training_only":
        raise RuntimeError(
            f"MI was not fitted on training data only: "
            f"{manifest_path}"
        )

    total_features = int(
        manifest["number_of_features"]
    )

    matches = [
        selection
        for selection in manifest["selections"]
        if (
            int(selection["effective_k"])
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
            "Could not resolve exactly one canonical MI "
            f"selection for {record['dataset']}/"
            f"{record['task_mode']}/"
            f"{record['model_name']}/seed={seed}/"
            f"k={effective_k}."
        )

    selection = matches[0]

    selected_indices = [
        int(value)
        for value in selection[
            "selected_indices"
        ]
    ]

    selected_names = [
        str(value)
        for value in selection[
            "selected_feature_names"
        ]
    ]

    if len(selected_indices) != effective_k:
        raise RuntimeError(
            "Selected-index count does not match effective k."
        )

    if len(selected_names) != effective_k:
        raise RuntimeError(
            "Selected-feature count does not match effective k."
        )

    if len(set(selected_indices)) != effective_k:
        raise RuntimeError(
            "Duplicate selected feature indices detected."
        )

    if len(set(selected_names)) != effective_k:
        raise RuntimeError(
            "Duplicate selected feature names detected."
        )

    if any(
        index < 0 or index >= total_features
        for index in selected_indices
    ):
        raise RuntimeError(
            "Selected feature index lies outside the schema."
        )

    return {
        "manifest_path": manifest_path,
        "manifest_sha256":
            sha256_file(manifest_path),
        "total_features":
            total_features,
        "effective_k":
            effective_k,
        "selected_indices":
            selected_indices,
        "selected_names":
            selected_names,
        "random_state":
            int(manifest["random_state"]),
    }


def jaccard(
    first: set[str],
    second: set[str],
) -> float:
    union = first | second

    if not union:
        return 1.0

    return float(
        len(first & second)
        / len(union)
    )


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
        / specification["lock_filename"]
    )

    audit_path = (
        output_root
        / "audits"
        / specification["audit_filename"]
    )

    if not lock_path.exists():
        raise FileNotFoundError(
            f"Missing configuration lock: {lock_path}"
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
        audit.get("all_passed", False)
    ):
        raise RuntimeError(
            f"{analysis_name} integrity audit did not pass."
        )

    if int(
        audit.get("passed_runs", 0)
    ) != int(
        specification[
            "expected_passed_runs"
        ]
    ):
        raise RuntimeError(
            f"Unexpected verified run count for {analysis_name}."
        )

    seeds = [
        int(value)
        for value in lock_manifest[
            specification["seed_key"]
        ]
    ]

    mi_records = [
        record
        for record in lock_manifest[
            "configurations"
        ]
        if (
            record["model_family"] == "neural"
            and variant_uses_mi(
                record["model_name"]
            )
        )
    ]

    expected_group_count = (
        len(
            {
                (
                    record["dataset"],
                    record["task_mode"],
                    record["model_name"],
                )
                for record in mi_records
            }
        )
    )

    selection_rows: list[
        dict[str, Any]
    ] = []

    manifest_rows: list[
        dict[str, Any]
    ] = []

    selected_sets: dict[
        tuple[str, str, str, int],
        set[str],
    ] = {}

    for record in mi_records:
        for seed in seeds:
            selection = load_selected_features(
                config=config,
                record=record,
                seed=seed,
            )

            key = (
                record["dataset"],
                record["task_mode"],
                record["model_name"],
                seed,
            )

            selected_sets[key] = set(
                selection["selected_names"]
            )

            manifest_rows.append({
                "analysis":
                    analysis_name,
                "dataset":
                    record["dataset"],
                "task_mode":
                    record["task_mode"],
                "model_name":
                    record["model_name"],
                "seed":
                    seed,
                "split_policy":
                    record["split_policy"],
                "total_features":
                    selection[
                        "total_features"
                    ],
                "effective_k":
                    selection[
                        "effective_k"
                    ],
                "selection_fraction":
                    float(
                        selection[
                            "effective_k"
                        ]
                        / selection[
                            "total_features"
                        ]
                    ),
                "mi_random_state":
                    selection[
                        "random_state"
                    ],
                "mi_manifest_path":
                    str(
                        selection[
                            "manifest_path"
                        ]
                    ),
                "mi_manifest_sha256":
                    selection[
                        "manifest_sha256"
                    ],
            })

            for rank_position, (
                feature_index,
                feature_name,
            ) in enumerate(
                zip(
                    selection[
                        "selected_indices"
                    ],
                    selection[
                        "selected_names"
                    ],
                ),
                start=1,
            ):
                selection_rows.append({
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
                    "split_policy":
                        record["split_policy"],
                    "seed":
                        seed,
                    "total_features":
                        selection[
                            "total_features"
                        ],
                    "effective_k":
                        selection[
                            "effective_k"
                        ],
                    "selected_rank":
                        rank_position,
                    "feature_index":
                        feature_index,
                    "feature_name":
                        feature_name,
                })

    selections = pd.DataFrame(
        selection_rows
    )

    manifest_summary = pd.DataFrame(
        manifest_rows
    )

    group_columns = [
        "analysis",
        "dataset",
        "task_mode",
        "model_name",
        "split_policy",
        "total_features",
        "effective_k",
    ]

    frequency_rows: list[
        dict[str, Any]
    ] = []

    stability_rows: list[
        dict[str, Any]
    ] = []

    pairwise_rows: list[
        dict[str, Any]
    ] = []

    for group_key, group in selections.groupby(
        group_columns,
        sort=True,
    ):
        group_values = {
            column: value
            for column, value in zip(
                group_columns,
                group_key,
            )
        }

        dataset_name = str(
            group_values["dataset"]
        )

        task_mode = str(
            group_values["task_mode"]
        )

        model_name = str(
            group_values["model_name"]
        )

        effective_k = int(
            group_values["effective_k"]
        )

        seed_sets = {
            seed: selected_sets[
                (
                    dataset_name,
                    task_mode,
                    model_name,
                    seed,
                )
            ]
            for seed in seeds
        }

        for seed, feature_set in seed_sets.items():
            if len(feature_set) != effective_k:
                raise RuntimeError(
                    "Selected-set size does not match effective k."
                )

        feature_counts = (
            group.groupby(
                "feature_name"
            )["seed"]
            .nunique()
            .sort_values(
                ascending=False,
                kind="stable",
            )
        )

        for feature_name, count in (
            feature_counts.items()
        ):
            selected_seed_values = sorted(
                int(value)
                for value in group.loc[
                    group[
                        "feature_name"
                    ].eq(feature_name),
                    "seed",
                ].unique()
            )

            frequency_rows.append({
                **group_values,
                "feature_name":
                    feature_name,
                "selected_seed_count":
                    int(count),
                "selection_frequency":
                    float(
                        count / len(seeds)
                    ),
                "selected_seeds":
                    json.dumps(
                        selected_seed_values
                    ),
                "selected_in_all_seeds":
                    bool(
                        count == len(seeds)
                    ),
            })

        pairwise_values: list[
            float
        ] = []

        for first_seed, second_seed in (
            itertools.combinations(
                seeds,
                2,
            )
        ):
            first_set = seed_sets[
                first_seed
            ]

            second_set = seed_sets[
                second_seed
            ]

            intersection_size = len(
                first_set & second_set
            )

            union_size = len(
                first_set | second_set
            )

            jaccard_value = jaccard(
                first_set,
                second_set,
            )

            pairwise_values.append(
                jaccard_value
            )

            pairwise_rows.append({
                **group_values,
                "seed_a":
                    first_seed,
                "seed_b":
                    second_seed,
                "intersection_size":
                    intersection_size,
                "union_size":
                    union_size,
                "jaccard_similarity":
                    jaccard_value,
                "overlap_coefficient":
                    float(
                        intersection_size
                        / min(
                            len(first_set),
                            len(second_set),
                        )
                    ),
            })

        all_sets = list(
            seed_sets.values()
        )

        intersection_all = set.intersection(
            *all_sets
        )

        union_all = set.union(
            *all_sets
        )

        pairwise_array = np.asarray(
            pairwise_values,
            dtype=np.float64,
        )

        stability_rows.append({
            **group_values,
            "seed_count":
                len(seeds),
            "pairwise_comparison_count":
                len(pairwise_values),
            "pairwise_jaccard_mean":
                float(
                    pairwise_array.mean()
                ),
            "pairwise_jaccard_std":
                float(
                    pairwise_array.std(
                        ddof=1
                    )
                ),
            "pairwise_jaccard_minimum":
                float(
                    pairwise_array.min()
                ),
            "pairwise_jaccard_maximum":
                float(
                    pairwise_array.max()
                ),
            "intersection_all_seeds_size":
                len(intersection_all),
            "union_all_seeds_size":
                len(union_all),
            "intersection_fraction_of_k":
                float(
                    len(intersection_all)
                    / effective_k
                ),
            "features_selected_all_seeds":
                int(
                    (
                        feature_counts
                        == len(seeds)
                    ).sum()
                ),
            "features_selected_at_least_four_seeds":
                int(
                    (
                        feature_counts
                        >= 4
                    ).sum()
                ),
            "features_selected_once":
                int(
                    (
                        feature_counts
                        == 1
                    ).sum()
                ),
        })

    feature_frequency = pd.DataFrame(
        frequency_rows
    ).sort_values(
        [
            "dataset",
            "task_mode",
            "model_name",
            "selected_seed_count",
            "feature_name",
        ],
        ascending=[
            True,
            True,
            True,
            False,
            True,
        ],
        kind="stable",
    ).reset_index(drop=True)

    pairwise_stability = pd.DataFrame(
        pairwise_rows
    ).sort_values(
        [
            "dataset",
            "task_mode",
            "model_name",
            "seed_a",
            "seed_b",
        ],
        kind="stable",
    ).reset_index(drop=True)

    stability_summary = pd.DataFrame(
        stability_rows
    ).sort_values(
        [
            "dataset",
            "task_mode",
            "model_name",
        ],
        kind="stable",
    ).reset_index(drop=True)

    if len(stability_summary) != expected_group_count:
        raise RuntimeError(
            "Unexpected MI stability group count: "
            f"expected={expected_group_count}, "
            f"observed={len(stability_summary)}."
        )

    cross_variant_rows: list[
        dict[str, Any]
    ] = []

    for (
        dataset_name,
        task_mode,
        seed,
    ) in sorted({
        (
            record["dataset"],
            record["task_mode"],
            seed,
        )
        for record in mi_records
        for seed in seeds
    }):
        available_models = sorted({
            record["model_name"]
            for record in mi_records
            if (
                record["dataset"]
                == dataset_name
                and record["task_mode"]
                == task_mode
            )
        })

        if len(available_models) != 2:
            continue

        first_model, second_model = (
            available_models
        )

        first_set = selected_sets[
            (
                dataset_name,
                task_mode,
                first_model,
                seed,
            )
        ]

        second_set = selected_sets[
            (
                dataset_name,
                task_mode,
                second_model,
                seed,
            )
        ]

        intersection_size = len(
            first_set & second_set
        )

        cross_variant_rows.append({
            "analysis":
                analysis_name,
            "dataset":
                dataset_name,
            "task_mode":
                task_mode,
            "seed":
                seed,
            "model_a":
                first_model,
            "model_b":
                second_model,
            "model_a_k":
                len(first_set),
            "model_b_k":
                len(second_set),
            "intersection_size":
                intersection_size,
            "jaccard_similarity":
                jaccard(
                    first_set,
                    second_set,
                ),
            "smaller_set_containment":
                float(
                    intersection_size
                    / min(
                        len(first_set),
                        len(second_set),
                    )
                ),
        })

    cross_variant_overlap = pd.DataFrame(
        cross_variant_rows
    )

    result_directory = (
        output_root
        / specification[
            "result_subdirectory"
        ]
        / lock_digest[:16]
        / "mi_stability"
    )

    result_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    selections_path = (
        result_directory
        / "selected_features_by_seed.csv"
    )

    frequency_path = (
        result_directory
        / "feature_selection_frequency.csv"
    )

    pairwise_path = (
        result_directory
        / "pairwise_seed_jaccard.csv"
    )

    stability_path = (
        result_directory
        / "mi_stability_summary.csv"
    )

    cross_variant_path = (
        result_directory
        / "mi_variant_overlap_by_seed.csv"
    )

    manifest_summary_path = (
        result_directory
        / "mi_manifest_inventory.csv"
    )

    report_path = (
        result_directory
        / "mi_stability_manifest.json"
    )

    selections.to_csv(
        selections_path,
        index=False,
    )

    feature_frequency.to_csv(
        frequency_path,
        index=False,
    )

    pairwise_stability.to_csv(
        pairwise_path,
        index=False,
    )

    stability_summary.to_csv(
        stability_path,
        index=False,
    )

    cross_variant_overlap.to_csv(
        cross_variant_path,
        index=False,
    )

    manifest_summary.to_csv(
        manifest_summary_path,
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
        "mi_configuration_group_count":
            len(stability_summary),
        "seed_count":
            len(seeds),
        "seeds":
            seeds,
        "mi_fit_scope":
            "training_only",
        "new_model_training_performed":
            False,
        "new_model_selection_performed":
            False,
        "test_predictions_accessed":
            False,
        "test_inference_performed":
            False,
        "selected_features_path":
            str(selections_path),
        "feature_frequency_path":
            str(frequency_path),
        "pairwise_jaccard_path":
            str(pairwise_path),
        "stability_summary_path":
            str(stability_path),
        "cross_variant_overlap_path":
            str(cross_variant_path),
        "manifest_inventory_path":
            str(manifest_summary_path),
        "stability_summary_sha256":
            sha256_file(
                stability_path
            ),
        "all_checks_passed":
            True,
    }

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\n{analysis_name.upper()} MI stability:\n"
    )

    print(
        stability_summary[
            [
                "dataset",
                "task_mode",
                "model_name",
                "total_features",
                "effective_k",
                "pairwise_jaccard_mean",
                "pairwise_jaccard_minimum",
                "intersection_all_seeds_size",
                "union_all_seeds_size",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        f"\nMI stability groups: "
        f"{len(stability_summary)}"
    )

    print("MI fit scope: training_only")
    print("New training performed: False")
    print("Test predictions accessed: False")
    print(f"Saved: {selections_path}")
    print(f"Saved: {frequency_path}")
    print(f"Saved: {pairwise_path}")
    print(f"Saved: {stability_path}")
    print(f"Saved: {cross_variant_path}")
    print(f"Saved: {manifest_summary_path}")
    print(f"Saved: {report_path}")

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
        "\nMI stability analyses completed: "
        + ", ".join(completed)
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())