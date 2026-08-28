from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ids_revision.data.preprocessing import prepare_dataset
from ids_revision.features.mutual_information import (
    canonicalize_k_grid,
    fit_mutual_information_ranking,
    save_mutual_information_ranking,
    unique_effective_k_values,
)
from ids_revision.utils.config import load_config
from ids_revision.utils.seeding import make_seed_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit and save deterministic train-only mutual-"
            "information rankings for every split registry."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )

    return parser.parse_args()


def validate_ranking(
    scores: np.ndarray,
    ranking: np.ndarray,
    number_of_features: int,
) -> None:
    if scores.shape != (number_of_features,):
        raise RuntimeError(
            "Unexpected MI score-vector shape."
        )

    if ranking.shape != (number_of_features,):
        raise RuntimeError(
            "Unexpected MI ranking-vector shape."
        )

    if not np.isfinite(scores).all():
        raise RuntimeError(
            "Non-finite MI scores detected."
        )

    expected_indices = np.arange(
        number_of_features,
        dtype=np.int64,
    )

    if not np.array_equal(
        np.sort(ranking),
        expected_indices,
    ):
        raise RuntimeError(
            "MI ranking is not a complete feature permutation."
        )

    ranked_scores = scores[ranking]

    if np.any(
        ranked_scores[:-1]
        < ranked_scores[1:]
    ):
        raise RuntimeError(
            "MI ranking is not ordered by descending score."
        )


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    feature_selection_config = config[
        "feature_selection"
    ]

    if (
        feature_selection_config["method"]
        != "mutual_information"
    ):
        raise ValueError(
            "Configured feature-selection method is not "
            "mutual_information."
        )

    if (
        feature_selection_config["fit_scope"]
        != "training_only"
    ):
        raise ValueError(
            "MI fitting must be restricted to training data."
        )

    requested_k_values = [
        int(value)
        for value in feature_selection_config[
            "requested_k_values"
        ]
    ]

    n_neighbors = int(
        feature_selection_config["n_neighbors"]
    )

    split_summary_path = (
        Path(config["paths"]["artifact_dir"])
        / "splits"
        / "split_registry_summary.csv"
    )

    if not split_summary_path.exists():
        raise FileNotFoundError(
            f"Missing split summary: {split_summary_path}"
        )

    split_summary = pd.read_csv(
        split_summary_path
    )

    required_columns = {
        "dataset",
        "task_mode",
        "seed",
        "policy",
        "effective_feature_count",
    }

    missing_columns = (
        required_columns
        - set(split_summary.columns)
    )

    if missing_columns:
        raise KeyError(
            "Split summary is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    output_root = (
        Path(config["paths"]["artifact_dir"])
        / "feature_selection"
        / "mutual_information"
    )

    audit_directory = (
        Path(config["paths"]["output_dir"])
        / "audits"
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    audit_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_rows: list[dict] = []

    for row in split_summary.itertuples(
        index=False
    ):
        dataset_name = str(row.dataset)
        task_mode = str(row.task_mode)
        seed = int(row.seed)
        policy = str(row.policy)

        print(
            f"[MI] {dataset_name} | {task_mode} | "
            f"seed={seed} | {policy}"
        )

        start_time = time.perf_counter()

        try:
            prepared = prepare_dataset(
                config=config,
                dataset_name=dataset_name,
                task_mode=task_mode,
                seed=seed,
                policy=policy,
                save_artifacts=False,
                # Two Edge registries contain one transformed
                # collision, already retained as a diagnostic.
                fail_on_transformed_overlap=False,
            )

            expected_feature_count = int(
                row.effective_feature_count
            )

            actual_feature_count = int(
                prepared.X_train.shape[1]
            )

            if (
                actual_feature_count
                != expected_feature_count
            ):
                raise RuntimeError(
                    "Prepared feature count does not match "
                    "the split-registry feature count: "
                    f"{actual_feature_count} != "
                    f"{expected_feature_count}"
                )

            seed_bundle = make_seed_bundle(
                base_seed=seed,
                dataset_name=dataset_name,
                task_mode=task_mode,
                split_policy=policy,
            )

            categorical_features = config[
                "datasets"
            ][dataset_name]["feature_schema"][
                "categorical_columns"
            ]

            ranking = (
                fit_mutual_information_ranking(
                    X_train=prepared.X_train,
                    y_train=prepared.y_train,
                    feature_names=
                        prepared.feature_names,
                    categorical_feature_names=
                        categorical_features,
                    random_state=
                        seed_bundle.mi_seed,
                    n_neighbors=n_neighbors,
                )
            )

            validate_ranking(
                scores=ranking.scores,
                ranking=ranking.ranking,
                number_of_features=
                    actual_feature_count,
            )

            k_grid = canonicalize_k_grid(
                requested_k_values=
                    requested_k_values,
                number_of_features=
                    actual_feature_count,
            )

            effective_k_values = (
                unique_effective_k_values(
                    requested_k_values=
                        requested_k_values,
                    number_of_features=
                        actual_feature_count,
                )
            )

            artifact_directory = (
                output_root
                / policy
                / dataset_name
                / task_mode
                / f"seed_{seed}"
            )

            context = {
                "dataset": dataset_name,
                "task_mode": task_mode,
                "seed": seed,
                "split_policy": policy,
                "split_seed":
                    seed_bundle.split_seed,
                "mi_seed":
                    seed_bundle.mi_seed,
                "training_rows":
                    len(prepared.y_train),
                "validation_rows":
                    len(prepared.y_validation),
                "test_rows":
                    len(prepared.y_test),
                "train_row_ids_sha256":
                    prepared.metadata[
                        "train_row_ids_sha256"
                    ],
                "validation_row_ids_sha256":
                    prepared.metadata[
                        "validation_row_ids_sha256"
                    ],
                "test_row_ids_sha256":
                    prepared.metadata[
                        "test_row_ids_sha256"
                    ],
                "preprocessor_fit_scope":
                    prepared.metadata[
                        "fit_scope"
                    ],
                "mi_fit_scope":
                    "training_only",
                "validation_used_for_mi": False,
                "test_used_for_mi": False,
            }

            score_path, manifest_path = (
                save_mutual_information_ranking(
                    ranking=ranking,
                    output_directory=
                        artifact_directory,
                    requested_k_values=
                        requested_k_values,
                    context=context,
                )
            )

            top_indices = ranking.ranking[
                :min(10, actual_feature_count)
            ]

            top_feature_names = [
                ranking.feature_names[index]
                for index in top_indices
            ]

            top_feature_scores = [
                float(ranking.scores[index])
                for index in top_indices
            ]

            elapsed = (
                time.perf_counter()
                - start_time
            )

            summary_rows.append({
                "dataset": dataset_name,
                "task_mode": task_mode,
                "seed": seed,
                "policy": policy,
                "status": "passed",
                "training_rows":
                    ranking.training_rows,
                "feature_count":
                    ranking.number_of_features,
                "categorical_feature_count":
                    int(ranking.discrete_mask.sum()),
                "continuous_feature_count":
                    int(
                        (
                            ~ranking.discrete_mask
                        ).sum()
                    ),
                "mi_seed":
                    ranking.random_state,
                "n_neighbors":
                    ranking.n_neighbors,
                "requested_k_values":
                    json.dumps(
                        requested_k_values
                    ),
                "effective_k_values":
                    json.dumps(
                        effective_k_values
                    ),
                "k_grid":
                    json.dumps(k_grid),
                "top_feature":
                    top_feature_names[0],
                "top_feature_score":
                    top_feature_scores[0],
                "top_10_features":
                    json.dumps(
                        top_feature_names
                    ),
                "top_10_scores":
                    json.dumps(
                        top_feature_scores
                    ),
                "feature_order_sha256":
                    ranking.feature_order_sha256,
                "score_path":
                    str(score_path),
                "manifest_path":
                    str(manifest_path),
                "runtime_seconds":
                    elapsed,
                "error": "",
            })

            print(
                f"     features="
                f"{ranking.number_of_features} | "
                f"effective_k={effective_k_values} | "
                f"top={top_feature_names[0]}"
            )

        except Exception as error:
            elapsed = (
                time.perf_counter()
                - start_time
            )

            summary_rows.append({
                "dataset": dataset_name,
                "task_mode": task_mode,
                "seed": seed,
                "policy": policy,
                "status": "failed",
                "training_rows": np.nan,
                "feature_count":
                    int(row.effective_feature_count),
                "categorical_feature_count":
                    np.nan,
                "continuous_feature_count":
                    np.nan,
                "mi_seed": np.nan,
                "n_neighbors": n_neighbors,
                "requested_k_values":
                    json.dumps(
                        requested_k_values
                    ),
                "effective_k_values": "",
                "k_grid": "",
                "top_feature": "",
                "top_feature_score":
                    np.nan,
                "top_10_features": "",
                "top_10_scores": "",
                "feature_order_sha256": "",
                "score_path": "",
                "manifest_path": "",
                "runtime_seconds":
                    elapsed,
                "error": repr(error),
            })

            print(f"[failed] {error}")

        finally:
            gc.collect()

    summary = pd.DataFrame(
        summary_rows
    )

    csv_path = (
        audit_directory
        / "mi_ranking_summary.csv"
    )

    json_path = (
        audit_directory
        / "mi_ranking_summary.json"
    )

    summary.to_csv(
        csv_path,
        index=False,
    )

    report = {
        "generated_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),
        "method":
            "mutual_info_classif",
        "fit_scope":
            "training_only",
        "total_rankings":
            len(summary),
        "passed":
            int(
                summary["status"]
                .eq("passed")
                .sum()
            ),
        "failed":
            int(
                summary["status"]
                .eq("failed")
                .sum()
            ),
        "all_passed":
            bool(
                summary["status"]
                .eq("passed")
                .all()
            ),
        "requested_k_values":
            requested_k_values,
        "results":
            summary.to_dict(
                orient="records"
            ),
    }

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")
    print(
        f"Passed: {report['passed']}/"
        f"{report['total_rankings']}"
    )

    if not report["all_passed"]:
        raise RuntimeError(
            "One or more MI rankings failed. "
            "Inspect the saved audit summary."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())