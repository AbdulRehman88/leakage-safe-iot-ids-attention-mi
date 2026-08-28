from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ids_revision.data.preprocessing import _identify_train_only_columns
from ids_revision.data.registry import (
    get_model_feature_columns,
    load_clean_dataset,
)
from ids_revision.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit train-only feature-schema decisions across all splits."
    )
    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    artifact_dir = Path(config["paths"]["artifact_dir"])
    output_dir = Path(config["paths"]["output_dir"]) / "audits"
    output_dir.mkdir(parents=True, exist_ok=True)

    policy = "group_contained_identical_features"
    detail_rows: list[dict] = []
    summary_rows: list[dict] = []

    for dataset_name in config["datasets"]:
        frame, spec, _ = load_clean_dataset(
            config=config,
            dataset_name=dataset_name,
        )

        candidate_columns = get_model_feature_columns(
            frame=frame,
            spec=spec,
        )

        dataset_removed_sets: list[set[str]] = []
        dataset_kept_sets: list[set[str]] = []

        for task_mode in config["tasks"]:
            for seed in config["project"]["seeds"]:
                registry_path = (
                    artifact_dir
                    / "splits"
                    / policy
                    / dataset_name
                    / task_mode
                    / f"split_seed_{seed}.csv"
                )

                if not registry_path.exists():
                    raise FileNotFoundError(
                        f"Missing split registry: {registry_path}"
                    )

                registry = pd.read_csv(
                    registry_path,
                    usecols=["clean_row_id", "split"],
                )

                train_row_ids = (
                    registry.loc[
                        registry["split"].eq("train"),
                        "clean_row_id",
                    ]
                    .astype(int)
                    .to_numpy()
                )

                X_train = frame.iloc[
                    train_row_ids
                ][candidate_columns].copy()

                (
                    numeric_columns,
                    categorical_columns,
                    removed_columns,
                ) = _identify_train_only_columns(
                    X_train=X_train,
                    config=config,
                )

                kept_columns = numeric_columns + categorical_columns
                removed_set = set(removed_columns)
                kept_set = set(kept_columns)

                dataset_removed_sets.append(removed_set)
                dataset_kept_sets.append(kept_set)

                detail_rows.append({
                    "dataset": dataset_name,
                    "task_mode": task_mode,
                    "seed": int(seed),
                    "training_rows": len(X_train),
                    "candidate_feature_count": len(candidate_columns),
                    "numeric_feature_count": len(numeric_columns),
                    "categorical_feature_count": len(categorical_columns),
                    "removed_feature_count": len(removed_columns),
                    "final_feature_count": len(kept_columns),
                    "removed_columns": " | ".join(sorted(removed_columns)),
                    "kept_columns": " | ".join(kept_columns),
                })

                print(
                    f"[audit] {dataset_name} | {task_mode} | seed={seed} | "
                    f"removed={sorted(removed_columns)} | "
                    f"final={len(kept_columns)}"
                )

        removed_union = set().union(*dataset_removed_sets)
        removed_intersection = set.intersection(*dataset_removed_sets)
        kept_intersection = set.intersection(*dataset_kept_sets)

        stable_removed_schema = all(
            removed == dataset_removed_sets[0]
            for removed in dataset_removed_sets
        )

        stable_kept_schema = all(
            kept == dataset_kept_sets[0]
            for kept in dataset_kept_sets
        )

        summary_rows.append({
            "dataset": dataset_name,
            "candidate_feature_count": len(candidate_columns),
            "stable_removed_schema": stable_removed_schema,
            "stable_kept_schema": stable_kept_schema,
            "removed_in_every_split":
                " | ".join(sorted(removed_intersection)),
            "removed_in_any_split":
                " | ".join(sorted(removed_union)),
            "stable_final_feature_count":
                len(kept_intersection)
                if stable_kept_schema
                else None,
        })

    details = pd.DataFrame(detail_rows)
    summary = pd.DataFrame(summary_rows)

    details_path = (
        output_dir
        / "train_only_feature_schema_details.csv"
    )

    summary_path = (
        output_dir
        / "train_only_feature_schema_summary.csv"
    )

    json_path = (
        output_dir
        / "train_only_feature_schema_summary.json"
    )

    details.to_csv(details_path, index=False)
    summary.to_csv(summary_path, index=False)

    json_path.write_text(
        json.dumps(
            summary.to_dict(orient="records"),
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nFeature-schema summary:")
    print(summary.to_string(index=False))
    print(f"\nSaved: {details_path}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())