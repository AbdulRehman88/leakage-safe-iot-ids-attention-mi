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
from ids_revision.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate train-only preprocessing for every saved "
            "dataset/task/seed/split-policy registry."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )
    return parser.parse_args()


def class_counts(labels: np.ndarray) -> str:
    values, counts = np.unique(labels, return_counts=True)
    return " | ".join(
        f"{int(value)}:{int(count)}"
        for value, count in zip(values, counts)
    )


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    split_summary_path = (
        Path(config["paths"]["artifact_dir"])
        / "splits"
        / "split_registry_summary.csv"
    )

    if not split_summary_path.exists():
        raise FileNotFoundError(
            f"Missing split summary: {split_summary_path}"
        )

    split_summary = pd.read_csv(split_summary_path)

    required_columns = {
        "dataset",
        "task_mode",
        "seed",
        "policy",
        "effective_feature_count",
        "cross_split_feature_groups",
    }

    missing = required_columns - set(split_summary.columns)

    if missing:
        raise KeyError(
            f"Split summary is missing: {sorted(missing)}"
        )

    output_dir = (
        Path(config["paths"]["output_dir"])
        / "audits"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    result_rows: list[dict] = []

    for row in split_summary.itertuples(index=False):
        dataset_name = str(row.dataset)
        task_mode = str(row.task_mode)
        seed = int(row.seed)
        policy = str(row.policy)

        print(
            f"[validate] {dataset_name} | {task_mode} | "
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
                save_artifacts=True,
                fail_on_transformed_overlap=False,
            )

            elapsed = time.perf_counter() - start_time
            metadata = prepared.metadata

            expected_features = int(
                row.effective_feature_count
            )
            actual_features = int(
                prepared.X_train.shape[1]
            )

            if actual_features != expected_features:
                raise RuntimeError(
                    f"Feature-count mismatch: expected "
                    f"{expected_features}, received "
                    f"{actual_features}."
                )

            overlap = metadata[
                "transformed_exact_overlap"
            ]

            passed = (
                np.isfinite(prepared.X_train).all()
                and np.isfinite(
                    prepared.X_validation
                ).all()
                and np.isfinite(prepared.X_test).all()
            )

            result_rows.append({
                "dataset": dataset_name,
                "task_mode": task_mode,
                "seed": seed,
                "policy": policy,
                "status": "passed" if passed else "failed",
                "expected_feature_count":
                    expected_features,
                "actual_feature_count":
                    actual_features,
                "train_rows":
                    len(prepared.y_train),
                "validation_rows":
                    len(prepared.y_validation),
                "test_rows":
                    len(prepared.y_test),
                "train_class_counts":
                    class_counts(prepared.y_train),
                "validation_class_counts":
                    class_counts(
                        prepared.y_validation
                    ),
                "test_class_counts":
                    class_counts(prepared.y_test),
                "train_validation_overlap":
                    overlap[
                        "train_validation_shared_unique_rows"
                    ],
                "train_test_overlap":
                    overlap[
                        "train_test_shared_unique_rows"
                    ],
                "validation_test_overlap":
                    overlap[
                        "validation_test_shared_unique_rows"
                    ],
                "train_row_ids_sha256":
                    metadata[
                        "train_row_ids_sha256"
                    ],
                "validation_row_ids_sha256":
                    metadata[
                        "validation_row_ids_sha256"
                    ],
                "test_row_ids_sha256":
                    metadata[
                        "test_row_ids_sha256"
                    ],
                "runtime_seconds": elapsed,
                "error": "",
            })

        except Exception as error:
            elapsed = time.perf_counter() - start_time

            result_rows.append({
                "dataset": dataset_name,
                "task_mode": task_mode,
                "seed": seed,
                "policy": policy,
                "status": "failed",
                "expected_feature_count":
                    int(row.effective_feature_count),
                "actual_feature_count": np.nan,
                "train_rows": np.nan,
                "validation_rows": np.nan,
                "test_rows": np.nan,
                "train_class_counts": "",
                "validation_class_counts": "",
                "test_class_counts": "",
                "train_validation_overlap": np.nan,
                "train_test_overlap": np.nan,
                "validation_test_overlap": np.nan,
                "train_row_ids_sha256": "",
                "validation_row_ids_sha256": "",
                "test_row_ids_sha256": "",
                "runtime_seconds": elapsed,
                "error": repr(error),
            })

            print(f"[failed] {error}")

        finally:
            gc.collect()

    results = pd.DataFrame(result_rows)

    csv_path = (
        output_dir
        / "preprocessing_validation_summary.csv"
    )

    json_path = (
        output_dir
        / "preprocessing_validation_summary.json"
    )

    results.to_csv(csv_path, index=False)

    report = {
        "generated_utc":
            datetime.now(timezone.utc).isoformat(),
        "total_registries": len(results),
        "passed": int(
            results["status"].eq("passed").sum()
        ),
        "failed": int(
            results["status"].eq("failed").sum()
        ),
        "all_passed": bool(
            results["status"].eq("passed").all()
        ),
        "results": results.to_dict(
            orient="records"
        ),
    }

    json_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")
    print(
        f"Passed: {report['passed']}/"
        f"{report['total_registries']}"
    )

    if not report["all_passed"]:
        raise RuntimeError(
            "One or more preprocessing validations failed. "
            "Inspect the saved summary."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())