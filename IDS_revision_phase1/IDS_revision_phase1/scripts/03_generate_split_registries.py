from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ids_revision.data.splits import save_split_registry
from ids_revision.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    split_config = config["splitting"]

    fractions = (
        float(split_config["train_fraction"]),
        float(split_config["validation_fraction"]),
        float(split_config["test_fraction"]),
    )

    if fractions != (0.70, 0.10, 0.20):
        raise ValueError(
            "This registry generator requires 0.70/0.10/0.20."
        )

    sensitivity_datasets = set(
        split_config.get(
            "conflict_sensitivity_datasets",
            [],
        )
    )

    unknown = sensitivity_datasets - set(
        config["datasets"]
    )

    if unknown:
        raise KeyError(
            f"Unknown sensitivity datasets: {sorted(unknown)}"
        )

    summary_rows = []

    for dataset_name in config["datasets"]:
        for task_mode in config["tasks"]:
            for seed in config["project"]["seeds"]:

                policies = [False]

                if dataset_name in sensitivity_datasets:
                    policies.append(True)

                for exclude_conflicts in policies:
                    registry_path, metadata_path = (
                        save_split_registry(
                            config=config,
                            dataset_name=dataset_name,
                            task_mode=task_mode,
                            seed=int(seed),
                            exclude_conflicting_groups=
                                exclude_conflicts,
                        )
                    )

                    metadata = json.loads(
                        metadata_path.read_text(
                            encoding="utf-8"
                        )
                    )

                    summary_rows.append({
                        "dataset": dataset_name,
                        "task_mode": task_mode,
                        "seed": int(seed),
                        "policy": metadata["policy"],
                        "rows_retained":
                            metadata["rows_retained"],
                        "rows_excluded":
                            metadata["rows_excluded"],
                        "train_rows":
                            metadata["split_rows"]["train"],
                        "validation_rows":
                            metadata["split_rows"]["validation"],
                        "test_rows":
                            metadata["split_rows"]["test"],
                        "train_fraction":
                            metadata["split_fractions"]["train"],
                        "validation_fraction":
                            metadata["split_fractions"][
                                "validation"
                            ],
                        "test_fraction":
                            metadata["split_fractions"]["test"],
                        "effective_feature_count":
                            metadata[
                                "effective_feature_count"
                            ],
                        "unique_feature_groups":
                            metadata[
                                "unique_feature_groups"
                            ],
                        "conflicting_groups_retained":
                            metadata[
                                "conflicting_groups_retained"
                            ],
                        "conflicting_groups_excluded":
                            metadata[
                                "conflicting_groups_excluded"
                            ],
                        "cross_split_feature_groups":
                            metadata[
                                "cross_split_feature_groups"
                            ],
                        "registry_path":
                            str(registry_path),
                        "metadata_path":
                            str(metadata_path),
                    })

                    print(
                        f"[done] {dataset_name} | "
                        f"{task_mode} | seed={seed} | "
                        f"{metadata['policy']}"
                    )

    summary = pd.DataFrame(summary_rows)

    output_path = (
        Path(config["paths"]["artifact_dir"])
        / "splits"
        / "split_registry_summary.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        output_path,
        index=False,
    )

    if not (
        summary["cross_split_feature_groups"] == 0
    ).all():
        raise RuntimeError(
            "A split registry contains cross-split groups."
        )

    print(f"\nSaved: {output_path}")
    print(f"Generated registries: {len(summary)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())