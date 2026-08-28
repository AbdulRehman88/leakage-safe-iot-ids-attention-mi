from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from ids_revision.data.registry import (
    get_model_feature_columns,
    load_clean_dataset,
)
from ids_revision.data.schema import infer_training_feature_schema
from ids_revision.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )
    parser.add_argument(
        "--example-config",
        default="configs/config.example.yaml",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(
        path.read_text(encoding="utf-8-sig")
    )


def save_yaml(path: Path, content: dict) -> None:
    path.write_text(
        yaml.safe_dump(content, sort_keys=False),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    project_root = Path(config["_meta"]["project_root"])
    local_path = project_root / args.config
    example_path = project_root / args.example_config

    local_yaml = load_yaml(local_path)
    example_yaml = load_yaml(example_path)

    manifest_rows = []

    for dataset_name in config["datasets"]:
        frame, spec, audit = load_clean_dataset(
            config=config,
            dataset_name=dataset_name,
        )

        candidate_columns = get_model_feature_columns(
            frame=frame,
            spec=spec,
        )

        schema = infer_training_feature_schema(
            X_train=frame[candidate_columns],
            dataset_config=config["datasets"][dataset_name],
            preprocessing_config=config["preprocessing"],
        )

        locked_schema = dict(
            local_yaml["datasets"][dataset_name].get(
                "feature_schema",
                {},
            )
        )

        locked_schema.update({
            "drop_columns": schema.dropped_columns,
            "numeric_columns": schema.numeric_columns,
            "categorical_columns": schema.categorical_columns,
            "final_columns": schema.final_columns,
            "expected_final_feature_count": len(
                schema.final_columns
            ),
            "schema_status": "locked",
            "schema_derivation":
                "deterministic_label_independent_audit",
        })

        local_yaml["datasets"][dataset_name][
            "feature_schema"
        ] = locked_schema

        example_yaml["datasets"][dataset_name][
            "feature_schema"
        ] = locked_schema

        manifest_rows.append({
            "dataset": dataset_name,
            "dataset_sha256":
                config["datasets"][dataset_name]["sha256"],
            "input_rows": audit["input_rows"],
            "post_clean_rows": audit["post_clean_rows"],
            "candidate_feature_count":
                len(candidate_columns),
            "final_feature_count":
                len(schema.final_columns),
            "numeric_feature_count":
                len(schema.numeric_columns),
            "categorical_feature_count":
                len(schema.categorical_columns),
            "dropped_columns":
                schema.dropped_columns,
            "final_columns":
                schema.final_columns,
        })

        print(
            f"[locked] {dataset_name}: "
            f"{len(schema.final_columns)} features | "
            f"dropped={schema.dropped_columns}"
        )

    save_yaml(local_path, local_yaml)
    save_yaml(example_path, example_yaml)

    manifest = {
        "generated_utc":
            datetime.now(timezone.utc).isoformat(),
        "schema_policy":
            "fixed deterministic dataset schema; "
            "no label or test-metric information used",
        "datasets": manifest_rows,
    }

    manifest_path = (
        Path(config["paths"]["artifact_dir"])
        / "manifests"
        / "locked_feature_schemas.json"
    )

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())