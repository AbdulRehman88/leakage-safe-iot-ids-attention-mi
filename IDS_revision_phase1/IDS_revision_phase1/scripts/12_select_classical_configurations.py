from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ids_revision.models.classical import (
    canonical_baseline_name,
)
from ids_revision.utils.config import load_config


EXPECTED_TIE_BREAKERS = [
    "validation_macro_f1_desc",
    "validation_balanced_accuracy_desc",
    "model_size_bytes_asc",
    "fit_runtime_seconds_asc",
    "candidate_id_asc",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select one configuration per classical baseline "
            "using validation information only."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )

    parser.add_argument(
        "--dataset",
        required=True,
    )

    parser.add_argument(
        "--task",
        required=True,
        choices=["binary", "multiclass"],
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--policy",
        default=None,
    )

    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def robust_boolean(
    values: pd.Series,
) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)

    normalized = (
        values.astype(str)
        .str.strip()
        .str.lower()
    )

    mapping = {
        "true": True,
        "1": True,
        "yes": True,
        "false": False,
        "0": False,
        "no": False,
    }

    unknown = set(normalized) - set(mapping)

    if unknown:
        raise ValueError(
            f"Unrecognized Boolean values: {sorted(unknown)}"
        )

    return normalized.map(mapping).astype(bool)


def grid_size(
    grid: dict[str, list[Any]],
) -> int:
    return len(
        list(
            itertools.product(
                *[
                    list(values)
                    for values in grid.values()
                ]
            )
        )
    )


def expected_candidate_count(
    config: dict[str, Any],
) -> int:
    total = 0

    for raw_name in config["models"][
        "classical_baselines"
    ]:
        model_name = canonical_baseline_name(
            raw_name
        )

        grid_name = (
            "random_forest_grid"
            if model_name == "RandomForest"
            else "xgboost_grid"
        )

        total += grid_size(
            config["models"][grid_name]
        )

    return total


def verify_candidate_artifacts(
    row: pd.Series,
) -> tuple[str, str]:
    directory = Path(
        str(row["artifact_directory"])
    )

    manifest_path = (
        directory
        / "candidate_manifest.json"
    )

    model_path = directory / "model.joblib"

    prediction_path = (
        directory
        / "validation_predictions.csv"
    )

    missing = [
        str(path)
        for path in [
            manifest_path,
            model_path,
            prediction_path,
        ]
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing candidate artifacts: {missing}"
        )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if manifest.get("status") != "completed":
        raise RuntimeError(
            f"Candidate {row['candidate_id']} is incomplete."
        )

    if bool(
        manifest.get(
            "test_metrics_computed",
            True,
        )
    ):
        raise RuntimeError(
            f"Candidate {row['candidate_id']} contains "
            "test metrics."
        )

    if (
        manifest.get("candidate", {})
        .get("candidate_id")
        != row["candidate_id"]
    ):
        raise RuntimeError(
            "Candidate identifier mismatch."
        )

    return str(manifest_path), str(model_path)


def dataframe_records(
    frame: pd.DataFrame,
) -> list[dict[str, Any]]:
    return json.loads(
        frame.to_json(
            orient="records",
            double_precision=15,
        )
    )


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    dataset_name = str(args.dataset)

    if dataset_name not in config["datasets"]:
        raise KeyError(
            f"Unknown dataset: {dataset_name}"
        )

    expected_seed = int(
        config["selection"][
            "development_seed"
        ]
    )

    seed = (
        expected_seed
        if args.seed is None
        else int(args.seed)
    )

    if seed != expected_seed:
        raise ValueError(
            "Classical selection must use development "
            f"seed {expected_seed}."
        )

    policy = (
        str(
            config["selection"][
                "primary_policy"
            ]
        )
        if args.policy is None
        else str(args.policy)
    )

    if (
        config["selection"]["metric"]
        != "validation_macro_f1"
    ):
        raise ValueError(
            "Selection must use validation_macro_f1."
        )

    configured_tie_breakers = list(
        config["selection"].get(
            "classical_tie_breakers",
            [],
        )
    )

    if configured_tie_breakers != EXPECTED_TIE_BREAKERS:
        raise ValueError(
            "Unexpected classical tie-breaking policy: "
            f"{configured_tie_breakers}"
        )

    summary_path = (
        Path(config["paths"]["output_dir"])
        / "validation_search"
        / "classical"
        / policy
        / dataset_name
        / args.task
        / f"development_seed_{seed}"
        / "candidate_summary.csv"
    )

    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing candidate summary: {summary_path}"
        )

    candidates = pd.read_csv(
        summary_path
    )

    required_columns = {
        "candidate_id",
        "dataset",
        "task_mode",
        "development_seed",
        "policy",
        "model_name",
        "parameters_json",
        "validation_macro_f1",
        "validation_balanced_accuracy",
        "fit_runtime_seconds",
        "model_size_bytes",
        "status",
        "test_metrics_computed",
        "artifact_directory",
    }

    missing = required_columns - set(
        candidates.columns
    )

    if missing:
        raise KeyError(
            f"Candidate summary is missing: {sorted(missing)}"
        )

    if candidates.empty:
        raise RuntimeError(
            "Candidate summary is empty."
        )

    if candidates[
        "candidate_id"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate candidate identifiers detected."
        )

    if not candidates[
        "status"
    ].eq("completed").all():
        raise RuntimeError(
            "One or more classical candidates are incomplete."
        )

    if robust_boolean(
        candidates["test_metrics_computed"]
    ).any():
        raise RuntimeError(
            "Test metrics were computed during validation search."
        )

    expected_count = expected_candidate_count(
        config
    )

    if len(candidates) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} candidates, "
            f"received {len(candidates)}."
        )

    candidates["canonical_model_name"] = (
        candidates["model_name"].map(
            canonical_baseline_name
        )
    )

    configured_models = [
        canonical_baseline_name(value)
        for value in config["models"][
            "classical_baselines"
        ]
    ]

    if set(
        candidates["canonical_model_name"]
    ) != set(configured_models):
        raise RuntimeError(
            "Classical baseline set does not match "
            "the configured models."
        )

    numeric_columns = [
        "validation_macro_f1",
        "validation_balanced_accuracy",
        "model_size_bytes",
        "fit_runtime_seconds",
    ]

    for column in numeric_columns:
        candidates[column] = pd.to_numeric(
            candidates[column],
            errors="raise",
        )

    ranked = candidates.sort_values(
        [
            "canonical_model_name",
            "validation_macro_f1",
            "validation_balanced_accuracy",
            "model_size_bytes",
            "fit_runtime_seconds",
            "candidate_id",
        ],
        ascending=[
            True,
            False,
            False,
            True,
            True,
            True,
        ],
        kind="stable",
    ).copy()

    ranked[
        "selection_rank_within_model"
    ] = (
        ranked.groupby(
            "canonical_model_name",
            sort=False,
        )
        .cumcount()
        + 1
    )

    selected = ranked.loc[
        ranked[
            "selection_rank_within_model"
        ].eq(1)
    ].copy()

    if len(selected) != len(
        configured_models
    ):
        raise RuntimeError(
            "Selection did not return one configuration "
            "per classical baseline."
        )

    selected[
        "candidate_manifest_path"
    ] = ""

    selected["model_path"] = ""

    for index, row in selected.iterrows():
        manifest_path, model_path = (
            verify_candidate_artifacts(row)
        )

        selected.at[
            index,
            "candidate_manifest_path",
        ] = manifest_path

        selected.at[
            index,
            "model_path",
        ] = model_path

    model_order = {
        model: position
        for position, model
        in enumerate(configured_models)
    }

    selected["_model_order"] = selected[
        "canonical_model_name"
    ].map(model_order)

    selected = selected.sort_values(
        "_model_order",
        kind="stable",
    )

    output_directory = (
        Path(config["paths"]["output_dir"])
        / "selection"
        / "classical"
        / policy
        / dataset_name
        / args.task
        / f"development_seed_{seed}"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_path = (
        output_directory
        / "selected_configurations.csv"
    )

    ranked_path = (
        output_directory
        / "ranked_validation_candidates.csv"
    )

    manifest_path = (
        output_directory
        / "selection_manifest.json"
    )

    selected_output = selected.drop(
        columns=["_model_order"]
    )

    selected_output.to_csv(
        selected_path,
        index=False,
    )

    ranked.to_csv(
        ranked_path,
        index=False,
    )

    manifest = {
        "generated_utc": utc_now(),
        "dataset": dataset_name,
        "task_mode": args.task,
        "development_seed": seed,
        "split_policy": policy,
        "selection_scope":
            "one_configuration_per_classical_baseline",
        "primary_metric":
            "validation_macro_f1_desc",
        "tie_breakers":
            EXPECTED_TIE_BREAKERS[1:],
        "candidate_count":
            len(candidates),
        "selected_configuration_count":
            len(selected_output),
        "test_metrics_computed": False,
        "source_candidate_summary":
            str(summary_path),
        "selected_configurations_path":
            str(selected_path),
        "ranked_candidates_path":
            str(ranked_path),
        "selected_configurations":
            dataframe_records(
                selected_output
            ),
    }

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(
        "\nSelected validation-only classical configurations:\n"
    )

    print(
        selected_output[
            [
                "canonical_model_name",
                "candidate_id",
                "parameters_json",
                "validation_macro_f1",
                "validation_balanced_accuracy",
                "model_size_bytes",
                "fit_runtime_seconds",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved: {selected_path}")
    print(f"Saved: {ranked_path}")
    print(f"Saved: {manifest_path}")
    print("Test metrics computed: False")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())