from __future__ import annotations

import argparse
import hashlib
import json
import re
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix

from ids_revision.reporting.publication_style import (
    ANNOT_FONT,
    LABEL_FONT,
    PUB_DPI,
    TICK_FONT,
    TITLE_FONT,
    apply_standard_axis_finish,
    canonical_display_model_name,
    pretty_dataset_name,
    set_publication_style,
)
from ids_revision.utils.config import load_config


DATASET_ORDER = [
    "CICIDS",
    "Edge",
    "MQTT",
    "X_IIOTID",
]

EXPECTED_BEST_MODELS = {
    "CICIDS": "RandomForest",
    "Edge": "XGBoost",
    "MQTT": "XGBoost",
    "X_IIOTID": "XGBoost",
}

EXPECTED_SEED_COUNT = 5

DATASET_COLUMN_ALIASES = [
    "dataset",
    "dataset_name",
]

TASK_COLUMN_ALIASES = [
    "task_mode",
    "task",
    "classification_task",
]

MODEL_COLUMN_ALIASES = [
    "display_model_name",
    "model_name",
    "variant",
    "model",
]

SEED_COLUMN_ALIASES = [
    "seed",
    "random_seed",
    "evaluation_seed",
    "run_seed",
]

MACRO_F1_MEAN_ALIASES = [
    "test_macro_f1_mean",
    "macro_f1_mean",
    "mean_test_macro_f1",
    "test_macro_f1_average",
]

ARTIFACT_PATH_ALIASES = [
    "artifact_directory",
    "artifact_dir",
    "run_directory",
    "run_dir",
    "result_directory",
    "result_dir",
    "output_directory",
    "output_dir",
    "prediction_path",
    "predictions_path",
    "confusion_matrix_path",
]

TRUE_LABEL_ALIASES = [
    "y_true",
    "true_label",
    "true_labels",
    "actual",
    "actual_label",
    "ground_truth",
    "target",
]

PREDICTED_LABEL_ALIASES = [
    "y_pred",
    "predicted_label",
    "predicted_labels",
    "prediction",
    "predicted",
    "pred",
]

PREFERRED_PREDICTION_FILENAMES = [
    "test_predictions.csv",
    "held_out_test_predictions.csv",
    "predictions_test.csv",
    "predictions.csv",
    "test_outputs.csv",
]

PREFERRED_CONFUSION_FILENAMES = [
    "confusion_matrix.csv",
    "test_confusion_matrix.csv",
    "confusion_matrix_counts.csv",
    "test_confusion_matrix_counts.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate manuscript-ready multiclass confusion "
            "matrices from locked five-seed evaluation artifacts."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )

    parser.add_argument(
        "--aggregate-csv",
        default=None,
        help=(
            "Optional explicit path to the locked five-seed "
            "aggregate result CSV."
        ),
    )

    parser.add_argument(
        "--run-index-csv",
        default=None,
        help=(
            "Optional explicit path to the per-run result index CSV."
        ),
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


def resolve_column(
    columns: Iterable[str],
    aliases: list[str],
) -> str | None:
    normalized = {
        str(column).strip().lower(): str(column)
        for column in columns
    }

    for alias in aliases:
        if alias.lower() in normalized:
            return normalized[
                alias.lower()
            ]

    return None


def normalize_dataset_name(
    value: Any,
) -> str:
    text = str(value).strip().lower()

    compact = re.sub(
        r"[^a-z0-9]+",
        "",
        text,
    )

    if "cicids" in compact:
        return "CICIDS"

    if "edge" in compact:
        return "Edge"

    if "mqtt" in compact:
        return "MQTT"

    if (
        "xiiotid" in compact
        or "xiiot" in compact
    ):
        return "X_IIOTID"

    raise ValueError(
        f"Unrecognized dataset name: {value}"
    )


def normalize_task_mode(
    value: Any,
) -> str:
    text = str(value).strip().lower()

    if "multi" in text:
        return "multiclass"

    if "binary" in text:
        return "binary"

    raise ValueError(
        f"Unrecognized task mode: {value}"
    )


def normalize_model_name(
    value: Any,
) -> str:
    text = str(value).strip()

    try:
        return canonical_display_model_name(
            text
        )
    except Exception:
        pass

    compact = re.sub(
        r"[^a-z0-9+]+",
        "",
        text.lower(),
    )

    mapping = {
        "mlp": "MLP",
        "shat": "SHAT",
        "shat+mi": "SHAT+MI",
        "shatmi": "SHAT+MI",
        "shat+ca": "SHAT+CA",
        "shatca": "SHAT+CA",
        "shat+ca+mi": "SHAT+CA+MI",
        "shatcami": "SHAT+CA+MI",
        "randomforest": "RandomForest",
        "rf": "RandomForest",
        "xgboost": "XGBoost",
        "xgb": "XGBoost",
    }

    if compact in mapping:
        return mapping[compact]

    raise ValueError(
        f"Unrecognized model name: {value}"
    )


def verify_primary_lock(
    path: Path,
) -> tuple[dict[str, Any], str]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing primary configuration lock: {path}"
        )

    manifest = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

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
            "Primary lock indicates test-informed "
            "configuration selection."
        )

    return manifest, actual_digest


def verify_evaluation_audit(
    path: Path,
) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing final evaluation audit: {path}"
        )

    audit = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    passed = bool(
        audit.get(
            "all_passed",
            audit.get(
                "all_checks_passed",
                False,
            ),
        )
    )

    if not passed:
        raise RuntimeError(
            "Final evaluation audit did not pass."
        )

    passed_runs = int(
        audit.get(
            "passed_runs",
            audit.get(
                "verified_runs",
                0,
            ),
        )
    )

    if passed_runs != 280:
        raise RuntimeError(
            "Expected 280 verified final-evaluation runs, "
            f"observed {passed_runs}."
        )

    return audit


def verify_style_lock(
    path: Path,
) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing publication-style lock: {path}"
        )

    manifest = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not bool(
        manifest.get(
            "all_checks_passed",
            False,
        )
    ):
        raise RuntimeError(
            "Publication-style lock did not pass."
        )

    if (
        manifest["font"]["family"]
        != "Times New Roman"
    ):
        raise RuntimeError(
            "Publication font-family mismatch."
        )

    if int(
        manifest["rendering"]["dpi"]
    ) != PUB_DPI:
        raise RuntimeError(
            "Publication DPI mismatch."
        )

    return manifest


def read_csv_header(
    path: Path,
) -> list[str]:
    try:
        return list(
            pd.read_csv(
                path,
                nrows=0,
            ).columns
        )
    except Exception:
        return []


def discover_aggregate_csv(
    final_root: Path,
    explicit_path: str | None,
) -> tuple[
    Path,
    pd.DataFrame,
    dict[str, str],
]:
    if explicit_path is not None:
        candidates = [
            Path(explicit_path)
        ]
    else:
        preferred_names = [
            "five_seed_aggregate.csv",
            "final_five_seed_aggregate.csv",
            "primary_five_seed_aggregate.csv",
            "aggregate_results.csv",
            "final_aggregate.csv",
        ]

        preferred: list[Path] = []

        for name in preferred_names:
            preferred.extend(
                final_root.rglob(name)
            )

        remaining = [
            path
            for path in final_root.rglob(
                "*.csv"
            )
            if path not in preferred
        ]

        candidates = preferred + remaining

    valid_candidates: list[
        tuple[
            int,
            Path,
            pd.DataFrame,
            dict[str, str],
        ]
    ] = []

    for path in candidates:
        if not path.exists():
            continue

        columns = read_csv_header(
            path
        )

        dataset_column = resolve_column(
            columns,
            DATASET_COLUMN_ALIASES,
        )

        task_column = resolve_column(
            columns,
            TASK_COLUMN_ALIASES,
        )

        model_column = resolve_column(
            columns,
            MODEL_COLUMN_ALIASES,
        )

        macro_column = resolve_column(
            columns,
            MACRO_F1_MEAN_ALIASES,
        )

        seed_column = resolve_column(
            columns,
            SEED_COLUMN_ALIASES,
        )

        if (
            dataset_column is None
            or task_column is None
            or model_column is None
            or macro_column is None
        ):
            continue

        try:
            frame = pd.read_csv(
                path
            )
        except Exception:
            continue

        if frame.empty:
            continue

        if seed_column is not None:
            continue

        try:
            normalized_datasets = frame[
                dataset_column
            ].map(
                normalize_dataset_name
            )

            normalized_tasks = frame[
                task_column
            ].map(
                normalize_task_mode
            )

            normalized_models = frame[
                model_column
            ].map(
                normalize_model_name
            )
        except Exception:
            continue

        multiclass_mask = (
            normalized_tasks.eq(
                "multiclass"
            )
        )

        multiclass_grid = pd.DataFrame({
            "dataset":
                normalized_datasets[
                    multiclass_mask
                ],
            "model":
                normalized_models[
                    multiclass_mask
                ],
        }).drop_duplicates()

        if set(
            multiclass_grid[
                "dataset"
            ]
        ) != set(
            DATASET_ORDER
        ):
            continue

        counts = (
            multiclass_grid.groupby(
                "dataset"
            )[
                "model"
            ]
            .nunique()
        )

        if not counts.eq(7).all():
            continue

        score = 0

        if len(frame) == 56:
            score += 100

        if len(frame) <= 100:
            score += 20

        filename = path.name.lower()

        if "aggregate" in filename:
            score += 30

        if "five_seed" in filename:
            score += 20

        valid_candidates.append(
            (
                score,
                path,
                frame,
                {
                    "dataset":
                        dataset_column,
                    "task":
                        task_column,
                    "model":
                        model_column,
                    "macro_f1":
                        macro_column,
                },
            )
        )

    if not valid_candidates:
        raise RuntimeError(
            "Could not discover the locked five-seed "
            "aggregate CSV. Supply --aggregate-csv explicitly."
        )

    valid_candidates.sort(
        key=lambda item: (
            item[0],
            str(item[1]),
        ),
        reverse=True,
    )

    _, path, frame, columns = (
        valid_candidates[0]
    )

    return path, frame, columns


def select_best_multiclass_models(
    aggregate: pd.DataFrame,
    columns: dict[str, str],
) -> pd.DataFrame:
    working = aggregate.copy()

    working["dataset_normalized"] = (
        working[
            columns["dataset"]
        ].map(
            normalize_dataset_name
        )
    )

    working["task_normalized"] = (
        working[
            columns["task"]
        ].map(
            normalize_task_mode
        )
    )

    working["model_normalized"] = (
        working[
            columns["model"]
        ].map(
            normalize_model_name
        )
    )

    working["test_macro_f1_mean"] = (
        pd.to_numeric(
            working[
                columns["macro_f1"]
            ],
            errors="raise",
        )
    )

    working = working.loc[
        working[
            "task_normalized"
        ].eq(
            "multiclass"
        )
    ].copy()

    ranked = working.sort_values(
        [
            "dataset_normalized",
            "test_macro_f1_mean",
            "model_normalized",
        ],
        ascending=[
            True,
            False,
            True,
        ],
        kind="stable",
    )

    selected = (
        ranked.groupby(
            "dataset_normalized",
            sort=False,
            group_keys=False,
        )
        .head(1)
        .copy()
    )

    selected = selected[
        [
            "dataset_normalized",
            "model_normalized",
            "test_macro_f1_mean",
        ]
    ].rename(
        columns={
            "dataset_normalized":
                "dataset",
            "model_normalized":
                "selected_model",
        }
    )

    selected = selected.set_index(
        "dataset"
    ).loc[
        DATASET_ORDER
    ].reset_index()

    observed = dict(
        zip(
            selected["dataset"],
            selected[
                "selected_model"
            ],
        )
    )

    if observed != EXPECTED_BEST_MODELS:
        raise RuntimeError(
            "Locked aggregate winners differ from the "
            "verified manuscript results.\n"
            f"Expected: {EXPECTED_BEST_MODELS}\n"
            f"Observed: {observed}"
        )

    return selected


def discover_run_index_csv(
    final_root: Path,
    explicit_path: str | None,
) -> tuple[
    Path,
    pd.DataFrame,
    dict[str, str | None],
]:
    if explicit_path is not None:
        candidates = [
            Path(explicit_path)
        ]
    else:
        candidates = list(
            final_root.rglob(
                "*.csv"
            )
        )

    valid_candidates: list[
        tuple[
            int,
            Path,
            pd.DataFrame,
            dict[str, str | None],
        ]
    ] = []

    for path in candidates:
        if not path.exists():
            continue

        columns = read_csv_header(
            path
        )

        dataset_column = resolve_column(
            columns,
            DATASET_COLUMN_ALIASES,
        )

        task_column = resolve_column(
            columns,
            TASK_COLUMN_ALIASES,
        )

        model_column = resolve_column(
            columns,
            MODEL_COLUMN_ALIASES,
        )

        seed_column = resolve_column(
            columns,
            SEED_COLUMN_ALIASES,
        )

        if (
            dataset_column is None
            or task_column is None
            or model_column is None
            or seed_column is None
        ):
            continue

        try:
            frame = pd.read_csv(
                path
            )
        except Exception:
            continue

        if len(frame) < 28:
            continue

        try:
            normalized_datasets = frame[
                dataset_column
            ].map(
                normalize_dataset_name
            )

            normalized_tasks = frame[
                task_column
            ].map(
                normalize_task_mode
            )

            normalized_models = frame[
                model_column
            ].map(
                normalize_model_name
            )

            normalized_seeds = pd.to_numeric(
                frame[
                    seed_column
                ],
                errors="raise",
            ).astype(int)
        except Exception:
            continue

        path_column = resolve_column(
            columns,
            ARTIFACT_PATH_ALIASES,
        )

        score = 0

        if len(frame) == 280:
            score += 100

        if path_column is not None:
            score += 40

        filename = path.name.lower()

        if "run" in filename:
            score += 10

        if "result" in filename:
            score += 10

        if "summary" in filename:
            score += 10

        valid_candidates.append(
            (
                score,
                path,
                frame.assign(
                    _dataset_normalized=
                        normalized_datasets,
                    _task_normalized=
                        normalized_tasks,
                    _model_normalized=
                        normalized_models,
                    _seed_normalized=
                        normalized_seeds,
                ),
                {
                    "dataset":
                        dataset_column,
                    "task":
                        task_column,
                    "model":
                        model_column,
                    "seed":
                        seed_column,
                    "artifact_path":
                        path_column,
                },
            )
        )

    if not valid_candidates:
        raise RuntimeError(
            "Could not discover the per-run result index CSV. "
            "Supply --run-index-csv explicitly."
        )

    valid_candidates.sort(
        key=lambda item: (
            item[0],
            str(item[1]),
        ),
        reverse=True,
    )

    _, path, frame, columns = (
        valid_candidates[0]
    )

    return path, frame, columns


def resolve_existing_path(
    raw_value: Any,
    project_root: Path,
    final_root: Path,
) -> Path | None:
    if raw_value is None:
        return None

    if pd.isna(
        raw_value
    ):
        return None

    text = str(
        raw_value
    ).strip()

    if not text:
        return None

    candidate = Path(
        text
    )

    possibilities = [
        candidate,
        project_root / candidate,
        final_root / candidate,
    ]

    for possibility in possibilities:
        if possibility.exists():
            if possibility.is_file():
                return possibility.parent

            return possibility

    return None


def model_path_tokens(
    model_name: str,
) -> list[str]:
    mapping = {
        "RandomForest": [
            "randomforest",
            "random_forest",
            "rf",
        ],
        "XGBoost": [
            "xgboost",
            "xgb",
        ],
        "MLP": [
            "mlp",
        ],
        "SHAT": [
            "shat",
        ],
        "SHAT+MI": [
            "shat+mi",
            "shat_mi",
            "shat-mi",
        ],
        "SHAT+CA": [
            "shat+ca",
            "shat_ca",
            "shat-ca",
        ],
        "SHAT+CA+MI": [
            "shat+ca+mi",
            "shat_ca_mi",
            "shat-ca-mi",
        ],
    }

    return mapping[
        model_name
    ]


def dataset_path_tokens(
    dataset_name: str,
) -> list[str]:
    mapping = {
        "CICIDS": [
            "cicids",
        ],
        "Edge": [
            "edge",
        ],
        "MQTT": [
            "mqtt",
        ],
        "X_IIOTID": [
            "x_iiotid",
            "x-iiotid",
            "xiiotid",
            "x_iiot",
        ],
    }

    return mapping[
        dataset_name
    ]


def candidate_artifact_directories(
    final_root: Path,
) -> list[Path]:
    directories: set[Path] = set()

    for path in final_root.rglob(
        "*"
    ):
        if not path.is_file():
            continue

        lower_name = path.name.lower()

        if (
            "prediction" in lower_name
            or "confusion" in lower_name
        ):
            directories.add(
                path.parent
            )

    return sorted(
        directories,
        key=str,
    )


def locate_directory_by_tokens(
    candidates: list[Path],
    dataset_name: str,
    model_name: str,
    seed: int,
) -> Path:
    dataset_tokens = dataset_path_tokens(
        dataset_name
    )

    model_tokens = model_path_tokens(
        model_name
    )

    seed_patterns = [
        rf"seed[_=\-]?{seed}(?:\D|$)",
        rf"(?:^|[\\/]){seed}(?:[\\/]|$)",
    ]

    scored: list[
        tuple[int, Path]
    ] = []

    for directory in candidates:
        text = str(
            directory
        ).lower()

        score = 0

        if any(
            token in text
            for token in dataset_tokens
        ):
            score += 5

        if "multiclass" in text:
            score += 4

        if any(
            token in text
            for token in model_tokens
        ):
            score += 5

        if any(
            re.search(
                pattern,
                text,
            )
            for pattern in seed_patterns
        ):
            score += 5

        if score >= 14:
            scored.append(
                (
                    score,
                    directory,
                )
            )

    if not scored:
        raise RuntimeError(
            "Could not locate an artifact directory for "
            f"{dataset_name}/multiclass/{model_name}/seed={seed}."
        )

    scored.sort(
        key=lambda item: (
            item[0],
            -len(
                str(item[1])
            ),
        ),
        reverse=True,
    )

    best_score = scored[0][0]

    best = [
        path
        for score, path in scored
        if score == best_score
    ]

    if len(best) > 1:
        prediction_rich = [
            path
            for path in best
            if any(
                (
                    "prediction" in item.name.lower()
                    or "confusion" in item.name.lower()
                )
                for item in path.iterdir()
                if item.is_file()
            )
        ]

        if len(
            prediction_rich
        ) == 1:
            return prediction_rich[0]

    return best[0]


def recursively_find_key(
    value: Any,
    target_keys: set[str],
) -> Any | None:
    if isinstance(
        value,
        dict,
    ):
        for key, item in value.items():
            normalized_key = str(
                key
            ).strip().lower()

            if normalized_key in target_keys:
                return item

        for item in value.values():
            found = recursively_find_key(
                item,
                target_keys,
            )

            if found is not None:
                return found

    elif isinstance(
        value,
        list,
    ):
        for item in value:
            found = recursively_find_key(
                item,
                target_keys,
            )

            if found is not None:
                return found

    return None


def mapping_is_valid(
    mapping: dict[int, str],
) -> bool:
    if len(mapping) < 2:
        return False

    ordered_indices = sorted(
        mapping
    )

    if ordered_indices != list(
        range(
            len(ordered_indices)
        )
    ):
        return False

    labels = [
        str(
            mapping[index]
        ).strip()
        for index in ordered_indices
    ]

    if any(
        not label
        for label in labels
    ):
        return False

    if len(
        set(labels)
    ) != len(labels):
        return False

    numeric_pattern = re.compile(
        r"^[+-]?(?:\d+|\d+\.0+)$"
    )

    if any(
        numeric_pattern.fullmatch(
            label
        )
        for label in labels
    ):
        return False

    return True


def mapping_from_object(
    value: Any,
) -> dict[int, str]:
    if isinstance(
        value,
        list,
    ):
        mapping = {
            index: str(label).strip()
            for index, label in enumerate(
                value
            )
        }

        if mapping_is_valid(
            mapping
        ):
            return mapping

        return {}

    if not isinstance(
        value,
        dict,
    ):
        return {}

    # Interpretation 1: encoded index -> original label.
    index_to_label: dict[int, str] = {}

    for key, item in value.items():
        try:
            index = int(
                float(
                    str(key).strip()
                )
            )
        except Exception:
            continue

        if isinstance(
            item,
            (
                dict,
                list,
                tuple,
            ),
        ):
            continue

        index_to_label[
            index
        ] = str(
            item
        ).strip()

    if mapping_is_valid(
        index_to_label
    ):
        return index_to_label

    # Interpretation 2: original label -> encoded index.
    label_to_index: dict[int, str] = {}

    for key, item in value.items():
        try:
            index = int(
                float(
                    str(item).strip()
                )
            )
        except Exception:
            continue

        label_to_index[
            index
        ] = str(
            key
        ).strip()

    if mapping_is_valid(
        label_to_index
    ):
        return label_to_index

    return {}


def mapping_from_json_payload(
    payload: Any,
) -> dict[int, str]:
    list_keys = {
        "classes",
        "classes_",
        "class_names",
        "class_labels",
        "label_classes",
        "labels",
        "label_names",
        "target_names",
        "encoder_classes",
        "label_encoder_classes",
        "ordered_classes",
    }

    mapping_keys = {
        "label_mapping",
        "class_mapping",
        "label_map",
        "class_map",
        "index_to_class",
        "index_to_label",
        "id_to_label",
        "encoded_to_label",
        "class_to_index",
        "label_to_index",
        "target_mapping",
    }

    if isinstance(
        payload,
        dict,
    ):
        for key, value in payload.items():
            normalized_key = str(
                key
            ).strip().lower()

            if (
                normalized_key in list_keys
                or normalized_key in mapping_keys
            ):
                mapping = mapping_from_object(
                    value
                )

                if mapping:
                    return mapping

        for value in payload.values():
            mapping = mapping_from_json_payload(
                value
            )

            if mapping:
                return mapping

    elif isinstance(
        payload,
        list,
    ):
        for value in payload:
            mapping = mapping_from_json_payload(
                value
            )

            if mapping:
                return mapping

    return {}


def mapping_from_csv(
    path: Path,
    dataset_name: str,
    model_name: str,
    seed: int,
) -> dict[int, str]:
    try:
        frame = pd.read_csv(
            path
        )
    except Exception:
        return {}

    if frame.empty:
        return {}

    dataset_column = resolve_column(
        frame.columns,
        [
            "dataset",
            "dataset_name",
        ],
    )

    task_column = resolve_column(
        frame.columns,
        [
            "task_mode",
            "task",
            "classification_task",
        ],
    )

    model_column = resolve_column(
        frame.columns,
        [
            "display_model_name",
            "model_name",
            "variant",
            "model",
        ],
    )

    seed_column = resolve_column(
        frame.columns,
        [
            "seed",
            "random_seed",
            "evaluation_seed",
            "run_seed",
        ],
    )

    working = frame.copy()

    if dataset_column is not None:
        try:
            normalized_datasets = working[
                dataset_column
            ].map(
                normalize_dataset_name
            )

            working = working.loc[
                normalized_datasets.eq(
                    dataset_name
                )
            ]
        except Exception:
            return {}

    if task_column is not None:
        try:
            normalized_tasks = working[
                task_column
            ].map(
                normalize_task_mode
            )

            working = working.loc[
                normalized_tasks.eq(
                    "multiclass"
                )
            ]
        except Exception:
            return {}

    if model_column is not None:
        try:
            normalized_models = working[
                model_column
            ].map(
                normalize_model_name
            )

            matching_model = normalized_models.eq(
                model_name
            )

            if matching_model.any():
                working = working.loc[
                    matching_model
                ]
        except Exception:
            pass

    if seed_column is not None:
        try:
            normalized_seeds = pd.to_numeric(
                working[
                    seed_column
                ],
                errors="coerce",
            )

            matching_seed = normalized_seeds.eq(
                seed
            )

            if matching_seed.any():
                working = working.loc[
                    matching_seed
                ]
        except Exception:
            pass

    index_column = resolve_column(
        working.columns,
        [
            "class_index",
            "class_id",
            "encoded_label",
            "encoded_class",
            "label_index",
            "label_id",
            "target_index",
            "class_code",
            "index",
        ],
    )

    name_column = resolve_column(
        working.columns,
        [
            "class_name",
            "class_label",
            "label_name",
            "original_label",
            "original_class",
            "attack_type",
            "attack_name",
            "target_name",
            "display_label",
        ],
    )

    if (
        index_column is None
        or name_column is None
    ):
        return {}

    mapping: dict[int, str] = {}

    rows = working[
        [
            index_column,
            name_column,
        ]
    ].dropna()

    for class_index_value, class_name_value in rows.itertuples(
        index=False,
        name=None,
    ):
        try:
            class_index = int(
                float(
                    str(
                        class_index_value
                    ).strip()
                )
            )
        except Exception:
            continue

        class_name = str(
            class_name_value
        ).strip()

        if class_name:
            mapping[
                class_index
            ] = class_name

    if mapping_is_valid(
        mapping
    ):
        return mapping

    return {}


def mapping_candidate_score(
    path: Path,
    run_directory: Path,
    dataset_name: str,
    model_name: str,
    seed: int,
) -> int:
    path_text = str(
        path
    ).lower()

    filename = path.name.lower()

    score = 0

    try:
        path.relative_to(
            run_directory
        )

        score += 100
    except ValueError:
        pass

    if any(
        token in path_text
        for token in dataset_path_tokens(
            dataset_name
        )
    ):
        score += 30

    if "multiclass" in path_text:
        score += 25

    if any(
        token in path_text
        for token in model_path_tokens(
            model_name
        )
    ):
        score += 12

    seed_patterns = [
        rf"seed[_=\-]?{seed}(?:\D|$)",
        rf"(?:^|[\\/]){seed}(?:[\\/]|$)",
    ]

    if any(
        re.search(
            pattern,
            path_text,
        )
        for pattern in seed_patterns
    ):
        score += 12

    if any(
        token in filename
        for token in [
            "label",
            "class",
            "encoder",
            "mapping",
        ]
    ):
        score += 35

    if any(
        token in filename
        for token in [
            "metadata",
            "manifest",
            "preprocess",
            "metric",
            "summary",
        ]
    ):
        score += 15

    return score


def load_class_mapping(
    run_directory: Path,
    dataset_name: str,
    model_name: str,
    seed: int,
    project_root: Path,
    final_root: Path,
) -> dict[int, str]:
    search_roots = [
        run_directory,
        final_root,
        project_root / "artifacts",
        project_root / "outputs",
    ]

    relevant_filename_tokens = {
        "label",
        "class",
        "encoder",
        "mapping",
        "metadata",
        "manifest",
        "preprocess",
        "metric",
        "summary",
    }

    candidates: list[
        tuple[int, Path]
    ] = []

    seen_paths: set[Path] = set()

    for root in search_roots:
        if not root.exists():
            continue

        for suffix in [
            "*.json",
            "*.csv",
        ]:
            for candidate in root.rglob(
                suffix
            ):
                try:
                    resolved = candidate.resolve()
                except Exception:
                    resolved = candidate

                if resolved in seen_paths:
                    continue

                seen_paths.add(
                    resolved
                )

                filename = candidate.name.lower()

                inside_run_directory = False

                try:
                    candidate.relative_to(
                        run_directory
                    )

                    inside_run_directory = True
                except ValueError:
                    pass

                if (
                    not inside_run_directory
                    and not any(
                        token in filename
                        for token
                        in relevant_filename_tokens
                    )
                ):
                    continue

                score = mapping_candidate_score(
                    path=candidate,
                    run_directory=
                        run_directory,
                    dataset_name=
                        dataset_name,
                    model_name=
                        model_name,
                    seed=seed,
                )

                if (
                    inside_run_directory
                    or score >= 45
                ):
                    candidates.append(
                        (
                            score,
                            candidate,
                        )
                    )

    candidates.sort(
        key=lambda item: (
            item[0],
            str(item[1]),
        ),
        reverse=True,
    )

    inspected_paths: list[str] = []

    for _, candidate in candidates:
        inspected_paths.append(
            str(candidate)
        )

        if (
            candidate.suffix.lower()
            == ".json"
        ):
            try:
                payload = json.loads(
                    candidate.read_text(
                        encoding="utf-8"
                    )
                )
            except Exception:
                continue

            mapping = mapping_from_json_payload(
                payload
            )

        else:
            mapping = mapping_from_csv(
                path=candidate,
                dataset_name=
                    dataset_name,
                model_name=
                    model_name,
                seed=seed,
            )

        if mapping_is_valid(
            mapping
        ):
            return mapping

    diagnostic_paths = "\n".join(
        f"  - {value}"
        for value in inspected_paths[
            :15
        ]
    )

    raise RuntimeError(
        "Could not recover the exact stored class-name "
        "mapping for "
        f"{dataset_name}/multiclass/{model_name}/seed={seed}.\n"
        "The figure will not fall back to numeric class "
        "indices.\n"
        "Highest-ranked inspected metadata files:\n"
        f"{diagnostic_paths}"
    )

def normalize_label_value(
    value: Any,
    mapping: dict[int, str],
) -> str:
    if pd.isna(
        value
    ):
        raise ValueError(
            "Missing label value detected."
        )

    if isinstance(
        value,
        (int, np.integer),
    ):
        integer_value = int(
            value
        )

        if integer_value in mapping:
            return mapping[
                integer_value
            ]

        return str(
            integer_value
        )

    if isinstance(
        value,
        (float, np.floating),
    ):
        float_value = float(
            value
        )

        if float_value.is_integer():
            integer_value = int(
                float_value
            )

            if integer_value in mapping:
                return mapping[
                    integer_value
                ]

            return str(
                integer_value
            )

        return str(
            float_value
        )

    text = str(
        value
    ).strip()

    try:
        numeric_value = float(
            text
        )

        if numeric_value.is_integer():
            integer_value = int(
                numeric_value
            )

            if integer_value in mapping:
                return mapping[
                    integer_value
                ]

            return str(
                integer_value
            )
    except Exception:
        pass

    return text


def load_prediction_csv(
    path: Path,
    class_mapping: dict[int, str],
) -> tuple[
    np.ndarray,
    np.ndarray,
] | None:
    try:
        frame = pd.read_csv(
            path
        )
    except Exception:
        return None

    true_column = resolve_column(
        frame.columns,
        TRUE_LABEL_ALIASES,
    )

    predicted_column = resolve_column(
        frame.columns,
        PREDICTED_LABEL_ALIASES,
    )

    if (
        true_column is None
        or predicted_column is None
    ):
        return None

    if frame.empty:
        return None

    true_labels = frame[
        true_column
    ].map(
        lambda value: normalize_label_value(
            value,
            class_mapping,
        )
    ).to_numpy(
        dtype=object
    )

    predicted_labels = frame[
        predicted_column
    ].map(
        lambda value: normalize_label_value(
            value,
            class_mapping,
        )
    ).to_numpy(
        dtype=object
    )

    if len(
        true_labels
    ) != len(
        predicted_labels
    ):
        raise RuntimeError(
            f"Prediction-length mismatch: {path}"
        )

    return (
        true_labels,
        predicted_labels,
    )


def parse_confusion_csv(
    path: Path,
    class_mapping: dict[int, str],
) -> tuple[
    np.ndarray,
    list[str],
] | None:
    attempts: list[
        pd.DataFrame
    ] = []

    try:
        attempts.append(
            pd.read_csv(
                path,
                index_col=0,
            )
        )
    except Exception:
        pass

    try:
        attempts.append(
            pd.read_csv(
                path
            )
        )
    except Exception:
        pass

    for frame in attempts:
        if frame.empty:
            continue

        numeric = frame.apply(
            pd.to_numeric,
            errors="coerce",
        )

        if numeric.isna().any().any():
            continue

        matrix = numeric.to_numpy(
            dtype=np.float64
        )

        if (
            matrix.ndim != 2
            or matrix.shape[0]
            != matrix.shape[1]
        ):
            continue

        row_labels = [
            normalize_label_value(
                value,
                class_mapping,
            )
            for value in frame.index
        ]

        column_labels = [
            normalize_label_value(
                value,
                class_mapping,
            )
            for value in frame.columns
        ]

        if len(
            row_labels
        ) != matrix.shape[0]:
            continue

        if len(
            column_labels
        ) != matrix.shape[1]:
            continue

        if row_labels != column_labels:
            if set(
                row_labels
            ) != set(
                column_labels
            ):
                continue

            column_index = {
                label: index
                for index, label
                in enumerate(
                    column_labels
                )
            }

            matrix = matrix[
                :,
                [
                    column_index[
                        label
                    ]
                    for label in row_labels
                ],
            ]

        if (
            not np.isfinite(
                matrix
            ).all()
            or (
                matrix < 0
            ).any()
        ):
            continue

        return matrix, row_labels

    return None


def parse_confusion_json(
    path: Path,
    class_mapping: dict[int, str],
) -> tuple[
    np.ndarray,
    list[str],
] | None:
    try:
        payload = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )
    except Exception:
        return None

    matrix_value = recursively_find_key(
        payload,
        {
            "confusion_matrix",
            "test_confusion_matrix",
            "confusion_matrix_counts",
        },
    )

    if matrix_value is None:
        return None

    try:
        matrix = np.asarray(
            matrix_value,
            dtype=np.float64,
        )
    except Exception:
        return None

    if (
        matrix.ndim != 2
        or matrix.shape[0]
        != matrix.shape[1]
    ):
        return None

    labels_value = recursively_find_key(
        payload,
        {
            "class_labels",
            "class_names",
            "classes",
            "labels",
        },
    )

    if (
        isinstance(
            labels_value,
            list,
        )
        and len(
            labels_value
        ) == matrix.shape[0]
    ):
        labels = [
            normalize_label_value(
                value,
                class_mapping,
            )
            for value in labels_value
        ]
    else:
        labels = [
            class_mapping.get(
                index,
                str(index),
            )
            for index in range(
                matrix.shape[0]
            )
        ]

    if (
        not np.isfinite(
            matrix
        ).all()
        or (
            matrix < 0
        ).any()
    ):
        return None

    return matrix, labels


def load_run_confusion_source(
    run_directory: Path,
    dataset_name: str,
    model_name: str,
    seed: int,
    project_root: Path,
    final_root: Path,
) -> dict[str, Any]:
    if dataset_name == "CICIDS":
        # Preserve the stored 0--6 CICIDS model-internal labels for
        # confusion-matrix construction and alignment. The verified
        # Class 1--7 semantic correspondence is applied only through
        # publication display labels at plotting time.
        class_mapping: dict[int, str] = {}
    else:
        class_mapping = load_class_mapping(
            run_directory=
                run_directory,
            dataset_name=
                dataset_name,
            model_name=
                model_name,
            seed=seed,
            project_root=
                project_root,
            final_root=
                final_root,
        )

    preferred_prediction_paths: list[
        Path
    ] = []

    for filename in (
        PREFERRED_PREDICTION_FILENAMES
    ):
        preferred_prediction_paths.extend(
            run_directory.rglob(
                filename
            )
        )

    other_prediction_paths = [
        path
        for path in run_directory.rglob(
            "*.csv"
        )
        if "pred" in path.name.lower()
        and path
        not in preferred_prediction_paths
    ]

    prediction_paths = (
        preferred_prediction_paths
        + other_prediction_paths
    )

    for path in prediction_paths:
        loaded = load_prediction_csv(
            path,
            class_mapping,
        )

        if loaded is None:
            continue

        true_labels, predicted_labels = (
            loaded
        )

        return {
            "source_type":
                "stored_predictions",
            "source_path":
                path,
            "true_labels":
                true_labels,
            "predicted_labels":
                predicted_labels,
        }

    preferred_confusion_paths: list[
        Path
    ] = []

    for filename in (
        PREFERRED_CONFUSION_FILENAMES
    ):
        preferred_confusion_paths.extend(
            run_directory.rglob(
                filename
            )
        )

    other_confusion_paths = [
        path
        for path in run_directory.rglob(
            "*.csv"
        )
        if "confusion" in path.name.lower()
        and path
        not in preferred_confusion_paths
    ]

    for path in (
        preferred_confusion_paths
        + other_confusion_paths
    ):
        loaded = parse_confusion_csv(
            path,
            class_mapping,
        )

        if loaded is None:
            continue

        matrix, labels = loaded

        return {
            "source_type":
                "stored_confusion_matrix",
            "source_path":
                path,
            "count_matrix":
                matrix,
            "labels":
                labels,
        }

    json_paths = sorted(
        run_directory.rglob(
            "*.json"
        ),
        key=lambda path: (
            0
            if "confusion" in path.name.lower()
            else 1,
            str(path),
        ),
    )

    for path in json_paths:
        loaded = parse_confusion_json(
            path,
            class_mapping,
        )

        if loaded is None:
            continue

        matrix, labels = loaded

        return {
            "source_type":
                "stored_confusion_matrix",
            "source_path":
                path,
            "count_matrix":
                matrix,
            "labels":
                labels,
        }

    raise RuntimeError(
        "No stored test predictions or confusion matrix "
        f"could be read from: {run_directory}"
    )


def label_sort_key(
    label: str,
) -> tuple[Any, ...]:
    text = str(
        label
    ).strip()

    lower = text.lower()

    normal_priority = (
        0
        if any(
            token in lower
            for token in [
                "normal",
                "benign",
            ]
        )
        else 1
    )

    try:
        numeric_value = float(
            text
        )

        return (
            normal_priority,
            0,
            numeric_value,
            text,
        )
    except Exception:
        return (
            normal_priority,
            1,
            lower,
            text,
        )


def build_seed_count_matrix(
    run_source: dict[str, Any],
    labels: list[str],
) -> np.ndarray:
    if (
        run_source[
            "source_type"
        ]
        == "stored_predictions"
    ):
        return confusion_matrix(
            run_source[
                "true_labels"
            ],
            run_source[
                "predicted_labels"
            ],
            labels=labels,
        ).astype(
            np.float64
        )

    source_labels = [
        str(value)
        for value in run_source[
            "labels"
        ]
    ]

    source_matrix = np.asarray(
        run_source[
            "count_matrix"
        ],
        dtype=np.float64,
    )

    source_index = {
        label: index
        for index, label
        in enumerate(
            source_labels
        )
    }

    aligned = np.zeros(
        (
            len(labels),
            len(labels),
        ),
        dtype=np.float64,
    )

    for row_index, row_label in enumerate(
        labels
    ):
        if row_label not in source_index:
            continue

        for column_index, column_label in enumerate(
            labels
        ):
            if column_label not in source_index:
                continue

            aligned[
                row_index,
                column_index,
            ] = source_matrix[
                source_index[
                    row_label
                ],
                source_index[
                    column_label
                ],
            ]

    return aligned


def row_normalize_matrix(
    matrix: np.ndarray,
) -> np.ndarray:
    row_totals = matrix.sum(
        axis=1,
        keepdims=True,
    )

    normalized = np.full(
        matrix.shape,
        np.nan,
        dtype=np.float64,
    )

    valid_rows = (
        row_totals[:, 0] > 0
    )

    normalized[
        valid_rows,
        :,
    ] = (
        matrix[
            valid_rows,
            :,
        ]
        / row_totals[
            valid_rows,
            :,
        ]
    )

    return normalized


def build_confusion_sources(
    selected_models: pd.DataFrame,
    run_index: pd.DataFrame,
    run_columns: dict[str, str | None],
    project_root: Path,
    final_root: Path,
) -> tuple[
    dict[str, dict[str, Any]],
    pd.DataFrame,
]:
    candidate_directories = (
        candidate_artifact_directories(
            final_root
        )
    )

    dataset_results: dict[
        str,
        dict[str, Any]
    ] = {}

    inventory_rows: list[
        dict[str, Any]
    ] = []

    for selection_row in (
        selected_models.itertuples(
            index=False
        )
    ):
        dataset_name = str(
            selection_row.dataset
        )

        selected_model = str(
            selection_row.selected_model
        )

        matching = run_index.loc[
            run_index[
                "_dataset_normalized"
            ].eq(dataset_name)
            & run_index[
                "_task_normalized"
            ].eq("multiclass")
            & run_index[
                "_model_normalized"
            ].eq(selected_model)
        ].copy()

        matching = matching.sort_values(
            "_seed_normalized",
            kind="stable",
        )

        observed_seeds = sorted(
            int(value)
            for value in matching[
                "_seed_normalized"
            ].unique()
        )

        if len(
            observed_seeds
        ) != EXPECTED_SEED_COUNT:
            raise RuntimeError(
                f"{dataset_name}/{selected_model}: expected "
                f"five seeds, observed {observed_seeds}."
            )

        run_sources: list[
            tuple[int, dict[str, Any]]
        ] = []

        all_labels: set[str] = set()

        for row in matching.to_dict(
            orient="records"
        ):
            seed = int(
                row[
                    "_seed_normalized"
                ]
            )

            run_directory: Path | None = None

            artifact_column = (
                run_columns[
                    "artifact_path"
                ]
            )

            if artifact_column is not None:
                raw_value = row.get(
                    artifact_column
                )

                run_directory = (
                    resolve_existing_path(
                        raw_value,
                        project_root,
                        final_root,
                    )
                )

            if run_directory is None:
                run_directory = (
                    locate_directory_by_tokens(
                        candidates=
                            candidate_directories,
                        dataset_name=
                            dataset_name,
                        model_name=
                            selected_model,
                        seed=seed,
                    )
                )

            run_source = (
                load_run_confusion_source(
                    run_directory=
                        run_directory,
                    dataset_name=
                        dataset_name,
                    model_name=
                        selected_model,
                    seed=seed,
                    project_root=
                        project_root,
                    final_root=
                        final_root,
                )
            )

            if (
                run_source[
                    "source_type"
                ]
                == "stored_predictions"
            ):
                all_labels.update(
                    str(value)
                    for value in run_source[
                        "true_labels"
                    ]
                )

                all_labels.update(
                    str(value)
                    for value in run_source[
                        "predicted_labels"
                    ]
                )
            else:
                all_labels.update(
                    str(value)
                    for value in run_source[
                        "labels"
                    ]
                )

            run_sources.append(
                (
                    seed,
                    run_source,
                )
            )

            inventory_rows.append({
                "dataset":
                    dataset_name,
                "task_mode":
                    "multiclass",
                "selected_model":
                    selected_model,
                "seed":
                    seed,
                "source_type":
                    run_source[
                        "source_type"
                    ],
                "source_path":
                    str(
                        run_source[
                            "source_path"
                        ]
                    ),
                "source_sha256":
                    sha256_file(
                        Path(
                            run_source[
                                "source_path"
                            ]
                        )
                    ),
            })

        labels = sorted(
            all_labels,
            key=label_sort_key,
        )

        numeric_label_pattern = re.compile(
            r"^[+-]?(?:\d+|\d+\.0+)$"
        )

        if (
            dataset_name != "CICIDS"
            and any(
                numeric_label_pattern.fullmatch(
                    str(label).strip()
                )
                for label in labels
            )
        ):
            raise RuntimeError(
                f"{dataset_name}: one or more class labels "
                "remain numeric after semantic mapping."
            )

        if len(labels) < 2:
            raise RuntimeError(
                f"{dataset_name}: fewer than two classes "
                "were discovered."
            )

        normalized_matrices: list[
            np.ndarray
        ] = []

        count_matrices: list[
            np.ndarray
        ] = []

        for seed, run_source in run_sources:
            count_matrix = (
                build_seed_count_matrix(
                    run_source,
                    labels,
                )
            )

            if (
                count_matrix.sum()
                <= 0
            ):
                raise RuntimeError(
                    f"{dataset_name}/seed={seed}: "
                    "empty confusion matrix."
                )

            normalized_matrix = (
                row_normalize_matrix(
                    count_matrix
                )
            )

            count_matrices.append(
                count_matrix
            )

            normalized_matrices.append(
                normalized_matrix
            )

        stack = np.stack(
            normalized_matrices,
            axis=0,
        )

        valid_cell_counts = np.sum(
            np.isfinite(
                stack
            ),
            axis=0,
        )

        mean_matrix = (
            np.nanmean(
                stack,
                axis=0,
            )
            * 100.0
        )

        std_matrix = (
            np.nanstd(
                stack,
                axis=0,
                ddof=1,
            )
            * 100.0
        )

        std_matrix[
            valid_cell_counts < 2
        ] = 0.0

        pooled_counts = np.sum(
            np.stack(
                count_matrices,
                axis=0,
            ),
            axis=0,
        )

        dataset_results[
            dataset_name
        ] = {
            "selected_model":
                selected_model,
            "labels":
                labels,
            "display_labels":
                display_labels_for_dataset(
                    dataset_name,
                    labels,
                ),
            "mean_percentage":
                mean_matrix,
            "std_percentage":
                std_matrix,
            "valid_seed_counts":
                valid_cell_counts,
            "pooled_counts":
                pooled_counts,
            "seed_count":
                len(
                    normalized_matrices
                ),
        }

    return (
        dataset_results,
        pd.DataFrame(
            inventory_rows
        ),
    )



def display_labels_for_dataset(
    dataset_name: str,
    labels: list[str],
) -> list[str]:
    """
    Return publication-only class labels.

    These labels never participate in confusion-matrix
    construction or matrix alignment.
    """
    if dataset_name == "CICIDS":
        expected_internal_labels = [
            "0",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
        ]

        observed_internal_labels = [
            str(label).strip()
            for label in labels
        ]

        if observed_internal_labels != expected_internal_labels:
            raise RuntimeError(
                "CICIDS internal label order differs from the "
                "verified 0--6 encoding: "
                f"{observed_internal_labels}"
            )

        return [
            "Benign",
            "DoS",
            "PortScan",
            "Web Attack",
            "Bot",
            "FTP-Patator",
            "SSH-Patator",
        ]

    exact_replacements = {
        "normal or benign":
            "Normal/Benign",
        "bruteforce":
            "Brute force",
        "ddos http":
            "DDoS-HTTP",
        "ddos icmp":
            "DDoS-ICMP",
        "ddos tcp":
            "DDoS-TCP",
        "ddos udp":
            "DDoS-UDP",
        "port scanning":
            "Port\nScanning",
        "sql injection":
            "SQL\nInjection",
        "false data injection":
            "False data\ninjection",
        "generic scanning":
            "Generic\nscanning",
        "mqtt cloud broker subscription":
            "MQTT cloud broker\nsubscription",
        "scanning vulnerability":
            "Scanning\nvulnerability",
    }

    display_labels: list[str] = []

    for label in labels:
        normalized = re.sub(
            r"\s+",
            " ",
            str(label)
            .strip()
            .replace("_", " "),
        )

        replacement = exact_replacements.get(
            normalized.lower()
        )

        if replacement is not None:
            display_labels.append(
                replacement
            )
            continue

        wrapped = textwrap.wrap(
            normalized,
            width=17,
            break_long_words=False,
            break_on_hyphens=False,
        )

        if not wrapped:
            wrapped = [
                normalized
            ]

        if len(wrapped) > 2:
            wrapped = [
                wrapped[0],
                " ".join(
                    wrapped[1:]
                ),
            ]

        display_labels.append(
            "\n".join(
                wrapped
            )
        )

    if len(display_labels) != len(labels):
        raise RuntimeError(
            "Display-label count differs from matrix-label count."
        )

    return display_labels

def annotation_font_size(
    class_count: int,
) -> float:
    if class_count <= 5:
        return 10.5

    if class_count <= 8:
        return 8.5

    if class_count <= 12:
        return 6.7

    return 5.2


def tick_font_size(
    class_count: int,
) -> float:
    if class_count <= 5:
        return TICK_FONT - 1

    if class_count <= 8:
        return TICK_FONT - 3

    if class_count <= 12:
        return TICK_FONT - 5

    return max(
        6.0,
        TICK_FONT - 7,
    )


def format_cell_value(
    value: float,
) -> str:
    if value >= 99.95:
        return "100"

    if value < 0.05:
        return "0"

    return f"{value:.1f}"



def generate_individual_confusion_figures(
    dataset_results: dict[
        str,
        dict[str, Any],
    ],
    figure_directory: Path,
) -> dict[str, Any]:
    """
    Generate one independent confusion-matrix figure per
    dataset. Each figure has its own title, axis labels,
    semantic class labels, and color bar.
    """
    set_publication_style()

    plt.rcParams[
        "savefig.transparent"
    ] = False

    plt.rcParams[
        "figure.facecolor"
    ] = "#FFFFFF"

    plt.rcParams[
        "axes.facecolor"
    ] = "#FFFFFF"

    plt.rcParams[
        "savefig.facecolor"
    ] = "#FFFFFF"

    color_map = (
        LinearSegmentedColormap.from_list(
            "publication_white_blue_individual",
            [
                "#FFFFFF",
                "#D9ECFF",
                "#8CBFE8",
                "#377EB8",
                "#08306B",
            ],
        )
    )

    file_stems = {
        "CICIDS":
            "fig_08a_cicids_multiclass_confusion_matrix",
        "Edge":
            "fig_08b_edge_iiotset_multiclass_confusion_matrix",
        "MQTT":
            "fig_08c_mqtt_iot_ids2020_multiclass_confusion_matrix",
        "X_IIOTID":
            "fig_08d_x_iiotid_multiclass_confusion_matrix",
    }

    figure_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_manifest: dict[
        str,
        Any,
    ] = {}

    for dataset_name in DATASET_ORDER:
        result = dataset_results[
            dataset_name
        ]

        labels = [
            str(value)
            for value in result[
                "labels"
            ]
        ]

        display_labels = result.get(
            "display_labels"
        )

        if (
                display_labels is None
                or len(display_labels) != len(labels)
        ):
            display_labels = display_labels_for_dataset(
                dataset_name,
                labels,
            )

        display_labels = [
            str(value)
            for value in display_labels
        ]

        matrix = np.asarray(
            result[
                "mean_percentage"
            ],
            dtype=np.float64,
        )

        class_count = len(
            labels
        )

        if matrix.shape != (
            class_count,
            class_count,
        ):
            raise RuntimeError(
                f"{dataset_name}: matrix shape "
                f"{matrix.shape} does not match "
                f"{class_count} class labels."
            )

        if not np.isfinite(
            matrix
        ).all():
            raise RuntimeError(
                f"{dataset_name}: non-finite confusion "
                "matrix values detected."
            )

        figure_width = (
            10.8
            if class_count <= 7
            else 11.6
        )

        figure_height = (
            8.7
            if class_count <= 7
            else 9.2
        )

        figure, axis = plt.subplots(
            nrows=1,
            ncols=1,
            figsize=(
                figure_width,
                figure_height,
            ),
            facecolor="#FFFFFF",
            constrained_layout=True,
        )

        figure.patch.set_facecolor(
            "#FFFFFF"
        )

        figure.patch.set_alpha(
            1.0
        )

        axis.set_facecolor(
            "#FFFFFF"
        )

        image_artist = axis.imshow(
            matrix,
            cmap=color_map,
            vmin=0.0,
            vmax=100.0,
            interpolation="nearest",
            aspect="equal",
        )

        positions = np.arange(
            class_count
        )

        axis.set_xticks(
            positions
        )

        axis.set_yticks(
            positions
        )

        tick_size = max(
            9.0,
            tick_font_size(
                class_count
            ) - 1.0,
        )

        axis.set_xticklabels(
            display_labels,
            rotation=35,
            ha="right",
            rotation_mode="anchor",
            fontsize=tick_size,
            color="#000000",
        )

        axis.set_yticklabels(
            display_labels,
            fontsize=tick_size,
            color="#000000",
        )

        axis.tick_params(
            axis="x",
            which="major",
            pad=5,
            colors="#000000",
            labelcolor="#000000",
            length=3.0,
            width=0.8,
        )

        axis.tick_params(
            axis="y",
            which="major",
            pad=4,
            colors="#000000",
            labelcolor="#000000",
            length=3.0,
            width=0.8,
        )

        axis.set_xlabel(
            "Predicted Class",
            fontsize=LABEL_FONT,
            color="#000000",
            labelpad=10,
        )

        axis.set_ylabel(
            "True Class",
            fontsize=LABEL_FONT,
            color="#000000",
            labelpad=10,
        )

        display_model_name = (
            "Random Forest"
            if result["selected_model"] == "RandomForest"
            else result["selected_model"]
        )

        axis.set_title(
            (
                f"{pretty_dataset_name(dataset_name)}\n"
                f"Highest Observed Mean: {display_model_name}"
            ),
            fontsize=TITLE_FONT,
            color="#000000",
            pad=12,
        )

        cell_font = max(
            7.0,
            annotation_font_size(
                class_count
            ),
        )

        for row_index in range(
            class_count
        ):
            for column_index in range(
                class_count
            ):
                value = float(
                    matrix[
                        row_index,
                        column_index,
                    ]
                )

                text_color = (
                    "#FFFFFF"
                    if value >= 55.0
                    else "#000000"
                )

                axis.text(
                    column_index,
                    row_index,
                    format_cell_value(
                        value
                    ),
                    ha="center",
                    va="center",
                    fontsize=cell_font,
                    color=text_color,
                )

        axis.set_xlim(
            -0.5,
            class_count - 0.5,
        )

        axis.set_ylim(
            class_count - 0.5,
            -0.5,
        )

        axis.grid(
            False
        )

        apply_standard_axis_finish(
            axis
        )

        colorbar = figure.colorbar(
            image_artist,
            ax=axis,
            fraction=0.047,
            pad=0.045,
            ticks=[
                0,
                20,
                40,
                60,
                80,
                100,
            ],
        )

        colorbar.set_label(
            "Mean Row-Normalized Rate (%)",
            fontsize=LABEL_FONT - 1,
            color="#000000",
            labelpad=10,
        )

        colorbar.ax.tick_params(
            labelsize=TICK_FONT - 2,
            colors="#000000",
            labelcolor="#000000",
        )

        colorbar.outline.set_edgecolor(
            "#000000"
        )

        colorbar.outline.set_linewidth(
            0.8
        )

        figure.canvas.draw()

        renderer = (
            figure.canvas.get_renderer()
        )

        axis_box = axis.get_window_extent(
            renderer=renderer
        )

        title_box = (
            axis.title.get_window_extent(
                renderer=renderer
            )
        )

        x_label_box = (
            axis.xaxis.label.get_window_extent(
                renderer=renderer
            )
        )

        y_label_box = (
            axis.yaxis.label.get_window_extent(
                renderer=renderer
            )
        )

        if title_box.overlaps(
            axis_box
        ):
            # A title may touch the axes boundary visually,
            # but it must remain outside the heatmap area.
            if title_box.y0 < axis_box.y1:
                raise RuntimeError(
                    f"{dataset_name}: title overlaps "
                    "the confusion matrix."
                )

        if x_label_box.y1 >= axis_box.y0:
            raise RuntimeError(
                f"{dataset_name}: x-axis title overlaps "
                "the confusion matrix."
            )

        if y_label_box.x1 >= axis_box.x0:
            raise RuntimeError(
                f"{dataset_name}: y-axis title overlaps "
                "the confusion matrix."
            )

        file_stem = file_stems[
            dataset_name
        ]

        png_path = (
            figure_directory
            / f"{file_stem}.png"
        )

        pdf_path = (
            figure_directory
            / f"{file_stem}.pdf"
        )

        figure.savefig(
            png_path,
            dpi=PUB_DPI,
            bbox_inches="tight",
            pad_inches=0.05,
            facecolor="#FFFFFF",
            edgecolor="#FFFFFF",
            transparent=False,
        )

        figure.savefig(
            pdf_path,
            bbox_inches="tight",
            pad_inches=0.05,
            facecolor="#FFFFFF",
            edgecolor="#FFFFFF",
            transparent=False,
        )

        plt.close(
            figure
        )

        if not png_path.exists():
            raise RuntimeError(
                f"{dataset_name}: PNG was not generated."
            )

        if not pdf_path.exists():
            raise RuntimeError(
                f"{dataset_name}: PDF was not generated."
            )

        with Image.open(
            png_path
        ) as image:
            width, height = image.size

            dpi = image.info.get(
                "dpi",
                (None, None),
            )

            if image.mode in {
                "RGBA",
                "LA",
            }:
                alpha_channel = (
                    image.getchannel(
                        "A"
                    )
                )

                _, alpha_maximum = (
                    alpha_channel.getextrema()
                )

                if alpha_maximum == 0:
                    raise RuntimeError(
                        f"{dataset_name}: PNG is "
                        "fully transparent."
                    )

        if width < 4500:
            raise RuntimeError(
                f"{dataset_name}: PNG width is "
                f"unexpectedly low: {width}."
            )

        if height < 4000:
            raise RuntimeError(
                f"{dataset_name}: PNG height is "
                f"unexpectedly low: {height}."
            )

        if (
            dpi[0] is None
            or dpi[1] is None
            or float(dpi[0]) < 590
            or float(dpi[1]) < 590
        ):
            raise RuntimeError(
                f"{dataset_name}: PNG DPI is not "
                f"approximately 600: {dpi}."
            )

        output_manifest[
            dataset_name
        ] = {
            "selected_model":
                result[
                    "selected_model"
                ],
            "class_count":
                class_count,
            "internal_labels":
                labels,
            "display_labels":
                display_labels,
            "png_path":
                str(
                    png_path
                ),
            "pdf_path":
                str(
                    pdf_path
                ),
            "png_width":
                int(
                    width
                ),
            "png_height":
                int(
                    height
                ),
            "png_dpi_x":
                float(
                    dpi[0]
                ),
            "png_dpi_y":
                float(
                    dpi[1]
                ),
            "png_sha256":
                sha256_file(
                    png_path
                ),
            "pdf_sha256":
                sha256_file(
                    pdf_path
                ),
        }

    return output_manifest

def generate_figure(
    dataset_results: dict[
        str,
        dict[str, Any]
    ],
    png_path: Path,
    pdf_path: Path,
) -> dict[str, Any]:
    set_publication_style()

    # Explicitly override any transparency inherited from the
    # publication style or Matplotlib environment.
    plt.rcParams["savefig.transparent"] = False
    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"

    color_map = (
        LinearSegmentedColormap.from_list(
            "publication_white_blue",
            [
                "#FFFFFF",
                "#D9ECFF",
                "#8CBFE8",
                "#377EB8",
                "#08306B",
            ],
        )
    )

    figure, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(20.5, 15.5),
        facecolor="#FFFFFF",
    )

    figure.patch.set_facecolor(
        "#FFFFFF"
    )
    figure.patch.set_alpha(
        1.0
    )

    image_artist = None

    for panel_index, (
        axis,
        dataset_name,
    ) in enumerate(
        zip(
            axes.flat,
            DATASET_ORDER,
        )
    ):
        column_index = (
            panel_index % 2
        )
        result = dataset_results[
            dataset_name
        ]

        labels = result[
            "labels"
        ]

        display_labels = result[
            "display_labels"
        ]

        if len(display_labels) != len(labels):
            raise RuntimeError(
                f"{dataset_name}: display-label count mismatch."
            )

        matrix = result[
            "mean_percentage"
        ]

        class_count = len(
            labels
        )

        axis.set_facecolor(
            "#FFFFFF"
        )

        image_artist = axis.imshow(
            matrix,
            cmap=color_map,
            vmin=0.0,
            vmax=100.0,
            interpolation="nearest",
            aspect="auto",
        )

        axis.set_xticks(
            np.arange(
                class_count
            )
        )

        axis.set_yticks(
            np.arange(
                class_count
            )
        )

        tick_size = max(
            8.0,
            tick_font_size(
                class_count
            ) - 2.0,
        )

        axis.set_xticklabels(
            display_labels,
            rotation=35,
            ha="right",
            rotation_mode="anchor",
            fontsize=tick_size,
            color="#000000",
        )

        axis.set_yticklabels(
            display_labels,
            fontsize=tick_size,
            color="#000000",
        )

        axis.tick_params(
            axis="both",
            which="major",
            colors="#000000",
            labelcolor="#000000",
            length=3.0,
            width=0.8,
        )

        axis.tick_params(
            axis="x",
            pad=4,
        )

        axis.tick_params(
            axis="y",
            pad=3,
        )

        # A single figure-level x-axis title is used below
        # the complete 2 x 2 panel grid. Panel-level titles
        # would be displaced inconsistently by rotated semantic
        # class labels.
        axis.set_xlabel("")

        if column_index == 0:
            axis.set_ylabel(
                "True Class",
                fontsize=LABEL_FONT - 1,
                color="#000000",
                labelpad=7,
            )
        else:
            axis.set_ylabel("")

        display_model_name = (
            "Random Forest"
            if result["selected_model"] == "RandomForest"
            else result["selected_model"]
        )

        axis.set_title(
            (
                f"{pretty_dataset_name(dataset_name)}\n"
                f"Highest Observed Mean: {display_model_name}"
            ),
            fontsize=LABEL_FONT,
            color="#000000",
            pad=10,
        )

        cell_font = annotation_font_size(
            class_count
        )

        for row_index in range(
            class_count
        ):
            for column_index in range(
                class_count
            ):
                value = float(
                    matrix[
                        row_index,
                        column_index,
                    ]
                )

                text_color = (
                    "#FFFFFF"
                    if value >= 55.0
                    else "#000000"
                )

                axis.text(
                    column_index,
                    row_index,
                    format_cell_value(
                        value
                    ),
                    ha="center",
                    va="center",
                    fontsize=cell_font,
                    color=text_color,
                )

        axis.set_xlim(
            -0.5,
            class_count - 0.5,
        )

        axis.set_ylim(
            class_count - 0.5,
            -0.5,
        )

        axis.grid(
            False
        )

        apply_standard_axis_finish(
            axis
        )

    if image_artist is None:
        raise RuntimeError(
            "Confusion-matrix image artist was not created."
        )

    title_artist = figure.suptitle(
        "Five-Seed Multiclass Confusion Matrices",
        fontsize=TITLE_FONT,
        color="#000000",
        x=0.5,
        y=0.990,
        ha="center",
        va="top",
    )

    colorbar_axis = figure.add_axes(
        [
            0.936,
            0.255,
            0.018,
            0.605,
        ]
    )

    colorbar = figure.colorbar(
        image_artist,
        cax=colorbar_axis,
        ticks=[
            0,
            20,
            40,
            60,
            80,
            100,
        ],
    )

    colorbar.set_label(
        "Mean Row-Normalized Rate (%)",
        fontsize=LABEL_FONT - 1,
        color="#000000",
        labelpad=10,
    )

    colorbar.ax.tick_params(
        labelsize=TICK_FONT - 2,
        colors="#000000",
        labelcolor="#000000",
    )

    colorbar.outline.set_edgecolor(
        "#000000"
    )

    colorbar.outline.set_linewidth(
        0.8
    )

    x_axis_title_artist = figure.text(
        0.5,
        0.090,
        "Predicted Class",
        ha="center",
        va="center",
        fontsize=LABEL_FONT - 1,
        color="#000000",
    )

    note_artist = figure.text(
        0.5,
        0.006,
        (
            "Cells report the mean row-normalized percentage "
            "across five independently seeded held-out test splits.\n"
            "Values summarize class-conditional prediction behavior; "
            "they are not pooled sample counts.\n"
            "CICIDS uses the verified semantic mapping: Benign, DoS, "
            "PortScan, Web Attack, Bot, FTP-Patator, and SSH-Patator."
        ),
        ha="center",
        va="bottom",
        fontsize=ANNOT_FONT,
        color="#000000",
        linespacing=1.13,
    )

    figure.subplots_adjust(
        left=0.085,
        right=0.895,
        bottom=0.270,
        top=0.925,
        wspace=0.48,
        hspace=0.36,
    )

    figure.canvas.draw()

    renderer = figure.canvas.get_renderer()
    inverse = figure.transFigure.inverted()

    title_box = (
        title_artist.get_window_extent(
            renderer=renderer
        )
        .transformed(
            inverse
        )
    )

    note_box = (
        note_artist.get_window_extent(
            renderer=renderer
        )
        .transformed(
            inverse
        )
    )

    x_axis_title_box = (
        x_axis_title_artist.get_window_extent(
            renderer=renderer
        )
        .transformed(
            inverse
        )
    )

    def boxes_overlap(
        first_box: Any,
        second_box: Any,
        padding: float = 0.004,
    ) -> bool:
        return not (
            first_box.x1 + padding
            <= second_box.x0
            or second_box.x1 + padding
            <= first_box.x0
            or first_box.y1 + padding
            <= second_box.y0
            or second_box.y1 + padding
            <= first_box.y0
        )

    for column_index, axis in enumerate(
        axes[0, :]
    ):
        panel_title_box = (
            axis.title.get_window_extent(
                renderer=renderer
            )
            .transformed(
                inverse
            )
        )

        if boxes_overlap(
            title_box,
            panel_title_box,
        ):
            raise RuntimeError(
                "Main title overlaps a top-row panel title "
                f"at column {column_index}."
            )

    # The methodological note must remain fully below the
    # shared figure-level x-axis title.
    if (
        note_box.y1 + 0.008
        >= x_axis_title_box.y0
    ):
        raise RuntimeError(
            "The shared Predicted Class title overlaps the "
            "methodological note."
        )

    # All rotated semantic tick labels must remain above the
    # shared figure-level x-axis title.
    bottom_tick_boxes = []

    for axis in axes[1, :]:
        for tick_label in axis.get_xticklabels():
            if (
                tick_label.get_visible()
                and tick_label.get_text()
            ):
                bottom_tick_boxes.append(
                    tick_label.get_window_extent(
                        renderer=renderer
                    ).transformed(
                        inverse
                    )
                )

    if not bottom_tick_boxes:
        raise RuntimeError(
            "Could not resolve bottom-row semantic tick labels."
        )

    lowest_tick_label_y = min(
        box.y0
        for box in bottom_tick_boxes
    )

    if (
        x_axis_title_box.y1 + 0.008
        >= lowest_tick_label_y
    ):
        raise RuntimeError(
            "The shared Predicted Class title overlaps the "
            "rotated semantic class labels."
        )

    # Ensure right-column semantic y tick labels do not
    # intrude into the left-column confusion matrices.
    for row_index in range(2):
        left_axis_right = (
            axes[
                row_index,
                0,
            ].get_position().x1
        )

        for tick_label in axes[
            row_index,
            1,
        ].get_yticklabels():
            if (
                not tick_label.get_visible()
                or not tick_label.get_text()
            ):
                continue

            tick_box = (
                tick_label.get_window_extent(
                    renderer=renderer
                )
                .transformed(
                    inverse
                )
            )

            if (
                tick_box.x0
                <= left_axis_right + 0.012
            ):
                raise RuntimeError(
                    "A right-column class label overlaps "
                    f"the left panel in row {row_index}."
                )

    if note_box.y0 < 0.0:
        raise RuntimeError(
            "Figure note extends beyond the bottom boundary."
        )

    if x_axis_title_box.y0 < 0.0:
        raise RuntimeError(
            "The shared Predicted Class title extends beyond "
            "the bottom boundary."
        )

    png_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        png_path,
        dpi=PUB_DPI,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="#FFFFFF",
        edgecolor="#FFFFFF",
        transparent=False,
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="#FFFFFF",
        edgecolor="#FFFFFF",
        transparent=False,
    )

    plt.close(
        figure
    )

    if not png_path.exists():
        raise RuntimeError(
            "Confusion-matrix PNG was not generated."
        )

    if not pdf_path.exists():
        raise RuntimeError(
            "Confusion-matrix PDF was not generated."
        )

    with Image.open(
        png_path
    ) as image:
        width, height = image.size

        dpi = image.info.get(
            "dpi",
            (None, None),
        )

        if image.mode in {
            "RGBA",
            "LA",
        }:
            alpha_channel = image.getchannel(
                "A"
            )

            alpha_minimum, alpha_maximum = (
                alpha_channel.getextrema()
            )

            if alpha_maximum == 0:
                raise RuntimeError(
                    "Generated PNG is fully transparent."
                )

    if width < 8500:
        raise RuntimeError(
            f"PNG width is unexpectedly low: {width}."
        )

    if height < 6500:
        raise RuntimeError(
            f"PNG height is unexpectedly low: {height}."
        )

    if (
        dpi[0] is None
        or dpi[1] is None
        or float(dpi[0]) < 590
        or float(dpi[1]) < 590
    ):
        raise RuntimeError(
            "Generated PNG DPI is not approximately 600: "
            f"{dpi}"
        )

    return {
        "png_width":
            int(width),
        "png_height":
            int(height),
        "png_dpi_x":
            float(dpi[0]),
        "png_dpi_y":
            float(dpi[1]),
        "png_sha256":
            sha256_file(
                png_path
            ),
        "pdf_sha256":
            sha256_file(
                pdf_path
            ),
    }


def build_long_source_table(
    dataset_results: dict[
        str,
        dict[str, Any]
    ],
) -> pd.DataFrame:
    rows: list[
        dict[str, Any]
    ] = []

    for dataset_name in DATASET_ORDER:
        result = dataset_results[
            dataset_name
        ]

        labels = result[
            "labels"
        ]

        mean_matrix = result[
            "mean_percentage"
        ]

        std_matrix = result[
            "std_percentage"
        ]

        valid_seed_counts = result[
            "valid_seed_counts"
        ]

        pooled_counts = result[
            "pooled_counts"
        ]

        for row_index, true_label in enumerate(
            labels
        ):
            for (
                column_index,
                predicted_label,
            ) in enumerate(
                labels
            ):
                rows.append({
                    "dataset":
                        dataset_name,
                    "task_mode":
                        "multiclass",
                    "selected_model":
                        result[
                            "selected_model"
                        ],
                    "true_class":
                        true_label,
                    "predicted_class":
                        predicted_label,
                    "mean_row_normalized_percent":
                        float(
                            mean_matrix[
                                row_index,
                                column_index,
                            ]
                        ),
                    "std_row_normalized_percent":
                        float(
                            std_matrix[
                                row_index,
                                column_index,
                            ]
                        ),
                    "contributing_seed_count":
                        int(
                            valid_seed_counts[
                                row_index,
                                column_index,
                            ]
                        ),
                    "pooled_count_for_reference":
                        int(
                            pooled_counts[
                                row_index,
                                column_index,
                            ]
                        ),
                })

    return pd.DataFrame(
        rows
    )


def main() -> int:
    args = parse_args()

    config = load_config(
        args.config
    )

    project_root = Path.cwd()

    artifact_root = Path(
        config["paths"][
            "artifact_dir"
        ]
    )

    output_root = Path(
        config["paths"][
            "output_dir"
        ]
    )

    primary_lock_path = (
        artifact_root
        / "manifests"
        / "locked_final_configurations.json"
    )

    evaluation_audit_path = (
        output_root
        / "audits"
        / "final_evaluation_integrity_summary.json"
    )

    style_lock_path = (
        artifact_root
        / "manifests"
        / "visual_style"
        / "locked_publication_visual_style.json"
    )

    _, primary_lock_sha256 = (
        verify_primary_lock(
            primary_lock_path
        )
    )

    verify_evaluation_audit(
        evaluation_audit_path
    )

    style_manifest = verify_style_lock(
        style_lock_path
    )

    final_root = (
        output_root
        / "final_results"
        / primary_lock_sha256[:16]
    )

    if not final_root.exists():
        raise FileNotFoundError(
            f"Missing locked final-result root: {final_root}"
        )

    (
        aggregate_path,
        aggregate,
        aggregate_columns,
    ) = discover_aggregate_csv(
        final_root=final_root,
        explicit_path=
            args.aggregate_csv,
    )

    selected_models = (
        select_best_multiclass_models(
            aggregate,
            aggregate_columns,
        )
    )

    (
        run_index_path,
        run_index,
        run_columns,
    ) = discover_run_index_csv(
        final_root=final_root,
        explicit_path=
            args.run_index_csv,
    )

    (
        dataset_results,
        artifact_inventory,
    ) = build_confusion_sources(
        selected_models=
            selected_models,
        run_index=run_index,
        run_columns=run_columns,
        project_root=project_root,
        final_root=final_root,
    )

    figure_directory = (
        output_root
        / "manuscript_ready"
        / "figures"
    )

    source_directory = (
        output_root
        / "manuscript_ready"
        / "source_data"
    )

    manifest_directory = (
        output_root
        / "manuscript_ready"
        / "manifests"
    )

    for directory in [
        figure_directory,
        source_directory,
        manifest_directory,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    png_path = (
        figure_directory
        / "fig_08_multiclass_confusion_matrices.png"
    )

    pdf_path = (
        figure_directory
        / "fig_08_multiclass_confusion_matrices.pdf"
    )

    source_data_path = (
        source_directory
        / "fig_08_multiclass_confusion_matrices_source.csv"
    )

    selected_models_path = (
        source_directory
        / "fig_08_selected_multiclass_models.csv"
    )

    inventory_path = (
        source_directory
        / "fig_08_confusion_artifact_inventory.csv"
    )

    manifest_path = (
        manifest_directory
        / "fig_08_multiclass_confusion_matrices_manifest.json"
    )

    long_source = build_long_source_table(
        dataset_results
    )

    long_source.to_csv(
        source_data_path,
        index=False,
    )

    selected_models.to_csv(
        selected_models_path,
        index=False,
    )

    artifact_inventory.to_csv(
        inventory_path,
        index=False,
    )

    individual_rendering = (
        generate_individual_confusion_figures(
            dataset_results=
                dataset_results,
            figure_directory=
                figure_directory,
        )
    )

    individual_manifest_path = (
        manifest_directory
        / "fig_08_individual_multiclass_confusion_matrices_manifest.json"
    )

    individual_manifest = {
        "generated_utc":
            utc_now(),
        "figure_identity":
            "individual_five_seed_multiclass_confusion_matrices",
        "dataset_count":
            len(
                individual_rendering
            ),
        "aggregation": (
            "row-normalize each seed-specific confusion "
            "matrix independently, then compute the "
            "cell-wise mean across five seeds"
        ),
        "training_performed":
            False,
        "retuning_performed":
            False,
        "new_test_inference_performed":
            False,
        "publication_dpi":
            PUB_DPI,
        "outputs":
            individual_rendering,
        "all_checks_passed":
            True,
    }

    individual_manifest_path.write_text(
        json.dumps(
            individual_manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(
        "\nIndividual confusion-matrix figures generated:"
    )

    for (
        dataset_name,
        output_details,
    ) in individual_rendering.items():
        print(
            f"{pretty_dataset_name(dataset_name)}:"
        )
        print(
            f"  PNG: "
            f"{output_details['png_path']}"
        )
        print(
            f"  PDF: "
            f"{output_details['pdf_path']}"
        )

    print(
        f"Individual manifest: "
        f"{individual_manifest_path}"
    )

    rendering = generate_figure(
        dataset_results=
            dataset_results,
        png_path=png_path,
        pdf_path=pdf_path,
    )

    class_summary = {
        dataset_name: {
            "selected_model":
                dataset_results[
                    dataset_name
                ][
                    "selected_model"
                ],
            "class_count":
                len(
                    dataset_results[
                        dataset_name
                    ][
                        "labels"
                    ]
                ),
            "class_labels":
                dataset_results[
                    dataset_name
                ][
                    "labels"
                ],
            "seed_count":
                dataset_results[
                    dataset_name
                ][
                    "seed_count"
                ],
        }
        for dataset_name in DATASET_ORDER
    }

    manifest = {
        "generated_utc":
            utc_now(),
        "figure_identity":
            "five_seed_multiclass_confusion_matrices",
        "primary_configuration_lock_sha256":
            primary_lock_sha256,
        "publication_style_lock_sha256":
            style_manifest[
                "style_lock_sha256"
            ],
        "aggregate_result_path":
            str(
                aggregate_path
            ),
        "aggregate_result_sha256":
            sha256_file(
                aggregate_path
            ),
        "run_index_path":
            str(
                run_index_path
            ),
        "run_index_sha256":
            sha256_file(
                run_index_path
            ),
        "selected_models":
            EXPECTED_BEST_MODELS,
        "selected_model_basis": (
            "highest locked five-seed mean test Macro-F1 "
            "within each dataset's complete evaluated model set; "
            "reporting choice only, with no retuning"
        ),
        "aggregation": (
            "row-normalize each seed-specific confusion "
            "matrix independently, then compute the cell-wise "
            "mean across five seeds"
        ),
        "dataset_summary":
            class_summary,
        "artifact_inventory_rows":
            len(
                artifact_inventory
            ),
        "source_data_rows":
            len(
                long_source
            ),
        "training_performed":
            False,
        "retuning_performed":
            False,
        "new_test_inference_performed":
            False,
        "stored_test_predictions_or_confusion_matrices_accessed":
            True,
        "test_artifacts_used_for_configuration_selection":
            False,
        "font_family":
            "Times New Roman",
        "publication_dpi":
            PUB_DPI,
        "png_path":
            str(
                png_path
            ),
        "pdf_path":
            str(
                pdf_path
            ),
        "source_data_path":
            str(
                source_data_path
            ),
        "selected_models_path":
            str(
                selected_models_path
            ),
        "artifact_inventory_path":
            str(
                inventory_path
            ),
        **rendering,
        "all_checks_passed":
            True,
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
        "\nSelected multiclass models:\n"
    )

    print(
        selected_models.to_string(
            index=False
        )
    )

    print(
        "\nDiscovered class counts:\n"
    )

    for dataset_name in DATASET_ORDER:
        result = dataset_results[
            dataset_name
        ]

        print(
            f"{pretty_dataset_name(dataset_name)}: "
            f"{len(result['labels'])} classes, "
            f"model={result['selected_model']}, "
            f"seeds={result['seed_count']}"
        )

    print(
        "\nMulticlass confusion-matrix figure generated."
    )

    print(
        f"Stored test artifacts verified: "
        f"{len(artifact_inventory)}"
    )

    print(
        "Training performed: False"
    )

    print(
        "Retuning performed: False"
    )

    print(
        "New test inference performed: False"
    )

    print(
        "Stored test artifacts used only for reporting: True"
    )

    print(
        f"PNG resolution: "
        f"{rendering['png_width']} x "
        f"{rendering['png_height']}"
    )

    print(
        f"PNG DPI: "
        f"{rendering['png_dpi_x']:.2f} x "
        f"{rendering['png_dpi_y']:.2f}"
    )

    print(
        f"Saved PNG: {png_path}"
    )

    print(
        f"Saved PDF: {pdf_path}"
    )

    print(
        f"Saved source data: {source_data_path}"
    )

    print(
        f"Saved selected models: {selected_models_path}"
    )

    print(
        f"Saved artifact inventory: {inventory_path}"
    )

    print(
        f"Saved manifest: {manifest_path}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )