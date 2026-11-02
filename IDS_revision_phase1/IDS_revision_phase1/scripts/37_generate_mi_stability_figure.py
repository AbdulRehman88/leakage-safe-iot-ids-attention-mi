from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from ids_revision.reporting.publication_style import (
    LABEL_FONT,
    LEGEND_FONT,
    MODEL_COLORS,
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

TASK_ORDER = [
    "binary",
    "multiclass",
]

MI_MODEL_ORDER = [
    "SHAT+MI",
    "SHAT+CA+MI",
]

MARKERS = {
    "SHAT+MI": "^",
    "SHAT+CA+MI": "P",
}

LINE_STYLES = {
    "SHAT+MI": "--",
    "SHAT+CA+MI": ":",
}

DATASET_ALIASES = [
    "dataset",
    "dataset_name",
]

TASK_ALIASES = [
    "task_mode",
    "task",
    "classification_task",
]

POLICY_ALIASES = [
    "policy",
    "split_policy",
    "evaluation_policy",
    "preprocessing_policy",
]

MODEL_ALIASES = [
    "display_model_name",
    "model_name",
    "variant",
    "architecture",
    "model",
]

EFFECTIVE_K_ALIASES = [
    "effective_k",
    "effective_top_k",
    "selected_feature_count",
    "selected_features",
    "top_k",
    "k",
]

REQUESTED_K_ALIASES = [
    "requested_k",
    "requested_top_k",
    "mi_k",
]

MEAN_JACCARD_ALIASES = [
    "mean_pairwise_jaccard",
    "pairwise_jaccard_mean",
    "jaccard_mean",
    "mean_jaccard",
    "feature_set_jaccard_mean",
]

STD_JACCARD_ALIASES = [
    "std_pairwise_jaccard",
    "pairwise_jaccard_std",
    "jaccard_std",
    "std_jaccard",
    "feature_set_jaccard_std",
]

RAW_JACCARD_ALIASES = [
    "pairwise_jaccard",
    "jaccard_similarity",
    "jaccard",
]

SEED_COUNT_ALIASES = [
    "seed_count",
    "n_seeds",
    "number_of_seeds",
]

PAIR_COUNT_ALIASES = [
    "pair_count",
    "seed_pair_count",
    "n_pairs",
    "number_of_pairs",
]

INPUT_FEATURE_COUNT_ALIASES = [
    "input_feature_count",
    "total_feature_count",
    "available_feature_count",
    "feature_count_before_mi",
    "original_feature_count",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a manuscript-ready five-seed mutual-"
            "information feature-selection stability figure."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )

    parser.add_argument(
        "--source-csv",
        default=None,
        help=(
            "Optional explicit MI-stability aggregate or "
            "pairwise-Jaccard CSV. When omitted, the script "
            "discovers the existing diagnostic automatically."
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
    text = str(
        value
    ).strip().lower()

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
    text = str(
        value
    ).strip().lower()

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
    text = str(
        value
    ).strip()

    try:
        return canonical_display_model_name(
            text
        )
    except Exception:
        pass

    compact = re.sub(
        r"[^a-z0-9]+",
        "",
        text.lower(),
    )

    mapping = {
        "shatmi":
            "SHAT+MI",
        "shatcami":
            "SHAT+CA+MI",
        "selfattentionmi":
            "SHAT+MI",
        "crossattentionmi":
            "SHAT+CA+MI",
    }

    if compact in mapping:
        return mapping[
            compact
        ]

    raise ValueError(
        f"Unrecognized MI model name: {value}"
    )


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

    locked_colors = {
        str(key): str(value)
        for key, value
        in manifest[
            "model_colors"
        ].items()
    }

    if locked_colors != MODEL_COLORS:
        raise RuntimeError(
            "Model-color mapping differs from the "
            "publication-style lock."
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


def candidate_source_score(
    path: Path,
    columns: list[str],
) -> int:
    lower_columns = {
        str(column).strip().lower()
        for column in columns
    }

    filename = path.name.lower()
    path_text = str(
        path
    ).lower()

    score = 0

    if "stability" in filename:
        score += 40

    if "jaccard" in filename:
        score += 40

    if "mi" in filename:
        score += 20

    if "feature" in filename:
        score += 10

    if "aggregate" in filename:
        score += 15

    if "summary" in filename:
        score += 10

    if "manuscript_ready" in path_text:
        score -= 100

    if resolve_column(
        lower_columns,
        MEAN_JACCARD_ALIASES,
    ) is not None:
        score += 35

    if resolve_column(
        lower_columns,
        RAW_JACCARD_ALIASES,
    ) is not None:
        score += 25

    if resolve_column(
        lower_columns,
        EFFECTIVE_K_ALIASES,
    ) is not None:
        score += 20

    if resolve_column(
        lower_columns,
        POLICY_ALIASES,
    ) is not None:
        score += 10

    return score


def discover_source_csv(
    output_root: Path,
    explicit_path: str | None,
) -> Path:
    if explicit_path is not None:
        path = Path(
            explicit_path
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Explicit source CSV does not exist: {path}"
            )

        return path

    candidates: list[
        tuple[int, Path]
    ] = []

    for path in output_root.rglob(
        "*.csv"
    ):
        columns = read_csv_header(
            path
        )

        if not columns:
            continue

        dataset_column = resolve_column(
            columns,
            DATASET_ALIASES,
        )

        task_column = resolve_column(
            columns,
            TASK_ALIASES,
        )

        model_column = resolve_column(
            columns,
            MODEL_ALIASES,
        )

        effective_k_column = resolve_column(
            columns,
            EFFECTIVE_K_ALIASES,
        )

        mean_column = resolve_column(
            columns,
            MEAN_JACCARD_ALIASES,
        )

        raw_column = resolve_column(
            columns,
            RAW_JACCARD_ALIASES,
        )

        if (
            dataset_column is None
            or task_column is None
            or model_column is None
            or effective_k_column is None
            or (
                mean_column is None
                and raw_column is None
            )
        ):
            continue

        score = candidate_source_score(
            path,
            columns,
        )

        candidates.append(
            (
                score,
                path,
            )
        )

    if not candidates:
        raise RuntimeError(
            "Could not discover an MI-stability CSV under "
            f"{output_root}. Supply --source-csv explicitly."
        )

    candidates.sort(
        key=lambda item: (
            item[0],
            str(item[1]),
        ),
        reverse=True,
    )

    return candidates[0][1]


def seed_count_from_pair_count(
    pair_count: int,
) -> int | None:
    if pair_count < 1:
        return None

    discriminant = (
        1
        + 8 * pair_count
    )

    root = int(
        math.isqrt(
            discriminant
        )
    )

    if root * root != discriminant:
        return None

    numerator = (
        1 + root
    )

    if numerator % 2 != 0:
        return None

    seed_count = (
        numerator // 2
    )

    if (
        seed_count
        * (
            seed_count - 1
        )
        // 2
        != pair_count
    ):
        return None

    return seed_count


def prepare_aggregate_source(
    frame: pd.DataFrame,
    source_path: Path,
    primary_policy: str,
) -> pd.DataFrame:
    dataset_column = resolve_column(
        frame.columns,
        DATASET_ALIASES,
    )

    task_column = resolve_column(
        frame.columns,
        TASK_ALIASES,
    )

    policy_column = resolve_column(
        frame.columns,
        POLICY_ALIASES,
    )

    model_column = resolve_column(
        frame.columns,
        MODEL_ALIASES,
    )

    effective_k_column = resolve_column(
        frame.columns,
        EFFECTIVE_K_ALIASES,
    )

    requested_k_column = resolve_column(
        frame.columns,
        REQUESTED_K_ALIASES,
    )

    mean_column = resolve_column(
        frame.columns,
        MEAN_JACCARD_ALIASES,
    )

    std_column = resolve_column(
        frame.columns,
        STD_JACCARD_ALIASES,
    )

    seed_count_column = resolve_column(
        frame.columns,
        SEED_COUNT_ALIASES,
    )

    pair_count_column = resolve_column(
        frame.columns,
        PAIR_COUNT_ALIASES,
    )

    input_feature_count_column = resolve_column(
        frame.columns,
        INPUT_FEATURE_COUNT_ALIASES,
    )

    required = {
        "dataset":
            dataset_column,
        "task":
            task_column,
        "model":
            model_column,
        "effective_k":
            effective_k_column,
        "mean_jaccard":
            mean_column,
    }

    missing = [
        name
        for name, column
        in required.items()
        if column is None
    ]

    if missing:
        raise RuntimeError(
            f"{source_path} is missing aggregate columns: "
            f"{missing}"
        )

    working = pd.DataFrame({
        "dataset":
            frame[
                dataset_column
            ],
        "task_mode":
            frame[
                task_column
            ],
        "policy": (
            frame[
                policy_column
            ]
            if policy_column is not None
            else primary_policy
        ),
        "model_name":
            frame[
                model_column
            ],
        "effective_k":
            frame[
                effective_k_column
            ],
        "requested_k": (
            frame[
                requested_k_column
            ]
            if requested_k_column is not None
            else np.nan
        ),
        "mean_pairwise_jaccard":
            frame[
                mean_column
            ],
        "std_pairwise_jaccard": (
            frame[
                std_column
            ]
            if std_column is not None
            else np.nan
        ),
        "seed_count": (
            frame[
                seed_count_column
            ]
            if seed_count_column is not None
            else np.nan
        ),
        "pair_count": (
            frame[
                pair_count_column
            ]
            if pair_count_column is not None
            else np.nan
        ),
        "input_feature_count": (
            frame[
                input_feature_count_column
            ]
            if input_feature_count_column is not None
            else np.nan
        ),
    })

    return working


def prepare_pairwise_source(
    frame: pd.DataFrame,
    source_path: Path,
    primary_policy: str,
) -> pd.DataFrame:
    dataset_column = resolve_column(
        frame.columns,
        DATASET_ALIASES,
    )

    task_column = resolve_column(
        frame.columns,
        TASK_ALIASES,
    )

    policy_column = resolve_column(
        frame.columns,
        POLICY_ALIASES,
    )

    model_column = resolve_column(
        frame.columns,
        MODEL_ALIASES,
    )

    effective_k_column = resolve_column(
        frame.columns,
        EFFECTIVE_K_ALIASES,
    )

    requested_k_column = resolve_column(
        frame.columns,
        REQUESTED_K_ALIASES,
    )

    raw_jaccard_column = resolve_column(
        frame.columns,
        RAW_JACCARD_ALIASES,
    )

    input_feature_count_column = resolve_column(
        frame.columns,
        INPUT_FEATURE_COUNT_ALIASES,
    )

    required = {
        "dataset":
            dataset_column,
        "task":
            task_column,
        "model":
            model_column,
        "effective_k":
            effective_k_column,
        "pairwise_jaccard":
            raw_jaccard_column,
    }

    missing = [
        name
        for name, column
        in required.items()
        if column is None
    ]

    if missing:
        raise RuntimeError(
            f"{source_path} is missing pairwise columns: "
            f"{missing}"
        )

    working = pd.DataFrame({
        "dataset":
            frame[
                dataset_column
            ],
        "task_mode":
            frame[
                task_column
            ],
        "policy": (
            frame[
                policy_column
            ]
            if policy_column is not None
            else primary_policy
        ),
        "model_name":
            frame[
                model_column
            ],
        "effective_k":
            frame[
                effective_k_column
            ],
        "requested_k": (
            frame[
                requested_k_column
            ]
            if requested_k_column is not None
            else np.nan
        ),
        "pairwise_jaccard":
            frame[
                raw_jaccard_column
            ],
        "input_feature_count": (
            frame[
                input_feature_count_column
            ]
            if input_feature_count_column is not None
            else np.nan
        ),
    })

    working[
        "pairwise_jaccard"
    ] = pd.to_numeric(
        working[
            "pairwise_jaccard"
        ],
        errors="raise",
    )

    group_columns = [
        "dataset",
        "task_mode",
        "policy",
        "model_name",
        "effective_k",
    ]

    rows: list[
        dict[str, Any]
    ] = []

    for group_key, group in working.groupby(
        group_columns,
        sort=True,
        dropna=False,
    ):
        (
            dataset_name,
            task_mode,
            policy,
            model_name,
            effective_k,
        ) = group_key

        values = group[
            "pairwise_jaccard"
        ].to_numpy(
            dtype=np.float64
        )

        requested_values = (
            pd.to_numeric(
                group[
                    "requested_k"
                ],
                errors="coerce",
            )
            .dropna()
            .unique()
        )

        input_feature_values = (
            pd.to_numeric(
                group[
                    "input_feature_count"
                ],
                errors="coerce",
            )
            .dropna()
            .unique()
        )

        pair_count = len(
            values
        )

        seed_count = (
            seed_count_from_pair_count(
                pair_count
            )
        )

        rows.append({
            "dataset":
                dataset_name,
            "task_mode":
                task_mode,
            "policy":
                policy,
            "model_name":
                model_name,
            "effective_k":
                effective_k,
            "requested_k": (
                float(
                    requested_values[0]
                )
                if len(
                    requested_values
                ) == 1
                else np.nan
            ),
            "mean_pairwise_jaccard":
                float(
                    np.mean(
                        values
                    )
                ),
            "std_pairwise_jaccard":
                float(
                    np.std(
                        values,
                        ddof=1,
                    )
                )
                if pair_count > 1
                else 0.0,
            "seed_count":
                seed_count,
            "pair_count":
                pair_count,
            "input_feature_count": (
                float(
                    input_feature_values[0]
                )
                if len(
                    input_feature_values
                ) == 1
                else np.nan
            ),
        })

    return pd.DataFrame(
        rows
    )


def load_stability_source(
    source_path: Path,
    primary_policy: str,
) -> tuple[
    pd.DataFrame,
    str,
]:
    frame = pd.read_csv(
        source_path
    )

    if frame.empty:
        raise RuntimeError(
            f"Empty MI-stability source: {source_path}"
        )

    mean_column = resolve_column(
        frame.columns,
        MEAN_JACCARD_ALIASES,
    )

    raw_column = resolve_column(
        frame.columns,
        RAW_JACCARD_ALIASES,
    )

    if mean_column is not None:
        prepared = prepare_aggregate_source(
            frame=frame,
            source_path=source_path,
            primary_policy=
                primary_policy,
        )

        source_mode = (
            "preaggregated_pairwise_jaccard"
        )

    elif raw_column is not None:
        prepared = prepare_pairwise_source(
            frame=frame,
            source_path=source_path,
            primary_policy=
                primary_policy,
        )

        source_mode = (
            "raw_pairwise_jaccard_aggregated_by_script"
        )

    else:
        raise RuntimeError(
            "Source contains neither aggregate nor raw "
            "pairwise-Jaccard values."
        )

    prepared = prepared.copy()

    prepared[
        "dataset"
    ] = prepared[
        "dataset"
    ].map(
        normalize_dataset_name
    )

    prepared[
        "task_mode"
    ] = prepared[
        "task_mode"
    ].map(
        normalize_task_mode
    )

    prepared[
        "model_name"
    ] = prepared[
        "model_name"
    ].map(
        normalize_model_name
    )

    prepared[
        "policy"
    ] = prepared[
        "policy"
    ].astype(
        str
    ).str.strip()

    for column in [
        "effective_k",
        "mean_pairwise_jaccard",
        "std_pairwise_jaccard",
        "seed_count",
        "pair_count",
        "input_feature_count",
    ]:
        prepared[column] = pd.to_numeric(
            prepared[column],
            errors="coerce",
        )

    prepared = prepared.loc[
        prepared[
            "policy"
        ].eq(
            primary_policy
        )
        & prepared[
            "model_name"
        ].isin(
            MI_MODEL_ORDER
        )
        & prepared[
            "dataset"
        ].isin(
            DATASET_ORDER
        )
        & prepared[
            "task_mode"
        ].isin(
            TASK_ORDER
        )
    ].copy()

    if prepared.empty:
        raise RuntimeError(
            "No primary-policy MI-stability rows remain "
            "after normalization and filtering."
        )

    required_numeric = [
        "effective_k",
        "mean_pairwise_jaccard",
    ]

    for column in required_numeric:
        if prepared[
            column
        ].isna().any():
            raise RuntimeError(
                f"Missing values remain in required column: "
                f"{column}"
            )

    prepared[
        "effective_k"
    ] = prepared[
        "effective_k"
    ].astype(int)

    jaccard_values = prepared[
        "mean_pairwise_jaccard"
    ].to_numpy(
        dtype=np.float64
    )

    if (
        not np.isfinite(
            jaccard_values
        ).all()
        or (
            jaccard_values < 0.0
        ).any()
        or (
            jaccard_values > 1.0
        ).any()
    ):
        raise RuntimeError(
            "Mean Jaccard values must be finite and "
            "within [0, 1]."
        )

    standard_deviations = prepared[
        "std_pairwise_jaccard"
    ].to_numpy(
        dtype=np.float64
    )

    invalid_std = (
        np.isfinite(
            standard_deviations
        )
        & (
            standard_deviations < 0.0
        )
    )

    if invalid_std.any():
        raise RuntimeError(
            "Negative Jaccard standard deviations detected."
        )

    # Infer the seed count from pair count when necessary.
    for row_index, row in prepared.iterrows():
        seed_count = row[
            "seed_count"
        ]

        pair_count = row[
            "pair_count"
        ]

        if pd.isna(
            seed_count
        ) and not pd.isna(
            pair_count
        ):
            inferred = seed_count_from_pair_count(
                int(
                    pair_count
                )
            )

            if inferred is not None:
                prepared.at[
                    row_index,
                    "seed_count",
                ] = inferred

    verified_seed_counts = (
        prepared[
            "seed_count"
        ].dropna()
    )

    if verified_seed_counts.empty:
        raise RuntimeError(
            "The source does not provide enough information "
            "to verify the five-seed stability analysis."
        )

    if not verified_seed_counts.eq(
        5
    ).all():
        raise RuntimeError(
            "One or more MI-stability groups do not use "
            "five seeds."
        )

    pair_counts = prepared[
        "pair_count"
    ].dropna()

    if (
        not pair_counts.empty
        and not pair_counts.eq(
            10
        ).all()
    ):
        raise RuntimeError(
            "A five-seed pairwise stability group should "
            "contain 10 unique seed pairs."
        )

    prepared[
        "full_feature_selection"
    ] = (
        prepared[
            "input_feature_count"
        ].notna()
        & prepared[
            "effective_k"
        ].eq(
            prepared[
                "input_feature_count"
            ]
        )
    )

    group_columns = [
        "dataset",
        "task_mode",
        "model_name",
        "effective_k",
    ]

    collapsed_rows: list[
        dict[str, Any]
    ] = []

    for group_key, group in prepared.groupby(
        group_columns,
        sort=True,
    ):
        mean_values = group[
            "mean_pairwise_jaccard"
        ].to_numpy(
            dtype=np.float64
        )

        if (
            len(
                mean_values
            ) > 1
            and not np.allclose(
                mean_values,
                mean_values[0],
                rtol=0.0,
                atol=1e-12,
            )
        ):
            raise RuntimeError(
                "Duplicate effective-k groups contain "
                "different mean Jaccard values for "
                f"{group_key}."
            )

        std_values = group[
            "std_pairwise_jaccard"
        ].dropna().to_numpy(
            dtype=np.float64
        )

        collapsed_rows.append({
            "dataset":
                group_key[0],
            "task_mode":
                group_key[1],
            "model_name":
                group_key[2],
            "effective_k":
                int(
                    group_key[3]
                ),
            "mean_pairwise_jaccard":
                float(
                    mean_values[0]
                ),
            "std_pairwise_jaccard": (
                float(
                    std_values[0]
                )
                if len(
                    std_values
                ) > 0
                else np.nan
            ),
            "seed_count":
                5,
            "pair_count":
                10,
            "input_feature_count": (
                float(
                    group[
                        "input_feature_count"
                    ].dropna().iloc[0]
                )
                if not group[
                    "input_feature_count"
                ].dropna().empty
                else np.nan
            ),
            "full_feature_selection":
                bool(
                    group[
                        "full_feature_selection"
                    ].any()
                ),
            "policy":
                primary_policy,
        })

    source = pd.DataFrame(
        collapsed_rows
    )

    expected_panels = {
        (
            dataset_name,
            task_mode,
        )
        for dataset_name in DATASET_ORDER
        for task_mode in TASK_ORDER
    }

    observed_panels = set(
        zip(
            source[
                "dataset"
            ],
            source[
                "task_mode"
            ],
        )
    )

    if observed_panels != expected_panels:
        missing_panels = sorted(
            expected_panels
            - observed_panels
        )

        raise RuntimeError(
            "MI-stability source does not cover all eight "
            f"dataset-task panels. Missing: {missing_panels}"
        )

    for dataset_name, task_mode in expected_panels:
        panel_models = set(
            source.loc[
                source[
                    "dataset"
                ].eq(
                    dataset_name
                )
                & source[
                    "task_mode"
                ].eq(
                    task_mode
                ),
                "model_name",
            ]
        )

        if panel_models != set(
            MI_MODEL_ORDER
        ):
            raise RuntimeError(
                "Incomplete MI-model coverage for "
                f"{dataset_name}/{task_mode}: "
                f"{sorted(panel_models)}"
            )

    return (
        source.sort_values(
            [
                "task_mode",
                "dataset",
                "model_name",
                "effective_k",
            ],
            kind="stable",
        ).reset_index(
            drop=True
        ),
        source_mode,
    )


def subplot_title(
    dataset_name: str,
    task_mode: str,
) -> str:
    task_display = (
        "Binary"
        if task_mode == "binary"
        else "Multiclass"
    )

    return (
        f"{pretty_dataset_name(dataset_name)}\n"
        f"{task_display}"
    )


def calculate_y_axis(
    source: pd.DataFrame,
) -> tuple[
    float,
    np.ndarray,
]:
    lower_values = (
        source[
            "mean_pairwise_jaccard"
        ]
        - source[
            "std_pairwise_jaccard"
        ].fillna(
            0.0
        )
    )

    minimum = float(
        lower_values.min()
    )

    y_minimum = max(
        0.0,
        math.floor(
            (
                minimum - 0.04
            )
            * 10.0
        )
        / 10.0,
    )

    if y_minimum >= 0.9:
        y_minimum = 0.8

    ticks = np.arange(
        y_minimum,
        1.001,
        0.1,
    )

    return (
        y_minimum,
        ticks,
    )


def validate_top_layout(
    figure: Any,
    legend: Any,
    title_artist: Any,
    axes: Any,
) -> None:
    figure.canvas.draw()

    renderer = (
        figure.canvas.get_renderer()
    )

    inverse = (
        figure.transFigure.inverted()
    )

    def figure_box(
        artist: Any,
    ) -> Any:
        return (
            artist.get_window_extent(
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

    title_box = figure_box(
        title_artist
    )

    legend_box = figure_box(
        legend
    )

    if boxes_overlap(
        title_box,
        legend_box,
    ):
        raise RuntimeError(
            "MI-stability figure title overlaps legend."
        )

    for column_index, axis in enumerate(
        np.asarray(
            axes
        )[0, :]
    ):
        panel_title_box = figure_box(
            axis.title
        )

        if boxes_overlap(
            legend_box,
            panel_title_box,
        ):
            raise RuntimeError(
                "MI-stability legend overlaps top-row "
                f"subplot title at column {column_index}."
            )


def save_and_validate(
    figure: Any,
    png_path: Path,
    pdf_path: Path,
) -> dict[str, Any]:
    png_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.patch.set_facecolor(
        "#FFFFFF"
    )

    figure.patch.set_alpha(
        1.0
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
            f"PNG was not generated: {png_path}"
        )

    if not pdf_path.exists():
        raise RuntimeError(
            f"PDF was not generated: {pdf_path}"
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

            _, alpha_maximum = (
                alpha_channel.getextrema()
            )

            if alpha_maximum == 0:
                raise RuntimeError(
                    "Generated PNG is fully transparent."
                )

    if width < 8000:
        raise RuntimeError(
            f"PNG width is unexpectedly low: {width}."
        )

    if height < 4000:
        raise RuntimeError(
            f"PNG height is unexpectedly low: {height}."
        )

    if (
        dpi[0] is None
        or dpi[1] is None
        or float(
            dpi[0]
        ) < 590
        or float(
            dpi[1]
        ) < 590
    ):
        raise RuntimeError(
            "Generated PNG DPI is not approximately 600: "
            f"{dpi}"
        )

    return {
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


def generate_figure(
    source: pd.DataFrame,
    png_path: Path,
    pdf_path: Path,
) -> dict[str, Any]:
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

    figure, axes = plt.subplots(
        nrows=2,
        ncols=4,
        figsize=(
            17.5,
            9.5,
        ),
        sharey=True,
        facecolor="#FFFFFF",
    )

    y_minimum, y_ticks = (
        calculate_y_axis(
            source
        )
    )

    legend_handles = None
    legend_labels = None

    for row_index, task_mode in enumerate(
        TASK_ORDER
    ):
        for (
            column_index,
            dataset_name,
        ) in enumerate(
            DATASET_ORDER
        ):
            axis = axes[
                row_index,
                column_index,
            ]

            axis.set_facecolor(
                "#FFFFFF"
            )

            panel = source.loc[
                source[
                    "dataset"
                ].eq(
                    dataset_name
                )
                & source[
                    "task_mode"
                ].eq(
                    task_mode
                )
            ]

            for model_name in MI_MODEL_ORDER:
                model_data = (
                    panel.loc[
                        panel[
                            "model_name"
                        ].eq(
                            model_name
                        )
                    ]
                    .sort_values(
                        "effective_k",
                        kind="stable",
                    )
                )

                x_values = model_data[
                    "effective_k"
                ].to_numpy(
                    dtype=np.float64
                )

                y_values = model_data[
                    "mean_pairwise_jaccard"
                ].to_numpy(
                    dtype=np.float64
                )

                standard_deviations = model_data[
                    "std_pairwise_jaccard"
                ].to_numpy(
                    dtype=np.float64
                )

                use_error_bars = (
                    np.isfinite(
                        standard_deviations
                    ).all()
                )

                axis.errorbar(
                    x_values,
                    y_values,
                    yerr=(
                        standard_deviations
                        if use_error_bars
                        else None
                    ),
                    label=model_name,
                    color=MODEL_COLORS[
                        model_name
                    ],
                    marker=MARKERS[
                        model_name
                    ],
                    markersize=7.0,
                    markeredgecolor="#000000",
                    markeredgewidth=0.55,
                    linewidth=2.0,
                    linestyle=LINE_STYLES[
                        model_name
                    ],
                    capsize=3.0,
                    elinewidth=1.0,
                    ecolor="#000000",
                    zorder=3,
                )

            axis.set_title(
                subplot_title(
                    dataset_name,
                    task_mode,
                ),
                fontsize=LABEL_FONT - 1,
                color="#000000",
                pad=5,
            )

            effective_k_values = sorted(
                int(value)
                for value in panel[
                    "effective_k"
                ].unique()
            )

            axis.set_xticks(
                effective_k_values
            )

            axis.set_ylim(
                y_minimum,
                1.02,
            )

            axis.set_yticks(
                y_ticks
            )

            axis.tick_params(
                axis="both",
                which="major",
                colors="#000000",
                labelcolor="#000000",
                labelsize=TICK_FONT - 2,
            )

            # sharey=True normally suppresses interior labels.
            axis.tick_params(
                axis="y",
                which="both",
                labelleft=True,
                colors="#000000",
                labelcolor="#000000",
                labelsize=TICK_FONT - 2,
            )

            if column_index == 0:
                axis.set_ylabel(
                    "Mean Pairwise Jaccard",
                    fontsize=LABEL_FONT - 2,
                    color="#000000",
                )

            if row_index == 1:
                axis.set_xlabel(
                    r"Effective MI feature size ($k_{\mathrm{eff}}$)",
                    fontsize=LABEL_FONT - 2,
                    color="#000000",
                )

            axis.grid(
                False
            )

            apply_standard_axis_finish(
                axis
            )

            if (
                row_index == 0
                and column_index == 0
            ):
                (
                    legend_handles,
                    legend_labels,
                ) = (
                    axis.get_legend_handles_labels()
                )

    if (
        legend_handles is None
        or legend_labels is None
    ):
        raise RuntimeError(
            "Could not construct the MI-stability legend."
        )

    title_artist = figure.suptitle(
        "Primary-Policy MI Feature-Selection Stability Across Five Seeds",
        fontsize=TITLE_FONT,
        color="#000000",
        x=0.5,
        y=0.992,
        ha="center",
        va="top",
    )

    legend = figure.legend(
        handles=legend_handles,
        labels=legend_labels,
        loc="upper center",
        bbox_to_anchor=(
            0.5,
            0.940,
        ),
        ncol=2,
        frameon=False,
        fontsize=LEGEND_FONT,
        columnspacing=1.5,
        handlelength=2.2,
        borderaxespad=0.0,
    )

    for legend_text in legend.get_texts():
        legend_text.set_color(
            "#000000"
        )

    figure.subplots_adjust(
        left=0.068,
        right=0.995,
        bottom=0.095,
        top=0.790,
        wspace=0.20,
        hspace=0.34,
    )

    validate_top_layout(
        figure=figure,
        legend=legend,
        title_artist=title_artist,
        axes=axes,
    )

    return save_and_validate(
        figure=figure,
        png_path=png_path,
        pdf_path=pdf_path,
    )


def main() -> int:
    args = parse_args()

    config = load_config(
        args.config
    )

    artifact_root = Path(
        config[
            "paths"
        ][
            "artifact_dir"
        ]
    )

    output_root = Path(
        config[
            "paths"
        ][
            "output_dir"
        ]
    )

    primary_policy = str(
        config[
            "selection"
        ][
            "primary_policy"
        ]
    )

    style_lock_path = (
        artifact_root
        / "manifests"
        / "visual_style"
        / "locked_publication_visual_style.json"
    )

    style_manifest = verify_style_lock(
        style_lock_path
    )

    source_path = discover_source_csv(
        output_root=
            output_root,
        explicit_path=
            args.source_csv,
    )

    (
        source,
        source_mode,
    ) = load_stability_source(
        source_path=
            source_path,
        primary_policy=
            primary_policy,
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
        / "fig_S01_mi_feature_selection_stability.png"
    )

    pdf_path = (
        figure_directory
        / "fig_S01_mi_feature_selection_stability.pdf"
    )

    source_data_path = (
        source_directory
        / "fig_S01_mi_feature_selection_stability_source.csv"
    )

    manifest_path = (
        manifest_directory
        / "fig_S01_mi_feature_selection_stability_manifest.json"
    )

    source.to_csv(
        source_data_path,
        index=False,
    )

    rendering = generate_figure(
        source=source,
        png_path=png_path,
        pdf_path=pdf_path,
    )

    partial_source = source.loc[
        ~source[
            "full_feature_selection"
        ]
    ]

    manifest = {
        "generated_utc":
            utc_now(),
        "figure_identity":
            "primary_policy_mi_feature_selection_stability",
        "publication_role":
            "supplementary",
        "publication_style_lock_sha256":
            style_manifest[
                "style_lock_sha256"
            ],
        "primary_policy":
            primary_policy,
        "source_result_path":
            str(
                source_path
            ),
        "source_result_sha256":
            sha256_file(
                source_path
            ),
        "source_mode":
            source_mode,
        "source_row_count":
            len(
                source
            ),
        "dataset_task_count":
            8,
        "mi_model_count":
            2,
        "seed_count":
            5,
        "pair_count_per_group":
            10,
        "metric":
            "mean_pairwise_jaccard_similarity",
        "uncertainty":
            "standard_deviation_across_ten_seed_pairs",
        "full_feature_selection_rows":
            int(
                source[
                    "full_feature_selection"
                ].sum()
            ),
        "partial_feature_selection_rows":
            int(
                len(
                    partial_source
                )
            ),
        "partial_selection_mean_jaccard_minimum": (
            float(
                partial_source[
                    "mean_pairwise_jaccard"
                ].min()
            )
            if not partial_source.empty
            else None
        ),
        "partial_selection_mean_jaccard_maximum": (
            float(
                partial_source[
                    "mean_pairwise_jaccard"
                ].max()
            )
            if not partial_source.empty
            else None
        ),
        "interpretive_constraint": (
            "A Jaccard value of 1.0 is mechanically expected "
            "when effective k equals the complete available "
            "feature set; such rows should not be interpreted "
            "as evidence of selective-feature robustness."
        ),
        "training_performed":
            False,
        "new_feature_selection_performed":
            False,
        "test_metrics_accessed":
            False,
        "test_predictions_accessed":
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
        "\nMI feature-selection stability figure generated."
    )

    print(
        f"Discovered source: {source_path}"
    )

    print(
        f"Source mode: {source_mode}"
    )

    print(
        f"Primary policy: {primary_policy}"
    )

    print(
        f"Source rows after filtering: {len(source)}"
    )

    print(
        "Seed count: 5"
    )

    print(
        "Pair count per group: 10"
    )

    print(
        "Training performed: False"
    )

    print(
        "New feature selection performed: False"
    )

    print(
        "Test metrics accessed: False"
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
        f"Saved manifest: {manifest_path}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )