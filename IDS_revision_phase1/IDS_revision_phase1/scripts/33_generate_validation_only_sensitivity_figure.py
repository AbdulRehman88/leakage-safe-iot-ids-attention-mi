from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from ids_revision.reporting.publication_style import (
    ANNOT_FONT,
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

HIDDEN_DIMENSIONS = [
    16,
    32,
    64,
    128,
]

MI_VARIANTS = [
    "SHAT+MI",
    "SHAT+CA+MI",
]

NEURAL_VARIANTS = [
    "MLP",
    "SHAT",
    "SHAT+MI",
    "SHAT+CA",
    "SHAT+CA+MI",
]

MARKERS = {
    "MLP": "o",
    "SHAT": "s",
    "SHAT+MI": "^",
    "SHAT+CA": "D",
    "SHAT+CA+MI": "P",
}

LINE_STYLES = {
    "MLP": "-",
    "SHAT": "-",
    "SHAT+MI": "--",
    "SHAT+CA": "-.",
    "SHAT+CA+MI": ":",
}

REQUIRED_COLUMNS = {
    "candidate_id",
    "dataset",
    "task_mode",
    "development_seed",
    "policy",
    "variant",
    "hidden_dim",
    "requested_k",
    "effective_k",
    "input_feature_count",
    "trainable_parameters",
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_macro_f1",
    "validation_loss",
    "status",
    "test_metrics_computed",
    "artifact_directory",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate validation-only MI top-k and hidden-"
            "dimension sensitivity figures from completed "
            "neural validation-search candidates."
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
            "Model-color mapping differs from the style lock."
        )

    return manifest


def robust_boolean(
    values: pd.Series,
) -> pd.Series:
    if pd.api.types.is_bool_dtype(
        values
    ):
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

    unknown = set(
        normalized
    ) - set(mapping)

    if unknown:
        raise ValueError(
            "Unrecognized Boolean values: "
            f"{sorted(unknown)}"
        )

    return normalized.map(
        mapping
    ).astype(bool)


def candidate_summary_path(
    config: dict[str, Any],
    dataset_name: str,
    task_mode: str,
    policy: str,
    development_seed: int,
) -> Path:
    return (
        Path(
            config["paths"][
                "output_dir"
            ]
        )
        / "validation_search"
        / "neural"
        / policy
        / dataset_name
        / task_mode
        / f"development_seed_{development_seed}"
        / "candidate_summary.csv"
    )


def load_candidate_summary(
    path: Path,
    dataset_name: str,
    task_mode: str,
    policy: str,
    development_seed: int,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing candidate summary: {path}"
        )

    frame = pd.read_csv(
        path
    )

    missing = REQUIRED_COLUMNS - set(
        frame.columns
    )

    if missing:
        raise KeyError(
            f"{path} is missing columns: "
            f"{sorted(missing)}"
        )

    if frame.empty:
        raise RuntimeError(
            f"Empty candidate summary: {path}"
        )

    if frame[
        "candidate_id"
    ].duplicated().any():
        raise RuntimeError(
            f"Duplicate candidate identifiers: {path}"
        )

    if not frame[
        "status"
    ].eq("completed").all():
        raise RuntimeError(
            f"Incomplete candidates detected: {path}"
        )

    if robust_boolean(
        frame[
            "test_metrics_computed"
        ]
    ).any():
        raise RuntimeError(
            "Test metrics detected in a validation "
            f"candidate summary: {path}"
        )

    if not frame[
        "dataset"
    ].eq(dataset_name).all():
        raise RuntimeError(
            f"Dataset identity mismatch: {path}"
        )

    if not frame[
        "task_mode"
    ].eq(task_mode).all():
        raise RuntimeError(
            f"Task identity mismatch: {path}"
        )

    if not frame[
        "policy"
    ].eq(policy).all():
        raise RuntimeError(
            f"Split-policy mismatch: {path}"
        )

    if not frame[
        "development_seed"
    ].eq(
        development_seed
    ).all():
        raise RuntimeError(
            f"Development-seed mismatch: {path}"
        )

    frame = frame.copy()

    frame[
        "display_model_name"
    ] = frame[
        "variant"
    ].map(
        canonical_display_model_name
    )

    for column in [
        "hidden_dim",
        "input_feature_count",
        "trainable_parameters",
    ]:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise",
        ).astype(int)

    for column in [
        "validation_accuracy",
        "validation_balanced_accuracy",
        "validation_macro_f1",
        "validation_loss",
    ]:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise",
        )

        values = frame[
            column
        ].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(
            values
        ).all():
            raise RuntimeError(
                f"Non-finite values in {column}: {path}"
            )

    observed_hidden_dimensions = sorted(
        int(value)
        for value in frame[
            "hidden_dim"
        ].unique()
    )

    if (
        observed_hidden_dimensions
        != HIDDEN_DIMENSIONS
    ):
        raise RuntimeError(
            f"Unexpected hidden-dimension grid in {path}: "
            f"{observed_hidden_dimensions}"
        )

    observed_variants = set(
        frame[
            "display_model_name"
        ]
    )

    if observed_variants != set(
        NEURAL_VARIANTS
    ):
        raise RuntimeError(
            f"Unexpected neural variants in {path}: "
            f"{sorted(observed_variants)}"
        )

    return frame


def load_all_candidates(
    config: dict[str, Any],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    policy = str(
        config["selection"][
            "primary_policy"
        ]
    )

    development_seed = int(
        config["selection"][
            "development_seed"
        ]
    )

    candidate_frames: list[
        pd.DataFrame
    ] = []

    inventory_rows: list[
        dict[str, Any]
    ] = []

    for dataset_name in DATASET_ORDER:
        for task_mode in TASK_ORDER:
            path = candidate_summary_path(
                config=config,
                dataset_name=dataset_name,
                task_mode=task_mode,
                policy=policy,
                development_seed=
                    development_seed,
            )

            frame = load_candidate_summary(
                path=path,
                dataset_name=
                    dataset_name,
                task_mode=
                    task_mode,
                policy=policy,
                development_seed=
                    development_seed,
            )

            candidate_frames.append(
                frame
            )

            inventory_rows.append({
                "dataset":
                    dataset_name,
                "task_mode":
                    task_mode,
                "candidate_count":
                    len(frame),
                "candidate_summary_path":
                    str(path),
                "candidate_summary_sha256":
                    sha256_file(path),
                "test_metrics_computed":
                    False,
            })

    candidates = pd.concat(
        candidate_frames,
        ignore_index=True,
    )

    if len(candidates) != 400:
        raise RuntimeError(
            "Expected 400 neural validation candidates, "
            f"observed {len(candidates)}."
        )

    return (
        candidates,
        pd.DataFrame(
            inventory_rows
        ),
    )


def build_mi_top_k_source(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    mi_candidates = candidates.loc[
        candidates[
            "display_model_name"
        ].isin(
            MI_VARIANTS
        )
    ].copy()

    if mi_candidates[
        "effective_k"
    ].isna().any():
        raise RuntimeError(
            "MI candidates contain missing effective-k values."
        )

    mi_candidates[
        "effective_k"
    ] = pd.to_numeric(
        mi_candidates[
            "effective_k"
        ],
        errors="raise",
    ).astype(int)

    group_columns = [
        "dataset",
        "task_mode",
        "display_model_name",
        "effective_k",
    ]

    rows: list[
        dict[str, Any]
    ] = []

    for group_key, group in (
        mi_candidates.groupby(
            group_columns,
            sort=True,
        )
    ):
        (
            dataset_name,
            task_mode,
            model_name,
            effective_k,
        ) = group_key

        observed_hidden_dimensions = sorted(
            int(value)
            for value in group[
                "hidden_dim"
            ]
        )

        if (
            observed_hidden_dimensions
            != HIDDEN_DIMENSIONS
        ):
            raise RuntimeError(
                "MI top-k comparison is not matched "
                "across all four hidden dimensions for "
                f"{dataset_name}/{task_mode}/"
                f"{model_name}/k={effective_k}."
            )

        values = group[
            "validation_macro_f1"
        ].to_numpy(
            dtype=np.float64
        )

        rows.append({
            "dataset":
                dataset_name,
            "task_mode":
                task_mode,
            "model_name":
                model_name,
            "effective_k":
                int(effective_k),
            "hidden_dimension_count":
                len(values),
            "hidden_dimensions":
                json.dumps(
                    HIDDEN_DIMENSIONS
                ),
            "validation_macro_f1_mean":
                float(
                    np.mean(values)
                ),
            "validation_macro_f1_std":
                float(
                    np.std(
                        values,
                        ddof=1,
                    )
                ),
            "validation_macro_f1_minimum":
                float(
                    np.min(values)
                ),
            "validation_macro_f1_maximum":
                float(
                    np.max(values)
                ),
        })

    source = pd.DataFrame(
        rows
    ).sort_values(
        [
            "dataset",
            "task_mode",
            "model_name",
            "effective_k",
        ],
        kind="stable",
    ).reset_index(drop=True)

    expected_group_count = 76

    if len(source) != expected_group_count:
        raise RuntimeError(
            "Unexpected MI sensitivity group count: "
            f"expected={expected_group_count}, "
            f"observed={len(source)}."
        )

    return source


def build_hidden_dimension_source(
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    non_mi_variants = [
        "MLP",
        "SHAT",
        "SHAT+CA",
    ]

    non_mi = candidates.loc[
        candidates[
            "display_model_name"
        ].isin(
            non_mi_variants
        )
    ].copy()

    non_mi[
        "selected_effective_k"
    ] = np.nan

    non_mi[
        "selection_within_hidden_dimension"
    ] = "not_applicable_non_mi_variant"

    mi_candidates = candidates.loc[
        candidates[
            "display_model_name"
        ].isin(
            MI_VARIANTS
        )
    ].copy()

    mi_candidates[
        "effective_k"
    ] = pd.to_numeric(
        mi_candidates[
            "effective_k"
        ],
        errors="raise",
    ).astype(int)

    ranked = mi_candidates.sort_values(
        [
            "dataset",
            "task_mode",
            "display_model_name",
            "hidden_dim",
            "validation_macro_f1",
            "validation_balanced_accuracy",
            "validation_loss",
            "effective_k",
            "trainable_parameters",
            "candidate_id",
        ],
        ascending=[
            True,
            True,
            True,
            True,
            False,
            False,
            True,
            True,
            True,
            True,
        ],
        kind="stable",
    ).copy()

    ranked[
        "rank_within_hidden_dimension"
    ] = (
        ranked.groupby(
            [
                "dataset",
                "task_mode",
                "display_model_name",
                "hidden_dim",
            ],
            sort=False,
        )
        .cumcount()
        + 1
    )

    selected_mi = ranked.loc[
        ranked[
            "rank_within_hidden_dimension"
        ].eq(1)
    ].copy()

    selected_mi[
        "selected_effective_k"
    ] = selected_mi[
        "effective_k"
    ].astype(int)

    selected_mi[
        "selection_within_hidden_dimension"
    ] = (
        "best_validation_k_within_hidden_dimension"
    )

    combined = pd.concat(
        [
            non_mi,
            selected_mi,
        ],
        ignore_index=True,
    )

    source_columns = [
        "candidate_id",
        "dataset",
        "task_mode",
        "display_model_name",
        "hidden_dim",
        "selected_effective_k",
        "selection_within_hidden_dimension",
        "validation_accuracy",
        "validation_balanced_accuracy",
        "validation_macro_f1",
        "validation_loss",
        "trainable_parameters",
    ]

    source = combined[
        source_columns
    ].copy()

    expected_row_count = (
        len(DATASET_ORDER)
        * len(TASK_ORDER)
        * len(NEURAL_VARIANTS)
        * len(HIDDEN_DIMENSIONS)
    )

    if len(source) != expected_row_count:
        raise RuntimeError(
            "Unexpected hidden-dimension sensitivity "
            f"row count: expected={expected_row_count}, "
            f"observed={len(source)}."
        )

    duplicate_columns = [
        "dataset",
        "task_mode",
        "display_model_name",
        "hidden_dim",
    ]

    if source[
        duplicate_columns
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate hidden-dimension sensitivity rows."
        )

    return source.sort_values(
        duplicate_columns,
        kind="stable",
    ).reset_index(drop=True)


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


def finish_subplot(
    axis: Any,
    row_index: int,
    column_index: int,
    x_label: str,
) -> None:
    axis.set_ylim(
        0.0,
        1.02,
    )

    axis.set_yticks(
        np.arange(
            0.0,
            1.01,
            0.2,
        )
    )

    axis.grid(
        False
    )

    axis.tick_params(
        axis="both",
        colors="#000000",
        labelcolor="#000000",
        labelsize=TICK_FONT - 2,
    )

    # Matplotlib suppresses interior y-axis tick labels when
    # sharey=True. Explicitly restore them on every subfigure.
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
            "Validation Macro-F1",
            fontsize=LABEL_FONT - 2,
            color="#000000",
        )

    if row_index == 1:
        axis.set_xlabel(
            x_label,
            fontsize=LABEL_FONT - 2,
            color="#000000",
        )

    apply_standard_axis_finish(
        axis
    )



def validate_top_layout(
    figure: Any,
    legend: Any,
    title_artist: Any,
    axes: Any,
    figure_name: str,
) -> None:
    """
    Verify that the main title, legend, and top-row subplot
    titles occupy separate non-overlapping vertical bands.
    """
    figure.canvas.draw()

    renderer = figure.canvas.get_renderer()
    inverse = figure.transFigure.inverted()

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
            f"{figure_name}: main title overlaps legend."
        )

    top_row_axes = list(
        np.asarray(
            axes
        )[0, :]
    )

    for column_index, axis in enumerate(
        top_row_axes
    ):
        subplot_title_box = figure_box(
            axis.title
        )

        if boxes_overlap(
            legend_box,
            subplot_title_box,
        ):
            raise RuntimeError(
                f"{figure_name}: legend overlaps top-row "
                f"subplot title at column {column_index}."
            )

        if boxes_overlap(
            title_box,
            subplot_title_box,
        ):
            raise RuntimeError(
                f"{figure_name}: main title overlaps top-row "
                f"subplot title at column {column_index}."
            )

    if title_box.y1 > 1.0:
        raise RuntimeError(
            f"{figure_name}: main title extends "
            "beyond the figure boundary."
        )

    if legend_box.y1 > 1.0:
        raise RuntimeError(
            f"{figure_name}: legend extends "
            "beyond the figure boundary."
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

    figure.savefig(
        png_path,
        dpi=PUB_DPI,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="#FFFFFF",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="#FFFFFF",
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

    if width < 8000:
        raise RuntimeError(
            "Generated PNG width is unexpectedly low: "
            f"{width} pixels."
        )

    if height < 4000:
        raise RuntimeError(
            "Generated PNG height is unexpectedly low: "
            f"{height} pixels."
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


def generate_mi_top_k_figure(
    source: pd.DataFrame,
    png_path: Path,
    pdf_path: Path,
) -> dict[str, Any]:
    set_publication_style()

    figure, axes = plt.subplots(
        nrows=2,
        ncols=4,
        figsize=(17.5, 9.5),
        sharey=True,
        facecolor="#FFFFFF",
    )

    legend_handles = None
    legend_labels = None

    for row_index, task_mode in enumerate(
        TASK_ORDER
    ):
        for column_index, dataset_name in enumerate(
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
                ].eq(dataset_name)
                & source[
                    "task_mode"
                ].eq(task_mode)
            ]

            for model_name in MI_VARIANTS:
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

                axis.errorbar(
                    model_data[
                        "effective_k"
                    ],
                    model_data[
                        "validation_macro_f1_mean"
                    ],
                    yerr=model_data[
                        "validation_macro_f1_std"
                    ],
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

            finish_subplot(
                axis=axis,
                row_index=row_index,
                column_index=
                    column_index,
                x_label=r"Effective MI feature size ($k_{\mathrm{eff}}$)",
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

    title_artist = figure.suptitle(
        "Validation-Only Mutual-Information Feature-Size Sensitivity",
        fontsize=TITLE_FONT,
        color="#000000",
        x=0.5,
        y=0.992,
        ha="center",
        va="top",
    )

    if (
        legend_handles is None
        or legend_labels is None
    ):
        raise RuntimeError(
            "Could not construct the MI figure legend."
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

    for text in legend.get_texts():
        text.set_color(
            "#000000"
        )

    figure.text(
        0.995,
        0.018,
        (
            "Error bars: standard deviation across the four "
            "matched hidden dimensions; development validation only."
        ),
        ha="right",
        va="bottom",
        fontsize=ANNOT_FONT,
        color="#000000",
    )

    figure.subplots_adjust(
        left=0.065,
        right=0.995,
        bottom=0.105,
        top=0.790,
        wspace=0.18,
        hspace=0.34,
    )

    validate_top_layout(
        figure=figure,
        legend=legend,
        title_artist=title_artist,
        axes=axes,
        figure_name="Fig. 4 MI top-k sensitivity",
    )

    return save_and_validate(
        figure=figure,
        png_path=png_path,
        pdf_path=pdf_path,
    )


def generate_hidden_dimension_figure(
    source: pd.DataFrame,
    png_path: Path,
    pdf_path: Path,
) -> dict[str, Any]:
    set_publication_style()

    figure, axes = plt.subplots(
        nrows=2,
        ncols=4,
        figsize=(17.5, 9.5),
        sharey=True,
        facecolor="#FFFFFF",
    )

    legend_handles = None
    legend_labels = None

    for row_index, task_mode in enumerate(
        TASK_ORDER
    ):
        for column_index, dataset_name in enumerate(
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
                ].eq(dataset_name)
                & source[
                    "task_mode"
                ].eq(task_mode)
            ]

            for model_name in NEURAL_VARIANTS:
                model_data = (
                    panel.loc[
                        panel[
                            "display_model_name"
                        ].eq(
                            model_name
                        )
                    ]
                    .sort_values(
                        "hidden_dim",
                        kind="stable",
                    )
                )

                if len(
                    model_data
                ) != len(
                    HIDDEN_DIMENSIONS
                ):
                    raise RuntimeError(
                        "Hidden-dimension panel is incomplete for "
                        f"{dataset_name}/{task_mode}/{model_name}."
                    )

                axis.plot(
                    model_data[
                        "hidden_dim"
                    ],
                    model_data[
                        "validation_macro_f1"
                    ],
                    label=model_name,
                    color=MODEL_COLORS[
                        model_name
                    ],
                    marker=MARKERS[
                        model_name
                    ],
                    markersize=6.5,
                    markeredgecolor="#000000",
                    markeredgewidth=0.5,
                    linewidth=1.9,
                    linestyle=LINE_STYLES[
                        model_name
                    ],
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

            axis.set_xticks(
                HIDDEN_DIMENSIONS
            )

            finish_subplot(
                axis=axis,
                row_index=row_index,
                column_index=
                    column_index,
                x_label=r"Hidden dimension ($d_{\mathrm{attn}}$)",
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

    title_artist = figure.suptitle(
        "Validation-Only Hidden-Dimension Sensitivity",
        fontsize=TITLE_FONT,
        color="#000000",
        x=0.5,
        y=0.992,
        ha="center",
        va="top",
    )

    if (
        legend_handles is None
        or legend_labels is None
    ):
        raise RuntimeError(
            "Could not construct the hidden-dimension legend."
        )

    legend = figure.legend(
        handles=legend_handles,
        labels=legend_labels,
        loc="upper center",
        bbox_to_anchor=(
            0.5,
            0.940,
        ),
        ncol=5,
        frameon=False,
        fontsize=LEGEND_FONT,
        columnspacing=1.1,
        handlelength=2.0,
        handletextpad=0.45,
        borderaxespad=0.0,
    )

    for text in legend.get_texts():
        text.set_color(
            "#000000"
        )

    figure.text(
        0.995,
        0.018,
        (
            "MI variants use the best validation-selected k "
            "within each hidden dimension; no test metrics used."
        ),
        ha="right",
        va="bottom",
        fontsize=ANNOT_FONT,
        color="#000000",
    )

    figure.subplots_adjust(
        left=0.065,
        right=0.995,
        bottom=0.105,
        top=0.790,
        wspace=0.18,
        hspace=0.34,
    )

    validate_top_layout(
        figure=figure,
        legend=legend,
        title_artist=title_artist,
        axes=axes,
        figure_name="Fig. 5 hidden-dimension sensitivity",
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
        config["paths"][
            "artifact_dir"
        ]
    )

    output_root = Path(
        config["paths"][
            "output_dir"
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

    (
        candidates,
        candidate_inventory,
    ) = load_all_candidates(
        config
    )

    mi_source = build_mi_top_k_source(
        candidates
    )

    hidden_source = (
        build_hidden_dimension_source(
            candidates
        )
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

    mi_png_path = (
        figure_directory
        / "fig_04_validation_only_mi_top_k_sensitivity.png"
    )

    mi_pdf_path = (
        figure_directory
        / "fig_04_validation_only_mi_top_k_sensitivity.pdf"
    )

    hidden_png_path = (
        figure_directory
        / "fig_05_validation_only_hidden_dimension_sensitivity.png"
    )

    hidden_pdf_path = (
        figure_directory
        / "fig_05_validation_only_hidden_dimension_sensitivity.pdf"
    )

    mi_source_path = (
        source_directory
        / "fig_04_validation_only_mi_top_k_sensitivity_source.csv"
    )

    hidden_source_path = (
        source_directory
        / "fig_05_validation_only_hidden_dimension_sensitivity_source.csv"
    )

    inventory_path = (
        source_directory
        / "fig_04_05_validation_candidate_inventory.csv"
    )

    manifest_path = (
        manifest_directory
        / "fig_04_05_validation_only_sensitivity_manifest.json"
    )

    mi_source.to_csv(
        mi_source_path,
        index=False,
    )

    hidden_source.to_csv(
        hidden_source_path,
        index=False,
    )

    candidate_inventory.to_csv(
        inventory_path,
        index=False,
    )

    mi_rendering = (
        generate_mi_top_k_figure(
            source=mi_source,
            png_path=mi_png_path,
            pdf_path=mi_pdf_path,
        )
    )

    hidden_rendering = (
        generate_hidden_dimension_figure(
            source=hidden_source,
            png_path=hidden_png_path,
            pdf_path=hidden_pdf_path,
        )
    )

    manifest = {
        "generated_utc":
            utc_now(),
        "analysis_scope":
            "development_validation_only_sensitivity_figures",
        "publication_style_lock_sha256":
            style_manifest[
                "style_lock_sha256"
            ],
        "source_validation_candidate_count":
            len(candidates),
        "source_candidate_summary_count":
            len(
                candidate_inventory
            ),
        "development_seed":
            int(
                config[
                    "selection"
                ][
                    "development_seed"
                ]
            ),
        "split_policy":
            str(
                config[
                    "selection"
                ][
                    "primary_policy"
                ]
            ),
        "mi_top_k_figure": {
            "metric":
                "validation_macro_f1",
            "aggregation":
                "mean_and_standard_deviation_across_four_matched_hidden_dimensions",
            "source_row_count":
                len(mi_source),
            "png_path":
                str(mi_png_path),
            "pdf_path":
                str(mi_pdf_path),
            "source_data_path":
                str(mi_source_path),
            **mi_rendering,
        },
        "hidden_dimension_figure": {
            "metric":
                "validation_macro_f1",
            "mi_variant_policy":
                "best_validation_k_within_each_hidden_dimension",
            "source_row_count":
                len(hidden_source),
            "png_path":
                str(hidden_png_path),
            "pdf_path":
                str(hidden_pdf_path),
            "source_data_path":
                str(hidden_source_path),
            **hidden_rendering,
        },
        "training_performed":
            False,
        "new_model_selection_for_test":
            False,
        "test_metrics_accessed":
            False,
        "test_predictions_accessed":
            False,
        "test_inference_performed":
            False,
        "publication_dpi":
            PUB_DPI,
        "font_family":
            "Times New Roman",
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
        "Validation-only sensitivity figures generated."
    )

    print(
        f"Validation candidates verified: "
        f"{len(candidates)}"
    )

    print(
        f"MI top-k source rows: "
        f"{len(mi_source)}"
    )

    print(
        f"Hidden-dimension source rows: "
        f"{len(hidden_source)}"
    )

    print(
        "Training performed: False"
    )

    print(
        "Test metrics accessed: False"
    )

    print(
        "Test predictions accessed: False"
    )

    print(
        "Publication DPI: 600"
    )

    print(
        f"Fig. 4 resolution: "
        f"{mi_rendering['png_width']} x "
        f"{mi_rendering['png_height']}"
    )

    print(
        f"Fig. 5 resolution: "
        f"{hidden_rendering['png_width']} x "
        f"{hidden_rendering['png_height']}"
    )

    print(f"Saved PNG: {mi_png_path}")
    print(f"Saved PDF: {mi_pdf_path}")
    print(f"Saved PNG: {hidden_png_path}")
    print(f"Saved PDF: {hidden_pdf_path}")
    print(f"Saved source data: {mi_source_path}")
    print(f"Saved source data: {hidden_source_path}")
    print(f"Saved manifest: {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())