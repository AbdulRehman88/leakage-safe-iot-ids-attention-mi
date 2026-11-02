from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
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

MODEL_ORDER = [
    "MLP",
    "SHAT",
    "SHAT+MI",
    "SHAT+CA",
    "SHAT+CA+MI",
    "RandomForest",
    "XGBoost",
]

BATCH_SIZE_ORDER = [
    1,
    256,
]

REQUIRED_COLUMNS = {
    "dataset",
    "task_mode",
    "model_family",
    "model_name",
    "batch_size",
    "seed_count",
    "input_feature_count",
    "latency_milliseconds_median_mean_across_seeds",
    "latency_milliseconds_median_std_across_seeds",
    "latency_milliseconds_median_minimum_across_seeds",
    "latency_milliseconds_median_maximum_across_seeds",
    "latency_milliseconds_p95_mean_across_seeds",
    "rows_per_second_median_mean_across_seeds",
    "latency_rank",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the manuscript-ready controlled "
            "single-thread CPU model-call latency figure."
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
            "Primary lock indicates test-informed selection."
        )

    return manifest, actual_digest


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


def verify_benchmark_audit(
    path: Path,
) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing controlled CPU benchmark audit: {path}"
        )

    audit = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not bool(
        audit.get(
            "all_checks_passed",
            False,
        )
    ):
        raise RuntimeError(
            "Controlled CPU benchmark audit did not pass."
        )

    expected_values = {
        "expected_model_artifacts": 280,
        "audited_model_artifacts": 280,
        "passed_model_artifacts": 280,
        "failed_model_artifacts": 0,
        "batch_summary_rows": 560,
        "repeat_rows": 16800,
        "aggregate_group_count": 112,
        "fastest_model_row_count": 16,
    }

    for key, expected_value in expected_values.items():
        observed_value = int(
            audit.get(
                key,
                -1,
            )
        )

        if observed_value != expected_value:
            raise RuntimeError(
                f"Controlled benchmark audit mismatch for "
                f"{key}: expected={expected_value}, "
                f"observed={observed_value}."
            )

    required_true = [
        "per_run_summaries_reproduced",
        "global_repeat_table_reproduced",
        "global_artifact_summary_reproduced",
        "five_seed_aggregate_reproduced",
        "fastest_model_table_reproduced",
        "synthetic_input_only",
        "single_thread_cpu",
    ]

    for key in required_true:
        if not bool(
            audit.get(
                key,
                False,
            )
        ):
            raise RuntimeError(
                f"Controlled benchmark audit requires "
                f"{key}=True."
            )

    required_false = [
        "training_performed",
        "test_data_accessed",
        "test_predictions_accessed",
        "test_metrics_accessed",
        "test_inference_performed",
    ]

    for key in required_false:
        if bool(
            audit.get(
                key,
                True,
            )
        ):
            raise RuntimeError(
                f"Controlled benchmark audit requires "
                f"{key}=False."
            )

    settings = audit[
        "benchmark_settings"
    ]

    if settings.get("device") != "cpu":
        raise RuntimeError(
            "Controlled benchmark did not use CPU."
        )

    if int(
        settings.get(
            "cpu_threads",
            0,
        )
    ) != 1:
        raise RuntimeError(
            "Controlled benchmark was not single-threaded."
        )

    if sorted(
        int(value)
        for value in settings[
            "batch_sizes"
        ]
    ) != BATCH_SIZE_ORDER:
        raise RuntimeError(
            "Controlled benchmark batch-size grid mismatch."
        )

    if not bool(
        settings.get(
            "model_call_only",
            False,
        )
    ):
        raise RuntimeError(
            "Controlled benchmark was not model-call only."
        )

    return audit


def load_aggregate_results(
    path: Path,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing controlled CPU aggregate: {path}"
        )

    frame = pd.read_csv(
        path
    )

    missing = REQUIRED_COLUMNS - set(
        frame.columns
    )

    if missing:
        raise KeyError(
            "Controlled CPU aggregate is missing columns: "
            f"{sorted(missing)}"
        )

    if len(frame) != 112:
        raise RuntimeError(
            "Expected 112 controlled CPU aggregate rows, "
            f"observed {len(frame)}."
        )

    frame = frame.copy()

    frame[
        "display_model_name"
    ] = frame[
        "model_name"
    ].map(
        canonical_display_model_name
    )

    integer_columns = [
        "batch_size",
        "seed_count",
        "input_feature_count",
        "latency_rank",
    ]

    for column in integer_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise",
        ).astype(int)

    numeric_columns = [
        "latency_milliseconds_median_mean_across_seeds",
        "latency_milliseconds_median_std_across_seeds",
        "latency_milliseconds_median_minimum_across_seeds",
        "latency_milliseconds_median_maximum_across_seeds",
        "latency_milliseconds_p95_mean_across_seeds",
        "rows_per_second_median_mean_across_seeds",
    ]

    for column in numeric_columns:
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
                f"Non-finite values detected in {column}."
            )

    if not frame[
        "seed_count"
    ].eq(5).all():
        raise RuntimeError(
            "One or more latency groups do not contain five seeds."
        )

    positive_columns = [
        "latency_milliseconds_median_mean_across_seeds",
        "latency_milliseconds_median_minimum_across_seeds",
        "latency_milliseconds_median_maximum_across_seeds",
        "latency_milliseconds_p95_mean_across_seeds",
        "rows_per_second_median_mean_across_seeds",
    ]

    for column in positive_columns:
        if not (
            frame[column] > 0
        ).all():
            raise RuntimeError(
                f"Non-positive values detected in {column}."
            )

    if (
        frame[
            "latency_milliseconds_median_std_across_seeds"
        ] < 0
    ).any():
        raise RuntimeError(
            "Negative latency standard deviation detected."
        )

    means = frame[
        "latency_milliseconds_median_mean_across_seeds"
    ]

    minima = frame[
        "latency_milliseconds_median_minimum_across_seeds"
    ]

    maxima = frame[
        "latency_milliseconds_median_maximum_across_seeds"
    ]

    invalid_bounds = (
        minima.gt(means)
        | maxima.lt(means)
        | maxima.lt(minima)
    )

    if invalid_bounds.any():
        problematic = frame.loc[
            invalid_bounds,
            [
                "dataset",
                "task_mode",
                "display_model_name",
                "batch_size",
                "latency_milliseconds_median_minimum_across_seeds",
                "latency_milliseconds_median_mean_across_seeds",
                "latency_milliseconds_median_maximum_across_seeds",
            ],
        ]

        raise RuntimeError(
            "Invalid minimum/mean/maximum latency ordering:\n"
            + problematic.to_string(
                index=False
            )
        )

    if set(
        frame["dataset"]
    ) != set(
        DATASET_ORDER
    ):
        raise RuntimeError(
            "Unexpected controlled benchmark dataset set."
        )

    if set(
        frame["task_mode"]
    ) != set(
        TASK_ORDER
    ):
        raise RuntimeError(
            "Unexpected controlled benchmark task set."
        )

    if set(
        frame[
            "display_model_name"
        ]
    ) != set(
        MODEL_ORDER
    ):
        raise RuntimeError(
            "Unexpected controlled benchmark model set."
        )

    if sorted(
        int(value)
        for value in frame[
            "batch_size"
        ].unique()
    ) != BATCH_SIZE_ORDER:
        raise RuntimeError(
            "Unexpected controlled benchmark batch sizes."
        )

    duplicate_columns = [
        "dataset",
        "task_mode",
        "display_model_name",
        "batch_size",
    ]

    if frame[
        duplicate_columns
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate controlled benchmark aggregate rows."
        )

    expected_combinations = (
        len(DATASET_ORDER)
        * len(TASK_ORDER)
        * len(MODEL_ORDER)
        * len(BATCH_SIZE_ORDER)
    )

    if len(frame) != expected_combinations:
        raise RuntimeError(
            "Controlled benchmark result grid is incomplete."
        )

    return frame


def ordered_source_table(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    dataset_rank = {
        value: index
        for index, value
        in enumerate(DATASET_ORDER)
    }

    task_rank = {
        value: index
        for index, value
        in enumerate(TASK_ORDER)
    }

    model_rank = {
        value: index
        for index, value
        in enumerate(MODEL_ORDER)
    }

    batch_rank = {
        value: index
        for index, value
        in enumerate(BATCH_SIZE_ORDER)
    }

    ordered = frame.copy()

    ordered["_dataset_rank"] = (
        ordered["dataset"].map(
            dataset_rank
        )
    )

    ordered["_task_rank"] = (
        ordered["task_mode"].map(
            task_rank
        )
    )

    ordered["_model_rank"] = (
        ordered[
            "display_model_name"
        ].map(
            model_rank
        )
    )

    ordered["_batch_rank"] = (
        ordered["batch_size"].map(
            batch_rank
        )
    )

    return (
        ordered.sort_values(
            [
                "_batch_rank",
                "_dataset_rank",
                "_task_rank",
                "_model_rank",
            ],
            kind="stable",
        )
        .drop(
            columns=[
                "_dataset_rank",
                "_task_rank",
                "_model_rank",
                "_batch_rank",
            ]
        )
        .reset_index(drop=True)
    )


def latency_tick_formatter(
    value: float,
    _: int,
) -> str:
    if value <= 0:
        return ""

    if value >= 100:
        return f"{value:.0f}"

    if value >= 10:
        return f"{value:.0f}"

    if value >= 1:
        return f"{value:.1f}".rstrip("0").rstrip(".")

    if value >= 0.1:
        return f"{value:.1f}"

    if value >= 0.01:
        return f"{value:.2f}"

    return f"{value:.3f}"


def add_dataset_task_axis_labels(
    axis: Any,
    show_x_axis_title: bool,
) -> None:
    x_positions = np.arange(
        len(DATASET_ORDER)
        * len(TASK_ORDER),
        dtype=np.float64,
    )

    immediate_labels = [
        (
            "Binary"
            if task_mode == "binary"
            else "Multiclass"
        )
        for dataset_name in DATASET_ORDER
        for task_mode in TASK_ORDER
    ]

    axis.set_xticks(
        x_positions
    )

    axis.set_xticklabels(
        immediate_labels,
        fontsize=TICK_FONT - 2,
        color="#000000",
    )

    axis.tick_params(
        axis="x",
        pad=6,
        colors="#000000",
        labelcolor="#000000",
    )

    dataset_pair_centers = {
        "CICIDS": 0.5,
        "Edge": 2.5,
        "MQTT": 4.5,
        "X_IIOTID": 6.5,
    }

    for dataset_name, center_position in (
        dataset_pair_centers.items()
    ):
        axis.text(
            center_position,
            -0.155,
            pretty_dataset_name(
                dataset_name
            ),
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=TICK_FONT - 2,
            color="#000000",
            clip_on=False,
        )

    for separator_position in [
        1.5,
        3.5,
        5.5,
    ]:
        axis.plot(
            [
                separator_position,
                separator_position,
            ],
            [
                -0.015,
                -0.115,
            ],
            transform=axis.get_xaxis_transform(),
            color="#000000",
            linewidth=0.75,
            clip_on=False,
        )

    if show_x_axis_title:
        axis.set_xlabel(
            "Dataset and Task",
            fontsize=LABEL_FONT,
            color="#000000",
            labelpad=48,
        )


def generate_figure(
    source: pd.DataFrame,
    png_path: Path,
    pdf_path: Path,
) -> dict[str, Any]:
    set_publication_style()

    figure, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(18.0, 11.5),
        facecolor="#FFFFFF",
    )

    groups = [
        (
            dataset_name,
            task_mode,
        )
        for dataset_name in DATASET_ORDER
        for task_mode in TASK_ORDER
    ]

    x_positions = np.arange(
        len(groups),
        dtype=np.float64,
    )

    number_of_models = len(
        MODEL_ORDER
    )

    total_group_width = 0.82

    bar_width = (
        total_group_width
        / number_of_models
    )

    mean_column = (
        "latency_milliseconds_median_mean_across_seeds"
    )

    std_column = (
        "latency_milliseconds_median_std_across_seeds"
    )

    minimum_column = (
        "latency_milliseconds_median_minimum_across_seeds"
    )

    maximum_column = (
        "latency_milliseconds_median_maximum_across_seeds"
    )

    all_minima = source[
        minimum_column
    ].to_numpy(
        dtype=np.float64
    )

    all_maxima = source[
        maximum_column
    ].to_numpy(
        dtype=np.float64
    )

    minimum_positive = float(
        np.min(
            all_minima
        )
    )

    maximum_value = float(
        np.max(
            all_maxima
        )
    )

    y_minimum = 10 ** np.floor(
        np.log10(
            minimum_positive
        )
    )

    y_maximum = 10 ** np.ceil(
        np.log10(
            maximum_value
        )
    )

    y_minimum = float(
        y_minimum
    )

    y_maximum = float(
        y_maximum
    )

    if y_minimum == y_maximum:
        y_maximum *= 10.0

    legend_handles = None
    legend_labels = None

    for row_index, batch_size in enumerate(
        BATCH_SIZE_ORDER
    ):
        axis = axes[
            row_index
        ]

        axis.set_facecolor(
            "#FFFFFF"
        )

        batch_data = source.loc[
            source[
                "batch_size"
            ].eq(batch_size)
        ]

        for model_index, model_name in enumerate(
            MODEL_ORDER
        ):
            means: list[float] = []

            lower_errors: list[
                float
            ] = []

            upper_errors: list[
                float
            ] = []

            for dataset_name, task_mode in groups:
                row = batch_data.loc[
                    batch_data[
                        "dataset"
                    ].eq(dataset_name)
                    & batch_data[
                        "task_mode"
                    ].eq(task_mode)
                    & batch_data[
                        "display_model_name"
                    ].eq(model_name)
                ]

                if len(row) != 1:
                    raise RuntimeError(
                        "Could not resolve one latency row for "
                        f"{dataset_name}/{task_mode}/"
                        f"{model_name}/batch={batch_size}."
                    )

                means.append(
                    float(
                        row[
                            mean_column
                        ].iloc[0]
                    )
                )

                mean_value = float(
                    row[
                        mean_column
                    ].iloc[0]
                )

                minimum_value = float(
                    row[
                        minimum_column
                    ].iloc[0]
                )

                maximum_value_for_row = float(
                    row[
                        maximum_column
                    ].iloc[0]
                )

                lower_errors.append(
                    mean_value
                    - minimum_value
                )

                upper_errors.append(
                    maximum_value_for_row
                    - mean_value
                )

            offset = (
                model_index
                - (
                    number_of_models - 1
                ) / 2.0
            ) * bar_width

            axis.bar(
                x_positions + offset,
                means,
                width=bar_width * 0.92,
                yerr=np.vstack(
                    [
                        lower_errors,
                        upper_errors,
                    ]
                ),
                label=(
                    "Random Forest"
                    if model_name == "RandomForest"
                    else model_name
                ),
                color=MODEL_COLORS[
                    model_name
                ],
                edgecolor="#000000",
                linewidth=0.45,
                error_kw={
                    "ecolor": "#000000",
                    "elinewidth": 0.85,
                    "capsize": 2.0,
                    "capthick": 0.85,
                },
                zorder=3,
            )

        axis.set_yscale(
            "log"
        )

        axis.set_ylim(
            y_minimum,
            y_maximum,
        )

        axis.yaxis.set_major_locator(
            LogLocator(
                base=10.0,
                numticks=12,
            )
        )

        axis.yaxis.set_major_formatter(
            FuncFormatter(
                latency_tick_formatter
            )
        )

        axis.yaxis.set_minor_locator(
            LogLocator(
                base=10.0,
                subs=np.arange(
                    2,
                    10,
                )
                * 0.1,
                numticks=100,
            )
        )

        axis.yaxis.set_minor_formatter(
            NullFormatter()
        )

        axis.tick_params(
            axis="y",
            which="both",
            labelleft=True,
            colors="#000000",
            labelcolor="#000000",
            labelsize=TICK_FONT - 2,
        )

        axis.set_ylabel(
            "Median Model-Call Latency\n(ms, logarithmic scale)",
            fontsize=LABEL_FONT - 1,
            color="#000000",
        )

        axis.set_title(
            f"Batch Size = {batch_size}",
            fontsize=LABEL_FONT,
            color="#000000",
            pad=7,
        )

        add_dataset_task_axis_labels(
            axis=axis,
            show_x_axis_title=False,
        )

        axis.grid(
            False
        )

        axis.margins(
            x=0.02
        )

        apply_standard_axis_finish(
            axis
        )

        if row_index == 0:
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
            "Could not construct the controlled CPU legend."
        )

    title_artist = figure.suptitle(
        "Controlled Single-Thread CPU Model-Call Efficiency",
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
            0.953,
        ),
        ncol=7,
        frameon=False,
        fontsize=LEGEND_FONT,
        columnspacing=1.0,
        handlelength=1.4,
        handletextpad=0.4,
        borderaxespad=0.0,
    )

    for legend_text in legend.get_texts():
        legend_text.set_color(
            "#000000"
        )

    x_label_artist = figure.supxlabel(
        "Dataset and Task",
        x=0.5,
        y=0.070,
        ha="center",
        va="center",
        fontsize=LABEL_FONT,
        color="#000000",
    )

    note_artist = figure.text(
        0.5,
        0.010,
        (
            "Bars: mean of five seed-specific median latencies; "
            "whiskers: observed minimum-maximum across seeds.\n"
            "Single-thread CPU with deterministic synthetic transformed "
            "inputs; model-call time only."
        ),
        ha="center",
        va="bottom",
        fontsize=ANNOT_FONT,
        color="#000000",
        linespacing=1.18,
    )

    figure.subplots_adjust(
        left=0.085,
        right=0.995,
        bottom=0.205,
        top=0.885,
        hspace=0.48,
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

    legend_box = (
        legend.get_window_extent(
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

    x_label_box = (
        x_label_artist.get_window_extent(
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

    if boxes_overlap(
        title_box,
        legend_box,
    ):
        raise RuntimeError(
            "Controlled CPU figure title overlaps legend."
        )

    top_panel_title_box = (
        axes[0].title.get_window_extent(
            renderer=renderer
        )
        .transformed(
            inverse
        )
    )

    if boxes_overlap(
        legend_box,
        top_panel_title_box,
    ):
        raise RuntimeError(
            "Controlled CPU legend overlaps the top panel title."
        )

    if boxes_overlap(
            x_label_box,
            note_box,
            padding=0.0,
    ):
        raise RuntimeError(
            "Dataset-and-task title overlaps the methodological note."
        )

    if note_box.y0 < 0.0:
        raise RuntimeError(
            "Controlled CPU note extends beyond the figure."
        )

    if x_label_box.y0 < 0.0:
        raise RuntimeError(
            "Dataset-and-task title extends beyond the figure."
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
            "Controlled CPU PNG was not generated."
        )

    if not pdf_path.exists():
        raise RuntimeError(
            "Controlled CPU PDF was not generated."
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
            f"PNG width is unexpectedly low: {width}."
        )

    if height < 5000:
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
        "y_axis_minimum":
            y_minimum,
        "y_axis_maximum":
            y_maximum,
    }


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

    primary_lock_path = (
        artifact_root
        / "manifests"
        / "locked_final_configurations.json"
    )

    style_lock_path = (
        artifact_root
        / "manifests"
        / "visual_style"
        / "locked_publication_visual_style.json"
    )

    benchmark_audit_path = (
        output_root
        / "audits"
        / "controlled_cpu_benchmark_integrity_summary.json"
    )

    _, primary_lock_sha256 = (
        verify_primary_lock(
            primary_lock_path
        )
    )

    style_manifest = verify_style_lock(
        style_lock_path
    )

    benchmark_audit = verify_benchmark_audit(
        benchmark_audit_path
    )

    if (
        benchmark_audit[
            "lock_sha256"
        ]
        != primary_lock_sha256
    ):
        raise RuntimeError(
            "Controlled CPU benchmark audit is not linked "
            "to the current primary configuration lock."
        )

    benchmark_id = str(
        benchmark_audit[
            "benchmark_id"
        ]
    )

    source_path = (
        output_root
        / "final_results"
        / primary_lock_sha256[:16]
        / "controlled_cpu_benchmark"
        / benchmark_id
        / "controlled_cpu_five_seed_aggregate.csv"
    )

    source = load_aggregate_results(
        source_path
    )

    ordered = ordered_source_table(
        source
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
        / "fig_07_controlled_cpu_efficiency.png"
    )

    pdf_path = (
        figure_directory
        / "fig_07_controlled_cpu_efficiency.pdf"
    )

    source_data_path = (
        source_directory
        / "fig_07_controlled_cpu_efficiency_source.csv"
    )

    manifest_path = (
        manifest_directory
        / "fig_07_controlled_cpu_efficiency_manifest.json"
    )

    source_columns = [
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
        "display_model_name",
        "batch_size",
        "seed_count",
        "input_feature_count",
        "latency_milliseconds_median_mean_across_seeds",
        "latency_milliseconds_median_std_across_seeds",
        "latency_milliseconds_median_minimum_across_seeds",
        "latency_milliseconds_median_maximum_across_seeds",
        "latency_milliseconds_p95_mean_across_seeds",
        "rows_per_second_median_mean_across_seeds",
        "latency_rank",
    ]

    ordered[
        source_columns
    ].to_csv(
        source_data_path,
        index=False,
    )

    rendering = generate_figure(
        source=ordered,
        png_path=png_path,
        pdf_path=pdf_path,
    )

    fastest = (
        ordered.sort_values(
            [
                "dataset",
                "task_mode",
                "batch_size",
                "latency_milliseconds_median_mean_across_seeds",
                "display_model_name",
            ],
            kind="stable",
        )
        .groupby(
            [
                "dataset",
                "task_mode",
                "batch_size",
            ],
            sort=False,
            group_keys=False,
        )
        .head(1)
        .reset_index(drop=True)
    )

    manifest = {
        "generated_utc":
            utc_now(),
        "figure_identity":
            "controlled_single_thread_cpu_efficiency",
        "primary_configuration_lock_sha256":
            primary_lock_sha256,
        "publication_style_lock_sha256":
            style_manifest[
                "style_lock_sha256"
            ],
        "controlled_cpu_benchmark_id":
            benchmark_id,
        "source_result_path":
            str(source_path),
        "source_result_sha256":
            sha256_file(
                source_path
            ),
        "source_row_count":
            len(ordered),
        "aggregate_group_count":
            112,
        "dataset_task_count":
            8,
        "model_count":
            7,
        "batch_sizes":
            BATCH_SIZE_ORDER,
        "metric":
            "median_model_call_latency_milliseconds",
        "aggregation": (
            "mean_across_five_seed_specific_median_latencies"
        ),
        "uncertainty": (
            "observed_minimum_to_maximum_across_five_"
            "seed_specific_median_latencies"
        ),
        "execution_conditions": {
            "device":
                "cpu",
            "cpu_threads":
                1,
            "synthetic_transformed_inputs_only":
                True,
            "model_call_only":
                True,
            "input_conversion_timed":
                False,
            "preprocessing_timed":
                False,
            "feature_extraction_timed":
                False,
            "disk_io_timed":
                False,
        },
        "training_performed":
            False,
        "test_data_accessed":
            False,
        "test_predictions_accessed":
            False,
        "test_metrics_accessed":
            False,
        "test_inference_performed":
            False,
        "font_family":
            "Times New Roman",
        "publication_dpi":
            PUB_DPI,
        "png_path":
            str(png_path),
        "pdf_path":
            str(pdf_path),
        "source_data_path":
            str(source_data_path),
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
        "\nFastest model by dataset-task and batch size:\n"
    )

    print(
        fastest[
            [
                "dataset",
                "task_mode",
                "batch_size",
                "display_model_name",
                "latency_milliseconds_median_mean_across_seeds",
                "rows_per_second_median_mean_across_seeds",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nControlled CPU efficiency figure generated."
    )

    print(
        f"Benchmark ID: {benchmark_id}"
    )

    print(
        f"Source rows verified: {len(ordered)}"
    )

    print(
        "Single-thread CPU: True"
    )

    print(
        "Synthetic transformed inputs only: True"
    )

    print(
        "Training performed: False"
    )

    print(
        "Test data accessed: False"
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

    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")
    print(
        f"Saved source data: "
        f"{source_data_path}"
    )
    print(f"Saved manifest: {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())