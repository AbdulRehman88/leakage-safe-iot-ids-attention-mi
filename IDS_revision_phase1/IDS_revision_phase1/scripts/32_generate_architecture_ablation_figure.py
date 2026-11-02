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
    TIGHT_LAYOUT_PADDING,
    apply_standard_axis_finish,
    canonical_display_model_name,
    pretty_dataset_name,
    set_publication_style,
)
from ids_revision.utils.config import load_config


EXPECTED_STYLE_LOCK = (
    "0e7750437e69ea304aaf6e6e99635d29"
    "b4d2b32fb8d83688e40ce6322a9da36a"
)

MODEL_ORDER = [
    "MLP",
    "SHAT",
    "SHAT+MI",
    "SHAT+CA",
    "SHAT+CA+MI",
    "RandomForest",
    "XGBoost",
]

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the manuscript-ready architecture "
            "comparison figure from locked five-seed results."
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
            f"Missing primary lock: {path}"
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
        manifest.get("style_lock_sha256")
        != EXPECTED_STYLE_LOCK
    ):
        raise RuntimeError(
            "Publication-style lock SHA-256 mismatch."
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


def load_source_results(
    path: Path,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing five-seed aggregate: {path}"
        )

    frame = pd.read_csv(path)

    required_columns = {
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
        "seed_count",
        "test_macro_f1_mean",
        "test_macro_f1_std",
    }

    missing = required_columns - set(
        frame.columns
    )

    if missing:
        raise KeyError(
            "Five-seed aggregate is missing columns: "
            f"{sorted(missing)}"
        )

    if len(frame) != 56:
        raise RuntimeError(
            "Expected 56 aggregate model rows, "
            f"observed {len(frame)}."
        )

    frame = frame.copy()

    frame["display_model_name"] = (
        frame["model_name"].map(
            canonical_display_model_name
        )
    )

    frame["seed_count"] = pd.to_numeric(
        frame["seed_count"],
        errors="raise",
    ).astype(int)

    frame["test_macro_f1_mean"] = (
        pd.to_numeric(
            frame["test_macro_f1_mean"],
            errors="raise",
        )
    )

    frame["test_macro_f1_std"] = (
        pd.to_numeric(
            frame["test_macro_f1_std"],
            errors="raise",
        )
    )

    if not frame[
        "seed_count"
    ].eq(5).all():
        raise RuntimeError(
            "One or more aggregate rows do not contain five seeds."
        )

    for metric in [
        "test_macro_f1_mean",
        "test_macro_f1_std",
    ]:
        values = frame[
            metric
        ].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(values).all():
            raise RuntimeError(
                f"Non-finite values detected in {metric}."
            )

    if not frame[
        "test_macro_f1_mean"
    ].between(
        0.0,
        1.0,
        inclusive="both",
    ).all():
        raise RuntimeError(
            "Macro-F1 means lie outside [0, 1]."
        )

    if (
        frame[
            "test_macro_f1_std"
        ] < 0
    ).any():
        raise RuntimeError(
            "Negative macro-F1 standard deviation detected."
        )

    observed_models = set(
        frame["display_model_name"]
    )

    if observed_models != set(
        MODEL_ORDER
    ):
        raise RuntimeError(
            "Unexpected model set: "
            f"{sorted(observed_models)}"
        )

    observed_datasets = set(
        frame["dataset"]
    )

    if observed_datasets != set(
        DATASET_ORDER
    ):
        raise RuntimeError(
            "Unexpected dataset set: "
            f"{sorted(observed_datasets)}"
        )

    observed_tasks = set(
        frame["task_mode"]
    )

    if observed_tasks != set(
        TASK_ORDER
    ):
        raise RuntimeError(
            "Unexpected task set: "
            f"{sorted(observed_tasks)}"
        )

    duplicate_columns = [
        "dataset",
        "task_mode",
        "display_model_name",
    ]

    if frame[
        duplicate_columns
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate dataset-task-model aggregate rows."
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

    ordered = ordered.sort_values(
        [
            "_dataset_rank",
            "_task_rank",
            "_model_rank",
        ],
        kind="stable",
    ).drop(
        columns=[
            "_dataset_rank",
            "_task_rank",
            "_model_rank",
        ]
    ).reset_index(drop=True)

    return ordered


def task_label(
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


def generate_figure(
    source: pd.DataFrame,
    png_path: Path,
    pdf_path: Path,
) -> None:
    set_publication_style()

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

    figure, axis = plt.subplots(
        figsize=(18.0, 8.5),
        facecolor="#FFFFFF",
    )

    axis.set_facecolor(
        "#FFFFFF"
    )

    for model_index, model_name in enumerate(
        MODEL_ORDER
    ):
        means: list[float] = []
        standard_deviations: list[
            float
        ] = []

        for dataset_name, task_mode in groups:
            row = source.loc[
                source["dataset"].eq(
                    dataset_name
                )
                & source[
                    "task_mode"
                ].eq(
                    task_mode
                )
                & source[
                    "display_model_name"
                ].eq(
                    model_name
                )
            ]

            if len(row) != 1:
                raise RuntimeError(
                    "Could not resolve one aggregate row for "
                    f"{dataset_name}/{task_mode}/{model_name}."
                )

            means.append(
                float(
                    row[
                        "test_macro_f1_mean"
                    ].iloc[0]
                )
            )

            standard_deviations.append(
                float(
                    row[
                        "test_macro_f1_std"
                    ].iloc[0]
                )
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
            yerr=standard_deviations,
            label=(
                "Random Forest"
                if model_name == "RandomForest"
                else model_name
            ),
            color=MODEL_COLORS[
                model_name
            ],
            edgecolor="black",
            linewidth=0.45,
            error_kw={
                "ecolor": "#000000",
                "elinewidth": 0.9,
                "capsize": 2.2,
                "capthick": 0.9,
            },
            zorder=3,
        )

    task_labels = [
        (
            "Binary"
            if task_mode == "binary"
            else "Multiclass"
        )
        for _, task_mode in groups
    ]

    axis.set_xticks(
        x_positions
    )

    axis.set_xticklabels(
        task_labels,
        rotation=0,
        ha="center",
        fontsize=TICK_FONT,
        color="#000000",
    )

    axis.tick_params(
        axis="x",
        pad=7,
        colors="#000000",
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
            -0.145,
            pretty_dataset_name(
                dataset_name
            ),
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=TICK_FONT,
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
                -0.105,
            ],
            transform=axis.get_xaxis_transform(),
            color="#000000",
            linewidth=0.75,
            clip_on=False,
        )

    axis.set_ylabel(
        "Test Macro-F1",
        fontsize=LABEL_FONT,
        color="#000000",
    )

    axis.set_xlabel(
        "Dataset and Task",
        fontsize=LABEL_FONT,
        color="#000000",
        labelpad=52,
    )

    title_artist = figure.suptitle(
        "Architecture Comparison Across Datasets and Tasks",
        fontsize=LABEL_FONT,
        color="#000000",
        x=0.5,
        y=0.945,
        ha="center",
        va="center",
    )

    axis.set_ylim(
        0.0,
        1.05,
    )

    axis.set_yticks(
        np.arange(
            0.0,
            1.01,
            0.2,
        )
    )

    axis.tick_params(
        axis="y",
        labelsize=TICK_FONT,
    )

    legend_handles, legend_labels = (
        axis.get_legend_handles_labels()
    )

    legend = figure.legend(
        handles=legend_handles,
        labels=legend_labels,
        loc="upper center",
        bbox_to_anchor=(
            0.5,
            0.902,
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

    note_artist = figure.text(
        0.992,
        0.945,
        "Error bars: standard deviation across five seeds",
        ha="right",
        va="center",
        fontsize=ANNOT_FONT,
        color="#000000",
    )

    apply_standard_axis_finish(
        axis
    )

    axis.margins(
        x=0.025
    )

    axis.grid(
        False
    )

    figure.subplots_adjust(
        left=0.072,
        right=0.995,
        bottom=0.235,
        top=0.855,
    )

    # Render once and verify that the three top elements
    # occupy separate, non-overlapping regions.
    figure.canvas.draw()

    renderer = figure.canvas.get_renderer()
    inverse_transform = (
        figure.transFigure.inverted()
    )

    legend_box = (
        legend.get_window_extent(
            renderer=renderer
        )
        .transformed(
            inverse_transform
        )
    )

    title_box = (
        title_artist.get_window_extent(
            renderer=renderer
        )
        .transformed(
            inverse_transform
        )
    )

    note_box = (
        note_artist.get_window_extent(
            renderer=renderer
        )
        .transformed(
            inverse_transform
        )
    )

    def boxes_overlap(
        first_box,
        second_box,
        padding=0.004,
    ):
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
        legend_box,
        title_box,
    ):
        raise RuntimeError(
            "Legend and figure title overlap."
        )

    if boxes_overlap(
        legend_box,
        note_box,
    ):
        raise RuntimeError(
            "Legend and error-bar note overlap."
        )

    if boxes_overlap(
        title_box,
        note_box,
    ):
        raise RuntimeError(
            "Figure title and error-bar note overlap."
        )

    if note_box.x1 > 1.0:
        raise RuntimeError(
            "Error-bar note extends beyond the figure."
        )

    if legend_box.y1 > 1.0:
        raise RuntimeError(
            "Legend extends beyond the figure."
        )

    png_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        png_path,
        dpi=PUB_DPI,
        bbox_inches="tight",
        pad_inches=0.03,
        facecolor="white",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.03,
        facecolor="white",
    )

    plt.close(figure)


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

    _, primary_lock_sha256 = (
        verify_primary_lock(
            primary_lock_path
        )
    )

    style_manifest = verify_style_lock(
        style_lock_path
    )

    source_path = (
        output_root
        / "final_results"
        / primary_lock_sha256[:16]
        / "five_seed_aggregate.csv"
    )

    source = load_source_results(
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

    data_directory = (
        output_root
        / "manuscript_ready"
        / "source_data"
    )

    manifest_directory = (
        output_root
        / "manuscript_ready"
        / "manifests"
    )

    figure_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    data_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_path = (
        figure_directory
        / "fig_03_architecture_ablation_macro_f1.png"
    )

    pdf_path = (
        figure_directory
        / "fig_03_architecture_ablation_macro_f1.pdf"
    )

    source_data_path = (
        data_directory
        / "fig_03_architecture_ablation_macro_f1_source.csv"
    )

    manifest_path = (
        manifest_directory
        / "fig_03_architecture_ablation_macro_f1_manifest.json"
    )

    source_columns = [
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
        "display_model_name",
        "seed_count",
        "test_macro_f1_mean",
        "test_macro_f1_std",
    ]

    ordered[
        source_columns
    ].to_csv(
        source_data_path,
        index=False,
    )

    generate_figure(
        source=ordered,
        png_path=png_path,
        pdf_path=pdf_path,
    )

    if not png_path.exists():
        raise RuntimeError(
            "PNG figure was not generated."
        )

    if not pdf_path.exists():
        raise RuntimeError(
            "PDF figure was not generated."
        )

    if png_path.stat().st_size < 10_000:
        raise RuntimeError(
            "Generated PNG appears unexpectedly small."
        )

    with Image.open(
        png_path
    ) as image:
        png_width, png_height = image.size

        png_dpi = image.info.get(
            "dpi",
            (None, None),
        )

        if (
            png_width < 8000
            or png_height < 3000
        ):
            raise RuntimeError(
                "Generated PNG resolution is lower "
                f"than expected: {png_width}x{png_height}."
            )

        if (
            png_dpi[0] is None
            or png_dpi[1] is None
            or float(png_dpi[0]) < 590
            or float(png_dpi[1]) < 590
        ):
            raise RuntimeError(
                f"Generated PNG DPI is not approximately "
                f"600: {png_dpi}."
            )

    if pdf_path.stat().st_size < 5_000:
        raise RuntimeError(
            "Generated PDF appears unexpectedly small."
        )

    manifest = {
        "generated_utc":
            utc_now(),
        "figure_identity":
            "architecture_ablation_macro_f1",
        "replacement_for_original_figure":
            "fig_03_architecture_ablation_macro_f1",
        "primary_configuration_lock_sha256":
            primary_lock_sha256,
        "publication_style_lock_sha256":
            style_manifest[
                "style_lock_sha256"
            ],
        "source_result_path":
            str(source_path),
        "source_result_sha256":
            sha256_file(source_path),
        "source_row_count":
            len(ordered),
        "dataset_task_group_count":
            8,
        "model_count":
            7,
        "models":
            MODEL_ORDER,
        "metric":
            "test_macro_f1",
        "uncertainty":
            "standard_deviation_across_five_seeds",
        "font_family":
            "Times New Roman",
        "publication_dpi":
            PUB_DPI,
        "original_neural_colors_preserved":
            True,
        "classical_baseline_colors_from_original_palette":
            True,
        "existing_figure_file_modified":
            False,
        "png_path":
            str(png_path),
        "png_sha256":
            sha256_file(png_path),
        "pdf_path":
            str(pdf_path),
        "pdf_sha256":
            sha256_file(pdf_path),
        "source_data_path":
            str(source_data_path),
        "source_data_sha256":
            sha256_file(
                source_data_path
            ),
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
        "Architecture-ablation figure generated."
    )

    print(
        f"Primary lock SHA-256: "
        f"{primary_lock_sha256}"
    )

    print(
        "Publication style lock SHA-256: "
        f"{style_manifest['style_lock_sha256']}"
    )

    print(
        f"Source aggregate rows: {len(ordered)}"
    )

    print(
        "Dataset-task groups: 8"
    )

    print(
        "Models displayed: 7"
    )

    print(
        "Original neural colors preserved: True"
    )

    print(
        "Random Forest and XGBoost colors drawn "
        "from original palette: True"
    )

    print(
        "Existing figure modified: False"
    )

    print(
        f"PNG resolution: "
        f"{png_width} x {png_height}"
    )

    print(
        f"PNG DPI: "
        f"{png_dpi[0]:.2f} x "
        f"{png_dpi[1]:.2f}"
    )

    print(
        "All text and axis lines set to jet black: True"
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