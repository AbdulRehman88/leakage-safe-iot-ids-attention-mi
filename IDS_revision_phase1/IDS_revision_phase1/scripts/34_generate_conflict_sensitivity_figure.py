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
    "Edge",
    "MQTT",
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

REQUIRED_SHIFT_COLUMNS = {
    "dataset",
    "task_mode",
    "model_family",
    "model_name",
    "seed_count",
    "test_macro_f1_shift_mean",
    "test_macro_f1_shift_std",
    "test_macro_f1_shift_median",
    "test_macro_f1_shift_minimum",
    "test_macro_f1_shift_maximum",
    "test_macro_f1_shift_ci95_lower",
    "test_macro_f1_shift_ci95_upper",
    "test_macro_f1_sensitivity_better_seeds",
    "test_macro_f1_approximately_equal_seeds",
    "test_macro_f1_primary_better_seeds",
    "primary_test_macro_f1_mean",
    "sensitivity_test_macro_f1_mean",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the manuscript-ready conflict-group "
            "exclusion sensitivity figure from the locked "
            "primary and sensitivity results."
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


def verify_digest_lock(
    path: Path,
    label: str,
) -> tuple[dict[str, Any], str]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {label}: {path}"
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
            f"{label} SHA-256 mismatch."
        )

    if bool(
        manifest.get(
            "test_metrics_used_for_selection",
            True,
        )
    ):
        raise RuntimeError(
            f"{label} indicates test-informed selection."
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


def verify_evaluation_audit(
    path: Path,
    expected_runs: int,
    label: str,
    require_no_retuning: bool = False,
) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {label}: {path}"
        )

    audit = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not bool(
        audit.get(
            "all_passed",
            False,
        )
    ):
        raise RuntimeError(
            f"{label} did not pass."
        )

    if int(
        audit.get(
            "passed_runs",
            0,
        )
    ) != expected_runs:
        raise RuntimeError(
            f"{label}: expected {expected_runs} "
            f"passed runs."
        )

    if require_no_retuning:
        if bool(
            audit.get(
                "retuning_performed",
                True,
            )
        ):
            raise RuntimeError(
                f"{label} indicates sensitivity retuning."
            )

    return audit


def load_shift_results(
    path: Path,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing sensitivity-shift results: {path}"
        )

    frame = pd.read_csv(
        path
    )

    missing = REQUIRED_SHIFT_COLUMNS - set(
        frame.columns
    )

    if missing:
        raise KeyError(
            "Sensitivity-shift file is missing columns: "
            f"{sorted(missing)}"
        )

    if len(frame) != 28:
        raise RuntimeError(
            "Expected 28 sensitivity-shift rows, "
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
        "seed_count",
        "test_macro_f1_sensitivity_better_seeds",
        "test_macro_f1_approximately_equal_seeds",
        "test_macro_f1_primary_better_seeds",
    ]

    for column in integer_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise",
        ).astype(int)

    numeric_columns = [
        "test_macro_f1_shift_mean",
        "test_macro_f1_shift_std",
        "test_macro_f1_shift_median",
        "test_macro_f1_shift_minimum",
        "test_macro_f1_shift_maximum",
        "test_macro_f1_shift_ci95_lower",
        "test_macro_f1_shift_ci95_upper",
        "primary_test_macro_f1_mean",
        "sensitivity_test_macro_f1_mean",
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
            "Sensitivity comparisons do not all contain five seeds."
        )

    direction_counts = (
        frame[
            "test_macro_f1_sensitivity_better_seeds"
        ]
        + frame[
            "test_macro_f1_approximately_equal_seeds"
        ]
        + frame[
            "test_macro_f1_primary_better_seeds"
        ]
    )

    if not direction_counts.eq(
        frame["seed_count"]
    ).all():
        raise RuntimeError(
            "Seed-direction counts do not sum to five."
        )

    recomputed_shift = (
        frame[
            "sensitivity_test_macro_f1_mean"
        ]
        - frame[
            "primary_test_macro_f1_mean"
        ]
    )

    if not np.allclose(
        recomputed_shift.to_numpy(
            dtype=np.float64
        ),
        frame[
            "test_macro_f1_shift_mean"
        ].to_numpy(
            dtype=np.float64
        ),
        rtol=0.0,
        atol=1e-12,
    ):
        raise RuntimeError(
            "Reported mean shifts do not equal "
            "sensitivity mean minus primary mean."
        )

    if (
        frame[
            "test_macro_f1_shift_std"
        ] < 0
    ).any():
        raise RuntimeError(
            "Negative shift standard deviation detected."
        )

    if set(
        frame["dataset"]
    ) != set(
        DATASET_ORDER
    ):
        raise RuntimeError(
            "Unexpected sensitivity dataset set."
        )

    if set(
        frame["task_mode"]
    ) != set(
        TASK_ORDER
    ):
        raise RuntimeError(
            "Unexpected sensitivity task set."
        )

    if set(
        frame[
            "display_model_name"
        ]
    ) != set(
        MODEL_ORDER
    ):
        raise RuntimeError(
            "Unexpected sensitivity model set."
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
            "Duplicate dataset-task-model sensitivity rows."
        )

    expected_combinations = (
        len(DATASET_ORDER)
        * len(TASK_ORDER)
        * len(MODEL_ORDER)
    )

    if len(frame) != expected_combinations:
        raise RuntimeError(
            "Sensitivity result grid is incomplete."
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

    return (
        ordered.sort_values(
            [
                "_task_rank",
                "_dataset_rank",
                "_model_rank",
            ],
            kind="stable",
        )
        .drop(
            columns=[
                "_dataset_rank",
                "_task_rank",
                "_model_rank",
            ]
        )
        .reset_index(drop=True)
    )


def panel_title(
    dataset_name: str,
    task_mode: str,
) -> str:
    task_display = (
        "Binary"
        if task_mode == "binary"
        else "Multiclass"
    )

    return (
        f"{pretty_dataset_name(dataset_name)} "
        f"{task_display}"
    )


def generate_figure(
    source: pd.DataFrame,
    png_path: Path,
    pdf_path: Path,
) -> dict[str, Any]:
    set_publication_style()

    figure, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(15.5, 9.5),
        sharex=True,
        facecolor="#FFFFFF",
    )

    y_positions = np.arange(
        len(MODEL_ORDER),
        dtype=np.float64,
    )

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

            panel = (
                source.loc[
                    source[
                        "dataset"
                    ].eq(dataset_name)
                    & source[
                        "task_mode"
                    ].eq(task_mode)
                ]
                .set_index(
                    "display_model_name"
                )
                .loc[
                    MODEL_ORDER
                ]
                .reset_index()
            )

            shifts = panel[
                "test_macro_f1_shift_mean"
            ].to_numpy(
                dtype=np.float64
            )

            shift_std = panel[
                "test_macro_f1_shift_std"
            ].to_numpy(
                dtype=np.float64
            )

            colors = [
                MODEL_COLORS[
                    model_name
                ]
                for model_name in MODEL_ORDER
            ]

            axis.barh(
                y_positions,
                shifts,
                xerr=shift_std,
                height=0.64,
                color=colors,
                edgecolor="#000000",
                linewidth=0.65,
                error_kw={
                    "ecolor": "#000000",
                    "elinewidth": 1.0,
                    "capsize": 3.0,
                    "capthick": 1.0,
                },
                zorder=3,
            )

            axis.axvline(
                0.0,
                color="#000000",
                linewidth=1.15,
                linestyle="-",
                zorder=2,
            )

            axis.set_yticks(
                y_positions
            )

            axis.set_yticklabels(
                [
                    "Random Forest"
                    if model_name == "RandomForest"
                    else model_name
                    for model_name in MODEL_ORDER
                ],
                fontsize=TICK_FONT - 2,
            )

            if column_index == 0:
                axis.set_ylabel(
                    "Model",
                    fontsize=LABEL_FONT - 1,
                    color="#000000",
                    labelpad=10,
                )

            axis.invert_yaxis()

            for tick_label, model_name in zip(
                axis.get_yticklabels(),
                MODEL_ORDER,
            ):
                tick_label.set_color(
                    MODEL_COLORS[
                        model_name
                    ]
                )

            axis.set_title(
                panel_title(
                    dataset_name,
                    task_mode,
                ),
                fontsize=LABEL_FONT,
                color="#000000",
                pad=7,
            )

            axis.set_xlim(
                -0.10,
                0.10,
            )

            axis.set_xticks(
                [
                    -0.10,
                    -0.05,
                    0.00,
                    0.05,
                    0.10,
                ]
            )

            axis.tick_params(
                axis="both",
                which="major",
                colors="#000000",
                labelcolor="#000000",
                labelsize=TICK_FONT - 2,
            )

            # Explicitly display x-axis tick values on all panels,
            # even though the panels share the same x-scale.
            axis.tick_params(
                axis="x",
                which="both",
                labelbottom=True,
            )

            if row_index == 1:
                axis.set_xlabel(
                    r"$\Delta$ Test Macro-F1",
                    fontsize=LABEL_FONT - 1,
                    color="#000000",
                )

            axis.grid(
                False
            )

            apply_standard_axis_finish(
                axis
            )

    title_artist = figure.suptitle(
        "Conflict-Group Exclusion Sensitivity",
        fontsize=TITLE_FONT,
        color="#000000",
        x=0.5,
        y=0.985,
        ha="center",
        va="top",
    )

    subtitle_artist = figure.text(
        0.5,
        0.944,
        (
            r"$\Delta$ = conflict-group exclusion "
            r"$-$ primary group-contained policy"
        ),
        ha="center",
        va="top",
        fontsize=ANNOT_FONT + 1,
        color="#000000",
    )

    note_artist = figure.text(
        0.995,
        0.014,
        (
            "Positive values favor conflicting-group exclusion; "
            "error bars show SD across five seed-wise shifts. "
            "Descriptive comparison only because retained samples differ."
        ),
        ha="right",
        va="bottom",
        fontsize=ANNOT_FONT,
        color="#000000",
    )

    figure.subplots_adjust(
        left=0.145,
        right=0.992,
        bottom=0.115,
        top=0.875,
        wspace=0.26,
        hspace=0.28,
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

    subtitle_box = (
        subtitle_artist.get_window_extent(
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
        subtitle_box,
    ):
        raise RuntimeError(
            "Figure title overlaps the sensitivity subtitle."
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
            subtitle_box,
            panel_title_box,
        ):
            raise RuntimeError(
                "Sensitivity subtitle overlaps a top-row "
                f"panel title at column {column_index}."
            )

    if note_box.y0 < 0.0:
        raise RuntimeError(
            "Figure note extends beyond the bottom boundary."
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
            "Sensitivity PNG was not generated."
        )

    if not pdf_path.exists():
        raise RuntimeError(
            "Sensitivity PDF was not generated."
        )

    with Image.open(
        png_path
    ) as image:
        width, height = image.size

        dpi = image.info.get(
            "dpi",
            (None, None),
        )

    if width < 7000:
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

    sensitivity_lock_path = (
        artifact_root
        / "manifests"
        / "locked_conflict_sensitivity_configurations.json"
    )

    primary_audit_path = (
        output_root
        / "audits"
        / "final_evaluation_integrity_summary.json"
    )

    sensitivity_audit_path = (
        output_root
        / "audits"
        / "conflict_sensitivity_integrity_summary.json"
    )

    style_lock_path = (
        artifact_root
        / "manifests"
        / "visual_style"
        / "locked_publication_visual_style.json"
    )

    (
        primary_lock,
        primary_lock_sha256,
    ) = verify_digest_lock(
        primary_lock_path,
        "primary configuration lock",
    )

    (
        sensitivity_lock,
        sensitivity_lock_sha256,
    ) = verify_digest_lock(
        sensitivity_lock_path,
        "sensitivity configuration lock",
    )

    if (
        sensitivity_lock[
            "source_primary_lock_sha256"
        ]
        != primary_lock_sha256
    ):
        raise RuntimeError(
            "Sensitivity lock is not linked to the "
            "current primary configuration lock."
        )

    verify_evaluation_audit(
        primary_audit_path,
        expected_runs=280,
        label="primary evaluation audit",
    )

    verify_evaluation_audit(
        sensitivity_audit_path,
        expected_runs=140,
        label="sensitivity evaluation audit",
        require_no_retuning=True,
    )

    style_manifest = verify_style_lock(
        style_lock_path
    )

    source_path = (
        output_root
        / "conflict_sensitivity_results"
        / sensitivity_lock_sha256[:16]
        / "primary_vs_sensitivity_aggregate_shifts.csv"
    )

    source = load_shift_results(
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
        / "fig_06_conflict_group_exclusion_sensitivity.png"
    )

    pdf_path = (
        figure_directory
        / "fig_06_conflict_group_exclusion_sensitivity.pdf"
    )

    source_data_path = (
        source_directory
        / "fig_06_conflict_group_exclusion_sensitivity_source.csv"
    )

    manifest_path = (
        manifest_directory
        / "fig_06_conflict_group_exclusion_sensitivity_manifest.json"
    )

    source_columns = [
        "dataset",
        "task_mode",
        "model_family",
        "model_name",
        "display_model_name",
        "seed_count",
        "primary_test_macro_f1_mean",
        "sensitivity_test_macro_f1_mean",
        "test_macro_f1_shift_mean",
        "test_macro_f1_shift_std",
        "test_macro_f1_shift_median",
        "test_macro_f1_shift_minimum",
        "test_macro_f1_shift_maximum",
        "test_macro_f1_shift_ci95_lower",
        "test_macro_f1_shift_ci95_upper",
        "test_macro_f1_sensitivity_better_seeds",
        "test_macro_f1_approximately_equal_seeds",
        "test_macro_f1_primary_better_seeds",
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

    manifest = {
        "generated_utc":
            utc_now(),
        "figure_identity":
            "conflict_group_exclusion_sensitivity",
        "primary_configuration_lock_sha256":
            primary_lock_sha256,
        "sensitivity_configuration_lock_sha256":
            sensitivity_lock_sha256,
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
        "dataset_count":
            len(DATASET_ORDER),
        "task_count":
            len(TASK_ORDER),
        "model_count":
            len(MODEL_ORDER),
        "metric":
            "test_macro_f1_shift",
        "shift_definition":
            "conflict_group_exclusion_minus_primary_policy",
        "uncertainty":
            "standard_deviation_across_five_seed_wise_shifts",
        "interpretive_constraint": (
            "Primary and conflict-exclusion policies retain "
            "different sample sets; comparisons are descriptive "
            "robustness diagnostics rather than paired "
            "sample-level inferential tests."
        ),
        "sensitivity_retuning_performed":
            False,
        "training_performed":
            False,
        "new_test_inference_performed":
            False,
        "test_metrics_used_for_selection":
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

    largest_positive = (
        ordered.sort_values(
            "test_macro_f1_shift_mean",
            ascending=False,
            kind="stable",
        )
        .head(5)
    )

    largest_negative = (
        ordered.sort_values(
            "test_macro_f1_shift_mean",
            ascending=True,
            kind="stable",
        )
        .head(5)
    )

    print(
        "\nLargest positive Macro-F1 shifts:\n"
    )

    print(
        largest_positive[
            [
                "dataset",
                "task_mode",
                "display_model_name",
                "test_macro_f1_shift_mean",
                "test_macro_f1_shift_std",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nLargest negative Macro-F1 shifts:\n"
    )

    print(
        largest_negative[
            [
                "dataset",
                "task_mode",
                "display_model_name",
                "test_macro_f1_shift_mean",
                "test_macro_f1_shift_std",
            ]
        ].to_string(
            index=False
        )
    )

    print(
        "\nConflict-group exclusion sensitivity figure generated."
    )

    print(
        f"Source rows verified: {len(ordered)}"
    )

    print(
        "Sensitivity retuning performed: False"
    )

    print(
        "New training performed: False"
    )

    print(
        "New test inference performed: False"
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