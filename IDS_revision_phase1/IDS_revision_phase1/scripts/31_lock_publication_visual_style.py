from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from matplotlib import font_manager

from ids_revision.reporting.publication_style import (
    ANNOT_FONT,
    AXES_LINE_WIDTH,
    BASE_FONT,
    CONFUSION_MATRIX_COLORS,
    DISTRIBUTION_EDGE_COLOR,
    DISTRIBUTION_FILL_COLOR,
    FONT_FAMILY,
    LABEL_FONT,
    LEGEND_FONT,
    MODEL_COLORS,
    ORIGINAL_LINE_COLORS,
    ORIGINAL_NEURAL_MODEL_COLORS,
    PUB_DPI,
    TICK_FONT,
    TIGHT_LAYOUT_PADDING,
    TITLE_FONT,
)
from ids_revision.utils.config import load_config


EXPECTED_NEURAL_COLORS = {
    "MLP": "#005F56",
    "SHAT": "#37C6A3",
    "SHAT+MI": "#A8E6CF",
    "SHAT+CA": "#FFD166",
    "SHAT+CA+MI": "#5E548E",
}


EXPECTED_EXTENDED_COLORS = {
    **EXPECTED_NEURAL_COLORS,
    "RandomForest": "#118AB2",
    "XGBoost": "#EF476F",
}


EXPECTED_CONFUSION_MATRIX_COLORS = [
    "#FFFFFF",
    "#EAF4FF",
    "#BBDDF6",
    "#6BAED6",
    "#2171B5",
    "#08306B",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify and lock the original IDS manuscript "
            "visual style for all revised figures."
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


def canonical_sha256(
    payload: dict[str, Any],
) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(
        encoded
    ).hexdigest()


def main() -> int:
    args = parse_args()
    config = load_config(
        args.config
    )

    if PUB_DPI != 600:
        raise RuntimeError(
            "Publication DPI differs from the original style."
        )

    expected_fonts = {
        "base": 18,
        "title": 22,
        "label": 20,
        "tick": 18,
        "legend": 17,
        "annotation": 16,
    }

    observed_fonts = {
        "base": BASE_FONT,
        "title": TITLE_FONT,
        "label": LABEL_FONT,
        "tick": TICK_FONT,
        "legend": LEGEND_FONT,
        "annotation": ANNOT_FONT,
    }

    if observed_fonts != expected_fonts:
        raise RuntimeError(
            "Font sizes differ from the original style."
        )

    if FONT_FAMILY != "Times New Roman":
        raise RuntimeError(
            "Font family differs from the original style."
        )

    if (
        ORIGINAL_NEURAL_MODEL_COLORS
        != EXPECTED_NEURAL_COLORS
    ):
        raise RuntimeError(
            "Original neural-model palette mismatch."
        )

    if MODEL_COLORS != EXPECTED_EXTENDED_COLORS:
        raise RuntimeError(
            "Extended model palette mismatch."
        )

    if (
        CONFUSION_MATRIX_COLORS
        != EXPECTED_CONFUSION_MATRIX_COLORS
    ):
        raise RuntimeError(
            "Confusion-matrix palette mismatch."
        )

    if DISTRIBUTION_FILL_COLOR != "#2FBF71":
        raise RuntimeError(
            "Distribution fill color mismatch."
        )

    if DISTRIBUTION_EDGE_COLOR != "#064E3B":
        raise RuntimeError(
            "Distribution edge color mismatch."
        )

    if AXES_LINE_WIDTH != 1.15:
        raise RuntimeError(
            "Axis line width mismatch."
        )

    if TIGHT_LAYOUT_PADDING != 0.8:
        raise RuntimeError(
            "Tight-layout padding mismatch."
        )

    try:
        resolved_font_path = (
            font_manager.findfont(
                FONT_FAMILY,
                fallback_to_default=False,
            )
        )

        font_available = True

    except Exception:
        resolved_font_path = None
        font_available = False

    palette_rows = [
        {
            "model_name":
                model_name,
            "color_hex":
                color_hex,
            "mapping_status": (
                "preserved_original"
                if model_name
                in EXPECTED_NEURAL_COLORS
                else "extended_from_original_line_palette"
            ),
        }
        for model_name, color_hex
        in MODEL_COLORS.items()
    ]

    output_directory = (
        Path(
            config["paths"][
                "artifact_dir"
            ]
        )
        / "manifests"
        / "visual_style"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    palette_path = (
        output_directory
        / "locked_model_color_mapping.csv"
    )

    manifest_path = (
        output_directory
        / "locked_publication_visual_style.json"
    )

    pd.DataFrame(
        palette_rows
    ).to_csv(
        palette_path,
        index=False,
    )

    core_manifest = {
        "schema_version": 1,
        "style_identity":
            "original_ids_manuscript_publication_style",
        "source_of_truth": {
            "plotting_script":
                "generate_paper_tables_figures_publication.py",
            "manuscript_proof":
                "IoT-68481-2026_Proof_hi.pdf",
        },
        "font": {
            "family":
                FONT_FAMILY,
            "available_on_current_system":
                font_available,
            "resolved_font_path":
                resolved_font_path,
            "base_size":
                BASE_FONT,
            "title_size":
                TITLE_FONT,
            "label_size":
                LABEL_FONT,
            "tick_size":
                TICK_FONT,
            "legend_size":
                LEGEND_FONT,
            "annotation_size":
                ANNOT_FONT,
        },
        "rendering": {
            "dpi":
                PUB_DPI,
            "axes_line_width":
                AXES_LINE_WIDTH,
            "tight_layout_padding":
                TIGHT_LAYOUT_PADDING,
            "pdf_fonttype":
                42,
            "ps_fonttype":
                42,
        },
        "model_colors":
            MODEL_COLORS,
        "original_neural_model_colors":
            ORIGINAL_NEURAL_MODEL_COLORS,
        "random_forest_color_source":
            "unused_original_LINE_COLORS_entry_5",
        "xgboost_color_source":
            "unused_original_LINE_COLORS_entry_6",
        "original_line_colors":
            ORIGINAL_LINE_COLORS,
        "confusion_matrix_colors":
            CONFUSION_MATRIX_COLORS,
        "distribution_fill_color":
            DISTRIBUTION_FILL_COLOR,
        "distribution_edge_color":
            DISTRIBUTION_EDGE_COLOR,
        "preservation_policy": {
            "existing_neural_colors_changed":
                False,
            "font_family_changed":
                False,
            "font_sizes_changed":
                False,
            "confusion_matrix_palette_changed":
                False,
            "existing_figures_redesigned":
                False,
            "new_baseline_colors_invented":
                False,
        },
        "palette_csv_path":
            str(palette_path),
        "all_checks_passed":
            True,
    }

    style_lock_sha256 = canonical_sha256(
        core_manifest
    )

    final_manifest = {
        "generated_utc":
            utc_now(),
        "style_lock_sha256":
            style_lock_sha256,
        **core_manifest,
    }

    manifest_path.write_text(
        json.dumps(
            final_manifest,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(
        f"Font family: {FONT_FAMILY}"
    )

    print(
        f"Times New Roman available: "
        f"{font_available}"
    )

    if resolved_font_path:
        print(
            f"Resolved font: "
            f"{resolved_font_path}"
        )

    print(
        f"Publication DPI: {PUB_DPI}"
    )

    print(
        "Original neural colors preserved: True"
    )

    print(
        "Random Forest color: "
        f"{MODEL_COLORS['RandomForest']}"
    )

    print(
        "XGBoost color: "
        f"{MODEL_COLORS['XGBoost']}"
    )

    print(
        "New baseline colors drawn from original "
        "line palette: True"
    )

    print(
        f"Style lock SHA-256: "
        f"{style_lock_sha256}"
    )

    print(f"Saved: {palette_path}")
    print(f"Saved: {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())