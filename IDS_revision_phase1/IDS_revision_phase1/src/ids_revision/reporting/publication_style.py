from __future__ import annotations

import textwrap
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


# ============================================================
# Locked original manuscript visual identity
# Source: generate_paper_tables_figures_publication.py
# ============================================================

PUB_DPI = 600

BASE_FONT = 18
TITLE_FONT = 22
LABEL_FONT = 20
TICK_FONT = 18
LEGEND_FONT = 17
ANNOT_FONT = 16

FONT_FAMILY = "Times New Roman"
AXES_LINE_WIDTH = 1.15
TIGHT_LAYOUT_PADDING = 0.8


# Exact original neural-model palette.
ORIGINAL_NEURAL_MODEL_COLORS = {
    "MLP": "#005F56",
    "SHAT": "#37C6A3",
    "SHAT+MI": "#A8E6CF",
    "SHAT+CA": "#FFD166",
    "SHAT+CA+MI": "#5E548E",
}


# Random Forest and XGBoost use unused colors already present
# in the original manuscript's LINE_COLORS sequence.
MODEL_COLORS = {
    **ORIGINAL_NEURAL_MODEL_COLORS,
    "RandomForest": "#118AB2",
    "XGBoost": "#EF476F",
}


ORIGINAL_LINE_COLORS = [
    "#005F56",
    "#37C6A3",
    "#FFD166",
    "#5E548E",
    "#118AB2",
    "#EF476F",
    "#8D99AE",
    "#2A9D8F",
]


DISTRIBUTION_FILL_COLOR = "#2FBF71"
DISTRIBUTION_EDGE_COLOR = "#064E3B"


CONFUSION_MATRIX_COLORS = [
    "#FFFFFF",
    "#EAF4FF",
    "#BBDDF6",
    "#6BAED6",
    "#2171B5",
    "#08306B",
]


CONFUSION_MATRIX_CMAP = (
    LinearSegmentedColormap.from_list(
        "journal_white_to_blue",
        CONFUSION_MATRIX_COLORS,
    )
)


DATASET_DISPLAY_NAMES = {
    "CICIDS": "CICIDS",
    "Edge": "Edge-IIoTset",
    "MQTT": "MQTT-IoT-IDS2020",
    "X_IIOTID": "X-IIoTID",
}


CLASS_LABEL_REPLACEMENTS = {
    "DDoS_HTTP": "DDoS-H",
    "DDoS_ICMP": "DDoS-I",
    "DDoS_TCP": "DDoS-T",
    "DDoS_UDP": "DDoS-U",
    "Port_Scanning": "PortScan",
    "SQL_injection": "SQLi",
    "False_data_injection": "FDI",
    "Generic_scanning": "GenScan",
    "Scanning_vulnerability": "ScanVuln",
    "MQTT_cloud_broker_subscription": "MQTTSub",
    "BruteForce": "BruteF",
    "bruteforce": "BruteF",
    "Scan_sU": "Scan-sU",
    "Scan_A": "Scan-A",
}


MODEL_NAME_ALIASES = {
    "MLP": "MLP",
    "SHAT": "SHAT",
    "SHAT_MI": "SHAT+MI",
    "SHAT+MI": "SHAT+MI",
    "SHAT_CA": "SHAT+CA",
    "SHAT+CA": "SHAT+CA",
    "SHAT_CA_MI": "SHAT+CA+MI",
    "SHAT+CA+MI": "SHAT+CA+MI",
    "RandomForest": "RandomForest",
    "Random_Forest": "RandomForest",
    "RF": "RandomForest",
    "XGBoost": "XGBoost",
    "XGB": "XGBoost",
}


def canonical_display_model_name(
    value: Any,
) -> str:
    text = str(value).strip()

    if text in MODEL_NAME_ALIASES:
        return MODEL_NAME_ALIASES[text]

    normalized = text.replace("_", "+")

    if normalized in MODEL_NAME_ALIASES:
        return MODEL_NAME_ALIASES[normalized]

    raise ValueError(
        f"Unknown model name for visual mapping: {value!r}"
    )


def model_color(
    value: Any,
) -> str:
    canonical = canonical_display_model_name(
        value
    )

    return MODEL_COLORS[canonical]


def pretty_dataset_name(
    value: Any,
) -> str:
    text = str(value)

    return DATASET_DISPLAY_NAMES.get(
        text,
        text,
    )


def pretty_dataset_task(
    dataset: Any,
    task_mode: Any,
) -> str:
    task = str(task_mode).strip().lower()

    task_display = {
        "binary": "bin.",
        "multiclass": "multi.",
    }.get(
        task,
        task,
    )

    return (
        f"{pretty_dataset_name(dataset)} "
        f"{task_display}"
    )


def short_class_label(
    value: Any,
    width: int = 10,
) -> str:
    text = CLASS_LABEL_REPLACEMENTS.get(
        str(value),
        str(value),
    )

    return "\n".join(
        textwrap.wrap(
            text,
            width=width,
            break_long_words=False,
        )
    )


def wrap_tick_label(
    value: Any,
    width: int = 12,
) -> str:
    return "\n".join(
        textwrap.wrap(
            str(value),
            width=width,
            break_long_words=False,
        )
    )


def set_publication_style() -> None:
    plt.rcParams.update({
        "font.family":
            FONT_FAMILY,
        "font.size":
            BASE_FONT,
        "text.color":
            "#000000",
        "axes.edgecolor":
            "#000000",
        "axes.labelcolor":
            "#000000",
        "axes.titlecolor":
            "#000000",
        "axes.titlesize":
            TITLE_FONT,
        "axes.labelsize":
            LABEL_FONT,
        "xtick.color":
            "#000000",
        "ytick.color":
            "#000000",
        "xtick.labelsize":
            TICK_FONT,
        "ytick.labelsize":
            TICK_FONT,
        "legend.fontsize":
            LEGEND_FONT,
        "legend.labelcolor":
            "#000000",
        "figure.titlesize":
            TITLE_FONT,
        "axes.linewidth":
            AXES_LINE_WIDTH,
        "patch.edgecolor":
            "#000000",
        "figure.facecolor":
            "#FFFFFF",
        "axes.facecolor":
            "#FFFFFF",
        "savefig.facecolor":
            "#FFFFFF",
        "savefig.edgecolor":
            "#FFFFFF",
        "pdf.fonttype":
            42,
        "ps.fonttype":
            42,
        "savefig.dpi":
            PUB_DPI,
        "figure.dpi":
            PUB_DPI,
    })


def apply_standard_axis_finish(
    axis: Any,
) -> None:
    axis.tick_params(
        axis="both",
        which="major",
        width=AXES_LINE_WIDTH,
        colors="#000000",
        labelcolor="#000000",
    )

    axis.xaxis.label.set_color(
        "#000000"
    )

    axis.yaxis.label.set_color(
        "#000000"
    )

    axis.title.set_color(
        "#000000"
    )

    for spine in axis.spines.values():
        spine.set_linewidth(
            AXES_LINE_WIDTH
        )
        spine.set_color(
            "#000000"
        )


set_publication_style()
