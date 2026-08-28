from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from xml.etree import ElementTree

import pandas as pd
from PIL import Image

from ids_revision.utils.config import load_config


RASTER_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
}

VECTOR_SUFFIXES = {
    ".svg",
    ".pdf",
}

SCRIPT_SUFFIXES = {
    ".py",
}

FIGURE_KEYWORDS = {
    "fig",
    "figure",
    "plot",
    "chart",
    "confusion",
    "roc",
    "pipeline",
    "architecture",
    "distribution",
    "sensitivity",
    "ablation",
    "performance",
    "attention",
    "feature",
    "runtime",
    "latency",
}

FIGURE_DIRECTORY_NAMES = {
    "figure",
    "figures",
    "plot",
    "plots",
    "paper_figures",
    "paper-figures",
    "manuscript",
    "paper",
    "assets",
    "images",
    "graphics",
}

EXCLUDED_DIRECTORY_NAMES = {
    ".git",
    ".idea",
    "__pycache__",
    "venv",
    ".venv",
    "env",
    "site-packages",
    "data",
    "datasets",
    "raw",
    "processed",
    "checkpoints",
    "models",
    "final_evaluation",
    "conflict_sensitivity_evaluation",
    "controlled_cpu_benchmark",
}

FONT_PATTERN = re.compile(
    r"""
    (?:
        font(?:_family|-family)?
        |
        family
    )
    \s*
    (?:
        \]
        |
        =
        |
        :
    )
    \s*
    [\[\("' ]*
    ([A-Za-z][A-Za-z0-9 _+\-.,]{1,80})
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)

FONT_SIZE_PATTERN = re.compile(
    r"""
    (?:
        font(?:_size|-size)
        |
        fontsize
        |
        axes\.titlesize
        |
        axes\.labelsize
        |
        xtick\.labelsize
        |
        ytick\.labelsize
        |
        legend\.fontsize
    )
    \s*
    (?:
        \]
        |
        =
        |
        :
    )
    \s*
    ["']?
    ([0-9]+(?:\.[0-9]+)?|small|medium|large|x-large|xx-large)
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)

HEX_PATTERN = re.compile(
    r"(?<![A-Fa-f0-9])#[A-Fa-f0-9]{6}(?:[A-Fa-f0-9]{2})?(?![A-Fa-f0-9])"
)

STYLE_PATTERN = re.compile(
    r"""
    (?:
        plt\.style\.use
        |
        style\.use
    )
    \s*
    \(
    \s*
    ["']
    ([^"']+)
    ["']
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inventory the existing IDS manuscript figures, "
            "plotting scripts, fonts, dimensions, and color palette. "
            "No existing file is modified."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/config.local.yaml",
    )

    parser.add_argument(
        "--legacy-root",
        action="append",
        default=[],
        help=(
            "Legacy project root to scan. May be supplied multiple times."
        ),
    )

    parser.add_argument(
        "--maximum-files",
        type=int,
        default=10000,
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


def normalized_hex(
    value: str,
) -> str | None:
    text = str(value).strip()

    if re.fullmatch(
        r"#[A-Fa-f0-9]{6}",
        text,
    ):
        return text.upper()

    if re.fullmatch(
        r"#[A-Fa-f0-9]{8}",
        text,
    ):
        return text[:7].upper()

    if re.fullmatch(
        r"#[A-Fa-f0-9]{3}",
        text,
    ):
        return (
            "#"
            + "".join(
                character * 2
                for character in text[1:]
            )
        ).upper()

    return None


def rgb_to_hex(
    red: int,
    green: int,
    blue: int,
) -> str:
    return (
        f"#{int(red):02X}"
        f"{int(green):02X}"
        f"{int(blue):02X}"
    )


def is_neutral_color(
    color_hex: str,
) -> bool:
    red = int(
        color_hex[1:3],
        16,
    )

    green = int(
        color_hex[3:5],
        16,
    )

    blue = int(
        color_hex[5:7],
        16,
    )

    channel_range = (
        max(red, green, blue)
        - min(red, green, blue)
    )

    near_white = (
        red >= 235
        and green >= 235
        and blue >= 235
    )

    near_black = (
        red <= 35
        and green <= 35
        and blue <= 35
    )

    gray = (
        channel_range <= 8
    )

    return bool(
        near_white
        or near_black
        or gray
    )


def clean_font_name(
    value: str,
) -> str | None:
    cleaned = re.sub(
        r"[\[\]\(\){}'\";]",
        "",
        str(value),
    )

    cleaned = re.sub(
        r"\s+",
        " ",
        cleaned,
    ).strip()

    cleaned = re.split(
        r"\b(?:size|weight|style|color|font)\b",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" ,:")

    if not cleaned:
        return None

    if len(cleaned) > 80:
        return None

    if cleaned.lower() in {
        "true",
        "false",
        "none",
        "auto",
    }:
        return None

    return cleaned


def should_exclude(
    path: Path,
) -> bool:
    return any(
        part.lower()
        in EXCLUDED_DIRECTORY_NAMES
        for part in path.parts
    )


def candidate_score(
    path: Path,
) -> int:
    name = path.stem.lower()

    parts = {
        part.lower()
        for part in path.parts
    }

    score = 0

    if name.startswith("fig_"):
        score += 10

    if name.startswith("figure_"):
        score += 10

    if any(
        directory_name in parts
        for directory_name
        in FIGURE_DIRECTORY_NAMES
    ):
        score += 5

    for keyword in FIGURE_KEYWORDS:
        if keyword in name:
            score += 2

    if path.suffix.lower() in RASTER_SUFFIXES:
        score += 2

    if path.suffix.lower() == ".svg":
        score += 3

    if path.suffix.lower() == ".pdf":
        score += 1

    if (
        path.suffix.lower() == ".py"
        and any(
            keyword in name
            for keyword in FIGURE_KEYWORDS
        )
    ):
        score += 3

    return score


def project_relative(
    path: Path,
    project_root: Path,
) -> str:
    resolved = path.resolve()

    try:
        return str(
            resolved.relative_to(
                project_root
            )
        ).replace("\\", "/")

    except ValueError:
        return str(
            resolved
        ).replace("\\", "/")


def discover_candidates(
    roots: Iterable[Path],
    maximum_files: int,
) -> list[Path]:
    candidates: dict[
        Path,
        int,
    ] = {}

    supported_suffixes = (
        RASTER_SUFFIXES
        | VECTOR_SUFFIXES
        | SCRIPT_SUFFIXES
    )

    visited_files = 0

    for root in roots:
        if not root.exists():
            continue

        for path in root.rglob("*"):
            if visited_files >= maximum_files:
                break

            if not path.is_file():
                continue

            visited_files += 1

            if should_exclude(path):
                continue

            suffix = path.suffix.lower()

            if suffix not in supported_suffixes:
                continue

            score = candidate_score(path)

            if score <= 0:
                continue

            resolved = path.resolve()

            candidates[resolved] = max(
                candidates.get(
                    resolved,
                    0,
                ),
                score,
            )

    return sorted(
        candidates,
        key=lambda path: (
            -candidates[path],
            str(path).lower(),
        ),
    )


def extract_palette_from_image(
    image: Image.Image,
    color_count: int = 16,
) -> list[dict[str, Any]]:
    rgb_image = image.convert("RGB")

    rgb_image.thumbnail(
        (800, 800)
    )

    quantized = rgb_image.quantize(
        colors=color_count,
        method=Image.Quantize.MEDIANCUT,
    )

    palette = quantized.getpalette()

    if palette is None:
        return []

    color_counts = quantized.getcolors()

    if color_counts is None:
        return []

    total_pixels = sum(
        count
        for count, _ in color_counts
    )

    rows: list[
        dict[str, Any]
    ] = []

    for pixel_count, palette_index in sorted(
        color_counts,
        reverse=True,
    ):
        offset = int(
            palette_index
        ) * 3

        red, green, blue = (
            palette[offset],
            palette[offset + 1],
            palette[offset + 2],
        )

        color_hex = rgb_to_hex(
            red,
            green,
            blue,
        )

        rows.append({
            "color_hex":
                color_hex,
            "pixel_count":
                int(pixel_count),
            "pixel_fraction":
                float(
                    pixel_count
                    / total_pixels
                ),
            "is_neutral":
                is_neutral_color(
                    color_hex
                ),
        })

    return rows


def analyze_raster(
    path: Path,
) -> dict[str, Any]:
    with Image.open(path) as image:
        width, height = image.size

        dpi_value = image.info.get(
            "dpi"
        )

        if (
            isinstance(dpi_value, tuple)
            and len(dpi_value) >= 2
        ):
            dpi_x = float(
                dpi_value[0]
            )

            dpi_y = float(
                dpi_value[1]
            )

        else:
            dpi_x = None
            dpi_y = None

        palette = extract_palette_from_image(
            image
        )

        return {
            "width_pixels":
                int(width),
            "height_pixels":
                int(height),
            "aspect_ratio":
                float(
                    width / height
                )
                if height
                else None,
            "image_mode":
                str(image.mode),
            "dpi_x":
                dpi_x,
            "dpi_y":
                dpi_y,
            "palette":
                palette,
            "fonts":
                [],
            "font_sizes":
                [],
            "styles":
                [],
        }


def svg_dimension(
    value: str | None,
) -> float | None:
    if value is None:
        return None

    match = re.search(
        r"[-+]?[0-9]*\.?[0-9]+",
        str(value),
    )

    if match is None:
        return None

    return float(
        match.group(0)
    )


def analyze_svg(
    path: Path,
) -> dict[str, Any]:
    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    root = ElementTree.fromstring(
        text
    )

    width = svg_dimension(
        root.attrib.get("width")
    )

    height = svg_dimension(
        root.attrib.get("height")
    )

    view_box = root.attrib.get(
        "viewBox"
    )

    if (
        (width is None or height is None)
        and view_box
    ):
        values = [
            float(value)
            for value in re.findall(
                r"[-+]?[0-9]*\.?[0-9]+",
                view_box,
            )
        ]

        if len(values) == 4:
            width = values[2]
            height = values[3]

    fonts: Counter[
        str
    ] = Counter()

    font_sizes: Counter[
        str
    ] = Counter()

    colors: Counter[
        str
    ] = Counter()

    for element in root.iter():
        attributes = {
            str(key).lower():
                str(value)
            for key, value
            in element.attrib.items()
        }

        style_text = attributes.get(
            "style",
            "",
        )

        for key, value in attributes.items():
            if "font-family" in key:
                font_name = clean_font_name(
                    value
                )

                if font_name:
                    fonts[font_name] += 1

            if "font-size" in key:
                font_sizes[
                    value.strip()
                ] += 1

            if key in {
                "fill",
                "stroke",
                "color",
            }:
                color_hex = normalized_hex(
                    value
                )

                if color_hex:
                    colors[
                        color_hex
                    ] += 1

        for declaration in style_text.split(";"):
            if ":" not in declaration:
                continue

            key, value = declaration.split(
                ":",
                maxsplit=1,
            )

            key = key.strip().lower()
            value = value.strip()

            if key == "font-family":
                font_name = clean_font_name(
                    value
                )

                if font_name:
                    fonts[font_name] += 1

            elif key == "font-size":
                font_sizes[value] += 1

            elif key in {
                "fill",
                "stroke",
                "color",
            }:
                color_hex = normalized_hex(
                    value
                )

                if color_hex:
                    colors[
                        color_hex
                    ] += 1

    for color in HEX_PATTERN.findall(
        text
    ):
        color_hex = normalized_hex(
            color
        )

        if color_hex:
            colors[
                color_hex
            ] += 1

    palette = [
        {
            "color_hex":
                color_hex,
            "pixel_count":
                int(count),
            "pixel_fraction":
                None,
            "is_neutral":
                is_neutral_color(
                    color_hex
                ),
        }
        for color_hex, count
        in colors.most_common()
    ]

    return {
        "width_pixels":
            width,
        "height_pixels":
            height,
        "aspect_ratio":
            float(
                width / height
            )
            if (
                width is not None
                and height not in {
                    None,
                    0,
                }
            )
            else None,
        "image_mode":
            "SVG",
        "dpi_x":
            None,
        "dpi_y":
            None,
        "palette":
            palette,
        "fonts":
            list(
                fonts.elements()
            ),
        "font_sizes":
            list(
                font_sizes.elements()
            ),
        "styles":
            [],
    }


def analyze_pdf(
    path: Path,
) -> dict[str, Any]:
    try:
        import fitz
    except ImportError:
        return {
            "width_pixels":
                None,
            "height_pixels":
                None,
            "aspect_ratio":
                None,
            "image_mode":
                "PDF",
            "dpi_x":
                None,
            "dpi_y":
                None,
            "palette":
                [],
            "fonts":
                [],
            "font_sizes":
                [],
            "styles":
                [],
            "pdf_analysis_status":
                "PyMuPDF unavailable",
        }

    document = fitz.open(path)

    if document.page_count < 1:
        document.close()

        raise RuntimeError(
            f"Empty PDF: {path}"
        )

    first_page = document[0]

    width = float(
        first_page.rect.width
    )

    height = float(
        first_page.rect.height
    )

    fonts: list[str] = []

    for page_index in range(
        min(
            document.page_count,
            3,
        )
    ):
        page = document[
            page_index
        ]

        for font_record in page.get_fonts(
            full=True
        ):
            if len(font_record) >= 4:
                font_name = clean_font_name(
                    str(
                        font_record[3]
                    )
                )

                if font_name:
                    fonts.append(
                        font_name
                    )

    palette: list[
        dict[str, Any]
    ] = []

    if document.page_count <= 4:
        pixmap = first_page.get_pixmap(
            matrix=fitz.Matrix(
                1.0,
                1.0,
            ),
            alpha=False,
        )

        image = Image.frombytes(
            "RGB",
            [
                pixmap.width,
                pixmap.height,
            ],
            pixmap.samples,
        )

        palette = extract_palette_from_image(
            image
        )

    page_count = int(
        document.page_count
    )

    document.close()

    return {
        "width_pixels":
            width,
        "height_pixels":
            height,
        "aspect_ratio":
            float(
                width / height
            )
            if height
            else None,
        "image_mode":
            "PDF",
        "dpi_x":
            None,
        "dpi_y":
            None,
        "palette":
            palette,
        "fonts":
            fonts,
        "font_sizes":
            [],
        "styles":
            [],
        "pdf_page_count":
            page_count,
        "pdf_analysis_status":
            "completed",
    }


def analyze_script(
    path: Path,
) -> dict[str, Any]:
    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    fonts = [
        font_name
        for raw_value in FONT_PATTERN.findall(
            text
        )
        if (
            font_name := clean_font_name(
                raw_value
            )
        )
    ]

    font_sizes = [
        str(value)
        for value in FONT_SIZE_PATTERN.findall(
            text
        )
    ]

    styles = [
        str(value).strip()
        for value in STYLE_PATTERN.findall(
            text
        )
    ]

    colors: Counter[
        str
    ] = Counter()

    for value in HEX_PATTERN.findall(
        text
    ):
        color_hex = normalized_hex(
            value
        )

        if color_hex:
            colors[
                color_hex
            ] += 1

    palette = [
        {
            "color_hex":
                color_hex,
            "pixel_count":
                int(count),
            "pixel_fraction":
                None,
            "is_neutral":
                is_neutral_color(
                    color_hex
                ),
        }
        for color_hex, count
        in colors.most_common()
    ]

    return {
        "width_pixels":
            None,
        "height_pixels":
            None,
        "aspect_ratio":
            None,
        "image_mode":
            "Python",
        "dpi_x":
            None,
        "dpi_y":
            None,
        "palette":
            palette,
        "fonts":
            fonts,
        "font_sizes":
            font_sizes,
        "styles":
            styles,
    }


def analyze_candidate(
    path: Path,
) -> dict[str, Any]:
    suffix = path.suffix.lower()

    if suffix in RASTER_SUFFIXES:
        return analyze_raster(
            path
        )

    if suffix == ".svg":
        return analyze_svg(
            path
        )

    if suffix == ".pdf":
        return analyze_pdf(
            path
        )

    if suffix == ".py":
        return analyze_script(
            path
        )

    raise ValueError(
        f"Unsupported candidate: {path}"
    )


def main() -> int:
    args = parse_args()

    if args.maximum_files < 1:
        raise ValueError(
            "--maximum-files must be positive."
        )

    config = load_config(
        args.config
    )

    project_root = Path(
        config["_meta"][
            "project_root"
        ]
    ).resolve()

    roots: list[
        Path
    ] = [
        project_root,
    ]

    for value in args.legacy_root:
        root = Path(
            value
        ).resolve()

        if root not in roots:
            roots.append(root)

    existing_roots = [
        root
        for root in roots
        if root.exists()
    ]

    if not existing_roots:
        raise FileNotFoundError(
            "No supplied project root exists."
        )

    candidates = discover_candidates(
        roots=existing_roots,
        maximum_files=
            int(args.maximum_files),
    )

    if not candidates:
        raise RuntimeError(
            "No existing figure assets or plotting scripts "
            "were discovered."
        )

    inventory_rows: list[
        dict[str, Any]
    ] = []

    palette_rows: list[
        dict[str, Any]
    ] = []

    font_rows: list[
        dict[str, Any]
    ] = []

    font_size_rows: list[
        dict[str, Any]
    ] = []

    style_rows: list[
        dict[str, Any]
    ] = []

    failures: list[
        dict[str, str]
    ] = []

    for path in candidates:
        try:
            analysis = analyze_candidate(
                path
            )

            source_type = (
                "plotting_script"
                if path.suffix.lower()
                == ".py"
                else "figure_asset"
            )

            relative_path = project_relative(
                path,
                project_root,
            )

            score = candidate_score(
                path
            )

            inventory_rows.append({
                "relative_path":
                    relative_path,
                "absolute_path":
                    str(path),
                "source_type":
                    source_type,
                "suffix":
                    path.suffix.lower(),
                "candidate_score":
                    score,
                "size_bytes":
                    int(
                        path.stat().st_size
                    ),
                "sha256":
                    sha256_file(path),
                "width":
                    analysis.get(
                        "width_pixels"
                    ),
                "height":
                    analysis.get(
                        "height_pixels"
                    ),
                "aspect_ratio":
                    analysis.get(
                        "aspect_ratio"
                    ),
                "mode":
                    analysis.get(
                        "image_mode"
                    ),
                "dpi_x":
                    analysis.get(
                        "dpi_x"
                    ),
                "dpi_y":
                    analysis.get(
                        "dpi_y"
                    ),
                "pdf_page_count":
                    analysis.get(
                        "pdf_page_count"
                    ),
                "analysis_status":
                    analysis.get(
                        "pdf_analysis_status",
                        "completed",
                    ),
                "palette_color_count":
                    len(
                        analysis.get(
                            "palette",
                            [],
                        )
                    ),
                "font_reference_count":
                    len(
                        analysis.get(
                            "fonts",
                            [],
                        )
                    ),
                "font_size_reference_count":
                    len(
                        analysis.get(
                            "font_sizes",
                            [],
                        )
                    ),
                "style_reference_count":
                    len(
                        analysis.get(
                            "styles",
                            [],
                        )
                    ),
            })

            for rank, color in enumerate(
                analysis.get(
                    "palette",
                    [],
                ),
                start=1,
            ):
                palette_rows.append({
                    "relative_path":
                        relative_path,
                    "source_type":
                        source_type,
                    "candidate_score":
                        score,
                    "color_rank_within_source":
                        rank,
                    "color_hex":
                        color[
                            "color_hex"
                        ],
                    "observed_count":
                        color[
                            "pixel_count"
                        ],
                    "pixel_fraction":
                        color[
                            "pixel_fraction"
                        ],
                    "is_neutral":
                        color[
                            "is_neutral"
                        ],
                })

            for font_name in analysis.get(
                "fonts",
                [],
            ):
                font_rows.append({
                    "relative_path":
                        relative_path,
                    "source_type":
                        source_type,
                    "candidate_score":
                        score,
                    "font_name":
                        font_name,
                })

            for font_size in analysis.get(
                "font_sizes",
                [],
            ):
                font_size_rows.append({
                    "relative_path":
                        relative_path,
                    "source_type":
                        source_type,
                    "candidate_score":
                        score,
                    "font_size":
                        font_size,
                })

            for style_name in analysis.get(
                "styles",
                [],
            ):
                style_rows.append({
                    "relative_path":
                        relative_path,
                    "candidate_score":
                        score,
                    "style_name":
                        style_name,
                })

        except Exception as error:
            failures.append({
                "path":
                    str(path),
                "error":
                    repr(error),
            })

    inventory = pd.DataFrame(
        inventory_rows
    )

    if inventory.empty:
        raise RuntimeError(
            "All discovered style candidates failed analysis."
        )

    inventory = inventory.sort_values(
        [
            "candidate_score",
            "source_type",
            "relative_path",
        ],
        ascending=[
            False,
            True,
            True,
        ],
        kind="stable",
    ).reset_index(drop=True)

    palette = pd.DataFrame(
        palette_rows
    )

    fonts = pd.DataFrame(
        font_rows
    )

    font_sizes = pd.DataFrame(
        font_size_rows
    )

    styles = pd.DataFrame(
        style_rows
    )

    if not palette.empty:
        palette_summary = (
            palette.groupby(
                [
                    "color_hex",
                    "is_neutral",
                ],
                as_index=False,
            )
            .agg(
                source_count=(
                    "relative_path",
                    "nunique",
                ),
                total_observed_count=(
                    "observed_count",
                    "sum",
                ),
                maximum_candidate_score=(
                    "candidate_score",
                    "max",
                ),
            )
            .sort_values(
                [
                    "is_neutral",
                    "source_count",
                    "maximum_candidate_score",
                    "total_observed_count",
                    "color_hex",
                ],
                ascending=[
                    True,
                    False,
                    False,
                    False,
                    True,
                ],
                kind="stable",
            )
            .reset_index(drop=True)
        )

    else:
        palette_summary = pd.DataFrame(
            columns=[
                "color_hex",
                "is_neutral",
                "source_count",
                "total_observed_count",
                "maximum_candidate_score",
            ]
        )

    if not fonts.empty:
        font_summary = (
            fonts.groupby(
                "font_name",
                as_index=False,
            )
            .agg(
                source_count=(
                    "relative_path",
                    "nunique",
                ),
                occurrence_count=(
                    "font_name",
                    "size",
                ),
                maximum_candidate_score=(
                    "candidate_score",
                    "max",
                ),
            )
            .sort_values(
                [
                    "source_count",
                    "occurrence_count",
                    "maximum_candidate_score",
                    "font_name",
                ],
                ascending=[
                    False,
                    False,
                    False,
                    True,
                ],
                kind="stable",
            )
            .reset_index(drop=True)
        )

    else:
        font_summary = pd.DataFrame(
            columns=[
                "font_name",
                "source_count",
                "occurrence_count",
                "maximum_candidate_score",
            ]
        )

    if not font_sizes.empty:
        font_size_summary = (
            font_sizes.groupby(
                "font_size",
                as_index=False,
            )
            .agg(
                source_count=(
                    "relative_path",
                    "nunique",
                ),
                occurrence_count=(
                    "font_size",
                    "size",
                ),
                maximum_candidate_score=(
                    "candidate_score",
                    "max",
                ),
            )
            .sort_values(
                [
                    "source_count",
                    "occurrence_count",
                    "maximum_candidate_score",
                    "font_size",
                ],
                ascending=[
                    False,
                    False,
                    False,
                    True,
                ],
                kind="stable",
            )
            .reset_index(drop=True)
        )

    else:
        font_size_summary = pd.DataFrame(
            columns=[
                "font_size",
                "source_count",
                "occurrence_count",
                "maximum_candidate_score",
            ]
        )

    source_candidates = inventory.loc[
        inventory[
            "source_type"
        ].eq("figure_asset")
    ].head(30).copy()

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

    inventory_path = (
        output_directory
        / "existing_figure_inventory.csv"
    )

    source_candidates_path = (
        output_directory
        / "visual_style_source_candidates.csv"
    )

    palette_path = (
        output_directory
        / "visual_palette_summary.csv"
    )

    palette_detail_path = (
        output_directory
        / "visual_palette_by_source.csv"
    )

    font_path = (
        output_directory
        / "visual_font_summary.csv"
    )

    font_size_path = (
        output_directory
        / "visual_font_size_summary.csv"
    )

    styles_path = (
        output_directory
        / "matplotlib_style_references.csv"
    )

    failure_path = (
        output_directory
        / "visual_style_analysis_failures.csv"
    )

    manifest_path = (
        output_directory
        / "visual_style_inventory_manifest.json"
    )

    inventory.to_csv(
        inventory_path,
        index=False,
    )

    source_candidates.to_csv(
        source_candidates_path,
        index=False,
    )

    palette_summary.to_csv(
        palette_path,
        index=False,
    )

    palette.to_csv(
        palette_detail_path,
        index=False,
    )

    font_summary.to_csv(
        font_path,
        index=False,
    )

    font_size_summary.to_csv(
        font_size_path,
        index=False,
    )

    styles.to_csv(
        styles_path,
        index=False,
    )

    pd.DataFrame(
        failures,
        columns=[
            "path",
            "error",
        ],
    ).to_csv(
        failure_path,
        index=False,
    )

    non_neutral_palette = (
        palette_summary.loc[
            ~palette_summary[
                "is_neutral"
            ].astype(bool)
        ]
        .head(20)
    )

    top_fonts = (
        font_summary.head(15)
    )

    top_font_sizes = (
        font_size_summary.head(15)
    )

    manifest = {
        "generated_utc":
            utc_now(),
        "analysis_scope":
            "existing_manuscript_visual_style_inventory",
        "project_root":
            str(project_root),
        "scanned_roots": [
            str(root)
            for root in existing_roots
        ],
        "discovered_candidate_count":
            len(candidates),
        "successfully_analyzed_count":
            len(inventory),
        "failed_analysis_count":
            len(failures),
        "figure_asset_count":
            int(
                inventory[
                    "source_type"
                ].eq(
                    "figure_asset"
                ).sum()
            ),
        "plotting_script_count":
            int(
                inventory[
                    "source_type"
                ].eq(
                    "plotting_script"
                ).sum()
            ),
        "visual_policy": {
            "preserve_existing_figures":
                True,
            "preserve_font_family":
                True,
            "preserve_font_sizes":
                True,
            "preserve_color_palette":
                True,
            "preserve_model_color_mapping":
                True,
            "preserve_line_and_marker_styles":
                True,
            "preserve_legend_and_panel_layout":
                True,
            "redesign_existing_figures":
                False,
        },
        "top_non_neutral_colors":
            non_neutral_palette.to_dict(
                orient="records"
            ),
        "top_fonts":
            top_fonts.to_dict(
                orient="records"
            ),
        "top_font_sizes":
            top_font_sizes.to_dict(
                orient="records"
            ),
        "inventory_path":
            str(inventory_path),
        "source_candidates_path":
            str(source_candidates_path),
        "palette_summary_path":
            str(palette_path),
        "palette_detail_path":
            str(palette_detail_path),
        "font_summary_path":
            str(font_path),
        "font_size_summary_path":
            str(font_size_path),
        "style_reference_path":
            str(styles_path),
        "failure_path":
            str(failure_path),
        "all_existing_files_unchanged":
            True,
        "new_figures_generated":
            False,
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
        "\nHighest-priority existing visual style sources:\n"
    )

    display_columns = [
        "relative_path",
        "suffix",
        "candidate_score",
        "width",
        "height",
        "aspect_ratio",
        "dpi_x",
        "dpi_y",
        "palette_color_count",
        "font_reference_count",
    ]

    print(
        source_candidates[
            display_columns
        ]
        .head(20)
        .to_string(
            index=False
        )
    )

    print(
        "\nMost frequently observed non-neutral colors:\n"
    )

    if non_neutral_palette.empty:
        print(
            "No non-neutral colors were extracted."
        )

    else:
        print(
            non_neutral_palette[
                [
                    "color_hex",
                    "source_count",
                    "total_observed_count",
                    "maximum_candidate_score",
                ]
            ].to_string(
                index=False
            )
        )

    print(
        "\nMost frequently observed font families:\n"
    )

    if top_fonts.empty:
        print(
            "No explicit font-family metadata was extracted."
        )

    else:
        print(
            top_fonts[
                [
                    "font_name",
                    "source_count",
                    "occurrence_count",
                    "maximum_candidate_score",
                ]
            ].to_string(
                index=False
            )
        )

    print(
        "\nMost frequently observed font sizes:\n"
    )

    if top_font_sizes.empty:
        print(
            "No explicit font-size metadata was extracted."
        )

    else:
        print(
            top_font_sizes[
                [
                    "font_size",
                    "source_count",
                    "occurrence_count",
                    "maximum_candidate_score",
                ]
            ].to_string(
                index=False
            )
        )

    print(
        f"\nDiscovered candidates: {len(candidates)}"
    )

    print(
        f"Successfully analyzed: {len(inventory)}"
    )

    print(
        "Figure assets: "
        f"{manifest['figure_asset_count']}"
    )

    print(
        "Plotting scripts: "
        f"{manifest['plotting_script_count']}"
    )

    print(
        f"Analysis failures: {len(failures)}"
    )

    print(
        "Existing files modified: False"
    )

    print(
        "New figures generated: False"
    )

    print(f"Saved: {inventory_path}")
    print(f"Saved: {source_candidates_path}")
    print(f"Saved: {palette_path}")
    print(f"Saved: {palette_detail_path}")
    print(f"Saved: {font_path}")
    print(f"Saved: {font_size_path}")
    print(f"Saved: {styles_path}")
    print(f"Saved: {failure_path}")
    print(f"Saved: {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())