#!/usr/bin/env python3
"""Render ORCA-relaxed A-site decomposition products by main-figure class."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import unquote, urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
MATTERVIS = ROOT / "algorithm" / "MatterVis"
if str(MATTERVIS) not in sys.path:
    sys.path.insert(0, str(MATTERVIS))







DEFAULT_OUTPUT = ROOT / "figures" / "init_decomp"
OPT_ROOT = ROOT / "runtime" / "init_decomp" / "species" / "opt"
FREQ_ROOT = ROOT / "runtime" / "init_decomp" / "species" / "freq"
CORRECTION_ROOT = ROOT / "runtime" / "init_decomp" / "corrections"
SITE_REGISTRY = ROOT / "runtime" / "init_decomp" / "inputs" / "site_registry.json"
CALCULATION_MANIFEST = ROOT / "runtime" / "init_decomp" / "inputs" / "calculation_manifest.json"

ANNOTATION_COLOR = "#D62728"
ANNOTATION_RADIUS_PX = 81
ANNOTATION_WIDTH_PX = 15
OPENING_DASH_PX = (36.0, 22.5)

SOURCE_OVERRIDES = {
    ("PAP-H2", "H2hpz2p_cn_short_triplet"): (
        CORRECTION_ROOT / "2026-09-14-cn-short-triplet" / "H2hpz2p_cn_short_triplet_retry"
    ),
}

TARGET_WIDTH_MM = 210.0
TARGET_DPI = 600.05
TARGET_WIDTH_PX = round(TARGET_WIDTH_MM / 25.4 * TARGET_DPI)
PANEL_WIDTH = 1595
PANEL_HEIGHT = 1480
HEADER_HEIGHT = 160
IMAGE_BOX = (40, HEADER_HEIGHT, PANEL_WIDTH - 40, PANEL_HEIGHT - 40)
GUTTER = 44
PAGE_PAD = 20
RENDER_WIDTH = 2100
RENDER_HEIGHT = 1650

CAMERAS = {
    "DAP-2": {
        "view_direction": (-0.675941, 0.446068, -0.586624),
        "camera_up": (0.577350, 0.577350, 0.577350),
    },
    "PAP-2": {
        "view_direction": (0.645391, -0.760613, 0.070271),
        "camera_up": (0.586, 0.616, 0.526),
    },
    "PAP-H2": {
        "view_direction": (-0.581416, -0.735598, 0.347637),
        "camera_up": (0.411, 0.693, -0.592),
    },
}


@dataclass(frozen=True)
class Panel:
    operation: str
    species: tuple[str, ...]
    selection: str
    annotation_site: str | None = None


PRODUCTS = {
    "H2DABCO": {
        "material": "DAP-2",
        "cation": "H2DABCO2+",
        "panels": (
            Panel("intact parent A", ("H2DABCO2p",), "parent"),
            Panel("N-H−", ("H2DABCO2p_nh_rad",), "representative H-loss geometry", "nh"),
            Panel("C-H−", ("H2DABCO2p_ch_rad",), "representative H-loss geometry", "ch"),
            Panel("C-N-open", ("H2DABCO2p_cn_bs_singlet", "H2DABCO2p_cn_triplet"), "lowest-energy normally terminated spin state", "cn"),
            Panel("C-C-open", ("H2DABCO2p_cc_bs_singlet", "H2DABCO2p_cc_triplet"), "lowest-energy normally terminated spin state", "cc"),
        ),
    },
    "H2pz": {
        "material": "PAP-2",
        "cation": "H2pz2+",
        "panels": (
            Panel("intact parent A", ("H2pz2p",), "parent"),
            Panel("N-H−", ("H2pz2p_nh_rad",), "representative H-loss geometry", "nh"),
            Panel("C-H−", ("H2pz2p_ch_rad",), "representative H-loss geometry", "ch"),
            Panel("C-N-open", ("H2pz2p_cn_triplet",), "topology-preserving constrained triplet", "cn"),
            Panel("C-C-open", ("H2pz2p_cc_bs_singlet", "H2pz2p_cc_triplet"), "lowest-energy normally terminated spin state", "cc"),
        ),
    },
    "H2hpz": {
        "material": "PAP-H2",
        "cation": "H2hpz2+",
        "panels": (
            Panel("intact parent A", ("H2hpz2p",), "parent"),
            Panel("N-H−", ("H2hpz2p_nh_n1_rad",), "N1 representative of the main-figure N-H− class", "nh_n1"),
            Panel("C2-α-H−", ("H2hpz2p_ch_short_alpha_rad",), "C2-arc alpha H-loss geometry", "ch_short_alpha"),
            # The historical ORCA directory names predate the corrected C3
            # endpoint/midpoint taxonomy. long_beta contains H5A/C5 (C3-alpha),
            # while long_alpha contains H4A/C4 (C3-beta).
            Panel("C3-α-H−", ("H2hpz2p_ch_long_beta_rad",), "C3 endpoint H5A/C5 geometry", "ch_long_alpha"),
            Panel("C3-β-H−", ("H2hpz2p_ch_long_alpha_rad",), "C3 midpoint H4A/C4 geometry", "ch_long_beta"),
            Panel("C2-CN-open", ("H2hpz2p_cn_short_triplet",), "topology-preserving constrained C2 triplet", "cn_short"),
            Panel("C3-CN-open", ("H2hpz2p_cn_long_triplet",), "topology-preserving constrained C3 triplet", "cn_long"),
            Panel("C2-CC-open", ("H2hpz2p_cc_short_bs_singlet", "H2hpz2p_cc_short_triplet"), "lowest-energy normally terminated C2 spin state", "cc_short"),
            Panel("C3-CC-open", ("H2hpz2p_cc_long_bs_singlet", "H2hpz2p_cc_long_triplet"), "lowest-energy normally terminated C3 spin state", "cc_long"),
        ),
    },
}

EXPECTED_CLASSES = {
    "H2DABCO": ["intact parent A", "N-H−", "C-H−", "C-N-open", "C-C-open"],
    "H2pz": ["intact parent A", "N-H−", "C-H−", "C-N-open", "C-C-open"],
    "H2hpz": [
        "intact parent A", "N-H−", "C2-α-H−", "C3-α-H−", "C3-β-H−",
        "C2-CN-open", "C3-CN-open", "C2-CC-open", "C3-CC-open",
    ],
}

DISPLAY_LABELS = {
    "intact parent A": "intact parent",
    "N-H−": "N–H loss",
    "C-H−": "C–H loss",
    "C-N-open": "C–N opening",
    "C-C-open": "C–C opening",
    "C2-α-H−": "C2-α-H loss",
    "C3-α-H−": "C3-α-H loss",
    "C3-β-H−": "C3-β-H loss",
    "C2-CN-open": "C2 C–N opening",
    "C3-CN-open": "C3 C–N opening",
    "C2-CC-open": "C2 C–C opening",
    "C3-CC-open": "C3 C–C opening",
}

EXPECTED_N_H_COUNTS = {
    "H2DABCO": [1, 1],
    "H2pz": [2, 2],
    "H2hpz": [2, 2],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def font(size, bold=False, italic=False):
    from matplotlib.font_manager import findfont, FontProperties
    prop = FontProperties(family="Arial", weight="bold" if bold else "normal", style="italic" if italic else "normal")
    return ImageFont.truetype(findfont(prop, fallback_to_default=False), size)


def autocrop(image: Image.Image, pad: int = 24) -> Image.Image:
    background = Image.new("RGB", image.size, "white")
    mask = ImageChops.difference(image.convert("RGB"), background).convert("L")
    bbox = mask.point(lambda value: 255 if value > 8 else 0).getbbox()
    if bbox is None:
        raise RuntimeError("MatterVis produced an all-background panel")
    left, top, right, bottom = bbox
    return image.crop((max(0, left - pad), max(0, top - pad), min(image.width, right + pad), min(image.height, bottom + pad)))


def fit_panel(image: Image.Image, label: str, letter: str, *, align_right: bool = False,
              align_bottom: bool = False) -> Image.Image:
    card = Image.new("RGB", (PANEL_WIDTH, PANEL_HEIGHT), "white")
    # Text is overlaid as true 10 pt Arial at final physical size by write_outputs.
    left, top, right, bottom = IMAGE_BOX
    scale = min((right - left) / image.width, (bottom - top) / image.height)
    resized = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    x = left + ((right - left) - resized.width) // 2
    y = top + ((bottom - top) - resized.height) // 2
    if align_right:
        x = PANEL_WIDTH - resized.width - 10
    if align_bottom:
        y = PANEL_HEIGHT - resized.height - 10
    card.paste(resized, (x, y))
    return card


def compose(cards: list[Image.Image]) -> Image.Image:
    columns = 3
    rows = math.ceil(len(cards) / columns)
    content_width = columns * PANEL_WIDTH + (columns - 1) * GUTTER
    canvas_height = PAGE_PAD + rows * PANEL_HEIGHT + (rows - 1) * GUTTER + PAGE_PAD
    canvas = Image.new("RGB", (TARGET_WIDTH_PX, canvas_height), "white")
    x0 = (TARGET_WIDTH_PX - content_width) // 2
    for index, card in enumerate(cards):
        row, column = divmod(index, columns)
        if row == rows - 1 and len(cards) % columns:
            count = len(cards) % columns
            row_width = count * PANEL_WIDTH + (count - 1) * GUTTER
            row_x0 = (TARGET_WIDTH_PX - row_width) // 2
        else:
            row_x0 = x0
        x = row_x0 + column * (PANEL_WIDTH + GUTTER)
        y = PAGE_PAD + row * (PANEL_HEIGHT + GUTTER)
        canvas.paste(card, (x, y))
    return canvas


def crop_composite(image: Image.Image, pad: int = 24) -> tuple[Image.Image, tuple[int, int]]:
    """Keep the physical A4 width and the reserved vector-text bands intact."""
    return image, (0, 0)


def write_outputs(image: Image.Image, stem: Path, labels: list[str]) -> list[dict]:
    from matplotlib import font_manager
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Arial", "font.sans-serif": ["Arial"],
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                         "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": None})
    figure = plt.figure(figsize=(TARGET_WIDTH_MM / 25.4, image.height / TARGET_DPI), dpi=TARGET_DPI)
    figure.figimage(image, xo=0, yo=0)
    figure.subplots_adjust(0, 0, 1, 1)
    rows = math.ceil(len(labels) / 3)
    for index, label in enumerate(labels):
        row, column = divmod(index, 3)
        count = len(labels) % 3 if row == rows - 1 and len(labels) % 3 else 3
        row_width = count * PANEL_WIDTH + (count - 1) * GUTTER
        x = (TARGET_WIDTH_PX - row_width) // 2 + column * (PANEL_WIDTH + GUTTER)
        y = PAGE_PAD + row * (PANEL_HEIGHT + GUTTER)
        figure.text((x + 28) / image.width, 1 - (y + 24) / image.height,
                    f"({chr(97 + index)})", ha="left", va="top", fontsize=10, fontweight="bold")
        formatted = label.replace("α", r"$\it{\alpha}$").replace("β", r"$\it{\beta}$")
        figure.text((x + 150) / image.width, 1 - (y + 24) / image.height,
                    formatted, ha="left", va="top", fontsize=10)
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    boxes = [text.get_window_extent(renderer) for text in figure.texts]
    if any(box.x0 < 2 or box.y0 < 2 or box.x1 > figure.bbox.x1 - 2 or box.y1 > figure.bbox.y1 - 2 for box in boxes):
        raise ValueError("A figure title is outside the A4-width canvas")
    figure.savefig(stem.with_suffix(".png"), dpi=TARGET_DPI)
    figure.savefig(stem.with_suffix(".pdf"), dpi=TARGET_DPI)
    figure.savefig(stem.with_suffix(".svg"), dpi=TARGET_DPI)
    plt.close(figure)
    svg = stem.with_suffix(".svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    outputs = []
    for suffix in ("png", "pdf", "svg"):
        path = stem.with_suffix(f".{suffix}")
        outputs.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256(path)})
    return outputs


def main():
    records = json.loads((ROOT / "runtime/init_decomp/panels.json").read_bytes())
    DEFAULT_OUTPUT.mkdir(exist_ok=True, parents=True)
    for short_name, product in PRODUCTS.items():
        selected = [r for r in records if r["xyz"].split("/")[4] == product["material"] or
                    ("corrections/" in r["xyz"] and product["material"] == "PAP-H2")]
        if [r["operation"] for r in selected] != EXPECTED_CLASSES[short_name]:
            raise ValueError(short_name)
        cards = []
        for i,r in enumerate(selected):
            if sha256(ROOT / r["xyz"]) != r["source_sha256"]:
                raise ValueError(r["species"])
            image = Image.open(ROOT / "data/relaxed" / ("_panel_relaxed_"+r["species"]+".png")).convert("RGB")
            cards.append(fit_panel(autocrop(image), DISPLAY_LABELS[r["operation"]], chr(97+i),
                         align_right=i%3==2, align_bottom=i//3==(len(selected)-1)//3))
        image, _ = crop_composite(compose(cards))
        write_outputs(image, DEFAULT_OUTPUT / ("relaxed_"+short_name), [DISPLAY_LABELS[r["operation"]] for r in selected])


if __name__ == "__main__":
    main()
