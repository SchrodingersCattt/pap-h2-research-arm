#!/usr/bin/env python3
"""Auditable DP-test matrix runner, analysis, and plotting."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.text import Text
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

Q = ("energy", "force", "virial")
COLORS = {
    "PAP-2": "#4A90C4",
    "PAP-H2": "#C97A50",
    "DAP-2": "#3DA882",

}
A4_WIDTH_MM = 210.0
A4_WIDTH_IN = A4_WIDTH_MM / 25.4


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def style() -> None:
    for font_root in (Path("fonts"), Path("fonts")):
        for pattern in ("arial*.ttf", "ARIAL*.TTF"):
            for font_path in sorted(font_root.glob(pattern)):
                font_manager.fontManager.addfont(str(font_path))
    font_manager.findfont(font_manager.FontProperties(family="Arial"), fallback_to_default=False)
    plt.rcParams.update({"font.family": "Arial", "font.sans-serif": ["Arial"], "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10, "axes.linewidth": .75, "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": False, "ytick.right": False, "xtick.major.width": .75, "ytick.major.width": .75, "xtick.minor.width": .5, "ytick.minor.width": .5, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.minor.visible": True, "ytick.minor.visible": True, "lines.linewidth": 1, "lines.markersize": 3.5, "legend.frameon": False, "legend.handlelength": 1.5, "legend.handletextpad": .4, "legend.borderaxespad": .3, "legend.labelspacing": .3, "figure.dpi": 600, "savefig.dpi": 600, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": None, "savefig.pad_inches": 0})


def sample(frame: pd.DataFrame, limit: int = 50000) -> pd.DataFrame:
    return frame if len(frame) <= limit else frame.iloc[np.unique(np.linspace(0, len(frame) - 1, limit, dtype=int))]


def text_containment_spec(fig: plt.Figure, path: Path, crop_bbox=None) -> Path:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    if crop_bbox is None:
        origin_x = origin_y = 0.0
        width, height = fig.canvas.get_width_height()
    else:
        dpi = fig.dpi
        origin_x = crop_bbox.x0 * dpi
        origin_y = crop_bbox.y0 * dpi
        width = crop_bbox.width * dpi
        height = crop_bbox.height * dpi
    records = []
    for index, text in enumerate(fig.findobj(match=lambda artist: isinstance(artist, Text))):
        if not text.get_visible() or not text.get_text().strip():
            continue
        bbox = text.get_window_extent(renderer=renderer)
        if bbox.width <= 0 or bbox.height <= 0:
            continue
        x0, x1 = bbox.x0 - origin_x, bbox.x1 - origin_x
        y0, y1 = bbox.y0 - origin_y, bbox.y1 - origin_y
        if x0 < 0 or x1 > width or y0 < 0 or y1 > height:
            continue
        records.append({"id": f"text-{index}", "text": text.get_text(), "text_bbox_px": [float(x0), float(height - y1), float(x1), float(height - y0)], "container_bbox_px": [0.0, 0.0, float(width), float(height)], "min_padding_px": 2.0})
    atomic_json(path, {"panel": "native-matplotlib-render", "image_size_px": [width, height], "records": records})
    return path


def savefig(fig: plt.Figure, root: Path, stem: str, *, fixed_canvas: bool = False) -> tuple[list[Path], Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    pad_inches = 0.02
    fig.canvas.draw()
    tight_bbox = fig.get_tightbbox(fig.canvas.get_renderer())
    crop_bbox = Bbox.from_extents(
        tight_bbox.x0 - pad_inches, tight_bbox.y0 - pad_inches,
        tight_bbox.x1 + pad_inches, tight_bbox.y1 + pad_inches,
    )
    text_spec = text_containment_spec(
        fig, root / f"{stem}.text-containment.json", None if fixed_canvas else crop_bbox
    )
    source = root / f"{stem}.source.png"
    png = root / f"{stem}.png"
    save_kwargs = {"dpi": 600, "bbox_inches": None if fixed_canvas else crop_bbox, "pad_inches": 0, "facecolor": "white"}
    fig.savefig(source, **save_kwargs)
    fig.savefig(png, **save_kwargs)
    outputs = [png]
    for suffix in ("pdf", "svg"):
        path = root / f"{stem}.{suffix}"
        fig.savefig(path, **save_kwargs)
        if suffix == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
        outputs.append(path)
    plt.close(fig)
    return outputs, source, text_spec


def plot_parity(data: pd.DataFrame, figure_root: Path, stem: str, title: str) -> tuple[list[Path], Path, Path]:
    materials = list(data.material.drop_duplicates())
    if not materials:
        return []
    quantities = [("energy", "Energy", "meV atom$^{-1}$", 1000.0), ("force", "Force", "meV Å$^{-1}$", 1000.0), ("virial", "Virial", "eV", 1.0)]
    fig, axes = plt.subplots(3, len(materials), figsize=(A4_WIDTH_IN, 6.8), squeeze=False)
    fig.subplots_adjust(left=.10, right=.975, bottom=.095, top=.94, wspace=.28, hspace=.34)
    for row, (quantity, label, unit, scale) in enumerate(quantities):
        for column, material in enumerate(materials):
            axis = axes[row, column]
            frame = data[(data.quantity == quantity) & (data.material == material)]
            if frame.empty:
                axis.set_axis_off()
                continue
            shown = sample(frame).copy()
            shown[["reference", "prediction"]] *= scale
            lower = float(min(shown.reference.min(), shown.prediction.min()))
            upper = float(max(shown.reference.max(), shown.prediction.max()))
            padding = .04 * max(upper - lower, 1e-12)
            axis.scatter(shown.reference, shown.prediction, s=2, alpha=.22, color=COLORS.get(material, "#333"), linewidths=0)
            axis.plot([lower-padding, upper+padding], [lower-padding, upper+padding], "k--", lw=.7)
            axis.set_xlim(lower-padding, upper+padding)
            axis.set_ylim(lower-padding, upper+padding)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=3 if quantity == "energy" else 4))
            if row == 0:
                axis.set_title({
                    "PAP-2": "PAP-2\nheating holdout",
                    "PAP-H2": "PAP-H2\nheating holdout",
                    "DAP-2": "DAP-2\nDeepEMs-25 holdout",
                }[material])
            axis.set_xlabel(f"DFT Reference ({unit})")
            if column == 0:
                axis.set_ylabel(f"{label}\nDP ({unit})")
            residual = (frame.prediction - frame.reference).to_numpy() * scale
            rmse = float(frame.full_rmse.iloc[0])*scale
            standard_deviation = float(frame.full_sd.iloc[0])*scale
            axis.text(.04, .96, f"RMSE = {rmse:.2f}\nDFT S.D. = {standard_deviation:.2f}", transform=axis.transAxes, va="top", ha="left", fontsize=10, linespacing=1.15, bbox={"boxstyle": "round,pad=.18", "facecolor": "white", "edgecolor": "none", "alpha": .86})
    if stem == "parity_iter7_holdout":
        fig.tight_layout(pad=0.3, w_pad=0.7, h_pad=0.9)
        fig.subplots_adjust(left=fig.subplotpars.left + 0.006)
    return savefig(fig, figure_root, stem, fixed_canvas=(stem == "parity_iter7_holdout"))



if __name__ == "__main__":
    style()
    out = Path("figures/S7")
    out.mkdir(parents=True, exist_ok=True)
    plot_parity(pd.read_csv("data/parity.csv.gz"), out, "parity_iter7_holdout", "")
