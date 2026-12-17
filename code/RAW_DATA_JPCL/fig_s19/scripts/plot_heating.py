#!/usr/bin/env python3
"""Render Heating products from precomputed CSV tables only."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import subprocess
from os import environ
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
import numpy as np
import pandas as pd
from scipy.stats import linregress

_mck_root = environ.get("MOLCRYSKIT_ROOT", "/aisi-nas/researcher/personal/MolCrysKit-perf-lazy-cli")
if Path(_mck_root).is_dir() and _mck_root not in sys.path:
    sys.path.insert(0, _mck_root)
try:
    from molcrys_kit import from_line_notation, name_entity
except Exception:
    from_line_notation = None
    name_entity = None

from _lib.contracts import atomic_write_json, file_record, parse_items, repository_root, sha256_file
from _lib.heating_colors import (
    MATERIAL_COLORS, POLYHEDRON_COLORS, REACTION_COLORS, SPECIES_COLORS,
    SPECIES_DISPLAY_LABELS,
)
from _lib.source_residence_figure import render_source_residence


PRODUCTS = {
    "main", "main-arrhenius", "main-evo", "si_arrhenius", "si_paph4",
    "si_temperature_sensitivity", "source_residence", "isotope-comparison", "si_revision_controls", "all",
}
MATERIALS = ["DAP-2", "PAP-2", "PAP-H2", "PAP-H4"]
MAIN_MATERIALS = ["DAP-2", "PAP-2", "PAP-H2"]
COLORS = MATERIAL_COLORS


ASITE_CHANNEL_COLORS = REACTION_COLORS
ASITE_REACTION_FAMILY = {
    "HT-NH-ClO4": "N-H",
    "HT-CH-ClO4": "C-H",
    "HT-C2-ClO4": "C-H",
    "HT-C3a-ClO4": "C-H",
    "HT-C3b-ClO4": "C-H",
    "RO-CN": "C-N",
    "RO-CN2": "C-N",
    "RO-CN3": "C-N",
}
ASITE_MATERIAL_HATCH = {
    "DAP-2": r"\\\\\\",
    "PAP-2": "//////",
    "PAP-H2": "xxxxxx",
}
ASITE_MAIN_BAR_GROUPS = (
    (
        "N-H + ClO4-",
        (
            ("DAP-2", "HT-NH-ClO4"),
            ("PAP-2", "HT-NH-ClO4"),
            ("PAP-H2", "HT-NH-ClO4"),
        ),
    ),
    (
        "C-H + ClO4-",
        (
            ("DAP-2", "HT-CH-ClO4"),
            ("PAP-2", "HT-CH-ClO4"),
            ("PAP-H2", "HT-C2-ClO4"),
            ("PAP-H2", "HT-C3a-ClO4"),
        ),
    ),
    (
        "C-N",
        (
            ("DAP-2", "RO-CN"),
            ("PAP-2", "RO-CN"),
            ("PAP-H2", "RO-CN2"),
            ("PAP-H2", "RO-CN3"),
        ),
    ),
)


# Channels excluded from every Arrhenius product.  PAP-H2 C3-beta C-H transfer
# to ClO4- appears only as non-persistent ReacNet occurrences whose H returns to
# the original carbon (persistence 0 fs; reaction_animations/figure_contract.md).
EXCLUDED_ASITE_CHANNELS = {"HT-C3b-ClO4"}

# Publication labels: formulas upright, true minus, en-dash bonds.
ASITE_CHANNEL_DISPLAY = {
    "HT-NH-ClO4": r"N–H $\rightarrow$ $\mathrm{ClO_4^{-}}$",
    "HT-CH-ClO4": r"C–H $\rightarrow$ $\mathrm{ClO_4^{-}}$",
    "HT-C2-ClO4": r"C2-$\alpha$ C–H $\rightarrow$ $\mathrm{ClO_4^{-}}$",
    "HT-C3a-ClO4": r"C3-$\alpha$ C–H $\rightarrow$ $\mathrm{ClO_4^{-}}$",
    "RO-CN": "C–N opening",
    "RO-CN2": "C2–N opening",
    "RO-CN3": "C3–N opening",
}


# Fig. 4 reads persistent first-exit channel rates (analysis item
# channel_rates).  Each persistent channel reuses the palette entry of the
# matching reaction channel, so every C-H channel stays in the green family.
PERSISTENT_CHANNEL_COLOR_IDS = {
    "PX-NH": "HT-NH-ClO4",
    "PX-CH": "HT-CH-ClO4",
    "PX-C2a": "HT-C2-ClO4",
    "PX-C3a": "HT-C3a-ClO4",
    "PX-C3b": "HT-C3b-ClO4",
    "PX-CN": "RO-CN",
    "PX-CN2": "RO-CN2",
    "PX-CN3": "RO-CN3",
}
PERSISTENT_MAIN_BAR_GROUPS = (
    ("N-H", (("DAP-2", "PX-NH"), ("PAP-2", "PX-NH"), ("PAP-H2", "PX-NH"))),
    (
        "C-H",
        (
            ("DAP-2", "PX-CH"),
            ("PAP-2", "PX-CH"),
            ("PAP-H2", "PX-C2a"),
            ("PAP-H2", "PX-C3a"),
            ("PAP-H2", "PX-C3b"),
        ),
    ),
    (
        "C-N",
        (
            ("DAP-2", "PX-CN"),
            ("PAP-2", "PX-CN"),
            ("PAP-H2", "PX-CN2"),
            ("PAP-H2", "PX-CN3"),
        ),
    ),
)


def asite_panel_color(channel_id: str, material: str) -> str:
    """Return the canonical reaction color shared with panel (b)."""
    if channel_id not in ASITE_REACTION_FAMILY:
        raise KeyError(channel_id)
    if material not in MAIN_MATERIALS:
        raise KeyError(material)
    return ASITE_CHANNEL_COLORS[channel_id]


def asite_panel_hatch(material: str) -> str | None:
    """Return the material hatch; reaction identity never determines hatching."""
    return ASITE_MATERIAL_HATCH[material]


def asite_main_bar_specs(
    frame: pd.DataFrame,
    groups: tuple = ASITE_MAIN_BAR_GROUPS,
    color_ids: dict[str, str] | None = None,
) -> list[dict]:
    """Build the fixed panel-(a) reaction-family bar specification."""
    color_ids = color_ids or {}
    bar_width = 0.10
    group_gap = 0.025
    specs = []
    for group_index, (family_label, entries) in enumerate(groups):
        offsets = (np.arange(len(entries)) - (len(entries) - 1) / 2) * (bar_width + group_gap)
        for offset, (material, channel_id) in zip(offsets, entries):
            row = frame[
                (frame["material"] == material)
                & (frame["channel_id"].astype(str) == channel_id)
            ].drop_duplicates("channel_id")
            if row.empty:
                continue
            top = row.sort_values("reaction_occurrence_total", ascending=False).iloc[0]
            specs.append({
                "family": family_label,
                "family_index": group_index,
                "material": material,
                "channel_id": channel_id,
                "x": group_index + float(offset),
                "ea": float(top["fit_ea_kJ_mol"]),
                "ea_error": float(top["fit_ea_se_kJ_mol"]),
                "ln_a": float(top["fit_intercept"]),
                "ln_a_error": float(top["fit_ln_A_se"]),
                "rate_unit": str(top["rate_unit"]),
                "color": asite_panel_color(color_ids.get(channel_id, channel_id), material),
                "hatch": asite_panel_hatch(material),
            })
    return specs


def args_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-residence-selection", type=Path,
                   help="Explicit upstream display-selection manifest; the plotter never computes an abundance cutoff")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--items", default="all")
    p.add_argument("--temperature", type=int, default=1666)
    p.add_argument(
        "--temperatures", default="",
        help="Comma-separated temperatures for si_temperature_sensitivity.",
    )
    p.add_argument(
        "--ea-unit",
        choices=["kJ/mol", "kcal/mol"],
        default="kJ/mol",
        help="Energy unit used in the A-ClO4 Arrhenius legend.",
    )
    p.add_argument("--mat-vis", default="auto", help="MatterVis source/API selector; use empty string to force CSV graph fallback.")
    return p


def style() -> None:
    from matplotlib import font_manager
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
        sans_fonts = ["Arial"]
    except ValueError:
        sans_fonts = ["DejaVu Sans"]
    math_fonts = {}
    if sans_fonts == ["Arial"]:
        math_fonts = {
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.sf": "Arial",
        }
    plt.rcParams.update({
        **math_fonts,
        "font.family": "sans-serif",
        "font.sans-serif": sans_fonts,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "hatch.linewidth": 0.5,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.pad_inches": 0.02,
    })


def species_label(smiles: str, role: str, rank: int) -> str:
    known = {
        "[H][O][H]": "water (H2O)",
        "[O][C][O]": "carbon dioxide (CO2)",
        "[Cl]": "chlorine atom (Cl)",
        "[H][Cl]": "hydrogen chloride (HCl)",
    }
    if smiles in known:
        return known[smiles]
    if from_line_notation is not None and name_entity is not None:
        try:
            name = name_entity(from_line_notation(smiles)).name
            if name.startswith("molecular entity "):
                name = name.removeprefix("molecular entity ")
            return f"{role.replace('_', ' ')} ({name})"
        except Exception:
            pass
    return f"{role.replace('_', ' ')} [{smiles}]"


def label_panel(
    axis: plt.Axes, label: str, *, x: float = 0.0, y: float = 1.05,
    ha: str = "left",
) -> None:
    axis.text(
        x, y, f"({label})", transform=axis.transAxes,
        ha=ha, va="bottom", fontsize=9, weight="bold", clip_on=False,
    )


def read_table(data: Path, name: str, required: tuple[str, ...] = ()) -> pd.DataFrame:
    path = data / "plots" / name
    if not path.is_file():
        return pd.DataFrame(columns=list(required))
    frame = pd.read_csv(path)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing plot-ready columns {missing}")
    return frame


def save_figure(
    fig: plt.Figure, directory: Path, stem: str, *, crop: bool = False
) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    if stem in {"main-arrhenius", "main-evo", "si_arrhenius", "si_temperature_sensitivity"}:
        return save_a4_figure(fig, directory, stem)
    paths = []
    save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.02} if crop else {}
    for suffix in ("png", "pdf", "svg"):
        path = directory / f"{stem}.{suffix}"
        fig.savefig(path, **save_kwargs)
        if suffix == "svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n",
                encoding="utf-8",
            )
        paths.append(str(path))
    plt.close(fig)
    return paths


def save_a4_figure(fig: plt.Figure, directory: Path, stem: str) -> list[str]:
    """Export a scientific plot on a 210 mm canvas with visible Arial 10 pt text."""
    import matplotlib as mpl
    from matplotlib import font_manager
    from matplotlib.table import Table
    from matplotlib.transforms import Bbox

    font_manager.findfont("Arial", fallback_to_default=False)
    # Cell text is owned by Matplotlib Table rather than being returned by
    # Figure.findobj(Text), so include it explicitly in styling and QA.
    table_cells = {}
    for table in fig.findobj(match=Table):
        table.auto_set_font_size(False)
        for key, cell in table.get_celld().items():
            table_cells[id(cell.get_text())] = (key, cell)
    text_artists = list(fig.findobj(match=Text)) + [cell.get_text() for _, cell in table_cells.values()]
    for text in text_artists:
        text.set_fontfamily("Arial")
        text.set_fontsize(10)
    target_width_in = 210.0 / 25.4
    pad_in = 0.04
    width, height = fig.get_size_inches()
    factor = target_width_in / width
    fig.set_size_inches(width * factor, height * factor)
    for _ in range(10):
        fig.canvas.draw()
        box = fig.get_tightbbox(fig.canvas.get_renderer())
        factor = (target_width_in - 2 * pad_in) / box.width
        if abs(factor - 1.0) < 0.0002:
            break
        width, height = fig.get_size_inches()
        fig.set_size_inches(width * factor, height * factor)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = fig.get_tightbbox(renderer)
    if box.width > target_width_in - 2 * pad_in + 0.005:
        raise ValueError(f"{stem}: content exceeds the 210 mm figure width")
    crop_box = Bbox.from_bounds(box.x0 - pad_in, box.y0 - pad_in,
                                target_width_in, box.height + 2 * pad_in)
    # Tighten the vertical paper boundary without changing the physical width,
    # data coordinates, or 10 pt text. Text containment is checked below.
    if stem == "main-evo":
        crop_box = Bbox.from_extents(crop_box.x0, crop_box.y0,
                                     crop_box.x1, crop_box.y1 - 0.045)
    elif stem == "main-arrhenius":
        crop_box = Bbox.from_extents(crop_box.x0, crop_box.y0 + 0.025,
                                     crop_box.x1, crop_box.y1 - 0.045)
    qa = directory / "_qa"
    qa.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"savefig.bbox": None}):
        fig.savefig(qa / f"{stem}.raw-render.png", dpi=600, bbox_inches=None, facecolor="white")
    # Saving at a different DPI can update cached artist transforms. Restore the
    # interactive canvas renderer before measuring text against crop_box.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    hidden_ticks = set()
    for axis in fig.axes:
        for tick_axis in (axis.xaxis, axis.yaxis):
            low, high = sorted(tick_axis.get_view_interval())
            for tick in tick_axis.get_major_ticks() + tick_axis.get_minor_ticks():
                if not low <= tick.get_loc() <= high:
                    hidden_ticks.update((id(tick.label1), id(tick.label2)))
    records = []
    seen_text_artists = set()
    for index, text in enumerate(text_artists):
        if id(text) in seen_text_artists:
            continue
        seen_text_artists.add(id(text))
        if id(text) in hidden_ticks or not text.get_visible() or not text.get_text().strip():
            continue
        bounds = text.get_window_extent(renderer)
        if bounds.width <= 0 or bounds.height <= 0:
            continue
        record = {
            "id": f"text-{index}", "text": text.get_text(),
            "text_bbox_px": [(bounds.x0 / fig.dpi - crop_box.x0) * 600,
                             (crop_box.y1 - bounds.y1 / fig.dpi) * 600,
                             (bounds.x1 / fig.dpi - crop_box.x0) * 600,
                             (crop_box.y1 - bounds.y0 / fig.dpi) * 600],
            "container_bbox_px": [0, 0, target_width_in * 600, crop_box.height * 600],
            "min_padding_px": 2, "font_name": text.get_fontproperties().get_name(),
            "font_size_pt": float(text.get_fontsize()),
        }
        if id(text) in table_cells:
            key, cell = table_cells[id(text)]
            cell_bounds = cell.get_window_extent(renderer)
            record["table_cell"] = list(key)
            record["table_cell_bbox_px"] = [
                (cell_bounds.x0 / fig.dpi - crop_box.x0) * 600,
                (crop_box.y1 - cell_bounds.y1 / fig.dpi) * 600,
                (cell_bounds.x1 / fig.dpi - crop_box.x0) * 600,
                (crop_box.y1 - cell_bounds.y0 / fig.dpi) * 600,
            ]
        records.append(record)
    if not records or any(r["font_name"] != "Arial" or r["font_size_pt"] != 10.0 for r in records):
        raise ValueError(f"{stem}: visible text is not uniformly Arial 10 pt")
    atomic_write_json(qa / f"{stem}.text-containment.json", {"panel": stem, "records": records})
    paths = []
    for suffix in ("png", "pdf", "svg"):
        path = directory / f"{stem}.{suffix}"
        fig.savefig(path, dpi=600, bbox_inches=crop_box, pad_inches=0, facecolor="white")
        if suffix == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
        paths.append(str(path))
    atomic_write_json(directory / "a4_typography_manifest.json", {
        "schema": "pap-h2.figure-typography/v1", "canonical_stem": stem,
        "target_width_mm": 210.0, "height_mm": crop_box.height * 25.4,
        "visible_text_family": "Arial", "visible_text_size_pt": 10.0,
        "visible_text_count": len(records), "png_dpi": 600,
        "text_containment": f"_qa/{stem}.text-containment.json",
        "outputs": [file_record(Path(path), root=repository_root()) for path in paths],
        "scope": "Typography and canvas changes only; source data and plotted values are unchanged.",
    })
    plt.close(fig)
    return paths


def draw_isotope_rate_axis(ax_rate: plt.Axes, rates: pd.DataFrame) -> None:
    styles = {"H": ("#4A90C4", "o", "-"), "D": ("#C97A50", "s", "--")}
    for isotope in ("H", "D"):
        series = rates[rates["isotope"] == isotope].sort_values("x_1000_over_T_K")
        color, marker, line = styles[isotope]
        ax_rate.plot(series["x_1000_over_T_K"], series["fit_log_rate"], line, color=color, linewidth=1.0,
                     zorder=1)
        errorbar = ax_rate.errorbar(series["x_1000_over_T_K"], series["log_rate"],
                                    yerr=series["log_rate_sem"], fmt=marker, color=color,
                                    markerfacecolor=color if isotope == "H" else "none", markeredgecolor=color,
                                    markeredgewidth=0.9, markersize=3.5 if isotope == "H" else 5.0,
                                    capsize=2, linewidth=0.75, label=isotope, zorder=2)
        errorbar.lines[0].set_zorder(3 if isotope == "H" else 4)
    ax_rate.set_xlabel(r"$1000/T$ (K$^{-1}$)")
    ax_rate.set_ylabel(r"$\ln(k / \mathrm{s}^{-1})$")
    ax_rate.legend(title="Initial isotope", frameon=False, loc="best", fontsize=8, title_fontsize=8)


def draw_isotope_ratio_axis(ax_ratio: plt.Axes, ratios: pd.DataFrame) -> None:
    ordered = ratios.sort_values("temperature_K")
    finite = ordered[["temperature_K", "h_over_d", "bootstrap_2p5", "bootstrap_97p5"]].dropna()
    if finite.empty:
        raise ValueError("no finite isotope-ratio points for plotting")
    ax_ratio.axhline(1, color="#999999", linestyle=":", linewidth=0.75)
    ax_ratio.vlines(finite["temperature_K"], finite["bootstrap_2p5"], finite["bootstrap_97p5"],
                    color="#4C5963", linewidth=0.8)
    ax_ratio.plot(finite["temperature_K"], finite["h_over_d"], "o-", color="#4C5963", markersize=3.5)
    ax_ratio.set_xlabel("Temperature (K)")
    ax_ratio.set_ylabel(r"Apparent $k_H/k_D$")


def write_isotope_text_spec(fig: plt.Figure, path: Path) -> None:
    """Capture renderer-measured visible text bounds against the figure canvas."""
    fig.set_dpi(600)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = float(fig.bbox.width), float(fig.bbox.height)
    records = []
    for axis in fig.axes:
        xlim, ylim = sorted(axis.get_xlim()), sorted(axis.get_ylim())
        xlabels = [label for value, label in zip(axis.get_xticks(), axis.get_xticklabels())
                   if xlim[0] <= value <= xlim[1]]
        ylabels = [label for value, label in zip(axis.get_yticks(), axis.get_yticklabels())
                   if ylim[0] <= value <= ylim[1]]
        texts = [axis.xaxis.label, axis.yaxis.label, axis.title, *axis.texts, *xlabels, *ylabels,
                 axis.xaxis.get_offset_text(), axis.yaxis.get_offset_text()]
        legend = axis.get_legend()
        if legend is not None:
            texts.extend([legend.get_title(), *legend.get_texts()])
        for text in texts:
            if not text.get_visible() or not text.get_text().strip():
                continue
            box = text.get_window_extent(renderer)
            if box.width <= 0 or box.height <= 0 or box.x1 < 0 or box.y1 < 0 or box.x0 > width or box.y0 > height:
                continue
            records.append({"id": f"text-{len(records)}", "text": text.get_text(),
                            "text_bbox_px": [float(box.x0), float(box.y0), float(box.x1), float(box.y1)],
                            "container_bbox_px": [0.0, 0.0, width, height], "min_padding_px": 2.0})
    if not records:
        raise ValueError("isotope figure has no measurable text")
    path.write_text(json.dumps({"panel": "isotope-comparison", "dpi": 600,
                                "coordinate_origin": "bottom-left", "records": records}, indent=2) + "\n", encoding="utf-8")


def write_isotope_qa_contract(directory: Path) -> None:
    """Create strict-QA inputs; visual review stays pending until inspection."""
    manifest = {
        "version": 1, "figure": {"canonical_stem": "isotope-comparison"},
        "outputs": [{"path": f"isotope-comparison.{suffix}"} for suffix in ("png", "pdf", "svg")],
        "target": {"width_mm": 171.45, "qa_dpi": 300, "min_dpi": 600, "max_dpi": 600},
        "panels": [
            {"id": "a", "source": "_qa/source-panel-a.png", "source_stage": "raw-render",
             "slot": [0.01, 0.02, 0.49, 0.98], "source_min_clearance_px": 8, "min_clearance_px": 8,
             "source_allow_touch_edges": [], "allow_touch_edges": []},
            {"id": "b", "source": "_qa/source-panel-b.png", "source_stage": "raw-render",
             "slot": [0.53, 0.02, 0.99, 0.98], "source_min_clearance_px": 8, "min_clearance_px": 8,
             "source_allow_touch_edges": [], "allow_touch_edges": []},
        ],
        "checks": {
            "whitespace": {"background_threshold": 245, "min_ink_fraction": 0.005,
                           "min_panel_bbox_fill": 0.15, "grid_rows": 12, "grid_columns": 20},
            "boundaries": {"bands": [{"id": "panel-gap", "rect": [0.49, 0.0, 0.53, 1.0], "max_ink_pixels": 0}]},
            "text_containment": {"applicable": True, "spec": "_qa/text_containment.json"},
            "annotations": {"applicable": False, "reason": "No arrows or callouts; axes labels, panel labels and legend are checked as text."},
            "geometry": {"applicable": False, "reason": "Both panels are direct vector plots without raster resizing or geometric transforms."},
            "colors": {"semantics": [{"id": "H", "color": "#4A90C4", "min_pixels": 10},
                                      {"id": "D", "color": "#C97A50", "min_pixels": 10}]},
        },
        "integrity": {"required_content": ["H and D apparent rates", "same-temperature rate ratio", "uncertainty"],
            "evidence": {"H and D apparent rates": "analysis plot table isotope_arrhenius_rates.csv",
                         "same-temperature rate ratio": "analysis plot table isotope_kie_by_temperature.csv",
                         "uncertainty": "seed SEM and independent seed-cluster bootstrap from analysis tables"},
            "scientific_changes": []},
        "consistency": {"constraints": ["Both panels use the same 500 fs persistent first-exit channel."],
                        "evidence": {"source": "analysis_manifest.json and the two plot-ready CSV files"}},
        "quantitative": {"transformations": ["Log rates, fits and bootstrap intervals were calculated during analysis."],
                         "units": {"temperature": "K", "rate": "s^-1", "ratio": "dimensionless"}},
        "deviations": {"records": []},
        "review": {"render_sha256": "REPLACE_AFTER_RENDER", "reviewer": "",
            "inspection": {"image": "isotope-comparison.png", "physical_width_mm": 171.45},
            "visual_status": "", "problems": {"scientific_expression": "", "geometry": "", "annotations": "",
                "readability": "", "submission_quality": ""}, "action": "", "stop_condition": "fixed"},
    }
    (directory / "figure.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (directory / "figure_contract.md").write_text(
        "# Figure contract: DAP-2 isotope comparison\n\n"
        "Canonical stem: isotope-comparison. The left panel displays precomputed 500 fs persistent "
        "first-exit H and D rates and their fitted lines; the right panel displays their same-temperature "
        "ratio and independent seed-cluster bootstrap intervals. Rates are in s^-1, temperature in K. "
        "H uses filled blue circles and D uses larger hollow orange squares, both at their exact temperature "
        "coordinates, so coincident values remain visible. Rate bars are the seed SEM in a log-rate "
        "approximation; ratio bars are 95% percentile bootstrap intervals. "
        "This is a high-temperature classical apparent comparison, not an experimental KIE or elementary barrier. "
        "Sparse line plots use a 0.005 minimum global ink fraction; raw panel renders and measured text bounds "
        "are retained under _qa. Final review is pending inspection at the target physical width.\n",
        encoding="utf-8")


def draw_isotope_comparison(data: Path, output: Path) -> list[str]:
    """Draw precomputed data and independent raw panel renders for strict QA."""
    rates = read_table(data, "isotope_arrhenius_rates.csv", (
        "isotope", "temperature_K", "x_1000_over_T_K", "log_rate", "log_rate_sem", "fit_log_rate",
    ))
    ratios = read_table(data, "isotope_kie_by_temperature.csv", (
        "temperature_K", "h_over_d", "bootstrap_2p5", "bootstrap_97p5",
    ))
    if rates.empty or ratios.empty or set(rates["isotope"]) != {"H", "D"}:
        raise ValueError("isotope plot tables require both H and D rates and observed ratios")
    if not np.isfinite(rates[["x_1000_over_T_K", "log_rate", "fit_log_rate"]].to_numpy(float)).all():
        raise ValueError("isotope Arrhenius plot contains unavailable rates or fits")
    qa_root = output / "isotope-comparison" / "_qa"
    qa_root.mkdir(parents=True, exist_ok=False)
    for panel, draw, table in (("a", draw_isotope_rate_axis, rates), ("b", draw_isotope_ratio_axis, ratios)):
        raw, axis = plt.subplots(figsize=(3.375, 2.65))
        draw(axis, table)
        label_panel(axis, panel, x=-0.19, y=1.03)
        raw.subplots_adjust(left=0.20, right=0.98, bottom=0.22, top=0.87)
        raw.savefig(qa_root / f"source-panel-{panel}.png", dpi=600)
        plt.close(raw)
    fig, (ax_rate, ax_ratio) = plt.subplots(1, 2, figsize=(6.75, 2.65))
    draw_isotope_rate_axis(ax_rate, rates)
    draw_isotope_ratio_axis(ax_ratio, ratios)
    label_panel(ax_rate, "a", x=-0.19, y=1.03)
    label_panel(ax_ratio, "b", x=-0.19, y=1.03)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.22, top=0.87, wspace=0.48)
    write_isotope_text_spec(fig, qa_root / "text_containment.json")
    paths = save_figure(fig, output / "isotope-comparison", "isotope-comparison")
    write_isotope_qa_contract(output / "isotope-comparison")
    return paths


def resolve_mattervis(executable: str) -> str | None:
    """Resolve the public MatterVis executable without importing its internals."""
    if not executable:
        return None
    if executable == "auto":
        return shutil.which("mat-vis") or str(Path(sys.executable).with_name("mat-vis"))
    return executable


def render_mattervis_map(
    data: Path, directory: Path, executable: str
) -> tuple[list[tuple[str, Path]], list[dict]]:
    """Render each analysis-provided A-site topology with public mat-vis."""
    atoms = read_table(data, "reaction_map_atoms.csv")
    if atoms.empty:
        return [], []
    directory.mkdir(parents=True, exist_ok=True)
    rendered: list[tuple[str, Path]] = []
    records: list[dict] = []
    for cation_id, group in atoms.groupby("cation_id", sort=False):
        stem = str(cation_id).replace("/", "_")
        xyz = directory / f".mattervis-{stem}.xyz"
        image = directory / f".mattervis-{stem}.png"
        lines = [str(len(group)), f"{cation_id} A-site topology"]
        lines.extend(
            f"{row.element} {float(row.x_A):.8f} {float(row.y_A):.8f} {float(row.z_A):.8f}"
            for row in group.itertuples()
        )
        xyz.write_text("\n".join(lines) + "\n", encoding="utf-8")
        inspect_command = [executable, "inspect", str(xyz), "--json"]
        inspected = subprocess.run(
            inspect_command, capture_output=True, text=True, check=False
        )
        if inspected.returncode != 0:
            raise RuntimeError(
                f"MatterVis inspect failed for {cation_id}: {inspected.stderr.strip()}"
            )
        inspect_payload = json.loads(inspected.stdout)
        render_command = [
            executable, "render", str(xyz), "-o", str(image),
            "--backend", "cpu", "--style", "ball_stick", "--orthogonal",
            "--no-cell", "--no-axes", "--background", "#FFFFFF",
            "--width", "900", "--height", "420", "--scale", "1", "--json",
        ]
        rendered_result = subprocess.run(
            render_command, capture_output=True, text=True, check=False
        )
        if rendered_result.returncode != 0:
            raise RuntimeError(
                f"MatterVis render failed for {cation_id}: "
                f"{rendered_result.stderr.strip()}"
            )
        render_payload = json.loads(rendered_result.stdout)
        if not image.is_file() or image.stat().st_size == 0:
            raise RuntimeError(f"MatterVis returned no image for {cation_id}")
        rendered.append((str(cation_id), image))
        records.append({
            "cation_id": str(cation_id),
            "inspect_command": inspect_command,
            "inspect": inspect_payload,
            "render_command": render_command,
            "render": render_payload,
        })
        xyz.unlink(missing_ok=True)
    return rendered, records

def plot_structure_panel(
    axis: plt.Axes, data: Path, rendered: list[tuple[str, Path]] | None = None
) -> None:
    if rendered:
        axis.axis("off")
        for index, (cation_id, image_path) in enumerate(rendered):
            inset = axis.inset_axes([0.01 + index * 0.33, 0.10, 0.31, 0.78])
            inset.imshow(plt.imread(image_path))
            inset.axis("off")
            inset.text(
                0.5, -0.04, str(cation_id).replace("H2DABCO", r"H$_2$DABCO").replace("H2pz", r"H$_2$pz").replace("H2hpz", r"H$_2$hpz"), transform=inset.transAxes,
                ha="center", va="top", fontsize=8,
            )
        axis.text(
            0.01, 0.98, "A-site topology", transform=axis.transAxes,
            ha="left", va="top", fontsize=9, weight="bold", color="#222222",
        )
        return
    atoms = read_table(data, "reaction_map_atoms.csv")
    bonds = read_table(data, "reaction_map_bonds.csv")
    axis.axis("off")
    if atoms.empty:
        axis.text(0.5, 0.5, "A-site reaction map\n(structure table unavailable)", ha="center", va="center")
        return
    for cation_id, group in atoms.groupby("cation_id", sort=False):
        x_shift = list(atoms["cation_id"].drop_duplicates()).index(cation_id) * 0.34 + 0.03
        x = group["x_A"].to_numpy(float)
        y = group["y_A"].to_numpy(float)
        scale = max(np.ptp(x), np.ptp(y), 1.0)
        x0, y0 = float(np.min(x)), float(np.min(y))
        x = (x - x0) / scale * 0.25 + x_shift
        y = (y - y0) / scale * 0.25 + 0.55
        lookup = {int(row.atom_index): ((float(row.x_A) - x0) / scale * 0.25 + x_shift, (float(row.y_A) - y0) / scale * 0.25 + 0.55) for row in group.itertuples()}
        local_bonds = bonds[bonds["cation_id"] == cation_id] if not bonds.empty else pd.DataFrame()
        for row in local_bonds.itertuples():
            if int(row.atom_i) in lookup and int(row.atom_j) in lookup:
                axis.plot([lookup[int(row.atom_i)][0], lookup[int(row.atom_j)][0]], [lookup[int(row.atom_i)][1], lookup[int(row.atom_j)][1]], color="#777777", lw=0.7, zorder=1)
        for xi, yi, element in zip(x, y, group["element"]):
            axis.scatter([xi], [yi], s=28, color="#FFFFFF", edgecolor="#222222", linewidth=0.5, zorder=2)
            axis.text(xi, yi, str(element), ha="center", va="center", fontsize=8, zorder=3)
        display_id = str(cation_id).replace("H2DABCO", r"H$_2$DABCO").replace("H2pz", r"H$_2$pz").replace("H2hpz", r"H$_2$hpz")
        axis.text(x_shift + 0.125, 0.36, display_id, ha="center", va="top", fontsize=8)
    axis.set_xlim(0, 1.05)
    axis.set_ylim(0.28, 0.92)
    axis.text(0.02, 0.97, "A-site topology", transform=axis.transAxes, ha="left", va="top", fontsize=9, weight="bold")


def prepare_polyhedra(data: Path, temperature: int) -> pd.DataFrame:
    """Return one-temperature polyhedral metrics for the requested figure."""
    poly = read_table(
        data,
        "polyhedra.csv",
        (
            "material", "temperature_K", "time_ps", "eligible_fraction_mean",
            "ax12_distortion_mean", "ax12_distortion_sem",
            "ax12_cn12_fraction_mean", "ax12_cn12_fraction_sem",
            "bx6_distortion_mean", "bx6_distortion_sem",
            "bx6_cn6_fraction_mean", "bx6_cn6_fraction_sem",
        ),
    )
    if poly.empty:
        return poly
    poly = poly[poly["temperature_K"] == temperature].copy()
    poly["ax12_population_fraction_mean"] = poly["eligible_fraction_mean"] * poly["ax12_cn12_fraction_mean"]
    poly["bx6_population_fraction_mean"] = poly["eligible_fraction_mean"] * poly["bx6_cn6_fraction_mean"]
    return poly


def prepare_polyhedron_cshm(data: Path, temperature: int) -> pd.DataFrame:
    """Return late-NPT-baselined tracked-shell CShM for the main figure."""
    frame = read_table(
        data,
        "polyhedron_cshm_temperature_sensitivity.csv",
        (
            "material", "temperature_K", "time_ps", "shell",
            "persistent_maximum_excess_cshm_mean",
            "persistent_maximum_excess_cshm_sem",
        ),
    )
    return frame[frame["temperature_K"] == temperature].copy() if not frame.empty else frame


def prepare_bx6_geometry(data: Path) -> pd.DataFrame:
    """Return geometry-only BX6 CShM and valid tracked-shell count."""
    return read_table(
        data,
        "bx6_geometry.csv",
        (
            "material", "time_ps", "bx6_count_mean", "bx6_count_sem",
            "bx6_cshm_median_mean", "bx6_cshm_median_sem",
        ),
    )


def prepare_support_lag_ecdf(data: Path) -> pd.DataFrame:
    """Return the analyzer-produced chemistry-to-local-support lag ECDF."""
    return read_table(
        data,
        "chemistry_support_lag_ecdf_500fs.csv",
        (
            "material", "temperature_K", "lag_ps",
            "cumulative_fraction_mean", "cumulative_fraction_sem",
            "chemistry_first_fraction_mean", "chemistry_first_fraction_min",
            "chemistry_first_fraction_max", "seed_count",
            "events_per_seed_min", "events_per_seed_max",
        ),
    )


def prepare_main_evo_bx6_inset(data: Path) -> pd.DataFrame:
    """Return analyzer-filtered persistent BX6 excess-CShM inset data."""
    return read_table(
        data,
        "bx6_geometry_main_evo_1666K.csv",
        (
            "material", "time_ps", "bx6_count_mean",
            "bx6_cshm_median_mean", "bx6_cshm_median_sem", "plot_supported",
        ),
    )


def parse_temperatures(value: str) -> list[int]:
    """Parse an explicit, ordered temperature list for the SI comparison."""
    if not value.strip():
        raise ValueError("--temperatures is required for si_temperature_sensitivity")
    temperatures = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not temperatures or len(set(temperatures)) != len(temperatures):
        raise ValueError(f"invalid temperature list: {value!r}")
    return temperatures


def prepare_temperature_sensitivity_species(
    data: Path, temperatures: list[int]
) -> pd.DataFrame:
    """Read canonical persistent product populations for all requested temperatures."""
    frame = read_table(
        data,
        "species_time.csv",
        ("material", "temperature_K", "time_ps", "operation_label", "mean_count", "sem_count"),
    )
    frame["mean_percent"] = frame["mean_count"] / 192.0 * 100.0
    frame["sem_percent"] = frame["sem_count"] / 192.0 * 100.0
    selected = frame[frame["temperature_K"].isin(temperatures)].copy()
    missing = sorted(set(temperatures) - set(selected["temperature_K"].unique()))
    if missing:
        raise ValueError(f"species_time.csv lacks requested temperatures: {missing}")
    return selected


def prepare_temperature_sensitivity_bx6(
    data: Path, temperatures: list[int]
) -> pd.DataFrame:
    """Read matched explicit K-Cl6 CShM/count summaries for requested temperatures."""
    frame = read_table(
        data,
        "bx6_kcl6_temperature_sensitivity.csv",
        (
            "material", "temperature_K", "time_ps",
            "bx6_count_mean", "bx6_count_sem",
            "bx6_cshm_median_mean", "bx6_cshm_median_sem",
        ),
    )
    selected = frame[frame["temperature_K"].isin(temperatures)].copy()
    missing = sorted(set(temperatures) - set(selected["temperature_K"].unique()))
    if missing:
        raise ValueError(f"bx6_kcl6_temperature_sensitivity.csv lacks requested temperatures: {missing}")
    return selected


def draw_si_temperature_sensitivity(
    data: Path, output: Path, temperatures: list[int]
) -> list[str]:
    """Draw species-above-CShM pairs for explicit Heating temperatures."""
    species = prepare_temperature_sensitivity_species(data, temperatures)
    cshm = prepare_temperature_sensitivity_bx6(data, temperatures)
    materials = MAIN_MATERIALS
    species_labels = [
        label for label in SPECIES_COLORS
        if label in set(species["operation_label"].astype(str))
    ]
    finite_cshm_upper = (
        cshm["bx6_cshm_median_mean"].to_numpy(float)
        + cshm["bx6_cshm_median_sem"].fillna(0.0).to_numpy(float)
    )
    finite_cshm_upper = finite_cshm_upper[np.isfinite(finite_cshm_upper)]
    cshm_upper = max(1.0, math.ceil(float(finite_cshm_upper.max()) * 2.0) / 2.0)
    # Extra vertical room keeps 10 pt panel labels outside the preceding row.
    fig = plt.figure(figsize=(7.2, 9.2))
    height_ratios = []
    plot_rows: list[tuple[int, int]] = []
    for temperature_index, _ in enumerate(temperatures):
        species_row = len(height_ratios)
        height_ratios.extend([0.72, 0.20])
        cshm_row = len(height_ratios)
        height_ratios.append(0.64)
        plot_rows.append((species_row, cshm_row))
        if temperature_index < len(temperatures) - 1:
            height_ratios.append(0.25)
    grid = fig.add_gridspec(
        len(height_ratios), len(materials),
        height_ratios=height_ratios,
        left=0.12, right=0.965, bottom=0.065, top=0.82,
        hspace=0.08, wspace=0.40,
    )
    axes = []
    for temperature_index, temperature in enumerate(temperatures):
        species_row, cshm_row = plot_rows[temperature_index]
        for material_index, material in enumerate(materials):
            species_axis = fig.add_subplot(grid[species_row, material_index])
            cshm_axis = fig.add_subplot(grid[cshm_row, material_index])
            axes.extend([species_axis, cshm_axis])
            if material_index == 0:
                species_axis.text(
                    0.0, 1.04, f"({chr(ord('a') + 2 * temperature_index)})",
                    transform=species_axis.transAxes, ha="left", va="bottom",
                    fontsize=9, weight="bold", clip_on=False,
                )
                cshm_axis.text(
                    0.0, 1.04, f"({chr(ord('a') + 2 * temperature_index + 1)})",
                    transform=cshm_axis.transAxes, ha="left", va="bottom",
                    fontsize=9, weight="bold", clip_on=False,
                )
                cshm_axis.text(
                    0.96, 0.04, f"{temperature} K", transform=cshm_axis.transAxes,
                    ha="right", va="bottom", fontsize=8, zorder=6,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.4},
                )
            species_subset = species[
                (species["material"] == material)
                & (species["temperature_K"] == temperature)
            ]
            for label, group in species_subset.groupby("operation_label", sort=False):
                group = group.sort_values("time_ps")
                color = SPECIES_COLORS.get(str(label), "#777777")
                species_axis.plot(
                    group["time_ps"].to_numpy(float),
                    group["mean_percent"].to_numpy(float),
                    lw=0.9, color=color, label=str(label),
                )
                sem = group["sem_percent"].fillna(0.0).to_numpy(float)
                mean = group["mean_percent"].to_numpy(float)
                time = group["time_ps"].to_numpy(float)
                species_axis.fill_between(
                    time, mean - sem, mean + sem, color=color, alpha=0.10,
                )
            species_axis.set_xscale("log")
            species_axis.set_xlim(0.1, 100.0)
            species_axis.set_yscale("log")
            species_axis.set_ylim(0.01, 100.0)
            species_axis.set_xlabel("")
            species_axis.tick_params(labelbottom=False)
            if material_index == 0:
                species_axis.set_ylabel("A-site population\n(%)")
            else:
                species_axis.tick_params(labelleft=False)
            if temperature_index == 0:
                species_axis.set_title(material, fontsize=8, weight="bold", pad=3)

            cshm_subset = cshm[
                (cshm["material"] == material)
                & (cshm["temperature_K"] == temperature)
            ]
            group = cshm_subset.sort_values("time_ps")
            supported = group[group["bx6_count_mean"] >= 19.2]
            cshm_axis.plot(
                supported["time_ps"].to_numpy(float),
                supported["bx6_cshm_median_mean"].to_numpy(float),
                lw=0.9, color=POLYHEDRON_COLORS["B-X6"], label=r"BX$_6$ excess CShM",
            )
            sem = supported["bx6_cshm_median_sem"].fillna(0.0).to_numpy(float)
            mean = supported["bx6_cshm_median_mean"].to_numpy(float)
            time = supported["time_ps"].to_numpy(float)
            cshm_axis.fill_between(
                time, mean - sem, mean + sem,
                color=POLYHEDRON_COLORS["B-X6"], alpha=0.10,
            )
            count_axis = cshm_axis.twinx()
            count_axis.plot(
                group["time_ps"].to_numpy(float),
                group["bx6_count_mean"].to_numpy(float),
                lw=0.75, ls=":", color="#555555", label=r"BX$_6$ count",
            )
            count_axis.set_ylim(0, 192)
            count_axis.set_yticks([0, 96, 192])
            if material_index == len(materials) - 1:
                count_axis.set_ylabel(r"BX$_6$ count", color="#555555", fontsize=8)
                count_axis.tick_params(axis="y", labelsize=8, colors="#555555", pad=8)
                count_axis.spines["right"].set_visible(True)
                count_axis.spines["right"].set_color("#555555")
            else:
                count_axis.tick_params(axis="y", right=False, labelright=False)
                count_axis.spines["right"].set_visible(False)
            cshm_axis.set_xscale("log")
            cshm_axis.set_xlim(0.1, 100.0)
            cshm_axis.tick_params(axis="x", pad=8)
            cshm_axis.set_ylim(0.0, cshm_upper)
            if temperature_index == len(temperatures) - 1:
                cshm_axis.set_xlabel(r"$t$ (ps)")
            else:
                cshm_axis.set_xlabel("")
                cshm_axis.tick_params(labelbottom=False)
            if material_index == 0:
                cshm_axis.set_ylabel("BX$_6$ excess\nCShM")
            else:
                cshm_axis.tick_params(labelleft=False)

    legend_axis = fig.add_axes([0.12, 0.845, 0.845, 0.13])
    legend_axis.axis("off")
    species_legend = legend_axis.legend(
        [Line2D([], [], color=SPECIES_COLORS[label], lw=1.2) for label in species_labels],
        [SPECIES_DISPLAY_LABELS[label] for label in species_labels],
        frameon=False, fontsize=8, ncol=6,
        loc="upper center", bbox_to_anchor=(0.5, 1.0),
        handlelength=1.1, columnspacing=0.75, handletextpad=0.3,
        labelspacing=0.25,
    )
    legend_axis.add_artist(species_legend)
    bx6_legend = legend_axis.legend(
        [
            Line2D([], [], color=POLYHEDRON_COLORS["B-X6"], lw=1.2),
            Line2D([], [], color="#555555", lw=0.9, ls=":"),
        ],
        [r"BX$_6$ excess CShM", r"BX$_6$ count"], frameon=False, fontsize=8, ncol=2,
        loc="lower center", bbox_to_anchor=(0.5, 0.0),
        handlelength=1.2, columnspacing=0.8, handletextpad=0.35,
    )
    legend_axis.add_artist(bx6_legend)
    small_text = [
        (text.get_text(), text.get_fontsize())
        for text in fig.findobj(match=Text)
        if text.get_text().strip() and text.get_fontsize() < 8.0
    ]
    if small_text:
        raise ValueError(f"temperature-sensitivity figure contains text below 8 pt: {small_text}")
    return save_figure(
        fig, output / "si_temperature_sensitivity", "si_temperature_sensitivity", crop=True
    )


def draw_main(
    data: Path, output: Path, temperature: int, mat_vis: str
) -> tuple[list[str], list[dict]]:
    materials = MAIN_MATERIALS
    ncols = len(materials)
    fig = plt.figure(figsize=(7.2, 6.6))
    grid = fig.add_gridspec(
        6, ncols,
        height_ratios=[0.28, 1.05, 0.42, 1.30, 0.22, 1.05],
        left=0.085, right=0.965, bottom=0.075, top=0.975,
        hspace=0.48, wspace=0.44,
    )
    mattervis_records: list[dict] = []

    # --- (a) Initial A-site population vs time (branches) ---
    species_legend_axis = fig.add_subplot(grid[0, :])
    species_legend_axis.axis("off")
    # --- (b) Grouped bar charts: Ea and ln A per canonical A+ClO4 channel ---
    a_grid = grid[3, :].subgridspec(1, 2, wspace=0.30)
    bar_ax = fig.add_subplot(a_grid[0, 0])
    lnA_ax = fig.add_subplot(a_grid[0, 1])
    label_panel(bar_ax, "b")
    asite_arr = _asite_arrhenius_frame(data)
    asite_arr = asite_arr[asite_arr["material"].isin(materials)].copy()

    specs = asite_main_bar_specs(asite_arr)
    for axis, value_key, error_key in [
        (bar_ax, "ea", "ea_error"),
        (lnA_ax, "ln_a", "ln_a_error"),
    ]:
        for spec in specs:
            axis.bar(
                spec["x"], spec[value_key], 0.10,
                yerr=spec[error_key], color=spec["color"],
                edgecolor="#3f3f3f", linewidth=0.45,
                capsize=2.0, error_kw={"lw": 0.7, "zorder": 4}, zorder=2,
            )
            if spec["hatch"]:
                axis.bar(
                    spec["x"], spec[value_key], 0.10,
                    facecolor="none", edgecolor="white", linewidth=0,
                    hatch=spec["hatch"], zorder=3,
                )

    family_centers = np.arange(len(ASITE_MAIN_BAR_GROUPS))
    family_labels = [
        r"N–H + ClO$_4^-$",
        r"C–H + ClO$_4^-$",
        r"C–N",
    ]
    for axis, ylabel in [
        (bar_ax, r"$E_a^{\mathrm{app}}$ (kJ mol$^{-1}$)"),
        (lnA_ax, r"$\ln A$"),
    ]:
        axis.set_xticks(family_centers)
        axis.set_xticklabels(family_labels, fontsize=8)
        axis.set_ylabel(ylabel, fontsize=8)
        axis.tick_params(axis="x", direction="out", bottom=True, zorder=6)
        axis.spines["bottom"].set_zorder(6)
        axis.spines["left"].set_zorder(6)

    reaction_legend_axis = fig.add_subplot(grid[2, :])
    reaction_legend_axis.axis("off")
    material_handles = [
        Patch(
            facecolor="#666666", edgecolor="white",
            hatch=asite_panel_hatch(material), label=material,
        )
        for material in MAIN_MATERIALS
    ]
    reaction_legend_axis.legend(
        handles=material_handles,
        frameon=False, fontsize=8, ncol=3, loc="center",
        handlelength=1.0, columnspacing=1.5, handletextpad=0.4,
    )

    lnA_ax.text(
        1.0 / 3.0, 0.98, r"$A$: cm$^3$ mol$^{-1}$ s$^{-1}$",
        transform=lnA_ax.transAxes, ha="center", va="top", fontsize=8,
    )
    lnA_ax.text(
        5.0 / 6.0, 0.98, r"$A$: s$^{-1}$",
        transform=lnA_ax.transAxes, ha="center", va="top", fontsize=8,
    )
    bar_ax.set_ylim(0, None)
    finite_lnA_upper = [
        spec["ln_a"] + spec["ln_a_error"]
        for spec in specs
        if np.isfinite(spec["ln_a"]) and np.isfinite(spec["ln_a_error"])
    ]
    lnA_top = max(finite_lnA_upper, default=37.0)
    lnA_ax.set_ylim(28, math.ceil((lnA_top + 0.8) * 2.0) / 2.0)

    # species_time.csv is the complete material/temperature/time/operation grid;
    # absent classified products are explicit zeros and must remain plotted.
    species = read_table(data, "species_time.csv", (
        "material", "temperature_K", "time_ps", "mean_percent", "sem_percent"
    ))
    axes = []
    species_palette = SPECIES_COLORS
    species_order = list(species_palette)
    species_selected = species[species["temperature_K"] == temperature]
    shared_time_max = float(species_selected["time_ps"].max()) if not species_selected.empty else 100.0
    for index, material in enumerate(materials):
        axis = fig.add_subplot(grid[1, index])
        if index == 0:
            label_panel(axis, "a")
        axes.append(axis)
        subset = species[(species["material"] == material) & (species["temperature_K"] == temperature)].copy()
        if subset.empty:
            pass
        elif "operation_label" in subset.columns:
            groups = subset.groupby("operation_label", sort=False)
            for label, raw_group in groups:
                group = raw_group.sort_values("time_ps").groupby("time_ps", as_index=False).mean(numeric_only=True)
                color = species_palette.get(str(label), "#777777")
                axis.plot(group["time_ps"], group["mean_percent"], lw=1.0, label=str(label), color=color)
                sem = group["sem_percent"].fillna(0.0)
                axis.fill_between(group["time_ps"], group["mean_percent"] - sem, group["mean_percent"] + sem, color=color, alpha=0.10)
        else:
            parent_smiles = subset.loc[subset["role"] == "parent_A", "smiles"].iloc[0] if (subset["role"] == "parent_A").any() else None
            candidates = []
            for smi, sg in subset.groupby("smiles", sort=False):
                text_smi = str(smi)
                if text_smi in {"[O][C][O]", "[H][O][H]", "[Cl]", "[H][Cl]"} or text_smi == str(parent_smiles) or "N" not in text_smi:
                    continue
                candidates.append((float(sg["mean_count"].max()), text_smi))
            selected_smiles = {smi for _, smi in sorted(candidates, reverse=True)[:3]}
            if parent_smiles is not None: selected_smiles.add(str(parent_smiles))
            for _, raw_group in subset[subset["smiles"].isin(selected_smiles)].groupby("smiles", sort=False):
                raw_group = raw_group.sort_values("time_ps")
                group = raw_group.groupby("time_ps", as_index=False).mean(numeric_only=True)
                rank = int(raw_group["rank"].iloc[0]) if "rank" in raw_group else 0
                smiles = str(raw_group["smiles"].iloc[0])
                role = str(raw_group["role"].iloc[0])
                label = "intact parent A" if role == "parent_A" else species_label(smiles, "A-site intermediate", rank)
                color = SPECIES_COLORS["intact parent A"] if role == "parent_A" else "#777777"
                axis.plot(group["time_ps"], group["mean_count"], lw=1.0, label=label, color=color)
                sem = group.get("sem_count", pd.Series(0.0, index=group.index)).fillna(0.0)
                axis.fill_between(group["time_ps"], group["mean_count"] - sem, group["mean_count"] + sem, color=color, alpha=0.10)
        axis.set_xlabel(r"$t$ (ps)")
        axis.set_xscale("log")
        axis.set_xlim(1.0e-1, 1.0e2)
        axis.set_yscale("symlog", linthresh=0.05, linscale=0.5, base=10)
        axis.set_ylim(0.0, 1.2e2)
        axis.set_yticks([0.0, 0.1, 1.0, 10.0, 100.0])
        axis.set_yticklabels(["0", "0.1", "1", "10", "100"])
        if index == 0:
            axis.set_ylabel("initial A-site population\n(%)")
    species_in_main = species[species["material"].isin(materials) & (species["temperature_K"] == temperature)]
    present_labels = set(species_in_main.get("operation_label", pd.Series(dtype=str)).astype(str))
    legend_labels = [label for label in species_order if label in present_labels]
    species_legend_axis.legend(
        [Line2D([], [], color=species_palette[label], lw=1.4) for label in legend_labels],
        legend_labels, frameon=False, loc="center", ncol=6, fontsize=8,
        handlelength=1.4, columnspacing=1.0, handletextpad=0.4, labelspacing=0.3,
    )

    poly = prepare_bx6_geometry(data)
    poly_legend_axis = fig.add_subplot(grid[4, :])
    poly_legend_axis.axis("off")
    structural_grid = grid[5, :].subgridspec(1, ncols, wspace=0.44)
    first_structural_axis = None
    structural_axes = []
    for index, material in enumerate(materials):
        axis = fig.add_subplot(
            structural_grid[0, index],
            sharey=first_structural_axis if first_structural_axis is not None else None,
        )
        if first_structural_axis is None:
            first_structural_axis = axis
        structural_axes.append(axis)
        if index == 0:
            label_panel(axis, "c", y=1.02)
        subset = poly[poly["material"] == material].sort_values("time_ps")
        supported = subset[subset["bx6_count_mean"] >= 19.2]
        color = POLYHEDRON_COLORS["B-X6"]
        axis.plot(
            supported["time_ps"], supported["bx6_cshm_median_mean"],
            lw=1.1, color=color,
        )
        sem_values = supported["bx6_cshm_median_sem"].fillna(0.0)
        axis.fill_between(
            supported["time_ps"].to_numpy(dtype=float),
            (supported["bx6_cshm_median_mean"] - sem_values).to_numpy(dtype=float),
            (supported["bx6_cshm_median_mean"] + sem_values).to_numpy(dtype=float),
            color=color, alpha=0.10,
        )
        count_axis = axis.twinx()
        count_axis.plot(
            subset["time_ps"], subset["bx6_count_mean"],
            color="#555555", lw=0.75, ls=":",
        )
        count_axis.set_ylim(0, 192)
        count_axis.set_yticks([0, 96, 192])
        count_axis.tick_params(axis="y", labelsize=8, colors="#555555")
        if index == len(materials) - 1:
            count_axis.spines["right"].set_visible(True)
            count_axis.spines["right"].set_color("#555555")
            count_axis.spines["right"].set_linewidth(0.75)
            count_axis.tick_params(axis="y", right=True, labelright=True)
            count_axis.set_ylabel(r"BX$_6$ count", color="#555555", fontsize=8)
        else:
            count_axis.tick_params(axis="y", right=False, labelright=False)
            count_axis.spines["right"].set_visible(False)
        axis.text(
            0.97, 0.06, material, transform=axis.transAxes,
            ha="right", va="bottom", fontsize=8,
        )
        axis.set_xlabel(r"$t$ (ps)")
        axis.set_xscale("log")
        axis.set_xlim(1.0e-1, shared_time_max)
        if index == 0:
            axis.set_ylabel(r"BX$_6$ excess CShM")
        else:
            axis.tick_params(labelleft=False)
    structural_axes[1].legend(
        [
            Line2D([], [], color=POLYHEDRON_COLORS["B-X6"]),
            Line2D([], [], color="#555555", ls=":"),
        ],
        [r"BX$_6$ excess CShM", r"BX$_6$ count"],
        frameon=False, fontsize=8, ncol=2,
        loc="lower center", bbox_to_anchor=(0.5, 1.02),
        handlelength=1.4, columnspacing=1.0,
    )
    if poly.empty:
        fig.text(0.5, 0.08, "Polyhedron panels require eligible-frame plot-ready data", ha="center", fontsize=8)
    small_text = [
        (text.get_text(), text.get_fontsize())
        for text in fig.findobj(match=Text)
        if text.get_text().strip() and text.get_fontsize() < 8.0
    ]
    if small_text:
        raise ValueError(f"main figure contains text below 8 pt: {small_text}")
    paths = save_figure(fig, output / "main", "main")
    return paths, mattervis_records


def draw_main_arrhenius(data: Path, output: Path) -> list[str]:
    """Draw persistent first-exit channel slopes and prefactors (Fig. 4)."""
    frame = _persistent_channel_frame(data)
    frame = frame[frame["material"].isin(MAIN_MATERIALS)].copy()
    specs = asite_main_bar_specs(
        frame, PERSISTENT_MAIN_BAR_GROUPS, PERSISTENT_CHANNEL_COLOR_IDS
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.65))
    family_centers = np.arange(len(PERSISTENT_MAIN_BAR_GROUPS))
    family_labels = ["N–H", "C–H", "C–N"]
    for index, (axis, value_key, error_key, ylabel) in enumerate((
        (axes[0], "ea", "ea_error", r"$E_{\mathrm{a}}^{\mathrm{app}}$ (kJ mol$^{-1}$)"),
        (axes[1], "ln_a", "ln_a_error", r"$\ln A$"),
    )):
        for spec in specs:
            axis.bar(
                spec["x"], spec[value_key], 0.10,
                yerr=spec[error_key], color=spec["color"],
                edgecolor="#3f3f3f", linewidth=0.45, capsize=2.0,
                error_kw={"lw": 0.7, "zorder": 4}, zorder=2,
            )
            if spec["hatch"]:
                axis.bar(
                    spec["x"], spec[value_key], 0.10,
                    facecolor="none", edgecolor="white", linewidth=0,
                    hatch=spec["hatch"], zorder=3,
                )
        axis.set_xticks(family_centers)
        axis.set_xticklabels(family_labels)
        axis.set_ylabel(ylabel)
        label_panel(axis, chr(ord("a") + index), y=1.02)
    axes[0].set_ylim(0, None)
    finite_ln_a = [
        spec["ln_a"] + spec["ln_a_error"]
        for spec in specs
        if np.isfinite(spec["ln_a"]) and np.isfinite(spec["ln_a_error"])
    ]
    axes[1].set_ylim(28, math.ceil((max(finite_ln_a, default=37.0) + 0.8) * 2.0) / 2.0)
    axes[1].text(
        0.5, 0.98, r"$A$: s$^{-1}$",
        transform=axes[1].transAxes, ha="center", va="top",
    )
    # Legends are figure-level artists.  Earlier versions re-attached them with
    # axes.add_artist(), which gives them the axes clip path; because both
    # legends sit above the axes they were clipped away in every render.
    material_handles = [
        Patch(
            facecolor="#8a8a8a", edgecolor="white",
            hatch=asite_panel_hatch(material), label=material,
        )
        for material in MAIN_MATERIALS
    ]
    present = {spec["channel_id"] for spec in specs}
    channel_entries = [
        ("N–H", ["PX-NH"]),
        ("C–H (DAP-2, PAP-2)", ["PX-CH"]),
        (r"C2-$\alpha$ C–H (PAP-H2)", ["PX-C2a"]),
        (r"C3-$\alpha$ C–H (PAP-H2)", ["PX-C3a"]),
        (r"C3-$\beta$ C–H (PAP-H2)", ["PX-C3b"]),
        ("C–N (DAP-2, PAP-2)", ["PX-CN"]),
        ("C2–N (PAP-H2)", ["PX-CN2"]),
        ("C3–N (PAP-H2)", ["PX-CN3"]),
    ]
    channel_handles = []
    seen_colors = set()
    for label, ids in channel_entries:
        if not present.intersection(ids):
            continue
        color = ASITE_CHANNEL_COLORS[PERSISTENT_CHANNEL_COLOR_IDS[ids[0]]]
        mapped = {ASITE_CHANNEL_COLORS[PERSISTENT_CHANNEL_COLOR_IDS[i]] for i in ids}
        if mapped != {color} or color in seen_colors:
            raise ValueError(f"legend swatch {label} does not map to exactly one plotted color")
        seen_colors.add(color)
        channel_handles.append(Patch(facecolor=color, edgecolor="none", label=label))
    plotted_colors = {spec["color"] for spec in specs}
    if plotted_colors != seen_colors:
        raise ValueError(f"legend colors {seen_colors} differ from plotted colors {plotted_colors}")
    fig.legend(
        handles=channel_handles, frameon=False, ncol=4,
        loc="upper left", bbox_to_anchor=(0.075, 1.0),
        handlelength=1.0, columnspacing=1.2, handletextpad=0.4, labelspacing=0.35,
    )
    fig.legend(
        handles=material_handles, frameon=False, ncol=1,
        loc="upper right", bbox_to_anchor=(0.995, 1.0),
        handlelength=1.6, handleheight=1.0, handletextpad=0.4, labelspacing=0.2,
    )
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.12, top=0.70, wspace=0.28)
    small_text = [
        (text.get_text(), text.get_fontsize())
        for text in fig.findobj(match=Text)
        if text.get_text().strip() and text.get_fontsize() < 8.0
    ]
    if small_text:
        raise ValueError(f"main-arrhenius figure contains text below 8 pt: {small_text}")
    return save_figure(fig, output / "main-arrhenius", "main-arrhenius", crop=True)


def draw_main_evo(data: Path, output: Path, temperature: int) -> list[str]:
    """Draw chemical evolution and chemistry-to-local-support timing."""
    materials = MAIN_MATERIALS
    species = read_table(
        data,
        "species_time_main_evo_1666K.csv",
        (
            "material", "temperature_K", "time_ps", "operation_label",
            "mean_percent", "sem_percent",
        ),
    )
    species = species[species["temperature_K"] == temperature].copy()
    timing = prepare_support_lag_ecdf(data)
    timing = timing[timing["temperature_K"] == temperature].copy()
    poly = prepare_main_evo_bx6_inset(data)
    if timing.empty:
        raise ValueError("main-evo requires chemistry_support_lag_ecdf_500fs.csv")

    fig = plt.figure(figsize=(7.2, 5.0))
    grid = fig.add_gridspec(
        4, 3, height_ratios=[0.24, 0.75, 0.5625, 0.5625],
        left=0.11, right=0.925, bottom=0.09, top=0.98,
        hspace=0.60, wspace=0.17,
    )
    species_legend_axis = fig.add_subplot(grid[0, :])
    species_legend_axis.axis("off")
    species_axes: list[plt.Axes] = []
    cshm_axes: list[plt.Axes] = []
    timing_axes: list[plt.Axes] = []
    species_order = list(SPECIES_COLORS)
    # A family enters the plot and legend only if at least one material has a
    # nonzero persistent first-exit count (e.g. PAP-H2 C2 C-C opening is 0 at 1666 K).
    nonzero = species.groupby("operation_label")["mean_count"].max()
    present_labels = {str(label) for label, value in nonzero.items() if value > 0}
    species = species[species["operation_label"].astype(str).isin(present_labels)].copy()
    species_labels = [label for label in species_order if label in present_labels]
    shared_time_max = float(species["time_ps"].max()) if not species.empty else 100.0

    for column, material in enumerate(materials):
        axis = fig.add_subplot(
            grid[1, column],
            sharey=species_axes[0] if species_axes else None,
        )
        axis.set_zorder(3)
        species_axes.append(axis)
        subset = species[species["material"] == material]
        for label, raw_group in subset.groupby("operation_label", sort=False):
            group = raw_group.sort_values("time_ps")
            if group["time_ps"].duplicated().any():
                raise ValueError(f"duplicate species_time rows for {material}/{label}")
            color = SPECIES_COLORS.get(str(label), "#777777")
            axis.plot(group["time_ps"], group["mean_percent"], color=color, lw=1.0)
            sem = group["sem_percent"].fillna(0.0)
            axis.fill_between(
                group["time_ps"], group["mean_percent"] - sem,
                group["mean_percent"] + sem, color=color, alpha=0.10,
                zorder=1,
            )
        axis.set_xscale("log")
        axis.set_xlim(1.0e-1, shared_time_max)
        axis.set_yscale("symlog", linthresh=0.05, linscale=0.5, base=10)
        axis.set_ylim(0.0, 4.0e2)
        axis.set_yticks([0.0, 0.1, 1.0, 10.0, 100.0])
        axis.set_yticklabels(["0", "0.1", "1", "10", "100"])
        axis.text(
            0.05, 0.95, material, transform=axis.transAxes,
            ha="left", va="top",
        )
        axis.set_xlabel(r"$t$ (ps)", labelpad=1.0)
        axis.tick_params(axis="x", pad=8)
        if column == 0:
            axis.set_ylabel("initial A-site population (%)")
            label_panel(axis, "a", x=0.02, y=1.02, ha="left")
        else:
            axis.tick_params(labelleft=False)

        cshm_axis = fig.add_subplot(
            grid[2, column],
            sharex=axis,
            sharey=cshm_axes[0] if cshm_axes else None,
        )
        cshm_axis.set_zorder(2)
        cshm_axis.patch.set_visible(False)
        cshm_axes.append(cshm_axis)
        cshm = poly[poly["material"] == material].sort_values("time_ps")
        structural_color = POLYHEDRON_COLORS["B-X6"]
        cshm_axis.plot(
            cshm["time_ps"], cshm["bx6_cshm_median_mean"],
            color=structural_color, lw=1.0,
        )
        cshm_sem = cshm["bx6_cshm_median_sem"].fillna(0.0)
        cshm_axis.fill_between(
            cshm["time_ps"].to_numpy(float),
            (cshm["bx6_cshm_median_mean"] - cshm_sem).to_numpy(float),
            (cshm["bx6_cshm_median_mean"] + cshm_sem).to_numpy(float),
            color=structural_color, alpha=0.10, zorder=1,
        )
        cshm_axis.set_xscale("log")
        cshm_axis.set_xlim(1.0e-1, shared_time_max)
        cshm_axis.set_ylim(0.0, 7.0)
        cshm_axis.set_yticks([0.0, 2.0, 4.0, 6.0])
        cshm_axis.set_xlabel(r"$t$ (ps)", labelpad=1.0)
        cshm_axis.tick_params(axis="x", pad=8)
        cshm_axis.tick_params(axis="y", pad=1.5)
        count_axis = cshm_axis.twinx()
        count_axis.set_zorder(2.5)
        count_axis.patch.set_visible(False)
        count_axis.plot(
            cshm["time_ps"], cshm["bx6_count_mean"],
            color="#555555", lw=0.75, ls=":",
        )
        count_axis.set_ylim(0.0, 224.0)
        count_axis.set_yticks([96, 192])
        count_axis.tick_params(axis="y", colors="#555555")
        if column == len(materials) - 1:
            count_axis.spines["right"].set_visible(True)
            count_axis.spines["right"].set_color("#555555")
            count_axis.set_ylabel(r"BX$_6$ count", color="#555555")
        else:
            count_axis.tick_params(axis="y", right=False, labelright=False)
            count_axis.spines["right"].set_visible(False)
        cshm_axis.text(
            0.05, 0.95, material, transform=cshm_axis.transAxes,
            ha="left", va="top",
        )
        if column == 0:
            cshm_axis.set_ylabel(r"BX$_6$ excess CShM", labelpad=4.0)
            label_panel(cshm_axis, "b", x=0.02, y=1.02, ha="left")
        else:
            cshm_axis.tick_params(labelleft=False)

    species_legend_axis.legend(
        [Line2D([], [], color=SPECIES_COLORS[label], lw=1.4) for label in species_labels],
        [SPECIES_DISPLAY_LABELS[label] for label in species_labels],
        frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.18),
        ncol=6, handlelength=1.4,
        columnspacing=1.0, handletextpad=0.4, labelspacing=0.3,
    )

    for column, material in enumerate(materials):
        axis = fig.add_subplot(
            grid[3, column],
            sharey=timing_axes[0] if timing_axes else None,
        )
        axis.set_zorder(1)
        timing_axes.append(axis)
        group = timing[timing["material"] == material].sort_values("lag_ps")
        color = "#4C78A8"
        axis.step(
            group["lag_ps"], group["cumulative_fraction_mean"],
            where="post", color=color, lw=1.6,
        )
        axis.set_xlim(-15.0, 25.0)
        axis.set_ylim(0.0, 1.08)
        chemistry_first = float(group["chemistry_first_fraction_mean"].iloc[0])
        cumulative_at_zero = float(
            group.loc[np.isclose(group["lag_ps"], 0.0), "cumulative_fraction_mean"].iloc[0]
        )
        cap_half_width = 0.8
        axis.vlines(0.0, cumulative_at_zero, 1.0, color="#333333", lw=1.0, zorder=3)
        axis.hlines(
            [cumulative_at_zero, 1.0], -cap_half_width, cap_half_width,
            color="#333333", lw=1.0, zorder=3,
        )
        axis.text(
            -1.4, 0.5 * (cumulative_at_zero + 1.0), f"{chemistry_first:.1%}",
            transform=axis.transData, ha="right", va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
            zorder=4,
        )
        axis.text(
            0.95, 0.05, material, transform=axis.transAxes,
            ha="right", va="bottom",
        )
        axis.set_xlabel(r"$t_{\mathrm{support}}-t_{\mathrm{chem}}$ (ps)")
        if column == 0:
            axis.set_ylabel("cumulative fraction")
            label_panel(axis, "c", x=0.02, y=1.02, ha="left")
        else:
            axis.tick_params(labelleft=False)

    small_text = [
        (text.get_text(), text.get_fontsize())
        for text in fig.findobj(match=Text)
        if text.get_text().strip() and text.get_fontsize() < 8.0
    ]
    if small_text:
        raise ValueError(f"main-evo figure contains text below 8 pt: {small_text}")
    return save_figure(fig, output / "main-evo", "main-evo", crop=True)



def _split_reaction_side(side: str) -> list[str]:
    pieces = []
    start = depth = 0
    for index, character in enumerate(side):
        if character == "[":
            depth += 1
        elif character == "]":
            depth -= 1
        elif character == "+" and depth == 0:
            pieces.append(side[start:index])
            start = index + 1
    pieces.append(side[start:])
    return [piece for piece in pieces if piece]


def _human_entity_name(smiles: str) -> str:
    known = {"[O][Cl]([O])([O])[O]": "ClO4"}
    if smiles in known:
        return known[smiles]
    if from_line_notation is not None and name_entity is not None:
        try:
            name = str(name_entity(from_line_notation(smiles)).name)
            return name.removeprefix("molecular entity ")
        except Exception:
            pass
    return smiles


def _human_reaction_label(reaction: str) -> str:
    left, right = reaction.split("->", 1)
    reactants = " + ".join(_human_entity_name(item) for item in _split_reaction_side(left))
    products = " + ".join(_human_entity_name(item) for item in _split_reaction_side(right))
    return f"{reactants} -> {products}"


def _asite_arrhenius_frame(data: Path) -> pd.DataFrame:
    """Read analysis-aggregated proton-transfer and C-N-opening channels."""
    required = (
        "material", "channel_id", "display_label", "reaction_class",
        "temperature_K", "x_1000_over_T_K", "mean_rate", "rate_unit",
        "log_rate", "log_rate_sem",
        "fit_log_rate", "fit_ea_kJ_mol", "fit_ea_se_kJ_mol", "fit_r2",
        "fit_intercept", "fit_ln_A_se", "reaction_count",
        "reaction_occurrence_total", "valid_temperature_count",
    )
    return read_table(data, "canonical_asite_arrhenius.csv", required)


def _persistent_channel_frame(data: Path) -> pd.DataFrame:
    """Read persistent first-exit channel fits in the canonical schema."""
    required = (
        "material", "channel_id", "display_label", "reaction_class",
        "temperature_K", "x_1000_over_T_K", "mean_rate", "rate_unit",
        "fit_ea_kJ_mol", "fit_ea_se_kJ_mol", "fit_r2",
        "fit_intercept", "fit_ln_A_se", "reaction_count",
        "reaction_occurrence_total", "valid_temperature_count",
    )
    return read_table(data, "persistent_channel_arrhenius.csv", required)


def _draw_asite_arrhenius_axis(
    axis: plt.Axes, frame: pd.DataFrame, material: str, ea_factor: float,
    use_secondary: bool = True,
) -> list[dict[str, Any]]:
    """Draw one canonical channel per curve and return compact table rows."""
    subset = frame[frame["material"] == material]
    fits = subset.drop_duplicates("channel_id").sort_values(
        "reaction_occurrence_total", ascending=False
    )
    rows: list[dict[str, Any]] = []
    secondary = axis.twinx() if use_secondary else None
    used_primary = False
    used_secondary = False
    for record in fits.itertuples():
        group = subset[subset["channel_id"] == record.channel_id].sort_values(
            "x_1000_over_T_K"
        )
        color = ASITE_CHANNEL_COLORS.get(str(record.channel_id), "#777777")
        target_axis = secondary if use_secondary and str(record.rate_unit) == "s^-1" else axis
        used_secondary = used_secondary or (secondary is not None and target_axis is secondary)
        used_primary = used_primary or target_axis is axis
        target_axis.errorbar(
            group["x_1000_over_T_K"], group["log_rate"],
            yerr=group["log_rate_sem"], fmt="o", ms=2.7, lw=0.7,
            capsize=1.8, color=color, zorder=4,
        )
        target_axis.plot(
            group["x_1000_over_T_K"], group["fit_log_rate"],
            color=color, lw=1.0, ls="--", zorder=3,
        )
        rows.append({
            "material": material,
            "channel": ASITE_CHANNEL_DISPLAY.get(str(record.channel_id), str(record.display_label)),
            "rate_unit": str(record.rate_unit),
            "ea": float(record.fit_ea_kJ_mol) * ea_factor,
            "ea_se": float(record.fit_ea_se_kJ_mol) * ea_factor,
            "ln_a": float(record.fit_intercept),
            "ln_a_se": float(record.fit_ln_A_se),
            "r2": float(record.fit_r2),
            "color": color,
        })
    axis.set_title(material, fontsize=8, weight="bold", color="black")
    axis.set_xlabel(r"1000 / $T$ (K$^{-1}$)")
    if secondary is None:
        pass
    elif not used_secondary:
        secondary.set_visible(False)
    elif material == MAIN_MATERIALS[-1]:
        secondary.set_ylabel(r"ln $k$ (s$^{-1}$)", fontsize=8)
    else:
        secondary.tick_params(axis="y", right=False, labelright=False)
        secondary.spines["right"].set_visible(False)
    return rows


def _format_rate_unit(rate_unit: str) -> str:
    """Return a compact mathtext rate unit for figure tables."""
    if rate_unit == "s^-1":
        return r"$\mathrm{s^{-1}}$"
    if rate_unit == "cm^3 mol^-1 s^-1":
        return r"$\mathrm{cm^3\,mol^{-1}\,s^{-1}}$"
    return rate_unit


def _add_arrhenius_table(
    axis: plt.Axes, rows: list[dict[str, Any]], include_material: bool = True
) -> None:
    """Add a non-overlapping 8 pt parameter table for canonical curves."""
    axis.axis("off")
    cell_rows = []
    previous_material = None
    for row in rows:
        material = row["material"] if include_material and row["material"] != previous_material else ""
        previous_material = row["material"]
        cell_rows.append([
            material, "", row["channel"],
            _format_rate_unit(row["rate_unit"]),
            f"{row['ea']:.1f} ± {row['ea_se']:.1f}",
            f"{row['ln_a']:.2f} ± {row['ln_a_se']:.2f}",
            f"{row['r2']:.2f}",
        ])
    if not cell_rows:
        return
    table = axis.table(
        cellText=cell_rows,
        colLabels=[
            "Material", "", "Channel", "Rate unit",
            r"$E_\mathrm{a}$ (kJ mol$^{-1}$)", r"$\ln A$", r"$R^2$",
        ],
        cellLoc="left", colLoc="left", loc="center",
        colWidths=[0.10, 0.022, 0.21, 0.19, 0.19, 0.18, 0.07],
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor("#B8B8B8" if row_index == 0 else "#D8D8D8")
        cell.set_linewidth(0.8 if row_index == 0 else 0.4)
        cell.PAD = 0.12 if row_index == 0 else 0.05
        if row_index == 0:
            cell.get_text().set_weight("bold")
            cell.set_height(cell.get_height() * 1.30)
    for row_index, row in enumerate(rows, start=1):
        table[(row_index, 1)].set_facecolor(row["color"])


PERSISTENT_SI_CHANNEL_DISPLAY = {
    "PX-NH": "N–H loss",
    "PX-CH": "C–H loss",
    "PX-C2a": r"C2-$\alpha$ C–H loss",
    "PX-C3a": r"C3-$\alpha$ C–H loss",
    "PX-C3b": r"C3-$\beta$ C–H loss",
    "PX-CN": "C–N opening",
    "PX-CN2": "C2–N opening",
    "PX-CN3": "C3–N opening",
}
# Figure S14 shows the same channels as Fig. 4: the PAP-H2 C-H and C-N
# families are resolved by site, so the PAP-H2 family aggregates are omitted.
PERSISTENT_SI_CHANNELS = {
    "DAP-2": (("PX-NH", "PX-CH"), ("PX-CN",)),
    "PAP-2": (("PX-NH", "PX-CH"), ("PX-CN",)),
    "PAP-H2": (("PX-NH", "PX-C2a", "PX-C3a", "PX-C3b"), ("PX-CN2", "PX-CN3")),
}


def _draw_persistent_arrhenius_axis(
    axis: plt.Axes, frame: pd.DataFrame, material: str, channel_ids: tuple[str, ...],
    ea_factor: float,
) -> list[dict[str, Any]]:
    """Draw persistent first-exit Arrhenius points and fits for one panel."""
    rows: list[dict[str, Any]] = []
    for channel_id in channel_ids:
        group = frame[
            (frame["material"] == material) & (frame["channel_id"].astype(str) == channel_id)
        ].sort_values("x_1000_over_T_K")
        if group.empty:
            continue
        record = group.iloc[0]
        color = ASITE_CHANNEL_COLORS[PERSISTENT_CHANNEL_COLOR_IDS[channel_id]]
        axis.errorbar(
            group["x_1000_over_T_K"], group["log_rate"],
            yerr=group["log_rate_sem"], fmt="o", ms=2.7, lw=0.7,
            capsize=1.8, color=color, zorder=4,
        )
        axis.plot(
            group["x_1000_over_T_K"], group["fit_log_rate"],
            color=color, lw=1.0, ls="--", zorder=3,
        )
        rows.append({
            "material": material,
            "channel": PERSISTENT_SI_CHANNEL_DISPLAY[channel_id],
            "rate_unit": str(record["rate_unit"]),
            "ea": float(record["fit_ea_kJ_mol"]) * ea_factor,
            "ea_se": float(record["fit_ea_se_kJ_mol"]) * ea_factor,
            "ln_a": float(record["fit_intercept"]),
            "ln_a_se": float(record["fit_ln_A_se"]),
            "r2": float(record["fit_r2"]),
            "color": color,
        })
    axis.set_title(material, fontsize=8, weight="bold", color="black")
    axis.set_xlabel(r"1000 / $T$ (K$^{-1}$)")
    return rows


def _add_persistent_arrhenius_table(axis: plt.Axes, rows: list[dict[str, Any]]) -> None:
    """Add the 8 pt parameter table; all persistent first-exit rates are in s^-1."""
    axis.axis("off")
    cell_rows = []
    previous_material = None
    for row in rows:
        material = row["material"] if row["material"] != previous_material else ""
        previous_material = row["material"]
        cell_rows.append([
            material, "", row["channel"],
            f"{row['ea']:.1f} ± {row['ea_se']:.1f}",
            f"{row['ln_a']:.2f} ± {row['ln_a_se']:.2f}",
            f"{row['r2']:.2f}",
        ])
    if not cell_rows:
        return
    table = axis.table(
        cellText=cell_rows,
        colLabels=[
            "Material", "", "Channel",
            r"$E_\mathrm{a}$ (kJ mol$^{-1}$)", r"$\ln A$ ($A$ in s$^{-1}$)", r"$R^2$",
        ],
        cellLoc="left", colLoc="left", loc="center",
        colWidths=[0.12, 0.022, 0.27, 0.23, 0.23, 0.08],
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor("#B8B8B8" if row_index == 0 else "#D8D8D8")
        cell.set_linewidth(0.8 if row_index == 0 else 0.4)
        cell.PAD = 0.12 if row_index == 0 else 0.05
        if row_index == 0:
            cell.get_text().set_weight("bold")
            cell.set_height(cell.get_height() * 1.30)
    # The swatch column has no header text; open its header cell to the
    # Material and Channel headers so no empty box is drawn above the swatches.
    table[(0, 0)].visible_edges = "BTL"
    table[(0, 1)].visible_edges = "BT"
    table[(0, 2)].visible_edges = "BTR"
    for row_index, row in enumerate(rows, start=1):
        table[(row_index, 1)].set_facecolor(row["color"])


def draw_asite_arrhenius(data: Path, output: Path, ea_unit: str = "kJ/mol") -> list[str]:
    """Draw Figure S14: 500 fs persistent first-exit Arrhenius fits per channel.

    Uses the same persistent first-exit rates as Fig. 4 (analysis item
    channel_rates, plots/persistent_channel_arrhenius.csv).  The top row shows
    the H-loss channels and the bottom row the C-N-opening channels; every rate
    is first order in s^-1 and every C-H channel stays in the green family.
    """
    frame = _persistent_channel_frame(data)
    frame = frame[frame["material"].isin(MAIN_MATERIALS)].copy()

    ea_factor = 1.0 if ea_unit == "kJ/mol" else 1.0 / 4.184
    materials = MAIN_MATERIALS
    # Leave enough physical height for every 10 pt table entry and heading.
    fig = plt.figure(figsize=(7.2, 7.0))
    outer = fig.add_gridspec(
        3, 3, height_ratios=[1.05, 1.05, 2.5], hspace=0.46, wspace=0.30,
        left=0.08, right=0.98, bottom=0.07, top=0.95,
    )
    panel_labels = iter(["a", "b", "c"])
    table_rows: list[dict[str, Any]] = []
    first_h_axis = None
    first_cn_axis = None
    for panel_index, material in enumerate(materials):
        h_axis = fig.add_subplot(
            outer[0, panel_index], sharey=first_h_axis if first_h_axis is not None else None
        )
        cn_axis = fig.add_subplot(
            outer[1, panel_index], sharex=h_axis,
            sharey=first_cn_axis if first_cn_axis is not None else None,
        )
        if first_h_axis is None:
            first_h_axis = h_axis
            first_cn_axis = cn_axis
        label_panel(h_axis, next(panel_labels))
        h_ids, cn_ids = PERSISTENT_SI_CHANNELS[material]
        h_rows = _draw_persistent_arrhenius_axis(h_axis, frame, material, h_ids, ea_factor)
        cn_rows = _draw_persistent_arrhenius_axis(cn_axis, frame, material, cn_ids, ea_factor)
        table_rows.extend(h_rows + cn_rows)
        h_axis.set_xlabel("")
        h_axis.tick_params(labelbottom=False)
        cn_axis.set_title("")
        if panel_index == 0:
            h_axis.set_ylabel(r"ln $k$ (s$^{-1}$)")
            cn_axis.set_ylabel(r"ln $k$ (s$^{-1}$)")
        else:
            h_axis.tick_params(labelleft=False)
            cn_axis.tick_params(labelleft=False)
        for plot_axis in (h_axis, cn_axis):
            plot_axis.spines["right"].set_visible(False)
            plot_axis.tick_params(axis="y", right=False, labelright=False)
    table_axis = fig.add_subplot(outer[2, :])
    _add_persistent_arrhenius_table(table_axis, table_rows)
    return save_figure(fig, output / "si_arrhenius", "si_arrhenius", crop=True)


def draw_si_paph4(
    data: Path, output: Path, temperature: int, mat_vis: str,
    ea_unit: str = "kJ/mol",
) -> list[str]:
    """Draw PAP-H4 SI: Arrhenius, species, distortion, and shell population."""
    material = "PAP-H4"
    species = read_table(data, "species_time.csv", (
        "material", "temperature_K", "time_ps", "mean_percent", "sem_percent"
    ))
    poly = prepare_polyhedra(data, temperature)
    arrhenius = _asite_arrhenius_frame(data)
    species_palette = SPECIES_COLORS

    fig = plt.figure(figsize=(7.2, 8.4))
    grid = fig.add_gridspec(5, 1, height_ratios=[1.15, 0.72, 1.0, 1.0, 1.0],
                            left=0.10, right=0.98, bottom=0.10, top=0.90,
                            hspace=0.60)

    # --- (a) Arrhenius ---
    ax_arr = fig.add_subplot(grid[0])
    label_panel(ax_arr, "a")
    arr_subset = arrhenius[arrhenius["material"] == material]
    ea_factor = 1.0 if ea_unit == "kJ/mol" else 1.0 / 4.184
    arr_rows = _draw_asite_arrhenius_axis(ax_arr, arrhenius, material, ea_factor)
    ax_arr.set(xlabel=r"1000 / $T$ (K$^{-1}$)",
               ylabel=r"ln $k$ (cm$^3$ mol$^{-1}$ s$^{-1}$)",
               title=f"{material} — apparent Arrhenius channels")
    arr_table = fig.add_subplot(grid[1])
    _add_arrhenius_table(arr_table, arr_rows, include_material=False)

    # --- (b) species ---
    ax_sp = fig.add_subplot(grid[2])
    label_panel(ax_sp, "b")
    subset = species[(species["material"] == material) & (species["temperature_K"] == temperature)]
    shared_time_max = float(subset["time_ps"].max()) if not subset.empty else 100.0
    if not subset.empty and "operation_label" in subset.columns:
        for label, raw_group in subset.groupby("operation_label", sort=False):
            group = raw_group.sort_values("time_ps").groupby("time_ps", as_index=False).mean(numeric_only=True)
            color = species_palette.get(str(label), "#777777")
            ax_sp.plot(group["time_ps"], group["mean_percent"], lw=1.0, label=str(label), color=color)
            sem = group["sem_percent"].fillna(0.0)
            ax_sp.fill_between(group["time_ps"], group["mean_percent"] - sem, group["mean_percent"] + sem, color=color, alpha=0.10)
    ax_sp.set(xlabel=r"$t$ (ps)", ylabel="initial A-site population (%)",
              title=f"{material} — initial A-site products at {temperature} K", xlim=(0, shared_time_max))
    ax_sp.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")

    # --- (c) distortion ---
    ax_d = fig.add_subplot(grid[3])
    label_panel(ax_d, "c")
    psub = poly[poly["material"] == material].sort_values("time_ps").groupby("time_ps", as_index=False).mean(numeric_only=True)
    for metric, marker, label_text in [("ax12_population_distortion", "o", "A–X12"), ("bx6_population_distortion", "s", "B–X6")]:
        mean_col = f"{metric}_mean" if f"{metric}_mean" in psub else metric
        if mean_col not in psub:
            continue
        color = POLYHEDRON_COLORS["A-X12" if "ax12" in metric else "B-X6"]
        ax_d.plot(psub["time_ps"], psub[mean_col], marker=marker, ms=2.5, lw=0.8, color=color, label=label_text)
    ax_d.set(xlabel=r"$t$ (ps)", ylabel="population-weighted\nradial distortion",
             title=f"{material} — polyhedral distortion", xlim=(0, shared_time_max))
    ax_d.legend(frameon=False, fontsize=8)

    # --- (d) shell fraction ---
    ax_e = fig.add_subplot(grid[4])
    label_panel(ax_e, "d")
    for metric, marker, label_text in [("ax12_population_fraction", "o", "A–X12"), ("bx6_population_fraction", "s", "B–X6")]:
        mean_col = f"{metric}_mean" if f"{metric}_mean" in psub else metric
        if mean_col not in psub:
            continue
        color = POLYHEDRON_COLORS["A-X12" if "ax12" in metric else "B-X6"]
        ax_e.plot(psub["time_ps"], psub[mean_col], marker=marker, ms=2.5, lw=0.8, color=color, label=label_text)
    collapse = psub.loc[psub["eligible_fraction_mean"] < 0.1, "time_ps"] if not psub.empty and "eligible_fraction_mean" in psub else pd.Series(dtype=float)
    if not collapse.empty:
        ct = float(collapse.iloc[0])
        ax_e.axvspan(ct, shared_time_max, color="#999999", alpha=0.055, zorder=0)
        ax_e.axvline(ct, color="#555555", ls=":", lw=0.8, zorder=4)
        ax_e.text(ct + 1.0, 0.96, f"loss ≈ {ct:g} ps", transform=ax_e.get_xaxis_transform(),
              va="top", ha="left", fontsize=8, color="black",
                  bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.4})
    ax_e.set(xlabel=r"$t$ (ps)", ylabel="complete-shell fraction",
             title=f"{material} — shell population", xlim=(0, shared_time_max))
    ax_e.legend(frameon=False, fontsize=8)

    fig.suptitle(r"PAP-H4 (NH$_4^+$ B-site control): heating at " + f"{temperature} K",
                 fontsize=9, weight="bold")
    return save_figure(fig, output / "si_paph4", "si_paph4")


def merge_source_residence_manifest(previous: dict, current: dict) -> dict:
    """Update a selected Sankey without discarding other product receipts/metadata."""
    if Path(previous["data_dir"]).resolve() != Path(current["data_dir"]).resolve():
        raise ValueError("cannot merge manifests for different input datasets")
    merged = dict(previous)
    for key in ("plotter", "plotter_sha256", "source_residence_selection"):
        merged[key] = current[key]
    for key in ("files", "input_files"):
        records = {row["path"]: row for row in previous.get(key, [])}
        records.update({row["path"]: row for row in current[key]})
        merged[key] = [records[path] for path in sorted(records)]
    merged["products"] = sorted(set(previous.get("products", [])) | set(current["products"]))
    return merged


def main() -> None:
    args = args_parser().parse_args()
    products = set(parse_items(args.items, PRODUCTS))
    if "si_revision_controls" in products:
        if products != {"si_revision_controls"}:
            raise ValueError("si_revision_controls must run alone")
        from _lib.revision_control_plots import render
        render(Path(args.data_dir).expanduser().resolve(), Path(args.output_dir).expanduser().resolve(), Path(__file__))
        return
    if "all" in products:
        products = PRODUCTS - {"all", "isotope-comparison", "si_revision_controls"}
    data = Path(args.data_dir).expanduser().resolve()
    output = Path(args.output_dir).expanduser().resolve()
    if not (data / "plots").is_dir():
        raise FileNotFoundError(f"plot-ready directory not found: {data / 'plots'}")
    if "isotope-comparison" in products:
        if not (data / "analysis_manifest.json").is_file():
            raise FileNotFoundError("isotope comparison requires its analysis manifest")
        if (output / "isotope-comparison").exists() or (output / "figure_manifest.json").exists():
            raise FileExistsError("existing isotope figure or manifest; use a fresh output directory")
    style()
    temperatures = parse_temperatures(args.temperatures) if "si_temperature_sensitivity" in products else []
    rendered: list[str] = []
    mattervis_records: list[dict] = []
    if "main" in products:
        main_paths, mattervis_records = draw_main(
            data, output, args.temperature, args.mat_vis
        )
        rendered += main_paths
    if "main-arrhenius" in products:
        rendered += draw_main_arrhenius(data, output)
    if "main-evo" in products:
        rendered += draw_main_evo(data, output, args.temperature)
    if "si_arrhenius" in products:
        rendered += draw_asite_arrhenius(data, output, args.ea_unit)
    if "si_paph4" in products:
        rendered += draw_si_paph4(
            data, output, args.temperature, args.mat_vis, args.ea_unit
        )
    if "si_temperature_sensitivity" in products:
        rendered += draw_si_temperature_sensitivity(data, output, temperatures)
    if "source_residence" in products:
        source_paths, _ = render_source_residence(data / "plots", output / "source_residence",
                                                 selection_manifest=args.source_residence_selection)
        rendered += source_paths
    if "isotope-comparison" in products:
        rendered += draw_isotope_comparison(data, output)
    product_stems = {
        "main": "main", "main-arrhenius": "main-arrhenius", "main-evo": "main-evo",
        "si_arrhenius": "si_arrhenius", "si_paph4": "si_paph4",
        "si_temperature_sensitivity": "si_temperature_sensitivity",
        "source_residence": "source_residence",
        "isotope-comparison": "isotope-comparison",
    }
    product_inputs = {
        "main": {
            "bx6_geometry.csv", "canonical_asite_arrhenius.csv", "species_time.csv",
        },
        "main-arrhenius": {"persistent_channel_arrhenius.csv"},
        "main-evo": {
            "bx6_geometry_main_evo_1666K.csv", "chemistry_support_lag_ecdf_500fs.csv",
            "species_time_main_evo_1666K.csv",
        },
        "si_arrhenius": {"persistent_channel_arrhenius.csv"},
        "si_paph4": {
            "arrhenius.csv", "asite_arrhenius.csv", "polyhedra.csv", "species_time.csv",
        },
        "si_temperature_sensitivity": {
            "bx6_kcl6_temperature_sensitivity.csv", "species_time.csv",
        },
        "source_residence": {
            "source_residence_atom_stages.csv.gz", "source_residence_display_manifest.json",
            "source_residence_display_nodes.csv", "source_residence_display_links.csv",
            "source_residence_species_catalog.csv", "source_residence_branches_by_seed.csv",
            "source_residence_terminal_products_by_seed.csv", "source_residence_display_species_key.csv",
            "source_residence_opening_graph_audit.csv",
            "source_residence_display_gating_audit.csv",
        },
        "isotope-comparison": {"isotope_arrhenius_rates.csv", "isotope_kie_by_temperature.csv"},
    }
    available_products: set[str] = set(products)
    all_rendered = [
        output / product / f"{product_stems[product]}.{suffix}"
        for product in sorted(available_products)
        for suffix in ("png", "pdf", "svg")
    ]
    input_names = set().union(*(product_inputs[product] for product in available_products))
    manifest = {
        "schema_version": 1,
        "data_dir": str(data),
        "analysis_manifest": (
            file_record(data / "analysis_manifest.json", root=repository_root())
            if products == {"isotope-comparison"} and (data / "analysis_manifest.json").is_file()
            else file_record(data / "main_evo_analysis_manifest.json", root=repository_root())
            if products == {"main-evo"} and (data / "main_evo_analysis_manifest.json").is_file()
            else file_record(data / "source_residence_opening_recovery_manifest.json", root=repository_root())
            if products == {"source_residence"} and (data / "source_residence_opening_recovery_manifest.json").is_file()
            else None
        ),
        "input_files": [
            file_record(data / "plots" / name, root=repository_root())
            for name in sorted(input_names)
            if (data / "plots" / name).is_file()
        ],
        "products": sorted(available_products),
        "temperature_K": args.temperature,
        "temperatures_K": temperatures,
        "mattervis": mattervis_records,
        "files": [file_record(path, root=repository_root()) for path in all_rendered],
        "plotter": str(Path(__file__).resolve()),
        "plotter_sha256": sha256_file(Path(__file__).resolve()),
        "claim_boundary": (
            "Observed high-temperature classical persistent first-exit rates; not an experimental KIE or elementary barrier."
            if "isotope-comparison" in products else None
        ),
        "isotope_parameters": (
            {"width_in": 6.75, "height_in": 2.65, "png_dpi": 600,
             "rate_error_bars": "seed SEM in log-rate approximation",
             "ratio_intervals": "2.5–97.5 percentile independent seed-cluster bootstrap",
             "model": json.loads((data / "analysis_manifest.json").read_text(encoding="utf-8"))["model"],
             "variant": json.loads((data / "analysis_manifest.json").read_text(encoding="utf-8"))["variant"]}
            if "isotope-comparison" in products else None
        ),
        "isotope_raw_panel_sources": (
            [file_record(output / "isotope-comparison" / "_qa" / f"source-panel-{panel}.png", root=repository_root())
             for panel in ("a", "b")]
            if "isotope-comparison" in products else None
        ),
          **({"source_residence_selection": file_record(args.source_residence_selection, root=repository_root())}
              if "source_residence" in products and args.source_residence_selection is not None else {}),
    }
    manifest_path = output / "figure_manifest.json"
    if products == {"source_residence"} and args.source_residence_selection is not None and manifest_path.is_file():
        manifest = merge_source_residence_manifest(json.loads(manifest_path.read_text()), manifest)
    atomic_write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
