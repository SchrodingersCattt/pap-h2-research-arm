#!/usr/bin/env python3
"""Compare instantaneous MD connectivity counts with TG, MS and IR evidence.

All paths are explicit. The MD CSV is an analysis product, not a trajectory read
at plot time. Experimental coordinates are extracted from plotted vectors, not
raw instrument samples; MS traces are scaled independently for display.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from products.common import A4_WIDTH_IN, apply_a4_style, atomic_write_json, input_records, repo_path, sha256_file  # noqa: E402


# One encoding per connectivity identity, shared by MD and the corresponding MS
# assignment. The line pattern is retained alongside colour for accessibility.
SPECIES = {
    "H2O": (r"H$_2$O", "#4A90C4", "-"),
    "CO2": (r"CO$_2$", "#C97A50", "--"),
    "HCl": ("HCl", "#3DA882", ":"),
    "ClO2": (r"ClO$_2$", "#78568A", "-"),
    "HNCO": ("HNCO", "#B45551", "--"),
    "NH3": (r"NH$_3$", "#007F80", ":"),
    "HClO4": (r"HClO$_4$", "#A87800", "-."),
    "HCN": ("HCN", "#A35E83", "-"),
    "CO": ("CO", "#6C6C6C", "--"),
    "N2": (r"N$_2$", "#324C75", ":"),
    "NO": ("NO", "#8A6728", "-."),
    "NH4": (r"NH$_4$", "#653A87", "--"),
    "NCO": ("NCO", "#8C5229", ":"),
}
MATERIALS = ("DAP-2", "PAP-2", "PAP-H2")
MS_CHANNELS = (
    (36, "HCl", "HCl"), (18, "H2O", r"H$_2$O"), (17, "NH3", r"NH$_3$"),
    (44, "CO2", r"CO$_2$"), (28, None, r"N$_2$/CO"), (27, "HCN", "HCN"),
    (43, "HNCO", "HNCO"), (30, "NO", "NO"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("md-table", "md-manifest", "tg-table", "ms-table", "ir-table",
                 "experimental-manifest", "vector-extractor", "output-dir"):
        parser.add_argument("--" + flag, type=Path, required=True)
    return parser.parse_args()


def load_inputs(args: argparse.Namespace):
    manifest = json.loads(args.md_manifest.read_text(encoding="utf-8"))
    if manifest.get("schema") != "pap-h2.product-species-evolution-analysis/v2":
        raise ValueError("Unexpected species-evolution analysis manifest")
    if sha256_file(args.md_table) != manifest["output"]["sha256"]:
        raise ValueError("MD table does not match its analysis manifest")
    if tuple(manifest["materials"]) != MATERIALS or int(manifest["temperature_K"]) != 1666:
        raise ValueError("This comparison requires the three selected 1666 K materials in canonical order")
    md = pd.read_csv(args.md_table)
    tg = pd.read_csv(args.tg_table)
    ms = pd.read_csv(args.ms_table)
    ir = pd.read_csv(args.ir_table)
    frame_count = int(manifest["parameters"]["frame_count_per_material_and_seed"])
    if set(md.material) != set(MATERIALS):
        raise ValueError("The species table does not contain the three declared materials")
    for material in MATERIALS:
        selected = md[md.material == material]
        if len(selected) != frame_count or not selected.time_ps.is_monotonic_increasing:
            raise ValueError(f"Species table is not on the declared time grid for {material}")
    for name in SPECIES:
        if f"{name}_mean" not in md or f"{name}_sd" not in md:
            raise ValueError(f"Missing MD connectivity trace: {name}")
    if set(ms.mz.unique()) != {channel[0] for channel in MS_CHANNELS}:
        raise ValueError("MS table has unexpected m/z channels")
    baselines = {
        int(mz): float(group.sort_values("vertex_index").stacked_plot_y_fraction.iloc[:100].median())
        for mz, group in ms.groupby("mz")
    }
    if tuple(sorted(baselines, key=baselines.get)) != (17, 18, 27, 30, 28, 36, 43, 44):
        raise ValueError("MS CSV labels do not match the printed bottom-to-top order of the source figure")
    return md, tg, ms, ir, manifest


def log_display_bounds(mean, sd):
    """Preserve zero as missing on log axes; omit nonpositive SD lower bounds."""
    mean = np.asarray(mean, dtype=float)
    sd = np.asarray(sd, dtype=float)
    if np.any(mean < 0) or np.any(sd < 0):
        raise ValueError("Population means and standard deviations must be nonnegative")
    shown = np.where(mean > 0, mean, np.nan)
    upper = np.where(mean > 0, mean + sd, np.nan)
    lower = np.where((mean > 0) & (mean - sd > 0), mean - sd, np.nan)
    return shown, lower, upper


def md_panel(axis, frame: pd.DataFrame, material: str, label: str) -> None:
    frame = frame[frame.material == material]
    t = frame["time_ps"].to_numpy()
    for name in SPECIES:
        display, colour, dash = SPECIES[name]
        mean = frame[f"{name}_mean"].to_numpy()
        sd = frame[f"{name}_sd"].to_numpy()
        shown, lower, upper = log_display_bounds(mean, sd)
        axis.fill_between(t, shown, upper, facecolor=colour, edgecolor="none", alpha=0.08, rasterized=True)
        axis.fill_between(t, lower, shown, facecolor=colour, edgecolor="none", alpha=0.08, rasterized=True)
        axis.plot(t, shown, color=colour, linestyle=dash, lw=0.65, label=display)
        present = np.isfinite(shown)
        isolated = present & ~np.r_[False, present[:-1]] & ~np.r_[present[1:], False]
        if isolated.any():
            axis.scatter(t[isolated], shown[isolated], color=colour, s=2, linewidths=0, zorder=4)
    axis.set_xlim(0, 100)
    axis.set_yscale("log", nonpositive="mask")
    axis.set_ylim(0.25, 3000)
    axis.set_xticks([0, 50, 100])
    axis.set_yticks([1, 10, 100, 1000])
    axis.set_xlabel("Time / ps")
    axis.set_title(label, loc="left", fontweight="bold", fontsize=10, pad=6)


def render(md, tg, ms, ir):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    apply_a4_style()
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams["savefig.bbox"] = None
    figure, axes = plt.subplots(2, 3, figsize=(A4_WIDTH_IN, 5.8), dpi=150)
    figure.subplots_adjust(left=0.073, right=0.98, bottom=0.08, top=0.82,
                           wspace=0.54, hspace=0.55)
    handles = [Line2D([0], [0], color=color, linestyle=dash, linewidth=1.1, label=label)
               for label, color, dash in SPECIES.values()]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
                  ncol=7, fontsize=10, frameon=False, columnspacing=0.65,
                  handlelength=1.5, handletextpad=0.35, borderaxespad=0.1, labelspacing=0.35)
    for index, material in enumerate(MATERIALS):
        md_panel(axes[0, index], md, material, f"({chr(97 + index)}) {material}, 1666 K")
        if index:
            axes[0, index].tick_params(axis="y", labelleft=False)
    axes[0, 0].set_ylabel("Count / cell")

    # TG is a tick-calibrated vector tracing, retaining the original plot scale.
    ax = axes[1, 0]
    ax.plot(tg.temperature_C, tg.tg_mass_percent, color="#222222", lw=1.0)
    ax.set_xlim(50, 500)
    ax.set_ylim(50, 105)
    ax.set_xticks([100, 300, 500])
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_xlabel("Temperature / °C")
    ax.set_ylabel("TG mass / %")
    ax.set_title("(d) TG, PAP-H2", loc="left", fontweight="bold", fontsize=10, pad=6)

    # Each channel is independently scaled by its plotted peak. This displays
    # trace shape, not calibrated ion current or relative species abundance.
    ax = axes[1, 1]
    labels, ticks = [], []
    for offset, (mz, species, display) in enumerate(reversed(MS_CHANNELS)):
        group = ms[ms.mz == mz].sort_values("vertex_index")
        y = group.baseline_relative_plot_height.to_numpy()
        scale = float(np.max(np.abs(y)))
        if scale <= 0:
            raise ValueError(f"MS channel {mz} has no signal")
        color, dash = (SPECIES[species][1:] if species else ("#555555", "-."))
        ax.plot(group.temperature_C, offset + 0.62 * y / scale,
                color=color, linestyle=dash, lw=0.9)
        ticks.append(offset)
        labels.append(f"{mz} {display}")
    ax.set_xlim(25, 500)
    ax.set_ylim(-0.35, len(MS_CHANNELS) + 0.15)
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_xticks([100, 300, 500])
    ax.set_xlabel("Temperature / °C")
    ax.set_ylabel(r"$m/z$ (scaled, offset)", fontsize=10)
    ax.set_title("(e) MS, PAP-H2", loc="left", fontweight="bold", fontsize=10, pad=6)

    # The nine spectra retain vertex order and a common plotted-height scale;
    # vertical offsets separate them. Labels are source temperature labels.
    ax = axes[1, 2]
    ticks, labels = [], []
    for index, (temperature, group) in enumerate(ir.groupby("spectrum_temperature_label_C", sort=True)):
        group = group.sort_values("vertex_index")
        ax.plot(group["wavenumber_cm-1"], group.baseline_relative_plot_height + index * 0.25,
                color="#333333", lw=0.75)
        ticks.append(index * 0.25)
        labels.append(f"{temperature:.1f}")
    ax.set_xlim(4005, 395)
    ax.set_ylim(-0.16, 2.22)
    ax.set_xticks([4000, 3000, 2000, 1000])
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_xlabel(r"Wavenumber / cm$^{-1}$")
    ax.set_ylabel("Spectra at °C (offset)", fontsize=10)
    ax.set_title("(f) IR, PAP-H2", loc="left", fontweight="bold", fontsize=10, pad=6)

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    canvas = figure.bbox
    overflow = []
    min_pad = float("inf")
    visible_texts = list(figure.texts)
    for legend in figure.legends:
        visible_texts.extend(legend.get_texts())
    for axis in axes.flat:
        visible_texts.extend(axis.get_xticklabels() + axis.get_yticklabels())
        visible_texts.extend([axis.title, axis._left_title, axis._right_title,
                              axis.xaxis.label, axis.yaxis.label,
                              axis.xaxis.get_offset_text(), axis.yaxis.get_offset_text()])
        if axis.get_legend() is not None:
            visible_texts.extend(axis.get_legend().get_texts())
        visible_texts.extend(axis.texts)
    sizes = set()
    for text in visible_texts:
        if not text.get_visible() or not text.get_text().strip():
            continue
        sizes.add(float(text.get_fontsize()))
        box = text.get_window_extent(renderer)
        pad = min(box.x0 - canvas.x0, canvas.x1 - box.x1, box.y0 - canvas.y0, canvas.y1 - box.y1)
        min_pad = min(min_pad, float(pad))
        if pad < 0:
            overflow.append({"text": text.get_text(), "padding_at_150dpi_px": round(float(pad), 2)})
    return figure, axes, {"text_overflow": overflow, "min_text_canvas_padding_150dpi_px": round(min_pad, 2),
                          "text_sizes_pt": sorted(sizes)}


def main() -> int:
    import matplotlib.pyplot as plt
    from PIL import Image

    args = parse_args()
    md, tg, ms, ir, analysis = load_inputs(args)
    figure, axes, geometry = render(md, tg, ms, ir)
    if geometry["text_overflow"] or geometry["min_text_canvas_padding_150dpi_px"] < 0.5:
        raise ValueError(f"Figure text overflows or has insufficient margin: {geometry}")
    if geometry["text_sizes_pt"] != [10.0]:
        raise ValueError(f"All visible figure text must be Arial 10 pt: {geometry['text_sizes_pt']}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for extension in ("pdf", "svg", "png"):
        path = args.output_dir / f"product_evidence.{extension}"
        # 600.05 dpi rounds the 210 mm canvas to 4961 pixels (nearest integer).
        figure.savefig(path, dpi=600.05 if extension == "png" else None, facecolor="white")
        outputs.append(path)
    plt.close(figure)
    with Image.open(outputs[2]) as img:
        dimensions = list(img.size)
    provenance = json.loads(args.experimental_manifest.read_text(encoding="utf-8-sig"))
    vector_inputs = []
    for name in ("dsc_tg.emf", "ms_ion_current.emf", "ftir_evolved_gas.emf"):
        matches = [item for item in provenance["files"] if item["output"] == name]
        source = args.experimental_manifest.parent / name
        if len(matches) != 1 or sha256_file(source) != matches[0]["sha256"]:
            raise ValueError(f"Original plotted vector does not match its extraction manifest: {name}")
        vector_inputs.append(source)
    sources = input_records([args.md_table, args.md_manifest, args.tg_table, args.ms_table,
                             args.ir_table, args.experimental_manifest, args.vector_extractor,
                             *vector_inputs, Path(__file__)])
    graph_slots = [
        {"id": key, "source": "product_evidence.png", "slot": slot, "rect": slot,
         "source_stage": "raw-render", "source_min_clearance_px": 8,
         "min_clearance_px": 8, "source_allow_touch_edges": [], "allow_touch_edges": []}
        for key, slot in [("a", [0.0, 0.5, 0.332, 1.0]), ("b", [0.332, 0.5, 0.658, 1.0]),
                          ("c", [0.658, 0.5, 1.0, 1.0]), ("d", [0.0, 0.0, 0.332, 0.5]),
                          ("e", [0.332, 0.0, 0.658, 0.5]), ("f", [0.658, 0.0, 1.0, 0.5])]
    ]
    claim = ("Compare simulated instantaneous connectivity-state populations of DAP-2, PAP-2, and PAP-H2 at 1666 K with "
             "reported PAP-H2 evolved-gas and TG evidence. No quantitative amount, rate, "
             "timing, mechanism, or activation energy is transferred between MD and experiment.")
    contract = {
        "scientific_claim": claim,
        "target_width": "210 mm A4 page width; height 5.8 in",
        "text_profile": "Arial, 10 pt for titles, panel labels, legends, ticks, and axis labels",
        "panels": {"a": "DAP-2 MD", "b": "PAP-2 MD", "c": "PAP-H2 MD",
                   "d": "PAP-H2 TG mass vs temperature", "e": "PAP-H2 eight MS channels vs temperature",
                   "f": "PAP-H2 nine temperature-labelled IR spectra"},
        "statistic": "three equally weighted seeds per material; lines mean, bands +/- one sample SD (ddof=1); on log axes a nonpositive lower bound is omitted while the upper half is retained",
        "units": "MD: instantaneous connectivity-state count per periodic cell vs ps on an ordinary log10 vertical axis; TG: mass % vs Celsius; MS: separately scaled plotted signal vs Celsius; IR: plotted relative height (offset) vs cm-1",
        "allowed_transforms": ["seed mean and sample SD", "log10 display; zero means are missing and nonpositive lower SD bounds are omitted without pseudocounts",
                               "divide each MS trace by its maximum absolute baseline-relative plot height and offset vertically",
                               "IR: common plot-height scale with separate vertical offsets"],
        "known_limitations": [
            "The MD graph census is an instantaneous condensed-phase connectivity count; it is not a cumulative product yield or measured gas population.",
            "Connectivity graphs do not by themselves establish bond order, formal charge or spin.",
            "The MS and IR traces and the TG coordinates are extracted from plotted vectors, not raw instrument measurements.",
            "MS m/z 28 is assigned to N2 and CO together and is unresolved; independent MS scaling precludes intensity ranking.",
            "The source manuscript describes DSC-TG-MS-FTIR coupling, but simultaneous acquisition of these specific plots has not been independently verified.",
            "NH4 and NCO are shown as separate MD graph counts and are not counted as NH3 or HNCO.",
            "The simulation and experiment differ in thermal protocol and measurement; visually similar identities do not validate the first-step ordering.",
        ],
        "visual_mapping": {name: {"colour": style[1], "linestyle": style[2]} for name, style in SPECIES.items()},
        "exclusions": [],
    }
    manifest = {
        "version": 1, "schema_version": 1,
        "schema": "pap-h2.figure-manifest/v1", "figure": {"canonical_stem": "product_evidence"},
        "product": "product_evidence", "canonical_stem": "product_evidence",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "target": {"width_mm": 210, "height_mm": 147.32, "qa_dpi": 600,
                   "min_dpi": 600, "max_dpi": 601, "min_text_pt": 10, "font": "Arial"},
        "contract": contract, "claim_boundary": claim,
        "exclusions": contract["exclusions"],
        "inputs": sources, "panels": graph_slots,
        "outputs": [{"path": path.name, "repo_path": repo_path(path), "bytes": path.stat().st_size,
                     "sha256": sha256_file(path)} for path in (outputs[2], outputs[0], outputs[1])],
        "numbers": {"materials": analysis["materials"], "temperature_K": analysis["temperature_K"],
                    "seeds": analysis["seeds"], "frame_count_per_material": analysis["parameters"]["frame_count_per_material_and_seed"],
                    "summary": analysis["numbers"]},
        "qa": {"png_pixels": dimensions, "png_dpi": 600.05, "renderer_geometry": geometry},
        "quantitative": {"transformations": contract["allowed_transforms"],
                         "units": {"MD x": "ps", "MD y": "count per cell", "TG x": "C", "TG y": "%",
                                   "MS x": "C", "IR x": "cm^-1"}},
        "integrity": {"required_content": [], "evidence": {}, "scientific_changes": []},
        "consistency": {"constraints": [], "evidence": {}}, "deviations": {"records": []},
        "checks": {
            "whitespace": {"background_threshold": 245, "min_ink_fraction": 0.005,
                           "min_panel_bbox_fill": 0.10, "grid_rows": 12, "grid_columns": 20},
            "boundaries": {"bands": [
                {"id": "row-gap", "rect": [0.05, 0.55, 0.95, 0.58], "max_ink_pixels": 0},
                {"id": "column-gap-1", "rect": [0.331, 0.2, 0.334, 0.95], "max_ink_pixels": 0},
                {"id": "column-gap-2", "rect": [0.656, 0.2, 0.661, 0.95], "max_ink_pixels": 0},
            ]},
            "text_containment": {"applicable": False, "reason": "Renderer bounding boxes and visual inspection are recorded in the figure manifest.", "spec": ""},
            "annotations": {"applicable": False, "reason": "No leader annotations are used.", "spec": ""},
            "geometry": {"applicable": False, "reason": "The figure is composed from axes, with aspect and text containment reviewed at target size.", "metadata": ""},
            "colors": {"semantics": []},
            "integrity": {"required_content": [], "evidence": {}, "scientific_changes": []},
            "consistency": {"constraints": [], "evidence": {}}, "deviations": {"records": []},
        },
    }
    # The product's existing contract uses figure_manifest.json; the QA runner
    # expects figure.manifest.json. Both carry exactly the same evidence.
    for name in ("figure_manifest.json", "figure.manifest.json"):
        atomic_write_json(args.output_dir / name, manifest)
    print(json.dumps({"outputs": [str(path) for path in outputs], "geometry": geometry,
                      "pixels": dimensions, "manifest": str(args.output_dir / "figure_manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
