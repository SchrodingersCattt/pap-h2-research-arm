#!/usr/bin/env python3
"""Make publication-ready three-material MD and PAP-H2 MS/IR figures.

MD smoothing is applied per trajectory in linear count units before seed
statistics. Experimental curves are vector coordinates recovered from the
original manuscript figures, not original instrument arrays.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from products.common import A4_WIDTH_IN, apply_a4_style, atomic_write_json, input_records, repo_path, sha256_file  # noqa: E402
from products.plot_product_evidence import load_inputs, SPECIES, MATERIALS  # noqa: E402
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

SMOOTH_WINDOW_PS = 0.5
MD_LOWER_LOG_DECADE = -1
MD_STYLES = {
    "H2O": ("#005CA9", "-"),
    "CO2": ("#C04A00", "-"),
    "HCl": ("#007447", (0, (5, 1.6))),
    "HNCO": ("#743C96", (0, (5, 1.4, 1, 1.4))),
    "NH3": ("#007A88", "-"),
    "HCN": ("#AD2159", (0, (3, 1.4))),
    "NO": ("#805900", (0, (1, 1.6))),
    "N2": ("#41568A", (0, (2.5, 1.4, 1, 1.4))),
    "CO": ("#303030", (0, (2, 1.4))),
}
MS_ORDER = (
    (17, "NH3", r"NH$_3$"), (18, "H2O", r"H$_2$O"),
    (27, "HCN", "HCN"), (30, "NO", "NO"),
    (28, None, r"N$_2$/CO"), (36, "HCl", "HCl"),
    (43, "HNCO", "HNCO"), (44, "CO2", r"CO$_2$"),
)
IR_LABEL_TEMPERATURE_C = 371.7
IR_HIGHLIGHT = "#0D5579"
IR_BANDS = (
    {"label": "ν(O–H)", "target_window_cm1": (3720, 3731), "label_offset_pt": (0, -13),
     "assignment": "O–H stretching region of water. The source shows water-region structure at multiple temperatures."},
    {"label": "ν(H–Cl)", "target_window_cm1": (2957, 2967), "label_offset_pt": (-7, -13),
     "assignment": "Representative rovibrational line of the H–Cl stretching band, whose reference center is 2885 cm-1."},
    {"label": r"ν$_{\mathrm{as}}$(O=C=O)", "target_window_cm1": (2349, 2359), "label_offset_pt": (-20, -25),
     "assignment": "CO2 asymmetric stretching region. The higher-wavenumber shoulder is visible in the source trace."},
    {"label": r"ν$_{\mathrm{as}}$(N=C=O)*", "target_window_cm1": (2280, 2289), "label_offset_pt": (40, -23),
     "assignment": "Tentative HNCO asymmetric N=C=O stretch. The plotted 2284 and 2251 cm-1 features overlap the CO2 region."},
    {"label": "δ(H–C≡N)", "target_window_cm1": (709, 718), "label_offset_pt": (-15, -13),
     "assignment": "HCN bending mode. The gas-phase reference is 712 cm-1."},
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("md", "experiment"), required=True)
    for flag in ("md-table", "md-manifest", "tg-table", "ms-table", "ir-table",
                 "experimental-manifest", "vector-extractor", "output-dir"):
        parser.add_argument("--" + flag, type=Path, required=True)
    return parser.parse_args()


def canvas_text_geometry(figure, axes):
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    visible = list(figure.texts)
    for legend in figure.legends:
        visible.extend(legend.get_texts())
    for axis in axes:
        visible.extend(axis.get_xticklabels() + axis.get_yticklabels())
        visible.extend([axis.title, axis._left_title, axis._right_title,
                        axis.xaxis.label, axis.yaxis.label,
                        axis.xaxis.get_offset_text(), axis.yaxis.get_offset_text()])
        visible.extend(axis.texts)
    boxes = []
    records = []
    from matplotlib.text import Annotation, Text
    scale = 600.05 / figure.dpi
    for text in visible:
        if not text.get_visible() or not text.get_text().strip():
            continue
        box = Text.get_window_extent(text, renderer) if isinstance(text, Annotation) else text.get_window_extent(renderer)
        pad = min(box.x0, figure.bbox.x1 - box.x1, box.y0, figure.bbox.y1 - box.y1)
        boxes.append((float(pad), float(text.get_fontsize())))
        records.append({"id": f"text-{len(records)}", "text": text.get_text(),
                        "text_bbox_px": [box.x0 * scale, (figure.bbox.y1 - box.y1) * scale,
                                         box.x1 * scale, (figure.bbox.y1 - box.y0) * scale],
                        "container_bbox_px": [0, 0, figure.bbox.x1 * scale, figure.bbox.y1 * scale],
                        "min_padding_px": 2})
    return {"min_text_canvas_padding_150dpi_px": round(min(pad for pad, _ in boxes), 2),
            "text_sizes_pt": sorted({size for _, size in boxes}), "text_records": records}


def smooth_md_per_seed(frame, window_ps=SMOOTH_WINDOW_PS, *, species=SPECIES):
    """Centered moving mean per seed, then equal-seed mean and sample SD."""
    if window_ps <= 0:
        raise ValueError("Smoothing window must be positive")
    result = frame.copy()
    for material in MATERIALS:
        mask = result.material == material
        subset = result.loc[mask].sort_values("time_ps")
        times = subset.time_ps.to_numpy(dtype=float)
        spacing = np.diff(times)
        if len(times) < 3 or not np.allclose(spacing, spacing[0], rtol=0, atol=1e-7):
            raise ValueError(f"{material}: smoothing requires a uniform time grid")
        half_width = int(round(window_ps / (2.0 * spacing[0])))
        window = 2 * half_width + 1
        if half_width < 1 or not np.isclose(2 * half_width * spacing[0], window_ps, atol=1e-8):
            raise ValueError("Smoothing window must align with the trajectory spacing")
        for name in species:
            columns = [f"{name}_seed_{seed}" for seed in (26083101, 26083102, 26083103)]
            values = subset[columns].to_numpy(dtype=float)
            if np.any(values < 0) or not np.isfinite(values).all():
                raise ValueError(f"{material}/{name}: invalid seed counts")
            if not np.array_equal(values, np.rint(values)):
                raise ValueError(f"{material}/{name}: source counts must be integers")
            rolling = pd.DataFrame(values).rolling(window, center=True, min_periods=1)
            sums = rolling.sum().to_numpy().astype(np.int64)
            counts = pd.Series(np.ones(len(values))).rolling(window, center=True, min_periods=1).sum().to_numpy()
            seed_means = sums / counts[:, None]
            mean = seed_means.mean(axis=1)
            sd = seed_means.std(axis=1, ddof=1)
            x, y, z = sums.T
            discriminant = 2 * (x + y + z) ** 2 - 3 * ((x - y) ** 2 + (y - z) ** 2 + (z - x) ** 2)
            # Integer arithmetic distinguishes an exactly-zero lower SD bound
            # from a floating-point roundoff residue, without a count cutoff.
            lower = np.full(len(mean), np.nan)
            valid = (discriminant > 0) & ((mean + sd) > 0)
            lower[valid] = discriminant[valid] / (18.0 * counts[valid] ** 2 * (mean[valid] + sd[valid]))
            result.loc[subset.index, f"{name}_mean"] = mean
            result.loc[subset.index, f"{name}_sd"] = sd
            result.loc[subset.index, f"{name}_lower_positive"] = lower
    return result


def redraw_experimental_axes(figure, ms_axis, ir_axis, ms, ir):
    """Label the MS channels and place the FTIR assignments at observed features."""
    ms_axis.clear()
    ir_axis.clear()
    ms_axis.set_position([0.0423, 0.088, 0.4137, 0.819])
    ir_axis.set_position([0.566, 0.088, 0.414, 0.819])
    figure.text(0.0423, 0.985, "(a) MS", ha="left", va="top", fontsize=10, weight="normal")
    figure.text(0.566, 0.985, "(b) FTIR", ha="left", va="top", fontsize=10, weight="normal")

    groups = {int(mz): group.sort_values("vertex_index") for mz, group in ms.groupby("mz")}
    scale = max(float(np.max(np.abs(group.baseline_relative_plot_height.to_numpy()))) for group in groups.values())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("MS source has no nonzero plotted signal")
    for offset, (mz, species, display) in enumerate(MS_ORDER):
        group = groups[mz]
        colour = MD_STYLES[species][0] if species else "#555555"
        ms_axis.plot(group.temperature_C, offset + 0.80 * group.baseline_relative_plot_height.to_numpy() / scale,
                     color=colour, lw=0.9)
        ms_axis.text(50, offset + 0.10, rf"$m/z$ {mz}  {display}", color="black",
                     ha="left", va="bottom", fontsize=10,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2})
    ms_axis.set_xlim(25, 525)
    ms_axis.set_ylim(-0.20, 8.05)
    ms_axis.set_xticks([100, 200, 300, 400, 500])
    ms_axis.set_yticks([])
    ms_axis.set_xlabel("Temperature / °C")
    ms_axis.set_ylabel("MS signal (offset, plotted units)")

    temperatures = []
    highlighted = None
    for index, (temperature, group) in enumerate(ir.groupby("spectrum_temperature_label_C", sort=True)):
        group = group.sort_values("vertex_index")
        # Allow space below the labelled trace by adjusting only the offsets.
        offset = index * 0.25 + (0.18 if temperature >= IR_LABEL_TEMPERATURE_C else 0)
        is_highlighted = np.isclose(temperature, IR_LABEL_TEMPERATURE_C)
        ir_axis.plot(group["wavenumber_cm-1"], group.baseline_relative_plot_height + offset,
                     color=IR_HIGHLIGHT if is_highlighted else "#666666",
                     lw=1 if is_highlighted else 0.7)
        temperatures.append((offset, temperature))
        if is_highlighted:
            highlighted = group
            highlighted_offset = offset
    if highlighted is None:
        raise ValueError(f"No FTIR spectrum labelled {IR_LABEL_TEMPERATURE_C} °C")
    ir_axis.set_xlim(4000, 395)
    ir_axis.set_ylim(-0.11, 2.30)
    ir_axis.set_xticks([4000, 3000, 2000, 1000, 400])
    ir_axis.set_yticks([y for y, _ in temperatures], [f"{t:.1f} °C" for _, t in temperatures])
    ir_axis.yaxis.set_minor_locator(NullLocator())
    for (_, temperature), tick_label in zip(temperatures, ir_axis.get_yticklabels(), strict=True):
        if np.isclose(temperature, IR_LABEL_TEMPERATURE_C):
            tick_label.set_fontweight("bold")
    ir_axis.set_xlabel(r"Wavenumber / cm$^{-1}$")
    ir_axis.set_ylabel("FTIR signal (offset, plotted units)")

    bands = []
    for band in IR_BANDS:
        lo, hi = band["target_window_cm1"]
        window = highlighted.loc[highlighted["wavenumber_cm-1"].between(lo, hi)]
        if window.empty:
            raise ValueError(f"FTIR feature has no source vertices in {lo}–{hi} cm-1")
        vertex = window.loc[window.baseline_relative_plot_height.idxmin()]
        anchor = float(vertex["wavenumber_cm-1"])
        ir_axis.annotate(
            band["label"], xy=(anchor, float(vertex.baseline_relative_plot_height) + highlighted_offset),
            xytext=band["label_offset_pt"], textcoords="offset points",
            ha="center", va="center", fontsize=10, color="black",
            arrowprops={"arrowstyle": "-", "connectionstyle": "arc3,rad=0",
                        "color": IR_HIGHLIGHT, "lw": 0.55,
                        "shrinkA": 1, "shrinkB": 1.6},
        )
        bands.append({**band, "anchor_cm1": anchor, "spectrum_temperature_label_C": IR_LABEL_TEMPERATURE_C,
                      "source_vertex_index": int(vertex.vertex_index)})
    return {"ms_common_source_scale": scale, "ir_bands": bands,
            "ir_source_wavenumber_range_cm1": [float(ir["wavenumber_cm-1"].min()), float(ir["wavenumber_cm-1"].max())],
            "ir_display_limits_cm1": list(ir_axis.get_xlim())}


def draw_md_figure(md):
    """Plot the MS-matched state means and continuous sample SD bands."""
    from matplotlib import font_manager
    apply_a4_style()
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams["savefig.bbox"] = None
    smoothed = smooth_md_per_seed(md, species=MD_STYLES)
    figure, axes = plt.subplots(1, 3, figsize=(A4_WIDTH_IN, 3.65), dpi=150)
    figure.subplots_adjust(left=0.079, right=0.98, bottom=0.116, top=0.824, wspace=0.18)
    handles = [Line2D([0], [0], color=colour, linestyle=dash, linewidth=1.05, label=SPECIES[name][0])
               for name, (colour, dash) in MD_STYLES.items()]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.002),
                  ncol=len(handles), fontsize=10, frameon=False, columnspacing=0.9,
                  handlelength=2.2, handletextpad=0.4, borderaxespad=0.1)
    positive_minima = []
    maxima = []
    zero_throughout = {}
    floor = 10.0 ** MD_LOWER_LOG_DECADE
    for index, material in enumerate(MATERIALS):
        axis = axes[index]
        subset = smoothed[smoothed.material == material]
        times = subset.time_ps.to_numpy(dtype=float)
        zero_throughout[material] = []
        for species, (colour, dash) in MD_STYLES.items():
            mean = subset[f"{species}_mean"].to_numpy(dtype=float)
            sd = subset[f"{species}_sd"].to_numpy(dtype=float)
            lower = subset[f"{species}_lower_positive"].to_numpy(dtype=float)
            has_population = mean > 0
            if not has_population.any():
                zero_throughout[material].append(species)
                continue
            upper = mean + sd
            # Intersect the SD interval with the visible range only for drawing.
            # The series and the seed statistics use the unmodified counts.
            visible_lower = np.fmax(lower, floor)
            axis.fill_between(times, visible_lower, upper,
                              where=has_population & (upper >= floor), interpolate=True,
                              facecolor=colour, edgecolor="none", alpha=0.095, zorder=2)
            axis.plot(times, np.where(has_population, mean, np.nan), color=colour, linestyle=dash,
                      lw=0.85, label=SPECIES[species][0], zorder=3)
            positive_minima.append(float(mean[has_population].min()))
            maxima.append(float(upper.max()))
        axis.set_xlim(0, 100)
        axis.set_yscale("log", nonpositive="mask")
        axis.set_xticks([0, 25, 50, 75, 100])
        axis.set_xlabel("Time / ps")
        axis.set_title(f"({chr(97 + index)}) {material}, 1666 K",
                       loc="left", fontweight="normal", fontsize=10, pad=6)
        if index:
            axis.tick_params(axis="y", labelleft=False)
    if not positive_minima:
        raise ValueError("No positive MD populations to display")
    hi = int(np.ceil(np.log10(max(maxima))))
    lo = MD_LOWER_LOG_DECADE
    limits = [floor, 10.0 ** hi]
    for axis in axes:
        axis.set_ylim(*limits)
        axis.set_yticks(np.power(10.0, np.arange(lo, hi + 1)))
    axes[0].set_ylabel("Count / cell")
    return figure, list(axes), {"log_y_limits": limits,
                               "minimum_positive_mean": min(positive_minima),
                               "zero_throughout_by_material": zero_throughout}


def point_segment_distances(points, starts, ends):
    """Distances to rendered line segments, including repeated vertices."""
    displacement = ends - starts
    difference = points - starts
    length_squared = np.sum(displacement ** 2, axis=-1)
    along = np.sum(difference * displacement, axis=-1) / np.where(length_squared > 0, length_squared, 1)
    return np.linalg.norm(difference - np.clip(along, 0, 1)[..., None] * displacement, axis=-1)


def annotation_geometry(figure, axis):
    """Check labels in the spaces between spectra and leaders to their features."""
    from matplotlib.text import Annotation, Text
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    labels = [item for item in axis.texts if isinstance(item, Annotation)]
    boxes = [Text.get_window_extent(item, renderer) for item in labels]
    paths = [item.arrow_patch.get_path().transformed(item.arrow_patch.get_transform()) for item in labels]
    spectrum_paths = [(line.get_transform().transform_path(line.get_path()), line.get_linewidth())
                      for line in axis.lines]
    data_clearance = 6 * figure.dpi / 600
    failures = []
    label_gap_factors = []
    leader_length_factors = []
    leader_clearances = []
    for index, box in enumerate(boxes):
        if not axis.bbox.contains(box.x0, box.y0) or not axis.bbox.contains(box.x1, box.y1):
            failures.append(f"IR label {index} leaves the spectrum panel")
        for spectrum, width in spectrum_paths:
            padding = data_clearance + width * figure.dpi / (2 * 72)
            if spectrum.intersects_bbox(box.padded(padding), filled=False):
                failures.append(f"IR label {index} approaches a spectrum within 6 px at 600 dpi")
                break
        for other in range(index + 1, len(boxes)):
            sibling = boxes[other]
            dx = max(box.x0 - sibling.x1, sibling.x0 - box.x1, 0)
            dy = max(box.y0 - sibling.y1, sibling.y0 - box.y1, 0)
            ratio = float(np.hypot(dx, dy) / max(box.height, sibling.height))
            label_gap_factors.append(ratio)
            if ratio < 0.4:
                failures.append(f"IR labels {index} and {other} are closer than 0.4 text heights")
    for index, path in enumerate(paths):
        leader_length = sum(np.linalg.norm(b - a) for a, b in zip(path.vertices, path.vertices[1:]))
        leader_length_factors.append(float(leader_length / boxes[index].height))
        if leader_length_factors[-1] > 4:
            failures.append(f"IR leader {index} exceeds four text heights")
        lo, hi = path.vertices[[0, -1]]
        clearances = []
        for spectrum, width in spectrum_paths:
            if path.intersects_path(spectrum, filled=False):
                clearances.append(0.0)
                continue
            segments = spectrum.vertices
            distance = min(point_segment_distances(segments, lo, hi).min(),
                           point_segment_distances(lo, segments[:-1], segments[1:]).min(),
                           point_segment_distances(hi, segments[:-1], segments[1:]).min())
            stroke = (labels[index].arrow_patch.get_linewidth() + width) * figure.dpi / (2 * 72)
            clearances.append(float((distance - stroke) * 600 / figure.dpi))
        leader_clearances.append(min(clearances))
        if leader_clearances[-1] < 6:
            failures.append(f"IR leader {index} approaches a spectrum within 6 px at 600 dpi")
        for other, box in enumerate(boxes):
            if index != other and path.intersects_bbox(box, filled=False):
                failures.append(f"IR leader {index} intersects label {other}")
        for other in range(index + 1, len(paths)):
            if path.intersects_path(paths[other], filled=False):
                failures.append(f"IR leaders {index} and {other} cross")
    return {"count": len(labels), "failures": failures,
            "minimum_label_gap_text_heights": min(label_gap_factors),
            "maximum_leader_length_text_heights": max(leader_length_factors),
            "minimum_leader_data_clearance_px_at_600dpi": min(leader_clearances),
            "minimum_required_label_clearance_px_at_600dpi": 6}


def split_canvas(args, md, tg, ms, ir):
    if args.kind == "md":
        figure, chosen, extras = draw_md_figure(md)
    else:
        from matplotlib import font_manager
        apply_a4_style()
        font_manager.findfont("Arial", fallback_to_default=False)
        plt.rcParams["savefig.bbox"] = None
        figure, axes = plt.subplots(1, 2, figsize=(A4_WIDTH_IN, 5.2), dpi=150)
        chosen = list(axes)
        extras = redraw_experimental_axes(figure, chosen[0], chosen[1], ms, ir)
    geometry = canvas_text_geometry(figure, chosen)
    geometry.update(extras)
    if args.kind == "experiment":
        geometry["annotation_checks"] = annotation_geometry(figure, chosen[1])
        if geometry["annotation_checks"]["failures"]:
            raise ValueError(f"IR annotation collision: {geometry['annotation_checks']['failures']}")
    if geometry["min_text_canvas_padding_150dpi_px"] < 0.5 or geometry["text_sizes_pt"] != [10.0]:
        raise ValueError(f"Split-figure text violates the 210 mm / Arial 10 pt contract: {geometry}")
    return figure, chosen, geometry

def main():
    args = parse_args()
    md, tg, ms, ir, analysis = load_inputs(args)
    ms_assignments = args.experimental_manifest.parent / "ms_fragment_table.csv"
    fragments = pd.read_csv(ms_assignments)
    source_assignments = {mz: {name.strip() for name in value.split(",")}
                          for mz, value in zip(fragments.mz, fragments.assigned_species, strict=True)}
    plot_assignments = {mz: {name} if name else {"N2", "CO"} for mz, name, _ in MS_ORDER}
    if source_assignments != plot_assignments:
        raise ValueError("The MS source table does not match the plotted channel assignments")
    species_from_ms = set().union(*source_assignments.values())
    if species_from_ms != set(MD_STYLES):
        raise ValueError("The plotted MD species must match the MS assignments, including both entries at m/z 28")
    figure, axes, geometry = split_canvas(args, md, tg, ms, ir)
    stem = "product_evolution" if args.kind == "md" else "evolved_gas"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = []
    for extension in ("png", "pdf", "svg"):
        path = args.output_dir / f"{stem}.{extension}"
        figure.savefig(path, dpi=600.05 if extension == "png" else None, facecolor="white")
        output_paths.append(path)
    plt.close(figure)
    with Image.open(output_paths[0]) as image:
        pixels = list(image.size)
    qa_dir = args.output_dir / "_qa"
    qa_dir.mkdir(exist_ok=True)
    text_records = geometry.pop("text_records")
    atomic_write_json(qa_dir / "text_containment.json",
                      {"panel": "figure", "image_size_px": pixels, "records": text_records})
    if args.kind == "experiment":
        atomic_write_json(qa_dir / "annotation-review.json", {
            "image": output_paths[0].name, "image_sha256": sha256_file(output_paths[0]),
            "review": "FTIR mode labels point to source vertices on the 371.7 °C spectrum. The N=C=O assignment is tentative.",
            "renderer_checks": geometry["annotation_checks"]})
    provenance = json.loads(args.experimental_manifest.read_text(encoding="utf-8-sig"))
    vectors = []
    for name in ("dsc_tg.emf", "ms_ion_current.emf", "ftir_evolved_gas.emf"):
        matches = [item for item in provenance["files"] if item["output"] == name]
        source = args.experimental_manifest.parent / name
        if len(matches) != 1 or sha256_file(source) != matches[0]["sha256"]:
            raise ValueError(f"Original plotted vector does not match its extraction manifest: {name}")
        vectors.append(source)
    inputs = input_records([args.md_table, args.md_manifest, args.tg_table, args.ms_table, args.ir_table, ms_assignments,
                            args.experimental_manifest, args.vector_extractor, *vectors,
                            ROOT / "scripts/products/plot_product_evidence.py", Path(__file__)])
    if args.kind == "md":
        panels = {"a": "DAP-2 MD at 1666 K", "b": "PAP-2 MD at 1666 K", "c": "PAP-H2 MD at 1666 K"}
        claim = "Instantaneous periodic-cell ReacNet connectivity populations, not accumulated yields or measured gases."
        transforms = ["centered 0.5 ps moving average applied separately to each seed in linear count units, with truncated edge windows",
                      "equal-seed mean and sample standard deviation after smoothing",
                      "continuous shading of mean plus or minus one sample standard deviation",
                      "display-only logarithmic lower limit of 0.1 count per cell. Zero means leave gaps and shading is clipped at the display limit"]
        limitations = ["Nine selected ReacNet connectivity graphs correspond to reported MS assignments. Separate MD CO and N2 states correspond to one unresolved m/z 28 channel.",
                       "Bond order, charge and spin are undetermined by these connectivity labels.",
                       "Positive values and uncertainty bounds below 0.1 count per cell are outside the display range.",
                       "Smoothing is for display; unsmoothed seed-level counts remain in the source table.",
                       "A centered moving window can broaden event onsets by up to 0.25 ps."]
        panel_slots = [("a", [0.0, 0.092, 0.374, 1.0]), ("b", [0.374, 0.092, 0.690, 1.0]),
                       ("c", [0.690, 0.092, 1.0, 1.0]), ("legend", [0.0, 0.0, 1.0, 0.078])]
        boundary_bands = [
            {"id": "column-gap-1", "rect": [0.368, 0.092, 0.380, 0.98], "max_ink_pixels": 0},
            {"id": "column-gap-2", "rect": [0.684, 0.092, 0.696, 0.98], "max_ink_pixels": 0},
            {"id": "legend-gap", "rect": [0.02, 0.078, 0.98, 0.092], "max_ink_pixels": 0},
        ]
        statistic = "Per material: three independent seeds. Lines show the mean and shading shows plus or minus one sample SD."
    else:
        panels = {"a": "PAP-H2 eight directly labelled MS channels",
                  "b": "PAP-H2 stacked FTIR spectra, with vibrational modes labelled at the observed features of the 371.7 °C trace"}
        claim = "PAP-H2 evolved-gas evidence reconstructed from plotted source vectors."
        transforms = ["MS traces share one display scale and are vertically offset; source plot amplitudes are retained",
                      "IR spectra retain a common plotted-height scale with vertical offsets; band labels are approximate"]
        limitations = ["All curves are extracted from plotted vector coordinates, not original instrument arrays.",
                       "MS labels follow the nominal source assignments. Water fragments may contribute to m/z 17 and CO2 fragments may contribute to m/z 28.",
                       "MS m/z 28 is assigned to N2 and CO jointly and is unresolved.",
                       "Source figure does not provide calibrated absolute MS ion currents; visual heights are not quantitative yields.",
                       "The N=C=O assignment near 2284 and 2251 cm-1 is tentative because bands overlap.",
                       "The FTIR traces do not resolve an independent CO feature near its reference frequency.",
                       "FTIR labels use observed source vertices within the declared band windows. Exact peak positions were not fitted.",
                       "The source describes coupling, but simultaneous acquisition of these exact plots is not independently verified."]
        panel_slots = [("a", [0.0, 0.0, 0.466, 1.0]), ("b", [0.466, 0.0, 1.0, 1.0])]
        boundary_bands = [
            {"id": "column-gap", "rect": [0.458, 0.04, 0.471, 0.94], "max_ink_pixels": 0},
        ]
        statistic = "Source experimental plots; no population or absolute ion-current calibration inferred."
    slots = [{"id": key, "source": f"{stem}.png", "slot": slot, "rect": slot,
              "source_stage": "raw-render", "source_min_clearance_px": 8, "min_clearance_px": 8,
              "source_allow_touch_edges": [], "allow_touch_edges": []} for key, slot in panel_slots]
    contract = {"scientific_claim": claim, "target_width": "210 mm; all visible nominal text Arial 10 pt",
                "panels": panels, "statistic": statistic, "allowed_transforms": transforms,
                "known_limitations": limitations,
                "visual_mapping": {name: {"colour": colour, "linestyle": dash}
                                   for name, (colour, dash) in MD_STYLES.items()}}
    manifest = {
        "version": 1, "schema_version": 1, "schema": "pap-h2.figure-manifest/v1",
        "figure": {"canonical_stem": stem}, "product": stem, "canonical_stem": stem,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "target": {"width_mm": 210, "height_mm": 92.71 if args.kind == "md" else 132.08, "qa_dpi": 600,
                   "min_dpi": 600, "max_dpi": 601, "min_text_pt": 10, "font": "Arial"},
        "contract": contract, "claim_boundary": claim, "inputs": inputs, "panels": slots,
        "outputs": [{"path": p.name, "repo_path": repo_path(p), "bytes": p.stat().st_size,
                     "sha256": sha256_file(p)} for p in output_paths],
        "numbers": {"materials": analysis["materials"], "temperature_K": analysis["temperature_K"],
                    "seeds": analysis["seeds"], "plotted_formulas": list(MD_STYLES)}
                   if args.kind == "md" else {"material": "PAP-H2", "ftir_labels_temperature_C": IR_LABEL_TEMPERATURE_C},
        "qa": {"png_pixels": pixels, "png_dpi": 600.05, "renderer_geometry": geometry},
        "quantitative": {"transformations": transforms, "units": {"MD x": "ps", "MD y": "count per cell",
                         "MS x": "C", "MS y": "offset source plot coordinates", "IR x": "cm^-1"}},
        "reference_sources": ([{"name": "Zhai et al., RSC Advances 2021, DOI 10.1039/d0ra10559g", "url": "https://pubs.rsc.org/en/content/articlehtml/2021/ra/d0ra10559g", "use": "MS m/z labelling and evidence of HNCO/CO2 band overlap in a related material"},
                               {"name": "NIST Chemistry WebBook: isocyanic acid", "url": "https://webbook.nist.gov/cgi/cbook.cgi?Mask=1861&Source=2000BER%2FCRI6678&Units=CAL", "use": "gas-phase N=C=O asymmetric stretching mode"},
                               {"name": "NIST Chemistry WebBook: water EI mass spectrum", "url": "https://webbook.nist.gov/cgi/cbook.cgi?ID=C7732185&Mask=200", "use": "reference fragmentation at m/z 17"},
                               {"name": "NIST Chemistry WebBook: carbon dioxide EI mass spectrum", "url": "https://webbook.nist.gov/cgi/cbook.cgi?ID=C124389&Mask=200", "use": "reference fragmentation at m/z 28"},
                               {"name": "NIST Chemistry WebBook: HCN", "url": "https://webbook.nist.gov/cgi/cbook.cgi?ID=C74908&Mask=800", "use": "HCN bend near 712 cm-1"},
                               {"name": "NIST Chemistry WebBook: water", "url": "https://webbook.nist.gov/cgi/cbook.cgi?ID=C7732185&Mask=800", "use": "water O–H stretching modes"},
                               {"name": "NIST Technical Note 1760", "url": "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=912321", "use": "CO2 asymmetric stretching band and CO reference region"},
                               {"name": "US EPA Method 321", "url": "https://www.epa.gov/sites/default/files/2016-07/documents/m-321.pdf", "use": "HCl infrared region and rovibrational line pattern"}]
                              if args.kind == "experiment" else []),
        "integrity": {"required_content": [], "evidence": {}, "scientific_changes": []},
        "consistency": {"constraints": [], "evidence": {}}, "deviations": {"records": []},
        "checks": {"whitespace": {"background_threshold": 245, "min_ink_fraction": 0.005,
                                  "min_panel_bbox_fill": 0.06, "grid_rows": 12, "grid_columns": 20},
                   "boundaries": {"bands": boundary_bands},
                   "text_containment": {"applicable": True, "spec": "_qa/text_containment.json"},
                   "annotations": ({"applicable": True, "spec": "_qa/annotation-review.json"}
                                   if args.kind == "experiment" else
                                   {"applicable": False, "reason": "MD has no annotation leaders.", "spec": ""}),
                   "geometry": {"applicable": False, "reason": "Native Matplotlib axes are repositioned without image resampling.", "metadata": ""},
                   "colors": {"semantics": []},
                   "integrity": {"required_content": [], "evidence": {}, "scientific_changes": []},
                   "consistency": {"constraints": [], "evidence": {}}, "deviations": {"records": []}},
    }
    for name in ("figure.manifest.json", "figure_manifest.json"):
        atomic_write_json(args.output_dir / name, manifest)
    print(json.dumps({"stem": stem, "outputs": [str(p) for p in output_paths],
                      "pixels": pixels, "geometry": geometry}, indent=2))


if __name__ == "__main__":
    main()
