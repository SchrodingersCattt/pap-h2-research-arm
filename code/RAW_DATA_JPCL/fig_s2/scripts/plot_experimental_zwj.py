#!/usr/bin/env python3
"""Render A4-width DTA and PXRD triptychs from curated ZWJ tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import AutoMinorLocator
from PIL import Image


MATERIALS = ("DAP-2", "PAP-2", "PAP-H2")
WIDTH_MM = 210.0
HEIGHT_MM = 72.0
DPI = 600
RC = {
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "lines.linewidth": 1.0,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty input: {path}")
    return rows


def style_axis(ax, *, y_visible: bool) -> None:
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if y_visible:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    else:
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
    ax.tick_params(which="both", direction="in")


def assert_text_inside_canvas(fig, *, safety_px: float = 0.5) -> list[dict]:
    """Reject text that touches or extends beyond the fixed-size canvas."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    failures = []
    records = []
    scale = DPI / fig.dpi
    for index, artist in enumerate(fig.findobj(match=matplotlib.text.Text)):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        bbox = artist.get_window_extent(renderer=renderer)
        if (
            bbox.x0 < canvas.x0 + safety_px
            or bbox.y0 < canvas.y0 + safety_px
            or bbox.x1 > canvas.x1 - safety_px
            or bbox.y1 > canvas.y1 - safety_px
        ):
            failures.append(
                f"{artist.get_text()!r}: ({bbox.x0:.1f}, {bbox.y0:.1f}, "
                f"{bbox.x1:.1f}, {bbox.y1:.1f})"
            )
        records.append({"id": f"text-{index}", "text": artist.get_text(),
            "text_bbox_px": [bbox.x0 * scale, (canvas.height - bbox.y1) * scale,
                             bbox.x1 * scale, (canvas.height - bbox.y0) * scale],
            "container_bbox_px": [0, 0, canvas.width * scale, canvas.height * scale], "min_padding_px": 2})
    if failures:
        raise ValueError("Text outside canvas safety boundary: " + "; ".join(failures))
    return records


def save_outputs(fig, output_dir: Path, stem: str) -> list[dict]:
    text_records = assert_text_inside_canvas(fig)
    output_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = output_dir / "_qa"
    qa_dir.mkdir(exist_ok=True)
    (qa_dir / "text_containment.json").write_text(json.dumps({"panel": "figure", "records": text_records}, indent=2) + "\n", encoding="utf-8")
    for suffix in ("png", "pdf", "svg"):
        kwargs = {"dpi": DPI} if suffix == "png" else {}
        fig.savefig(output_dir / f"{stem}.{suffix}", **kwargs)
    svg = output_dir / f"{stem}.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )
    plt.close(fig)
    outputs = []
    for suffix in ("png", "pdf", "svg"):
        path = output_dir / f"{stem}.{suffix}"
        outputs.append({"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    return outputs


def base_manifest(stem: str, inputs: list[Path], outputs: list[dict], root: Path) -> dict:
    with Image.open(root / "figures" / "experimental_zwj" / stem / f"{stem}.png") as image:
        pixels = list(image.size)
        dpi = list(image.info.get("dpi", (0, 0)))
        ink = np.any(np.asarray(image.convert("RGB")) < 245, axis=2).sum(axis=0)
    cuts = []
    for index in (1, 2):
        center = round(index * pixels[0] / 3)
        lower, upper = max(0, center - pixels[0] // 10), min(pixels[0], center + pixels[0] // 10)
        candidates = np.flatnonzero(ink[lower:upper] == 0) + lower
        runs = [run for run in np.split(candidates, np.flatnonzero(np.diff(candidates) > 1) + 1) if len(run) >= 20]
        if not runs:
            raise ValueError("no blank safety band between experimental panels")
        chosen = min(runs, key=lambda run: abs((run[0] + run[-1]) / 2 - center))
        cuts.append(int((chosen[0] + chosen[-1]) // 2))
    edges = [0, *cuts, pixels[0]]
    panels = [{"id": material, "source": f"{stem}.png", "source_stage": "raw-render",
               "slot": [edges[i] / pixels[0], 0, edges[i + 1] / pixels[0], 1],
               "rect": [edges[i] / pixels[0], 0, edges[i + 1] / pixels[0], 1],
               "source_min_clearance_px": 8, "min_clearance_px": 8,
               "source_allow_touch_edges": [], "allow_touch_edges": []}
              for i, material in enumerate(MATERIALS)]
    colors = ([{"id": "experiment", "color": "#D94B45", "min_pixels": 100},
               {"id": "calculation", "color": "#000000", "min_pixels": 100},
               {"id": "Bragg reflections", "color": "#4A90C4", "min_pixels": 100}]
              if stem == "pxrd" else [{"id": "DTA traces", "color": "#000000", "min_pixels": 100}])
    return {
        "version": 1,
        "schema_version": 1,
        "canonical_stem": stem,
        "figure": {"canonical_stem": stem},
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "target": {
            "width_mm": WIDTH_MM,
            "height_mm": HEIGHT_MM,
            "dpi": DPI,
            "pixel_dimensions": pixels,
            "embedded_dpi": dpi,
            "font": "Arial",
            "base_text_pt": 10,
            "minimum_math_script_pt": 7,
            "qa_dpi": DPI,
            "min_dpi": 599,
            "max_dpi": 600,
            "layout": "one row, three columns: DAP-2, PAP-2, PAP-H2",
        },
        "inputs": [
            {"path": path.relative_to(root).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size}
            for path in inputs
        ],
        "software": {"matplotlib": version("matplotlib"), "numpy": version("numpy"), "pillow": version("pillow"),
                     "plotter": {"path": "scripts/plot_experimental_zwj.py", "sha256": sha256(Path(__file__))}},
        "panels": panels,
        "checks": {"whitespace": {"background_threshold": 245, "min_ink_fraction": 0.005, "min_panel_bbox_fill": 0.1},
                   "boundaries": {"bands": [{"id": f"column-gap-{i + 1}",
                       "rect": [(cut - 3) / pixels[0], 0, (cut + 3) / pixels[0], 1], "max_ink_pixels": 0}
                       for i, cut in enumerate(cuts)]},
                   "colors": {"semantics": colors},
                   "text_containment": {"applicable": True, "spec": "_qa/text_containment.json"},
                   "annotations": {"applicable": False, "reason": "Peak leaders and labels are checked in the final render."},
                   "geometry": {"applicable": False, "reason": "These Cartesian traces contain no structural geometry."}},
        "integrity": {"required_content": ["curated input data"], "evidence": {"curated input data": "Input paths and hashes are recorded above."}, "scientific_changes": []},
        "consistency": {"constraints": ["Material and axis mappings remain identical to the source data."],
                        "evidence": {"materials": list(MATERIALS)}},
        "quantitative": {"transformations": (["Mark each recorded maximum; no smoothing or normalization."] if stem == "dta" else
            ["Show independently normalized measured and calculated patterns with a fixed vertical display offset."]),
            "units": ({"temperature": "degrees C", "DTA difference": "degrees C"} if stem == "dta" else
                      {"diffraction angle": "degrees two-theta", "intensity": "normalized units"})},
        "deviations": {"records": []},
        "outputs": outputs,
    }


def plot_dta(root: Path) -> None:
    source = root / "data" / "experimental_zwj" / "thermal_analysis" / "dta_curves.csv"
    rows = [row for row in read_csv(source) if row["heating_rate_K_min-1"] == "10"]
    found = {row["sample_id"] for row in rows}
    expected = {f"{material}_{date}_10K-min-1" for material, date in zip(MATERIALS, ("2026-09-07", "2026-09-13", "2026-09-15"))}
    if found != expected:
        raise ValueError(f"Unexpected 10 K/min DTA selection: {found}")
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 3, figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.075, right=0.985, bottom=0.16, top=0.98, wspace=0.16)
        for ax, material in zip(axes, MATERIALS):
            selected = [row for row in rows if row["material"] == material]
            x = np.array([float(row["temperature_degC"]) for row in selected])
            y = np.array([float(row["dta_difference_C"]) for row in selected])
            ax.plot(x, y, color="#000000", linewidth=0.85)
            peak_index = int(np.argmax(y))
            peak_x, peak_y = x[peak_index], y[peak_index]
            ax.scatter([peak_x], [peak_y], s=18, facecolors="none", edgecolors="black", linewidths=0.8, zorder=3)
            ax.annotate(
                rf"$T_\mathrm{{p}}$ = {peak_x:.1f} °C",
                xy=(peak_x, peak_y),
                xytext=(-8, -18),
                textcoords="offset points",
                ha="right",
                va="top",
                fontsize=10,
                color="black",
                arrowprops={"arrowstyle": "-", "color": "black", "linewidth": 0.6},
            )
            ax.text(0.04, 0.985, material, transform=ax.transAxes, ha="left", va="top", fontweight="bold")
            ax.set_xlim(20, 425)
            ax.set_ylim(-10, 132)
            ax.set_xticks([50, 100, 150, 200, 250, 300, 350, 400])
            ax.set_yticks([0, 20, 40, 60, 80, 100, 120])
            ax.set_xlabel("Temperature (°C)")
            style_axis(ax, y_visible=True)
        axes[0].set_ylabel("DTA difference (°C)")
        fig.tight_layout(pad=0.1, w_pad=0.7)
        fig.subplots_adjust(left=fig.subplotpars.left + 0.002, right=fig.subplotpars.right - 0.002,
                            top=fig.subplotpars.top - 0.004)
        outputs = save_outputs(fig, root / "figures" / "experimental_zwj" / "dta", "dta")
    manifest = base_manifest("dta", [source], outputs, root)
    manifest.update(
        {
            "selection": {"heating_rate_K_min-1": 10, "sample_ids": sorted(found)},
            "transformations": ["peak temperatures are marked from the maximum recorded temperature-difference value"],
            "claim_boundary": "Raw 10 K min-1 DTA temperature-difference traces with marked maximum temperature-difference positions; no smoothing, baseline correction, resampling, or normalization.",
        }
    )
    output_dir = root / "figures" / "experimental_zwj" / "dta"
    (output_dir / "figure.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def merged_ticks(rows: list[dict[str, str]], threshold: float, tolerance: float) -> list[float]:
    values = sorted(
        float(row["two_theta_deg"])
        for row in rows
        if row["radiation_component"] == "Kalpha1" and float(row["intensity_relative_percent"]) >= threshold
    )
    merged: list[list[float]] = []
    for value in values:
        if not merged or value - merged[-1][-1] > tolerance:
            merged.append([value])
        else:
            merged[-1].append(value)
    return [sum(group) / len(group) for group in merged]


def plot_pxrd(root: Path) -> None:
    data_dir = root / "data" / "experimental_zwj" / "pxrd"
    experimental_path = data_dir / "experimental_patterns.csv"
    simulated_path = data_dir / "simulated_patterns.csv"
    reflections_path = data_dir / "bragg_reflections.csv"
    analysis_path = data_dir / "analysis_manifest.json"
    experimental = read_csv(experimental_path)
    simulated = read_csv(simulated_path)
    reflections = read_csv(reflections_path)
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    scans = analysis["experimental_scans"]
    threshold = float(analysis["bragg_ticks"]["minimum_relative_intensity_percent"])
    tolerance = float(analysis["bragg_ticks"]["display_merge_tolerance_deg"])
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 3, figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.02, right=0.985, bottom=0.16, top=0.98, wspace=0.10)
        for ax, material in zip(axes, MATERIALS):
            exp = [row for row in experimental if row["scan_id"] == scans[material]]
            sim = [row for row in simulated if row["material"] == material]
            refl = [row for row in reflections if row["material"] == material]
            if len(exp) != 4501 or len(sim) != 4501:
                raise ValueError(f"Unexpected PXRD row count for {material}: {len(exp)}, {len(sim)}")
            exp_x = np.array([float(row["two_theta_deg"]) for row in exp])
            exp_y = np.array([float(row["intensity_cps"]) for row in exp])
            exp_y = exp_y / exp_y.max()
            sim_x = np.array([float(row["two_theta_deg"]) for row in sim])
            sim_y = np.array([float(row["intensity_normalized"]) for row in sim])
            ax.plot(exp_x, exp_y + 1.18, color="#D94B45", linewidth=0.75)
            ax.plot(sim_x, sim_y, color="#000000", linewidth=0.75)
            ticks = merged_ticks(refl, threshold, tolerance)
            ax.vlines(ticks, -0.19, -0.08, color="#4A90C4", linewidth=0.65)
            ax.text(0.04, 0.985, material, transform=ax.transAxes, ha="left", va="top", fontweight="bold")
            ax.text(0.97, 0.79, "Experimental", transform=ax.transAxes, ha="right", va="center", color="#D94B45")
            ax.text(0.97, 0.37, "Calculated", transform=ax.transAxes, ha="right", va="center", color="#000000")
            ax.set_xlim(5, 50)
            ax.set_ylim(-0.24, 2.34)
            ax.set_xticks([10, 20, 30, 40, 50])
            ax.set_xlabel("2θ (°)")
            style_axis(ax, y_visible=False)
        fig.tight_layout(pad=0.1, w_pad=0.7)
        fig.subplots_adjust(left=fig.subplotpars.left + 0.002, right=fig.subplotpars.right - 0.002)
        outputs = save_outputs(fig, root / "figures" / "experimental_zwj" / "pxrd", "pxrd")
    manifest = base_manifest(
        "pxrd", [experimental_path, simulated_path, reflections_path, analysis_path], outputs, root
    )
    manifest.update(
        {
            "selection": {"experimental_scan_ids": scans, "PAP-H2_structure": "CCDC 1564731, block label 378 K"},
            "transformations": [
                "each experimental scan divided by its own maximum intensity",
                "each calculated Kalpha1/Kalpha2 pattern divided by its own maximum after combination",
                "experimental curve shifted vertically by +1.18 normalized units",
                "calculated curve broadened using the analysis-manifest Gaussian profile",
                "Bragg ticks use Kalpha1 reflections >=1% relative intensity and merge positions within 0.02 degrees for display",
            ],
            "claim_boundary": "Qualitative phase-pattern comparison only; no phase fraction, crystallite-size, strain, background, zero-shift, or profile refinement.",
            "notes": [
                "Kalpha1/Kalpha2/Kbeta wavelengths and weights are recorded in data/experimental_zwj/pxrd/analysis_manifest.json.",
                "PAP-H2 uses the 2026-09-15 experimental scan and the disordered CCDC 1564731 block labeled 378 K; internal CIF temperature tags report 293(2) K.",
            ],
        }
    )
    output_dir = root / "figures" / "experimental_zwj" / "pxrd"
    (output_dir / "figure.manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=("dta", "pxrd", "all"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    font_roots = (Path(r"C:\Windows\Fonts"), Path("/usr/share/fonts"), Path("/root/.local/share/fonts"))
    arial = next((directory / name for directory in font_roots for name in ("arial.ttf", "ARIAL.TTF") if (directory / name).is_file()), None)
    arial_bold = next((directory / name for directory in font_roots for name in ("arialbd.ttf", "ARIALBD.TTF") if (directory / name).is_file()), None)
    if arial is None or arial_bold is None:
        raise FileNotFoundError("Arial Regular and Bold are required")
    font_manager.fontManager.addfont(str(arial))
    font_manager.fontManager.addfont(str(arial_bold))
    arial_italic = next((directory / name for directory in font_roots for name in ("ariali.ttf", "ARIALI.TTF") if (directory / name).is_file()), None)
    if arial_italic is None:
        raise FileNotFoundError("Arial Italic is required for mathematical labels")
    font_manager.fontManager.addfont(str(arial_italic))
    if args.product in ("dta", "all"):
        plot_dta(root)
    if args.product in ("pxrd", "all"):
        plot_pxrd(root)


if __name__ == "__main__":
    main()
