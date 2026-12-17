#!/usr/bin/env python3
"""Uniform, exploratory extrapolated-onset audit of positive DTA main peaks.

Dependencies: numpy/scipy; optional diagnostics additionally use matplotlib.
The original temperature-difference CSV is never modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter


BASELINES = ((270.0, 290.0), (280.0, 300.0), (290.0, 310.0))
WIDTHS = (0.5, 1.0, 2.0)
PRIMARY_BASELINE = (280.0, 300.0)
PRIMARY_WIDTH = 1.0
GRID_STEP = 0.05


def estimate_onset(temperature, signal, baseline=PRIMARY_BASELINE,
                   smooth_width=PRIMARY_WIDTH, grid_step=GRID_STEP):
    """Intersect the pre-peak baseline with the maximum-upstroke tangent.

    Smooth/differentiate on a uniform temperature grid so the filter width is
    in degrees, not sample counts. Interpolation adds no independent samples.
    Sensitivity ranges are method variation, not experimental uncertainty.
    """
    x, y = np.asarray(temperature, float), np.asarray(signal, float)
    if (x.ndim != 1 or y.shape != x.shape or len(x) < 8
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.any(np.diff(x) <= 0)):
        raise ValueError("Finite, strictly increasing temperatures are required")
    if grid_step <= 0 or smooth_width < 4 * grid_step:
        raise ValueError("Smoothing width must span at least four grid intervals")
    lo, hi = baseline
    mask = (x >= lo) & (x <= hi)
    if lo >= hi or x[0] > lo or x[-1] < hi or mask.sum() < 8:
        raise ValueError("Baseline interval must be covered by at least eight samples")
    slope, intercept = np.polyfit(x[mask], y[mask], 1)
    rms = float(np.sqrt(np.mean((y[mask] - (slope * x[mask] + intercept)) ** 2)))
    peak = int(np.argmax(y))
    peak_t = float(x[peak])
    height = float(y[peak] - (slope * peak_t + intercept))
    if peak == len(x) - 1 or peak_t <= hi + 5 or height <= max(10 * rms, 1e-8):
        raise ValueError("No resolved positive main peak after the baseline interval")

    grid = np.arange(np.ceil(x[0] / grid_step),
                     np.floor(x[-1] / grid_step) + 1) * grid_step
    intervals = int(round(smooth_width / grid_step))
    window = intervals + 1 if intervals % 2 == 0 else intervals + 2
    if window > len(grid):
        raise ValueError("Smoothing window exceeds trace length")
    interpolated = np.interp(grid, x, y)
    smooth = savgol_filter(interpolated, window, 3)
    derivative = savgol_filter(interpolated, window, 3, deriv=1, delta=grid_step)
    search = np.flatnonzero((grid >= hi + 5) & (grid < peak_t))
    if not len(search):
        raise ValueError("No pre-peak tangent search interval")
    idx = int(search[np.argmax(derivative[search] - slope)])
    relative_slope = float(derivative[idx] - slope)
    if relative_slope <= 0:
        raise ValueError("Nonpositive upstroke relative to baseline")
    tangent_t, tangent_y = float(grid[idx]), float(smooth[idx])
    onset = tangent_t - (tangent_y - (slope * tangent_t + intercept)) / relative_slope
    if not hi < onset < tangent_t < peak_t:
        raise ValueError("Tangent intersection lies outside the admissible pre-peak interval")

    corrected = y - (slope * x + intercept)
    flank = (x > hi) & (x < peak_t) & (corrected >= 0.1 * height) & (corrected <= 0.9 * height)
    flank_samples = int(flank.sum())
    result = {
        "baseline_low_degC": lo, "baseline_high_degC": hi,
        "smoothing_width_degC": (window - 1) * grid_step,
        "onset_degC": float(onset), "peak_degC": peak_t,
        "tangent_temperature_degC": tangent_t, "tangent_signal_degC": tangent_y,
        "tangent_slope": float(derivative[idx]),
        "baseline_slope": float(slope), "baseline_intercept_degC": float(intercept),
        "baseline_rms_degC": rms, "raw_10_to_90_percent_flank_samples": flank_samples,
        "sparse_flank_warning": flank_samples < 3,
    }
    return result, {"temperature": x, "signal": y, "grid": grid, "smooth": smooth}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def file_record(path):
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def render_diagnostic(rows, traces, output_dir):
    """Local audit preview, deliberately separate from manuscript products."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    materials = sorted({row["material"] for row in rows})
    rates = sorted({row["heating_rate_K_min-1"] for row in rows})
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.75, "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig, axes = plt.subplots(len(rates), len(materials), figsize=(6.75, 8), squeeze=False)
        fig.subplots_adjust(left=0.09, right=0.975, bottom=0.09, top=0.93, hspace=0.72, wspace=0.4)
        for row in rows:
            ax = axes[rates.index(row["heating_rate_K_min-1"]), materials.index(row["material"])]
            trace = traces[row["sample_id"]]
            p = row["peak_degC"]
            limits = (p - 8, p + 3)
            xx = np.linspace(*limits, 300)
            base = row["baseline_slope"] * xx + row["baseline_intercept_degC"]
            tangent = row["tangent_signal_degC"] + row["tangent_slope"] * (xx - row["tangent_temperature_degC"])
            ax.plot(trace["temperature"], trace["signal"], ".-", color="black", lw=0.7, ms=2, label="Raw samples")
            ax.plot(trace["grid"], trace["smooth"], color="#4A90C4", lw=0.8, label="Smoothed")
            ax.plot(xx, base, "--", color="#777777", lw=0.8, label="Baseline")
            visible = (tangent >= base - 3) & (tangent <= 120)
            ax.plot(xx[visible], tangent[visible], "--", color="#C97A50", lw=0.9, label="Tangent")
            ax.scatter([row["onset_degC"]], [row["baseline_slope"] * row["onset_degC"] + row["baseline_intercept_degC"]],
                       marker="x", color="#C97A50", s=18, zorder=5)
            ax.set(xlim=limits, ylim=(-8, 150), xlabel="Temperature (°C)")
            ax.set_xticks(np.arange(np.ceil(limits[0] / 4) * 4, limits[1], 4))
            ax.set_yticks([0, 50, 100, 150])
            ax.set_title(f"{row['material']} | {row['heating_rate_K_min-1']:g} K/min\n"
                         f"Onset {row['onset_degC']:.1f} °C", fontsize=8, loc="left")
            if materials.index(row["material"]) == 0:
                ax.set_ylabel("DTA difference (°C)")
            ax.tick_params(direction="in")
        fig.suptitle("Exploratory extrapolated-onset audit (not instrument onsets)", fontsize=9, y=0.985)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        canvas = fig.bbox
        for text in fig.findobj(match=matplotlib.text.Text):
            if text.get_visible() and text.get_text().strip():
                box = text.get_window_extent(renderer)
                if not (box.x0 >= 2 and box.y0 >= 2 and box.x1 <= canvas.width - 2 and box.y1 <= canvas.height - 2):
                    raise ValueError(f"Diagnostic text outside canvas: {text.get_text()}")
        paths = [output_dir / f"dta_onset_diagnostic.{ext}" for ext in ("png", "pdf", "svg")]
        for path in paths:
            fig.savefig(path, dpi=600)
        plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--diagnostic-dir", type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    with args.input_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            groups[row["sample_id"]].append(row)
    if not groups:
        raise ValueError("Empty DTA input")
    primary, sensitivity, traces = [], [], {}
    for sample_id, source_rows in sorted(groups.items()):
        first = source_rows[0]
        for key in ("material", "heating_rate_K_min-1", "source_member"):
            if len({row[key] for row in source_rows}) != 1:
                raise ValueError(f"Inconsistent sample metadata: {sample_id}/{key}")
        metadata = {"sample_id": sample_id, "material": first["material"],
                    "heating_rate_K_min-1": float(first["heating_rate_K_min-1"]),
                    "source_member": first["source_member"]}
        x = [float(row["temperature_degC"]) for row in source_rows]
        y = [float(row["dta_difference_C"]) for row in source_rows]
        variants = []
        for baseline in BASELINES:
            for width in WIDTHS:
                result, trace = estimate_onset(x, y, baseline, width)
                variants.append({**metadata, **result})
                if baseline == PRIMARY_BASELINE and width == PRIMARY_WIDTH:
                    selected, traces[sample_id] = {**metadata, **result}, trace
        selected["sensitivity_min_degC"] = min(row["onset_degC"] for row in variants)
        selected["sensitivity_max_degC"] = max(row["onset_degC"] for row in variants)
        primary.append(selected)
        sensitivity.extend(variants)
    orders = []
    for baseline in BASELINES:
        for width in WIDTHS:
            for rate in sorted({row["heating_rate_K_min-1"] for row in primary}):
                rows = [row for row in sensitivity if row["heating_rate_K_min-1"] == rate
                        and (row["baseline_low_degC"], row["baseline_high_degC"]) == baseline
                        and np.isclose(row["smoothing_width_degC"], width)]
                rows.sort(key=lambda row: row["onset_degC"], reverse=True)
                orders.append({"baseline_low_degC": baseline[0], "baseline_high_degC": baseline[1],
                               "smoothing_width_degC": width, "heating_rate_K_min-1": rate,
                               "descending_onset_order": " > ".join(row["material"] for row in rows)})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for name, rows in (("onsets.csv", primary), ("sensitivity.csv", sensitivity), ("rankings.csv", orders)):
        path = args.output_dir / name
        write_csv(path, rows)
        outputs.append(file_record(path))
    manifest = {
        "schema_version": 1, "generated_utc": datetime.now(timezone.utc).isoformat(),
        "input": file_record(args.input_csv), "analysis_source": file_record(Path(__file__).resolve()),
        "software": {name: version(name) for name in ("numpy", "scipy")},
        "method": "OLS raw baseline; maximal pre-main-peak derivative tangent on cubic Savitzky-Golay smoothed temperature grid",
        "primary_baseline_degC": PRIMARY_BASELINE, "primary_smoothing_width_degC": PRIMARY_WIDTH,
        "grid_step_degC": GRID_STEP, "sensitivity_baselines_degC": BASELINES,
        "sensitivity_smoothing_widths_degC": WIDTHS, "sample_count": len(primary),
        "sensitivity_fit_count": len(sensitivity), "outputs": outputs,
        "claim_boundary": "Exploratory extrapolated onset of the maximum positive DTA peak, not earliest detectable chemistry, DSC, instrument-certified onset, or activation energy. Sensitivity ranges are not confidence intervals. No material/rate-specific parameter tuning. No original measurements changed.",
    }
    if args.diagnostic_dir:
        paths = render_diagnostic(primary, traces, args.diagnostic_dir)
        figure_manifest = {"schema_version": 1, "canonical_stem": "dta_onset_diagnostic",
                           "status": "exploratory diagnostic; not a publication product",
                           "inputs": [manifest["input"], file_record(args.output_dir / "onsets.csv")],
                           "source": manifest["analysis_source"], "outputs": [file_record(p) for p in paths],
                           "target_inches": [6.75, 8], "dpi": 600, "text_containment_passed": True,
                           "view": "Each x range is raw main-peak temperature minus 8 to plus 3 degC; shared y range -8 to150 degC. Full traces enter all calculations.",
                           "transformations": manifest["method"], "claim_boundary": manifest["claim_boundary"]}
        path = args.diagnostic_dir / "figure_manifest.json"
        path.write_text(json.dumps(figure_manifest, indent=2) + "\n", encoding="utf-8")
        manifest["diagnostic_manifest"] = file_record(path)
    (args.output_dir / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for row in sorted(primary, key=lambda row: (row["heating_rate_K_min-1"], row["material"])):
        print(f"{row['heating_rate_K_min-1']:g} K/min {row['material']}: onset={row['onset_degC']:.3f}, "
              f"sensitivity=[{row['sensitivity_min_degC']:.3f}, {row['sensitivity_max_degC']:.3f}], "
              f"peak={row['peak_degC']:.3f}, raw flank samples={row['raw_10_to_90_percent_flank_samples']}")


if __name__ == "__main__":
    main()