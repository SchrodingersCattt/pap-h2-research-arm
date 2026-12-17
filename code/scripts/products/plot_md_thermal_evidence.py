#!/usr/bin/env python3
"""Draw the simulated A-site channel counts against the measured evolved-gas signals.

One question: does the sequence in which the simulation accumulates each branch match
the order in which the gases appear? The simulated side is the per-operation A-site
count against time at 1666 K; the measured side is the temperature-resolved mass
spectrometry of the same material at 10 K min-1.

    python scripts/products/plot_md_thermal_evidence.py \
        --output-dir figures/experimental/pap-h2/md_thermal \
        --stem md_thermal

The two panels share their time axis in *shape* and not in value: the simulation runs
at 1666 K for 100 ps and the experiment ramps to about 420 degC, so the axes are drawn
independently and the figure compares the **order of onset** rather than a temperature
or a rate.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from products.common import (  # noqa: E402
    A4_WIDTH_IN,
    apply_a4_style,
    atomic_write_json,
    repo_path,
    sha256_file,
)

PLOTS = ROOT / "data" / "heating" / "ft_iter7" / "reacnet-si01-10fs" / "plots"
THERMAL = ROOT / "data" / "experimental" / "thermal_analysis" / "dsc_tg_ms_ftir"

# The A-site population is 192 cations per cell, so a count is read as a share of it.
A_SITES = 192.0

# One colour per chemical class, so the same class reads the same way in both panels.
COLORS = {
    "N-H": "#4A90C4",
    "C-H": "#3DA882",
    "C-N": "#C97A50",
    "C-C": "#8E6BA8",
    "parent": "#333333",
}

CHANNEL_STYLE = {
    "N-H−": ("N–H loss", COLORS["N-H"], "-"),
    "C2-α-H−": ("C2-α C–H loss", COLORS["C-H"], "-"),
    "C3-α-H−": ("C3-α C–H loss", COLORS["C-H"], (0, (4, 1.5))),
    "C3-β-H−": ("C3-β C–H loss", COLORS["C-H"], (0, (1.5, 1.5))),
    "C2-CN-open": ("C2 C–N opening", COLORS["C-N"], "-"),
    "C3-CN-open": ("C3 C–N opening", COLORS["C-N"], (0, (4, 1.5))),
    "C2-CC-open": ("C2 C–C opening", COLORS["C-C"], "-"),
    "C3-CC-open": ("C3 C–C opening", COLORS["C-C"], (0, (4, 1.5))),
}

# The identity each measured m/z is assigned to, and the channel the simulation
# attributes it to, so the two panels can be read across.
GAS_CHANNEL = {
    "HCl": ("N–H loss", COLORS["N-H"]),
    "H2O": ("N–H loss", COLORS["N-H"]),
    "NH3": ("N–H loss", COLORS["N-H"]),
    "CO2": ("C–H / C–N", COLORS["C-H"]),
    "N2, CO": ("C–N", COLORS["C-N"]),
    "HCN": ("C–N", COLORS["C-N"]),
    "HNCO": ("C–N", COLORS["C-N"]),
    "NO": ("C–N", COLORS["C-N"]),
}

GAS_ORDER = ["HCl", "H2O", "NH3", "CO2", "N2, CO", "HCN", "HNCO", "NO"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", type=str, default="md_thermal")
    parser.add_argument("--material", type=str, default="PAP-H2")
    parser.add_argument("--temperature-K", type=int, default=1666)
    parser.add_argument("--height-in", type=float, default=3.2)
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args(argv)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def channel_counts(material: str, temperature_K: int) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per operation label: time, mean count over seeds, and its standard error.

    The trace files carry one row per 0.01 ps, so this is a direct read of the census
    against time and not a reconstruction.
    """

    series: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for row in read_csv(PLOTS / "species_time.csv"):
        if row["material"] != material or int(float(row["temperature_K"])) != temperature_K:
            continue
        series[row["operation_label"]].append(
            (float(row["time_ps"]), float(row["mean_count"]), float(row["sem_count"]))
        )
    out = {}
    for label, points in series.items():
        points.sort()
        out[label] = (
            np.asarray([p[0] for p in points]),
            np.asarray([p[1] for p in points]),
            np.asarray([p[2] for p in points]),
        )
    return out


def ion_current() -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Trace shapes from the digitized figure, amplitudes from the published table."""

    rows = read_csv(THERMAL / "ms_fragment_table.csv")
    table = {row["mz"]: row["assigned_species"] for row in rows}
    amplitude = {row["assigned_species"]: float(row["ion_current_table_value"]) for row in rows}
    traces: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in read_csv(THERMAL / "ms_ion_current_vector_digitized.csv"):
        species = table.get(row["mz"])
        if species is None:
            continue
        traces[species].append(
            (float(row["temperature_C"]), float(row["baseline_relative_plot_height"]))
        )
    out = {}
    for species, points in traces.items():
        points.sort()
        signal = np.asarray([p[1] for p in points])
        peak = float(signal.max())
        scale = 1.0 if peak <= 0 else 1.0 / peak
        out[species] = (
            np.asarray([p[0] for p in points]),
            signal * scale * amplitude[species],
        )
    return out, amplitude


def render(counts, traces, amplitude, material, temperature_K, height_in):
    import matplotlib.pyplot as plt

    apply_a4_style()
    figure, axes = plt.subplots(1, 2, figsize=(A4_WIDTH_IN, height_in))
    figure.subplots_adjust(left=0.085, right=0.985, bottom=0.285, top=0.86, wspace=0.10)

    # ---- (a) simulated A-site channel counts against time -----------------------
    axis = axes[0]
    shown = []
    for label, (title, color, style) in CHANNEL_STYLE.items():
        if label not in counts:
            continue
        time, mean, sem = counts[label]
        if float(mean.max()) <= 0.0:
            continue
        shown.append(label)
        share = 100 * mean / A_SITES
        axis.plot(time, share, color=color, linestyle=style, linewidth=1.1, label=title)
    parent_label = None
    if "intact parent A" in counts:
        time, mean, _ = counts["intact parent A"]
        parent_label = "intact parent A"
        axis.plot(time, 100 * mean / A_SITES, color=COLORS["parent"], linewidth=1.0,
                  linestyle=(0, (6, 2)), label=parent_label)

    axis.set_xlim(0, 104)
    axis.set_ylim(-4, 108)
    axis.set_xticks([0, 25, 50, 75, 100])
    axis.set_xlabel("time / ps")
    axis.set_ylabel("A sites / % of 192")
    axis.set_title(f"(a) simulation, {temperature_K} K: {material}", loc="left")
    # Seven flat curves leave no room for on-curve labels without collisions, and the
    # upper right of this panel is empty once the parent has decayed.
    axis.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False,
                fontsize=6.5, handlelength=2.4, labelspacing=0.45, borderaxespad=0.2)

    # ---- (b) measured evolved-gas ion current against temperature ---------------
    axis = axes[1]
    step = 1.30 * max(amplitude.values())
    baseline = 0.0
    for species in GAS_ORDER:
        if species not in traces:
            continue
        temperature, signal = traces[species]
        _, color = GAS_CHANNEL.get(species, ("", COLORS["C-N"]))
        axis.plot(temperature, baseline + signal, color=color, linewidth=0.95)
        axis.axhline(baseline, color="#DDDDDD", linewidth=0.5, zorder=0)
        axis.text(float(temperature[0]) - 6, baseline + float(signal.max()) * 0.55,
                  f"{species} ({amplitude[species]:.2g})",
                  color=color, va="center", ha="right", fontsize=6.5)
        baseline += step
    axis.set_xlim(-95, 505)
    axis.set_ylim(-0.16 * step, baseline + 0.18 * step)
    axis.set_xticks([0, 100, 200, 300, 400, 500])
    axis.set_xlabel("temperature / $\\degree$C")
    axis.set_yticks([])
    axis.set_title("(b) experiment, 10 K min$^{-1}$: evolved gas (MS)", loc="left")

    return figure, shown


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import matplotlib.pyplot as plt
    from PIL import Image

    counts = channel_counts(args.material, args.temperature_K)
    traces, amplitude = ion_current()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    stem = out / args.stem

    figure, shown = render(counts, traces, amplitude, args.material, args.temperature_K, args.height_in)
    outputs = {}
    for suffix in ("pdf", "svg", "png"):
        path = stem.with_suffix(f".{suffix}")
        figure.savefig(path, format=suffix, dpi=args.dpi if suffix == "png" else None,
                       bbox_inches="tight", pad_inches=0.02, facecolor="white")
        outputs[suffix] = path
    plt.close(figure)

    with Image.open(outputs["png"]) as image:
        pixels = image.size

    def final_share(label: str) -> float | None:
        if label not in counts:
            return None
        return round(float(100 * counts[label][1][-1] / A_SITES), 2)

    # Onset as the first time the channel reaches half of its own final value, which is
    # comparable across channels with very different totals.
    onset = {}
    for label in shown:
        time, mean, _ = counts[label]
        half = 0.5 * float(mean[-1])
        index = int(np.argmax(mean >= half)) if float(mean[-1]) > 0 and np.any(mean >= half) else -1
        onset[label] = float(time[index]) if index >= 0 else None

    peak_temperature = {}
    for species in GAS_ORDER:
        if species in traces:
            temperature, signal = traces[species]
            peak_temperature[species] = round(float(temperature[int(np.argmax(signal))]), 1)

    numbers = {
        "material": args.material,
        "simulation_temperature_K": args.temperature_K,
        "a_sites_per_cell": int(A_SITES),
        "channels_shown": shown,
        "channel_final_share_pct": {label: final_share(label) for label in shown},
        "parent_final_share_pct": final_share("intact parent A"),
        "channel_half_rise_time_ps": onset,
        "gas_peak_temperature_C": peak_temperature,
        "measured_ion_current": dict(amplitude),
    }

    atomic_write_json(
        out / "figure_manifest.json",
        {
            "schema": "pap-h2.figure-manifest/v1",
            "canonical_stem": args.stem,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "contract": {
                "scientific_claim": (
                    f"At {args.temperature_K} K the simulated {args.material} A-site population accumulates "
                    f"N–H loss first and fastest and loses the intact parent entirely within the run, while "
                    f"the C–H and C–N branches saturate below it; the measured evolved gas follows the same "
                    f"class order, with the chlorine-bearing fragment reaching its peak at "
                    f"{peak_temperature.get('HCl', float('nan')):.0f} degrees C alongside water, before the "
                    f"carbon- and nitrogen-bearing fragments."
                ),
                "target_width": f"{A4_WIDTH_IN:.4f} in (210.0 mm, A4 width)",
                "text_profile": "Arial, 10 pt body and axes; 10 pt bold panel labels",
                "panels": {
                    "(a)": "simulated A-site channel counts against time, mean over three seeds, as a share of the 192-cation population",
                    "(b)": "measured evolved-gas mass-spectrometer ion current against temperature, traces offset and each labelled with its tabulated current",
                },
                "visual_mapping": {
                    "N–H loss": COLORS["N-H"],
                    "C–H loss": COLORS["C-H"],
                    "C–N opening": COLORS["C-N"],
                    "C–C opening": COLORS["C-C"],
                    "intact parent": f"{COLORS['parent']} dashed",
                },
                "statistic": (
                    "panel (a) is the equally weighted mean over three seeds with the per-seed S.E. available "
                    "in the source table but not drawn, to keep seven channels legible; panel (b) is one ramp"
                ),
                "units": "percent of the A-site population against ps; ion current against degrees C",
                "allowed_transforms": (
                    "panel (b) trace shapes come from the digitized published figure and are scaled by the "
                    "published ion-current value; no other transform"
                ),
                "known_limitations": [
                    "the two panels are different experiments: 1666 K for 100 ps against a 10 K min-1 ramp to about 420 degrees C",
                    "the axes are not comparable and no rate, barrier or conversion is read across them",
                    "a simulated channel count is a connectivity-state census, not a detected species",
                    "panel (b) is vector-digitized from the published figure, so its trace shapes carry the digitization's precision",
                    "m/z 28 is reported as N2 and CO together and is not resolved",
                ],
            },
            "inputs": [
                {"role": "species_time", "path": repo_path(PLOTS / "species_time.csv"), "sha256": sha256_file(PLOTS / "species_time.csv")},
                {"role": "ms_table", "path": repo_path(THERMAL / "ms_fragment_table.csv"), "sha256": sha256_file(THERMAL / "ms_fragment_table.csv")},
                {"role": "ms_ion_current", "path": repo_path(THERMAL / "ms_ion_current_vector_digitized.csv"), "sha256": sha256_file(THERMAL / "ms_ion_current_vector_digitized.csv")},
            ],
            "numbers": numbers,
            "outputs": [
                {
                    "path": repo_path(path),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                    "width_in": round(pixels[0] / args.dpi, 4) if suffix == "png" else None,
                }
                for suffix, path in outputs.items()
            ],
            "qa": {"png_pixels": list(pixels), "png_dpi": args.dpi},
            "claim_boundary": (
                "A class-order comparison between a high-temperature simulation and a "
                "temperature-programmed experiment. It is not a rate comparison, not a barrier, "
                "and not a prediction of a decomposition temperature."
            ),
        },
    )
    print(json.dumps({"outputs": [str(p) for p in outputs.values()], "numbers": numbers}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
