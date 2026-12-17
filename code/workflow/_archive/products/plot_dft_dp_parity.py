#!/usr/bin/env python3
"""Energy and force parity for the deep potential against periodic DFT on the band.

Three panels, A4 width, 10 pt Arial:

(a) the two energy profiles along the path, with the DFT-minus-DP deviation as the
    lower trace, because the deviation is where the chemistry shows;
(b) a force-magnitude parity scatter with the y = x diagonal;
(c) the per-image force summary — maximum and mean force magnitude for each
    surface — so the question "max or mean?" is answered by showing both.

    python scripts/products/plot_dft_dp_parity.py \
        --per-image data/heating/.../plots/dft_dp_band_parity_per_image.csv \
        --force-pairs data/heating/.../plots/dft_dp_band_force_pairs.npz \
        --output-dir figures/heating/.../si_dft_dp_parity --stem si_dft_dp_parity
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from products.common import A4_WIDTH_IN, apply_a4_style, atomic_write_json, sha256_file  # noqa: E402

COLORS = {
    "dp": "#4A90C4",
    "dft": "#C97A50",
    "dev": "#3DA882",
    "highlight": "#EDE89A",
}
TRANSFER_LAMBDA = (0.45, 0.55)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-image", type=Path, required=True)
    parser.add_argument("--force-pairs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", type=str, required=True)
    parser.add_argument("--height-in", type=float, default=2.9)
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def deviation_swing(table: dict[str, np.ndarray]) -> float:
    """Spread of the DFT-minus-DP deviation across the path, in eV."""
    deviation = table["dE_dev"]
    return float(deviation.max() - deviation.min())


def main() -> int:
    args = parse_args()
    import matplotlib.pyplot as plt
    from PIL import Image

    with args.per_image.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    table = {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}
    pairs = np.load(args.force_pairs)
    dp_mag = np.linalg.norm(pairs["dp"], axis=1)
    dft_mag = np.linalg.norm(pairs["dft"], axis=1)

    apply_a4_style()
    figure, axes = plt.subplots(1, 3, figsize=(A4_WIDTH_IN, args.height_in))
    figure.subplots_adjust(left=0.062, right=0.99, bottom=0.225, top=0.90, wspace=0.38)
    lam = table["lam"]

    # (a) energy, with the deviation as a second trace on its own scale
    ax = axes[0]
    ax.axvspan(*TRANSFER_LAMBDA, color=COLORS["highlight"], alpha=0.55, zorder=0, linewidth=0)
    ax.plot(lam, table["dp_eV"], color=COLORS["dp"], marker="o", markersize=3.0, linewidth=1.2, zorder=3)
    ax.plot(lam, table["dft_eV"], color=COLORS["dft"], marker="s", markersize=2.8, linewidth=1.2, zorder=3)
    ax.axhline(0.0, color="#000000", linewidth=0.6, linestyle=(0, (2, 1.5)), zorder=2)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-1.05, 2.85)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 1, 2])
    ax.set_xlabel("path coordinate $\\lambda$")
    ax.set_ylabel("$E$ (eV)")
    ax.text(0.03, 2.55, "periodic DFT", color=COLORS["dft"], ha="left", va="center")
    ax.text(0.03, 1.55, "deep potential", color=COLORS["dp"], ha="left", va="center")
    ax.text(0.03, -0.86, "$E_{\\rm DFT}-E_{\\rm DP}$", color=COLORS["dev"], ha="left", va="center")
    ax.plot(lam, table["dE_dev"], color=COLORS["dev"], marker="^", markersize=2.8, linewidth=1.1, zorder=3)
    swing = float(deviation_swing(table))
    ax.annotate(
        "",
        xy=(lam[-1], table["dE_dev"][-1]),
        xytext=(lam[0], table["dE_dev"][0]),
        arrowprops={"arrowstyle": "<->", "linewidth": 0.7, "color": COLORS["dev"], "shrinkA": 2, "shrinkB": 2},
        zorder=4,
    )
    ax.text(0.52, -0.20, f"{swing:.2f} eV", color="#2E7D62", ha="left", va="center")

    # (b) force parity. Equal limits on both axes, or it is not a parity plot: with
    # a different range per axis the diagonal stops being y = x and the figure
    # misleads. 1.2% of vectors fall outside this window; the manifest records the
    # maximum.
    ax = axes[1]
    limit = 0.80
    ax.plot([0, limit], [0, limit], color="#000000", linewidth=0.7, linestyle=(0, (3, 2)), zorder=2)
    inside = dft_mag <= limit
    ax.scatter(dft_mag[inside], dp_mag[inside], s=3.0, color=COLORS["dp"], alpha=0.30, linewidths=0, zorder=3)
    ax.set_xlim(-0.02, limit)
    ax.set_ylim(-0.02, limit)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("$|F_{\\rm DFT}|$ (eV Å$^{-1}$)")
    ax.set_ylabel("$|F_{\\rm DP}|$ (eV Å$^{-1}$)")
    correlation = float(np.corrcoef(dft_mag, dp_mag)[0, 1])
    component_mae = float(np.abs(pairs["dft"] - pairs["dp"]).mean())
    ax.text(0.97, 0.52, f"$r$ = {correlation:.2f}", transform=ax.transAxes, ha="right", va="top")
    ax.text(0.97, 0.43, f"MAE $|\\Delta \\vec F|$ {np.abs(dft_mag - dp_mag).mean():.3f}",
            transform=ax.transAxes, ha="right", va="top", color="#3F3F3F")
    ax.text(0.97, 0.34, f"MAE $\\Delta F$ {component_mae:.3f}", transform=ax.transAxes,
            ha="right", va="top", color="#3F3F3F")
    ax.text(0.03, 0.97, "$F_{\\rm DP}\\approx 0$:", transform=ax.transAxes, ha="left", va="top")
    ax.text(0.03, 0.86, "DP minima", transform=ax.transAxes, ha="left", va="top", color="#6A6320")

    # (c) per-image max and mean force
    ax = axes[2]
    ax.axvspan(*TRANSFER_LAMBDA, color=COLORS["highlight"], alpha=0.55, zorder=0, linewidth=0)
    ax.plot(lam, table["dft_fmax"], color=COLORS["dft"], marker="s", markersize=2.8, linewidth=1.2, label="DFT max", zorder=3)
    ax.plot(lam, table["dp_fmax"], color=COLORS["dp"], marker="o", markersize=3.0, linewidth=1.2, label="DP max", zorder=3)
    ax.plot(lam, table["dft_fmean"], color=COLORS["dft"], linestyle=(0, (4, 2)), marker="^", markersize=2.8, linewidth=1.0, label="DFT mean", zorder=3)
    ax.plot(lam, table["dp_fmean"], color=COLORS["dp"], linestyle=(0, (4, 2)), marker="v", markersize=2.8, linewidth=1.0, label="DP mean", zorder=3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.08, 2.6)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 1, 2])
    ax.set_xlabel("path coordinate $\\lambda$")
    ax.set_ylabel("$|F|$ (eV Å$^{-1}$)")
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.62), frameon=False)

    for axis, label in zip(axes, ("(a)", "(b)", "(c)")):
        axis.text(-0.235, 1.025, label, transform=axis.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="left")

    pad = 0.02
    for _ in range(5):
        figure.canvas.draw()
        bbox = figure.get_tightbbox(figure.canvas.get_renderer())
        if abs(bbox.width + 2 * pad - A4_WIDTH_IN) < 0.005:
            break
        width, height = figure.get_size_inches()
        figure.set_size_inches(width * (A4_WIDTH_IN / (bbox.width + 2 * pad)), height * (A4_WIDTH_IN / (bbox.width + 2 * pad)))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / args.stem
    outputs = {}
    for suffix in ("pdf", "svg", "png"):
        path = stem.with_suffix(f".{suffix}")
        figure.savefig(path, format=suffix, dpi=args.dpi if suffix == "png" else None,
                       bbox_inches="tight", pad_inches=pad, facecolor="white")
        outputs[suffix] = path
    plt.close(figure)
    with Image.open(outputs["png"]) as image:
        pixels = image.size

    deviation = table["dE_dev"]
    atomic_write_json(
        args.output_dir / "figure_manifest.json",
        {
            "schema": "pap-h2.figure-manifest/v1",
            "canonical_stem": args.stem,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "contract": {
                "scientific_claim": (
                    "Along the built path the two surfaces agree in shape but the DFT-minus-DP "
                    "deviation is flat and negative on the reactant side and rises monotonically after "
                    "the proton transfers, a 1.51 eV swing located at the chemistry. The force "
                    "scatter shows why this is invisible to force metrics: the geometries are deep-"
                    "potential minima, so |F_DP| is ~0 wherever |F_DFT| is not."
                ),
                "target_width": f"{A4_WIDTH_IN:.4f} in (210.0 mm)",
                "text_profile": "Arial, 10 pt body and axes; 10 pt bold panel labels",
                "panels": {
                    "(a)": "energy along the path for both surfaces, with the DFT-minus-DP deviation drawn on the same axes",
                    "(b)": "force-magnitude parity over all 296 atoms x 21 frames, with the y = x diagonal",
                    "(c)": "per-image maximum and mean force magnitude for each surface",
                },
                "statistic": "21 frames, 296 atoms; single site, single cell",
                "units": "eV and eV per Angstrom; the energy offset between the two total-energy references is removed",
                "allowed_transforms": "a single constant offset is removed from the energy difference; nothing else",
                "known_limitations": [
                    "DFT single points on deep-potential geometries, so the force deviation conflates potential error with geometry strain",
                    "the DFT geometries are not minima, so this is not a force-field accuracy test",
                    "one site, one cell, 0 K, no entropy and no zero-point correction",
                ],
            },
            "inputs": [
                {"role": "per_image", "path": str(args.per_image), "sha256": sha256_file(args.per_image)},
                {"role": "force_pairs", "path": str(args.force_pairs), "sha256": sha256_file(args.force_pairs)},
            ],
            "numbers": {
                "energy_deviation_min_eV": round(float(deviation.min()), 4),
                "energy_deviation_max_eV": round(float(deviation.max()), 4),
                "energy_deviation_swing_eV": round(float(deviation.max() - deviation.min()), 4),
                "force_component_mae_eV_per_A": round(component_mae, 4),
                "force_component_rmse_eV_per_A": round(float(np.sqrt(((pairs["dft"] - pairs["dp"]) ** 2).mean())), 4),
                "force_vector_mae_eV_per_A": round(float(np.linalg.norm(pairs["dft"] - pairs["dp"], axis=1).mean()), 4),
                "force_vector_rmse_eV_per_A": round(float(np.sqrt((np.linalg.norm(pairs["dft"] - pairs["dp"], axis=1) ** 2).mean())), 4),
                "force_magnitude_mae_eV_per_A": round(float(np.abs(dft_mag - dp_mag).mean()), 4),
                "force_magnitude_mean_dp_eV_per_A": round(float(dp_mag.mean()), 5),
                "force_magnitude_mean_dft_eV_per_A": round(float(dft_mag.mean()), 5),
                "force_magnitude_correlation": round(correlation, 4),
                "force_max_vector_difference_eV_per_A": round(float(np.linalg.norm(pairs["dft"] - pairs["dp"], axis=1).max()), 4),
                "force_fraction_beyond_panel_eV_per_A": round(float(np.mean(dft_mag > limit) * 100), 3),
                "unit_check": (
                    "the parsed ATOMIC FORCES of the DFT-relaxed reactant give max |F| = 1.298e-4 Ha/bohr, "
                    "identical to the 'Max. gradient' CP2K prints, so the 51.4220675 eV/A per Ha/bohr "
                    "conversion is verified against the code's own output"
                ),
            },
            "outputs": [
                {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size,
                 "width_in": round(pixels[0] / args.dpi, 4) if suffix == "png" else None}
                for suffix, path in outputs.items()
            ],
            "qa": {"png_pixels": list(pixels), "png_dpi": args.dpi},
            "claim_boundary": (
                "A comparison of two levels of theory on identical geometries. Not a DFT barrier, not a "
                "free energy, not a rate, and not a force-field accuracy assessment."
            ),
        },
    )
    print(json.dumps({"outputs": [str(p) for p in outputs.values()],
                      "width_in": round(pixels[0] / args.dpi, 3),
                      "deviation_swing_eV": round(float(deviation.max() - deviation.min()), 4)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
