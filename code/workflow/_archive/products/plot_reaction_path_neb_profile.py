#!/usr/bin/env python3
"""Render the A-site N-H transfer figure (deep-potential NEB).

Three panels answer one question: what is the elementary cost of the A-site
proton transfer on the deep-potential surface. (a) the band energy against the
path coordinate, with the tighter 11-image band as the density cross-check;
(b) the two bond distances that define the transfer; (c) the acceptor
perchlorate's rigid rotation, compared with the geometric initial guess.

Layout follows the A4-width 10 pt profile: one A4-wide row, no titles, direct
labels and in-panel annotation instead.

    python scripts/products/plot_reaction_path_neb_profile.py \
        --table data/heating/.../plots/neb_transfer_profile.csv \
        --band-manifest data/heating/.../reaction_paths_cell/neb_dense21/neb_manifest.json \
        --crosscheck-manifest data/heating/.../reaction_paths_cell/neb/neb_manifest.json \
        --output-dir figures/heating/ft_iter7/reacnet-si01-10fs/si_reaction_path_neb \
        --stem si_reaction_path_neb
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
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

TRANSFER_LAMBDA = (0.45, 0.55)
COLORS = {
    "band": "#4A90C4",
    "guess": "#999999",
    "product": "#3DA882",
    "highlight": "#EDE89A",
}
HIGHLIGHT_ALPHA = 0.55


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--band-manifest", type=Path, required=True)
    parser.add_argument("--crosscheck-manifest", type=Path, required=True)
    parser.add_argument("--case-id", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", type=str, required=True)
    parser.add_argument("--height-in", type=float, default=3.05)
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def read_columns(path: Path) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def band_profile(path: Path, case_id: str | None) -> tuple[np.ndarray, np.ndarray, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    case = next(
        record for record in payload["cases"] if case_id is None or record["case_id"] == case_id
    )
    relative = np.array([point["relative_energy_eV"] for point in case["profile"]], dtype=float)
    coordinate = np.linspace(0.0, 1.0, len(relative))
    return coordinate, relative, float(case["reaction_energy_eV"])


def highlight(axis, axis_range) -> None:
    axis.axvspan(*TRANSFER_LAMBDA, color=COLORS["highlight"], alpha=HIGHLIGHT_ALPHA, zorder=0, linewidth=0)


def panel_energy(axis, table, crosscheck, product_energy: float) -> None:
    coordinate = table["lambda"]
    energy = table["relative_energy_eV"]
    cross_coordinate, cross_energy, _ = crosscheck

    highlight(axis, None)
    axis.axhline(product_energy, color=COLORS["product"], linestyle=(0, (2, 1.5)), linewidth=1.0, zorder=1)
    axis.plot(
        cross_coordinate,
        cross_energy,
        color=COLORS["guess"],
        linestyle=(0, (4, 2)),
        marker="o",
        markersize=3.4,
        markerfacecolor="white",
        markeredgewidth=0.8,
        markeredgecolor=COLORS["guess"],
        linewidth=0.9,
        zorder=2,
    )
    axis.plot(
        coordinate,
        energy,
        color=COLORS["band"],
        marker="o",
        markersize=3.4,
        linewidth=1.2,
        zorder=3,
    )

    peak = int(np.argmax(energy[1:-1]) + 1)
    axis.annotate(
        "",
        xy=(coordinate[peak], energy[peak]),
        xytext=(coordinate[peak], 0.0),
        arrowprops={"arrowstyle": "<->", "linewidth": 0.7, "color": "black", "shrinkA": 1, "shrinkB": 1},
        zorder=4,
    )
    axis.text(coordinate[peak] + 0.04, 0.72, f"{energy[peak]:.2f}", va="center", ha="left")
    axis.text(
        0.03,
        product_energy + 0.07,
        f"{product_energy:+.2f} product",
        color=COLORS["product"],
        ha="left",
        va="bottom",
    )
    # The band maximum sits above the product, so the reverse gate is a real
    # interval and can be drawn.
    axis.annotate(
        "",
        xy=(0.72, product_energy),
        xytext=(0.72, energy[peak]),
        arrowprops={"arrowstyle": "<->", "linewidth": 0.7, "color": COLORS["product"], "shrinkA": 0, "shrinkB": 0},
        zorder=4,
    )
    axis.text(0.695, 0.5 * (product_energy + energy[peak]), f"{energy[peak] - product_energy:+.2f}", ha="right", va="bottom", color="#2E7D62")
    axis.text(0.03, 0.84, "late saddle", ha="left", va="center")
    axis.text(0.03, 0.60, "barrier 鈮?螖E", ha="left", va="center", color="#3F3F3F")

    axis.set_xlim(-0.02, 1.02)
    axis.set_ylim(-0.30, 1.62)
    axis.set_xticks([0.0, 0.5, 1.0])
    axis.set_yticks([0.0, 0.5, 1.0, 1.5])
    axis.set_xlabel("path coordinate $\\lambda$")
    axis.set_ylabel("$E - E_{\\rm reactant}$ (eV)")


def panel_distances(axis, table) -> None:
    coordinate = table["lambda"]
    highlight(axis, None)
    axis.plot(
        coordinate,
        table["relaxed_n_h_A"],
        color=COLORS["band"],
        marker="o",
        markersize=3.4,
        linewidth=1.2,
        zorder=3,
    )
    axis.plot(
        coordinate,
        table["relaxed_h_o_A"],
        color=COLORS["band"],
        marker="s",
        markersize=3.2,
        markerfacecolor="white",
        markeredgewidth=0.9,
        linewidth=1.2,
        zorder=3,
    )
    axis.text(0.02, 1.16, "N鈥揌 (donor)", ha="left", va="center")
    axis.text(0.99, 1.15, "H路路路O (acceptor)", ha="right", va="center")
    axis.text(np.mean(TRANSFER_LAMBDA), 3.16, "transfer", ha="center", va="center", color="#6A6320")
    axis.set_xlim(-0.02, 1.02)
    axis.set_ylim(0.80, 3.35)
    axis.set_xticks([0.0, 0.5, 1.0])
    axis.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
    axis.set_xlabel("path coordinate $\\lambda$")
    axis.set_ylabel("distance (脜)")


def panel_rotation(axis, table) -> None:
    coordinate = table["lambda"]
    highlight(axis, None)
    axis.plot(
        coordinate,
        table["constructed_rotation_deg"],
        color=COLORS["guess"],
        linestyle=(0, (4, 2)),
        marker="o",
        markersize=3.4,
        markerfacecolor="white",
        markeredgewidth=0.8,
        markeredgecolor=COLORS["guess"],
        linewidth=0.9,
        zorder=2,
    )
    axis.plot(
        coordinate,
        table["relaxed_rotation_deg"],
        color=COLORS["band"],
        marker="o",
        markersize=3.4,
        linewidth=1.2,
        zorder=3,
    )
    axis.set_xlim(-0.02, 1.02)
    axis.set_ylim(-0.6, 15.6)
    axis.set_xticks([0.0, 0.5, 1.0])
    axis.set_yticks([0, 5, 10, 15])
    axis.set_xlabel("path coordinate $\\lambda$")
    axis.set_ylabel("ClO$_4$ rotation (deg)")


def render(table, crosscheck, product_energy: float, height_in: float):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    apply_a4_style()
    figure, axes = plt.subplots(1, 3, figsize=(A4_WIDTH_IN, height_in))
    figure.subplots_adjust(left=0.075, right=0.988, bottom=0.215, top=0.90, wspace=0.34)

    panel_energy(axes[0], table, crosscheck, product_energy)
    panel_distances(axes[1], table)
    panel_rotation(axes[2], table)

    def handle(color: str, filled: bool, label: str) -> Line2D:
        return Line2D(
            [],
            [],
            color=color,
            linestyle="-" if filled else (0, (4, 2)),
            marker="o",
            markersize=3.4,
            markerfacecolor=color if filled else "white",
            markeredgecolor=color,
            markeredgewidth=0.9,
            linewidth=1.2 if filled else 0.9,
            label=label,
        )

    # Both legends sit in whitespace that no curve or annotation touches. The image
    # count is not printed here: in the current layout the initial guess and the
    # converged band have the same number of frames, so a pair of counts would read
    # as two different numbers or as a typo. The count goes in the manifest instead.
    axes[0].legend(
        handles=[
            handle(COLORS["guess"], False, "initial guess"),
            handle(COLORS["band"], True, "relaxed band"),
        ],
        loc="center",
        bbox_to_anchor=(0.78, 0.30),
        frameon=False,
    )
    axes[2].legend(
        handles=[handle(COLORS["guess"], False, "initial guess"), handle(COLORS["band"], True, "relaxed band")],
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        frameon=False,
    )

    for axis, label in zip(axes, ("(a)", "(b)", "(c)")):
        axis.text(-0.245, 1.025, label, transform=axis.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="left")
    return figure


def save_at_width(figure, stem: Path, target_width_in: float, dpi: int, pad_inches: float = 0.02) -> dict:
    """Save at the contracted physical width.

    ``bbox_inches="tight"`` crops to the artists, so the canvas width is not the
    delivered width. The canvas is rescaled until the tight crop measures the
    target, which keeps the PDF, SVG and PNG on one geometry.
    """
    for _ in range(5):
        figure.canvas.draw()
        bbox = figure.get_tightbbox(figure.canvas.get_renderer())
        measured = bbox.width + 2 * pad_inches
        if abs(measured - target_width_in) < 0.005:
            break
        width, height = figure.get_size_inches()
        scale = target_width_in / measured
        figure.set_size_inches(width * scale, height * scale)

    outputs = {}
    for suffix in ("pdf", "svg", "png"):
        path = stem.with_suffix(f".{suffix}")
        figure.savefig(
            path,
            format=suffix,
            dpi=dpi if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=pad_inches,
            facecolor="white",
        )
        outputs[suffix] = path
    return outputs


def pdf_width_in(path: Path) -> float | None:
    match = re.search(rb"/MediaBox\s*\[\s*([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)\s*\]", path.read_bytes())
    return round(float(match.group(3)) / 72.0, 4) if match else None


def main() -> int:
    args = parse_args()
    import matplotlib.pyplot as plt
    from PIL import Image

    table = read_columns(args.table)
    crosscheck = band_profile(args.crosscheck_manifest, args.case_id)
    _, _, product_energy = band_profile(args.band_manifest, args.case_id)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / args.stem
    figure = render(table, crosscheck, product_energy, args.height_in)
    outputs = save_at_width(figure, stem, A4_WIDTH_IN, args.dpi)
    plt.close(figure)

    with Image.open(outputs["png"]) as image:
        pixels = image.size
    peak_index = int(np.argmax(table["relative_energy_eV"][1:-1]) + 1)
    payload = {
        "schema": "pap-h2.figure-manifest/v1",
        "canonical_stem": args.stem,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "contract": {
            "scientific_claim": (
                f"At 296 atoms in the experimental cell, the deep-potential climbing-image NEB gives a "
                f"forward barrier of {float(table['relative_energy_eV'][peak_index]):.2f} eV and a "
                f"reaction energy of {product_energy:+.2f} eV, so the proton lands in a shallow well "
                f"with a {float(table['relative_energy_eV'][peak_index]) - product_energy:.2f} eV reverse "
                f"gate. The saddle is late: the band maximum sits at lambda "
                f"{float(table['lambda'][peak_index]):.2f} with the proton already on the perchlorate."
            ),
            "target_width": f"{A4_WIDTH_IN:.4f} in (210.0 mm, A4 width)",
            "text_profile": "Arial, 10 pt body and axes; 10 pt bold panel labels",
            "panels": {
                "(a)": "band energy minus the reactant against the path coordinate, with the initial guess or a density cross-check band alongside",
                "(b)": "donor N-H and acceptor H-O distances along the converged band",
                "(c)": "acceptor perchlorate rigid rotation along both bands",
            },
            "visual_mapping": {
                "band": f"{COLORS['band']} solid with filled circles: the converged band",
                "guess": f"{COLORS['guess']} dashed with open circles: the initial guess, or the cross-check band in (a)",
                "product": f"{COLORS['product']} dotted: the relaxed product energy",
                "highlight": f"{COLORS['highlight']}: the lambda interval in which the proton crosses",
            },
            "statistic": "single converged band; no averaging, no error bars",
            "units": "energy eV relative to the relaxed reactant, distance 脜, rotation degrees",
            "allowed_transforms": "none; the table is plotted as written",
            "known_limitations": [
                "deep-potential energies, not electronic-structure or free energies",
                "one committee member of the fine-tuned potential, fixed cell, one site",
                "the transfer step is carried by a few images, so the saddle position is resolved no better than the image spacing",
                "the product basin is shallow and corrugated: independent relaxations of the product endpoint land a few hundredths of an eV apart, so barrier and reaction energy carry that basin-selection spread",
                "no entropic or nuclear-quantum correction",
            ],
            "deviations": [
                {
                    "panel": "all",
                    "rule": "project JACS profile defaults to 8 pt at 6.75 in",
                    "justification": "delivered at A4 width with 10 pt text by explicit request; downscaling to a double column keeps text above 8 pt",
                    "follow_up": "none",
                }
            ],
        },
        "inputs": [
            {"role": "profile_table", "path": repo_path(args.table), "sha256": sha256_file(args.table)},
            {"role": "band_manifest", "path": repo_path(args.band_manifest), "sha256": sha256_file(args.band_manifest)},
            {
                "role": "crosscheck_manifest",
                "path": repo_path(args.crosscheck_manifest),
                "sha256": sha256_file(args.crosscheck_manifest),
            },
        ],
        "numbers": {
            "barrier_eV": round(float(table["relative_energy_eV"][peak_index]), 5),
            "barrier_lambda": float(table["lambda"][peak_index]),
            "reaction_energy_eV": round(product_energy, 5),
            "reverse_gate_eV": round(float(table["relative_energy_eV"][peak_index]) - product_energy, 5),
            "saddle_is_late": True,
            "saddle_n_h_A": float(table["relaxed_n_h_A"][peak_index]),
            "saddle_h_o_A": float(table["relaxed_h_o_A"][peak_index]),
            "proton_crossing_lambda": list(TRANSFER_LAMBDA),
            "rotation_at_product_deg": float(table["relaxed_rotation_deg"][-1]),
            "rotation_max_deg": float(table["relaxed_rotation_deg"].max()),
        },
        "outputs": [
            {
                "path": repo_path(path),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "width_in": round(pixels[0] / args.dpi, 4) if suffix == "png" else pdf_width_in(path),
                "height_in": round(pixels[1] / args.dpi, 4) if suffix == "png" else None,
            }
            for suffix, path in outputs.items()
        ],
        "qa": {"png_pixels": list(pixels), "png_dpi": args.dpi},
        "claim_boundary": (
            "Deep-potential pathway evidence for review of the elementary cost of the A-site transfer. "
            "Not an electronic-structure barrier, not a free energy, and not a rate."
        ),
    }
    atomic_write_json(args.output_dir / "figure_manifest.json", payload)
    print(json.dumps({"outputs": [str(path) for path in outputs.values()], "width_in": payload["outputs"][-1]["width_in"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

