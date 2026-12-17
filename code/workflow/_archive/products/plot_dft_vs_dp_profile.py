#!/usr/bin/env python3
"""Compare DP-NEB energies with DFT single points on the same geometries.

Each energy series is referenced to its own energy at the same initial geometry.
The samples do not establish a DFT transition state, minimum-energy path or barrier.

    python scripts/products/plot_dft_vs_dp_profile.py \
        --neb-profile data/heating/.../plots/cp2k_neb_profile_pe_800.csv \
        --neb-manifest data/heating/.../neb_pe_relax/neb_manifest.json \
        --output-dir figures/heating/ft_iter7/reacnet-si01-10fs/si_dft_vs_dp \
        --stem si_dft_vs_dp

The NEB manifest is checked against the profile before the plot is rendered.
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

from products.common import (  # noqa: E402
    A4_WIDTH_IN,
    apply_a4_style,
    atomic_write_json,
    repo_path,
    sha256_file,
)  # noqa: E402

COLORS = {
    "dp": "#4A90C4",
    "dft": "#C97A50",
    "member": "#999999",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neb-profile", type=Path, required=True)
    parser.add_argument("--neb-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", type=str, required=True)
    parser.add_argument("--height-in", type=float, default=3.0)
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def read(path: Path) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out: dict[str, np.ndarray] = {}
    for key in rows[0]:
        values = []
        for row in rows:
            text = row[key]
            try:
                values.append(float(text) if text not in ("", "None") else np.nan)
            except ValueError:
                values.append(np.nan)
        out[key] = np.array(values)
    return out


def check_band_source(profile: dict[str, np.ndarray], manifest: dict) -> None:
    """Reject mismatched bands and do not mislabel a climbing-image run."""

    if manifest["settings"]["climb"] is not False:
        raise ValueError("this figure requires an ordinary (non-climbing) DP-NEB band")
    cases = manifest["cases"]
    if len(cases) != 1 or not cases[0]["converged"]:
        raise ValueError("expected exactly one converged NEB case")
    reference = np.array([row["relative_energy_eV"] for row in cases[0]["profile"]])
    observed = profile["relative_energy_eV"]
    if len(reference) != len(observed) or not np.allclose(reference, observed, atol=1e-5, rtol=0):
        raise ValueError("the profile does not match the supplied NEB manifest")
    if not np.array_equal(profile["image"], np.arange(len(observed))):
        raise ValueError("profile images must be complete and in their original order")
    if not np.all(np.isfinite(profile["dft_relative_energy_eV"])):
        raise ValueError("DFT single-point values are missing")


def render(profile, height_in: float):
    import matplotlib.pyplot as plt

    apply_a4_style()
    figure, axis = plt.subplots(1, 1, figsize=(A4_WIDTH_IN, height_in))
    figure.subplots_adjust(left=0.075, right=0.985, bottom=0.235, top=0.90)

    images = np.asarray(profile["image"], dtype=float)
    lam = (images - images[0]) / (images[-1] - images[0])
    dp = np.asarray(profile["relative_energy_eV"], dtype=float)
    dft = np.asarray(profile["dft_relative_energy_eV"], dtype=float)
    ax = axis
    ax.plot(lam, dp, color=COLORS["dp"], marker="o", markersize=3.2, linewidth=1.2, zorder=3)
    ax.plot(lam, dft, color=COLORS["dft"], marker="s", markersize=3.0, linewidth=1.2, zorder=3)
    ax.set_xlim(-0.02, 1.02)
    top = float(np.nanmax(dft)) + 0.45
    ax.set_ylim(-0.35, top)
    ax.set_xticks([0, 0.5, 1.0])

    from matplotlib.ticker import MaxNLocator

    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel("normalized image index $i/(N-1)$")
    ax.set_ylabel("$\\Delta E$ from image 0 (eV)")

    # Both curves are flat and low across the left third, so direct labels sit there
    # without leaders and without a legend box. Positioning them from the data keeps
    # this correct if the profile changes.
    #
    # This criterion refers to DP relative energy, not all configurations in a basin.
    window = dp < 0.1
    valley = float(np.max(np.abs(dft[window] - dp[window])))
    n_window = int(window.sum())
    stacked = sorted(
        [("DFT on DP images (squares)", COLORS["dft"], float(np.nanmax(dft))),
         ("DP-NEB, non-climbing (circles)", COLORS["dp"], float(np.max(dp)))],
        key=lambda item: -item[2],
    )
    ax.text(
        0.04,
        top - 0.38,
        f"DP $\\Delta E < 0.1$ eV ({n_window} images):\nmaximum difference = {valley:.3f} eV",
        ha="left",
        va="top",
        color="#3F3F3F",
        linespacing=1.4,
    )
    for index, (label, colour, _peak) in enumerate(stacked, start=1):
        ax.text(0.04, top - 1.02 - 0.42 * index, label, color=colour, ha="left", va="center")

    ax.text(0.04, 0.43, "Distinct DFT endpoints and\nDFT barrier not established",
            color="#3F3F3F", ha="left", va="center", linespacing=1.3)

    # The bracket compares relative energies at the same final band geometry.
    ax.annotate(
        "",
        xy=(lam[-1], dft[-1]),
        xytext=(lam[-1], dp[-1]),
        arrowprops={
            "arrowstyle": "<->",
            "linewidth": 0.7,
            "color": COLORS["member"],
            "shrinkA": 0,
            "shrinkB": 0,
        },
        zorder=4,
    )
    ax.text(
        lam[-1] - 0.03,
        0.5 * (dp[-1] + dft[-1]),
        f"$\\Delta$ = {dft[-1] - dp[-1]:.2f} eV",
        color="#5E5E5E",
        ha="right",
        va="center",
    )
    return figure


def save_at_width(figure, stem: Path, target_width_in: float, dpi: int) -> dict:
    """Use an exact page-width canvas, adjusting the axes instead of cropping."""

    import matplotlib as mpl

    figure.set_size_inches(target_width_in, figure.get_size_inches()[1])
    margin_in = 0.028
    for _ in range(8):
        figure.canvas.draw()
        bbox = figure.get_tightbbox(figure.canvas.get_renderer())
        width, height = figure.get_size_inches()
        changes = (margin_in - bbox.x0, width - margin_in - bbox.x1,
                   margin_in - bbox.y0, height - margin_in - bbox.y1)
        if max(abs(value) for value in changes) < 0.002:
            break
        params = figure.subplotpars
        figure.subplots_adjust(left=params.left + changes[0] / width,
                               right=params.right + changes[1] / width,
                               bottom=params.bottom + changes[2] / height,
                               top=params.top + changes[3] / height)
    outputs = {}
    with mpl.rc_context({"savefig.bbox": None}):
        for suffix in ("pdf", "svg", "png"):
            path = stem.with_suffix(f".{suffix}")
            figure.savefig(path, format=suffix, dpi=dpi if suffix == "png" else None,
                           bbox_inches=None, facecolor="white")
            if suffix == "svg":
                path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
            outputs[suffix] = path
    return outputs


def save_qa_evidence(figure, png: Path, pixels: tuple[int, int], dpi: int) -> None:
    """Save the uncropped source and renderer-measured final text bounds."""

    import matplotlib as mpl
    from matplotlib.text import Text

    qa_dir = png.parent / "_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"savefig.bbox": None}):
        figure.savefig(qa_dir / "raw-render.png", dpi=dpi, bbox_inches=None, facecolor="white")
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    crop_left = 0.0
    crop_top = figure.get_size_inches()[1]
    hidden_ticks = set()
    for axis in figure.axes:
        for tick_axis in (axis.xaxis, axis.yaxis):
            lower, upper = sorted(tick_axis.get_view_interval())
            for tick in tick_axis.get_major_ticks() + tick_axis.get_minor_ticks():
                if not lower <= tick.get_loc() <= upper:
                    hidden_ticks.update((id(tick.label1), id(tick.label2)))
    records = []
    for index, artist in enumerate(figure.findobj(match=Text)):
        if id(artist) in hidden_ticks or not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer=renderer)
        if box.width <= 0 or box.height <= 0:
            continue
        records.append(
            {
                "id": f"text-{index}: {artist.get_text()}",
                "text_bbox_px": [
                    (box.x0 / figure.dpi - crop_left) * dpi,
                    (crop_top - box.y1 / figure.dpi) * dpi,
                    (box.x1 / figure.dpi - crop_left) * dpi,
                    (crop_top - box.y0 / figure.dpi) * dpi,
                ],
                "container_bbox_px": [0, 0, pixels[0], pixels[1]],
                "min_padding_px": 2,
                "font_name": artist.get_fontproperties().get_name(),
                "font_size_pt": float(artist.get_fontsize()),
            }
        )
    if any(r["font_name"] != "Arial" or abs(r["font_size_pt"] - 10.0) > 1e-8 for r in records):
        raise ValueError("every visible figure label must use Arial at 10 pt")
    atomic_write_json(
        qa_dir / "text_containment.json",
        {"panel": "single", "image": repo_path(png), "image_sha256": sha256_file(png),
         "records": records},
    )


def main() -> int:
    args = parse_args()
    import matplotlib.pyplot as plt
    from PIL import Image

    profile = read(args.neb_profile)
    neb_manifest = json.loads(args.neb_manifest.read_text(encoding="utf-8"))
    check_band_source(profile, neb_manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / args.stem

    figure = render(profile, args.height_in)
    outputs = save_at_width(figure, stem, A4_WIDTH_IN, args.dpi)

    with Image.open(outputs["png"]) as image:
        pixels = image.size
    save_qa_evidence(figure, outputs["png"], pixels, args.dpi)
    plt.close(figure)
    dp = np.asarray(profile["relative_energy_eV"], dtype=float)
    dft = np.asarray(profile["dft_relative_energy_eV"], dtype=float)
    peak = int(np.nanargmax(dft))
    window = dp < 0.1
    valley = float(np.max(np.abs(dft[window] - dp[window])))

    numbers = {
        "dp_max_image_relative_eV": round(float(np.max(dp[1:-1])), 4),
        "dp_max_image": int(np.argmax(dp[1:-1]) + 1),
        "dp_final_image_relative_eV": round(float(dp[-1]), 4),
        "dft_max_eV": round(float(dft[peak]), 4),
        "dft_max_image": peak,
        "dft_final_image_relative_eV": round(float(dft[-1]), 4),
        "dft_minus_dp_at_dp_max_eV": round(float(dft[np.argmax(dp)] - np.max(dp)), 4),
        "dft_minus_dp_at_max_eV": round(float(dft[peak] - dp[peak]), 4),
        "dft_minus_dp_at_final_image_eV": round(float(dft[-1] - dp[-1]), 4),
        "dft_minus_dp_below_0p1eV_max_eV": round(valley, 4),
        "dft_minus_dp_below_0p1eV_n_images": int(window.sum()),
        "n_images": int(len(dp)),
    }
    inputs = [
        {"role": "neb_profile", "path": repo_path(args.neb_profile), "sha256": sha256_file(args.neb_profile)},
        {"role": "neb_manifest", "path": repo_path(args.neb_manifest), "sha256": sha256_file(args.neb_manifest)},
        {"role": "plotter", "path": repo_path(Path(__file__)), "sha256": sha256_file(Path(__file__))},
    ]

    atomic_write_json(
        args.output_dir / "figure_manifest.json",
        {
            "schema": "pap-h2.figure-manifest/v1",
            "canonical_stem": args.stem,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "contract": {
                "scientific_claim": (
                    f"On {numbers['n_images']} geometries from one ordinary DP-NEB band, "
                    f"the maximum difference in relative energy is "
                    f"{numbers['dft_minus_dp_below_0p1eV_max_eV']:.4f} eV for the "
                    f"{numbers['dft_minus_dp_below_0p1eV_n_images']} images where the DP "
                    f"relative energy is below 0.1 eV. At the DP highest-energy image the "
                    f"difference is {numbers['dft_minus_dp_at_dp_max_eV']:.4f} eV and at "
                    f"the final image it is {numbers['dft_minus_dp_at_final_image_eV']:.4f} eV."
                ),
                "target_width": f"{A4_WIDTH_IN:.4f} in (210.0 mm, A4 width)",
                "text_profile": "Arial, 10 pt body and axes; 10 pt bold panel labels",
                "panels": {
                    "(single)": "band energy relative to the reactant, deep potential and periodic DFT single points on the same geometries",
                },
                "visual_mapping": {
                    "deep potential": f"{COLORS['dp']} solid with circles",
                    "periodic DFT": f"{COLORS['dft']} solid with squares",
                    "deviation": "relative-energy difference at the final sampled image",
                },
                "statistic": "one band, one site; no averaging and no error bars",
                "units": "eV; each method uses its own energy on the common initial geometry as zero",
                "allowed_transforms": "image index divided by N-1; line segments connect the unmodified sampled energies",
                "known_limitations": [
                    "the band was relaxed on the deep potential, with climbing image disabled; CP2K values are single points on those same geometries",
                    "the highest DFT sample is not a verified DFT transition state, minimum-energy path or barrier",
                    "the plotted endpoints are DP-relaxed geometries; the plot does not establish distinct DFT endpoint minima",
                    "one site in the experimental cell; no entropy, no zero-point correction",
                    "PBE + D3(BJ), DZVP-MOLOPT-SR-GTH; a hybrid functional or a different dispersion correction would change the absolute numbers",
                ],
            },
            "inputs": inputs,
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
            "qa": {"png_pixels": list(pixels), "png_dpi": args.dpi,
                   "target_width_mm": 210.0, "canvas_width_mm": figure.get_size_inches()[0] * 25.4,
                   "raster_width_mm_from_pixels": pixels[0] / args.dpi * 25.4,
                   "visible_text_font": "Arial", "visible_text_size_pt": 10.0,
                   "text_containment": "_qa/text_containment.json"},
            "claim_boundary": (
                "One DP-NEB band and DFT single points on its geometries, each referenced to image 0. "
                "The DFT samples do not establish a DFT minimum-energy path, barrier, transition state, "
                "free energy, or rate."
            ),
        },
    )
    print(json.dumps({"outputs": [str(p) for p in outputs.values()], "numbers": numbers}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

