#!/usr/bin/env python3
"""DP-NEB energies and DFT single points for the production-density O112 path.

The left panel is one ordinary 23-image deep-potential band. The right panel is
the C–N stretch on the same cell, with the deep-potential scan drawn in full and
DFT single points only where they were evaluated. Neither panel is a DFT
minimum-energy path or a transition state.

    python scripts/products/plot_dft_neb_o112_profile.py \
        --neb-profile data/heating/ft_iter7/reacnet-si01-10fs/dft_neb_o112/nh_md_neb_sp.csv \
        --cn-short-dp data/heating/.../cn_short_dp_profile.csv \
        --cn-long-dp data/heating/.../cn_long_dp_profile.csv \
        --cn-short-dft data/heating/.../cn_short_compare.csv \
        --cn-long-dft data/heating/.../cn_long_compare.csv \
        --output-dir figures/heating/ft_iter7/reacnet-si01-10fs/si_dft_vs_dp \
        --stem si_dft_vs_dp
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

from products.common import A4_WIDTH_IN, apply_a4_style, atomic_write_json, repo_path, sha256_file  # noqa: E402
from products.plot_dft_vs_dp_profile import save_at_width, save_qa_evidence  # noqa: E402

COLORS = {"dp": "#4A90C4", "dft": "#C97A50"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neb-profile", type=Path, required=True)
    parser.add_argument("--cn-short-dp", type=Path, required=True)
    parser.add_argument("--cn-long-dp", type=Path, required=True)
    parser.add_argument("--cn-short-dft", type=Path, required=True)
    parser.add_argument("--cn-long-dft", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", type=str, required=True)
    parser.add_argument("--height-in", type=float, default=3.55)
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def column(rows: list[dict[str, str]], key: str) -> np.ndarray:
    values = []
    for row in rows:
        text = row[key]
        values.append(float(text) if text not in ("", "None") else np.nan)
    return np.asarray(values, dtype=float)


def require_complete(rows: list[dict[str, str]], key: str, expected: int, label: str) -> np.ndarray:
    values = column(rows, key)
    if len(values) != expected or not np.all(np.isfinite(values)):
        raise SystemExit(f"{label} needs {expected} finite {key} values, got {len(values)}")
    return values


def render(neb_rows, short_dp, long_dp, short_dft, long_dft, height_in: float):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    apply_a4_style()
    figure, axes = plt.subplots(1, 2, figsize=(A4_WIDTH_IN, height_in))
    figure.subplots_adjust(left=0.07, right=0.985, bottom=0.18, top=0.90, wspace=0.28)

    images = column(neb_rows, "image")
    dp = column(neb_rows, "relative_energy_eV")
    dft = column(neb_rows, "dft_relative_energy_eV")
    lam = (images - images[0]) / (images[-1] - images[0])
    left = axes[0]
    left.plot(lam, dp, color=COLORS["dp"], marker="o", markersize=3.2, linewidth=1.2, label="DP-NEB", zorder=3)
    left.plot(lam, dft, color=COLORS["dft"], marker="s", markersize=3.0, linewidth=1.2, label="DFT single point", zorder=3)
    left.set_xlim(-0.02, 1.02)
    left.set_ylim(-0.25, max(float(np.nanmax(dft)), float(np.nanmax(dp))) + 0.55)
    left.set_xticks([0, 0.5, 1.0])
    left.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    left.set_xlabel("image index $i/(N-1)$")
    left.set_ylabel("$\\Delta E$ from image 0 (eV)")
    left.legend(frameon=False, loc="upper left", borderaxespad=0.2, handlelength=1.6)
    left.text(-0.16, 1.04, "(a)", transform=left.transAxes, fontweight="bold", ha="left", va="bottom")

    right = axes[1]
    right.plot(column(short_dp, "achieved_A"), column(short_dp, "relative_eV"),
               color=COLORS["dp"], marker="o", markersize=3.2, linewidth=1.2, label="C2–N, DP", zorder=3)
    right.plot(column(long_dp, "achieved_A"), column(long_dp, "relative_eV"),
               color=COLORS["dp"], marker="o", markersize=3.2, linewidth=1.2, linestyle="--", label="C3–N, DP", zorder=3)
    right.plot(column(short_dft, "coordinate_A"), column(short_dft, "dft_relative_eV"),
               color=COLORS["dft"], marker="s", markersize=3.4, linewidth=1.2, label="C2–N, DFT", zorder=4)
    right.plot(column(long_dft, "coordinate_A"), column(long_dft, "dft_relative_eV"),
               color=COLORS["dft"], marker="s", markersize=3.4, linewidth=1.2, linestyle="--", label="C3–N, DFT", zorder=4)
    right.set_xlim(1.45, 2.95)
    right.set_ylim(-0.25, float(np.nanmax(column(short_dft, "dft_relative_eV"))) + 0.55)
    right.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    right.set_xlabel("C–N distance (Å)")
    right.set_ylabel("$\\Delta E$ from 1.53 Å (eV)")
    right.legend(frameon=False, loc="upper left", borderaxespad=0.2, handlelength=1.8)
    short_gap = float(column(short_dft, "dft_minus_dp_eV")[-1])
    long_gap = float(column(long_dft, "dft_minus_dp_eV")[-1])
    right.text(
        0.04, 0.62,
        f"at 2.70 Å\nC2–N  {short_gap:.3f} eV\nC3–N  {long_gap:.3f} eV",
        transform=right.transAxes, ha="left", va="top", color="#3F3F3F", linespacing=1.35,
    )
    right.text(-0.16, 1.04, "(b)", transform=right.transAxes, fontweight="bold", ha="left", va="bottom")
    return figure


def main() -> int:
    args = parse_args()
    import matplotlib.pyplot as plt
    from PIL import Image

    neb_rows = read_csv(args.neb_profile)
    require_complete(neb_rows, "relative_energy_eV", 23, "N–H band")
    require_complete(neb_rows, "dft_relative_energy_eV", 23, "N–H band")
    short_dp = read_csv(args.cn_short_dp)
    long_dp = read_csv(args.cn_long_dp)
    short_dft = read_csv(args.cn_short_dft)
    long_dft = read_csv(args.cn_long_dft)
    require_complete(short_dp, "relative_eV", 7, "C2–N DP scan")
    require_complete(long_dp, "relative_eV", 7, "C3–N DP scan")
    require_complete(short_dft, "dft_relative_eV", 4, "C2–N DFT")
    require_complete(long_dft, "dft_relative_eV", 4, "C3–N DFT")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / args.stem
    figure = render(neb_rows, short_dp, long_dp, short_dft, long_dft, args.height_in)
    outputs = save_at_width(figure, stem, A4_WIDTH_IN, args.dpi)
    with Image.open(outputs["png"]) as image:
        pixels = image.size
    save_qa_evidence(figure, outputs["png"], pixels, args.dpi)
    plt.close(figure)

    dp = column(neb_rows, "relative_energy_eV")
    dft = column(neb_rows, "dft_relative_energy_eV")
    diff = dft - dp
    numbers = {
        "n_images": 23,
        "dp_max_image": int(np.argmax(dp)),
        "dp_max_image_relative_eV": round(float(np.max(dp)), 4),
        "dp_final_image_relative_eV": round(float(dp[-1]), 4),
        "dft_max_image": int(np.nanargmax(dft)),
        "dft_max_eV": round(float(np.nanmax(dft)), 4),
        "dft_final_image_relative_eV": round(float(dft[-1]), 4),
        "dft_minus_dp_at_dp_max_eV": round(float(diff[int(np.argmax(dp))]), 4),
        "dft_minus_dp_at_final_image_eV": round(float(diff[-1]), 4),
        "dft_minus_dp_rms_eV": round(float(np.sqrt(np.mean(diff ** 2))), 4),
        "dft_minus_dp_max_abs_eV": round(float(np.max(np.abs(diff))), 4),
        "n_dp_below_0p1eV": int(np.sum(dp < 0.1)),
        "dft_minus_dp_below_0p1eV_max_eV": round(float(np.max(np.abs(diff[dp < 0.1]))), 4),
        "cn_short_gap_2p70_eV": round(float(column(short_dft, "dft_minus_dp_eV")[-1]), 4),
        "cn_long_gap_2p70_eV": round(float(column(long_dft, "dft_minus_dp_eV")[-1]), 4),
    }
    inputs = [
        {"role": role, "path": repo_path(path), "sha256": sha256_file(path)}
        for role, path in (
            ("neb_profile", args.neb_profile),
            ("cn_short_dp", args.cn_short_dp),
            ("cn_long_dp", args.cn_long_dp),
            ("cn_short_dft", args.cn_short_dft),
            ("cn_long_dft", args.cn_long_dft),
            ("plotter", Path(__file__)),
        )
    ]
    atomic_write_json(
        args.output_dir / "figure_manifest.json",
        {
            "schema": "pap-h2.figure-manifest/v1",
            "canonical_stem": args.stem,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "contract": {
                "scientific_claim": (
                    f"On the 23 geometries of one ordinary deep-potential NEB, the DFT "
                    f"single-point relative energies differ from the deep potential by at most "
                    f"{numbers['dft_minus_dp_max_abs_eV']:.4f} eV "
                    f"(rms {numbers['dft_minus_dp_rms_eV']:.4f} eV). "
                    f"At 2.70 Å the C2–N and C3–N DFT single points lie "
                    f"{numbers['cn_short_gap_2p70_eV']:.3f} and "
                    f"{numbers['cn_long_gap_2p70_eV']:.3f} eV above the deep potential."
                ),
                "target_width": f"{A4_WIDTH_IN:.4f} in (210.0 mm, A4 width)",
                "text_profile": "Arial, 10 pt body and axes; 10 pt bold panel labels",
                "panels": {
                    "(a)": "N–H transfer, ordinary DP-NEB and DFT single points on the same images",
                    "(b)": "C2–N and C3–N stretch, DP scan and DFT single points on the same geometries",
                },
                "visual_mapping": {
                    "deep potential": f"{COLORS['dp']} circles; solid C2–N, dashed C3–N",
                    "periodic DFT": f"{COLORS['dft']} squares; solid C2–N, dashed C3–N",
                },
                "statistic": "one site, one band; no averaging and no error bars",
                "units": "eV relative to image 0 or to the 1.53 Å geometry of the same scan",
                "allowed_transforms": "image index divided by N-1; line segments connect the unmodified sampled energies",
                "known_limitations": [
                    "the band was relaxed on the deep potential with climbing image disabled; CP2K values are single points on those geometries",
                    "the highest DFT sample is not a DFT transition state, minimum-energy path, or barrier",
                    "a fixed-cell DFT optimization started from the deep-potential protonated endpoint returned the proton to nitrogen",
                    "both C–N scans are still rising at 2.70 Å, so the dissociation cost is a lower bound",
                    "one site, production-density cell, 0 K, neutral singlet, PBE-D3(BJ)/DZVP-MOLOPT-SR-GTH; no entropy and no zero-point energy",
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
            "qa": {
                "png_pixels": list(pixels),
                "png_dpi": args.dpi,
                "target_width_mm": 210.0,
                "canvas_width_mm": A4_WIDTH_IN * 25.4,
                "raster_width_mm_from_pixels": pixels[0] / args.dpi * 25.4,
                "visible_text_font": "Arial",
                "visible_text_size_pt": 10.0,
                "text_containment": "_qa/text_containment.json",
            },
            "claim_boundary": (
                "One ordinary deep-potential NEB band and C–N constrained scans, with periodic "
                "DFT single points on the same geometries. The DFT samples do not establish a "
                "DFT minimum-energy path, barrier, transition state, free energy, or rate."
            ),
        },
    )
    print(json.dumps({"outputs": [str(path) for path in outputs.values()], "numbers": numbers}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
