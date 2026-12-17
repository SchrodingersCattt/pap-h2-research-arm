#!/usr/bin/env python3
"""Render Figure S20: DFT checks for transfer and C-N opening.

Each panel shows the deep-potential profile, its ensemble spread, and
the matched constrained-relaxation DFT energies.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

N_ATOMS = 296
A4_WIDTH_IN = 210.0 / 25.4

COLORS = {
    "dp": "#2E5C8A",
    "matched": "#1F7A4D",
    "cn_short": "#3DA882",
    "cn_long": "#8064A2",
    "threshold": "#B07A00",
    "spread": "#DDE6F0",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _num(value: str | None) -> float | None:
    if value in (None, "", "None"):
        return None
    return float(value)


def read_table(path: Path, x_key: str) -> dict:
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    out = {
        "path": str(path),
        "sha256": sha256(path),
        "x": [_num(r.get(x_key)) for r in rows],
        "dp": [_num(r.get("dp_rel_eV")) for r in rows],
        "spread": [_num(r.get("spread_eV")) for r in rows],
        "sp": [_num(r.get("dft_sp_rel_eV")) for r in rows],
        "matched": [_num(r.get("dft_matched_rel_eV")) for r in rows],
        "gap_sp": [_num(r.get("gap_sp_eV")) for r in rows],
        "gap_matched": [_num(r.get("gap_matched_eV")) for r in rows],
    }
    order = np.argsort([v if v is not None else 1e99 for v in out["x"]])
    for key in ("x", "dp", "spread", "sp", "matched", "gap_sp", "gap_matched"):
        out[key] = [out[key][i] for i in order]
    return out


def complete_transfer_spread(series: dict, table: Path) -> list[Path]:
    """Align fine committee samples to the coarse scan's reactant reference."""
    source = table.parent / "ensemble_xi_fine"
    coarse_scan = source / "coarse_scan_manifest.json"
    fine_scan = source / "fine_scan_manifest.json"
    coarse_ensemble = source / "coarse_ensemble_scan_manifest.json"
    fine_ensemble = source / "ensemble_scan_manifest.json"
    coarse_csv = source / "nh-xi-o96_coarse_ensemble_profile.csv"
    fine_csv = source / "nh-xi-o96-fine_ensemble_profile.csv"
    inputs = [coarse_scan, fine_scan, coarse_ensemble, fine_ensemble, coarse_csv, fine_csv,
              source / "nh-xi-o96.scan.extxyz", source / "nh-xi-o96-fine.scan.extxyz"]
    scan_metadata = [json.loads(path.read_text(encoding="utf-8")) for path in (coarse_scan, fine_scan)]
    ensemble_metadata = [json.loads(path.read_text(encoding="utf-8")) for path in (coarse_ensemble, fine_ensemble)]
    if ensemble_metadata[0]["models"] != ensemble_metadata[1]["models"]:
        raise ValueError("Figure S20a coarse and fine scans use different models")
    for ensemble, geometry in zip(ensemble_metadata, inputs[-2:]):
        if sha256(geometry) != ensemble["scans"][0]["sha256"]:
            raise ValueError(f"scan geometry differs from committee provenance: {geometry}")

    def by_coordinate(path: Path, metadata: dict) -> dict[float, dict[str, str]]:
        rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
        coordinates = metadata["coordinate"]["targets_A"]
        if len(rows) != len(coordinates):
            raise ValueError(f"scan and committee row counts disagree: {path}")
        return dict(zip(coordinates, rows))

    coarse = by_coordinate(coarse_csv, scan_metadata[0])
    fine = by_coordinate(fine_csv, scan_metadata[1])
    members = [key for key in coarse[-1.0] if key.startswith("rel_")]
    if len(members) != 4 or any(key not in fine[1.0] for key in members):
        raise ValueError("expected the same four committee members on both scans")
    series["lower"], series["upper"] = [], []
    for index, x in enumerate(series["x"]):
        if x in coarse:
            values = [float(coarse[x][key]) for key in members]
        elif x in fine:
            values = [float(coarse[1.0][key]) + float(fine[x][key]) - float(fine[1.0][key])
                      for key in members]
        else:
            raise ValueError(f"no committee geometry for xi={x}")
        expected = max(values) - min(values)
        existing = series["spread"][index]
        if existing is not None and abs(existing - expected) > 1e-4:
            raise ValueError(f"existing spread at xi={x} disagrees with four-model committee")
        if existing is None:
            series["spread"][index] = expected
        if abs(values[0] - series["dp"][index]) > 1e-4:
            raise ValueError(f"committee reference member and DP profile disagree at xi={x}")
        series["lower"].append(min(values))
        series["upper"].append(max(values))
    return inputs


def complete_cn_band(series: dict, path: Path) -> None:
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    if len(rows) != len(series["x"]):
        raise ValueError(f"C–N ensemble profile has a different number of frames: {path}")
    members = [key for key in rows[0] if key.startswith("rel_")]
    if len(members) != 4:
        raise ValueError(f"expected four C–N ensemble members: {path}")
    series["lower"], series["upper"] = [], []
    for row, energy, spread in zip(rows, series["dp"], series["spread"]):
        values = [float(row[key]) for key in members]
        if abs(values[0] - energy) > 1e-4 or abs(max(values) - min(values) - spread) > 1e-4:
            raise ValueError(f"C–N model energies differ from the plotted table: {path}")
        series["lower"].append(min(values))
        series["upper"].append(max(values))


def pairs(x, y):
    return [(a, b) for a, b in zip(x, y) if a is not None and b is not None]


def residual_stats(gaps: list[float | None]) -> dict | None:
    vals = [abs(g) for g in gaps if g is not None]
    if not vals:
        return None
    return {
        "n": len(vals),
        "max_eV": round(max(vals), 4),
        "mae_eV": round(float(np.mean(vals)), 4),
        "rms_eV": round(float(np.sqrt(np.mean(np.square(vals)))), 4),
        "max_eV_per_atom": round(max(vals) / N_ATOMS, 8),
    }


def corner(gaps: list[float | None]) -> str:
    vals = [abs(g) for g in gaps if g is not None]
    if not vals:
        return ""
    return (f"max {max(vals) / N_ATOMS:.1e}   MAE {float(np.mean(vals)) / N_ATOMS:.1e}   "
            f"RMSE {float(np.sqrt(np.mean(np.square(vals)))) / N_ATOMS:.1e} eV/atom")


def build_figure(data: dict, threshold: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial",
        "mathtext.default": "regular",
    })

    xi, cn_s, cn_l = data["xi"], data["cn_short"], data["cn_long"]
    fig, axes = plt.subplots(1, 3, figsize=(A4_WIDTH_IN, 3.05))
    fig.subplots_adjust(left=0.075, right=0.990, bottom=0.155, top=0.925, wspace=0.33)

    def draw_profile(ax, series, colour, title, xlabel):
        profile = pairs(series["x"], series["dp"])
        ax.plot([x for x, _ in profile], [energy for _, energy in profile],
                color=colour, linewidth=1.5, label="deep potential")

        band = [(x, low, high)
                for x, low, high in zip(series["x"], series["lower"], series["upper"])
                if x is not None and low is not None and high is not None]
        if band:
            ax.fill_between([x for x, _, _ in band],
                            [low for _, low, _ in band],
                            [high for _, _, high in band],
                            color=COLORS["spread"], linewidth=0, zorder=1,
                            label="DP ensemble spread")

        matched = pairs(series["x"], series["matched"])
        if matched:
            ax.plot([x for x, _ in matched], [energy for _, energy in matched],
                    color=COLORS["matched"], marker="s", markersize=4.6,
                    linestyle="none", markeredgecolor="white", markeredgewidth=0.4,
                    zorder=5, label="DFT matched")

        ax.axhline(0, color="#CCCCCC", linewidth=0.8)
        ax.set_title(title, fontweight="normal")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("relative energy (eV)")
        ax.legend(loc="upper left", frameon=False, handletextpad=0.45, borderaxespad=0.2)
        return max([energy for _, energy in profile + matched]
                   + [high for _, _, high in band])

    transfer_label = r"$\mathit{\xi}$ = $\mathit{d}$(N–H) − $\mathit{d}$(H···O)  (Å)"
    stretch_label = r"$\mathit{d}$(C–N)  (Å)"
    transfer_top = draw_profile(axes[0], xi, COLORS["dp"], "N–H transfer", transfer_label)
    short_top = draw_profile(axes[1], cn_s, COLORS["cn_short"], "C–N short arc", stretch_label)
    long_top = draw_profile(axes[2], cn_l, COLORS["cn_long"], "C–N long arc", stretch_label)

    stretch_top = max(short_top, long_top)
    axes[0].set_ylim(-0.06, 1.24 * transfer_top)
    for ax in axes[1:]:
        ax.set_ylim(-0.09, 1.18 * stretch_top)

    for axis, label in zip(axes, ("(a)", "(b)", "(c)")):
        axis.text(0.01, 1.02, label, transform=axis.transAxes, fontweight="bold",
                  fontsize=10, ha="left", va="bottom")
    return fig


def save_at_width(fig, prefix: Path, width_in: float, dpi: int):
    """Save the full 210 mm canvas.

    Most project figures use tight-bbox plus iterative resizing. This particular layout has
    panel labels and legends close to the canvas edge, and the tight bbox trims the canvas
    to about 207.8 mm, which fails the contract gate. Exporting the full figure canvas keeps
    the exact 210 mm width while preserving the controlled subplot margins.
    """
    fig.set_size_inches(width_in, fig.get_size_inches()[1])
    outputs = {}
    for suffix in ("pdf", "svg", "png"):
        path = prefix.with_suffix(f".{suffix}")
        fig.savefig(path, format=suffix, dpi=dpi if suffix == "png" else None,
                    bbox_inches=None, pad_inches=0, facecolor="white")
        if suffix == "svg":
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(line.rstrip() for line in lines) + "\n",
                            encoding="utf-8", newline="\n")
        outputs[suffix] = {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
    return outputs


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--transfer-xi", type=Path, required=True)
    p.add_argument("--cn-short", type=Path, required=True)
    p.add_argument("--cn-long", type=Path, required=True)
    p.add_argument("--out-prefix", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=0.20)
    p.add_argument("--dpi", type=int, default=600)
    args = p.parse_args()
    data = {
        "xi": read_table(args.transfer_xi, "xi_A"),
        "cn_short": read_table(args.cn_short, "target_A"),
        "cn_long": read_table(args.cn_long, "target_A"),
    }
    ensemble_inputs = complete_transfer_spread(data["xi"], args.transfer_xi)
    for key, table in (("cn_short", args.cn_short), ("cn_long", args.cn_long)):
        ensemble_path = table.parent / f"cn-{'short' if key == 'cn_short' else 'long'}-md_ensemble_profile.csv"
        complete_cn_band(data[key], ensemble_path)
        ensemble_inputs.append(ensemble_path)
    fig = build_figure(data, args.threshold)
    outputs = save_at_width(fig, args.out_prefix, A4_WIDTH_IN, args.dpi)
    manifest = {
        "schema": "pap-h2.si-dft-vs-dp/v5",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {k: {"path": v["path"], "sha256": v["sha256"]} for k, v in data.items()},
        "transfer_ensemble_inputs": [
            {"path": str(path), "sha256": sha256(path)} for path in ensemble_inputs
        ],
        "ensemble_band_definition": (
            "Minimum and maximum of the four members' relative energies, each referenced to its "
            "own reactant energy; the fine transfer scan is aligned per model at xi=1.0."
        ),
        "outputs": outputs,
        "series_metrics": {
            "transfer_xi_matched": residual_stats(data["xi"]["gap_matched"]),
            "cn_short_single": residual_stats(data["cn_short"]["gap_sp"]),
            "cn_short_matched": residual_stats(data["cn_short"]["gap_matched"]),
            "cn_long_single": residual_stats(data["cn_long"]["gap_sp"]),
            "cn_long_matched": residual_stats(data["cn_long"]["gap_matched"]),
        },
        "claim_boundary": (
            "Same-cell PBE-D3(BJ)/DZVP-MOLOPT-SR-GTH checks of the production deep potential. "
            "The plotted DFT points use matched constrained relaxations in all three panels. "
            "No maximum is a verified transition state; values are "
            "0 K fixed-cell potential-energy comparisons without entropy or zero-point correction."
        ),
    }
    (args.out_prefix.parent / f"{args.out_prefix.name}_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    contract_path = args.out_prefix.parent / "figure_manifest.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["generated_utc"] = manifest["generated_utc"]
    contract.pop("output_hash_refresh_utc", None)
    contract["inputs"] = [
        {"path": str(path).replace("\\", "/"), "sha256": sha256(path)}
        for path in (args.transfer_xi, args.cn_short, args.cn_long, *ensemble_inputs,
                     Path("scripts/products/plot_si_dft_vs_dp.py"))
    ]
    contract["outputs"] = [
        {"path": info["path"].replace("\\", "/"), "bytes": info["bytes"],
         "sha256": info["sha256"]} for info in outputs.values()
    ]
    contract["contract"]["known_limitations"][-1] = (
        "The bands are the actual minimum-to-maximum range of four per-model relative energies. "
        "Panel (a) combines coarse and fine constrained scans aligned per model at xi=1.0."
    )
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    for key, stats in manifest["series_metrics"].items():
        if stats:
            print(f"{key:24s} n={stats['n']:2d} max={stats['max_eV']:.4f} RMS={stats['rms_eV']:.4f}")
    for suffix, info in outputs.items():
        print(f"{suffix}: {info['path']} ({info['bytes']} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
