#!/usr/bin/env python3
"""Plot the ORCA initial A-site decomposition energy comparison.

The figure reports Opt electronic energies relative to each optimized parent
dication. H-loss rows include the isolated H radical; constrained C-N/C-C
rows are 3.0 A ring-opening diagnostics. Missing or incomplete ORCA jobs are
shown explicitly instead of being silently removed.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "figures" / "init_decomp"
CALCULATION_MANIFEST = ROOT / "runtime" / "init_decomp" / "inputs" / "calculation_manifest.json"
HARTREE_TO_KCAL_MOL = 627.5094740631
XMIN = -4.0
XMAX = 120.0

MATERIALS = (
    ("DAP-2", "H2DABCO2p", "DAP-2 | H$_2$DABCO$^{2+}$"),
    ("PAP-2", "H2pz2p", "PAP-2 | H$_2$pz$^{2+}$"),
    ("PAP-H2", "H2hpz2p", "PAP-H2 | H$_2$hpz$^{2+}$"),
)

C_PARENT = "#000000"
C_NH = "#4A90C4"
C_CH = "#C97A50"
C_CN = "#3DA882"
C_CC = "#C490AA"
C_MISSING = "#999999"

JACS_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": False,
    "ytick.right": False,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.minor.width": 0.50,
    "ytick.minor.width": 0.50,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.5,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.3,
    "legend.labelspacing": 0.3,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.pad_inches": 0.02,
}
plt.rcParams.update(JACS_RC)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data-report", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=CALCULATION_MANIFEST)
    return parser.parse_args()


def relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def parse_energy(path: Path) -> tuple[float | None, bool, str | None]:
    if not path.exists():
        return None, False, "missing output"
    text = path.read_text(errors="replace")
    if "ORCA TERMINATED NORMALLY" not in text:
        return None, False, "ORCA did not terminate normally"
    matches = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", text)
    if not matches:
        return None, False, "missing FINAL SINGLE POINT ENERGY"
    return float(matches[-1]), True, None


def extract_energies(manifest_path: Path) -> tuple[dict, dict, list[dict]]:
    manifest = json.loads(manifest_path.read_text())
    energies: dict[tuple[str, str], float | None] = {}
    records: list[dict] = []
    for item in manifest["species"]:
        if item["stage"] != "opt":
            continue
        output = ROOT / "runtime" / "init_decomp" / Path(item["input"]).with_suffix(".out")
        energy, complete, error = parse_energy(output)
        energies[(item["material"], item["name"])] = energy
        records.append(
            {
                "material": item["material"],
                "name": item["name"],
                "role": item["role"],
                "source_output": relative_path(output),
                "complete": complete,
                "electronic_energy_hartree": energy,
                "error": error,
            }
        )
    return manifest, energies, records


def h_loss_kcal(energies, material, radical_name, parent_name):
    parent = energies.get((material, parent_name))
    radical = energies.get((material, radical_name))
    hydrogen = energies.get(("shared", "H_rad"))
    if parent is None or radical is None or hydrogen is None:
        return None
    return (radical + hydrogen - parent) * HARTREE_TO_KCAL_MOL


def relative_kcal(energies, material, name, parent_name):
    parent = energies.get((material, parent_name))
    state = energies.get((material, name))
    if parent is None or state is None:
        return None
    return (state - parent) * HARTREE_TO_KCAL_MOL


def build_levels(energies, records, material, parent_name):
    record_by_name = {(r["material"], r["name"]): r for r in records}
    levels = []

    def add(name, label, kind, color, spin="", energy=None):
        record = record_by_name.get((material, name), {})
        levels.append(
            {
                "name": name,
                "label": label,
                "kind": kind,
                "color": color,
                "spin": spin,
                "energy_kcal_mol": energy,
                "complete": energy is not None,
                "source_output": record.get("source_output"),
                "error": record.get("error"),
            }
        )

    h_loss_defs = {
        "DAP-2": (("nh", "H: N–H", C_NH), ("ch", "H: C–H", C_CH)),
        "PAP-2": (("nh", "H: N–H", C_NH), ("ch", "H: C–H", C_CH)),
        "PAP-H2": (
            ("nh_n1", "H: N1–H", C_NH),
            ("nh_n2", "H: N2–H", C_NH),
            ("ch_short_alpha", "H: CH short α", C_CH),
            ("ch_long_alpha", "H: CH long α", C_CH),
            ("ch_long_beta", "H: CH long β", C_CH),
        ),
    }
    for site_id, label, color in h_loss_defs[material]:
        name = f"{parent_name}_{site_id}_rad"
        add(name, label, "h_loss", color, energy=h_loss_kcal(energies, material, name, parent_name))

    ring_defs = {
        "DAP-2": (
            ("cn_bs_singlet", "3 Å: C–N / BS-S", C_CN, "BS-S"),
            ("cn_triplet", "3 Å: C–N / T", C_CN, "T"),
            ("cc_bs_singlet", "3 Å: C–C / BS-S", C_CC, "BS-S"),
            ("cc_triplet", "3 Å: C–C / T", C_CC, "T"),
        ),
        "PAP-2": (
            ("cn_bs_singlet", "3 Å: C–N / BS-S", C_CN, "BS-S"),
            ("cn_triplet", "3 Å: C–N / T", C_CN, "T"),
            ("cc_bs_singlet", "3 Å: C–C / BS-S", C_CC, "BS-S"),
            ("cc_triplet", "3 Å: C–C / T", C_CC, "T"),
        ),
        "PAP-H2": (
            ("cn_short_bs_singlet", "3 Å: CN short / BS-S", C_CN, "BS-S"),
            ("cn_short_triplet", "3 Å: CN short / T", C_CN, "T"),
            ("cn_long_bs_singlet", "3 Å: CN long / BS-S", C_CN, "BS-S"),
            ("cn_long_triplet", "3 Å: CN long / T", C_CN, "T"),
            ("cc_short_bs_singlet", "3 Å: CC short / BS-S", C_CC, "BS-S"),
            ("cc_short_triplet", "3 Å: CC short / T", C_CC, "T"),
            ("cc_long_bs_singlet", "3 Å: CC long / BS-S", C_CC, "BS-S"),
            ("cc_long_triplet", "3 Å: CC long / T", C_CC, "T"),
        ),
    }
    for site_id, label, color, spin in ring_defs[material]:
        name = f"{parent_name}_{site_id}"
        add(name, label, "ring_opening", color, spin=spin, energy=relative_kcal(energies, material, name, parent_name))
    return levels


def _group_name(level):
    if level["kind"] == "h_loss":
        return "N-H" if "_nh" in level["name"] else "C-H"
    return "C-N" if "_cn_" in level["name"] else "C-C"


def _short_label(level):
    name = level["name"]
    if level["kind"] == "h_loss":
        if "_nh_n1_" in name:
            return "N1-H"
        if "_nh_n2_" in name:
            return "N2-H"
        if "_ch_short_alpha_" in name:
            return "CH-sα"
        if "_ch_long_alpha_" in name:
            return "CH-lα"
        if "_ch_long_beta_" in name:
            return "CH-lβ"
        if "_nh_" in name:
            return "N-H"
        return "C-H"
    bond = "CN" if "_cn_" in name else "CC"
    arc = "s" if "_short_" in name else "l"
    spin = "S" if level["spin"] == "BS-S" else "T"
    return f"{bond}-{arc}/{spin}"


def draw_panel(ax, levels, title, panel_label, show_ylabel=True):
    groups = {"N-H": [], "C-H": [], "C-N": [], "C-C": []}
    for level in levels:
        groups[_group_name(level)].append(level)

    centers = {"N-H": 1.55, "C-H": 2.45, "C-N": 3.95, "C-C": 5.00}
    product_x = {}
    for group, entries in groups.items():
        if not entries:
            continue
        spread = min(0.42, 0.18 * (len(entries) - 1))
        positions = np.linspace(centers[group] - spread, centers[group] + spread, len(entries))
        for x, level in zip(positions, entries):
            product_x[level["name"]] = float(x)

    start_x, channel_x = 0.45, 0.92
    ax.plot([start_x - 0.22, start_x + 0.22], [0.0, 0.0], color=C_PARENT, linewidth=3.0,
            solid_capstyle="round", zorder=4)
    ax.text(start_x, -5.0, "parent", ha="center", va="top", fontsize=7.0, color=C_PARENT)
    ax.annotate("", xy=(channel_x - 0.05, 0.0), xytext=(start_x + 0.30, 0.0),
                arrowprops=dict(arrowstyle="->", color="#777777", linewidth=0.9))

    group_seen = {group: 0 for group in groups}
    for level in levels:
        group = _group_name(level)
        group_index = group_seen[group]
        group_seen[group] += 1
        x = product_x[level["name"]]
        connector_x = x - 0.13
        color = level["color"]
        style = "-" if level["spin"] in {"", "BS-S"} else (0, (3, 2))
        ax.plot([channel_x, connector_x], [0.0, 0.0], color="#B0B0B0", linewidth=0.65,
                linestyle=(0, (2, 2)), zorder=1)
        if level["complete"]:
            energy = float(level["energy_kcal_mol"])
            ax.plot([connector_x, connector_x], [0.0, energy], color=color, linewidth=1.0,
                    linestyle=style, zorder=2)
            ax.plot([x - 0.10, x + 0.10], [energy, energy], color=color, linewidth=3.0,
                    linestyle=style, solid_capstyle="round", dash_capstyle="round", zorder=3)
            above = group_index % 2 == 0
            value_y = energy + 2.2 if above else energy - 2.2
            label_y = energy + 5.2 if above else energy - 5.2
            ax.text(x, value_y, f"{energy:+.1f}", ha="center",
                    va="bottom" if above else "top", fontsize=7.0,
                    fontweight="bold", color=color)
            ax.text(x, -16.5, _short_label(level), ha="right", va="top",
                    rotation=55, rotation_mode="anchor", fontsize=6.2, color="#222222")
        else:
            missing_y = 116.0
            ax.plot(x, missing_y, marker="x", markersize=8, markeredgewidth=1.8,
                    color=C_MISSING, zorder=4)
            ax.text(x, missing_y - 3.0, _short_label(level), ha="center", va="top",
                    fontsize=6.1, color=C_MISSING)

    for group, center in centers.items():
        if groups[group]:
            ax.text(center, 126.0, group, ha="center", va="bottom", fontsize=6.5, color="#333333")

    ax.axhline(0.0, color="#AAAAAA", linewidth=0.6, linestyle=(0, (3, 2)), zorder=0)
    ax.set_title(title, fontsize=8.7, fontweight="bold", pad=8)
    ax.text(-0.08, 1.04, panel_label, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    ax.set_xlim(0.0, 5.65)
    ax.set_ylim(-24.0, 130.0)
    ax.set_xticks([])
    ax.set_yticks([0, 25, 50, 75, 100, 125])
    ax.tick_params(axis="y", labelsize=7, length=3, width=0.75)
    ax.spines["bottom"].set_visible(False)
    if not show_ylabel:
        ax.tick_params(axis="y", labelleft=False)


def make_legend(has_missing):
    handles = [
        Line2D([0], [0], color=C_PARENT, linewidth=2.5, label="starting parent"),
        Line2D([0], [0], color=C_NH, linewidth=2.5, label="N-H loss + H radical"),
        Line2D([0], [0], color=C_CH, linewidth=2.5, label="C-H loss + H radical"),
        Line2D([0], [0], color=C_CN, linewidth=2.5, label="C-N ring opening"),
        Line2D([0], [0], color=C_CC, linewidth=2.5, label="C-C ring opening"),
        Line2D([0], [0], color="#555555", linewidth=1.6, linestyle="-", label="BS-singlet"),
        Line2D([0], [0], color="#555555", linewidth=1.6, linestyle=(0, (3, 2)), label="triplet"),
    ]
    if has_missing:
        handles.append(Line2D([0], [0], color=C_MISSING, marker="x", linestyle="None",
                              markersize=7, markeredgewidth=1.6, label="incomplete ORCA output"))
    return handles


def write_data_report(path, manifest, levels_by_material, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": manifest.get("method"),
        "source_manifest": relative_path(CALCULATION_MANIFEST),
        "energy_definition": "Opt electronic energy relative to the optimized parent dication; H-loss includes H radical; no ZPE",
        "unit": "kcal mol^-1",
        "states": [{"material": material, **level} for material, levels in levels_by_material.items() for level in levels],
        "opt_job_records": records,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest, energies, records = extract_energies(args.manifest)
    levels_by_material = {
        material: build_levels(energies, records, material, parent)
        for material, parent, _ in MATERIALS
    }
    all_levels = [level for levels in levels_by_material.values() for level in levels]
    if not all_levels:
        raise RuntimeError("No Opt states were found in the calculation manifest")

    fig = plt.figure(figsize=(6.75, 6.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.48, wspace=0.25)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1], sharey=ax_a)
    ax_c = fig.add_subplot(grid[1, :], sharey=ax_a)
    axes = (ax_a, ax_b, ax_c)
    for axis, (material, _, title), panel_label, show_ylabel in zip(
        axes, MATERIALS, ("(a)", "(b)", "(c)"), (True, False, False)
    ):
        draw_panel(axis, levels_by_material[material], title, panel_label, show_ylabel=show_ylabel)

    ax_a.set_ylabel("Delta E_el relative to parent / kcal mol^-1", fontsize=8)
    fig.text(0.5, 0.978, "Initial A-site decomposition pathways", ha="center", va="top",
             fontsize=9, fontweight="bold")
    fig.text(0.5, 0.948, "starting parent  ->  intermediate / channel  ->  alternative products or diagnostics",
             ha="center", va="top", fontsize=7.5, color="#333333")
    fig.legend(handles=make_legend(any(not level["complete"] for level in all_levels)),
               loc="upper center", bbox_to_anchor=(0.5, 0.910), ncol=4, fontsize=6.8,
               handlelength=1.5, columnspacing=1.0, frameon=False)
    fig.text(0.5, 0.018,
             "Channel grouping is diagrammatic; horizontal position is not a reaction coordinate.",
             ha="center", va="bottom", fontsize=7.2, color="#333333")
    fig.subplots_adjust(left=0.20, right=0.98, top=0.81, bottom=0.11)

    png_path = output_dir / "init_decomp_levels.png"
    pdf_path = output_dir / "init_decomp_levels.pdf"
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    plt.close(fig)

    data_report = args.data_report or output_dir / "_qa" / "init_decomp_levels_values.json"
    write_data_report(data_report, manifest, levels_by_material, records)
    missing = sum(not level["complete"] for level in all_levels)
    print(f"Saved {png_path} and {pdf_path}; {missing} incomplete states retained")


if __name__ == "__main__":
    main()
