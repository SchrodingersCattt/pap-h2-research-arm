#!/usr/bin/env python3
"""Plot charge-balanced initial-decomposition pathways (publication quality).

Reads reaction_energies.csv from the eap8-aligned campaign and produces a
1x3 panel figure covering proton transfer, electron transfer, and H-atom
homolysis channels for DAP-2, PAP-2, and PAP-H2.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

JACS_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.linewidth": 0.75, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.width": 0.75, "ytick.major.width": 0.75,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0,
    "lines.linewidth": 1.0, "legend.frameon": False,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "figure.dpi": 150, "savefig.dpi": 600,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
}
plt.rcParams.update(JACS_RC)

C_PT  = "#4A90C4"
C_ET  = "#C97A50"
C_HOM = "#3DA882"
C_REF = "#111111"
COLORS = {"proton_transfer": C_PT, "electron_transfer": C_ET, "homolysis": C_HOM}

TITLES = {
    "DAP-2":  r"(a)  DAP-2  $-$  H$_2$DABCO$^{2+}$",
    "PAP-2":  r"(b)  PAP-2  $-$  H$_2$pz$^{2+}$",
    "PAP-H2": r"(c)  PAP-H2  $-$  H$_2$hpz$^{2+}$",
}
SITE_LABEL = {
    "nh": "N-H", "ch": "C-H", "": "ET",
    "nh_n1": "N1-H", "nh_n2": "N2-H",
    "ch_short_alpha": u"CH-s\u03b1", "ch_long_alpha": u"CH-l\u03b1", "ch_long_beta": u"CH-l\u03b2",
}
CLASS_LABEL = {"proton_transfer": "PT", "electron_transfer": "ET", "homolysis": "Hom"}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--campaign-dir", type=Path, default=Path("runtime/init_decomp/eap8-aligned"))
    p.add_argument("--output-dir", type=Path, default=Path("figures/init_decomp"))
    p.add_argument("--data-report", type=Path, default=Path("figures/init_decomp/_qa/init_decomp_pathways_values.json"))
    return p.parse_args()

def read_rows(path: Path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("delta_E_el_kcal_mol", "delta_E0_kcal_mol"):
            v = r.get(k, "")
            r[k] = float(v) if v not in ("", None) else None
        r["complete"] = str(r.get("complete", "")).lower() == "true"
    return rows

def energy_value(row):
    v = row.get("delta_E0_kcal_mol")
    if v is not None: return v
    return row.get("delta_E_el_kcal_mol")

def bar_label(row) -> str:
    site = row.get("site_id", "")
    return SITE_LABEL.get(site, site or "")

def draw_panel(ax, rows, material):
    panel = [r for r in rows if r["material"] == material]
    groups = {"proton_transfer": [], "electron_transfer": [], "homolysis": []}
    for r in panel:
        cls = r["class"]
        if cls in groups: groups[cls].append(r)

    is_dense = material == "PAP-H2"
    slot_w = 0.85 if is_dense else 0.75
    gap = 0.6
    bar_hw = 0.28

    x_cursor = 0.0
    ax.plot([x_cursor, x_cursor + 0.5], [0, 0], color=C_REF, lw=3.5, solid_capstyle="round", zorder=4)
    ax.text(x_cursor + 0.25, 5, "parent", ha="center", va="bottom", fontsize=7.5, color=C_REF, fontstyle="italic")
    x_cursor += 0.5 + gap

    global_idx = 0  # for stagger

    for cls in ["proton_transfer", "electron_transfer", "homolysis"]:
        members = groups[cls]
        if not members: continue
        n = len(members)
        block_start = x_cursor
        for i, r in enumerate(members):
            x = x_cursor + i * slot_w
            val = energy_value(r)
            label = bar_label(r)
            color = COLORS[cls]
            if val is None:
                ax.text(x, 0, u"\u00d7", ha="center", va="center", fontsize=10, color="#BBB", fontweight="bold")
                ax.text(x, -22, label, ha="center", va="top", fontsize=7, color="#AAA")
                global_idx += 1
                continue

            ax.plot([x - bar_hw, x + bar_hw], [val, val], color=color, lw=3.5, solid_capstyle="round", zorder=3)
            ax.plot([x, x], [0, val], color=color, lw=0.7, ls="--", zorder=1, alpha=0.4)

            # Stagger value labels for dense panels
            above = val >= 0
            if is_dense and n > 2:
                base_off = 5 if above else -5
                stagger = 10 * (global_idx % 2) if above else -10 * (global_idx % 2)
                off = base_off + stagger
            else:
                off = 6 if above else -6

            ax.text(x, val + off, f"{val:+.1f}", ha="center",
                    va="bottom" if above else "top",
                    fontsize=6.5, fontweight="bold", color=color)

            # Site label
            label_off = -20 - 9 * (global_idx % 2) if is_dense else -22
            ax.text(x, label_off, label, ha="center", va="top", fontsize=7, color="#333")
            global_idx += 1

        block_center = block_start + (n - 1) * slot_w / 2
        cls_y = -42 if is_dense else -34
        ax.text(block_center, cls_y, CLASS_LABEL[cls], ha="center", va="top", fontsize=8, fontweight="bold", color=COLORS[cls])
        x_cursor += n * slot_w + gap

    ax.axhline(0, color="#CCC", lw=0.5, zorder=0)
    ax.set_title(TITLES[material], fontsize=9, fontweight="bold", loc="left", pad=8)
    ax.set_xlim(-0.4, x_cursor - gap + 0.5)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)

def main():
    args = parse_args()
    source = args.campaign_dir / "results" / "reaction_energies.csv"
    rows = read_rows(source) if source.exists() else []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.data_report.parent.mkdir(parents=True, exist_ok=True)

    entries = [{"id": r["id"], "material": r["material"], "class": r["class"], "site_id": r["site_id"],
                "complete": r["complete"], "plotted_value_kcal_mol": energy_value(r)} for r in rows]
    args.data_report.write_text(json.dumps({"source_csv": str(source), "entries": entries,
        "summary": {"rows": len(entries), "plotted": sum(1 for e in entries if e["plotted_value_kcal_mol"] is not None),
                     "blank": sum(1 for e in entries if e["plotted_value_kcal_mol"] is None)}}, indent=2) + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(6.75, 4.2), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1, 2.0], "wspace": 0.08})
    for ax, mat in zip(axes, ["DAP-2", "PAP-2", "PAP-H2"]):
        draw_panel(ax, rows, mat)

    all_vals = [energy_value(r) for r in rows if energy_value(r) is not None]
    ylo = min(all_vals) - 20 if all_vals else -200
    yhi = max(all_vals) + 25 if all_vals else 130
    for ax in axes:
        ax.set_ylim(ylo, yhi)

    axes[0].set_ylabel(r"$\Delta E_0$ relative to parent / kcal mol$^{-1}$", fontsize=8)
    handles = [
        Line2D([0], [0], color=C_REF, lw=3, label="parent dication"),
        Line2D([0], [0], color=C_PT, lw=3, label="proton transfer"),
        Line2D([0], [0], color=C_ET, lw=3, label="electron transfer"),
        Line2D([0], [0], color=C_HOM, lw=3, label="H-atom homolysis"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=4, fontsize=7.5, frameon=False)
    fig.subplots_adjust(bottom=0.15, top=0.87, left=0.09, right=0.98)

    stem = args.output_dir / "init_decomp_pathways"
    fig.savefig(f"{stem}.png", dpi=600)
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.pdf")

if __name__ == "__main__":
    main()
