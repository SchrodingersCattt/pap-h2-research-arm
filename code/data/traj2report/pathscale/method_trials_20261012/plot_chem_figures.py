#!/usr/bin/env python3
"""Chemistry-style figures: first step → full list branching.

Score curves stay separate. These panels are for the chemical claim.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

ROOT = Path("/aisi-nas/researcher/personal/pap-h2/data/traj2report")
PUB = ROOT / "publication"
OUT = Path(__file__).resolve().parent
# Prefer remote OUT when present
_REMOTE = ROOT / "pathscale" / "method_trials_20261012"
if _REMOTE.is_dir():
    OUT = _REMOTE

CHARCOAL = "#2F2F2F"
NAVY = "#26516B"
CRIMSON = "#B50030"
JADE = "#007065"
MID = "#686868"
PALE = "#F2F2F2"
MIN_FONT = 14.0

MATERIAL_ORDER = ["DAP-2", "PAP-2", "PAP-H2"]
PRODUCT_ORDER = ["CO2", "H2O", "HCl"]


def product_label(p):
    return {"CO2": r"CO$_2$", "H2O": r"H$_2$O", "HCl": "HCl", "N2": r"N$_2$"}.get(p, p)


def style_rc():
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": MIN_FONT,
            "axes.labelsize": MIN_FONT,
            "xtick.labelsize": MIN_FONT,
            "ytick.labelsize": MIN_FONT,
            "legend.fontsize": MIN_FONT,
            "axes.linewidth": 0.5,
            "axes.edgecolor": CHARCOAL,
            "text.color": CHARCOAL,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "dejavusans",
        }
    )


def figure_qa(fig, label: str):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    errors = []
    fig_bb = fig.bbox
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        content = list(ax.texts) + [ax.title, ax.xaxis.label, ax.yaxis.label]
        ticks = list(ax.get_xticklabels()) + list(ax.get_yticklabels())
        for t in content + ticks:
            if t is None or not t.get_visible():
                continue
            s = t.get_text()
            if not s or not str(s).strip():
                continue
            if float(t.get_fontsize()) + 1e-6 < MIN_FONT:
                errors.append(f"{label}: font {float(t.get_fontsize()):.1f}pt < {MIN_FONT} for {s!r}")
            if t in ticks:
                continue
            bb = t.get_window_extent(renderer=renderer)
            if bb.x0 < fig_bb.x0 - 4 or bb.x1 > fig_bb.x1 + 4 or bb.y0 < fig_bb.y0 - 4 or bb.y1 > fig_bb.y1 + 4:
                errors.append(f"{label}: text out of figure: {s!r}")
    for t in fig.texts:
        if not t.get_visible() or not str(t.get_text()).strip():
            continue
        if float(t.get_fontsize()) + 1e-6 < MIN_FONT:
            errors.append(f"{label}: font {float(t.get_fontsize()):.1f}pt for {t.get_text()!r}")
    return errors


def load_tree():
    tree = defaultdict(lambda: defaultdict(Counter))
    with (PUB / "members.csv").open(newline="", encoding="utf-8") as f:
        for m in csv.DictReader(f):
            tree[(m["material"], m["product"])][m["initiation_class_id"]][m["publication_family_id"]] += 1
    return tree


def load_probe():
    p = OUT / "initiation_probe.json"
    if not p.is_file():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    pts = data["points"] if isinstance(data, dict) and "points" in data else data
    return {(r["material"], r["product"]): r for r in pts}


def draw_branch_panel(ax, init_to_fam, material, product, probe):
    """Left: first-step bars. Right: full-list barcode / bars."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    init_sizes = sorted(
        ((sum(ctr.values()), len(ctr), iid) for iid, ctr in init_to_fam.items()),
        reverse=True,
    )
    # flatten families sorted by size
    fam_sizes = []
    for iid, ctr in init_to_fam.items():
        for fid, c in ctr.items():
            fam_sizes.append(c)
    fam_sizes.sort(reverse=True)
    n_init = len(init_sizes)
    n_fam = len(fam_sizes)
    n_mem = sum(fam_sizes)

    # header numbers
    ax.text(0.50, 0.96, f"{material} · {product_label(product)}", ha="center", va="top", fontsize=MIN_FONT, fontweight="bold", color=CHARCOAL)
    ax.text(0.50, 0.88, f"{n_init} first steps  →  {n_fam} full lists", ha="center", va="top", fontsize=MIN_FONT, color=MID)

    # left column: initiation
    left_x0, left_w = 0.06, 0.28
    top, bot = 0.78, 0.10
    ax.text(left_x0 + left_w / 2, 0.82, "first step", ha="center", va="bottom", fontsize=MIN_FONT, color=NAVY)
    total = max(n_mem, 1)
    y = top
    for members, n_f, _iid in init_sizes:
        h = (top - bot) * (members / total)
        h = max(h, 0.012 if n_init <= 20 else 0.004)
        rect = FancyBboxPatch(
            (left_x0, y - h),
            left_w,
            h * 0.92,
            boxstyle="round,pad=0.002,rounding_size=0.01",
            linewidth=0.6,
            edgecolor=CHARCOAL,
            facecolor=NAVY,
            alpha=0.85,
            transform=ax.transAxes,
            clip_on=False,
        )
        ax.add_patch(rect)
        if h > 0.045 or n_init <= 3:
            ax.text(left_x0 + left_w / 2, y - h / 2, str(members), ha="center", va="center", fontsize=MIN_FONT, color="white")
        y -= h

    # right column: families
    right_x0, right_w = 0.66, 0.28
    ax.text(right_x0 + right_w / 2, 0.82, "full list", ha="center", va="bottom", fontsize=MIN_FONT, color=CRIMSON)
    y = top
    # For many families, draw as barcode (no per-bar labels)
    for c in fam_sizes:
        h = (top - bot) * (c / total)
        h = max(h, 0.0015)
        if n_fam > 80:
            # thin crimson line segment
            ax.add_patch(
                Rectangle(
                    (right_x0, y - h),
                    right_w,
                    max(h * 0.85, 0.001),
                    linewidth=0,
                    facecolor=CRIMSON,
                    alpha=0.75,
                    transform=ax.transAxes,
                    clip_on=False,
                )
            )
        else:
            ax.add_patch(
                FancyBboxPatch(
                    (right_x0, y - h),
                    right_w,
                    h * 0.90,
                    boxstyle="round,pad=0.001,rounding_size=0.008",
                    linewidth=0.4,
                    edgecolor=CHARCOAL,
                    facecolor=CRIMSON,
                    alpha=0.85,
                    transform=ax.transAxes,
                    clip_on=False,
                )
            )
            if h > 0.05:
                ax.text(right_x0 + right_w / 2, y - h / 2, str(c), ha="center", va="center", fontsize=MIN_FONT, color="white")
        y -= h

    # connecting wedge (visual fan)
    wedge = Polygon(
        [
            (left_x0 + left_w, top - 0.02),
            (right_x0, top - 0.02),
            (right_x0, bot + 0.02),
            (left_x0 + left_w, bot + 0.02),
        ],
        closed=True,
        facecolor=PALE,
        edgecolor=MID,
        linewidth=0.6,
        alpha=0.9,
        transform=ax.transAxes,
        zorder=0,
    )
    ax.add_patch(wedge)

    # C_type callout
    if probe:
        ct = probe.get("C_type")
        if ct is not None:
            ax.text(
                0.50,
                0.02,
                f"C_type at K = first steps: {ct:.2f}",
                ha="center",
                va="bottom",
                fontsize=MIN_FONT,
                color=JADE,
            )


def plot_channel_split(tree, probe, out_png, out_pdf):
    style_rc()
    fig, axes = plt.subplots(3, 3, figsize=(16.5, 14.0))
    for i, mat in enumerate(MATERIAL_ORDER):
        for j, prod in enumerate(PRODUCT_ORDER):
            ax = axes[i][j]
            key = (mat, prod)
            draw_branch_panel(ax, tree[key], mat, prod, probe.get(key))
    fig.suptitle(
        "First bond change  →  full bond-change list",
        fontsize=MIN_FONT + 2,
        color=CHARCOAL,
        y=0.995,
    )
    fig.text(
        0.5,
        0.005,
        "Bar height = number of product histories. Same first step can open many full lists.",
        ha="center",
        va="bottom",
        fontsize=MIN_FONT,
        color=MID,
    )
    fig.tight_layout(rect=(0.02, 0.03, 0.98, 0.97))
    errors = figure_qa(fig, "channel_split")
    if errors:
        fig.savefig(out_png.with_suffix(".qa_fail.png"), dpi=300, bbox_inches="tight", pad_inches=0.2)
        raise RuntimeError("channel_split QA failed:\n" + "\n".join(errors[:30]))
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.2)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_product_archetypes(tree, probe, out_png, out_pdf):
    """One-row chemistry summary: three product archetypes (pooled across materials)."""
    style_rc()
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))
    titles = {
        "CO2": "almost one list per molecule",
        "H2O": "few frequent lists, many rare ones",
        "HCl": "one first step, many later lists",
    }
    for ax, prod in zip(axes, PRODUCT_ORDER):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        # per-material counts (do not pool class IDs across materials)
        per_init, per_fam, per_mem = [], [], []
        fam_pool = Counter()
        for mat in MATERIAL_ORDER:
            inits = tree[(mat, prod)]
            per_init.append(len(inits))
            n_f = sum(len(ctr) for ctr in inits.values())
            per_fam.append(n_f)
            n_m = sum(sum(ctr.values()) for ctr in inits.values())
            per_mem.append(n_m)
            for ctr in inits.values():
                for fid, c in ctr.items():
                    fam_pool[f"{mat}:{fid}"] += c
        n_mem = sum(per_mem)
        # display number on the blue box: typical first-step count per material
        n_init_show = int(round(sum(per_init) / len(per_init)))
        n_fam_lo, n_fam_hi = min(per_fam), max(per_fam)
        cts = [probe[(m, prod)]["C_type"] for m in MATERIAL_ORDER if (m, prod) in probe]
        ct = sum(cts) / len(cts) if cts else float("nan")

        ax.text(0.5, 0.94, product_label(prod), ha="center", va="top", fontsize=MIN_FONT + 2, fontweight="bold")
        ax.text(0.5, 0.84, titles[prod], ha="center", va="top", fontsize=MIN_FONT, color=MID)
        if n_fam_lo == n_fam_hi:
            fam_txt = f"{n_fam_lo} lists / material"
        else:
            fam_txt = f"{n_fam_lo}–{n_fam_hi} lists / material"
        ax.text(
            0.5,
            0.74,
            f"{n_init_show} first step(s) / material → {fam_txt}\n{n_mem:,} histories (3 materials)",
            ha="center",
            va="top",
            fontsize=MIN_FONT,
        )

        ax.add_patch(
            FancyBboxPatch((0.08, 0.22), 0.22, 0.40, boxstyle="round,pad=0.02,rounding_size=0.03", facecolor=NAVY, edgecolor=CHARCOAL, linewidth=0.8)
        )
        ax.text(0.19, 0.42, f"{n_init_show}", ha="center", va="center", fontsize=MIN_FONT + 4, color="white", fontweight="bold")
        ax.text(0.19, 0.28, "first", ha="center", va="center", fontsize=MIN_FONT, color="white")

        sizes = sorted(fam_pool.values(), reverse=True)
        show = sizes[:12]
        rest = sum(sizes[12:])
        y = 0.62
        avail = 0.40
        tot = sum(show) + rest
        for c in show:
            h = avail * (c / tot)
            ax.add_patch(Rectangle((0.70, y - h), 0.22, h * 0.92, facecolor=CRIMSON, edgecolor=CHARCOAL, linewidth=0.3))
            y -= h
        if rest:
            h = avail * (rest / tot)
            ax.add_patch(Rectangle((0.70, y - h), 0.22, h * 0.92, facecolor="#D97085", edgecolor=CHARCOAL, linewidth=0.3))
        ax.text(0.81, 0.18, fam_txt.replace(" / material", ""), ha="center", va="top", fontsize=MIN_FONT, color=CRIMSON)

        ax.add_patch(
            Polygon([(0.30, 0.58), (0.70, 0.62), (0.70, 0.22), (0.30, 0.26)], closed=True, facecolor=PALE, edgecolor=MID, linewidth=0.6, zorder=0)
        )
        ax.text(0.5, 0.06, f"C_type @ first-step K ≈ {ct:.2f}", ha="center", va="bottom", fontsize=MIN_FONT, color=JADE)

    fig.suptitle("Three product channels are not the same object", fontsize=MIN_FONT + 2, color=CHARCOAL, y=0.98)
    fig.tight_layout(rect=(0.02, 0.04, 0.98, 0.92))
    errors = figure_qa(fig, "product_archetypes")
    if errors:
        fig.savefig(out_png.with_suffix(".qa_fail.png"), dpi=300, bbox_inches="tight", pad_inches=0.2)
        raise RuntimeError("product_archetypes QA failed:\n" + "\n".join(errors[:30]))
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.2)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_hcl_fan(tree, out_png, out_pdf):
    """HCl only: one first step fans into family-size bars per material."""
    style_rc()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), sharey=True)
    for ax, mat in zip(axes, MATERIAL_ORDER):
        inits = tree[(mat, "HCl")]
        assert len(inits) == 1, (mat, len(inits))
        ctr = next(iter(inits.values()))
        sizes = sorted(ctr.values(), reverse=True)
        xs = list(range(1, len(sizes) + 1))
        ax.bar(xs, sizes, color=CRIMSON, edgecolor=CHARCOAL, linewidth=0.4, width=0.85)
        ax.axhline(0, color=CHARCOAL, lw=0.5)
        ax.set_title(f"{mat}: 1 first step → {len(sizes)} lists", fontsize=MIN_FONT, color=CHARCOAL, pad=6)
        ax.set_xlabel("full-list rank", fontsize=MIN_FONT)
        ax.set_xlim(0.3, len(sizes) + 0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=MIN_FONT)
        # annotate top bar
        ax.text(1, sizes[0] + max(sizes) * 0.03, str(sizes[0]), ha="center", va="bottom", fontsize=MIN_FONT, color=CHARCOAL)
    axes[0].set_ylabel("histories in that list", fontsize=MIN_FONT)
    fig.suptitle(r"HCl: one shared first step does not pick one later list", fontsize=MIN_FONT + 2, color=CHARCOAL, y=0.98)
    fig.tight_layout(rect=(0.03, 0.04, 0.99, 0.90))
    errors = figure_qa(fig, "hcl_fan")
    if errors:
        fig.savefig(out_png.with_suffix(".qa_fail.png"), dpi=300, bbox_inches="tight", pad_inches=0.15)
        raise RuntimeError("hcl_fan QA failed:\n" + "\n".join(errors[:30]))
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tree = load_tree()
    probe = load_probe()
    plot_product_archetypes(tree, probe, OUT / "product_archetypes.png", OUT / "product_archetypes.pdf")
    print("product_archetypes OK", flush=True)
    plot_channel_split(tree, probe, OUT / "channel_split.png", OUT / "channel_split.pdf")
    print("channel_split OK", flush=True)
    plot_hcl_fan(tree, OUT / "hcl_fan.png", OUT / "hcl_fan.pdf")
    print("hcl_fan OK", flush=True)
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
