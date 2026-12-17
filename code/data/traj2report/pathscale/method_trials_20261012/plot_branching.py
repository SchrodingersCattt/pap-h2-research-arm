#!/usr/bin/env python3
"""Branching-ratio figure: the plot mechanism papers use for competing lists.

Top lists by history count, plus one 'other' bar.
QA fails on font < 14 pt, text outside the figure, or overlapping text.
"""
from __future__ import annotations

import csv
from collections import defaultdict, Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/aisi-nas/researcher/personal/pap-h2/data/traj2report")
PUB = ROOT / "publication"
OUT = ROOT / "pathscale" / "method_trials_20261012"

CHARCOAL = "#2F2F2F"
CRIMSON = "#B50030"
OTHER = "#B7B7B7"
MIN_FONT = 14.0
TOP_N = 6

MATERIALS = ["DAP-2", "PAP-2", "PAP-H2"]
PRODUCTS = ["HCl", "H2O", "CO2"]


def product_label(p):
    return {"CO2": r"CO$_2$", "H2O": r"H$_2$O", "HCl": "HCl"}[p]


def style_rc():
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": MIN_FONT,
            "axes.labelsize": MIN_FONT,
            "axes.titlesize": MIN_FONT,
            "xtick.labelsize": MIN_FONT,
            "ytick.labelsize": MIN_FONT,
            "axes.linewidth": 0.6,
            "axes.edgecolor": CHARCOAL,
            "axes.labelcolor": CHARCOAL,
            "xtick.color": CHARCOAL,
            "ytick.color": CHARCOAL,
            "text.color": CHARCOAL,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "dejavusans",
        }
    )


def boxes_overlap(a, b, pad=2.0):
    return not (a.x1 + pad < b.x0 or b.x1 + pad < a.x0 or a.y1 + pad < b.y0 or b.y1 + pad < a.y0)


def figure_qa(fig, label: str):
    """Fail if any text is under 14 pt, outside the figure, or overlaps another text in the same panel."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    errors = []
    fig_bb = fig.bbox
    for ax in list(fig.axes) + [None]:
        if ax is not None and not ax.get_visible():
            continue
        texts = []
        if ax is None:
            texts = list(fig.texts)
        else:
            texts = (
                list(ax.texts)
                + [ax.title, ax.xaxis.label, ax.yaxis.label]
                + list(ax.get_xticklabels())
                + list(ax.get_yticklabels())
            )
        extents = []
        for t in texts:
            if t is None or not t.get_visible():
                continue
            s = t.get_text()
            if s is None or str(s).strip() == "":
                continue
            fs = float(t.get_fontsize())
            if fs + 1e-6 < MIN_FONT:
                errors.append(f"{label}: font {fs:.1f} pt < {MIN_FONT:.0f} for {s!r}")
            bb = t.get_window_extent(renderer=renderer)
            if bb.width <= 0 or bb.height <= 0:
                continue
            if bb.x0 < fig_bb.x0 - 1 or bb.x1 > fig_bb.x1 + 1 or bb.y0 < fig_bb.y0 - 1 or bb.y1 > fig_bb.y1 + 1:
                errors.append(f"{label}: text outside figure: {s!r}")
            extents.append((str(s), bb))
        for i in range(len(extents)):
            for j in range(i + 1, len(extents)):
                s1, b1 = extents[i]
                s2, b2 = extents[j]
                if boxes_overlap(b1, b2, pad=1.5):
                    errors.append(f"{label}: overlap {s1!r} vs {s2!r}")
        if ax is not None:
            ax_bb = ax.get_window_extent(renderer=renderer)
            for patch in ax.patches:
                pb = patch.get_window_extent(renderer=renderer)
                if pb.x0 < ax_bb.x0 - 2 or pb.x1 > ax_bb.x1 + 2 or pb.y0 < ax_bb.y0 - 2 or pb.y1 > ax_bb.y1 + 2:
                    errors.append(f"{label}: bar outside axes on {ax.get_title()!r}")
                    break
    return errors


def save_or_fail(fig, label, png, pdf):
    errors = figure_qa(fig, label)
    if errors:
        fail = png.with_name(png.stem + ".qa_fail.png")
        fig.savefig(fail, dpi=200, bbox_inches="tight", pad_inches=0.2)
        plt.close(fig)
        raise RuntimeError(label + " QA failed:\n" + "\n".join(errors[:25]))
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.25)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    # second pass on the saved figure is the same object; re-open not needed.
    # Re-load is unnecessary if the pre-save check included tight bbox.
    print(label, "QA pass", flush=True)


def load_lists():
    """(material, product) -> (n_first_steps, [family counts desc])."""
    tree = defaultdict(lambda: defaultdict(Counter))
    with (PUB / "members.csv").open(newline="", encoding="utf-8") as f:
        for m in csv.DictReader(f):
            if m["product"] not in PRODUCTS:
                continue
            tree[(m["material"], m["product"])][m["initiation_class_id"]][m["publication_family_id"]] += 1
    out = {}
    for key, inits in tree.items():
        counts = []
        for ctr in inits.values():
            counts.extend(ctr.values())
        counts.sort(reverse=True)
        out[key] = (len(inits), counts)
    return out


def branching_rows(counts):
    """Return (labels, fractions, is_other) for top TOP_N plus other."""
    total = sum(counts)
    head = counts[:TOP_N]
    rest_n = max(0, len(counts) - TOP_N)
    rest = sum(counts[TOP_N:])
    labels, fracs, other = [], [], []
    for i, c in enumerate(head, start=1):
        labels.append(str(i))
        fracs.append(c / total)
        other.append(False)
    if rest_n:
        labels.append(f"other ({rest_n})")
        fracs.append(rest / total)
        other.append(True)
    return labels, fracs, other


def plot_branching(data):
    style_rc()
    fig, axes = plt.subplots(3, 3, figsize=(16.2, 11.4), sharex=True)
    for row, prod in enumerate(PRODUCTS):
        for col, mat in enumerate(MATERIALS):
            ax = axes[row][col]
            n_first, counts = data[(mat, prod)]
            labels, fracs, is_other = branching_rows(counts)
            y = list(range(len(labels)))[::-1]
            colors = [OTHER if flag else CRIMSON for flag in is_other]
            ax.barh(y, fracs, color=colors, edgecolor=CHARCOAL, linewidth=0.4, height=0.72)
            ax.set_yticks(y)
            ax.set_yticklabels(labels)
            ax.set_xlim(0, 1.0)
            ax.set_ylim(-0.6, len(labels) - 0.4)
            n_lists = len(counts)
            ax.set_title(
                f"{mat}  ·  {product_label(prod)}\n{n_first} first steps, {n_lists} lists",
                fontsize=MIN_FONT,
                color=CHARCOAL,
                pad=8,
            )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if row == 2:
                ax.set_xlabel("fraction of histories", fontsize=MIN_FONT)
            if col == 0:
                ax.set_ylabel("list rank", fontsize=MIN_FONT)
    fig.suptitle(
        "Branching ratio of full bond-change lists",
        fontsize=MIN_FONT + 2,
        color=CHARCOAL,
        y=0.995,
    )
    fig.tight_layout(rect=(0.01, 0.02, 0.99, 0.96))
    save_or_fail(fig, "branching_ratio", OUT / "branching_ratio.png", OUT / "branching_ratio.pdf")


def plot_hcl(data):
    """Ranked counts for HCl only. One first step per material."""
    style_rc()
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.4), sharey=False)
    ymax = 0
    series = []
    for mat in MATERIALS:
        n_first, counts = data[(mat, "HCl")]
        assert n_first == 1
        series.append((mat, counts))
        ymax = max(ymax, counts[0])
    for ax, (mat, counts) in zip(axes, series):
        xs = list(range(1, len(counts) + 1))
        ax.bar(xs, counts, color=CRIMSON, edgecolor="white", linewidth=0.3, width=0.9)
        ax.set_xlim(0.4, len(counts) + 0.6)
        ax.set_ylim(0, ymax * 1.08)
        ax.set_yticks([50, 100, 150, 200, 250])
        step = 10 if len(counts) > 40 else 5
        ax.set_xticks([t for t in range(step, len(counts) + 1, step)])
        ax.set_title(f"{mat}: 1 first step, {len(counts)} lists", fontsize=MIN_FONT, color=CHARCOAL, pad=8)
        ax.set_xlabel("list rank", fontsize=MIN_FONT)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("histories", fontsize=MIN_FONT)
    fig.suptitle("HCl lists after the single shared first step", fontsize=MIN_FONT + 2, color=CHARCOAL, y=0.98)
    fig.tight_layout(rect=(0.02, 0.02, 0.99, 0.90))
    save_or_fail(fig, "hcl_fan", OUT / "hcl_fan.png", OUT / "hcl_fan.pdf")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_lists()
    plot_branching(data)
    plot_hcl(data)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
