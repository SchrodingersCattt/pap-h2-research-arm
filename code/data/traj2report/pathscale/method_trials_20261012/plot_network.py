#!/usr/bin/env python3
"""Reaction-network drawings for PAP-H2 paths that reach CO2.

Structures are ReacNet connectivity. Bond order is not assigned.
Counts are step occurrences, not yields.
"""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

OUT = Path("/aisi-nas/researcher/personal/pap-h2/data/traj2report/pathscale/method_trials_20261012")
CHARCOAL = "#2F2F2F"
MIN_FONT = 14.0

plt.rcParams.update({
    "font.family": "Arial",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.color": CHARCOAL,
    "axes.labelcolor": CHARCOAL,
})


def mol_from_connectivity(smiles: str):
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetNoImplicit(True)
    try:
        Chem.rdDepictor.Compute2DCoords(mol)
    except Exception:
        return None
    return mol


def render_mol(mol, w=360, h=240):
    drawer = rdMolDraw2D.MolDraw2DCairo(w, h)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.0
    opts.padding = 0.16
    opts.clearBackground = True
    opts.minFontSize = 16
    opts.maxFontSize = 28
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")


def boxes_overlap(a, b, pad=2.0):
    return not (a.x1 + pad < b.x0 or b.x1 + pad < a.x0 or a.y1 + pad < b.y0 or b.y1 + pad < a.y0)


def figure_qa(fig, label):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    errors = []
    fig_bb = fig.bbox
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        texts = list(ax.texts) + [ax.title, ax.xaxis.label, ax.yaxis.label]
        extents = []
        for text in texts:
            if text is None or not text.get_visible():
                continue
            content = text.get_text()
            if not content or not str(content).strip():
                continue
            if float(text.get_fontsize()) + 1e-6 < MIN_FONT:
                errors.append(f"{label}: font {float(text.get_fontsize()):.1f} for {content!r}")
            bb = text.get_window_extent(renderer=renderer)
            if bb.x0 < fig_bb.x0 - 2 or bb.x1 > fig_bb.x1 + 2 or bb.y0 < fig_bb.y0 - 2 or bb.y1 > fig_bb.y1 + 2:
                errors.append(f"{label}: outside {content!r}")
            extents.append((str(content), bb))
        for i in range(len(extents)):
            for j in range(i + 1, len(extents)):
                s1, b1 = extents[i]
                s2, b2 = extents[j]
                if boxes_overlap(b1, b2):
                    errors.append(f"{label}: overlap {s1!r} vs {s2!r}")
    return errors


def draw_mol(ax, smiles, x, y, label_above=False, label_right=False, w=1.25, h=0.78):
    mol = mol_from_connectivity(smiles)
    if mol is None:
        raise RuntimeError(smiles)
    ax.imshow(
        render_mol(mol),
        extent=(x - w / 2, x + w / 2, y - h / 2, y + h / 2),
        zorder=3,
        interpolation="bilinear",
    )
    label = smiles if len(smiles) <= 14 else "6 heavy atoms"
    if label_right:
        ax.text(x + w / 2 + 0.08, y, label, ha="left", va="center", fontsize=MIN_FONT, color=CHARCOAL, zorder=4)
    elif label_above:
        ax.text(x, y + h / 2 + 0.04, label, ha="center", va="bottom", fontsize=MIN_FONT, color=CHARCOAL, zorder=4)
    else:
        ax.text(x, y - h / 2 - 0.02, label, ha="center", va="top", fontsize=MIN_FONT, color=CHARCOAL, zorder=4)


def draw_source(ax, x, y):
    patch = FancyBboxPatch(
        (x - 0.78, y - 0.34), 1.56, 0.68,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="white", edgecolor=CHARCOAL, linewidth=1.2, zorder=3,
    )
    ax.add_patch(patch)
    ax.text(x, y, "PAP-H2", ha="center", va="center", fontsize=16, color=CHARCOAL, zorder=4)


def draw_co2(ax, x, y):
    ax.text(x, y, r"CO$_2$", ha="center", va="center", fontsize=20, color=CHARCOAL, zorder=4)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        zorder=2,
        arrowprops=dict(
            arrowstyle="-|>",
            color=CHARCOAL,
            lw=1.3,
            shrinkA=14,
            shrinkB=14,
            mutation_scale=12,
            connectionstyle="arc3,rad=0",
        ),
    )


def both_ways(ax, x1, y1, x2, y2, gap=0.11):
    dx, dy = x2 - x1, y2 - y1
    length = (dx * dx + dy * dy) ** 0.5
    ox, oy = -dy / length * gap, dx / length * gap
    arrow(ax, x1 + ox, y1 + oy, x2 + ox, y2 + oy)
    arrow(ax, x2 - ox, y2 - oy, x1 - ox, y1 - oy)


def blank(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor("white")


def save(fig, name):
    errors = figure_qa(fig, name)
    png = OUT / f"{name}.png"
    pdf = OUT / f"{name}.pdf"
    if errors:
        fig.savefig(png.with_name(f"{name}.qa_fail.png"), dpi=160)
        raise RuntimeError(name + " QA failed:\n" + "\n".join(errors[:24]))
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    print("QA pass", png, flush=True)


def plot_repeated():
    # Inches match the slide slot.
    fig = plt.figure(figsize=(12.35, 4.35), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    blank(ax)
    ax.set_xlim(0, 12.35)
    ax.set_ylim(0, 4.35)
    ax.set_aspect("equal", adjustable="box")

    draw_mol(ax, "NCO", 2.15, 2.20)
    draw_mol(ax, "[H]NCO", 5.05, 2.20)
    both_ways(ax, 2.85, 2.20, 4.35, 2.20)

    draw_mol(ax, "OC(O)O", 7.55, 3.05, label_above=True)
    draw_mol(ax, "[H]OC(O)O", 7.55, 1.15)
    draw_mol(ax, "[H]OC(O)O[H]", 10.55, 3.05, label_above=True)
    draw_co2(ax, 10.55, 1.15)
    both_ways(ax, 7.55, 2.55, 7.55, 1.65)
    both_ways(ax, 8.25, 3.05, 9.85, 3.05)
    both_ways(ax, 8.25, 1.15, 9.85, 1.15)
    save(fig, "network_repeated")
    plt.close(fig)


def plot_schemes():
    fig_w, fig_h = 12.35, 4.55
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    panels = [
        (0.10, 3.70, "First step only"),
        (3.95, 4.70, "Most common full lists"),
        (8.80, 3.40, "One far list"),
    ]
    axes = []
    ax_h = 3.50
    for left, width, title in panels:
        ax = fig.add_axes([left / fig_w, 0.06, width / fig_w, ax_h / fig_h])
        blank(ax)
        ax.set_xlim(0, width)
        ax.set_ylim(0, ax_h)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=16, color=CHARCOAL, pad=6)
        axes.append(ax)

    ax = axes[0]
    draw_source(ax, 0.90, 1.75)
    draw_mol(ax, "[H]O[H]", 2.85, 2.85, w=1.00, h=0.62)
    draw_mol(ax, "[H]O", 2.85, 1.75, w=1.00, h=0.62)
    draw_mol(ax, "[H]Cl", 2.85, 0.65, w=1.00, h=0.62)
    arrow(ax, 1.70, 2.05, 2.25, 2.70)
    arrow(ax, 1.70, 1.75, 2.25, 1.75)
    arrow(ax, 1.70, 1.45, 2.25, 0.85)

    ax = axes[1]
    draw_co2(ax, 0.70, 2.85)
    draw_co2(ax, 0.70, 1.70)
    draw_mol(ax, "[H]OC(O)O", 2.15, 1.70, w=1.00, h=0.58)
    draw_mol(ax, "[H]OC(O)O[H]", 3.70, 1.70, w=1.00, h=0.58)
    arrow(ax, 1.05, 1.70, 1.60, 1.70)
    arrow(ax, 2.70, 1.70, 3.15, 1.70)
    draw_co2(ax, 0.70, 0.55)
    draw_mol(ax, "[H]OC(O)O", 2.15, 0.55, w=1.00, h=0.58)
    draw_mol(ax, "OC(O)O", 3.70, 0.55, w=1.00, h=0.58)
    arrow(ax, 1.05, 0.55, 1.60, 0.55)
    arrow(ax, 2.70, 0.55, 3.15, 0.55)

    ax = axes[2]
    draw_mol(ax, "[H]CN", 0.70, 2.75, label_right=True, w=1.00, h=0.62)
    draw_mol(ax, "[H]OC([H])N", 0.70, 1.75, label_right=True, w=1.00, h=0.62)
    draw_mol(ax, "[H]C(N)O", 0.70, 0.75, label_right=True, w=1.00, h=0.62)
    arrow(ax, 0.70, 2.40, 0.70, 2.10)
    arrow(ax, 0.70, 1.40, 0.70, 1.10)

    save(fig, "network_schemes")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plot_repeated()
    plot_schemes()


if __name__ == "__main__":
    main()
