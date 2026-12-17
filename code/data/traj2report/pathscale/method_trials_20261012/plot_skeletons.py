#!/usr/bin/env python3
"""Draw connectivity skeletons in the order they first appear.

Bond order is not assigned. Names are not assigned.
The string under each drawing is the ReacNet connectivity, unchanged.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

SMILES_DIR = Path("/aisi-nas/researcher/personal/pap-h2/data/traj2report/report/smiles")
OUT = Path("/aisi-nas/researcher/personal/pap-h2/data/traj2report/pathscale/method_trials_20261012")

CHARCOAL = "#2F2F2F"
MIN_FONT = 14.0
ATOM = re.compile(r"\[[^\]]+\]|Br|Cl|[BCNOSPFIbcnosp]")


def heavy(smiles: str) -> int:
    n = 0
    for tok in ATOM.findall(smiles):
        if tok.startswith("["):
            inner = re.sub(r"^\d+", "", tok[1:-1])
            if inner.startswith("H") and not inner.startswith(("He", "Hf", "Ho", "Hs")):
                continue
            n += 1
        else:
            n += 1
    return n


def contains_carbon(smiles: str) -> bool:
    return "C" in smiles.replace("Cl", "")


def first_path_skeletons(md: Path, limit: int = 8):
    text = md.read_text(encoding="utf-8")
    blocks = text.split("## 路径 ")
    # Prefer a path that actually contains the NCO fragment as its own molecule.
    chosen = None
    for block in blocks[1:]:
        lines = [ln.strip() for ln in block.splitlines() if "->" in ln]
        seen = []
        for ln in lines:
            _, right = ln.split("->", 1)
            for part in right.split("+"):
                part = part.strip()
                if not part or not contains_carbon(part):
                    continue
                h = heavy(part)
                if h < 2 or h > 6:
                    continue
                if part not in seen:
                    seen.append(part)
        if not seen:
            continue
        if chosen is None:
            chosen = seen
        if any(s in {"NCO", "[H]NCO", "[H]N([H])C(O)O"} for s in seen):
            chosen = seen
            break
    return (chosen or [])[:limit]


def mol_from_connectivity(smiles: str):
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None
    # Draw only the atoms in the string. Do not fill valence with extra H.
    for atom in mol.GetAtoms():
        atom.SetNoImplicit(True)
    try:
        Chem.rdDepictor.Compute2DCoords(mol)
    except Exception:
        return None
    return mol


def render_mol(mol, w=480, h=340):
    drawer = rdMolDraw2D.MolDraw2DCairo(w, h)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.0
    opts.padding = 0.22
    opts.clearBackground = True
    # Floor low enough that a cage of explicit H does not pile letters
    # on top of each other. Small molecules still use the larger size.
    opts.minFontSize = 14
    opts.maxFontSize = 28
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    import io
    from PIL import Image

    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")


def boxes_overlap(a, b, pad=1.5):
    return not (a.x1 + pad < b.x0 or b.x1 + pad < a.x0 or a.y1 + pad < b.y0 or b.y1 + pad < a.y0)


def figure_qa(fig, label):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    errors = []
    fig_bb = fig.bbox
    groups = []
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        texts = list(ax.texts) + [ax.title, ax.xaxis.label, ax.yaxis.label]
        extents = []
        for t in texts:
            if t is None or not t.get_visible():
                continue
            s = t.get_text()
            if not s or not str(s).strip():
                continue
            if float(t.get_fontsize()) + 1e-6 < MIN_FONT:
                errors.append(f"{label}: font {float(t.get_fontsize()):.1f} for {s!r}")
            bb = t.get_window_extent(renderer=renderer)
            if bb.x0 < fig_bb.x0 - 2 or bb.x1 > fig_bb.x1 + 2 or bb.y0 < fig_bb.y0 - 2 or bb.y1 > fig_bb.y1 + 2:
                errors.append(f"{label}: outside {s!r}")
            extents.append((str(s), bb))
        for i in range(len(extents)):
            for j in range(i + 1, len(extents)):
                s1, b1 = extents[i]
                s2, b2 = extents[j]
                if boxes_overlap(b1, b2):
                    errors.append(f"{label}: overlap {s1!r} vs {s2!r}")
    for t in fig.texts:
        s = t.get_text()
        if not s or not str(s).strip():
            continue
        if float(t.get_fontsize()) + 1e-6 < MIN_FONT:
            errors.append(f"{label}: font {float(t.get_fontsize()):.1f} for {s!r}")
        bb = t.get_window_extent(renderer=renderer)
        if bb.x0 < fig_bb.x0 - 2 or bb.x1 > fig_bb.x1 + 2 or bb.y0 < fig_bb.y0 - 2 or bb.y1 > fig_bb.y1 + 2:
            errors.append(f"{label}: outside {s!r}")
    return errors


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for material in ("DAP-2", "PAP-2", "PAP-H2"):
        seq = first_path_skeletons(SMILES_DIR / f"{material}_CO2.md", limit=7)
        rows.append((material, seq))
        print(material, len(seq), seq, flush=True)

    n = max(len(seq) for _, seq in rows)
    # Inches match the slide slot, so 14 pt here is 14 pt on the slide.
    fig, axes = plt.subplots(3, n, figsize=(12.35, 4.20))
    if n == 1:
        axes = axes.reshape(3, 1)
    for r, (material, seq) in enumerate(rows):
        for c in range(n):
            ax = axes[r][c]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_facecolor("white")
            if c >= len(seq):
                ax.axis("off")
                continue
            mol = mol_from_connectivity(seq[c])
            if mol is None:
                ax.axis("off")
                continue
            img = render_mol(mol)
            ax.imshow(img)
            label = seq[c] if len(seq[c]) <= 14 else f"{heavy(seq[c])} heavy atoms"
            ax.set_xlabel(label, fontsize=MIN_FONT, color=CHARCOAL, labelpad=1)
            if c == 0:
                ax.set_ylabel(material, fontsize=MIN_FONT, color=CHARCOAL, labelpad=4)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.98, bottom=0.08, wspace=0.12, hspace=0.62)
    errors = figure_qa(fig, "skeletons")
    png = OUT / "skeleton_sequence.png"
    pdf = OUT / "skeleton_sequence.pdf"
    if errors:
        fig.savefig(png.with_name("skeleton_sequence.qa_fail.png"), dpi=160)
        raise RuntimeError("skeleton QA failed:\n" + "\n".join(errors[:20]))
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    print("QA pass", png, flush=True)


if __name__ == "__main__":
    main()
