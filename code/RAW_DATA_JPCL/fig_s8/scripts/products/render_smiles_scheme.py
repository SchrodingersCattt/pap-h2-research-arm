#!/usr/bin/env python3
"""Draw a left-to-right scheme whose pictures come from SMILES.

The file lists nodes and arrows. Each node is one SMILES string, depicted
with RDKit. Columns run left to right. An arrow width follows its weight.
Changing the chemistry means editing that file and running this script again.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

BOX_W = 2.20
BOX_H = 1.34
ROW_GAP = 0.08
COL_GAP = 0.70
MARGIN_X = 0.28
HEADER_H = 0.62
FOOTER_H = 0.58
PPI = 300
BOND_IN = 0.26
LABEL_PT = 8


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    written = render_scheme(spec, args.output_stem)
    manifest = write_manifest(args.spec, spec, written)
    print(manifest)
    return 0


def render_scheme(spec: dict, stem: Path) -> list[Path]:
    columns = spec["columns"]
    nodes = spec["nodes"]
    edges = spec.get("edges", [])
    ids = [node["id"] for node in nodes]
    if len(ids) != len(set(ids)):
        raise ValueError("node ids must be unique")
    by_column: list[list[dict]] = [[] for _ in columns]
    for node in nodes:
        column = node["column"]
        if not 0 <= column < len(columns):
            raise ValueError(f"column out of range for {node['id']}")
        by_column[column].append(node)
    if any(not column_nodes for column_nodes in by_column):
        raise ValueError("every column needs at least one node")
    known = set(ids)
    for edge in edges:
        if edge["source"] not in known or edge["target"] not in known:
            raise ValueError(f"arrow references an unknown node: {edge}")

    rows = max(len(column_nodes) for column_nodes in by_column)
    fig_w = MARGIN_X * 2 + len(columns) * BOX_W + (len(columns) - 1) * COL_GAP
    fig_h = HEADER_H + FOOTER_H + rows * BOX_H + (rows - 1) * ROW_GAP
    boxes = _place(by_column, fig_h)
    image_w = BOX_W - 0.08
    images = {node["id"]: depict_smiles(node["smiles"]) for node in nodes}

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
    })
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.text(MARGIN_X, fig_h - 0.22, spec["title"], ha="left", va="top", fontsize=9, fontweight="bold", color="#222222")
    for index, column in enumerate(columns):
        x = MARGIN_X + index * (BOX_W + COL_GAP)
        ax.text(x + BOX_W / 2, fig_h - 0.46, column["label"], ha="center", va="top", fontsize=8, color="#444444")

    weights = [edge["weight"] for edge in edges if edge.get("weight")]
    max_weight = max(weights) if weights else 1
    lookup = {node["id"]: boxes[node["id"]] for node in nodes}
    arrivals: dict[str, list[dict]] = {}
    for edge in edges:
        arrivals.setdefault(edge["target"], []).append(edge)
    for edge in edges:
        src = lookup[edge["source"]]
        dst = lookup[edge["target"]]
        weight = edge.get("weight") or 0
        width = 0.6 if weight == 0 else 0.6 + 2.2 * (weight / max_weight) ** 0.5
        y1 = src["y"] + 0.24 + src["image_h"] / 2
        group = arrivals[edge["target"]]
        slot = group.index(edge)
        span = dst["image_h"] * 0.72
        y2 = dst["y"] + 0.24 + dst["image_h"] / 2
        if len(group) > 1:
            y2 = y2 - span / 2 + span * slot / (len(group) - 1)
        ax.add_patch(FancyArrowPatch(
            (src["x"] + BOX_W, y1),
            (dst["x"], y2),
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=width,
            color="#4A4A4A",
            alpha=0.55,
            shrinkA=1,
            shrinkB=1,
            connectionstyle="arc3,rad=0.0",
            zorder=2,
        ))

    for node in nodes:
        box = boxes[node["id"]]
        outlet = bool(node.get("outlet"))
        ax.add_patch(FancyBboxPatch(
            (box["x"], box["y"]),
            BOX_W,
            BOX_H,
            boxstyle="square,pad=0",
            facecolor="white",
            edgecolor="#9A3B3B" if outlet else "#222222",
            linewidth=1.15 if outlet else 0.6,
            zorder=3,
        ))
        image = images[node["id"]]
        area_w = image_w
        area_h = box["image_h"]
        draw_w = image.width / PPI
        draw_h = image.height / PPI
        fit = min(area_w / draw_w, area_h / draw_h, 1)
        draw_w *= fit
        draw_h *= fit
        left = box["x"] + 0.04 + (area_w - draw_w) / 2
        bottom = box["y"] + 0.24 + (area_h - draw_h) / 2
        ax.imshow(
            image,
            extent=(left, left + draw_w, bottom, bottom + draw_h),
            interpolation="lanczos",
            zorder=4,
            aspect="auto",
        )
        ax.text(
            box["x"] + BOX_W / 2,
            box["y"] + 0.12,
            node["caption"],
            ha="center",
            va="center",
            fontsize=8,
            color="#222222",
            zorder=5,
        )

    ax.text(MARGIN_X, 0.16, spec["footer"], ha="left", va="bottom", fontsize=7.5, color="#333333")
    fig.subplots_adjust(0, 0, 1, 1)
    stem.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in ("pdf", "svg", "png"):
        path = stem.with_suffix(f".{ext}")
        fig.savefig(path, dpi=600 if ext == "png" else None)
        written.append(path)
    plt.close(fig)
    return written


def _place(by_column: list[list[dict]], fig_h: float) -> dict[str, dict]:
    boxes = {}
    rows = max(len(column_nodes) for column_nodes in by_column)
    stack_h = rows * BOX_H + (rows - 1) * ROW_GAP
    top = FOOTER_H + stack_h
    for index, column_nodes in enumerate(by_column):
        used = len(column_nodes) * BOX_H + (len(column_nodes) - 1) * ROW_GAP
        y_top = FOOTER_H + (stack_h + used) / 2 - BOX_H
        x = MARGIN_X + index * (BOX_W + COL_GAP)
        for node in column_nodes:
            image_h = BOX_H - 0.28
            boxes[node["id"]] = {"x": x, "y": y_top, "image_h": image_h}
            y_top -= BOX_H + ROW_GAP
    if top > fig_h:
        raise RuntimeError("scheme boxes exceed the figure")
    return boxes


def depict_smiles(smiles: str) -> Image.Image:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    if mol.GetRingInfo().NumRings() == 0:
        for atom in mol.GetAtoms():
            if atom.GetSymbol() == "C":
                atom.SetProp("atomLabel", "C")
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol)
    side = int(3.4 * PPI)
    drawer = rdMolDraw2D.MolDraw2DCairo(side, side)
    options = drawer.drawOptions()
    options.bondLineWidth = 1.5 / 72 * PPI
    options.padding = 0.02
    options.fixedBondLength = BOND_IN * PPI
    options.clearBackground = True
    options.backgroundColour = (1, 1, 1)
    label_px = LABEL_PT / 72 * PPI
    options.minFontSize = int(label_px)
    options.maxFontSize = int(label_px)
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    image = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")
    return _crop_white(image)


def _crop_white(image: Image.Image, pad: int = 10) -> Image.Image:
    mask = image.convert("L").point(lambda value: 255 if value < 248 else 0)
    box = mask.getbbox()
    if box is None:
        return image
    left, top, right, bottom = box
    return image.crop((
        max(0, left - pad),
        max(0, top - pad),
        min(image.width, right + pad),
        min(image.height, bottom + pad),
    ))


def write_manifest(spec_path: Path, spec: dict, outputs: list[Path]) -> Path:
    manifest = {
        "schema": "smiles-scheme-v1",
        "spec": str(spec_path),
        "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
        "claim": spec["claim"],
        "nodes": [{"id": node["id"], "smiles": node["smiles"], "column": node["column"]} for node in spec["nodes"]],
        "outputs": {
            path.name: {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in outputs
        },
    }
    path = outputs[0].with_name("figure_manifest.json")
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    raise SystemExit(main())
