#!/usr/bin/env python3
"""Render controlled-material SI A-site reaction schemes as 3D structure panels.

One A4-width, single-column figure is emitted for each controlled material. Each
cell shows one reaction channel:
    parent A  (+  ClO4-)  →  product A'  (+  HClO4)
with MatterVis-rendered species panels.

Atom colors are overridden to a muted publication palette by monkey-patching
the MatterVis planning module before rendering.
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from _lib.heating_colors import ATOM_COLORS

# Publication atom colors (override MatterVis Jmol defaults)

DPI = 600
A4_W_MM = 210.0
PAGE_MARGIN_MM = 1.0
CELL_GAP_MM = 1.5
FIGURE_W_PX = round(A4_W_MM / 25.4 * DPI)
PAGE_MARGIN_PX = round(PAGE_MARGIN_MM / 25.4 * DPI)
CELL_GAP_PX = round(CELL_GAP_MM / 25.4 * DPI)
ORTHO_SCALE = 4.5 / 1.6
EMBED_SEED = 20260907
MATERIALS = ("DAP-2", "PAP-2", "PAP-H2")
MATERIAL_STEMS = {"DAP-2": "si_reactions_dap2", "PAP-2": "si_reactions_pap2", "PAP-H2": "si_reactions_paph2"}
# Channels removed from the publication scheme set: PAP-H2 C3-beta C-H transfer
# to ClO4- has only non-persistent ReacNet occurrences (H returns to C3-beta).
EXCLUDED_CANONICAL_CHANNELS = {"HT-C3b-ClO4"}
LABEL_FONT_FAMILY = "Arial"

_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SUP = {"²⁺": "^{2{+}}", "⁺": "^{+}", "⁻": "^{-}", "–": "^{-}"}


def formula_mathtext(formula: str) -> str:
    """Convert a registry Unicode formula (e.g. H₂hpz²⁺, ClO₄–) to upright mathtext."""
    body, charge = formula, ""
    for suffix in ("²⁺", "⁺", "⁻", "–"):
        if body.endswith(suffix):
            body, charge = body[: -len(suffix)], _SUP[suffix]
            break
    out = []
    for ch in body:
        if ch in "₀₁₂₃₄₅₆₇₈₉":
            out.append("_" + ch.translate(_SUB))
        else:
            out.append(ch)
    return r"$\mathrm{" + "".join(out) + charge + "}$"


# Ring-opened C-N products keep the parent composition but are no longer the
# cyclic dication, so they are labeled by molecular formula (checked against
# the registry SMILES atom counts), not by the parent ring name.
RING_OPENED_FORMULA = {
    "DAP2_CN_product": r"$\mathrm{C_6H_{14}N_2^{2{+}}}$",
    "PAP2_CN_product": r"$\mathrm{C_4H_{12}N_2^{2{+}}}$",
    "PAPH2_C2_CN_product": r"$\mathrm{C_5H_{14}N_2^{2{+}}}$",
    "PAPH2_C3_CN_product": r"$\mathrm{C_5H_{14}N_2^{2{+}}}$",
}


def label_mathtext(label: str) -> str:
    """Convert a registry channel label to mathtext with locants and true minus."""
    text = label.replace("ClO₄–", formula_mathtext("ClO₄–"))
    for arc in ("2", "3"):
        sub = "₂" if arc == "2" else "₃"
        text = text.replace(f"C{sub}–α–H", f"C{arc}-$\\alpha$ C–H")
        text = text.replace(f"C{sub}–β–H", f"C{arc}-$\\beta$ C–H")
        text = text.replace(f"C{sub}–N", f"C{arc}–N")
    return text


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arial_label(text: str) -> str:
    """Return publication label text without modifying chemical typography."""
    return text

def smiles_to_xyz(smiles: str) -> str:
    from rdkit import Chem; from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None: raise ValueError(f"Cannot parse: {smiles}")
    for a in mol.GetAtoms():
        s, d = a.GetSymbol(), a.GetDegree()
        if s == "N" and d == 4: a.SetFormalCharge(1)
        elif s == "Cl" and d == 4: a.SetFormalCharge(3)
        elif s == "O" and d == 1:
            for b in a.GetBonds():
                if b.GetOtherAtom(a).GetSymbol() == "Cl" and b.GetBondTypeAsDouble() == 1.0:
                    a.SetFormalCharge(-1)
    try: Chem.SanitizeMol(mol)
    except: Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    params = AllChem.ETKDGv3()
    params.randomSeed = EMBED_SEED
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise ValueError(f"Cannot embed: {smiles}")
    try: AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    except: AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    return Chem.MolToXYZBlock(mol)

def render_species(xyz_path: Path, png_path: Path, width: int = 360) -> None:
    """Render with the public MatterVis CLI and the declared atom palette."""
    from ase.io import read as ase_read

    inspect_cmd = ["mat-vis", "inspect", str(xyz_path), "--json"]
    inspected = subprocess.run(inspect_cmd, capture_output=True, text=True, timeout=120, check=True)
    cmd = ["mat-vis", "render", str(xyz_path), "-o", str(png_path),
           "--backend", "cpu", "--renderer", "batch", "--style", "ball_stick",
           "--orthogonal", "--show-hydrogen", "--no-axes", "--no-cell",
           "--width", str(width), "--height", "300", "--scale", "2",
           "--atom-scale", "0.55", "--bond-radius", "0.04",
           "--camera-axis", "c", "--camera-distance", "2.0", "--ortho-scale", str(ORTHO_SCALE), "--json"]
    present = set(ase_read(xyz_path).get_chemical_symbols())
    for element, color in ATOM_COLORS.items():
        if element in present:
            cmd.extend(["--atom-group", f"element:{element}", f"color={color}"])
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=True)
    record = json.loads(result.stdout)
    pixels = np.asarray(Image.open(png_path).convert("RGB"))
    y, x = np.where(np.any(pixels < 245, axis=2))
    clearance = min(x.min(), y.min(), pixels.shape[1] - 1 - x.max(), pixels.shape[0] - 1 - y.max()) if len(x) else -1
    if clearance < 8:
        raise ValueError(f"{xyz_path}: rendered structure is clipped or blank (clearance {clearance} px)")
    png_path.with_suffix(".render.json").write_text(
        json.dumps({"inspect_command": inspect_cmd, "inspect": json.loads(inspected.stdout),
                    "command": cmd, "result": record, "edge_clearance_px": int(clearance)}, indent=2) + "\n",
        encoding="utf-8",
    )

def get_font(size_pt: float) -> ImageFont.FreeTypeFont:
    """Measure line wrapping with the same Arial font used for vector text."""
    from matplotlib.font_manager import findfont
    return ImageFont.truetype(findfont("Arial", fallback_to_default=False), round(size_pt / 72 * DPI))


def get_graph_font(size_pt: float) -> ImageFont.FreeTypeFont:
    """Use Arial for raw graph strings while retaining every original character."""
    return get_font(size_pt)

def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """Wrap a SMILES string without changing its concatenated contents."""
    lines: list[str] = []
    remaining = text
    while remaining:
        lo, hi = 1, len(remaining)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if draw.textlength(remaining[:mid], font=font) <= width:
                lo = mid
            else:
                hi = mid - 1
        lines.append(remaining[:lo])
        remaining = remaining[lo:]
    return lines


def cell_layout(species, rkeys, pkeys, cw):
    """Return raw-string wrapping and a height that preserves 10 pt labels."""
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1), "white"))
    title_font = get_font(10.0)
    formula_font = get_font(10.0)
    smiles_font = get_graph_font(10.0)
    all_keys = rkeys + pkeys
    plus_gap = 105
    arrow_gap = 135
    operator_width = plus_gap * max(0, len(all_keys) - 2) + arrow_gap
    panel_width = (cw - 2 * 16 - operator_width) // len(all_keys)
    wrapped = {
        key: wrap_text(measure, species[key]["smiles"], smiles_font, panel_width - 8)
        for key in all_keys
    }
    line_height = measure.textbbox((0, 0), "Ag", font=smiles_font)[3] + 8
    formula_height = measure.textbbox((0, 0), "Ag", font=formula_font)[3]
    text_height = max(len(lines) for lines in wrapped.values()) * line_height
    image_y = 125
    image_h = 300
    formula_y = image_y + image_h + 20
    smiles_y = formula_y + max(formula_height, 150) + 35
    height = smiles_y + text_height + 28
    return {
        "formula_font": formula_font,
        "image_h": image_h,
        "image_y": image_y,
        "line_height": line_height,
        "panel_width": panel_width,
        "plus_gap": plus_gap,
        "arrow_gap": arrow_gap,
        "smiles_font": smiles_font,
        "smiles_y": smiles_y,
        "title_font": title_font,
        "title_y": 16,
        "formula_y": formula_y,
        "wrapped": wrapped,
        "height": height,
    }


def compose_cell(panels, species, rkeys, pkeys, label, material, cw):
    layout = cell_layout(species, rkeys, pkeys, cw)
    ch = layout["height"]
    canvas = Image.new("RGB", (cw, ch), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    margin = 16
    text = [{"x": margin, "y": layout["title_y"], "text": f"{material}: {label_mathtext(label)}", "ha": "left"}]
    all_k = rkeys + pkeys
    x = margin
    for i, k in enumerate(all_k):
        p = panels[k]
        if p.width > layout["panel_width"] - 8 or p.height > layout["image_h"]:
            scale = min((layout["panel_width"] - 8) / p.width, layout["image_h"] / p.height)
            p = p.resize((int(p.width * scale), int(p.height * scale)), Image.Resampling.LANCZOS)
        canvas.paste(p, (x + (layout["panel_width"] - p.width) // 2,
                         layout["image_y"] + (layout["image_h"] - p.height) // 2))
        formula = RING_OPENED_FORMULA.get(k) or formula_mathtext(species[k]["display_formula"])
        text.append({"x": x + layout["panel_width"] / 2, "y": layout["formula_y"], "text": formula, "ha": "center"})
        # Preserve the original ReacNet string byte-for-byte except for visual line breaks.
        smiles_lines = layout["wrapped"][k]
        if "".join(smiles_lines) != species[k]["smiles"]:
            raise ValueError(f"wrapped graph string changed for {k}")
        for line_index, line in enumerate(smiles_lines):
            text.append({"x": x + layout["panel_width"] / 2,
                         "y": layout["smiles_y"] + line_index * layout["line_height"],
                         "text": line, "ha": "center"})
        x += layout["panel_width"]
        if i == len(rkeys) - 1:
            cy = layout["image_y"] + layout["image_h"] // 2
            draw.line((x + 12, cy, x + 108, cy), fill=(60, 60, 60), width=24)
            draw.polygon([(x + 123, cy), (x + 84, cy - 33), (x + 84, cy + 33)], fill=(60, 60, 60))
            x += layout["arrow_gap"]
        elif i < len(all_k) - 1:
            cy = layout["image_y"] + layout["image_h"] // 2
            draw.line((x + 24, cy, x + 81, cy), fill=(90, 90, 90), width=18)
            draw.line((x + 54, cy - 30, x + 54, cy + 30), fill=(90, 90, 90), width=18)
            x += layout["plus_gap"]
    return canvas, text


def material_figure(panels, species, cells):
    """Compose one full-width, single-column figure for one material."""
    cell_width = FIGURE_W_PX - 2 * PAGE_MARGIN_PX
    rendered_cells = [compose_cell(panels, species, rk, pk, label, material, cell_width)
                      for material, label, rk, pk in cells]
    figure_height = (
        2 * PAGE_MARGIN_PX
        + sum(cell.height for cell, _ in rendered_cells)
        + CELL_GAP_PX * (len(rendered_cells) - 1)
    )
    # Three-row sheets retain unused bottom padding from the last cell.
    # Trim just that empty page boundary; labels remain at their native 10 pt.
    if len(cells) == 3:
        figure_height -= 24
    figure = Image.new("RGB", (FIGURE_W_PX, figure_height), (255, 255, 255))
    y = PAGE_MARGIN_PX
    text = []
    for cell, labels in rendered_cells:
        figure.paste(cell, (PAGE_MARGIN_PX, y))
        text.extend({**label, "x": label["x"] + PAGE_MARGIN_PX, "y": label["y"] + y} for label in labels)
        y += cell.height + CELL_GAP_PX
    return figure, text


def crop_to_ink(figure: Image.Image, threshold: int = 245, pad: int = 24) -> Image.Image:
    """Remove only contiguous outer background while retaining a safety band."""
    pixels = np.asarray(figure.convert("RGB"))
    rows, columns = np.nonzero(np.any(pixels < threshold, axis=2))
    if not len(columns):
        raise RuntimeError("reaction-scheme figure contains no visible content")
    left = max(0, int(columns.min()) - pad)
    top = max(0, int(rows.min()) - pad)
    right = min(figure.width, int(columns.max()) + 1 + pad)
    bottom = min(figure.height, int(rows.max()) + 1 + pad)
    return figure.crop((left, top, right, bottom))


def save_figure(figure, text, output_dir: Path, stem: str) -> dict[str, str]:
    """Embed structure images and write all labels as Arial 10 pt vector text."""
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.font_manager import findfont

    findfont("Arial", fallback_to_default=False)
    mpl.rcParams.update({"font.family": "Arial", "font.size": 10, "mathtext.fontset": "custom",
                         "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                         "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": None})
    fig = Figure(figsize=(A4_W_MM / 25.4, figure.height / DPI), dpi=DPI, facecolor="white")
    FigureCanvasAgg(fig)
    axis = fig.add_axes([0, 0, 1, 1])
    axis.imshow(np.asarray(figure), interpolation="none", extent=[0, figure.width, figure.height, 0])
    axis.set(xlim=(0, figure.width), ylim=(figure.height, 0))
    axis.set_axis_off()
    artists = [axis.text(item["x"], item["y"], item["text"], ha=item["ha"], va="top", fontsize=10,
                         color="#2D2D2D" if item["text"].startswith("[") else "black") for item in text]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas_width, canvas_height = fig.canvas.get_width_height()
    boxes = []
    for i, artist in enumerate(artists):
        box = artist.get_window_extent(renderer)
        if artist.get_fontproperties().get_name() != "Arial" or artist.get_fontsize() != 10.0:
            raise ValueError(f"{stem}: text is not Arial 10 pt")
        boxes.append({"id": f"text-{i}", "text": artist.get_text(),
                      "text_bbox_px": [float(box.x0), float(canvas_height-box.y1), float(box.x1), float(canvas_height-box.y0)],
                      "container_bbox_px": [0, 0, canvas_width, canvas_height], "min_padding_px": 2,
                      "font_name": "Arial", "font_size_pt": 10.0})
    qa = output_dir / "_qa"; qa.mkdir(parents=True, exist_ok=True)
    (qa / f"{stem}.text-containment.json").write_text(json.dumps({"panel": stem, "records": boxes}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    svg_path = output_dir / f"{stem}.svg"
    for path in (png_path, pdf_path, svg_path):
        fig.savefig(path, dpi=DPI, bbox_inches=None, facecolor="white")
        if path.suffix == ".svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    fig.clear()
    return {path.name: sha256(path) for path in (png_path, pdf_path, svg_path)}

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", type=Path, default=Path("data/heating/ft_iter7/reacnet-si01-10fs/reaction_naming_registry.json"))
    p.add_argument("--output-dir", type=Path, default=Path("figures/heating/ft_iter7/reacnet-si01-10fs/si_reactions"))
    p.add_argument("--skip-render", action="store_true")
    p.add_argument("--panel-dir", type=Path, default=None,
                   help="explicit directory of source panels when --skip-render is used")
    return p.parse_args()

def main():
    args = parse_args()
    reg = json.loads(args.registry.read_text(encoding="utf-8"))
    qa = args.output_dir / "_qa"; qa.mkdir(parents=True, exist_ok=True)
    panels = {}
    panel_inputs = []
    for sid, spec in reg["species"].items():
        xp = qa / f"{sid}.xyz"
        pp = (args.panel_dir if args.panel_dir else qa) / f"{sid}.png"
        if args.skip_render and not pp.is_file():
            raise FileNotFoundError(f"--skip-render requires the existing source panel: {pp}")
        if not args.skip_render:
            print(f"  {sid}: {spec['name']}")
            xp.write_text(smiles_to_xyz(spec["smiles"]), encoding="utf-8")
            render_species(xp, pp, width=600 if sid in RING_OPENED_FORMULA else 360)
        panels[sid] = Image.open(pp).convert("RGB")
        panel_inputs.append({"species": sid, "path": str(pp), "sha256": sha256(pp)})

    mat_map = reg["material_species"]
    cells_by_material = {material: [] for material in MATERIALS}
    for mat in MATERIALS:
        mm = mat_map[mat]
        for cn, ch in reg["channels"].items():
            if "canonical_channel_id" not in ch:
                continue
            if ch["canonical_channel_id"] in EXCLUDED_CANONICAL_CHANNELS:
                continue
            if mat not in ch["materials"]: continue
            rk = [mm["parent"] if r == "parent" else "ClO4_minus" for r in ch["reactant_species"]]
            pk = [mm.get(r, "HClO4") if r != "HClO4" else "HClO4" for r in ch["product_species"]]
            cells_by_material[mat].append((mat, ch["display_label"], rk, pk))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        (args.output_dir / f"si_reactions.{extension}").unlink(missing_ok=True)
    material_figures = {}
    for material in MATERIALS:
        figure, text = material_figure(panels, reg["species"], cells_by_material[material])
        stem = MATERIAL_STEMS[material]
        output_hashes = save_figure(figure, text, args.output_dir, stem)
        material_figures[material] = {
            "stem": stem,
            "cells": len(cells_by_material[material]),
            "canvas": {
                "target_width_mm": A4_W_MM,
                "width_px": figure.width,
                "height_px": figure.height,
                "height_mm": figure.height / DPI * 25.4,
                "dpi": DPI,
            },
            "output_sha256": output_hashes,
        }
        print(f"{stem}.png: {figure.width}x{figure.height} px @ {DPI} dpi")
    with open(args.output_dir / "si_reactions.manifest.json", "w") as f:
        json.dump({"schema_version": 2, "canonical_stem": "si_reactions",
                    "registry": str(args.registry),
                    "registry_sha256": sha256(args.registry),
                    "plotter_sha256": sha256(Path(__file__)),
                    "panel_inputs": panel_inputs,
                    "included_materials": list(MATERIALS),
                    "material_figures": material_figures,
                    "cells": sum(len(cells) for cells in cells_by_material.values()),
                    "excluded_canonical_channels": sorted(EXCLUDED_CANONICAL_CHANNELS),
                    "layout": "one A4-width, single-column figure per controlled material",
                    "orthographic_scale": ORTHO_SCALE,
                    "structure_scale_factor": 1.6, "operator_scale_factor": 3.0,
                    "rdkit_embed_seed": EMBED_SEED,
                    "displayed_smiles_source": "species[*].smiles (raw ReacNet graph strings)",
                    "fonts": {
                        "non_smiles": {"family": LABEL_FONT_FAMILY, "renderer": "matplotlib mathtext", "weight": "regular", "reason": "upright formulas with real sub/superscripts and U+2212 minus"},
                        "smiles": {"family": "Arial", "weight": "regular", "reason": "exact raw graph strings with visual line breaks only"},
                        "minimum_size_pt": 10.0,
                    },
                    "cross_references": reg.get("cross_references", {})}, f, indent=2)

if __name__ == "__main__":
    main()
