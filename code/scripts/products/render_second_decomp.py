#!/usr/bin/env python3
"""Render SMILES-validated two-step review structures like init_decomp ball sticks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "algorithm/MatterVis"))
from _lib.second_decomp import LABELS, apply_edits, edges, isomorphic, sha256, smiles_graph
from _lib.heating_colors import ATOM_COLORS, SPECIES_COLORS
from _lib.second_decomp_camera import ATOM_RADIUS, ORTHO_SCALE, camera_metrics, select_camera
from plot_init_decomp import CAMERA_CONTRACT
from mat_viewer.agent import prepare_render, render
from mat_viewer.render.camera import CameraTransform
from mat_viewer.render.contracts import CameraSpec, RenderSpec, ViewSpec

DPI = 600
WIDTH_MM = 297.0
WIDTH_PX = round(WIDTH_MM / 25.4 * DPI)
FONT_PX = math.ceil(10 / 72 * DPI)
TEXT_COLOR = "#000000"
PANEL_SIZE = (1800, 1500)
ANNOTATION_SCALE = PANEL_SIZE[0] / 1200
OPERATION_SPECIES = {
    "N-H": "N-H−", "C-H": "C-H−", "C-N": "C-N-open", "C-C": "C-C-open",
    "C2-H": "C2-α-H−", "C3a-H": "C3-α-H−", "C3b-H": "C3-β-H−",
    "C2-CN": "C2-CN-open", "C3-CN": "C3-CN-open",
    "C2-CC": "C2-CC-open", "C3-CC": "C3-CC-open",
}
OPERATION_COLORS = {key: SPECIES_COLORS[value] for key, value in OPERATION_SPECIES.items()}
CAMERA_KEYS = {"DAP-2": "DAP", "PAP-2": "PAP2", "PAP-H2": "PAPH2"}


@lru_cache(maxsize=None)
def font(size=FONT_PX):
    names = ("arial.ttf", "Arial.ttf", "LiberationSans-Regular.ttf")
    for directory in ("/root/.local/share/fonts", "/usr/share/fonts", "/usr/share/fonts/truetype/liberation2"):
        for name in names:
            path = Path(directory) / name
            if path.is_file():
                return ImageFont.truetype(str(path), size)
    raise FileNotFoundError("Arial or Liberation Sans required")


def record(path, root):
    return {"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": sha256(path)}


def parent_from_catalog(data):
    graph = nx.Graph()
    graph.add_nodes_from((a["index"], {k: v for k, v in a.items() if k != "index"}) for a in data["atoms"])
    graph.add_edges_from(data["bonds"])
    return graph


def dashed(draw, a, b, color, width=6, step=0):
    a, b = np.asarray(a), np.asarray(b)
    distance = float(np.linalg.norm(b - a))
    period, ink = ((30, 18), (14, 7))[step]
    for offset in np.arange(0, distance, period * ANNOTATION_SCALE):
        start = a + (b - a) * offset / max(distance, 1)
        end = a + (b - a) * min(offset + ink * ANNOTATION_SCALE, distance) / max(distance, 1)
        draw.line([tuple(start), tuple(end)], fill=color, width=round(width * ANNOTATION_SCALE))


def render_candidate(parent, candidate, material, output, *, camera_profile=None):
    graph = apply_edits(parent, candidate["edits"])
    if not isomorphic(graph, smiles_graph(candidate["product_graph_smiles"])):
        raise ValueError("candidate SMILES/explicit-bond disagreement")
    ids = sorted(graph)
    index = {n: i for i, n in enumerate(ids)}
    scene = {"display_mode": "cluster",
             "atoms": [{"element": graph.nodes[n]["element"], "cart": graph.nodes[n]["xyz"],
                        "label": graph.nodes[n]["label"], "color": ATOM_COLORS[graph.nodes[n]["element"]]} for n in ids],
             "bonds": [{"i": index[a], "j": index[b]} for a, b in sorted(edges(graph))]}
    profile = camera_profile if camera_profile is not None else CAMERA_CONTRACT[CAMERA_KEYS[material]]
    center = np.mean([parent.nodes[n]["xyz"] for n in parent], axis=0)
    camera = CameraSpec.looking_along(profile["view_direction"], target=center, up=profile["camera_up"], ortho_scale=ORTHO_SCALE)
    spec = RenderSpec(width=PANEL_SIZE[0], height=PANEL_SIZE[1], scale=1, backend="cpu",
                      representation="ball_stick", atom_scale=.4, bond_radius=.075,
                      show_hydrogen=True, show_cell=False, show_axes=False)
    plan = prepare_render(scene, view=ViewSpec(display="cluster", include_boundary_replicas=False),
                          camera=camera, render_spec=spec)
    primitives = plan.viewports[0].primitives
    drawn_atoms = {p.metadata["source_index"] for p in primitives if p.metadata.get("kind") == "atom"}
    drawn_bonds = {tuple(sorted(p.metadata["atom_indices"])) for p in primitives if p.metadata.get("kind") == "bond"}
    expected_bonds = {tuple(sorted((index[a], index[b]))) for a, b in edges(graph)}
    if drawn_atoms != set(range(len(ids))) or drawn_bonds != expected_bonds:
        raise ValueError("MatterVis omitted atoms or altered explicit graph bonds")
    from matplotlib.colors import to_rgba
    atom_primitives = [p for p in primitives if p.metadata.get("kind") == "atom"]
    if any(not np.allclose(p.rgba, to_rgba(ATOM_COLORS[p.metadata["element"]])) for p in atom_primitives):
        raise ValueError("MatterVis did not preserve the explicit repository atom colors")
    for primitive in atom_primitives:
        xyz = graph.nodes[ids[primitive.metadata["source_index"]]]["xyz"]
        if not np.isclose(np.linalg.norm(primitive.vertices - np.asarray(xyz), axis=1).max(), ATOM_RADIUS):
            raise ValueError("camera visibility proxy no longer matches the actual atom radius")
    receipt = render(plan, output=output, backend="cpu")
    image = Image.open(output).convert("RGB")
    draw = ImageDraw.Draw(image)
    projection = CameraTransform(plan.camera, *PANEL_SIZE).project_world(
        np.array([parent.nodes[n]["xyz"] for n in sorted(parent)])).xy
    visibility = camera_metrics(graph, profile, target=center)
    camera_record = {"position": list(plan.camera.position), "target": list(plan.camera.target),
                     "up": list(plan.camera.up), "projection": plan.camera.projection,
                     "ortho_scale": plan.camera.ortho_scale}
    annotations = []
    for step, (a, b) in enumerate(candidate["edits"]):
        operation = candidate["first_class"] if step == 0 else candidate["second_class"]
        color = OPERATION_COLORS[operation]
        annotation = {"step": step + 1, "operation": operation, "color": color}
        if "H" in {parent.nodes[a]["element"], parent.nodes[b]["element"]}:
            donor = b if parent.nodes[a]["element"] == "H" else a
            x, y = projection[donor]
            radius = (48 + step * 12) * ANNOTATION_SCALE
            bounds = (x - radius, y - radius, x + radius, y + radius)
            if step == 0:
                for angle in range(0, 360, 45):
                    draw.arc(bounds, angle, angle + 28, fill=color, width=round(7 * ANNOTATION_SCALE))
            else:
                draw.ellipse(bounds, outline=color, width=round(7 * ANNOTATION_SCALE))
            annotations.append({**annotation, "kind": "removed-H donor circle", "parent_atom": donor,
                                "line_style": "dashed" if step == 0 else "solid", "radius_px": radius,
                                "removed_parent_h": a if parent.nodes[a]["element"] == "H" else b,
                                "retained_h_neighbors": sorted(n for n in graph.neighbors(donor) if graph.nodes[n]["element"] == "H"),
                                "donor_visible_fraction_proxy": visibility["atom_visible_fraction_proxy"][str(donor)]})
        else:
            dashed(draw, projection[a], projection[b], color, step=step)
            annotations.append({**annotation, "kind": "deleted-bond dashed annotation", "parent_atoms": [a, b],
                                "line_style": "long-dash" if step == 0 else "short-dash"})
    image.save(output, dpi=(DPI, DPI))
    return {"candidate": candidate["id"], "retained_atoms": len(ids), "retained_bonds": len(expected_bonds),
            "components": nx.number_connected_components(graph), "explicit_bonds_verified": True,
            "smiles_connectivity_verified": True, "annotations": annotations,
            "canonical_atom_colors_verified": True,
            "camera": camera_record,
            "h_visibility": {k: v for k, v in visibility.items() if k != "atom_visible_fraction_proxy"},
            "atom_colors": {e: ATOM_COLORS[e] for e in sorted({graph.nodes[n]["element"] for n in ids})},
            "image": record(output, output.parents[2]), "backend": "cpu"}


def place_text(canvas, position, text, boxes, *, owner_box, role, size=FONT_PX, anchor="lt"):
    draw = ImageDraw.Draw(canvas)
    f = font(size)
    box = draw.textbbox(position, text, font=f, anchor=anchor)
    if box[0] < 0 or box[1] < 0 or box[2] > canvas.width or box[3] > canvas.height:
        raise ValueError(f"text outside canvas: {text}")
    if box[0] < owner_box[0] or box[1] < owner_box[1] or box[2] > owner_box[2] or box[3] > owner_box[3]:
        raise ValueError(f"text outside its panel ownership: {text}")
    boxes.append({"text": text, "box": list(box), "owner_box": list(owner_box),
                  "font_px": size, "font_family": f.getname()[0], "font_style": f.getname()[1],
                  "font_file": str(f.path), "font_weight": "normal", "role": role, "color": TEXT_COLOR})
    draw.text(position, text, font=f, fill=TEXT_COLOR, anchor=anchor)


def fit_image(path, box):
    image = Image.open(path).convert("RGB")
    scale = min(box[0] / image.width, box[1] / image.height)
    return image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)


def paste_panel(canvas, source, box, images, output_dir):
    image = fit_image(source, (box[2] - box[0], box[3] - box[1]))
    x = box[0] + (box[2] - box[0] - image.width) // 2
    y = box[1] + (box[3] - box[1] - image.height) // 2
    canvas.paste(image, (x, y))
    images.append({"source": str(source.relative_to(output_dir)),
                   "box": [x, y, x + image.width, y + image.height]})


def grid_bands(left, top, columns, rows, cell_w, cell_h, gap_x, gap_y, width, height):
    vertical = [[left + (i + 1) * cell_w + i * gap_x, 0,
                 left + (i + 1) * (cell_w + gap_x), height] for i in range(columns - 1)]
    horizontal = [[0, top + (i + 1) * cell_h + i * gap_y,
                   width, top + (i + 1) * (cell_h + gap_y)] for i in range(rows - 1)]
    return vertical + horizontal


def publish(canvas, stem, output_dir, boxes, members, images, bands):
    # Remove only exterior blank margins, keeping all annotations/structures.
    mask = canvas.convert("L").point(lambda x: 255 if x < 248 else 0)
    bounds = mask.getbbox()
    if bounds is None:
        raise ValueError("empty figure")
    pad = round(.016 * (bounds[2] - bounds[0]))
    crop = (max(0, bounds[0] - pad), max(0, bounds[1] - pad),
            min(canvas.width, bounds[2] + pad), min(canvas.height, bounds[3] + pad))
    image = canvas.crop(crop)
    target = WIDTH_PX
    scale = target / image.width
    image = image.resize((target, round(image.height * scale)), Image.Resampling.LANCZOS)
    min_font_pt = min(b["font_px"] for b in boxes) * scale * 72 / DPI
    if min_font_pt < 10:
        raise ValueError("font below the requested preferred 10 pt at delivered width")
    path = output_dir / stem
    path.parent.mkdir(parents=True, exist_ok=True)
    png = path.with_suffix(".png")
    image.save(png, dpi=(DPI, DPI), optimize=True)
    fig = plt.figure(figsize=(image.width / DPI, image.height / DPI), dpi=DPI)
    fig.figimage(np.asarray(image), xo=0, yo=0)
    for extension in ("pdf", "svg"):
        target_path = path.with_suffix("." + extension)
        fig.savefig(target_path, dpi=DPI, facecolor="white", bbox_inches=None, pad_inches=0)
        if extension == "svg":
            target_path.write_text("\n".join(line.rstrip() for line in target_path.read_text().splitlines()) + "\n")
    plt.close(fig)
    def transformed(box, clip=False):
        result = [(box[0] - crop[0]) * scale, (box[1] - crop[1]) * scale,
                  (box[2] - crop[0]) * scale, (box[3] - crop[1]) * scale]
        if clip:
            result = [max(0, result[0]), max(0, result[1]),
                      min(image.width, result[2]), min(image.height, result[3])]
        return result
    receipt = {"stem": stem, "width_mm": WIDTH_MM, "height_mm": image.height / DPI * 25.4,
               "dpi": DPI, "crop_px": list(crop),
               "isotropic_scale": scale, "minimum_font_pt": min_font_pt,
               "typography": {"minimum_pt": 8, "preferred_pt": 10, "font_weight": "normal",
                              "global_title": False, "global_footer": False},
               "text_contained": True, "candidate_ids": members,
               "text_boxes": [{**{k: v for k, v in b.items() if k not in {"box", "owner_box", "font_px"}},
                               "font_pt": b["font_px"] * scale * 72 / DPI,
                               "box": transformed(b["box"]), "owner_box": transformed(b["owner_box"], clip=True)}
                      for b in boxes],
               "images": [{"source": im["source"], "box": transformed(im["box"])} for im in images],
               "boundary_bands": [transformed(box, clip=True) for box in bands],
               "outputs": [record(path.with_suffix("." + e), output_dir) for e in ("png", "pdf", "svg")]}
    path.with_suffix(".manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def overview(material, data, panels, output_dir):
    classes = data["operation_classes"]
    width = WIDTH_PX
    left, top, gap = 480, 180, 64
    cell = (width - left - 120 - (len(classes) - 1) * gap) // len(classes)
    image_h = round(cell * PANEL_SIZE[1] / PANEL_SIZE[0])
    cell_h = image_h + 2 * FONT_PX + 56
    height = top + len(classes) * cell_h + (len(classes) - 1) * gap + 120
    canvas = Image.new("RGB", (width, height), "white")
    boxes, members, images = [], [], []
    for col, operation in enumerate(classes):
        x = left + col * (cell + gap)
        place_text(canvas, (x + cell / 2, 70), LABELS[operation], boxes, anchor="mt",
                   owner_box=(x, 30, x + cell, top - 20), role="column_operation")
    for row, first in enumerate(classes):
        y = top + row * (cell_h + gap)
        place_text(canvas, (70, y + image_h / 2), LABELS[first], boxes, anchor="lm",
                   owner_box=(30, y, left - 30, y + image_h), role="row_operation")
        for col, second in enumerate(classes):
            x = left + col * (cell + gap)
            owner = (x, y, x + cell, y + cell_h)
            variants = [c for c in data["candidates"] if c["first_class"] == first and c["second_class"] == second]
            if not variants:
                place_text(canvas, (x + cell / 2, y + image_h / 2), "not applicable", boxes,
                           anchor="mm", owner_box=owner, role="empty_state")
                continue
            selected = max(variants, key=lambda c: (c["first_step_accepted_exit_occurrences"], c["raw_ordered_occurrences"], -int(c["id"].split("-")[-1])))
            paste_panel(canvas, panels[selected["id"]], (x, y, x + cell, y + image_h), images, output_dir)
            label = selected["status"] + (" *" if selected["first_step_accepted_exit_occurrences"] else "")
            place_text(canvas, (x + 12, y + image_h + 12), label, boxes, owner_box=owner, role="status")
            count = sum(c["status"] == "detected" for c in variants)
            place_text(canvas, (x + 12, y + image_h + FONT_PX + 30),
                       f"v{selected['id'].split('-')[-1]} · {count}/{len(variants)}", boxes,
                       owner_box=owner, role="candidate_id")
            members.append(selected["id"])
    bands = grid_bands(left, top, len(classes), len(classes), cell, cell_h, gap, gap, width, height)
    return publish(canvas, data["stem"], output_dir, boxes, members, images, bands)


def detail_pages(material, data, panels, output_dir):
    width, margin, gap = WIDTH_PX, 120, 90
    columns = 4
    cell_w, cell_h = (width - 2 * margin - 3 * gap) // columns, 1510
    result = []
    for page, offset in enumerate(range(0, len(data["candidates"]), 12), 1):
        batch = data["candidates"][offset:offset + 12]
        rows = math.ceil(len(batch) / columns)
        height = 2 * margin + rows * cell_h + (rows - 1) * gap
        canvas = Image.new("RGB", (width, height), "white")
        boxes, images = [], []
        for index, candidate in enumerate(batch):
            x = margin + (index % columns) * (cell_w + gap)
            y = margin + (index // columns) * (cell_h + gap)
            owner = (x, y, x + cell_w, y + cell_h)
            label = LABELS[candidate["first_class"]] + " → " + LABELS[candidate["second_class"]]
            place_text(canvas, (x + 10, y), label, boxes, owner_box=owner, role="operation_label")
            paste_panel(canvas, panels[candidate["id"]], (x, y + 110, x + cell_w, y + 1260), images, output_dir)
            status = candidate["status"] + (" *" if candidate["first_step_accepted_exit_occurrences"] else "")
            place_text(canvas, (x + 10, y + 1280), f"v{candidate['id'].split('-')[-1]}  {status}", boxes,
                       owner_box=owner, role="status")
            place_text(canvas, (x + 10, y + 1380), f"{candidate['formula']} · {candidate['component_count']} component(s)", boxes,
                       owner_box=owner, role="inventory")
        bands = grid_bands(margin, margin, columns, rows, cell_w, cell_h, gap, gap, width, height)
        result.append(publish(canvas, f"pages/{data['stem']}_{page:02d}", output_dir, boxes,
                              [c["id"] for c in batch], images, bands))
    return result


def render_batch(catalog_path, output_dir):
    catalog = json.loads(catalog_path.read_text())
    if catalog["schema"] != "pap-h2.second-decomp-review/v1":
        raise ValueError("unsupported catalog")
    output_dir.mkdir(parents=True, exist_ok=True)
    panels_dir = output_dir / "_qa" / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    source_root = ROOT / "algorithm/MatterVis"
    code_paths = ["mat_viewer/agent.py", "mat_viewer/render/planning.py", "mat_viewer/render/contracts.py",
                  "mat_viewer/render/cpu/__init__.py", "mat_viewer/render/cpu/raster.py",
                  "mat_viewer/render/geometry.py", "mat_viewer/render/camera.py"]
    source_code = [record(source_root / path, source_root) for path in code_paths]
    style_paths = [ROOT / "scripts/_lib/heating_colors.py", ROOT / "configs/matvis_species_style.json"]
    style_sources = [record(path, ROOT) for path in style_paths]
    configured = json.loads(style_paths[1].read_text())["render"]["element_colors"]
    if any(ATOM_COLORS[element].lower() != color.lower() for element, color in configured.items()):
        raise ValueError("repository atom color definitions disagree")
    products, panel_receipts, cameras = [], [], {}
    camera_helper = ROOT / "scripts/_lib/second_decomp_camera.py"
    camera_helper_source = record(camera_helper, ROOT)
    for material, data in catalog["materials"].items():
        parent = parent_from_catalog(data)
        cameras[material] = select_camera(parent, CAMERA_CONTRACT[CAMERA_KEYS[material]])
        selected_profile = cameras[material]["selected"]["profile"]
        panels = {}
        for candidate in data["candidates"]:
            target = panels_dir / (candidate["id"] + ".png")
            panel_receipts.append(render_candidate(parent, candidate, material, target, camera_profile=selected_profile))
            panels[candidate["id"]] = target
        print(f"Rendered {material}: {len(panels)} candidate structures", flush=True)
        products.append(overview(material, data, panels, output_dir))
        products.extend(detail_pages(material, data, panels, output_dir))
    if source_code != [record(source_root / path, source_root) for path in code_paths]:
        raise ValueError("MatterVis source changed during rendering; repeat against a stable source snapshot")
    if style_sources != [record(path, ROOT) for path in style_paths]:
        raise ValueError("repository palette changed during rendering")
    if camera_helper_source != record(camera_helper, ROOT):
        raise ValueError("camera selection source changed during rendering")
    manifest = {"schema": "pap-h2.second-decomp-figure/v2", "status": "structural_review_visual_acceptance_pending",
                "catalog": {"path": str(catalog_path.resolve()), "sha256": sha256(catalog_path)},
                "renderer": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__))},
                "geometry": "unchanged parent coordinates; explicit edited graph bonds; no product relaxation, implicit H or electronic-state assignment",
                "camera_source": {"path": "scripts/plot_init_decomp.py", "sha256": sha256(ROOT / "scripts/plot_init_decomp.py")},
                "camera_selection_source": camera_helper_source, "cameras": cameras,
                "mattervis": {"path": str(source_root), "url": subprocess.check_output(["git", "-C", str(source_root), "remote", "get-url", "origin"], text=True).strip(),
                              "commit": subprocess.check_output(["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True).strip(),
                              "worktree_dirty": bool(subprocess.check_output(["git", "-C", str(source_root), "status", "--porcelain"], text=True).strip()),
                              "files": source_code},
                "random_seed": None, "randomness": "none: frozen parent coordinates", "panels": panel_receipts,
                "palette": {"atoms": ATOM_COLORS, "operations": OPERATION_COLORS, "operation_species": OPERATION_SPECIES,
                            "sources": style_sources,
                            "step_encoding": "operation-class color; step 1 dashed donor ring/long-dash bond, step 2 solid larger donor ring/short-dash bond"},
                "layout": {"width_mm": WIDTH_MM, "minimum_font_pt": 8, "preferred_font_pt": 10,
                           "detail_columns": 4, "detail_rows_maximum": 3,
                           "global_prose_bands": False, "font_weight": "normal"},
                "fonts": [{"path": str(Path(font().path).resolve()), "sha256": sha256(Path(font().path))}],
                "products": products, "limitations": catalog["limitations"]}
    (output_dir / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output_dir / "_qa" / "report.json").write_text(json.dumps({"passed": True,
        "candidate_count": len(panel_receipts), "products": len(products),
        "all_explicit_bonds_verified": all(r["explicit_bonds_verified"] for r in panel_receipts),
        "all_smiles_connectivity_verified": all(r["smiles_connectivity_verified"] for r in panel_receipts),
        "all_text_contained": all(r["text_contained"] for r in products),
        "minimum_font_pt": min(r["minimum_font_pt"] for r in products)}, indent=2) + "\n")
    return manifest


def render_camera_previews(catalog_path, output_dir):
    """Before/after camera comparisons for known difficult H-loss cases; QA only."""
    catalog = json.loads(catalog_path.read_text())
    trial_dir = output_dir / "_qa" / "camera_trials"
    trial_dir.mkdir(parents=True, exist_ok=True)
    examples = {"DAP-2": (11, 12, 23), "PAP-2": (1, 2, 4), "PAP-H2": (2, 3, 7)}
    receipts = {}
    for material, data in catalog["materials"].items():
        parent = parent_from_catalog(data)
        chosen = select_camera(parent, CAMERA_CONTRACT[CAMERA_KEYS[material]])
        receipts[material] = chosen
        candidates = {c["id"]: c for c in data["candidates"]}
        comparison = Image.new("RGB", (2700, 1740), "white")
        draw = ImageDraw.Draw(comparison)
        for row, kind in enumerate(("baseline", "selected")):
            for col, number in enumerate(examples[material]):
                candidate = candidates[f"{material}-S2-{number:03d}"]
                image_path = trial_dir / f"{candidate['id']}_{kind}.png"
                render_candidate(parent, candidate, material, image_path, camera_profile=chosen[kind]["profile"])
                image = fit_image(image_path, (900, 750))
                comparison.paste(image, (col * 900, row * 870 + 110))
                draw.text((col * 900 + 30, row * 870 + 20), f"{kind} · v{number:03d}", font=font(64), fill=TEXT_COLOR)
        comparison.save(trial_dir / f"{data['stem']}_comparison.png")
    (trial_dir / "camera_selection.json").write_text(json.dumps(receipts, indent=2) + "\n")
    print(json.dumps({m: {"rotation_degrees": r["selected"]["rotation_degrees"],
                          "baseline_rank": r["baseline"]["metrics"]["minimum_h_projected_fraction"],
                          "selected_rank": r["selected"]["metrics"]["minimum_h_projected_fraction"]}
                      for m, r in receipts.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--camera-preview-only", action="store_true", help="Write before/after H-loss comparisons under _qa only")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if args.camera_preview_only:
        render_camera_previews(args.catalog, output_dir)
        return
    # A failed render/QA must not replace any canonical product. Publish the
    # complete validated batch, with the aggregate manifest as the last receipt.
    from qa.second_decomp_figure_check import check_manifest
    with tempfile.TemporaryDirectory(prefix=".second-decomp-", dir=output_dir.parent) as temporary:
        stage = Path(temporary)
        manifest = render_batch(args.catalog, stage)
        report = check_manifest(stage / "figure_manifest.json")
        if not report["passed"]:
            raise ValueError(f"Candidate batch failed QA; canonical figures preserved: {report['failures']}")
        files = sorted((p for p in stage.rglob("*") if p.is_file()),
                       key=lambda p: (p.name == "figure_manifest.json", str(p)))
        for path in files:
            target = output_dir / path.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, target)
    print(json.dumps({"products": len(manifest["products"]), "candidate_structures": len(manifest["panels"]),
                      "automated_checks_passed": True, "visual_acceptance": "pending"}))


if __name__ == "__main__":
    main()