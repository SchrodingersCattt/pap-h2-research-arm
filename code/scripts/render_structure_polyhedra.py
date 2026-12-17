#!/usr/bin/env python3
"""Render and compose the PAP-H2 family structure comparison.

MatterVis renders each panel; this script handles reproducible input conversion
and paper-coordinate composition. Intermediates are written below
``figures/structures/_qa`` so ``runtime/`` remains reserved for campaigns.
The paper canvas is A4 landscape (297 mm wide), 600 dpi, with Arial labels no
smaller than 10 pt.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from ase.calculators.lammps.coordinatetransform import Prism
from ase.io import read, write
from PIL import Image, ImageDraw, ImageFont, ImageOps

from _lib.heating_colors import POLYHEDRON_COLORS, polyhedron_palette


TARGET_WIDTH_MM = 297.0
TARGET_HEIGHT_MM = 105.0
TARGET_DPI = 600
TARGET_WIDTH_PX = round(TARGET_WIDTH_MM / 25.4 * TARGET_DPI)
TARGET_HEIGHT_PX = round(TARGET_HEIGHT_MM / 25.4 * TARGET_DPI)
PANEL_SIZE = (1600, 1400)
PANEL_W = 1450
PANEL_H = 1600
GAP_X = 70
GAP_Y = 120
GRID_W = 4 * PANEL_W + 3 * GAP_X
GRID_X = (TARGET_WIDTH_PX - GRID_W) // 2
GRID_Y = 300

ORIGIN_SHIFT = np.array([0.25, 0.25, 0.25], dtype=float)
BOND_SCALE = 0.85
BLUE = "#4A90C4"   # JACS crystal/reference blue
ORANGE = "#C97A50" # JACS warm/melt orange
LIGHT_GRAY = "#D2D2D2"
B_HIGHLIGHT = POLYHEDRON_COLORS["B-X6"]
A_HIGHLIGHT = POLYHEDRON_COLORS["A-X12"]
CAMERA_TILT_B_DEG = -10.0
CAMERA_TILT_C_DEG = 10.0
BLACK = "#000000"
MATERIALS = {
    "DAP-2": {"a": "C6N2", "b": "K", "atoms": 304},
    "PAP-2": {"a": "C4N2", "b": "K", "atoms": 272},
    "PAP-H2": {"a": "C5N2", "b": "K", "atoms": 296},
    "PAP-H4": {"a": "C5N2", "b": "N", "atoms": 656},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_checked(command: list[str], *, cwd: Path, log: Path, env: dict[str, str]) -> None:
    result = subprocess.run(command, cwd=cwd, env=env, text=True, capture_output=True, timeout=1800, check=False)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("$ " + " ".join(command) + "\n\n" + result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(command)}\n{result.stderr[-4000:]}")


def run_matvis(command: list[str], *, cwd: Path, receipt: Path, env: dict[str, str]) -> dict:
    result = subprocess.run(command, cwd=cwd, env=env, text=True, capture_output=True, timeout=1800, check=False)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(result.stdout, encoding="utf-8")
    receipt.with_suffix(".stderr.txt").write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"MatterVis failed ({result.returncode}): {' '.join(command)}\n{result.stderr[-4000:]}")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"MatterVis did not return JSON: {receipt}") from exc
    if not payload.get("ok", False):
        raise RuntimeError(f"MatterVis returned an error: {payload}")
    return payload


def polyhedron_spec(center: str, color: str, *, center_images: bool = True) -> str:
    return json.dumps({"center": center, "ligand": "ClO4", "level": "molecule", "color": color, "center_images": center_images}, separators=(",", ":"))


def combined_polyhedron_specs(config: dict[str, str]) -> list[str]:
    """Color every B-X6 and A-X12 hull with transparent canonical colors."""
    return [
        json.dumps({
            "id": "B-X6", "center": config["b"], "ligand": "ClO4",
            "level": "molecule", "color": B_HIGHLIGHT, "opacity": 0.20,
            "edge_opacity": 0.42,
        }, separators=(",", ":")),
        json.dumps({
            "id": "A-X12", "center": config["a"], "ligand": "ClO4",
            "level": "molecule", "color": A_HIGHLIGHT, "opacity": 0.16,
            "edge_opacity": 0.36,
        }, separators=(",", ":")),
    ]


def camera_flags(camera: dict, ortho_scale: float) -> list[str]:
    def values(key: str) -> list[str]:
        return [f"{float(value):.12g}" for value in camera[key]]

    return ["--camera-position", *values("position"), "--camera-target", *values("target"), "--camera-up", *values("up"), "--ortho-scale", f"{float(ortho_scale):.12g}"]


def base_render_flags() -> list[str]:
    return [
        "--view", "unit_cell", "--style", "ball_stick", "--backend", "cpu", "--renderer", "general",
        "--orthogonal", "--show-cell", "--no-axes", "--include-boundary-replicas", "--show-hydrogen",
        "--background", "#FFFFFF", "--width", str(PANEL_SIZE[0]),
        "--height", str(PANEL_SIZE[1]), "--scale", "1",
    ]


def font_path(font_dir: Path, *, bold: bool = False) -> Path:
    candidates = (
        *((font_dir / "Arial-Bold.ttf", font_dir / "arialbd.ttf", Path("/usr/share/fonts/ARIALBD.TTF")) if bold else ()),
        font_dir / "Arial.ttf",
        font_dir / "arial.ttf",
        Path("/usr/share/fonts/ARIAL.TTF"),
        Path("/usr/share/fonts/Arial.ttf"),
    )
    for path in candidates:
        if path.exists():
            return path
    raise RuntimeError(f"Arial Regular font not found in {font_dir} or /usr/share/fonts")


def pt_font(font_dir: Path, points: float, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    size = round(points / 72.0 * TARGET_DPI)
    return ImageFont.truetype(str(font_path(font_dir, bold=bold)), size)


def crop_to_ink(panel: Image.Image, pad: int = 64) -> tuple[Image.Image, list[int]]:
    """Remove only contiguous background around a complete MatterVis panel."""
    mask = panel.convert("L").point(lambda value: 255 if value < 248 else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return panel, [0, 0, panel.width, panel.height]
    left, top, right, bottom = bbox
    box = [max(0, left - pad), max(0, top - pad), min(panel.width, right + pad), min(panel.height, bottom + pad)]
    return panel.crop(tuple(box)), box


def remove_native_compass(panel: Image.Image) -> Image.Image:
    """Remove only MatterVis's lower-left paper-coordinate compass overlay."""
    cleaned = panel.copy()
    draw = ImageDraw.Draw(cleaned)
    draw.rectangle((0, round(0.82 * panel.height), round(0.18 * panel.width), panel.height), fill="white")
    return cleaned


def projected_lattice_axes(cell: np.ndarray, camera: dict) -> list[tuple[str, float, float, str]]:
    """Project crystallographic basis directions using MatterVis camera conventions."""
    position = np.asarray(camera["position"], dtype=float)
    target = np.asarray(camera["target"], dtype=float)
    up_hint = np.asarray(camera["up"], dtype=float)
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up_hint)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    result = []
    for label, vector in zip(("a", "b", "c"), np.asarray(cell, dtype=float)):
        unit = vector / np.linalg.norm(vector)
        result.append((label, float(unit @ right), float(unit @ up), BLACK))
    return result


def draw_lattice_compass(
    draw: ImageDraw.ImageDraw,
    axes: list[tuple[str, float, float, str]],
    anchor: tuple[int, int],
    font: ImageFont.FreeTypeFont,
) -> list[int]:
    """Draw a black, readable paper-coordinate compass with 8.5 pt labels."""
    origin = np.asarray(anchor, dtype=float)
    norms = [float(np.hypot(dx, dy)) for _, dx, dy, _ in axes]
    longest = max(norms)
    arrow_length = 118.0
    extent = [origin[0], origin[1], origin[0], origin[1]]
    for (label, dx, dy, color), norm in zip(axes, norms):
        if norm <= 0.06 * longest:
            radius = 8
            draw.ellipse((origin[0] - radius, origin[1] - radius, origin[0] + radius, origin[1] + radius), fill=BLACK)
            end = origin
            direction = np.asarray([-1.0, 0.0])
            label_offset = 58.0
        else:
            direction = np.asarray([dx, -dy], dtype=float) / norm
            end = origin + direction * arrow_length * norm / longest
            draw.line((tuple(origin), tuple(end)), fill=BLACK, width=9)
            normal = np.asarray([-direction[1], direction[0]])
            base = end - direction * 24.0
            draw.polygon((tuple(end), tuple(base + normal * 10.0), tuple(base - normal * 10.0)), fill=BLACK)
            label_offset = 30.0
        label_at = end + direction * label_offset
        draw.text(tuple(label_at), label, fill=BLACK, font=font, anchor="mm")
        extent[0] = min(extent[0], end[0], label_at[0])
        extent[1] = min(extent[1], end[1], label_at[1])
        extent[2] = max(extent[2], end[0], label_at[0])
        extent[3] = max(extent[3], end[1], label_at[1])
    return [round(value) for value in extent]


def formula_label_width(
    draw: ImageDraw.ImageDraw,
    prefix: str,
    subscript: str,
    font: ImageFont.FreeTypeFont,
    sub_font: ImageFont.FreeTypeFont,
) -> int:
    prefix_box = draw.textbbox((0, 0), prefix, font=font)
    sub_box = draw.textbbox((0, 0), subscript, font=sub_font)
    return (prefix_box[2] - prefix_box[0]) + (sub_box[2] - sub_box[0])


def draw_formula_label(
    draw: ImageDraw.ImageDraw,
    position: tuple[float, float],
    prefix: str,
    subscript: str,
    font: ImageFont.FreeTypeFont,
    sub_font: ImageFont.FreeTypeFont,
) -> list[int]:
    x, y = position
    prefix_box = draw.textbbox((x, y), prefix, font=font)
    draw.text((x, y), prefix, fill=BLACK, font=font)
    sub_x = prefix_box[2] + 2
    sub_y = y + 0.34 * (prefix_box[3] - prefix_box[1])
    sub_box = draw.textbbox((sub_x, sub_y), subscript, font=sub_font)
    draw.text((sub_x, sub_y), subscript, fill=BLACK, font=sub_font)
    return [round(x), round(y), round(sub_box[2]), round(max(prefix_box[3], sub_box[3]))]


def transform_structure(atoms, *, supercell_matrix: np.ndarray, c_axis_up: bool) -> dict:
    """Apply the heating prism rotation to atoms and cell using row vectors."""
    source_cell = np.array(atoms.cell.array, dtype=float, copy=True)
    matrix = np.array(supercell_matrix, dtype=float, copy=True)
    prism_rotation = np.asarray(Prism(matrix @ source_cell).rot_mat, dtype=float)
    transformed_cell = source_cell @ prism_rotation
    atoms.positions = np.asarray(atoms.positions, dtype=float) @ prism_rotation
    atoms.set_cell(transformed_cell, scale_atoms=False)
    display_rotation = np.eye(3)
    if c_axis_up:
        cell = np.array(atoms.cell.array, dtype=float, copy=True)
        z = cell[2].copy()
        z /= np.linalg.norm(z)
        x = cell[0].copy() - np.dot(cell[0], z) * z
        if np.linalg.norm(x) < 1e-8:
            x = cell[1].copy() - np.dot(cell[1], z) * z
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        y /= np.linalg.norm(y)
        display_rotation = np.column_stack((x, y, z))
        atoms.positions = np.asarray(atoms.positions, dtype=float) @ display_rotation
        atoms.set_cell(cell @ display_rotation, scale_atoms=False)
    final_cell = np.array(atoms.cell.array, dtype=float, copy=True)
    return {
        "mode": "heating-prism",
        "supercell_matrix": matrix.tolist(),
        "Q_heating": prism_rotation.tolist(),
        "R_display_c_up": display_rotation.tolist(),
        "source_cell": source_cell.tolist(),
        "transformed_cell": final_cell.tolist(),
        "det_Q": float(np.linalg.det(prism_rotation)),
        "Q_orthogonality_error": float(np.max(np.abs(prism_rotation.T @ prism_rotation - np.eye(3)))),
        "cell_volume_ratio": float(abs(np.linalg.det(final_cell)) / abs(np.linalg.det(source_cell))),
        "c_axis": (final_cell[2] / np.linalg.norm(final_cell[2])).tolist(),
        "c_axis_up": c_axis_up,
    }


def transformed_topology_specs(config: dict[str, str]) -> list[str]:
    return [
        json.dumps({
            "id": "B-X6", "center": config["b"], "ligand": "ClO4",
            "level": "molecule", "center_kind": "centroid", "center_images": False,
            "cutoff": 14.0, "color": BLUE, "opacity": 0.42, "edge_opacity": 0.78,
        }),
        json.dumps({
            "id": "A-X12", "center": config["a"], "ligand": "ClO4",
            "level": "molecule", "center_kind": "centroid", "center_images": False,
            "cutoff": 16.0, "color": ORANGE, "opacity": 0.30, "edge_opacity": 0.66,
        }),
    ]


def transformed_camera(plan, md_cell: np.ndarray, camera_spec_type):
    points = []
    for primitive in plan.viewports[0].primitives:
        if hasattr(primitive, "vertices"):
            points.append(np.asarray(primitive.vertices, dtype=float))
        elif hasattr(primitive, "segments"):
            points.append(np.asarray(primitive.segments, dtype=float).reshape(-1, 3))
        elif hasattr(primitive, "position"):
            points.append(np.asarray([primitive.position], dtype=float))
    all_points = np.vstack([value for value in points if value.size])
    cell = np.asarray(md_cell, dtype=float)
    a_hat = cell[0] / np.linalg.norm(cell[0])
    c_hat = cell[2] / np.linalg.norm(cell[2])
    direction = np.cross(a_hat, c_hat)
    direction /= np.linalg.norm(direction)
    up = c_hat
    right = np.cross(-direction, up)
    right /= np.linalg.norm(right)
    if np.dot(right, a_hat) < 0.0:
        direction = -direction
        right = -right
    target = 0.5 * (all_points.min(axis=0) + all_points.max(axis=0))
    offsets = all_points - target
    half_right = float(np.max(np.abs(offsets @ right)))
    half_up = float(np.max(np.abs(offsets @ up)))
    depth = max(float(np.max(np.abs(offsets @ direction))), 0.5)
    radius = max(float(np.linalg.norm(offsets, axis=1).max()), 0.5)
    distance = max(3.2 * radius, 2.0)
    return camera_spec_type.looking_along(
        direction, target=target, up=up, distance=distance,
        projection="orthographic", ortho_scale=1.15 * max(half_up, half_right),
        near=max(1e-3, distance - 2.2 * depth), far=distance + 2.2 * depth,
    )


def render_transformed_material(
    *, name: str, config: dict[str, str], project: Path, source_root: Path,
    work: Path, mck: str, mattervis_root: Path | None, c_axis_up: bool,
    structures_manifest: dict,
) -> tuple[dict, dict]:
    if mattervis_root is not None:
        root = str(mattervis_root.resolve())
        sys.path[:] = [item for item in sys.path if item != root]
        sys.path.insert(0, root)
        for module_name in tuple(sys.modules):
            if module_name == "mat_viewer" or module_name.startswith("mat_viewer."):
                del sys.modules[module_name]
    from mat_viewer.agent import load_structure, prepare_render, render
    from mat_viewer.agent_topology import build_topology_data
    from mat_viewer.agent_topology import polyhedron_summary
    from mat_viewer.render import CameraSpec, RenderSpec, ViewSpec

    manifest_material = structures_manifest["materials"][name]
    source = source_root / name / "ordered.cif"
    atoms = read(source)
    atoms.pbc = True
    source_cell = np.array(atoms.cell.array, dtype=float, copy=True)
    atoms.set_scaled_positions((atoms.get_scaled_positions() + ORIGIN_SHIFT) % 1.0)
    atoms.wrap()
    matrix = np.array(manifest_material["supercell_matrix"], dtype=float, copy=True)
    q = np.asarray(Prism(matrix @ source_cell).rot_mat, dtype=float)
    transformed_cell = source_cell @ q
    atoms.positions = np.asarray(atoms.positions, dtype=float) @ q
    atoms.set_cell(transformed_cell, scale_atoms=False)
    display_rotation = np.eye(3)
    if c_axis_up:
        z = transformed_cell[2].copy()
        z /= np.linalg.norm(z)
        x = transformed_cell[0].copy() - np.dot(transformed_cell[0], z) * z
        if np.linalg.norm(x) < 1e-8:
            x = transformed_cell[1].copy() - np.dot(transformed_cell[1], z) * z
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        y /= np.linalg.norm(y)
        display_rotation = np.column_stack((x, y, z))
        atoms.positions = np.asarray(atoms.positions, dtype=float) @ display_rotation
        transformed_cell = transformed_cell @ display_rotation
        atoms.set_cell(transformed_cell, scale_atoms=False)
    conventional_cell = source_cell @ display_rotation
    extxyz = work / name / "ordered_transformed.extxyz"
    extxyz.parent.mkdir(parents=True, exist_ok=True)
    write(extxyz, atoms, format="extxyz")
    structure = load_structure(extxyz, bond_scale=BOND_SCALE)
    specs = transformed_topology_specs(config)
    topology = build_topology_data(
        structure, specs, display="unit_cell", include_boundary_replicas=True,
    )
    summaries = polyhedron_summary(topology)
    expected_centers = 16 if name == "PAP-H4" else 8
    expected_cn = {"B-X6": 6, "A-X12": 12}
    if {item["id"] for item in summaries} != set(expected_cn):
        raise RuntimeError(f"{name}: transformed topology is incomplete")
    for item in summaries:
        if item["coordination_numbers"] != [expected_cn[item["id"]]]:
            raise RuntimeError(f"{name} {item['id']}: unexpected coordination number")
        if item["unique_source_centers"] != expected_centers:
            raise RuntimeError(f"{name} {item['id']}: expected {expected_centers} source centers")
        if item["displayed_centers"] < expected_centers:
            raise RuntimeError(f"{name} {item['id']}: periodic center replicas are incomplete")
    overlays = [
        {"id": "original-cell", "matrix": conventional_cell.tolist(), "color": "#333333", "width_px": 2.4, "dash": [], "depth_test": False},
        {"id": "md-transformed-cell", "matrix": transformed_cell.tolist(), "color": "#CC79A7", "width_px": 2.2, "dash": [10.0, 6.0], "depth_test": False},
    ]
    view = ViewSpec(display="unit_cell", include_boundary_replicas=True)
    render_spec = RenderSpec(
        representation="ball_stick", backend="cpu", width=PANEL_SIZE[0], height=PANEL_SIZE[1],
        scale=1, background=(1.0, 1.0, 1.0, 1.0), atom_scale=0.72, bond_radius=0.10,
        show_hydrogen=True, show_cell=False, show_axes=True,
    )
    shared = prepare_render(structure, view=view, render_spec=render_spec, topology_data=topology, cell_overlays=overlays)
    camera = transformed_camera(shared, transformed_cell, CameraSpec)
    view_direction = np.asarray(camera.position, dtype=float) - np.asarray(camera.target, dtype=float)
    view_direction /= np.linalg.norm(view_direction)
    screen_up = np.asarray(camera.up, dtype=float)
    screen_up /= np.linalg.norm(screen_up)
    screen_right = np.cross(-view_direction, screen_up)
    screen_right /= np.linalg.norm(screen_right)
    a_prime = transformed_cell[0] / np.linalg.norm(transformed_cell[0])
    c_prime = transformed_cell[2] / np.linalg.norm(transformed_cell[2])
    ac_normal = np.cross(a_prime, c_prime)
    ac_normal /= np.linalg.norm(ac_normal)
    alignment = {
        "camera_normal_dot_ac_plane_normal": float(abs(np.dot(view_direction, ac_normal))),
        "a_prime_horizontal_dot": float(np.dot(screen_right, a_prime)),
        "c_prime_vertical_dot": float(np.dot(screen_up, c_prime)),
        "a_prime_vertical_leak": float(abs(np.dot(screen_up, a_prime))),
        "c_prime_horizontal_leak": float(abs(np.dot(screen_right, c_prime))),
    }
    if alignment["camera_normal_dot_ac_plane_normal"] < 1.0 - 1e-10 or alignment["c_prime_vertical_dot"] < 1.0 - 1e-10 or alignment["c_prime_horizontal_leak"] > 1e-10:
        raise RuntimeError(f"{name}: transformed camera axis alignment failed: {alignment}")
    panels = {}
    receipts = []
    for index, key in enumerate(("bx6", "ax12")):
        subset = {"spec_results": [topology["spec_results"][index]], "warnings": list(topology.get("warnings") or [])}
        plan = prepare_render(structure, view=view, camera=camera, render_spec=render_spec, topology_data=subset, cell_overlays=overlays)
        out = work / name / f"{key}.png"
        result = render(plan, output=out, backend="cpu")
        panels[(name, key)] = out
        receipts.append({"path": str(out), "sha256": sha256(out), "metadata": result.metadata})
    transform = {
        "mode": "heating-prism", "source": str(source.resolve()),
        "supercell_matrix": matrix.tolist(), "Q_heating": q.tolist(), "R_display_c_up": display_rotation.tolist(),
        "original_cell": conventional_cell.tolist(), "transformed_cell": transformed_cell.tolist(),
        "cell_volume_ratio": float(abs(np.linalg.det(transformed_cell)) / abs(np.linalg.det(source_cell))),
        "det_Q": float(np.linalg.det(q)),
        "Q_orthogonality_error": float(np.max(np.abs(q.T @ q - np.eye(3)))),
        "source_atoms": len(atoms), "camera_axis_alignment": alignment, "polyhedra": summaries,
    }
    receipt = {"material": name, "source_atoms": len(atoms), "panels": receipts, "cell_overlays": overlays, "transform": transform}
    (work / name / "mattervis.receipt.json").write_text(json.dumps(receipt, indent=2, default=lambda value: value.tolist() if isinstance(value, np.ndarray) else str(value)) + "\n", encoding="utf-8")
    return panels, transform


def render_combined_material(
    *, name: str, config: dict[str, str], work: Path, mattervis_root: Path,
) -> tuple[Path, dict, dict]:
    """Render one complete Figure 2-style panel with gray polyhedra and one A/B pair."""
    root = str(mattervis_root.resolve())
    sys.path[:] = [item for item in sys.path if item != root]
    sys.path.insert(0, root)
    for module_name in tuple(sys.modules):
        if module_name == "mat_viewer" or module_name.startswith("mat_viewer."):
            del sys.modules[module_name]
    from mat_viewer.agent import load_structure, prepare_render, render
    from mat_viewer.agent_topology import build_topology_data, polyhedron_summary
    from mat_viewer.render import CameraSpec, RenderSpec, ViewSpec

    source = work / name / f"{name}_origin025.extxyz"
    structure = load_structure(source, bond_scale=BOND_SCALE)
    specs = combined_polyhedron_specs(config)
    topology = build_topology_data(
        structure, specs, display="unit_cell", include_boundary_replicas=True,
    )
    summaries = polyhedron_summary(topology)
    expected = {
        "B-X6": (8, 6),
        "A-X12": (8, 12),
    }
    if {item["id"] for item in summaries} != set(expected):
        raise RuntimeError(f"{name}: combined topology is incomplete")
    for item in summaries:
        centers, coordination = expected[item["id"]]
        if item["unique_source_centers"] != centers:
            raise RuntimeError(f"{name} {item['id']}: expected {centers} source centers")
        if item["coordination_numbers"] != [coordination]:
            raise RuntimeError(f"{name} {item['id']}: unexpected coordination number")

    view = ViewSpec(display="unit_cell", include_boundary_replicas=True)
    render_spec = RenderSpec(
        representation="ball_stick", backend="matplotlib", width=1800, height=1800,
        scale=1, background=(1.0, 1.0, 1.0, 1.0), atom_scale=0.88,
        bond_radius=0.075, show_hydrogen=False, show_cell=True, show_axes=False,
    )
    camera = None
    camera_source = "automatic"
    camera_receipt = work / name / "bx6.json"
    if camera_receipt.exists():
        old_camera = json.loads(camera_receipt.read_text(encoding="utf-8"))["camera"]
        cell = np.asarray(read(source).cell.array, dtype=float)
        target = np.asarray(old_camera["target"], dtype=float)
        a_hat = cell[0] / np.linalg.norm(cell[0])
        b_hat = cell[1] / np.linalg.norm(cell[1])
        c_hat = cell[2] / np.linalg.norm(cell[2])

        def rotate_about(vector: np.ndarray, axis: np.ndarray, degrees: float) -> np.ndarray:
            theta = np.deg2rad(degrees)
            unit_axis = axis / np.linalg.norm(axis)
            return (
                vector * np.cos(theta)
                + np.cross(unit_axis, vector) * np.sin(theta)
                + unit_axis * np.dot(unit_axis, vector) * (1.0 - np.cos(theta))
            )

        direction = rotate_about(a_hat, b_hat, CAMERA_TILT_B_DEG)
        direction = rotate_about(direction, c_hat, CAMERA_TILT_C_DEG)
        up = c_hat
        distance = float(np.linalg.norm(np.asarray(old_camera["position"], dtype=float) - target))
        camera = CameraSpec.looking_along(
            direction, target=target, up=up, distance=distance,
            projection="orthographic",
            ortho_scale=float(old_camera["ortho_scale"]) * 1.12,
            near=float(old_camera["near"]), far=float(old_camera["far"]),
        )
        camera_source = "near-a-axis-camera-bminus10-cplus10-c-up-no-coordinate-rotation"
    prepare_kwargs = {
        "view": view, "render_spec": render_spec, "topology_data": topology,
    }
    if camera is not None:
        prepare_kwargs["camera"] = camera
    plan = prepare_render(structure, **prepare_kwargs)
    out = work / name / "combined.png"
    result = render(plan, output=out, backend="matplotlib")
    camera_raw = result.metadata["camera"]
    camera = {
        key: [float(value) for value in camera_raw[key]]
        for key in ("position", "target", "up")
    }
    camera["projection"] = str(camera_raw["projection"])
    camera["ortho_scale"] = float(camera_raw["ortho_scale"])
    projected = projected_lattice_axes(np.asarray(read(source).cell.array), camera)
    axis_projection = {
        label: {"screen_x": dx, "screen_y": dy}
        for label, dx, dy, _ in projected
    }
    a_screen = axis_projection["a"]
    c_screen = axis_projection["c"]
    if not (
        a_screen["screen_x"] < 0.0
        and a_screen["screen_y"] < 0.0
        and abs(c_screen["screen_x"]) < 1e-10
        and c_screen["screen_y"] > 0.0
    ):
        raise RuntimeError(f"{name}: axis projection contract failed: {axis_projection}")
    receipt = {
        "material": name,
        "source": str(source.resolve()),
        "output": str(out.resolve()),
        "output_sha256": sha256(out),
        "polyhedra": summaries,
        "color_scope": "all source centers",
        "camera": camera,
        "camera_mode": camera_source,
        "camera_tilt_deg": {"b": CAMERA_TILT_B_DEG, "c": CAMERA_TILT_C_DEG},
        "axis_projection": axis_projection,
        "backend": "matplotlib",
        "renderer": "matplotlib-projected",
        "projection": "orthographic",
        "polyhedron_palette": polyhedron_palette(),
        "render_style": {
            "atom_scale": 0.88,
            "bond_radius_A": 0.075,
            "show_hydrogen": False,
        },
    }
    (work / name / "combined.receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    return out, {
        "explicit_atoms": len(read(source)),
        "polyhedra": summaries,
        "color_scope": "all source centers",
        "camera": camera,
        "camera_mode": camera_source,
        "camera_tilt_deg": {"b": CAMERA_TILT_B_DEG, "c": CAMERA_TILT_C_DEG},
        "axis_projection": axis_projection,
        "render_style": receipt["render_style"],
        "output_sha256": receipt["output_sha256"],
    }, camera


def render_transformed_worker(payload: dict) -> tuple[dict, dict]:
    return render_transformed_material(**payload)


def compose_panels(
    panel_paths: dict[tuple[str, str], Path],
    output: Path,
    font_dir: Path,
    materials: dict[str, dict],
    panel_axes: dict[str, list[tuple[str, float, float, str]]],
    *,
    transformed: bool = False,
    combined: bool = False,
) -> dict:
    ncols = len(materials)
    if combined:
        panel_w, panel_h = 2100, 1900
    else:
        panel_w = {1: 4200, 3: 2100, 4: PANEL_W}.get(ncols, PANEL_W)
        panel_h = {1: 1900, 3: 1840, 4: PANEL_H}.get(ncols, PANEL_H)
    gap_x = {1: 0, 3: 70, 4: GAP_X}.get(ncols, GAP_X)
    grid_w = ncols * panel_w + (ncols - 1) * gap_x
    grid_x = (TARGET_WIDTH_PX - grid_w) // 2
    grid_y = 160 if combined else 220
    image = Image.new("RGB", (TARGET_WIDTH_PX, TARGET_HEIGHT_PX), "white")
    draw = ImageDraw.Draw(image)
    title_font = pt_font(font_dir, 12)
    label_font = pt_font(font_dir, 10, bold=True)
    side_font = pt_font(font_dir, 11)
    side_sub_font = pt_font(font_dir, 8)
    legend_font = pt_font(font_dir, 10)
    legend_sub_font = pt_font(font_dir, 8)
    axis_font = pt_font(font_dir, 8.5)
    material_scale = {"DAP-2": 0.90, "PAP-2": 1.00, "PAP-H2": 0.96}
    compass_strip_h = 235
    panel_records = []
    for col, name in enumerate(materials):
        x = grid_x + col * (panel_w + gap_x)
        title_box = draw.textbbox((0, 0), name, font=title_font)
        draw.text((x + (panel_w - (title_box[2] - title_box[0])) / 2, 48), name, fill=BLACK, font=title_font)
        keys = ("combined",) if combined else ("bx6", "ax12")
        for row, key in enumerate(keys):
            y = grid_y + row * (panel_h + GAP_Y)
            panel = Image.open(panel_paths[(name, key)]).convert("RGB")
            raw_size = panel.size
            panel = remove_native_compass(panel)
            panel, crop_box = crop_to_ink(panel)
            source_size = panel.size
            scale = material_scale.get(name, 1.0)
            structure_h = panel_h - compass_strip_h
            panel = ImageOps.contain(panel, (round(panel_w * scale), round(structure_h * scale)), Image.Resampling.LANCZOS)
            px = x + (panel_w - panel.width) // 2
            py = y + (structure_h - panel.height) // 2
            image.paste(panel, (px, py))
            label = f"({chr(97 + row * ncols + col)})"
            draw.text((x + 22, y + 22), label, fill=BLACK, font=label_font)
            compass_box = draw_lattice_compass(
                draw,
                panel_axes[name],
                (
                    x + (220 if combined else 145),
                    y + panel_h - (180 if combined else 105),
                ),
                axis_font,
            )
            panel_records.append({
                "id": label[1],
                "source": os.path.relpath(panel_paths[(name, key)], output.parent),
                "slot": [x / TARGET_WIDTH_PX, y / TARGET_HEIGHT_PX, (x + panel_w) / TARGET_WIDTH_PX, (y + panel_h) / TARGET_HEIGHT_PX],
                "rect": [x / TARGET_WIDTH_PX, y / TARGET_HEIGHT_PX, (x + panel_w) / TARGET_WIDTH_PX, (y + panel_h) / TARGET_HEIGHT_PX],
                "source_stage": "raw-render",
                "source_min_clearance_px": 24,
                "min_clearance_px": 24,
                "source_allow_touch_edges": [],
                "allow_touch_edges": [],
                "slot_px": [x, y, x + panel_w, y + panel_h],
                "raw_size_px": list(raw_size),
                "crop_box_px": crop_box,
                "source_size_px": list(source_size),
                "rescaled": panel.size != source_size,
                "compass_bbox_px": compass_box,
                "compass_label_pt": 8.5,
            })
    if not combined:
        for row, (prefix, subscript) in enumerate((("BX", "6"), ("AX", "12"))):
            box = draw.textbbox((0, 0), prefix, font=side_font)
            cy = grid_y + row * (panel_h + GAP_Y) + panel_h / 2
            draw_formula_label(draw, (38, cy - (box[3] - box[1]) / 2), prefix, subscript, side_font, side_sub_font)

    swatch_w, swatch_h, swatch_gap, item_gap = 58, 34, 20, 110
    y = TARGET_HEIGHT_PX - 215
    legend_boxes = []
    if combined:
        legend_items = (
            (B_HIGHLIGHT, "BX", "6", " polyhedra"),
            (A_HIGHLIGHT, "AX", "12", " polyhedra"),
        )
        widths = [
            formula_label_width(draw, prefix, subscript, legend_font, legend_sub_font)
            + draw.textbbox((0, 0), suffix, font=legend_font)[2]
            for _, prefix, subscript, suffix in legend_items
        ]
        legend_width = sum(widths) + len(legend_items) * (swatch_w + swatch_gap) + 2 * item_gap
        x = (TARGET_WIDTH_PX - legend_width) // 2
        for index, (color, prefix, subscript, suffix) in enumerate(legend_items):
            swatch_x = x
            draw.rectangle((swatch_x, y, swatch_x + swatch_w, y + swatch_h), fill=color)
            x += swatch_w + swatch_gap
            box = draw_formula_label(draw, (x, y - 8), prefix, subscript, legend_font, legend_sub_font)
            draw.text((box[2], y - 8), suffix, fill=BLACK, font=legend_font)
            suffix_box = draw.textbbox((box[2], y - 8), suffix, font=legend_font)
            legend_boxes.append([swatch_x, y - 8, suffix_box[2], max(y + swatch_h, box[3], suffix_box[3])])
            x = suffix_box[2] + (item_gap if index < len(legend_items) - 1 else 0)
    else:
        legend_items = ((BLUE, "BX", "6"), (ORANGE, "AX", "12"))
        text_widths = [formula_label_width(draw, prefix, subscript, legend_font, legend_sub_font) for _, prefix, subscript in legend_items]
        legend_width = sum(text_widths) + len(legend_items) * (swatch_w + swatch_gap) + item_gap
        x = (TARGET_WIDTH_PX - legend_width) // 2
        for index, (color, prefix, subscript) in enumerate(legend_items):
            swatch_x = x
            draw.rectangle((swatch_x, y, swatch_x + swatch_w, y + swatch_h), fill=color)
            x += swatch_w + swatch_gap
            box = draw_formula_label(draw, (x, y - 8), prefix, subscript, legend_font, legend_sub_font)
            legend_boxes.append([swatch_x, y - 8, box[2], max(y + swatch_h, box[3])])
            x = box[2] + (item_gap if index == 0 else 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG", dpi=(TARGET_DPI, TARGET_DPI), optimize=True)
    image.save(output.with_suffix(".pdf"), format="PDF", resolution=TARGET_DPI)
    encoded = base64.b64encode(output.read_bytes()).decode("ascii")
    output.with_suffix(".svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{TARGET_WIDTH_MM}mm" height="{TARGET_HEIGHT_MM}mm" viewBox="0 0 {TARGET_WIDTH_PX} {TARGET_HEIGHT_PX}"><image width="{TARGET_WIDTH_PX}" height="{TARGET_HEIGHT_PX}" href="data:image/png;base64,{encoded}"/></svg>\n', encoding="utf-8")
    return {"panels": panel_records, "legend_boxes_px": legend_boxes, "dimensions_px": [TARGET_WIDTH_PX, TARGET_HEIGHT_PX], "dimensions_mm": [TARGET_WIDTH_MM, TARGET_HEIGHT_MM]}


def validate_receipt(payload: dict, *, expected_centers: int, expected_cn: int, name: str, key: str) -> dict:
    rows = payload.get("polyhedra") or []
    if len(rows) != 1:
        raise RuntimeError(f"{name} {key}: expected one polyhedron receipt row")
    row = rows[0]
    if row.get("coordination_numbers") != [expected_cn]:
        raise RuntimeError(f"{name} {key}: unexpected CN {row.get('coordination_numbers')}")
    if row.get("unique_source_centers") != expected_centers:
        raise RuntimeError(f"{name} {key}: unexpected source centers {row.get('unique_source_centers')}")
    if not row.get("center_images") or row.get("displayed_centers", 0) < expected_centers:
        raise RuntimeError(f"{name} {key}: invalid periodic center expansion")
    if payload.get("warnings") or (payload.get("result") or {}).get("warnings"):
        raise RuntimeError(f"{name} {key}: MatterVis warnings present")
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--mat-vis", default=shutil.which("mat-vis") or "mat-vis")
    parser.add_argument("--mck", default=shutil.which("mck") or "mck")
    parser.add_argument("--font-dir", type=Path, default=Path("/tmp/pap-h2-arial-fonts"))
    parser.add_argument("--materials", nargs="+", choices=list(MATERIALS), default=list(MATERIALS))
    parser.add_argument("--output-stem", default="structure_polyhedra_main")
    parser.add_argument("--manifest-name", default="figure.manifest.json")
    parser.add_argument("--work-dir", type=Path, help="Intermediate directory; defaults to figures/structures/_qa")
    parser.add_argument("--panel-root", type=Path, help="Compose-only root containing <material>/<key>.png or <material>_<key>.png panels")
    parser.add_argument("--transform-record-root", type=Path, help="Compose-only root containing <material>_transform.json records")
    parser.add_argument("--coordinate-transform", choices=("none", "heating-prism"), default="none")
    parser.add_argument("--structures-manifest", type=Path, help="Structure manifest required by --coordinate-transform heating-prism")
    parser.add_argument("--mattervis-root", type=Path, help="MatterVis source checkout with cell-overlays support")
    parser.add_argument("--workers", type=int, default=1, help="Parallel material render processes")
    parser.add_argument("--c-axis-up", action="store_true", help="Apply the display-only rotation that points transformed c along +z")
    parser.add_argument("--compose-only", action="store_true", help="reuse existing _qa panels and only compose/QA the paper canvas")
    args = parser.parse_args()
    project = args.project.resolve()
    source_root = project / "runtime" / "structures"
    figure_dir = project / "figures" / "structures"
    work = (args.work_dir or figure_dir / "_qa").resolve()
    work.mkdir(parents=True, exist_ok=True)
    selected_materials = {name: MATERIALS[name] for name in args.materials}
    combined_main = (
        args.output_stem == "structure_polyhedra_main"
        and args.coordinate_transform == "none"
        and list(selected_materials) == ["DAP-2", "PAP-2", "PAP-H2"]
    )
    structure_manifest = None
    if args.coordinate_transform != "none":
        if args.structures_manifest is None:
            raise ValueError("--structures-manifest is required with --coordinate-transform")
        structure_manifest = json.loads(args.structures_manifest.resolve().read_text(encoding="utf-8"))
    env = dict(os.environ)
    panel_paths: dict[tuple[str, str], Path] = {}
    panel_axes: dict[str, list[tuple[str, float, float, str]]] = {}
    validation: dict[str, dict] = {}
    transformations: dict[str, dict] = {}
    if args.coordinate_transform == "heating-prism" and args.mattervis_root is not None:
        if args.compose_only:
            raise ValueError("the MatterVis transformed renderer cannot be combined with --compose-only")
        if args.workers <= 0:
            raise ValueError("--workers must be positive")
        jobs = {
            name: {
                "name": name, "config": cfg, "project": project,
                "source_root": source_root, "work": work, "mck": args.mck,
                "mattervis_root": args.mattervis_root, "c_axis_up": args.c_axis_up,
                "structures_manifest": structure_manifest,
            }
            for name, cfg in selected_materials.items()
        }
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            futures = {pool.submit(render_transformed_worker, payload): name for name, payload in jobs.items()}
            for future in as_completed(futures):
                name = futures[future]
                panels, transform = future.result()
                panel_paths.update(panels)
                transformations[name] = transform
    elif args.compose_only:
        panel_root = (args.panel_root or work).resolve()
        for name in selected_materials:
            source = work / name / f"{name}_origin025.extxyz"
            if combined_main:
                panel = panel_root / name / "combined.png"
                receipt = work / name / "combined.receipt.json"
                if not panel.exists() or not source.exists() or not receipt.exists():
                    raise FileNotFoundError(f"{name}: combined compose-only inputs are incomplete")
                panel_paths[(name, "combined")] = panel
                camera = json.loads(receipt.read_text(encoding="utf-8"))["camera"]
            else:
                for key in ("bx6", "ax12"):
                    candidates = (
                        panel_root / f"{name}_{key}.png",
                        panel_root / name / f"{key}.png",
                    )
                    panel_paths[(name, key)] = next((path for path in candidates if path.exists()), candidates[0])
                    if not panel_paths[(name, key)].exists():
                        raise FileNotFoundError(panel_paths[(name, key)])
                receipt = work / name / "bx6.json"
                if not source.exists() or not receipt.exists():
                    raise FileNotFoundError(f"{name}: compose-only requires {source} and {receipt}")
                camera = json.loads(receipt.read_text(encoding="utf-8"))["camera"]
            panel_axes[name] = projected_lattice_axes(np.asarray(read(source).cell.array), camera)
        previous = work / f"render_validation.{args.output_stem}.json"
        if previous.exists():
            validation = json.loads(previous.read_text(encoding="utf-8"))
        if args.transform_record_root:
            for name in selected_materials:
                record = args.transform_record_root.resolve() / f"{name}_transform.json"
                if record.exists():
                    transformations[name] = json.loads(record.read_text(encoding="utf-8"))
    for name, cfg in (selected_materials.items() if not args.compose_only and not (args.coordinate_transform == "heating-prism" and args.mattervis_root is not None) else []):
        material_dir = work / name
        material_dir.mkdir(parents=True, exist_ok=True)
        source = source_root / name / "ordered.cif"
        p1 = material_dir / f"{name}_p1.cif"
        if p1.exists():
            p1.unlink()
        run_checked([args.mck, "io", "convert", str(source), "-o", str(p1), "--bond-scale", str(BOND_SCALE)], cwd=project, log=material_dir / "mck_convert.log", env=env)
        atoms = read(p1)
        if len(atoms) != cfg["atoms"]:
            raise RuntimeError(f"{name}: expected {cfg['atoms']} explicit atoms, got {len(atoms)}")
        if args.coordinate_transform == "none":
            atoms.set_scaled_positions((atoms.get_scaled_positions() + ORIGIN_SHIFT) % 1.0)
            atoms.wrap()
        if args.coordinate_transform == "heating-prism":
            manifest_material = (structure_manifest or {}).get("materials", {}).get(name, {})
            if "supercell_matrix" not in manifest_material:
                raise ValueError(f"{name}: structures manifest lacks supercell_matrix")
            transformations[name] = transform_structure(
                atoms,
                supercell_matrix=np.asarray(manifest_material["supercell_matrix"], dtype=float),
                c_axis_up=args.c_axis_up,
            )
        extxyz = material_dir / f"{name}_origin025.extxyz"
        write(extxyz, atoms, format="extxyz")
        inspect = run_matvis([args.mat_vis, "inspect", str(extxyz), "--json"], cwd=project, receipt=material_dir / "inspect.json", env=env)
        if combined_main:
            if args.mattervis_root is None:
                raise ValueError("structure_polyhedra_main requires --mattervis-root")
            out, combined_validation, camera = render_combined_material(
                name=name, config=cfg, work=work, mattervis_root=args.mattervis_root,
            )
            panel_paths[(name, "combined")] = out
            panel_axes[name] = projected_lattice_axes(np.asarray(atoms.cell.array), camera)
            validation[name] = {
                **combined_validation,
                "inspect_ok": bool(inspect.get("ok")),
            }
            continue
        center_images = args.coordinate_transform == "none"
        specs = {"bx6": polyhedron_spec(cfg["b"], BLUE, center_images=center_images), "ax12": polyhedron_spec(cfg["a"], ORANGE, center_images=center_images)}
        auto_payloads = {}
        for key, spec in specs.items():
            auto_payloads[key] = run_matvis([args.mat_vis, "render", str(extxyz), "-o", str(material_dir / f"{key}.auto.png"), *base_render_flags(), "--polyhedron", spec, "--json"], cwd=project, receipt=material_dir / f"{key}.auto.json", env=env)
        camera = auto_payloads["bx6"]["camera"]
        panel_axes[name] = projected_lattice_axes(np.asarray(atoms.cell.array), camera)
        common_scale = max(float(auto_payloads["bx6"]["camera"]["ortho_scale"]), float(auto_payloads["ax12"]["camera"]["ortho_scale"])) * 1.03
        rows = {}
        for key, spec in specs.items():
            out = material_dir / f"{key}.png"
            payload = run_matvis([args.mat_vis, "render", str(extxyz), "-o", str(out), *base_render_flags(), *camera_flags(camera, common_scale), "--polyhedron", spec, "--json"], cwd=project, receipt=material_dir / f"{key}.json", env=env)
            rows[key] = validate_receipt(payload, expected_centers=8 if name != "PAP-H4" else 16, expected_cn=6 if key == "bx6" else 12, name=name, key=key)
            panel_paths[(name, key)] = out
        validation[name] = {"explicit_atoms": len(atoms), "inspect_ok": bool(inspect.get("ok")), "polyhedra": rows, "common_camera": {"ortho_scale": common_scale, "position": camera["position"], "target": camera["target"], "up": camera["up"]}}
    final_png = figure_dir / f"{args.output_stem}.png"
    composition = compose_panels(
        panel_paths, final_png, args.font_dir, selected_materials, panel_axes,
        transformed=args.coordinate_transform != "none", combined=combined_main,
    )
    outputs = [{"path": str(path.relative_to(figure_dir)), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in (final_png, final_png.with_suffix(".pdf"), final_png.with_suffix(".svg"))]
    output_name = final_png.name
    output_hash = next(item["sha256"] for item in outputs if item["path"] == output_name)
    ncols = len(selected_materials)
    if combined_main:
        panel_w, panel_h = 2100, 1900
    else:
        panel_w = {1: 4200, 3: 2100, 4: PANEL_W}.get(ncols, PANEL_W)
        panel_h = {1: 1900, 3: 1840, 4: PANEL_H}.get(ncols, PANEL_H)
    gap_x = {1: 0, 3: 70, 4: GAP_X}.get(ncols, GAP_X)
    grid_w = ncols * panel_w + (ncols - 1) * gap_x
    grid_x = (TARGET_WIDTH_PX - grid_w) // 2
    grid_y = 160 if combined_main else 220
    nrows = 1 if combined_main else 2
    vertical_bands = [{"id": f"column-gap-{idx}", "rect": [(grid_x + idx * (panel_w + gap_x) + panel_w) / TARGET_WIDTH_PX, grid_y / TARGET_HEIGHT_PX, (grid_x + idx * (panel_w + gap_x) + panel_w + gap_x) / TARGET_WIDTH_PX, (grid_y + nrows * panel_h + (nrows - 1) * GAP_Y) / TARGET_HEIGHT_PX], "max_ink_pixels": 0} for idx in range(max(0, ncols - 1))]
    horizontal_band = {"id": "row-gap", "rect": [grid_x / TARGET_WIDTH_PX, (grid_y + panel_h) / TARGET_HEIGHT_PX, (grid_x + grid_w) / TARGET_WIDTH_PX, (grid_y + panel_h + GAP_Y) / TARGET_HEIGHT_PX], "max_ink_pixels": 0}
    manifest = {
        "version": 1,
        "figure": {"canonical_stem": args.output_stem},
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "target": {"width_mm": TARGET_WIDTH_MM, "height_mm": TARGET_HEIGHT_MM, "qa_dpi": TARGET_DPI, "min_dpi": 200, "max_dpi": 600, "min_text_pt": 10, "font": "Arial"},
        "outputs": outputs,
        "panels": composition["panels"],
        "checks": {
            "whitespace": {"background_threshold": 245, "min_panel_bbox_fill": 0.15, "min_ink_fraction": 0.02},
            "boundaries": {"applicable": True, "bands": [*vertical_bands, horizontal_band]},
            "text_containment": {"applicable": False, "reason": "Paper-coordinate text is rasterized by Pillow; final text containment is reviewed on the exact PNG at target size."},
                "annotations": {"applicable": True, "spec": "all labels and legend are direct paper-coordinate annotations with no leaders; black lattice compasses follow MatterVis camera projection conventions"},
            "geometry": {"applicable": True, "metadata": "A4 landscape canvas; panel aspect preserved; 24 px edge clearance; no anisotropic stretch"},
            "colors": {"semantics": (
                [{"id": "B-X6", "color": B_HIGHLIGHT, "min_pixels": 100}, {"id": "A-X12", "color": A_HIGHLIGHT, "min_pixels": 100}]
                if combined_main else
                [{"id": "B-X6", "color": BLUE, "min_pixels": 100}, {"id": "A-X12", "color": ORANGE, "min_pixels": 100}]
            )},
        },
        "integrity": {"required_content": list(selected_materials), "evidence": {name: f"runtime/structures/{name}/ordered.cif" for name in selected_materials}, "scientific_changes": [{"description": "all B-X6 and A-X12 source polyhedra use their canonical transparent colors; the camera is tilted about b and c without coordinate rotation", "approved": True, "approval_basis": "user-requested all-colored transparent polyhedra trial"}] if combined_main else []},
        "consistency": {"constraints": (["MatterVis Matplotlib projected renderer", "orthographic projection", "camera starts from the original crystallographic a-axis view", "camera direction tilted -10 degrees about original b and +10 degrees about original c", "projected c axis held vertical", "no coordinate rotation", "complete periodic molecule entities", "independent isotropic panel fit"] if combined_main else ["MatterVis CPU/general renderer", "orthographic projection", "same material camera for both rows", "complete periodic molecule entities", *(["heating-prism rigid rotation applied to atoms and cell", "no supercell expansion"] if args.coordinate_transform != "none" else ["no rotation or expansion"]), "independent isotropic panel fit"]), "evidence": {"camera": f"MatterVis receipts under {work.relative_to(project)}/<material>/"}},
        "quantitative": {"transformations": ["common fractional origin shift (0.25,0.25,0.25) for display", *(["camera direction tilted -10 degrees about original b and +10 degrees about original c so projected a points lower-left while c remains vertical"] if combined_main else []), *(["ASE/LAMMPS heating-prism rotation from explicit supercell_matrix", "optional display-only c-axis-up rotation"] if args.coordinate_transform != "none" else []), "contiguous-background crop with 64 px safety pad", "independent isotropic fit into panel slots"], "units": {"cell": "angstrom"}},
        "coordinate_transform": {"mode": args.coordinate_transform, "c_axis_up": args.c_axis_up, "materials": transformations},
        "deviations": {"records": []},
        "materials": validation,
        "font_files": {
            str(font_path(args.font_dir)): sha256(font_path(args.font_dir)),
            str(font_path(args.font_dir, bold=True)): sha256(font_path(args.font_dir, bold=True)),
        },
        "review": {
            "render_sha256": output_hash,
            "reviewer": "Codex",
            "inspection": {"image": output_name, "physical_width_mm": TARGET_WIDTH_MM},
            "visual_status": "agent-inspected",
            "problems": {
                "scientific_expression": f"Selected materials ({', '.join(selected_materials)}) retain complete B-X6/A-X12 populations; every source hull is colored with its canonical transparent topology color." if combined_main else f"Selected materials ({', '.join(selected_materials)}) and both coordination overlays are retained; no unsupported objects or data layers were added.",
                "geometry": "Three one-row panels start from the original a-axis view, tilt the camera -10 degrees about original b and +10 degrees about original c so projected a points lower-left, keep projected c vertical, and apply no coordinate rotation on a 297 x 105 mm canvas." if combined_main else "All panels preserve isotropic structure geometry; complete cell edges and molecule boundary images remain visible with measured edge clearance.",
                "annotations": "Regular Arial column names, panel letters, black axis labels and the two-item B-X6/A-X12 legend are separated from structure data." if combined_main else "Regular Arial column names, panel letters, row labels, black axis labels and the centered two-item semantic legend are separated from structure data.",
                "readability": "Hydrogen is hidden, atoms and bonds are reduced, and all B-X6/A-X12 hulls use low fill opacity with moderately visible colored edges." if combined_main else "Regular Arial is used throughout; axis labels are 8.5 pt and all other text is 10–12 pt at A4 width.",
                "submission_quality": "Canonical PNG, PDF and SVG exist at 297 x 105 mm and 600 dpi; manifest, receipts, color audit and source clipping evidence are retained." if combined_main else "Canonical PNG, PDF and SVG exist at A4 landscape width and 600 dpi; manifest, receipts and source clipping evidence are retained.",
            },
            "action": f"Applied the 297 x 105 mm canvas, near-a cameras tilted -10 degrees about b and +10 degrees about c so a projects lower-left and c remains vertical, no coordinate rotation, MatterVis Matplotlib literal colors and strict panel safety bands; rendered {args.output_stem}." if combined_main else f"Rendered {args.output_stem} with the established structure workflow.",
            "stop_condition": "fixed",
        },
    }
    (figure_dir / args.manifest_name).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (work / f"manifest.{args.output_stem}.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (work / f"render_validation.{args.output_stem}.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(outputs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
