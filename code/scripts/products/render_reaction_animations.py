#!/usr/bin/env python3
"""Render corrected exact-graph Heating reaction animations."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import subprocess
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
MATTERVIS = ROOT / "algorithm" / "MatterVis"
for path in (SCRIPTS, MATTERVIS, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from _lib import legacy_npt300 as nptlib  # noqa: E402
from mat_viewer import render  # noqa: E402
from mat_viewer import prepare_render  # noqa: E402
from mat_viewer.loader.lammps_batch import index_lammps_dump, read_lammps_frame  # noqa: E402
from mat_viewer.render.camera import CameraTransform  # noqa: E402
from mat_viewer.render.contracts import (  # noqa: E402
    BondStyle,
    CameraSpec,
    LinePrimitive,
    RenderSpec,
    ViewSpec,
)
from mat_viewer.render.cpu import render as render_cpu  # noqa: E402
from mat_viewer.render.geometry import color_to_rgba  # noqa: E402
from continuity_bonds import (  # noqa: E402
    MAX_CONTINUITY_FRAMES,
    VISUAL_H_X_LIMIT_A,
    continuity_hints,
)
import render_heating_polyhedron_mp4 as poly  # noqa: E402
import render_polyhedra_reaction_snapshots as snapshots  # noqa: E402
from reaction_animation_common import (  # noqa: E402
    ComponentGraph,
    build_full_scene,
    build_local_scene,
    component_containing,
    ensure_timeline,
    read_timeline,
    sha256,
    target_polyhedra,
    validate_components,
)

WIDTH, HEIGHT = 1754, 1240
HEADER, FOOTER = 104, 92
PANEL_WIDTH, PANEL_HEIGHT = WIDTH // 2, HEIGHT - HEADER - FOOTER
ARIAL = "/usr/share/fonts/ARIAL.TTF"
ARIAL_BOLD = "/usr/share/fonts/ARIALBD.TTF"
ARIAL_ITALIC = "/usr/share/fonts/ARIALI.TTF"
EXPECTED_TRACKS = {
    "DAP_2_CN", "PAP_2_CN", "PAP_H2_CN", "DAP_2_NH", "PAP_2_NH",
    "PAP_H2_NH", "DAP_2_CH", "PAP_2_CH", "PAP_H2_CH_C2alpha",
    "PAP_H2_CH_C3alpha",
}
# Manuscript Movie S1–S10 order. Delivery names keep the track id after the number.
MOVIE_NUMBERS = {
    "DAP_2_NH": 1,
    "PAP_2_NH": 2,
    "PAP_H2_NH": 3,
    "DAP_2_CH": 4,
    "PAP_2_CH": 5,
    "PAP_H2_CH_C2alpha": 6,
    "PAP_H2_CH_C3alpha": 7,
    "DAP_2_CN": 8,
    "PAP_2_CN": 9,
    "PAP_H2_CN": 10,
}
if set(MOVIE_NUMBERS) != EXPECTED_TRACKS:
    raise RuntimeError("movie numbers do not cover the canonical tracks")
CONTINUITY_STYLE = BondStyle(
    color="#657D83", opacity=0.42, width_px=3.0, dash=(7.0, 5.0)
)
_FRAME_BATCH = None


def relative(path: Path, parent: Path = ROOT) -> str:
    return os.path.relpath(path, parent)


def movie_stem(track_id: str, style: str = "numbered") -> str:
    if track_id not in EXPECTED_TRACKS:
        raise ValueError(f"unknown reaction track: {track_id}")
    if style == "numbered":
        return f"S{MOVIE_NUMBERS[track_id]}-{track_id}"
    if style == "track-id":
        return track_id
    raise ValueError(f"unknown video name style: {style}")


def video_output_paths(output_root: Path, track_id: str, candidate_only: bool,
                       name_style: str, replace_existing: bool):
    metadata_dir = output_root / "metadata" / track_id
    video_dir = output_root / "videos"
    stem = movie_stem(track_id, name_style)
    suffixes = (".candidate.gif",) if candidate_only else (".mp4", ".gif")
    existing = [video_dir / f"{stem}{suffix}" for suffix in suffixes
                if (video_dir / f"{stem}{suffix}").exists()]
    if not replace_existing and (metadata_dir.exists() or existing):
        raise FileExistsError(f"existing track outputs: {metadata_dir}, {existing}; use a fresh output directory")
    return metadata_dir, video_dir, stem


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def event_schedule(total: int, event: int, count: int) -> list[int]:
    if count > total:
        raise ValueError("output frame count exceeds trajectory length")
    dense = set(range(max(0, event - 24), min(total, event + 25)))
    required = {0, total - 1, *dense}
    baseline_count = max(2, count - len(required))
    baseline = np.rint(
        np.expm1(np.linspace(0.0, np.log1p(total - 1), baseline_count))
    ).astype(int)
    selected = required | set(baseline.tolist())
    if len(selected) < count:
        available = np.asarray(sorted(set(range(total)).difference(selected)), dtype=int)
        fill = available[
            np.rint(
                np.linspace(0, len(available) - 1, count - len(selected))
            ).astype(int)
        ]
        selected.update(fill.tolist())
    while len(selected) > count:
        removable = sorted(
            selected.difference(required),
            key=lambda value: (abs(value - event), value),
            reverse=True,
        )
        if not removable:
            raise RuntimeError("required event frames exceed output frame budget")
        selected.remove(removable[0])
    result = sorted(selected)
    if len(result) != count or not set(range(event - 2, event + 3)).issubset(result):
        raise RuntimeError("event schedule failed the five-frame event-window contract")
    if result[0] != 0 or result[-1] != total - 1:
        raise RuntimeError("animation must span the complete 0–100 ps trajectory")
    return result


def font(size: int, bold: bool = False, italic: bool = False):
    if italic and Path(ARIAL_ITALIC).is_file():
        return ImageFont.truetype(ARIAL_ITALIC, size=size)
    if bold and Path(ARIAL_BOLD).is_file():
        return ImageFont.truetype(ARIAL_BOLD, size=size)
    candidates = (
        ARIAL if Path(ARIAL).is_file() else "",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def scale_bar_length(camera: CameraSpec) -> float:
    target = 2 * camera.ortho_scale / PANEL_HEIGHT * PANEL_WIDTH * 0.20
    exponent = 10 ** np.floor(np.log10(max(target, 1e-8)))
    values = np.asarray([1, 2, 5, 10]) * exponent
    return float(values[np.argmin(np.abs(values - target))])


def draw_scale_bar(canvas: Image.Image, camera: CameraSpec, panel_x: int) -> None:
    draw = ImageDraw.Draw(canvas)
    length_A = scale_bar_length(camera)
    pixels = int(round(length_A / (2 * camera.ortho_scale / PANEL_HEIGHT)))
    x, y = panel_x + 34, HEIGHT - 24
    draw.line((x, y, x + pixels, y), fill="#111111", width=4)
    draw.line((x, y - 7, x, y + 7), fill="#111111", width=4)
    draw.line((x + pixels, y - 7, x + pixels, y + 7), fill="#111111", width=4)
    draw.text((x, y - 70), f"{length_A:g} Å", fill="#111111", font=font(38))


def draw_centered_segments(
    draw: ImageDraw.ImageDraw,
    segments: list[tuple[str, str]],
    y: int,
    size: int,
) -> None:
    """Draw title segments centered on ``y`` (segment baseline).

    Each segment is ``(text, style)`` with ``style`` one of ``"normal"``,
    ``"italic"``, ``"sub"`` (subscript) or ``"super"`` (superscript). Sub- and
    superscripts are rendered with a smaller font and a vertical offset so the
    perchlorate formula reads ``ClO₄⁻`` regardless of whether the resolved font
    ships Unicode sub/superscript glyphs (Arial does not).
    """
    small = max(1, int(round(size * 0.66)))
    sub_shift = int(round(size * 0.22))
    super_shift = int(round(size * 0.26))

    def measure(text: str, style: str) -> tuple[object, float]:
        if style in ("sub", "super"):
            face = font(small)
        else:
            face = font(size, italic=(style == "italic"))
        return face, draw.textlength(text, font=face)

    width = sum(measure(text, style)[1] for text, style in segments)
    x = (WIDTH - width) / 2
    for text, style in segments:
        face, advance = measure(text, style)
        if style == "sub":
            draw.text((x, y + sub_shift), text, fill="#111111", font=face)
        elif style == "super":
            draw.text((x, y - super_shift), text, fill="#111111", font=face)
        else:
            draw.text((x, y), text, fill="#111111", font=face)
        x += advance


# Unicode sub/superscript characters mapped to their base glyph so they can be
# rendered as true typographic sub/superscripts with a plain (Arial) font.
_SUBSCRIPTS = {
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
}
_SUPERSCRIPTS = {
    "⁻": "−", "⁺": "+", "⁰": "0", "¹": "1", "²": "2", "³": "3",
    "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
}


def channel_segments(channel: str) -> list[tuple[str, str]]:
    """Parse a channel label into styled ``(text, style)`` segments.

    Greek arc/position markers (α/β) are italicised; Unicode subscripts and
    superscripts are converted to real sub/superscript segments; everything else
    is a normal segment.
    """
    segments: list[tuple[str, str]] = []
    buffer = ""

    def flush() -> None:
        nonlocal buffer
        if buffer:
            segments.append((buffer, "normal"))
            buffer = ""

    for character in channel:
        if character in "αβ":
            flush()
            segments.append((character, "italic"))
        elif character in _SUBSCRIPTS:
            flush()
            segments.append((_SUBSCRIPTS[character], "sub"))
        elif character in _SUPERSCRIPTS:
            flush()
            segments.append((_SUPERSCRIPTS[character], "super"))
        else:
            buffer += character
    flush()
    return segments


def compose(left, right, *, event, time_ps, full_camera, local_camera) -> np.ndarray:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "white")
    canvas.paste(Image.fromarray(left).convert("RGB"), (0, HEADER))
    canvas.paste(Image.fromarray(right).convert("RGB"), (PANEL_WIDTH, HEADER))
    draw = ImageDraw.Draw(canvas)
    channel = str(event["channel_class"])
    segments: list[tuple[str, str]] = [(f"{event['material']} | ", "normal")]
    segments.extend(channel_segments(channel))
    segments.extend([(" | 1666 K | ", "normal"), ("t", "italic"), (f" = {time_ps:.2f} ps", "normal")])
    draw_centered_segments(draw, segments, 28, 38)
    draw.line((PANEL_WIDTH, HEADER, PANEL_WIDTH, HEADER + PANEL_HEIGHT), fill="#777777", width=2)
    draw_scale_bar(canvas, full_camera, 0)
    draw_scale_bar(canvas, local_camera, PANEL_WIDTH)
    return np.asarray(canvas)


def camera_for_cell(frame) -> CameraSpec:
    cell = np.asarray(frame.cell, dtype=float)
    direction = np.cross(cell[0], cell[1])
    target = np.asarray(frame.origin, dtype=float) + 0.5 * np.sum(cell, axis=0)
    aspect = PANEL_WIDTH / PANEL_HEIGHT
    scale = 0.58 * max(np.linalg.norm(cell[1]), np.linalg.norm(cell[0]) / aspect)
    return CameraSpec.looking_along(
        direction,
        target=target,
        up=cell[1],
        distance=max(80, 3 * np.linalg.norm(cell[2])),
        projection="orthographic",
        ortho_scale=scale,
        near=0.01,
        far=1000,
    )


def local_camera(scenes, event_scene, frame, event) -> CameraSpec:
    focus = np.asarray([
        atom["cart"] for atom in event_scene["atoms"]
        if atom.get("_render_opacity_group_id") == "focus"
    ])
    maximum_extent = max(
        float(np.ptp(np.asarray([
            atom["cart"] for atom in scene["atoms"]
            if atom.get("_render_opacity_group_id") == "focus"
        ]), axis=0).max())
        for scene in scenes
    )
    # Match the released polyhedra_reaction_snapshots close-up: view perpendicular
    # to the reaction axis so both the A-site donor and the perchlorate acceptor
    # are visible, rather than looking down the donor->acceptor line edge-on.
    donor = event.get("donor_atom_id_zero_based")
    acceptor = event.get("acceptor_o_atom_id_zero_based")
    positions = {
        int(atom): np.asarray(position, dtype=float)
        for atom, position in event_scene["atom_positions_by_id"].items()
    }
    reaction_axis = None
    if donor is not None and acceptor is not None:
        donor = int(donor)
        acceptor = int(acceptor)
        if donor in positions and acceptor in positions:
            reaction_axis = positions[acceptor] - positions[donor]
        else:
            reaction_axis = snapshots.pbc_vector(frame, donor, acceptor)
    if reaction_axis is None or float(np.linalg.norm(reaction_axis)) < 1e-8:
        reaction_axis = np.cross(frame.cell[0], frame.cell[1])
    reaction_axis = reaction_axis / np.linalg.norm(reaction_axis)
    # Choose an up vector not parallel to the reaction axis: try the c axis, then
    # the a/b axes and the Cartesian basis, so the perpendicular view is always
    # well defined even when one axis aligns with the reaction axis.
    up = None
    for candidate in (
        np.asarray(frame.cell[2], dtype=float),
        np.asarray(frame.cell[0], dtype=float),
        np.asarray(frame.cell[1], dtype=float),
        np.asarray([0.0, 0.0, 1.0]),
        np.asarray([1.0, 0.0, 0.0]),
        np.asarray([0.0, 1.0, 0.0]),
    ):
        projected = candidate - np.dot(candidate, reaction_axis) * reaction_axis
        if float(np.linalg.norm(projected)) >= 1e-6:
            up = projected
            break
    if up is None:
        up = np.asarray([0.0, 0.0, 1.0])
    up = up / np.linalg.norm(up)
    direction = np.cross(reaction_axis, up)
    if float(np.linalg.norm(direction)) < 1e-8:
        direction = np.cross(frame.cell[0], frame.cell[1])
    direction = direction / np.linalg.norm(direction)
    # Center on the tracked focus anchor (which every frame pins near the origin
    # via PBC unwrapping) with a small bias toward the acceptor so the
    # perchlorate is visible at the event without pushing the focus off-panel at
    # late frames. The orthographic scale is sized from the per-event focus
    # extent (not the global maximum or the donor-acceptor separation), keeping
    # the focus large enough to satisfy the occupancy and clearance QA.
    focus_positions = np.asarray([
        atom["cart"] for atom in event_scene["atoms"]
        if atom.get("_render_opacity_group_id") == "focus"
    ])
    if donor in positions and acceptor in positions:
        center = 0.10 * positions[acceptor]
    else:
        center = np.zeros(3)
    event_extent = float(np.ptp(focus_positions, axis=0).max()) if len(focus_positions) else maximum_extent
    ortho_scale = max(8.5, 1.30 * event_extent)
    return CameraSpec.looking_along(
        direction,
        target=tuple(center),
        up=up,
        distance=max(30, 5 * maximum_extent),
        projection="orthographic",
        ortho_scale=ortho_scale,
        near=0.01,
        far=1000,
    )


def reaction_color(event: dict) -> str:
    from _lib.heating_colors import REACTION_COLORS

    if event["channel"] == "CN":
        return REACTION_COLORS["RO-CN"]
    if event["channel"] == "NH":
        return REACTION_COLORS["HT-NH-ClO4"]
    if "C2" in event["track_id"]:
        return REACTION_COLORS["HT-C2-ClO4"]
    if "C3alpha" in event["track_id"]:
        return REACTION_COLORS["HT-C3a-ClO4"]
    if "C3beta" in event["track_id"]:
        return REACTION_COLORS["HT-C3b-ClO4"]
    return REACTION_COLORS["HT-CH-ClO4"]


def merge_focus_components(
    components: tuple[ComponentGraph, ...],
    focus: ComponentGraph,
    parent_ids: set[int],
) -> ComponentGraph:
    selected = [component for component in components if component is focus]
    selected.extend(
        component for component in components
        if component is not focus and component.atom_set & parent_ids
    )
    if len(selected) == 1:
        return focus
    return ComponentGraph(
        species=" + ".join(component.species for component in selected),
        atom_ids=tuple(sorted({atom for component in selected for atom in component.atom_ids})),
        bonds=tuple(bond for component in selected for bond in component.bonds),
    )


def reaction_pairs(event: dict, broken_pair: tuple[int, int] | None):
    if event["channel"] == "CN":
        if broken_pair is None:
            raise RuntimeError("CN event annotation lacks the audited broken pair")
        return (("broken-c-n", *broken_pair),)
    donor = int(event["donor_atom_id_zero_based"])
    hydrogen = int(event["lost_h_atom_id_zero_based"])
    acceptor = int(event["acceptor_o_atom_id_zero_based"])
    return (
        ("broken-donor-h", donor, hydrogen),
        ("formed-h-o", hydrogen, acceptor),
    )


def event_primitives(scene: dict, event: dict, broken_pair: tuple[int, int] | None):
    positions = {
        int(atom): np.asarray(position, dtype=float)
        for atom, position in scene["atom_positions_by_id"].items()
    }
    pairs = reaction_pairs(event, broken_pair)
    color = color_to_rgba(reaction_color(event))
    result = []
    for name, left, right in pairs:
        if left not in positions or right not in positions:
            continue
        result.append(
            LinePrimitive(
                semantic_id=f"reaction-contact:{name}",
                segments=np.asarray([[positions[left], positions[right]]]),
                rgba=color,
                width_px=7.0,
                dash=(18.0, 11.0),
                depth_test=True,
                metadata={"kind": "reaction_contact", "contact": name},
            )
        )
    return tuple(result)


def draw_event_contacts(image: np.ndarray, scene: dict, camera, event, broken_pair):
    positions = {
        int(atom): np.asarray(position, dtype=float)
        for atom, position in scene["atom_positions_by_id"].items()
    }
    projected = CameraTransform(camera, PANEL_WIDTH, PANEL_HEIGHT)
    canvas = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    color = reaction_color(event)
    count = 0
    for _, left, right in reaction_pairs(event, broken_pair):
        if left not in positions or right not in positions:
            continue
        points = projected.project_world(np.asarray([positions[left], positions[right]]))
        if not np.all(points.visible):
            continue
        start, end = points.xy
        vector = end - start
        length = float(np.linalg.norm(vector))
        if length < 1.0:
            continue
        direction = vector / length
        cursor = 0.0
        while cursor < length:
            dash_end = min(length, cursor + 18.0)
            p0 = start + direction * cursor
            p1 = start + direction * dash_end
            draw.line((tuple(p0), tuple(p1)), fill=color, width=7)
            cursor += 29.0
        count += 1
    return np.asarray(canvas), count


def render_scene(scene, camera, spec, *, overlays=()):
    plan = prepare_render(
        scene,
        view=ViewSpec(display=scene["display_mode"], include_boundary_replicas=False),
        camera=camera,
        render_spec=spec,
    )
    if overlays:
        viewport = plan.viewports[0]
        viewport = replace(
            viewport,
            primitives=tuple(sorted((*viewport.primitives, *overlays), key=lambda item: item.semantic_id)),
        )
        plan = replace(plan, viewports=(viewport,))
    result = render_cpu(plan, format="png")
    return np.asarray(Image.open(BytesIO(result.data)).convert("RGB")), result.plan_sha256


def attach_continuity_annotations(full_scene, local_scene, hints):
    """Add native visual hints only; never modify ReacNet graph edges."""
    local_positions = local_scene["atom_positions_by_id"]
    retained = []
    for hint in hints:
        hydrogen, partner = hint.hydrogen, hint.partner
        if full_scene["atoms"][hydrogen]["_render_opacity_group_id"] == "background":
            continue
        identifier = f"continuity:H{hydrogen}-X{partner}"
        style = asdict(CONTINUITY_STYLE)
        start = np.asarray(full_scene["atoms"][hydrogen]["cart"], dtype=float)
        end = np.asarray(full_scene["atoms"][partner]["cart"], dtype=float)
        panels = []
        if abs(np.linalg.norm(end - start) - hint.distance_A) <= 1e-4:
            full_scene.setdefault("bond_annotations", []).append({
                "id": identifier,
                "start": start.tolist(),
                "end": end.tolist(),
                "atom_indices": [hydrogen, partner],
                "style": style,
            })
            panels.append("full")
        if str(hydrogen) in local_positions and str(partner) in local_positions:
            local_start = np.asarray(local_positions[str(hydrogen)], dtype=float)
            local_end = np.asarray(local_positions[str(partner)], dtype=float)
            # Separate close-up components undergo tiny center-alignment shifts;
            # compare displayed endpoints to the exact PBC distance, but never
            # bridge a whole-cell image offset or an unrelated atom.
            if abs(np.linalg.norm(local_end - local_start) - hint.distance_A) <= 0.05:
                local_scene.setdefault("bond_annotations", []).append({
                    "id": identifier,
                    "start": local_start.tolist(),
                    "end": local_end.tolist(),
                    "atom_indices": [hydrogen, partner],
                    "style": style,
                })
                panels.append("local")
        if not panels:
            continue
        retained.append({
            "hydrogen_atom_id_zero_based": hydrogen,
            "partner_atom_id_zero_based": partner,
            "partner_element": hint.element,
            "distance_A": hint.distance_A,
            "frames_since_real_bond": hint.frames_since_bond,
            "panels": panels,
        })
    return retained


def _limit_worker_threads() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except ImportError:
        pass


def _frame_worker_init() -> None:
    _limit_worker_threads()


def _compose_ordinal(ordinal: int):
    batch = _FRAME_BATCH
    if batch is None:
        raise RuntimeError("frame batch was not initialized")
    frame_index = batch["indices"][ordinal]
    full_scene = batch["full_scenes"][ordinal]
    local_scene = batch["local_scenes"][ordinal]
    frame_metrics = batch["metrics"][ordinal]
    event = batch["event"]
    full_camera = batch["full_camera"]
    local_camera_spec = batch["local_camera"]
    left, left_hash = render_scene(full_scene, full_camera, batch["full_spec"])
    overlays = (
        event_primitives(local_scene, event, batch["broken_pair"])
        if frame_index in batch["event_window"]
        else ()
    )
    right, right_hash = render_scene(
        local_scene,
        local_camera_spec,
        batch["local_spec"],
        overlays=overlays,
    )
    visible_contacts = 0
    if frame_index in batch["event_window"]:
        right, visible_contacts = draw_event_contacts(
            right, local_scene, local_camera_spec, event, batch["broken_pair"]
        )
    time_ps = float(batch["timesteps"][ordinal]) * 0.1 / 1000
    image = compose(
        left, right, event=event, time_ps=time_ps,
        full_camera=full_camera, local_camera=local_camera_spec,
    )
    transform = CameraTransform(local_camera_spec, PANEL_WIDTH, PANEL_HEIGHT)
    focus = np.asarray([
        atom["cart"] for atom in local_scene["atoms"]
        if atom.get("_render_opacity_group_id") == "focus"
    ])
    projection = transform.project_world(focus)
    bbox = [
        float(projection.xy[:, 0].min()), float(projection.xy[:, 1].min()),
        float(projection.xy[:, 0].max()), float(projection.xy[:, 1].max()),
    ]
    row = {
        "ordinal": ordinal,
        "frame_index": frame_index,
        "timestep": int(batch["timesteps"][ordinal]),
        "time_ps": time_ps,
        "selection_reason": (
            "event_window" if frame_index in batch["event_window"]
            else "full_trajectory_log_baseline"
        ),
        "focus_bbox_x0": bbox[0], "focus_bbox_y0": bbox[1],
        "focus_bbox_x1": bbox[2], "focus_bbox_y1": bbox[3],
        "focus_bbox_fraction": (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) / (PANEL_WIDTH * PANEL_HEIGHT),
        "maximum_full_bond_A": frame_metrics["full"]["maximum_bond_A"],
        "maximum_local_bond_A": frame_metrics["local"]["maximum_bond_A"],
        "potassium_bonds": frame_metrics["full"]["potassium_bonds"],
        "full_promoted_atom_count": (
            frame_metrics["full"]["focus_atom_count"]
            + frame_metrics["full"]["reaction_context_atom_count"]
        ),
        "full_singleton_atom_count": frame_metrics["full"]["singleton_atom_count"],
        "full_promoted_singleton_atom_count": frame_metrics["full"]["promoted_singleton_atom_count"],
        "local_visible_singleton_atom_count": frame_metrics["local"]["visible_singleton_atom_count"],
        "display_only_continuity_count": len(frame_metrics["display_only_continuity"]),
        "display_only_continuity_max_A": max(
            (item["distance_A"] for item in frame_metrics["display_only_continuity"]),
            default=0.0,
        ),
        "target_polyhedra": len(frame_metrics["polyhedra"]["rendered_sites"]),
        "reaction_contact_count": visible_contacts,
    }
    return image, {"full": left_hash, "local": right_hash}, row


def _render_composed_frame(ordinal: int):
    image, hashes, row = _compose_ordinal(ordinal)
    return ordinal, image, hashes, row


def _ordered_frame_results(pool, count: int, *, window: int):
    futures = {}
    next_submit = 0
    for expected in range(count):
        while next_submit < count and len(futures) < window:
            futures[next_submit] = pool.submit(_render_composed_frame, next_submit)
            next_submit += 1
        yield futures.pop(expected).result()


def render_track(root, output_root, event, count, fps, candidate_only, frame_workers=1,
                 name_style="numbered", replace_existing=False):
    metadata_dir, video_dir, stem = video_output_paths(
        output_root, event["track_id"], candidate_only, name_style, replace_existing,
    )
    structures_path = root / "manifests/structures_manifest.yaml"
    structures = yaml.safe_load(structures_path.read_text())
    item = structures["materials"][event["material"]]
    elements = list(item["elements_by_lammps_type"])
    a_fragments, x_fragments, _, _ = nptlib.build_fragments(
        event["material"], Path(item["supercell_cif"]), Path(item["lammps_data"]), elements
    )
    a_batch, x_batch = nptlib.fragment_batch(a_fragments), nptlib.fragment_batch(x_fragments)
    trajectory = root / f"runtime/heating/ft_iter7/{event['material']}/T1666/seed-{int(event['seed'])}/dump_nvt_freq-100.lammpstrj"
    ledger_path = root / f"figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_animations/_runtime/panelc1666/{event['material'].replace('-', '_')}.npz"
    with np.load(ledger_path) as source:
        ledger = {name: source[name] for name in source.files}
    dump = index_lammps_dump(trajectory)
    indices = event_schedule(len(dump.records), int(event["transition_frame"]), count)
    if candidate_only:
        event_ordinal = indices.index(int(event["transition_frame"]))
        indices = sorted(set([
            indices[0], indices[len(indices) // 2], indices[-1],
            *indices[max(0, event_ordinal - 2):event_ordinal + 3],
        ]))
    timeline, frame_map, timeline_receipt = ensure_timeline(
        root=root,
        model="ft_iter7",
        variant="reacnet-si01-10fs",
        material=event["material"],
        temperature=1666,
        seed=int(event["seed"]),
        track_id=event["track_id"],
        trajectory=trajectory,
        frame_indices=indices,
        elements=elements,
    )
    by_timestep = read_timeline(timeline)
    first = read_lammps_frame(dump, indices[0], sort_by_id=True)
    full_camera = camera_for_cell(first)
    broken_pair = None
    if event["channel"] == "CN":
        event_frame = read_lammps_frame(dump, int(event["transition_frame"]), sort_by_id=True)
        previous_frame = read_lammps_frame(dump, int(event["transition_previous_frame"]), sort_by_id=True)
        broken = snapshots.select_broken_bond(
            event_frame,
            previous_frame,
            a_fragments[int(event["site"])],
            event["operation"],
        )
        broken_pair = tuple(map(int, broken["atom_ids_zero_based"]))
        focus_anchor = next(
            atom for atom in broken_pair
            if event_frame.atomic_numbers[atom] == 7
        )
    else:
        focus_anchor = int(event["donor_atom_id_zero_based"])
    full_scenes, local_scenes, metrics = [], [], []
    reaction_context_ids = {
        int(value)
        for value in (
            event.get("lost_h_atom_id_zero_based"),
            event.get("acceptor_o_atom_id_zero_based"),
        )
        if value is not None
    }
    parent_ids = {
        int(value)
        for value in str(event.get("parent_atom_ids_zero_based") or "").split(";")
        if value != ""
    }
    # Include the complete perchlorate acceptor (Cl + 4 O) so the acceptor ion is
    # rendered as a solid ball-and-stick fragment in both panels, matching the
    # snapshot close-up rather than showing only the accepting oxygen.
    acceptor_atoms = event.get("acceptor_atom_ids_zero_based")
    acceptor_ids = {
        int(value) for value in str(acceptor_atoms or "").split(";") if value != ""
    }
    reaction_context_ids.update(acceptor_ids)
    continuity_state = {}
    previous_index = None
    for frame_index in indices:
        frame = read_lammps_frame(dump, frame_index, sort_by_id=True)
        components = by_timestep[frame_map[frame_index]]
        partition = validate_components(components, frame.natoms)
        focus = component_containing(components, focus_anchor)
        if event["channel"] != "CN" and parent_ids:
            focus = merge_focus_components(components, focus, parent_ids)
        overlays, poly_metrics = target_polyhedra(
            frame,
            site=int(event["site"]),
            a_batch=a_batch,
            x_batch=x_batch,
            b_indices=poly._b_indices(frame, event["material"], elements, a_batch),
            ledger=ledger,
        )
        full = build_full_scene(
            frame, components, focus, focus_anchor, overlays,
            reaction_context_ids=reaction_context_ids,
            parent_ids=parent_ids,
        )
        local = build_local_scene(
            frame,
            components,
            focus,
            focus_anchor,
            reaction_context_ids=reaction_context_ids,
            acceptor_atom_ids=acceptor_ids,
        )
        continuity_state, hints = continuity_hints(
            frame, components, frame_index, previous_index, continuity_state
        )
        continuity = attach_continuity_annotations(full, local, hints)
        previous_index = frame_index
        full_scenes.append(full)
        local_scenes.append(local)
        metrics.append({
            "frame_index": frame_index,
            "partition": partition,
            "full": full["graph_metrics"],
            "local": local["graph_metrics"],
            "polyhedra": poly_metrics,
            "display_only_continuity": continuity,
        })
    event_frame = read_lammps_frame(dump, int(event["transition_frame"]), sort_by_id=True)
    event_scene = local_scenes[indices.index(int(event["transition_frame"]))]
    local_camera_spec = local_camera(local_scenes, event_scene, event_frame, event)
    full_spec = RenderSpec(
        representation="ball_stick", backend="cpu", width=PANEL_WIDTH,
        height=PANEL_HEIGHT, scale=1, background=(1, 1, 1, 1),
        atom_scale=1.0, bond_radius=0.20, show_hydrogen=True, show_cell=True,
        show_axes=False, cell_color="#333333", cell_width_px=1.4,
    )
    local_spec = RenderSpec(
        representation="ball_stick", backend="cpu", width=PANEL_WIDTH,
        height=PANEL_HEIGHT, scale=1, background=(1, 1, 1, 1), atom_scale=1.1,
        bond_radius=0.13, show_hydrogen=True, show_cell=False, show_axes=False,
    )
    if metadata_dir.exists():
        import shutil
        shutil.rmtree(metadata_dir)
    metadata_dir.mkdir(parents=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    event_window = set(range(int(event["transition_frame"]) - 2, int(event["transition_frame"]) + 3))
    global _FRAME_BATCH
    _FRAME_BATCH = {
        "indices": indices,
        "full_scenes": full_scenes,
        "local_scenes": local_scenes,
        "metrics": metrics,
        "timesteps": [int(dump.records[frame_index].timestep) for frame_index in indices],
        "event": event,
        "broken_pair": broken_pair,
        "event_window": event_window,
        "full_camera": full_camera,
        "local_camera": local_camera_spec,
        "full_spec": full_spec,
        "local_spec": local_spec,
    }
    if frame_workers <= 0:
        raise ValueError("frame_workers must be positive")
    print(
        f"rendering {event['track_id']} frames={len(indices)} frame_workers={frame_workers}",
        flush=True,
    )
    images = [None] * len(indices)
    frame_rows = [None] * len(indices)
    plan_hashes = [None] * len(indices)
    if frame_workers == 1:
        for ordinal in range(len(indices)):
            image, hashes, row = _compose_ordinal(ordinal)
            images[ordinal] = image
            plan_hashes[ordinal] = hashes
            frame_rows[ordinal] = row
    else:
        if "fork" not in multiprocessing.get_all_start_methods():
            raise RuntimeError("frame workers require the fork start method")
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(
            max_workers=min(frame_workers, len(indices)),
            mp_context=context,
            initializer=_frame_worker_init,
        ) as pool:
            for ordinal, image, hashes, row in _ordered_frame_results(
                pool, len(indices), window=max(2, frame_workers * 2),
            ):
                images[ordinal] = image
                plan_hashes[ordinal] = hashes
                frame_rows[ordinal] = row
                if ordinal % 10 == 0:
                    print(
                        f"{event['track_id']}: {ordinal + 1}/{len(indices)}",
                        flush=True,
                    )
    _FRAME_BATCH = None
    frames_csv = metadata_dir / "frames.csv"
    with frames_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(frame_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(frame_rows)
    qa_ordinals = sorted(set([
        0, len(indices) // 2, len(indices) - 1,
        *[index for index, value in enumerate(indices) if value in event_window],
    ]))
    previews = []
    for ordinal in qa_ordinals:
        path = metadata_dir / f"qa_{ordinal:03d}.png"
        Image.fromarray(images[ordinal]).save(path)
        previews.append(path)
    if candidate_only:
        storyboard = video_dir / f"{stem}.candidate.gif"
        imageio.mimsave(storyboard, images, duration=1 / fps, loop=0)
        outputs = [storyboard, *previews]
        status = "candidate"
    else:
        mp4 = video_dir / f"{stem}.mp4"
        gif = video_dir / f"{stem}.gif"
        with imageio.get_writer(
            mp4, format="FFMPEG", fps=fps, codec="libx264", macro_block_size=None,
        ) as writer:
            for image in images:
                writer.append_data(image)
        imageio.mimsave(gif, images, duration=1 / fps, loop=0)
        outputs = [mp4, gif, *previews]
        status = "rendered_pending_qa"
    payload = {
        "schema": "pap-h2.reaction-animation-track/v2",
        "visual_acceptance": "pending",
        "status": status,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "track": event,
        "source": {"path": relative(trajectory), "sha256": sha256(trajectory)},
        "timeline": {
            "path": relative(timeline), "sha256": sha256(timeline),
            "receipt": relative(timeline_receipt),
        },
        "frames_csv": {"path": frames_csv.name, "sha256": sha256(frames_csv)},
        "selected_frames": indices,
        "output_frames": len(indices),
        "fps": fps, "width": WIDTH, "height": HEIGHT,
        "video_name_style": name_style,
        "full_camera": asdict(full_camera), "local_camera": asdict(local_camera_spec),
        "bonding": {
            "mode": "exact_per_frame_reacnet_graph",
            "distance_inference": False,
            "ase_cutoff_mult": 1.20,
            "display_only_continuity": {
                "kind": "display-only continuity bond",
                "max_consecutive_frames": MAX_CONTINUITY_FRAMES,
                "max_distance_A_by_partner": VISUAL_H_X_LIMIT_A,
                "requires_previous_real_bond": True,
                "requires_current_singleton_h": True,
                "requires_nearest_heavy_atom_same_as_previous_partner": True,
                "style": asdict(CONTINUITY_STYLE),
                "scientific_bond_count_unchanged": True,
            },
        },
        "mattervis": {
            "source": "algorithm/MatterVis",
            "revision": subprocess.check_output(
                ["git", "-C", str(root / "algorithm/MatterVis"), "rev-parse", "HEAD"],
                text=True,
            ).strip(),
            "pull_request": "https://github.com/SchrodingersCattt/MatterVis/pull/142",
        },
        "event_annotation": {
            "mode": "depth_tested_dashed_contacts_in_event_window",
            "color": reaction_color(event),
            "broken_pair_atom_ids_zero_based": list(broken_pair) if broken_pair else None,
        },
        "colors": {"mode": "canonical_heating_hex", "unknown_element_policy": "error"},
        "full_panel": {
            "promotion_mode": "complete_current_components_intersecting_lineage",
            "background_mode": "wireframe_opacity_0.18",
            "singleton_component_policy": "exact_graph_normal_atom_scale_no_inferred_bonds",
        },
        "local_panel": {
            "tracked_acceptor_style": {
                "mode": "uniform_ball_stick",
                "atom_ids_zero_based": sorted(acceptor_ids),
                "atom_radius_scale": 1.0,
                "internal_bond_radius_scale": 1.0,
                "bond_source": "exact_per_frame_reacnet_graph",
            },
        },
        "polyhedra": {
            "mode": "target_A_and_shared_B_only",
            "records": [item["polyhedra"] for item in metrics],
        },
        "scene_metrics": metrics,
        "plan_hashes": plan_hashes,
        "outputs": [
            {"path": relative(path, output_root), "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in outputs
        ],
        "claim_boundary": "Reaction-component visualization; not a transition state, elementary barrier, or DSC activation-energy path.",
    }
    manifest = metadata_dir / "manifest.json"
    atomic_json(manifest, payload)
    print(f"finished {event['track_id']}", flush=True)
    return {
        "track_id": event["track_id"],
        "manifest": relative(manifest, output_root),
        "manifest_sha256": sha256(manifest),
    }


def render_track_task(task):
    root, output_root, event, count, fps, candidate_only, frame_workers, name_style, replace_existing = task
    return render_track(
        Path(root), Path(output_root), event, count, fps, candidate_only, frame_workers,
        name_style, replace_existing,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--event-table", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tracks", nargs="+")
    parser.add_argument("--output-frames", type=int, default=144)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--frame-workers", type=int, default=1)
    parser.add_argument("--candidate-only", action="store_true")
    parser.add_argument("--video-name-style", choices=("numbered", "track-id"), default="numbered")
    parser.add_argument("--replace-existing", action="store_true",
                        help="explicitly replace existing track metadata and video outputs")
    args = parser.parse_args()
    root = args.root.resolve()
    if root != ROOT.resolve() or args.model != "ft_iter7" or args.variant != "reacnet-si01-10fs":
        raise ValueError("explicit active root/model/variant contract failed")
    events = pd.read_csv(args.event_table).replace({np.nan: None}).to_dict("records")
    if {event["track_id"] for event in events} != EXPECTED_TRACKS:
        raise ValueError("event table does not match the nine-track contract")
    requested = set(args.tracks or EXPECTED_TRACKS)
    selected_events = [event for event in events if event["track_id"] in requested]
    if args.workers <= 0 or args.frame_workers <= 0:
        raise ValueError("workers must be positive")
    if args.workers > 1 and args.frame_workers > 1:
        raise ValueError("track workers and frame workers cannot both exceed 1")
    product_manifest = args.output_dir.resolve() / "reaction_animation_manifest.json"
    if product_manifest.exists() and not args.replace_existing:
        raise FileExistsError(f"existing product manifest: {product_manifest}; use a fresh output directory")
    tasks = [
        (
            str(root), str(args.output_dir.resolve()), event,
            args.output_frames, args.fps, args.candidate_only, args.frame_workers,
            args.video_name_style, args.replace_existing,
        )
        for event in selected_events
    ]
    if args.workers == 1:
        records = [render_track_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            records = list(pool.map(render_track_task, tasks, chunksize=1))
    records.sort(key=lambda record: record["track_id"])
    product = {
        "schema": "pap-h2.reaction-animations/v2",
        "visual_acceptance": "pending",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model, "variant": args.variant, "temperature_K": 1666,
        "event_table": {
            "path": relative(args.event_table.resolve()),
            "sha256": sha256(args.event_table.resolve()),
        },
        "candidate_only": args.candidate_only,
        "video_name_style": args.video_name_style,
        "tracks": records,
    }
    atomic_json(args.output_dir.resolve() / "reaction_animation_manifest.json", product)
    print(json.dumps({
        "tracks": len(records),
        "candidate_only": args.candidate_only,
        "frame_workers": args.frame_workers,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
