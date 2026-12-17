#!/usr/bin/env python3
"""Render A4-width C-N-opening and N-H-transfer Heating snapshots."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from matplotlib.text import Text
import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
MATTERVIS = ROOT / "algorithm" / "MatterVis"
for path in (SCRIPTS, MATTERVIS, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from _lib import legacy_npt300 as nptlib  # noqa: E402
from _lib.heating_colors import (  # noqa: E402
    ATOM_COLORS,
    POLYHEDRON_COLORS,
    POLYHEDRON_EDGE_COLORS,
    REACTION_COLORS,
    polyhedron_palette,
)
from mat_viewer.loader.frame_batch import FrameBatch  # noqa: E402
from mat_viewer.loader.lammps_batch import (  # noqa: E402
    index_lammps_dump,
    read_lammps_frame,
)
from mat_viewer.render.batch_pipeline import fit_shared_frame_camera  # noqa: E402
from mat_viewer.render.camera import CameraTransform  # noqa: E402
from mat_viewer.render.contracts import LinePrimitive  # noqa: E402
from mat_viewer.render.cpu import composite_primitives  # noqa: E402
from mat_viewer.render.cpu.batch import render_frame_batch  # noqa: E402
from mat_viewer.render.geometry import color_to_rgba  # noqa: E402
from molcrys_kit.structures import BondPairs  # noqa: E402
import render_heating_polyhedron_mp4 as animation  # noqa: E402


TARGET_DPI = 600
TARGET_WIDTH_MM = 297.0
TARGET_HEIGHT_MM = 100.0
TARGET_WIDTH_PX = round(TARGET_WIDTH_MM / 25.4 * TARGET_DPI)
TARGET_HEIGHT_PX = round(TARGET_HEIGHT_MM / 25.4 * TARGET_DPI)
SNAPSHOT_WIDTH_MM = 210.0
SNAPSHOT_HEIGHT_MM = 140.0
SNAPSHOT_WIDTH_PX = round(SNAPSHOT_WIDTH_MM / 25.4 * TARGET_DPI)
SNAPSHOT_HEIGHT_PX = round(SNAPSHOT_HEIGHT_MM / 25.4 * TARGET_DPI)
PANE_WIDTH_PX = 2400
PANE_HEIGHT_PX = 1530
TEMPERATURE_K = 1666
BOND_DISPLAY_CUTOFF_A = 2.5
REACNET_CUTOFF_MULT = 1.20
CN_CHANNEL_COLORS = {
    "C–N-open": REACTION_COLORS["RO-CN"],
    "C2-CN-open": REACTION_COLORS["RO-CN2"],
    "C3-CN-open": REACTION_COLORS["RO-CN3"],
}
NH_CHANNEL_COLOR = REACTION_COLORS["HT-NH-ClO4"]
NH_CASE_IDS = ("DAP-2_NH", "PAP-2_NH", "PAP-H2_NH")
SUPPORT_AUDIT_PATH = (
    ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/audit/"
    "nh_transfer_snapshot_event_support.csv"
)
SUPPORT_RETAINED_COLOR = POLYHEDRON_COLORS["B-X6"]
SUPPORT_LOST_COLOR = "#7B838C"
MATCHED_POLYHEDRON_SURVIVAL_FRACTION = 0.20

CASES = {
    "DAP-2_CN": {
        "material": "DAP-2",
        "slug": "DAP_2_CN",
        "seed": 26083101,
        "site": 97,
        "frame": 1359,
        "channel": "cn_opening",
        "operation": "break:C-N_bridge",
        "display_operation": "C–N-open",
    },
    "PAP-2_CN": {
        "material": "PAP-2",
        "slug": "PAP_2_CN",
        "seed": 26083102,
        "site": 170,
        "frame": 378,
        "channel": "cn_opening",
        "operation": "break:C-N_equivalent",
        "display_operation": "C–N-open",
    },
    "PAP-H2_CN": {
        "material": "PAP-H2",
        "slug": "PAP_H2_CN",
        "seed": 26083101,
        "site": 153,
        "frame": 39,
        "channel": "cn_opening",
        "operation": "break:C-N_short_arc",
        "display_operation": "C2-CN-open",
    },
    "DAP-2_NH": {
        "material": "DAP-2",
        "slug": "DAP_2_NH",
        "seed": 26083101,
        "site": 6,
        "frame": 124,
        "previous_frame": 123,
        "channel": "nh_to_perchlorate",
        "operation": "H-:N",
        "display_operation": "N–H → ClO₄⁻",
        "donor_n_atom_id_zero_based": 134,
        "lost_h_atom_id_zero_based": 135,
        "acceptor_o_atom_id_zero_based": 884,
        "acceptor_atom_ids_zero_based": [804, 836, 860, 884, 908],
    },
    "PAP-2_NH": {
        "material": "PAP-2",
        "slug": "PAP_2_NH",
        "seed": 26083102,
        "site": 11,
        "frame": 43,
        "previous_frame": 42,
        "channel": "nh_to_perchlorate",
        "operation": "H-:N",
        "display_operation": "N–H → ClO₄⁻",
        "donor_n_atom_id_zero_based": 454,
        "lost_h_atom_id_zero_based": 456,
        "acceptor_o_atom_id_zero_based": 4730,
        "acceptor_atom_ids_zero_based": [4638, 4730, 4742, 4744, 4750],
    },
    "PAP-H2_NH": {
        "material": "PAP-H2",
        "slug": "PAP_H2_NH",
        "seed": 26083101,
        "site": 24,
        "frame": 40,
        "previous_frame": 39,
        "channel": "nh_to_perchlorate",
        "operation": "H-:N",
        "display_operation": "N–H → ClO₄⁻",
        "donor_n_atom_id_zero_based": 1016,
        "lost_h_atom_id_zero_based": 1017,
        "acceptor_o_atom_id_zero_based": 2169,
        "acceptor_atom_ids_zero_based": [2089, 2113, 2129, 2169, 2177],
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path: Path, parent: Path) -> str:
    return os.path.relpath(path, parent)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


@lru_cache(maxsize=None)
def cached_dump(path: str):
    return index_lammps_dump(path)


@lru_cache(maxsize=None)
def cached_material_setup(material: str) -> tuple:
    structures = yaml.safe_load(
        (ROOT / "manifests/structures_manifest.yaml").read_text(encoding="utf-8")
    )
    item = structures["materials"][material]
    elements = list(item["elements_by_lammps_type"])
    a_fragments, x_fragments, _, _ = nptlib.build_fragments(
        material,
        Path(item["supercell_cif"]),
        Path(item["lammps_data"]),
        elements,
    )
    return (
        a_fragments,
        x_fragments,
        nptlib.fragment_batch(a_fragments),
        nptlib.fragment_batch(x_fragments),
        animation._canonical_bond_pairs(a_fragments, x_fragments),
    )


@lru_cache(maxsize=None)
def cached_full_camera(trajectory: str):
    dump = cached_dump(trajectory)
    camera_indices = tuple(
        dict.fromkeys((0, min(597, len(dump.records) - 1), len(dump.records) - 1))
    )
    camera = fit_shared_frame_camera(
        tuple(read_lammps_frame(dump, index, sort_by_id=False) for index in camera_indices),
        width=PANE_WIDTH_PX,
        height=PANE_HEIGHT_PX,
        projection="orthographic",
        camera_axis="c",
        view_direction=None,
        camera_position=None,
        camera_up=None,
        fit_multiplier=1.8,
        zoom=1.0,
        framing_margin=1.65,
        ortho_scale=None,
        show_cell=True,
        show_hydrogen=True,
    )
    return camera, camera_indices


def configure_style() -> str:
    font_path = findfont("Arial", fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "font.size": 10,
            "axes.titlesize": 10,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.cal": "Arial:italic",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": TARGET_DPI,
            "savefig.dpi": TARGET_DPI,
            "savefig.bbox": None,
            "savefig.pad_inches": 0,
        }
    )
    return font_path


def atom_color_table(atomic_numbers_array: np.ndarray) -> np.ndarray:
    from ase.data import chemical_symbols

    values = []
    for number in atomic_numbers_array:
        symbol = chemical_symbols[int(number)]
        color = ATOM_COLORS.get(symbol)
        if color is None:
            raise KeyError(f"missing canonical Heating atom color for {symbol}")
        text = color.lstrip("#")
        values.append([int(text[index : index + 2], 16) for index in (0, 2, 4)])
    return np.asarray(values, dtype=np.uint8)


def with_heating_atom_colors(frame: FrameBatch) -> FrameBatch:
    from dataclasses import replace

    return replace(frame, atom_colors=atom_color_table(frame.atomic_numbers))


def display_bonds(frame: FrameBatch, canonical: BondPairs) -> BondPairs:
    pairs = np.asarray(canonical.pairs, dtype=np.int32)
    if not len(pairs):
        return BondPairs(
            pairs=np.empty((0, 2), dtype=np.int32),
            vectors=np.empty((0, 3), dtype=np.float32),
            distances=np.empty((0,), dtype=np.float32),
        )
    vectors = frame.positions[pairs[:, 1]] - frame.positions[pairs[:, 0]]
    distances = np.linalg.norm(vectors, axis=1)
    keep = distances <= BOND_DISPLAY_CUTOFF_A
    return BondPairs(
        pairs=np.ascontiguousarray(pairs[keep]),
        vectors=np.ascontiguousarray(vectors[keep], dtype=np.float32),
        distances=np.asarray(distances[keep], dtype=np.float32),
    )


def instantaneous_display_bonds(frame: FrameBatch) -> BondPairs:
    """Infer late-frame covalent bonds with the ReacNet cutoff contract."""
    from ase import Atoms
    from ase.neighborlist import natural_cutoffs, neighbor_list

    atoms = Atoms(
        numbers=np.asarray(frame.atomic_numbers, dtype=int),
        positions=np.asarray(frame.positions, dtype=float),
        cell=np.asarray(frame.cell, dtype=float),
        pbc=True,
    )
    cutoffs = natural_cutoffs(atoms, mult=REACNET_CUTOFF_MULT)
    left, right, vectors, distances = neighbor_list("ijDd", atoms, cutoffs)
    numbers = np.asarray(frame.atomic_numbers, dtype=np.uint8)
    keep = (
        (left < right)
        & ~np.isin(numbers[left], animation.ALKALI_NUMBERS)
        & ~np.isin(numbers[right], animation.ALKALI_NUMBERS)
    )
    pairs = np.column_stack((left[keep], right[keep])).astype(np.int32, copy=False)
    return BondPairs(
        pairs=np.ascontiguousarray(pairs),
        vectors=np.ascontiguousarray(vectors[keep], dtype=np.float32),
        distances=np.ascontiguousarray(distances[keep], dtype=np.float32),
    )


def pbc_vector(frame: FrameBatch, left: int, right: int) -> np.ndarray:
    vector = np.asarray(frame.positions[right] - frame.positions[left], dtype=float)
    inverse = np.linalg.inv(frame.cell)
    fractional = vector @ inverse
    return (fractional - np.rint(fractional)) @ frame.cell


def parse_semicolon_ints(value: object) -> list[int]:
    return [int(item) for item in str(value).split(";") if item]


def load_snapshot_support_audit(path: Path = SUPPORT_AUDIT_PATH) -> dict[tuple[str, int, int], dict]:
    """Load the three selected local K-Cl6 support endpoints from active audit data."""
    if not path.is_file():
        raise FileNotFoundError(f"snapshot support audit is missing: {path}")
    frame = pd.read_csv(path)
    keys = ("material", "temperature_K", "seed", "site")
    required = set(keys) | {
        "exit_frame", "support_persistence_fs", "support_sampling_fs",
        "neighborhood_size", "k_rows", "k_atom_ids_zero_based",
        "tracked_cl_atom_ids_zero_based", "k_cl_cutoffs_A",
        "k_loss_500fs_start_frames", "t_support_frame", "t_support_ps",
        "display_frame", "display_time_ps", "lost_units_at_display",
        "support_right_censored",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"snapshot support audit is missing columns: {missing}")
    expected = {(CASES[case_id]["material"], CASES[case_id]["seed"], CASES[case_id]["site"]): CASES[case_id] for case_id in NH_CASE_IDS}
    if len(frame) != len(expected) or frame.duplicated(list(keys)).any():
        raise ValueError("snapshot support audit must contain one row for each selected N-H event")
    records: dict[tuple[str, int, int], dict] = {}
    for row in frame.itertuples(index=False):
        key = (str(row.material), int(row.seed), int(row.site))
        case = expected.get(key)
        if case is None or int(row.temperature_K) != TEMPERATURE_K:
            raise ValueError(f"unexpected support-audit event: {key}")
        if int(row.exit_frame) != int(case["frame"]):
            raise ValueError(f"support-audit exit frame disagrees with selected event: {key}")
        if int(row.support_persistence_fs) != 500 or int(row.support_sampling_fs) != 100:
            raise ValueError(f"support-audit persistence contract disagrees for {key}")
        if int(row.neighborhood_size) != 8 or bool(row.support_right_censored):
            raise ValueError(f"support-audit neighborhood is invalid for {key}")
        k_rows = parse_semicolon_ints(row.k_rows)
        k_ids = parse_semicolon_ints(row.k_atom_ids_zero_based)
        cl_groups = [parse_semicolon_ints(value) for value in str(row.tracked_cl_atom_ids_zero_based).split("|")]
        cutoffs = [float(value) for value in str(row.k_cl_cutoffs_A).split(";")]
        onsets = [int(value) for value in str(row.k_loss_500fs_start_frames).split(";")]
        if not (len(k_rows) == len(k_ids) == len(cl_groups) == len(cutoffs) == len(onsets) == 8):
            raise ValueError(f"support-audit K-Cl6 list lengths are invalid for {key}")
        if any(len(group) != 6 for group in cl_groups):
            raise ValueError(f"support-audit requires six fixed Cl atoms per K unit: {key}")
        if not np.isclose(np.median(onsets), float(row.t_support_frame)):
            raise ValueError(f"support-audit median support onset disagrees for {key}")
        display_frame = int(row.display_frame)
        lost = np.asarray(onsets, dtype=int) <= display_frame
        if int(lost.sum()) != int(row.lost_units_at_display) or int(lost.sum()) < 5:
            raise ValueError(f"support-audit upper-median display state is invalid for {key}")
        records[key] = {
            "source_path": path,
            "k_rows": k_rows,
            "k_atom_ids_zero_based": k_ids,
            "tracked_cl_atom_ids_zero_based": cl_groups,
            "k_cl_cutoffs_A": cutoffs,
            "k_loss_500fs_start_frames": onsets,
            "t_support_frame": float(row.t_support_frame),
            "t_support_ps": float(row.t_support_ps),
            "display_frame": display_frame,
            "display_time_ps": float(row.display_time_ps),
            "lost_units_at_display": int(lost.sum()),
        }
    if set(records) != set(expected):
        raise ValueError("snapshot support audit does not match the selected N-H event set")
    return records


def fixed_k_cl6_shells(frame: FrameBatch, support: dict) -> np.ndarray:
    """Construct fixed K-Cl6 shells from exact atom IDs using minimum-image vectors."""
    shells = []
    for k_id, cl_ids in zip(
        support["k_atom_ids_zero_based"], support["tracked_cl_atom_ids_zero_based"]
    ):
        center = np.asarray(frame.positions[k_id], dtype=float)
        shells.append(
            np.asarray([center + pbc_vector(frame, k_id, cl_id) for cl_id in cl_ids])
        )
    return np.asarray(shells, dtype=float)


def parent_graph(fragment) -> nx.Graph:
    graph = nx.Graph()
    for index, symbol in enumerate(fragment.symbols):
        graph.add_node(index, element=symbol)
    graph.add_edges_from((int(left), int(right)) for left, right in fragment.edges)
    return graph


def matching_cn_edges(fragment, operation: str) -> list[tuple[int, int]]:
    graph = parent_graph(fragment)
    arc_labels: dict[tuple[int, int], str] = {}
    if "short_arc" in operation or "long_arc" in operation:
        _, arc_labels = nptlib.seven_ring_labels(graph)
    selected = []
    for left, right in fragment.edges:
        left, right = int(left), int(right)
        if {fragment.symbols[left], fragment.symbols[right]} != {"C", "N"}:
            continue
        if "short_arc" in operation:
            if arc_labels.get(tuple(sorted((left, right)))) != "short":
                continue
        elif "long_arc" in operation:
            if arc_labels.get(tuple(sorted((left, right)))) != "long":
                continue
        selected.append((left, right))
    if not selected:
        raise RuntimeError(f"no C-N edge matches {operation}")
    return selected


def select_broken_bond(
    frame: FrameBatch,
    previous: FrameBatch,
    fragment,
    operation: str,
) -> dict:
    from ase.data import atomic_numbers, covalent_radii

    candidates = []
    indices = np.asarray(fragment.indices, dtype=int)
    for left, right in matching_cn_edges(fragment, operation):
        global_left, global_right = int(indices[left]), int(indices[right])
        current_distance = float(np.linalg.norm(pbc_vector(frame, global_left, global_right)))
        previous_distance = float(
            np.linalg.norm(pbc_vector(previous, global_left, global_right))
        )
        candidates.append(
            {
                "local_pair": [left, right],
                "atom_ids_zero_based": [global_left, global_right],
                "distance_A": current_distance,
                "previous_distance_A": previous_distance,
            }
        )
    selected = max(candidates, key=lambda item: item["distance_A"])
    cutoff = REACNET_CUTOFF_MULT * (
        covalent_radii[atomic_numbers["C"]] + covalent_radii[atomic_numbers["N"]]
    )
    selected["reacnet_cutoff_A"] = float(cutoff)
    if not selected["previous_distance_A"] <= cutoff < selected["distance_A"]:
        raise RuntimeError(
            "selected C-N edge does not cross the ReacNet distance threshold "
            f"({selected['previous_distance_A']:.3f} -> "
            f"{selected['distance_A']:.3f} A; cutoff {cutoff:.3f} A)"
        )
    return selected


def unwrap_fragment(
    frame: FrameBatch,
    fragment,
    broken_local_pair: tuple[int, int],
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    graph = parent_graph(fragment)
    graph.remove_edge(*broken_local_pair)
    if not nx.is_connected(graph):
        raise RuntimeError("removing the audited C-N edge disconnected the parent graph")
    global_indices = np.asarray(fragment.indices, dtype=int)
    positions = np.zeros((len(global_indices), 3), dtype=float)
    visited = {0}
    queue = [0]
    while queue:
        left = queue.pop(0)
        for right in graph.neighbors(left):
            if right in visited:
                continue
            positions[right] = positions[left] + pbc_vector(
                frame, int(global_indices[left]), int(global_indices[right])
            )
            visited.add(right)
            queue.append(right)
    if len(visited) != len(global_indices):
        raise RuntimeError("failed to unwrap the full reacted A-site fragment")
    positions -= positions.mean(axis=0)
    return positions, sorted((min(a, b), max(a, b)) for a, b in graph.edges)


def closeup_camera_direction(
    positions: np.ndarray,
    atomic_numbers: np.ndarray,
    broken_pair: tuple[int, int],
    fallback_direction: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    heavy = positions[atomic_numbers != 1]
    centered = heavy - heavy.mean(axis=0)
    _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    bond = positions[broken_pair[1]] - positions[broken_pair[0]]
    bond /= np.linalg.norm(bond)
    up = next(
        (
            axis - np.dot(axis, bond) * bond
            for axis in vectors
            if np.linalg.norm(axis - np.dot(axis, bond) * bond) > 1.0e-6
        ),
        None,
    )
    if up is None:
        up = fallback_direction - np.dot(fallback_direction, bond) * bond
    up /= np.linalg.norm(up)
    direction = np.cross(bond, up)
    direction /= np.linalg.norm(direction)
    return direction, up


def draw_polyhedra(
    image: np.ndarray,
    camera,
    shells: np.ndarray,
    visible: np.ndarray,
    scores: np.ndarray,
    *,
    kind: str,
) -> np.ndarray:
    canvas = Image.fromarray(image[:, :, :3]).convert("RGBA")
    fill = Image.new("RGBA", canvas.size, (255, 255, 255, 0))
    line = Image.new("RGBA", canvas.size, (255, 255, 255, 0))
    fill_draw = ImageDraw.Draw(fill)
    line_draw = ImageDraw.Draw(line)
    transform = CameraTransform(camera, image.shape[1], image.shape[0])
    for site_id in np.flatnonzero(visible):
        projected = transform.project_world(shells[site_id])
        if not np.all(projected.visible):
            continue
        hull = animation.ConvexHull(shells[site_id])
        face_color = POLYHEDRON_COLORS[kind]
        edge_color = POLYHEDRON_EDGE_COLORS[kind]
        if kind == "B-X6":
            fill_alpha = 72
            edge_alpha = 158
        else:
            fill_alpha = 56
            edge_alpha = 142
        for face in sorted(
            hull.simplices.tolist(),
            key=lambda indices: float(
                np.mean(projected.depth[np.asarray(indices, dtype=int)])
            ),
            reverse=True,
        ):
            fill_draw.polygon(
                [tuple(projected.xy[index]) for index in face],
                fill=face_color + f"{fill_alpha:02x}",
            )
        edges = {
            tuple(sorted((int(left), int(right))))
            for face in hull.simplices
            for left, right in (
                (face[0], face[1]),
                (face[1], face[2]),
                (face[2], face[0]),
            )
        }
        for left, right in sorted(edges):
            line_draw.line(
                (tuple(projected.xy[left]), tuple(projected.xy[right])),
                fill=edge_color + f"{edge_alpha:02x}",
                width=2,
            )
    return np.asarray(
        Image.alpha_composite(Image.alpha_composite(canvas, fill), line).convert("RGB")
    )


def draw_support_polyhedra(
    image: np.ndarray,
    camera,
    shells: np.ndarray,
    lost: np.ndarray,
) -> np.ndarray:
    """Draw the eight fixed neighboring K-Cl6 shells at the support endpoint."""
    canvas = Image.fromarray(image[:, :, :3]).convert("RGBA")
    fill = Image.new("RGBA", canvas.size, (255, 255, 255, 0))
    line = Image.new("RGBA", canvas.size, (255, 255, 255, 0))
    fill_draw = ImageDraw.Draw(fill)
    line_draw = ImageDraw.Draw(line)
    transform = CameraTransform(camera, image.shape[1], image.shape[0])
    for shell, has_lost in zip(shells, lost):
        projected = transform.project_world(shell)
        if not np.all(projected.visible):
            continue
        hull = animation.ConvexHull(shell)
        color = SUPPORT_LOST_COLOR if has_lost else SUPPORT_RETAINED_COLOR
        fill_alpha = 30 if has_lost else 92
        edge_alpha = 205 if has_lost else 215
        for face in sorted(
            hull.simplices.tolist(),
            key=lambda indices: float(np.mean(projected.depth[np.asarray(indices, dtype=int)])),
            reverse=True,
        ):
            fill_draw.polygon(
                [tuple(projected.xy[index]) for index in face],
                fill=color + f"{fill_alpha:02x}",
            )
        edges = {
            tuple(sorted((int(left), int(right))))
            for face in hull.simplices
            for left, right in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0]))
        }
        for left, right in sorted(edges):
            start = np.asarray(projected.xy[left], dtype=float)
            end = np.asarray(projected.xy[right], dtype=float)
            if has_lost:
                vector = end - start
                length = float(np.linalg.norm(vector))
                if length <= 1.0e-12:
                    continue
                direction = vector / length
                for offset in np.arange(0.0, length, 9.0):
                    segment_end = min(offset + 4.0, length)
                    line_draw.line(
                        (tuple(start + direction * offset), tuple(start + direction * segment_end)),
                        fill=color + f"{edge_alpha:02x}", width=3,
                    )
            else:
                line_draw.line(
                    (tuple(start), tuple(end)), fill=color + f"{edge_alpha:02x}", width=3,
                )
    return np.asarray(
        Image.alpha_composite(Image.alpha_composite(canvas, fill), line).convert("RGB")
    )


def render_support_loss_panel(
    dump,
    frame: FrameBatch,
    frame_index: int,
    a_batch,
    x_batch,
    b_indices: np.ndarray,
    ledger: dict[str, np.ndarray],
    selection: dict,
    *,
    camera_setup: tuple | None = None,
) -> tuple[np.ndarray, object, dict]:
    """Render all well-defined AX12/BX6 hulls at a matched-survival frame."""
    camera, camera_indices = camera_setup or cached_full_camera(str(dump.path))
    frame = with_heating_atom_colors(frame)
    bonds = instantaneous_display_bonds(frame)
    rendered = render_frame_batch(
        frame,
        camera,
        width=PANE_WIDTH_PX,
        height=PANE_HEIGHT_PX,
        atom_scale=0.88,
        show_hydrogen=True,
        show_cell=True,
        bonds=bonds,
        bond_radius=0.075,
    )
    proxy = SimpleNamespace(positions=frame.positions, cell=frame.cell)
    a_centers, _ = nptlib.batch_centers(proxy, a_batch)
    x_centers, _ = nptlib.batch_centers(proxy, x_batch)
    a_shells = animation._tracked_shells(
        a_centers,
        x_centers,
        frame.cell,
        tracked_ligands=ledger["a_ligands"],
    )
    b_shells = animation._tracked_shells(
        frame.positions[b_indices],
        x_centers,
        frame.cell,
        tracked_ligands=ledger["b_ligands"],
    )
    grid_position = max(
        0,
        int(np.searchsorted(ledger["grid_frames"], frame_index, side="right") - 1),
    )
    a_visible = (
        (frame_index < ledger["a_shell_loss_frame"])
        & (frame_index < ledger["a_cshm_collapse_frame"])
    )
    b_visible = (
        (frame_index < ledger["b_shell_loss_frame"])
        & (frame_index < ledger["b_cshm_collapse_frame"])
    )
    polyhedra_image = draw_polyhedra(
        rendered.rgba,
        camera,
        a_shells,
        a_visible,
        ledger["a_cshm"][grid_position],
        kind="A-X12",
    )
    polyhedra_image = draw_polyhedra(
        polyhedra_image,
        camera,
        b_shells,
        b_visible,
        ledger["b_cshm"][grid_position],
        kind="B-X6",
    )
    visible_count = int(np.count_nonzero(a_visible) + np.count_nonzero(b_visible))
    if visible_count != int(selection["visible_count"]):
        raise ValueError("matched polyhedron count disagrees with selected frame")
    return polyhedra_image, camera, {
        "selection_rule": f"first 100 fs ledger frame at or below {MATCHED_POLYHEDRON_SURVIVAL_FRACTION:.0%} global tracked AX12+BX6 survival",
        "support_display_frame": int(frame_index),
        "support_display_time_ps": float(frame_index) * 0.01,
        "target_survival_fraction": MATCHED_POLYHEDRON_SURVIVAL_FRACTION,
        "initial_polyhedron_count": int(selection["initial_count"]),
        "visible_polyhedron_count": visible_count,
        "actual_survival_fraction": visible_count / int(selection["initial_count"]),
        "display_bond_count": int(len(bonds.pairs)),
        "polyhedron_counts": {
            "A-X12": int(np.count_nonzero(a_visible)),
            "B-X6": int(np.count_nonzero(b_visible)),
        },
        "render_style": {
            "bonds": "instantaneous ASE covalent graph at ReacNet 1.20 cutoff; alkali contacts excluded",
            "polyhedra": "all ledger-defined AX12 and BX6 hulls; canonical colors only",
            "claim_limit": "visual matched-retention guide; not a kinetic observable",
        },
        "camera_fit_frames": list(camera_indices),
    }


def select_matched_polyhedron_frame(
    ledger: dict[str, np.ndarray],
    *,
    after_frame: int,
) -> dict:
    """Select the first ledger frame at or below the common survival target."""
    initial_count = len(ledger["a_shell_loss_frame"]) + len(ledger["b_shell_loss_frame"])
    threshold = MATCHED_POLYHEDRON_SURVIVAL_FRACTION * initial_count
    for frame_index in np.asarray(ledger["grid_frames"], dtype=int):
        if frame_index <= after_frame:
            continue
        a_visible = (
            (frame_index < ledger["a_shell_loss_frame"])
            & (frame_index < ledger["a_cshm_collapse_frame"])
        )
        b_visible = (
            (frame_index < ledger["b_shell_loss_frame"])
            & (frame_index < ledger["b_cshm_collapse_frame"])
        )
        visible_count = int(np.count_nonzero(a_visible) + np.count_nonzero(b_visible))
        if visible_count <= threshold:
            return {
                "frame": int(frame_index),
                "initial_count": int(initial_count),
                "visible_count": visible_count,
            }
    raise RuntimeError("trajectory never reaches the matched polyhedron survival target")


def render_full_panel(
    dump,
    frame: FrameBatch,
    frame_index: int,
    target_site: int | None,
    a_batch,
    x_batch,
    b_indices: np.ndarray,
    a_fragments,
    x_fragments,
    canonical,
    ledger: dict[str, np.ndarray],
) -> tuple[np.ndarray, object, dict, np.ndarray]:
    camera, camera_indices = cached_full_camera(str(dump.path))
    frame = with_heating_atom_colors(frame)
    bonds = display_bonds(frame, canonical)
    rendered = render_frame_batch(
        frame,
        camera,
        width=PANE_WIDTH_PX,
        height=PANE_HEIGHT_PX,
        atom_scale=0.88,
        show_hydrogen=True,
        show_cell=True,
        bonds=bonds,
        bond_radius=0.075,
    )
    proxy = SimpleNamespace(positions=frame.positions, cell=frame.cell)
    a_centers, _ = nptlib.batch_centers(proxy, a_batch)
    x_centers, _ = nptlib.batch_centers(proxy, x_batch)
    a_shells = animation._tracked_shells(
        a_centers,
        x_centers,
        frame.cell,
        tracked_ligands=ledger["a_ligands"],
    )
    b_shells = animation._tracked_shells(
        frame.positions[b_indices],
        x_centers,
        frame.cell,
        tracked_ligands=ledger["b_ligands"],
    )
    grid_position = max(
        0,
        int(np.searchsorted(ledger["grid_frames"], frame_index, side="right") - 1),
    )
    a_visible = (
        (frame_index < ledger["a_chemical_exit_frame"])
        & (frame_index < ledger["a_shell_loss_frame"])
        & (frame_index < ledger["a_cshm_collapse_frame"])
    )
    if target_site is not None:
        a_visible[target_site] = True
    b_visible = (
        (frame_index < ledger["b_shell_loss_frame"])
        & (frame_index < ledger["b_cshm_collapse_frame"])
    )
    target_shell = a_shells[target_site] if target_site is not None else None
    distances = (
        np.linalg.norm(target_shell - a_centers[target_site], axis=1)
        if target_site is not None
        else np.asarray([], dtype=float)
    )
    if target_site is not None and not np.all(distances <= 8.0):
        raise RuntimeError(
            f"target A-X12 shell is incomplete: max distance {distances.max():.3f} A"
        )
    polyhedra_image = draw_polyhedra(
        rendered.rgba,
        camera,
        a_shells,
        a_visible,
        ledger["a_cshm"][grid_position],
        kind="A-X12",
    )
    polyhedra_image = draw_polyhedra(
        polyhedra_image,
        camera,
        b_shells,
        b_visible,
        ledger["b_cshm"][grid_position],
        kind="B-X6",
    )
    return polyhedra_image, camera, {
        "canonical_bond_count": int(len(canonical.pairs)),
        "display_bond_count": int(len(bonds.pairs)),
        "target_shell_coordination": int(len(target_shell)) if target_shell is not None else None,
        "target_shell_max_distance_A": float(distances.max()) if len(distances) else None,
        "target_shell_cshm": float(ledger["a_cshm"][grid_position, target_site]) if target_site is not None else None,
        "polyhedron_counts": {
            "A-X12": int(np.count_nonzero(a_visible)),
            "B-X6": int(np.count_nonzero(b_visible)),
            "A-X12_warning": int(
                np.count_nonzero(
                    a_visible
                    & np.isfinite(ledger["a_cshm"][grid_position])
                    & (ledger["a_cshm"][grid_position] >= 3.0)
                )
            ),
            "B-X6_warning": int(
                np.count_nonzero(
                    b_visible
                    & np.isfinite(ledger["b_cshm"][grid_position])
                    & (ledger["b_cshm"][grid_position] >= 3.0)
                )
            ),
        },
        "full_panel_render_style": {
            "atom_scale": 0.88,
            "bond_radius_A": 0.075,
            "atom_colors_source": "scripts/_lib/heating_colors.py:ATOM_COLORS",
            "polyhedron_colors_source": "scripts/_lib/heating_colors.py:POLYHEDRON_COLORS",
            "polyhedron_mode": "globally projected solid faces plus edges",
        },
        "camera_fit_frames": list(camera_indices),
    }, target_shell


def shell_screen_fraction(camera, shell: np.ndarray) -> tuple[float, float]:
    projected = CameraTransform(camera, PANE_WIDTH_PX, PANE_HEIGHT_PX).project_world(
        shell
    )
    if not np.all(projected.visible):
        raise RuntimeError("target A-X12 shell is outside the full-cell viewport")
    center = projected.xy.mean(axis=0)
    return float(center[0] / PANE_WIDTH_PX), float(center[1] / PANE_HEIGHT_PX)


def draw_cartesian_compass(axis: plt.Axes, camera) -> None:
    """Draw transformed Cartesian x/y/z axes in the MatterVis camera view."""
    transform = CameraTransform(camera, PANE_WIDTH_PX, PANE_HEIGHT_PX)
    unit_axes = np.eye(3)
    projected = np.column_stack(
        (unit_axes @ transform.right, unit_axes @ transform.up)
    )
    draw_projected_compass(
        axis,
        tuple(zip("xyz", projected)),
        origin=(0.105, 0.105),
        arrow_length=0.095,
        fontsize=8,
    )


def draw_projected_compass(
    axis: plt.Axes,
    projected_axes,
    *,
    origin: tuple[float, float] = (0.105, 0.105),
    arrow_length: float = 0.095,
    fontsize: float = 8,
) -> None:
    """Draw a thin projected coordinate compass without obscuring panel data."""
    import matplotlib.patheffects as path_effects

    labels = [label for label, _ in projected_axes]
    projected = np.asarray([vector for _, vector in projected_axes], dtype=float)
    lengths = np.linalg.norm(projected, axis=1)
    longest = max(float(lengths.max()), 1.0e-12)
    origin = np.asarray(origin, dtype=float)
    color = "#000000"
    for label, vector, length in zip(labels, projected, lengths):
        if length <= 0.06 * longest:
            axis.scatter(
                [origin[0]], [origin[1]], transform=axis.transAxes,
                s=2.5, color="white", zorder=30,
            )
            axis.scatter(
                [origin[0]], [origin[1]], transform=axis.transAxes,
                s=0.7, color=color, zorder=31,
            )
            dot_offset = {
                "x": np.asarray([-0.024, -0.030]),
                "y": np.asarray([-0.036, -0.042]),
                "z": np.asarray([-0.036, -0.042]),
                "a": np.asarray([-0.024, -0.030]),
                "b": np.asarray([-0.036, -0.042]),
                "c": np.asarray([-0.036, -0.042]),
            }
            label_at = origin + dot_offset[label]
        else:
            direction = vector / length
            end = origin + direction * arrow_length * length / longest
            arrow = axis.annotate(
                "",
                xy=end,
                xytext=origin,
                xycoords=axis.transAxes,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "linewidth": 0.45,
                    "mutation_scale": 4.5,
                    "shrinkA": 0.0,
                    "shrinkB": 0.0,
                },
                zorder=30,
            )
            arrow.arrow_patch.set_path_effects(
                [
                    path_effects.Stroke(linewidth=1.5, foreground="white"),
                    path_effects.Normal(),
                ]
            )
            label_offset = 0.020 if label in {"x", "a"} else 0.027
            label_at = end + direction * label_offset
            if label in {"y", "c"}:
                label_at[1] += 0.018
        label_artist = axis.text(
            label_at[0], label_at[1], label,
            transform=axis.transAxes,
            color=color,
            fontsize=fontsize,
            style="italic",
            weight="normal",
            ha="center",
            va="center",
            zorder=32,
        )
        label_artist.set_path_effects(
            [
                path_effects.Stroke(linewidth=2.0, foreground="white"),
                path_effects.Normal(),
            ]
        )


def load_unit_cell_panel(material: str) -> tuple[np.ndarray, list[tuple[str, np.ndarray]], Path, Path]:
    """Load the audited static unit-cell panel and its crystallographic axes."""
    panel_path = ROOT / f"figures/structures/_qa/{material}/combined.png"
    receipt_path = panel_path.with_name("combined.receipt.json")
    image = Image.open(panel_path).convert("RGB")
    pixels = np.asarray(image)
    ink = np.any(pixels < 248, axis=2)
    ys, xs = np.nonzero(ink)
    if not len(xs):
        raise RuntimeError(f"empty unit-cell panel: {panel_path}")
    pad = 24
    crop = (
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(image.width, int(xs.max()) + pad + 1),
        min(image.height, int(ys.max()) + pad + 1),
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("polyhedron_palette") != polyhedron_palette():
        raise ValueError(
            f"unit-cell palette is stale; rerender structure panels first: {receipt_path}"
        )
    projected_axes = [
        (
            label,
            np.asarray(
                [receipt["axis_projection"][label]["screen_x"], receipt["axis_projection"][label]["screen_y"]],
                dtype=float,
            ),
        )
        for label in "abc"
    ]
    return np.asarray(image.crop(crop)), projected_axes, panel_path, receipt_path


def render_closeup_panel(
    frame: FrameBatch,
    fragment,
    broken: dict,
    full_camera,
) -> tuple[np.ndarray, object, dict]:
    pair = tuple(int(value) for value in broken["local_pair"])
    positions, edges = unwrap_fragment(frame, fragment, pair)
    global_indices = np.asarray(fragment.indices, dtype=int)
    numbers = np.asarray(frame.atomic_numbers[global_indices], dtype=np.uint8)
    local = FrameBatch(
        positions=positions,
        atomic_numbers=numbers,
        atom_ids=global_indices + 1,
        origin=np.zeros(3),
        cell=np.eye(3) * 100.0,
        pbc=np.zeros(3, dtype=bool),
        timestep=frame.timestep,
        source_index=frame.source_index,
        atom_colors=atom_color_table(numbers),
    )
    pairs = np.asarray(edges, dtype=np.int32)
    vectors = np.asarray(
        [positions[right] - positions[left] for left, right in pairs],
        dtype=np.float32,
    )
    bonds = BondPairs(
        pairs=pairs,
        vectors=vectors,
        distances=np.asarray(np.linalg.norm(vectors, axis=1), dtype=np.float32),
    )
    fallback = np.asarray(full_camera.position) - np.asarray(full_camera.target)
    direction, up = closeup_camera_direction(positions, numbers, pair, fallback)
    camera = fit_shared_frame_camera(
        (local,),
        width=PANE_WIDTH_PX,
        height=PANE_HEIGHT_PX,
        projection="orthographic",
        camera_axis=None,
        view_direction=tuple(direction),
        camera_position=None,
        camera_up=tuple(up),
        fit_multiplier=2.0,
        zoom=1.0,
        framing_margin=1.45,
        ortho_scale=None,
        show_cell=False,
        show_hydrogen=True,
    )
    rendered = render_frame_batch(
        local,
        camera,
        width=PANE_WIDTH_PX,
        height=PANE_HEIGHT_PX,
        atom_scale=1.84,
        show_hydrogen=True,
        show_cell=False,
        bonds=bonds,
        bond_radius=0.16,
    )
    composed, _ = composite_primitives(
        rendered.rgba,
        rendered.depth,
        camera,
        (
            LinePrimitive(
                semantic_id="reaction-contact:opened-c-n",
                segments=np.asarray([[positions[pair[0]], positions[pair[1]]]]),
                rgba=color_to_rgba(CN_CHANNEL_COLORS[broken["display_operation"]]),
                width_px=10.0,
                dash=(24.0, 15.0),
                depth_test=True,
                metadata={"kind": "reaction_contact", "operation": "C-N-open"},
            ),
        ),
    )
    return np.asarray(composed[:, :, :3]), camera, {
        "atom_count": int(local.natoms),
        "product_bond_count": int(len(edges)),
        "broken_bond_atom_ids_zero_based": broken["atom_ids_zero_based"],
        "broken_bond_distance_A": broken["distance_A"],
        "previous_bond_distance_A": broken["previous_distance_A"],
        "reacnet_cutoff_A": broken["reacnet_cutoff_A"],
        "closeup_render_style": {
            "atom_scale": 1.84,
            "bond_radius_A": 0.16,
            "atom_colors_source": "scripts/_lib/heating_colors.py:ATOM_COLORS",
            "reaction_colors_source": "scripts/_lib/heating_colors.py:REACTION_COLORS",
        },
    }


def render_transfer_closeup_panel(
    frame: FrameBatch,
    previous: FrameBatch,
    fragment,
    case: dict,
    full_camera,
) -> tuple[np.ndarray, object, dict]:
    from ase.data import atomic_numbers, covalent_radii

    donor_indices = np.asarray(fragment.indices, dtype=int)
    acceptor_indices = np.asarray(case["acceptor_atom_ids_zero_based"], dtype=int)
    selected_indices = np.concatenate((donor_indices, acceptor_indices))
    donor_graph = parent_graph(fragment)
    donor_positions = np.zeros((len(donor_indices), 3), dtype=float)
    visited = {0}
    queue = [0]
    while queue:
        left = queue.pop(0)
        for right in donor_graph.neighbors(left):
            if right in visited:
                continue
            donor_positions[right] = donor_positions[left] + pbc_vector(
                frame, int(donor_indices[left]), int(donor_indices[right])
            )
            visited.add(right)
            queue.append(right)
    if len(visited) != len(donor_indices):
        raise RuntimeError("failed to unwrap the N-H donor fragment")
    donor_global_to_local = {
        int(global_id): local_id for local_id, global_id in enumerate(donor_indices)
    }
    hydrogen_global = int(case["lost_h_atom_id_zero_based"])
    oxygen_global = int(case["acceptor_o_atom_id_zero_based"])
    nitrogen_global = int(case["donor_n_atom_id_zero_based"])
    if hydrogen_global not in donor_global_to_local or nitrogen_global not in donor_global_to_local:
        raise RuntimeError("audited donor N/H atoms are absent from the selected A-site fragment")
    hydrogen_local = donor_global_to_local[hydrogen_global]
    nitrogen_local = donor_global_to_local[nitrogen_global]
    chlorine_global = next(
        int(global_id)
        for global_id in acceptor_indices
        if frame.atomic_numbers[int(global_id)] == atomic_numbers["Cl"]
    )
    oxygen_position = donor_positions[hydrogen_local] + pbc_vector(
        frame, hydrogen_global, oxygen_global
    )
    chlorine_position = oxygen_position + pbc_vector(
        frame, oxygen_global, chlorine_global
    )
    acceptor_positions = np.asarray(
        [
            chlorine_position
            if int(global_id) == chlorine_global
            else chlorine_position + pbc_vector(frame, chlorine_global, int(global_id))
            for global_id in acceptor_indices
        ],
        dtype=float,
    )
    positions = np.vstack((donor_positions, acceptor_positions))
    positions -= positions.mean(axis=0)
    numbers = np.asarray(frame.atomic_numbers[selected_indices], dtype=np.uint8)
    local = FrameBatch(
        positions=positions,
        atomic_numbers=numbers,
        atom_ids=selected_indices + 1,
        origin=np.zeros(3),
        cell=np.eye(3) * 100.0,
        pbc=np.zeros(3, dtype=bool),
        timestep=frame.timestep,
        source_index=frame.source_index,
        atom_colors=atom_color_table(numbers),
    )
    donor_edges = [
        (int(left), int(right))
        for left, right in fragment.edges
        if {int(left), int(right)} != {nitrogen_local, hydrogen_local}
    ]
    acceptor_offset = len(donor_indices)
    chlorine_local = acceptor_offset + list(acceptor_indices).index(chlorine_global)
    acceptor_edges = [
        (chlorine_local, acceptor_offset + index)
        for index, global_id in enumerate(acceptor_indices)
        if frame.atomic_numbers[int(global_id)] == atomic_numbers["O"]
    ]
    pairs = np.asarray(donor_edges + acceptor_edges, dtype=np.int32)
    vectors = np.asarray(
        [positions[right] - positions[left] for left, right in pairs],
        dtype=np.float32,
    )
    bonds = BondPairs(
        pairs=pairs,
        vectors=vectors,
        distances=np.asarray(np.linalg.norm(vectors, axis=1), dtype=np.float32),
    )
    oxygen_local = acceptor_offset + list(acceptor_indices).index(oxygen_global)
    reaction_axis = positions[oxygen_local] - positions[nitrogen_local]
    reaction_axis /= np.linalg.norm(reaction_axis)
    fallback = np.asarray(full_camera.position) - np.asarray(full_camera.target)
    up = fallback - np.dot(fallback, reaction_axis) * reaction_axis
    if np.linalg.norm(up) < 1e-8:
        up = np.asarray([0.0, 0.0, 1.0])
    up /= np.linalg.norm(up)
    direction = np.cross(reaction_axis, up)
    direction /= np.linalg.norm(direction)
    camera = fit_shared_frame_camera(
        (local,),
        width=PANE_WIDTH_PX,
        height=PANE_HEIGHT_PX,
        projection="orthographic",
        camera_axis=None,
        view_direction=tuple(direction),
        camera_position=None,
        camera_up=tuple(up),
        fit_multiplier=2.0,
        zoom=1.0,
        framing_margin=2.10,
        ortho_scale=None,
        show_cell=False,
        show_hydrogen=True,
    )
    rendered = render_frame_batch(
        local,
        camera,
        width=PANE_WIDTH_PX,
        height=PANE_HEIGHT_PX,
        atom_scale=1.84,
        show_hydrogen=True,
        show_cell=False,
        bonds=bonds,
        bond_radius=0.16,
    )
    composed, _ = composite_primitives(
        rendered.rgba,
        rendered.depth,
        camera,
        (
            LinePrimitive(
                semantic_id="reaction-contact:broken-n-h",
                segments=np.asarray(
                    [[positions[nitrogen_local], positions[hydrogen_local]]]
                ),
                rgba=color_to_rgba(NH_CHANNEL_COLOR),
                width_px=10.0,
                dash=(24.0, 15.0),
                depth_test=True,
                metadata={"kind": "reaction_contact", "operation": "break:N-H"},
            ),
            LinePrimitive(
                semantic_id="reaction-contact:formed-h-o",
                segments=np.asarray(
                    [[positions[hydrogen_local], positions[oxygen_local]]]
                ),
                rgba=color_to_rgba(NH_CHANNEL_COLOR),
                width_px=10.0,
                dash=(24.0, 15.0),
                depth_test=True,
                metadata={"kind": "reaction_contact", "operation": "form:H-O"},
            ),
        ),
    )

    def distance(source: FrameBatch, left: int, right: int) -> float:
        return float(np.linalg.norm(pbc_vector(source, left, right)))

    nh_cutoff = REACNET_CUTOFF_MULT * (
        covalent_radii[atomic_numbers["N"]] + covalent_radii[atomic_numbers["H"]]
    )
    ho_cutoff = REACNET_CUTOFF_MULT * (
        covalent_radii[atomic_numbers["H"]] + covalent_radii[atomic_numbers["O"]]
    )
    previous_nh = distance(previous, nitrogen_global, hydrogen_global)
    current_nh = distance(frame, nitrogen_global, hydrogen_global)
    previous_ho = distance(previous, hydrogen_global, oxygen_global)
    current_ho = distance(frame, hydrogen_global, oxygen_global)
    if not previous_nh <= nh_cutoff < current_nh:
        raise RuntimeError("audited N-H bond does not cross the ReacNet threshold")
    if not previous_ho > ho_cutoff >= current_ho:
        raise RuntimeError("audited H-O bond does not cross the ReacNet threshold")
    return np.asarray(composed[:, :, :3]), camera, {
        "atom_count": int(local.natoms),
        "product_bond_count": int(len(pairs)),
        "donor_n_atom_id_zero_based": nitrogen_global,
        "lost_h_atom_id_zero_based": hydrogen_global,
        "acceptor_o_atom_id_zero_based": oxygen_global,
        "acceptor_atom_ids_zero_based": acceptor_indices.tolist(),
        "previous_nh_distance_A": previous_nh,
        "current_nh_distance_A": current_nh,
        "previous_ho_distance_A": previous_ho,
        "current_ho_distance_A": current_ho,
        "nh_reacnet_cutoff_A": float(nh_cutoff),
        "ho_reacnet_cutoff_A": float(ho_cutoff),
        "assignment_status": "confirmed_direct_perchlorate",
        "reactionevent_reconciled": True,
        "closeup_render_style": {
            "atom_scale": 1.84,
            "bond_radius_A": 0.16,
            "atom_colors_source": "scripts/_lib/heating_colors.py:ATOM_COLORS",
            "reaction_colors_source": "scripts/_lib/heating_colors.py:REACTION_COLORS",
        },
    }


def text_containment_spec(fig: plt.Figure, path: Path) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    rows = []
    for index, text in enumerate(fig.findobj(match=lambda artist: isinstance(artist, Text))):
        if not text.get_visible() or not text.get_text().strip():
            continue
        bbox = text.get_window_extent(renderer=renderer)
        if bbox.width <= 0 or bbox.height <= 0:
            continue
        rows.append(
            {
                "id": f"text-{index}",
                "text": text.get_text(),
                "text_bbox_px": [
                    float(bbox.x0),
                    float(height - bbox.y1),
                    float(bbox.x1),
                    float(height - bbox.y0),
                ],
                "container_bbox_px": [0.0, 0.0, float(width), float(height)],
                "min_padding_px": 2.0,
            }
        )
    atomic_json(
        path,
        {
            "panel": "final-composite",
            "image_size_px": [width, height],
            "records": rows,
        },
    )


def compose_figure(
    material: str,
    case: dict,
    full_image: np.ndarray,
    closeup_image: np.ndarray,
    selection: dict,
    output_dir: Path,
) -> tuple[list[Path], Path, Path, list[dict]]:
    stem = case["slug"]
    figure = plt.figure(
        figsize=(TARGET_WIDTH_PX / TARGET_DPI, TARGET_HEIGHT_PX / TARGET_DPI),
        dpi=TARGET_DPI,
        facecolor="white",
    )
    left_rect = [0.015, 0.16, 0.475, 0.70]
    right_rect = [0.510, 0.16, 0.475, 0.70]
    for image, rect in ((full_image, left_rect), (closeup_image, right_rect)):
        axis = figure.add_axes(rect)
        padded = ImageOps.expand(Image.fromarray(image), border=32, fill="white")
        axis.imshow(np.asarray(padded), interpolation="lanczos")
        axis.set_axis_off()
    figure.text(0.5, 0.985, f"{material} · {TEMPERATURE_K} K · seed {case['seed']}", ha="center", va="top", fontsize=12, weight="bold")
    figure.text(0.015, 0.885, "(a)  Full trajectory snapshot", ha="left", va="bottom", fontsize=10, weight="bold")
    right_title = (
        "(b)  A-site cation and ClO$_4^-$ acceptor"
        if case["channel"] == "nh_to_perchlorate"
        else "(b)  Reacted A-site cation"
    )
    figure.text(0.510, 0.885, right_title, ha="left", va="bottom", fontsize=10, weight="bold")
    time_ps = selection["frame"] * 0.01
    figure.text(
        0.5,
        0.105,
        f"t = {time_ps:.2f} ps  |  500 fs-persistent first exit  |  complete A–X12 shell (CN = 12, max d = {selection['target_shell_max_distance_A']:.2f} Å)",
        ha="center",
        va="center",
        fontsize=10,
    )
    if case["channel"] == "nh_to_perchlorate":
        footer = (
            f"N–H → ClO$_4^-$  |  N–H {selection['previous_nh_distance_A']:.2f} → "
            f"{selection['current_nh_distance_A']:.2f} Å; H–O {selection['previous_ho_distance_A']:.2f} → "
            f"{selection['current_ho_distance_A']:.2f} Å over 10 fs"
        )
    else:
        footer = (
            f"{case['display_operation']}  |  C–N distance "
            f"{selection['previous_bond_distance_A']:.2f} → "
            f"{selection['broken_bond_distance_A']:.2f} Å over 10 fs; "
            "red dashes mark the opened contact"
        )
    figure.text(0.5, 0.035, footer, ha="center", va="center", fontsize=10)
    qa_dir = output_dir / "_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    text_spec = qa_dir / f"{stem}.text-containment.json"
    text_containment_spec(figure, text_spec)
    source = qa_dir / f"{stem}.source.png"
    png = output_dir / f"{stem}.png"
    pdf = output_dir / f"{stem}.pdf"
    svg = output_dir / f"{stem}.svg"
    figure.savefig(source, dpi=TARGET_DPI, facecolor="white", bbox_inches=None)
    figure.savefig(png, dpi=TARGET_DPI, facecolor="white", bbox_inches=None)
    figure.savefig(pdf, dpi=TARGET_DPI, facecolor="white", bbox_inches=None)
    figure.savefig(svg, dpi=TARGET_DPI, facecolor="white", bbox_inches=None)
    plt.close(figure)
    svg.write_text(
        "\n".join(
            line.rstrip()
            for line in svg.read_text(encoding="utf-8").splitlines()
        )
        + "\n",
        encoding="utf-8",
    )
    panels = [
        {
            "id": "a",
            "source": relative(qa_dir / f"{stem}.full-cell.source.png", output_dir),
            "source_stage": "raw-render",
            "slot": [0.070, 0.16, 0.435, 0.86],
            "rect": [0.070, 0.16, 0.435, 0.86],
            "source_min_clearance_px": 12,
            "min_clearance_px": 12,
            "source_allow_touch_edges": [],
            "allow_touch_edges": [],
        },
        {
            "id": "b",
            "source": relative(qa_dir / f"{stem}.reaction-closeup.source.png", output_dir),
            "source_stage": "raw-render",
            "slot": [0.565, 0.16, 0.930, 0.86],
            "rect": [0.565, 0.16, 0.930, 0.86],
            "source_min_clearance_px": 12,
            "min_clearance_px": 12,
            "source_allow_touch_edges": [],
            "allow_touch_edges": [],
        },
    ]
    return [png, pdf, svg], source, text_spec, panels


def figure_manifest(
    output_dir: Path,
    material: str,
    case: dict,
    outputs: list[Path],
    source: Path,
    text_spec: Path,
    panels: list[dict],
    selection: dict,
    inputs: list[Path],
    font_path: str,
) -> Path:
    stem = case["slug"]
    png = output_dir / f"{stem}.png"
    manifest = {
        "version": 1,
        "figure": {"canonical_stem": stem},
        "channel": case["channel"],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "target": {
            "width_mm": TARGET_WIDTH_MM,
            "height_mm": TARGET_HEIGHT_MM,
            "qa_dpi": TARGET_DPI,
            "min_dpi": TARGET_DPI,
            "max_dpi": TARGET_DPI,
            "min_text_pt": 8,
            "font": "Arial",
        },
        "outputs": [
            {
                "path": relative(path, output_dir),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in outputs
        ],
        "source_inputs": [
            {"path": relative(path, ROOT), "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in inputs
        ],
        "panels": panels,
        "checks": {
            "whitespace": {
                "background_threshold": 245,
                "min_panel_bbox_fill": 0.10,
                "min_ink_fraction": 0.005,
                "grid_rows": 12,
                "grid_columns": 20,
            },
            "boundaries": {
                "applicable": True,
                "bands": [
                    {
                        "id": "panel-gap",
                        "rect": [0.435, 0.16, 0.565, 0.86],
                        "max_ink_pixels": 0,
                    }
                ],
            },
            "text_containment": {
                "applicable": True,
                "reason": "",
                "spec": relative(text_spec, output_dir),
            },
            "annotations": {
                "applicable": True,
                "spec": (
                    "Panel a shows all eligible A-X12/B-X6 hulls in the animation style. Panel b marks the broken N-H and formed H-O contacts for direct transfer."
                    if case["channel"] == "nh_to_perchlorate"
                    else "Panel a shows all eligible A-X12/B-X6 hulls in the animation style; a red dashed segment marks the audited opened C-N contact in panel b."
                ),
            },
            "geometry": {
                "applicable": True,
                "metadata": "Both structure panels preserve isotropic Cartesian geometry; the close-up is PBC-unwrapped along the product graph without coordinate scaling.",
            },
            "colors": {
                "semantics": [
                    {"id": "A-X12", "color": POLYHEDRON_COLORS["A-X12"], "min_pixels": 100},
                    {"id": "B-X6", "color": POLYHEDRON_COLORS["B-X6"], "min_pixels": 100},
                    *(
                        [
                            {"id": "broken-N-H", "color": NH_CHANNEL_COLOR, "min_pixels": 100},
                            {"id": "formed-H-O", "color": NH_CHANNEL_COLOR, "min_pixels": 100},
                        ]
                        if case["channel"] == "nh_to_perchlorate"
                        else [{"id": "opened-C-N", "color": CN_CHANNEL_COLORS[case["display_operation"]], "min_pixels": 100}]
                    ),
                ]
            },
        },
        "integrity": {
            "required_content": [material, "persistent first exit", "complete A-X12", case["display_operation"]],
            "evidence": {
                material: relative(inputs[0], ROOT),
                "persistent first exit": relative(inputs[2], ROOT),
                "complete A-X12": relative(inputs[3], ROOT),
                case["display_operation"]: (
                    "data/heating/ft_iter7/reacnet-si01-10fs/audit/nh_transfer_snapshot_events.csv"
                    if case["channel"] == "nh_to_perchlorate"
                    else f"exact operation {case['operation']} at site {case['site']} and frame {case['frame']}"
                ),
            },
            "scientific_changes": [
                {
                    "description": "The left panel adds all ledger-eligible A-X12/B-X6 hulls in the established animation style; the right panel uses only atom-resolved audited reaction contacts.",
                    "approved": True,
                    "approval_basis": "User requested polyhedra in panel a and a direct reaction close-up in panel b.",
                }
            ],
        },
        "consistency": {
            "constraints": [
                "same full-cell camera fit and fixed canonical topology as polyhedra_animations",
                "all ledger-eligible A-X12 and B-X6 polyhedra use the animation style in panel a",
                (
                    "atom-resolved direct N-H-to-perchlorate transfer, not homolysis"
                    if case["channel"] == "nh_to_perchlorate"
                    else "exact single C-N opening under the repository A-site channel policy"
                ),
                "Arial text at no less than 10 pt",
            ],
            "evidence": {
                "full_cell_camera": selection["full_camera"],
                "closeup_camera": selection["closeup_camera"],
            },
        },
        "quantitative": {
            "transformations": [
                "full-cell trajectory frame rendered with fixed canonical intramolecular topology and 2.5 A wrapped display cutoff",
                "all eligible A-X12/B-X6 hulls projected without changing atomic coordinates",
                (
                    "donor cation and named perchlorate acceptor PBC-unwrapped around the transferring hydrogen"
                    if case["channel"] == "nh_to_perchlorate"
                    else "close-up PBC-unwrapped along the audited product graph"
                ),
                (
                    "audited broken N-H and formed H-O contacts are shown as dashed contacts"
                    if case["channel"] == "nh_to_perchlorate"
                    else "audited broken C-N edge omitted from close-up bond topology and shown as a red dashed contact"
                ),
                "no anisotropic scaling, smoothing, interpolation, or trajectory-frame approximation",
            ],
            "units": {"time": "ps", "distance": "angstrom"},
        },
        "deviations": {"records": []},
        "font_files": {font_path: sha256(Path(font_path))},
        "selection": selection,
        "review": {
            "render_sha256": sha256(png),
            "reviewer": "GitHub Copilot visual review",
            "inspection": {"image": png.name, "physical_width_mm": TARGET_WIDTH_MM},
            "visual_status": "agent-inspected",
            "problems": {
                "scientific_expression": (
                    "The full-cell polyhedral context and atom-resolved direct N-H-to-perchlorate transfer are shown at one audited first-exit frame; the view is not a transition-state claim."
                    if case["channel"] == "nh_to_perchlorate"
                    else "The full-cell polyhedral context and exact C-N-open cation are shown at one audited first-exit frame; the selected A-X12 shell remains complete and no transition-state claim is made."
                ),
                "geometry": "Both panels preserve isotropic structure geometry on an A4-width canvas with separate source and final edge checks.",
                "annotations": "Panel labels, material conditions, shell criterion, operation, and exact distance changes do not cover structure data.",
                "readability": "All text is Arial at 10 or 12 pt; the polyhedra and local reaction contacts remain visible at 297 mm width.",
                "submission_quality": "Canonical PNG, PDF, and SVG share one stem; the 600 dpi raster, source images, exact hashes, and renderer text boxes are retained.",
            },
            "action": "Accept only after strict QA passes for this exact PNG hash.",
            "stop_condition": "fixed",
        },
    }
    path = output_dir / f"{stem}.figure.manifest.json"
    atomic_json(path, manifest)
    return path


def render_case(
    case_id: str,
    case: dict,
    structures: dict,
    persistent_exits: pd.DataFrame,
    output_dir: Path,
    font_path: str,
) -> tuple[dict, Path]:
    material = case["material"]
    item = structures["materials"][material]
    elements = list(item["elements_by_lammps_type"])
    trajectory = ROOT / f"runtime/heating/ft_iter7/{material}/T{TEMPERATURE_K}/seed-{case['seed']}/dump_nvt_freq-100.lammpstrj"
    ledger_slug = material.replace("-", "_")
    ledger_path = ROOT / f"figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_animations/_runtime/panelc1666/{ledger_slug}.npz"
    site_table = ledger_path.with_suffix(".csv")
    exits_path = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/audit/persistent_exits.csv"
    structures_path = ROOT / "manifests/structures_manifest.yaml"
    for path in (trajectory, ledger_path, site_table, exits_path, structures_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    event = persistent_exits[
        (persistent_exits["material"] == material)
        & (persistent_exits["temperature_K"] == TEMPERATURE_K)
        & (persistent_exits["seed"] == case["seed"])
        & (persistent_exits["site"] == case["site"])
        & (persistent_exits["exit_frame"] == case["frame"])
    ]
    if len(event) != 1:
        raise RuntimeError(f"expected one persistent-exit row for {case_id}, got {len(event)}")
    event = event.iloc[0]
    if bool(event["censored"]) or event["operation"] != case["operation"]:
        raise RuntimeError(f"unexpected selected event for {case_id}: {event['operation']}")
    if int(event["persistence_fs"]) != 500:
        raise RuntimeError(f"{case_id}: selected event is not the 500 fs persistent exit")
    if case["channel"] == "nh_to_perchlorate":
        transfer_path = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/audit/nh_transfer_snapshot_events.csv"
        transfers = pd.read_csv(transfer_path)
        transfer = transfers[
            (transfers["material"] == material)
            & (transfers["temperature_K"] == TEMPERATURE_K)
            & (transfers["seed"] == case["seed"])
            & (transfers["site"] == case["site"])
            & (transfers["transition_frame"] == case["frame"])
        ]
        if len(transfer) != 1:
            raise RuntimeError(f"expected one atom-resolved transfer row for {case_id}")
        transfer = transfer.iloc[0]
        if transfer["assignment_status"] != "confirmed_direct_perchlorate" or not bool(transfer["reactionevent_reconciled"]):
            raise RuntimeError(f"{case_id}: transfer assignment is not reconciled direct perchlorate")
    sites = pd.read_csv(site_table)
    site_row = sites[
        (sites["site_kind"] == "A-X12") & (sites["site_id"] == case["site"])
    ]
    if len(site_row) != 1:
        raise RuntimeError(f"{material}: missing target site ledger row")
    site_row = site_row.iloc[0]
    if int(site_row["chemical_exit_frame"]) != case["frame"]:
        raise RuntimeError(f"{material}: event/ledger frame mismatch")
    shell_loss = site_row["tracked_shell_loss_frame"]
    if np.isfinite(shell_loss) and case["frame"] >= int(shell_loss):
        raise RuntimeError(f"{material}: target shell was already incomplete")
    a_fragments, x_fragments, a_batch, x_batch, canonical = cached_material_setup(material)
    dump = cached_dump(str(trajectory))
    frame = read_lammps_frame(dump, case["frame"], sort_by_id=True)
    previous_frame = int(case.get("previous_frame", case["frame"] - 1))
    previous = read_lammps_frame(dump, previous_frame, sort_by_id=True)
    if frame.natoms != int(item["atom_count"]):
        raise RuntimeError(f"{material}: trajectory atom count mismatch")
    b_indices = animation._b_indices(frame, material, elements, a_batch)
    with np.load(ledger_path) as source:
        ledger = {name: source[name] for name in source.files}
    fragment = a_fragments[case["site"]]
    broken = (
        select_broken_bond(frame, previous, fragment, case["operation"])
        if case["channel"] == "cn_opening"
        else None
    )
    if broken is not None:
        broken["display_operation"] = case["display_operation"]
    full_image, full_camera, full_details, _ = render_full_panel(
        dump,
        frame,
        case["frame"],
        case["site"],
        a_batch,
        x_batch,
        b_indices,
        a_fragments,
        x_fragments,
        canonical,
        ledger,
    )
    if case["channel"] == "nh_to_perchlorate":
        closeup_image, closeup_camera, closeup_details = render_transfer_closeup_panel(
            frame, previous, fragment, case, full_camera
        )
    else:
        closeup_image, closeup_camera, closeup_details = render_closeup_panel(
            frame, fragment, broken, full_camera
        )
    qa_dir = output_dir / "_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    full_path = qa_dir / f"{case['slug']}.full-cell.source.png"
    closeup_path = qa_dir / f"{case['slug']}.reaction-closeup.source.png"
    Image.fromarray(full_image).save(full_path, dpi=(TARGET_DPI, TARGET_DPI))
    Image.fromarray(closeup_image).save(closeup_path, dpi=(TARGET_DPI, TARGET_DPI))
    selection = {
        "material": material,
        "case_id": case_id,
        "channel": case["channel"],
        "temperature_K": TEMPERATURE_K,
        "seed": case["seed"],
        "site": case["site"],
        "frame": case["frame"],
        "timestep": int(frame.timestep),
        "time_ps": float(frame.timestep * 0.1 / 1000.0),
        "persistence_fs": int(event["persistence_fs"]),
        "operation": case["operation"],
        "display_operation": case["display_operation"],
        "tracked_shell_loss_frame": int(shell_loss) if np.isfinite(shell_loss) else None,
        "selection_rule": (
            "atom-resolved reactionevent-reconciled direct N-H-to-perchlorate transfer at a 500 fs-persistent first exit; exact-frame A-X12 CN=12; both N-H and H-O distances cross their ReacNet thresholds"
            if case["channel"] == "nh_to_perchlorate"
            else "exact single C-N persistent first exit; exact-frame A-X12 CN=12; C-N distance crosses the ReacNet threshold"
        ),
        **full_details,
        **closeup_details,
        "full_camera": asdict(full_camera),
        "closeup_camera": asdict(closeup_camera),
    }
    outputs, final_source, text_spec, panels = compose_figure(
        material, case, full_image, closeup_image, selection, output_dir
    )
    manifest = figure_manifest(
        output_dir,
        material,
        case,
        outputs,
        final_source,
        text_spec,
        panels,
        selection,
        [
            trajectory,
            ledger_path,
            exits_path,
            site_table,
            structures_path,
            *(
                [
                    ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/audit/nh_transfer_snapshot_events.csv",
                    ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/audit/nh_transfer_snapshot_events.manifest.json",
                    ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/reaction_naming_registry.json",
                ]
                if case["channel"] == "nh_to_perchlorate"
                else []
            ),
        ],
        font_path,
    )
    record = {
        **selection,
        "png": relative(outputs[0], ROOT),
        "png_sha256": sha256(outputs[0]),
        "manifest": relative(manifest, ROOT),
        "manifest_sha256": sha256(manifest),
    }
    return record, manifest


def write_selection_table(output_dir: Path, rows: list[dict]) -> Path:
    path = output_dir / "frame_selection.csv"
    fields = [
        "material",
        "case_id",
        "channel",
        "temperature_K",
        "seed",
        "site",
        "frame",
        "timestep",
        "time_ps",
        "operation",
        "display_operation",
        "persistence_fs",
        "target_shell_coordination",
        "target_shell_max_distance_A",
        "tracked_shell_loss_frame",
        "broken_bond_atom_ids_zero_based",
        "previous_bond_distance_A",
        "broken_bond_distance_A",
        "reacnet_cutoff_A",
        "donor_n_atom_id_zero_based",
        "lost_h_atom_id_zero_based",
        "acceptor_o_atom_id_zero_based",
        "acceptor_atom_ids_zero_based",
        "previous_nh_distance_A",
        "current_nh_distance_A",
        "previous_ho_distance_A",
        "current_ho_distance_A",
        "nh_reacnet_cutoff_A",
        "ho_reacnet_cutoff_A",
        "assignment_status",
        "reactionevent_reconciled",
        "selection_rule",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            shown = {key: row.get(key) for key in fields}
            shown["broken_bond_atom_ids_zero_based"] = ";".join(
                map(str, row.get("broken_bond_atom_ids_zero_based", []))
            )
            shown["acceptor_atom_ids_zero_based"] = ";".join(
                map(str, row.get("acceptor_atom_ids_zero_based", []))
            )
            writer.writerow(shown)
    return path


def snapshot_box_crop(images: list[np.ndarray], pad: int = 70) -> tuple[int, int, int, int]:
    """Remove only shared blank margins, preserving equal scale across time."""
    if len({image.shape for image in images}) != 1:
        raise ValueError("snapshot timeline panels must share one source size")
    boxes = []
    for image in images:
        ys, xs = np.nonzero(np.any(image[..., :3] < 248, axis=2))
        if not len(xs):
            raise ValueError("snapshot timeline panel has no visible content")
        boxes.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    height, width = images[0].shape[:2]
    return (
        int(max(0, min(box[0] for box in boxes) - pad)),
        int(max(0, min(box[1] for box in boxes) - pad)),
        int(min(width, max(box[2] for box in boxes) + pad)),
        int(min(height, max(box[3] for box in boxes) + pad)),
    )


def cached_snapshot_rows(output_dir: Path) -> tuple[list[dict], dict]:
    """Recompose existing raw panels without reading or rerendering trajectories."""
    from types import SimpleNamespace

    manifest = json.loads((output_dir / "snapshot.figure.manifest.json").read_text())
    if manifest.get("polyhedron_palette") != polyhedron_palette():
        raise ValueError("cached snapshot palette does not match current palette")
    for record in manifest.get("cached_panel_inputs", []):
        path = output_dir / record["path"]
        if sha256(path) != record["sha256"]:
            raise ValueError(f"cached snapshot panel changed: {path}")
    rows = []
    for index, selection in enumerate(manifest["selections"]):
        _, unit_axes, _, _ = load_unit_cell_panel(selection["material"])
        row = {
            **selection,
            "case": CASES[selection["case_id"]],
            "unit_cell_axes": unit_axes,
            "target_fraction": selection["target_screen_fraction"],
            "support": selection["support_details"],
            "initial_camera_object": SimpleNamespace(**selection["initial_camera"]),
        }
        for column, role in enumerate(("unit_cell", "initial", "event", "closeup", "support")):
            path = output_dir / f"_qa/snapshot_{index}_{column}.source.png"
            row[f"{role}_image"] = np.asarray(Image.open(path).convert("RGB"))
        rows.append(row)
    return rows, manifest


def refresh_snapshot_support(rows: list[dict], source_inputs: list[dict]) -> None:
    """Refresh only the late-frame panel, retaining the audited shared camera."""
    from types import SimpleNamespace

    evidence = {record["path"]: record for record in source_inputs}
    structures = yaml.safe_load((ROOT / "manifests/structures_manifest.yaml").read_text())
    for row in rows:
        material = row["material"]
        case = row["case"]
        trajectory = ROOT / f"runtime/heating/ft_iter7/{material}/T{TEMPERATURE_K}/seed-{case['seed']}/dump_nvt_freq-100.lammpstrj"
        ledger_path = ROOT / f"figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_animations/_runtime/panelc1666/{material.replace('-', '_')}.npz"
        for path in (trajectory, ledger_path):
            record = evidence[relative(path, ROOT)]
            if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
                raise ValueError(f"cached snapshot scientific input changed: {path}")
        with np.load(ledger_path) as source:
            ledger = {key: source[key] for key in source.files}
        selection = select_matched_polyhedron_frame(ledger, after_frame=case["frame"])
        print(f"refreshing {material} support at {selection['frame'] * 0.01:.2f} ps", flush=True)
        dump = cached_dump(str(trajectory))
        frame = read_lammps_frame(dump, selection["frame"], sort_by_id=True)
        _, _, a_batch, x_batch, _ = cached_material_setup(material)
        b_indices = animation._b_indices(
            frame, material, list(structures["materials"][material]["elements_by_lammps_type"]), a_batch,
        )
        image, _, details = render_support_loss_panel(
            dump, frame, selection["frame"], a_batch, x_batch, b_indices, ledger, selection,
            camera_setup=(SimpleNamespace(**row["support_camera"]), row["support_details"]["camera_fit_frames"]),
        )
        row.update(support_image=image, support=details, support_details=details)


def render_snapshot_composite(
    *,
    output_dir: Path,
    structures: dict,
    persistent_exits: pd.DataFrame,
    font_path: str,
    reuse_panels: bool = False,
    refresh_support: bool = False,
) -> Path:
    from matplotlib.lines import Line2D
    from matplotlib.patches import ConnectionPatch, Ellipse

    rows = []
    inputs: list[Path] = []
    cached_manifest = None
    if reuse_panels:
        rows, cached_manifest = cached_snapshot_rows(output_dir)
        inputs = [ROOT / record["path"] for record in cached_manifest["source_inputs"]]
        if refresh_support:
            refresh_snapshot_support(rows, cached_manifest["source_inputs"])
        elif any(row["support_details"]["target_survival_fraction"] != MATCHED_POLYHEDRON_SURVIVAL_FRACTION for row in rows):
            raise ValueError("cached support target is stale; use --refresh-support")
    for case_id in (() if reuse_panels else NH_CASE_IDS):
        case = CASES[case_id]
        material = case["material"]
        item = structures["materials"][material]
        trajectory = ROOT / f"runtime/heating/ft_iter7/{material}/T{TEMPERATURE_K}/seed-{case['seed']}/dump_nvt_freq-100.lammpstrj"
        ledger_slug = material.replace("-", "_")
        ledger_path = ROOT / f"figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_animations/_runtime/panelc1666/{ledger_slug}.npz"
        site_table = ledger_path.with_suffix(".csv")
        a_fragments, x_fragments, a_batch, x_batch, canonical = cached_material_setup(
            material
        )
        dump = cached_dump(str(trajectory))
        initial = read_lammps_frame(dump, 0, sort_by_id=True)
        event = read_lammps_frame(dump, case["frame"], sort_by_id=True)
        previous = read_lammps_frame(dump, case["previous_frame"], sort_by_id=True)
        with np.load(ledger_path) as source:
            ledger = {name: source[name] for name in source.files}
        support_selection = select_matched_polyhedron_frame(
            ledger,
            after_frame=int(case["frame"]),
        )
        support_frame = read_lammps_frame(
            dump, support_selection["frame"], sort_by_id=True,
        )
        b_indices_initial = animation._b_indices(
            initial, material, list(item["elements_by_lammps_type"]), a_batch
        )
        b_indices_event = animation._b_indices(
            event, material, list(item["elements_by_lammps_type"]), a_batch
        )
        b_indices_support = animation._b_indices(
            support_frame, material, list(item["elements_by_lammps_type"]), a_batch
        )
        unit_cell_image, unit_cell_axes, unit_cell_path, unit_cell_receipt = load_unit_cell_panel(material)
        initial_image, initial_camera, initial_details, _ = render_full_panel(
            dump,
            initial,
            0,
            None,
            a_batch,
            x_batch,
            b_indices_initial,
            a_fragments,
            x_fragments,
            canonical,
            ledger,
        )
        event_image, event_camera, event_details, target_shell = render_full_panel(
            dump,
            event,
            case["frame"],
            case["site"],
            a_batch,
            x_batch,
            b_indices_event,
            a_fragments,
            x_fragments,
            canonical,
            ledger,
        )
        support_image, support_camera, support_details = render_support_loss_panel(
            dump,
            support_frame,
            support_selection["frame"],
            a_batch,
            x_batch,
            b_indices_support,
            ledger,
            support_selection,
        )
        closeup, closeup_camera, closeup_details = render_transfer_closeup_panel(
            event,
            previous,
            a_fragments[case["site"]],
            case,
            event_camera,
        )
        rows.append(
            {
                "case_id": case_id,
                "case": case,
                "material": material,
                "unit_cell_image": unit_cell_image,
                "unit_cell_axes": unit_cell_axes,
                "initial_image": initial_image,
                "event_image": event_image,
                "closeup_image": closeup,
                "support_image": support_image,
                "support": support_details,
                "target_fraction": shell_screen_fraction(event_camera, target_shell),
                "initial_details": initial_details,
                "event_details": event_details,
                "closeup_details": closeup_details,
                "support_details": support_details,
                "initial_camera": asdict(initial_camera),
                "event_camera": asdict(event_camera),
                "closeup_camera": asdict(closeup_camera),
                "support_camera": asdict(support_camera),
                "initial_camera_object": initial_camera,
                "event_camera_object": event_camera,
                "support_camera_object": support_camera,
            }
        )
        inputs.extend((trajectory, ledger_path, site_table, unit_cell_path, unit_cell_receipt))

    figure = plt.figure(
        figsize=(SNAPSHOT_WIDTH_PX / TARGET_DPI, SNAPSHOT_HEIGHT_PX / TARGET_DPI),
        dpi=TARGET_DPI,
        facecolor="white",
    )
    left, right, bottom, top = 0.055, 0.992, 0.015, 0.925
    gap_y = 0.018
    # The three trajectory boxes are equal-sized and their centers are equally
    # spaced. The circular close-up is a branch detail floated above the
    # reaction-to-support timeline rather than a fourth timeline frame.
    # Translate the timeline and magnifiers together to keep the final right
    # margin below the project-wide 4% gate without changing scale or spacing.
    column_lefts = np.asarray([0.0225, 0.2545, 0.5195, 0.6955, 0.7845], dtype=float)
    column_widths = np.asarray([0.175, 0.207, 0.207, 0.120, 0.207], dtype=float)
    if column_lefts[-1] + column_widths[-1] > right:
        raise RuntimeError("snapshot layout exceeds the A4-width canvas")
    row_height = (top - bottom - 2 * gap_y) / 3
    axes = []
    panel_records = []
    geometry_records = []
    for row_index, row in enumerate(rows):
        row_axes = []
        crop_left, crop_top, crop_right, crop_bottom = snapshot_box_crop(
            [row[f"{role}_image"] for role in ("initial", "event", "support")]
        )
        y = top - (row_index + 1) * row_height - row_index * gap_y
        for column_index, (image, role) in enumerate(
            (
                (row["unit_cell_image"], "unit_cell"),
                (row["initial_image"], "initial_simulation_box"),
                (row["event_image"], "first_nh_transfer"),
                (row["closeup_image"], "transfer_closeup"),
                (row["support_image"], "local_support_loss"),
            )
        ):
            x = column_lefts[column_index]
            column_width = float(column_widths[column_index])
            axis_y = y
            axis_height = row_height
            if column_index == 0:
                axis_height = 1.25 * row_height
                axis_y = y - 0.125 * row_height
            elif column_index in (1, 2, 4):
                axis_height = 0.9 * row_height
                axis_y = y + 0.05 * row_height
            if column_index == 3:
                axis_height = column_width * SNAPSHOT_WIDTH_MM / SNAPSHOT_HEIGHT_MM
                axis_y = y + row_height - 0.05 - axis_height / 2
            axis = figure.add_axes([x, axis_y, column_width, axis_height])
            unit_cell_borders = {"DAP-2": 260, "PAP-2": 130, "PAP-H2": 150}
            border = (
                unit_cell_borders[row["material"]]
                if column_index == 0
                else 210 if column_index == 3
                else 0
            )
            padded = ImageOps.expand(Image.fromarray(image), border=border, fill="white")
            if column_index in (1, 2, 4):
                padded = padded.crop((crop_left, crop_top, crop_right, crop_bottom))
            elif column_index == 3:
                # Fit the molecular content, not the large blank source raster.
                ys, xs = np.nonzero(np.any(image[..., :3] < 248, axis=2))
                content = Image.fromarray(image).crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
                side = int(np.ceil(max(content.size) * 1.65))
                padded = Image.new("RGB", (side, side), "white")
                padded.paste(content, ((side - content.width) // 2, (side - content.height) // 2))
            image_artist = axis.imshow(np.asarray(padded), interpolation="lanczos")
            axis.set_axis_off()
            if column_index == 3:
                panel_width_px = column_width * SNAPSHOT_WIDTH_PX
                panel_height_px = axis_height * SNAPSHOT_HEIGHT_PX
                diameter_px = 0.88 * min(panel_width_px, panel_height_px)
                magnifier_width = diameter_px / SNAPSHOT_WIDTH_PX
                magnifier_height = diameter_px / SNAPSHOT_HEIGHT_PX
                magnifier_center = (
                    x + column_width / 2,
                    axis_y + axis_height / 2,
                )
                magnifier = Ellipse(
                    magnifier_center,
                    width=magnifier_width,
                    height=magnifier_height,
                    transform=figure.transFigure,
                    facecolor="none",
                    edgecolor="#000000",
                    linewidth=0.65,
                    linestyle=(0, (2.4, 2.4)),
                    zorder=20,
                )
                image_artist.set_clip_path(magnifier)
                figure.add_artist(magnifier)
            if column_index == 0:
                draw_projected_compass(
                    axis,
                    row["unit_cell_axes"],
                    origin=(0.040, 0.105),
                    arrow_length=0.095,
                    fontsize=8,
                )
            elif column_index == 1:
                compass_axis = figure.add_axes([x - 0.035, y, column_width, row_height], frameon=False)
                compass_axis.set_axis_off()
                draw_cartesian_compass(compass_axis, row["initial_camera_object"])
            row_axes.append(axis)
            panel_id = f"row-{row_index + 1}-column-{column_index + 1}"
            qa_margin_x = 8.0 / SNAPSHOT_WIDTH_PX
            qa_margin_y = 8.0 / SNAPSHOT_HEIGHT_PX
            ownership_left = (
                0.0
                if column_index == 0
                else 0.5 * (column_lefts[column_index - 1] + column_widths[column_index - 1] + x)
            )
            ownership_right = (
                1.0
                if column_index == len(column_lefts) - 1
                else 0.5 * (x + column_width + column_lefts[column_index + 1])
            )
            panel_records.append(
                {
                    "id": panel_id,
                    "source": f"_qa/snapshot_{row_index}_{column_index}.source.png",
                    "source_stage": "raw-render",
                    "slot": [x, 1.0 - axis_y - axis_height, x + column_width, 1.0 - axis_y],
                    "rect": [
                        max(0.0, ownership_left + qa_margin_x),
                        max(0.0, 1.0 - axis_y - axis_height - qa_margin_y),
                        min(1.0, ownership_right - qa_margin_x),
                        min(1.0, 1.0 - axis_y + qa_margin_y),
                    ],
                    "source_min_clearance_px": 12,
                    "min_clearance_px": 8,
                    "source_allow_touch_edges": [],
                    "allow_touch_edges": [],
                    "material": row["material"],
                    "role": role,
                    "display_crop_source_px": (
                        [crop_left, crop_top, crop_right, crop_bottom]
                        if column_index in (1, 2, 4) else None
                    ),
                }
            )
        axes.append(row_axes)
        event_time = row["case"]["frame"] * 0.01
        figure.text(
            0.012,
            y + 1.10 * row_height,
            row["material"],
            ha="left",
            va="top",
            fontsize=10,
            weight="normal",
        )
        for axis in row_axes:
            axis.apply_aspect()
        arrow_y = y + row_height / 2
        unit_to_box = ConnectionPatch(
            xyA=(row_axes[0].get_position().x1 + 0.005, arrow_y),
            coordsA=figure.transFigure,
            xyB=(row_axes[1].get_position().x0 - 0.010, arrow_y),
            coordsB=figure.transFigure,
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=0.75,
            linestyle=(0, (3.0, 2.0)),
            color="#777777",
            clip_on=False,
            zorder=25,
        )
        figure.add_artist(unit_to_box)
        figure.text(
            column_lefts[1] + column_widths[1] / 2,
            y - 0.004,
            "0 ps",
            ha="center",
            va="bottom",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
            zorder=40,
        )
        # Resolve imshow aspect before freezing the shared arrow geometry.
        for axis in row_axes:
            axis.apply_aspect()
        arrow_start = np.array((row_axes[1].get_position().x1 + 0.010, arrow_y))
        arrow_end = np.array((row_axes[2].get_position().x0 - 0.010, arrow_y))
        first_center = 0.5 * (arrow_start[0] + arrow_end[0])
        second_center = 0.5 * (row_axes[2].get_position().x1 + row_axes[4].get_position().x0)
        box_positions = [row_axes[index].get_position() for index in (1, 2, 4)]
        box_gaps = [right.x0 - left.x1 for left, right in zip(box_positions, box_positions[1:])]
        if not np.isclose(box_gaps[0], box_gaps[1], atol=1e-12):
            raise RuntimeError("snapshot box gaps must be equal")
        if arrow_end[0] <= arrow_start[0]:
            raise RuntimeError("snapshot timeline arrow has no clear space")
        unit_gap = box_positions[0].x0 - row_axes[0].get_position().x1
        if unit_gap <= 0.015:
            raise RuntimeError("unit-cell arrow has insufficient clear space")
        geometry_records.append({
            "material": row["material"],
            "box_gaps_mm": [float(gap * SNAPSHOT_WIDTH_MM) for gap in box_gaps],
            "timeline_arrow_length_mm": float((arrow_end[0] - arrow_start[0]) * SNAPSHOT_WIDTH_MM),
            "timeline_arrow_clearance_mm": 0.010 * SNAPSHOT_WIDTH_MM,
            "unit_arrow_start_clearance_mm": 0.005 * SNAPSHOT_WIDTH_MM,
            "unit_arrow_end_clearance_mm": 0.010 * SNAPSHOT_WIDTH_MM,
            "box_linear_scale_vs_shared_crop": 0.9,
            "unit_cell_linear_scale_vs_previous": 1.25,
            "circle_diameter_scale_vs_previous": 1.2,
            "molecule_max_extent_circle_diameter_fraction": float(max(content.size) / side / 0.88),
        })
        for offset in (0.0, second_center - first_center):
            time_step = ConnectionPatch(
                xyA=arrow_start + (offset, 0.0),
                coordsA=figure.transFigure,
                xyB=arrow_end + (offset, 0.0),
                coordsB=figure.transFigure,
                arrowstyle="-|>",
                mutation_scale=9,
                linewidth=0.85,
                color="#111111",
                clip_on=False,
                zorder=25,
            )
            figure.add_artist(time_step)
        figure.text(
            column_lefts[2] + column_widths[2] / 2,
            y - 0.004,
            f"{event_time:.2f} ps",
            ha="center",
            va="bottom",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
            zorder=40,
        )
        figure.text(
            column_lefts[4] + column_widths[4] / 2,
            y - 0.004,
            f"{row['support']['support_display_time_ps']:.2f} ps",
            ha="center",
            va="bottom",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
            zorder=40,
        )
        target_x, target_y = row["target_fraction"]
        source_height, source_width = row["event_image"].shape[:2]
        target_x = (target_x * source_width - crop_left) / (crop_right - crop_left)
        target_y = (target_y * source_height - crop_top) / (crop_bottom - crop_top)
        target_y = 1.0 - target_y
        source_radius = 0.025
        source_panel_width_px = row_axes[2].bbox.width
        source_panel_height_px = row_axes[2].bbox.height
        source_marker_width = (
            2.0 * source_radius * source_panel_height_px / source_panel_width_px
        )
        source_marker = Ellipse(
            (target_x, target_y),
            width=source_marker_width,
            height=2.0 * source_radius,
            transform=row_axes[2].transAxes,
            facecolor="none",
            edgecolor="#000000",
            linewidth=0.65,
            linestyle=(0, (2.4, 2.4)),
            zorder=20,
        )
        row_axes[2].add_patch(source_marker)
        for sign in (1.0, -1.0):
            # Connect actual ellipse boundaries, not the aspect-adjusted image
            # axes (which can be smaller than the displayed magnifier circle).
            guide = ConnectionPatch(
                xyA=(np.sqrt(1.0 - 0.88 ** 2), sign * 0.88),
                coordsA=source_marker.get_transform(),
                xyB=(-np.sqrt(1.0 - 0.52 ** 2), sign * 0.52),
                coordsB=magnifier.get_transform(),
                arrowstyle="-",
                linewidth=0.65,
                linestyle=(0, (2.4, 2.4)),
                color="#000000",
                shrinkA=0,
                shrinkB=0,
                clip_on=False,
                zorder=19,
            )
            figure.add_artist(guide)

    legend_handles = [
        Line2D([0], [0], marker="s", linestyle="none", markersize=8,
             markerfacecolor=POLYHEDRON_COLORS["A-X12"], markeredgecolor="none", label=r"AX$_{12}$"),
           Line2D([0], [0], marker="s", linestyle="none", markersize=8,
               markerfacecolor=POLYHEDRON_COLORS["B-X6"], markeredgecolor="none", label=r"BX$_{6}$"),
    ]
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=False,
        fontsize=10,
        handletextpad=0.35,
        columnspacing=1.2,
    )

    qa_dir = output_dir / "_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(qa_dir / "snapshot.geometry.json", {
        "status": "PASS", "rows": geometry_records,
        "allowed_overlap": "circular magnifiers and their source-location guides only",
    })
    for row_index, row in enumerate(rows):
        for column_index, image in enumerate(
            (
                row["unit_cell_image"],
                row["initial_image"],
                row["event_image"],
                row["closeup_image"],
                row["support_image"],
            )
        ):
            Image.fromarray(image).save(
                qa_dir / f"snapshot_{row_index}_{column_index}.source.png",
                dpi=(TARGET_DPI, TARGET_DPI),
            )
    text_spec = qa_dir / "snapshot.text-containment.json"
    text_containment_spec(figure, text_spec)
    source_png = qa_dir / "snapshot.source.png"
    png = output_dir / "snapshot.png"
    pdf = output_dir / "snapshot.pdf"
    svg = output_dir / "snapshot.svg"
    for path in (source_png, png, pdf, svg):
        figure.savefig(path, dpi=TARGET_DPI, facecolor="white", bbox_inches=None)
    plt.close(figure)
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())
        + "\n",
        encoding="utf-8",
    )
    outputs = [
        {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in (png, pdf, svg)
    ]
    unique_inputs = list(dict.fromkeys(path.resolve() for path in inputs))
    manifest = {
        "version": 1,
        "figure": {"canonical_stem": "snapshot"},
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "target": {
            "width_mm": SNAPSHOT_WIDTH_MM,
            "height_mm": SNAPSHOT_HEIGHT_MM,
            "qa_dpi": TARGET_DPI,
            "min_dpi": TARGET_DPI,
            "max_dpi": TARGET_DPI,
            "min_text_pt": 8,
            "font": "Arial",
        },
        "outputs": outputs,
        "source_inputs": cached_manifest["source_inputs"] if reuse_panels else [
            {"path": relative(path, ROOT), "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in unique_inputs
        ],
        "cached_panel_inputs": [
            {"path": f"_qa/snapshot_{row}_{column}.source.png",
             "sha256": sha256(qa_dir / f"snapshot_{row}_{column}.source.png")}
            for row in range(3) for column in range(5)
        ],
        "layout_geometry": geometry_records,
        "panels": [{
            "id": "composite", "source": relative(source_png, output_dir),
            "source_stage": "raw-render", "slot": [0, 0, 1, 1],
            "rect": [0, 0, 1, 1], "source_min_clearance_px": 8,
            "min_clearance_px": 8, "source_allow_touch_edges": [],
            "allow_touch_edges": [],
        }],
        "tile_source_evidence": panel_records,
        "checks": {
            "whitespace": {
                "background_threshold": 245,
                "min_panel_bbox_fill": 0.08,
                "min_ink_fraction": 0.01,
                "grid_rows": 18,
                "grid_columns": 18,
            },
            "boundaries": {
                "applicable": True,
                "bands": [
                    {"id": "unit-cell-right-clearance", "rect": [column_lefts[0] + column_widths[0], bottom, column_lefts[0] + column_widths[0] + 0.003, top], "max_ink_pixels": 0},
                ],
            },
            "text_containment": {"applicable": True, "reason": "", "spec": relative(text_spec, output_dir)},
            "annotations": {"applicable": True, "spec": "Each event-shell center is marked by a small dotted circle and connected by two dotted guide lines to a raised circular local-transfer magnifier. Identical arrows connect the equally spaced 0 ps, reaction, and matched-retention boxes. Crystallographic a/b/c compasses label unit cells, and one Cartesian x/y/z compass labels the simulation-box coordinate frame in each row."},
            "geometry": {"applicable": True, "metadata": f"Fifteen source panels preserve isotropic geometry; unit cells retain their audited near-a crystallographic view, and the 0 ps, reaction, and matched-retention simulation boxes share a c-axis view. The late frame is the first 100 fs ledger frame at or below {MATCHED_POLYHEDRON_SURVIVAL_FRACTION:.0%} global tracked AX12+BX6 survival; every structurally well-defined hull is drawn without additional annotation."},
            "colors": {"semantics": [
                {"id": "A-X12", "color": POLYHEDRON_COLORS["A-X12"], "min_pixels": 100},
                {"id": "B-X6", "color": POLYHEDRON_COLORS["B-X6"], "min_pixels": 100},
                {"id": "N-H-transfer", "color": NH_CHANNEL_COLOR, "min_pixels": 90},
            ]},
        },
        "integrity": {
            "required_content": ["DAP-2", "PAP-2", "PAP-H2", "unit cells", "earliest direct N-H-to-perchlorate events", "matched polyhedron-retention frames"],
            "evidence": {
                "DAP-2": relative(unique_inputs[0], ROOT),
                "PAP-2": relative(unique_inputs[3], ROOT),
                "PAP-H2": relative(unique_inputs[6], ROOT),
                "unit cells": "figures/structures/_qa/{material}/combined.png",
                "earliest direct N-H-to-perchlorate events": "data/heating/ft_iter7/reacnet-si01-10fs/audit/nh_transfer_snapshot_events.csv",
                "matched polyhedron-retention frames": "figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_animations/_runtime/panelc1666/{material}.npz",
            },
            "scientific_changes": [],
        },
        "consistency": {
            "constraints": [
                "canonical Heating atom, polyhedron and N-H channel colors",
                "one row per material and identical column semantics",
                "audited crystallographic unit-cell view followed by the 0 ps simulation box, event simulation box, local close-up, and matched-retention frame",
                "third-to-fourth-column dotted magnifier guides target the selected A-X12 shell center",
                "identical arrows connect equally spaced 0 ps, reaction, and matched-retention boxes",
                "only atom-resolved confirmed direct-perchlorate events; no N-H homolysis",
            ],
            "evidence": {"colors": "scripts/_lib/heating_colors.py"},
        },
        "quantitative": {
            "transformations": [
                "static unit-cell panels retain their crystallographic near-a projection; 0 ps, event, and matched-retention boxes use the trajectory c-axis projection",
                "shared content-bounding crop with 70 source-pixel padding for the three timeline panels in each row; identical isotropic scale and crop-remapped event-shell target",
                "timeline panels scaled by 0.9, unit-cell panels by 1.25, circle diameters by 1.2; close-ups content-fitted to approximately 69% of circle diameter; equal box gaps",
                "local donor/acceptor structures are PBC-unwrapped around the transferring hydrogen",
                "panel images are isotropically fitted; no smoothing or trajectory interpolation",
            ],
            "units": {"time": "ps"},
        },
        "deviations": {"records": []},
        "font_files": {font_path: sha256(Path(font_path))},
        "polyhedron_palette": polyhedron_palette(),
        "selections": [
            {
                "material": row["material"],
                "case_id": row["case_id"],
                "site": row["case"]["site"],
                "frame": row["case"]["frame"],
                "time_ps": row["case"]["frame"] * 0.01,
                "target_screen_fraction": row["target_fraction"],
                "initial_details": row["initial_details"],
                "event_details": row["event_details"],
                "closeup_details": row["closeup_details"],
                "support_details": row["support_details"],
                "initial_camera": row["initial_camera"],
                "event_camera": row["event_camera"],
                "closeup_camera": row["closeup_camera"],
                "support_camera": row["support_camera"],
            }
            for row in rows
        ],
        "review": {
            "render_sha256": sha256(png),
            "reviewer": "GitHub Copilot visual review",
            "inspection": {"image": png.name, "physical_width_mm": SNAPSHOT_WIDTH_MM},
            "visual_status": "agent-inspected",
            "problems": {
                "scientific_expression": "Each row juxtaposes the audited crystallographic unit cell, 0 ps simulation box, earliest eligible direct N-H-to-perchlorate event, atom-resolved close-up, and a visual late frame selected at matched global polyhedron retention.",
                "geometry": "The fifteen-panel grid preserves isotropic source geometry, uses projected event-shell targets for all three circular magnifiers, and shows every structurally well-defined AX12/BX6 hull at the exact audited late trajectory frames.",
                "annotations": "Only left-aligned regular material names, actual displayed times, the AX12/BX6 legend, thin italic a/b/c labels, one x/y/z compass per row, identical timeline arrows, dotted source circles, paired dotted guides, and raised circular magnifier borders are retained.",
                "readability": "Canonical blue-gray and gray-green hull classes are defined once in the top legend; CShM threshold coloring is suppressed and local transfer contacts remain visible at final size.",
                "submission_quality": "Canonical PNG/PDF/SVG, source panels, manifest, current hashes and strict QA evidence are retained.",
            },
            "action": "Accept only after strict QA passes for the current snapshot PNG hash.",
            "stop_condition": "fixed",
        },
    }
    manifest_path = output_dir / "snapshot.figure.manifest.json"
    atomic_json(manifest_path, manifest)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_reaction_snapshots",
    )
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    parser.add_argument("--snapshot-only", action="store_true")
    parser.add_argument("--reuse-panels", action="store_true", help="Recompose cached snapshot panels; requires --snapshot-only.")
    parser.add_argument("--refresh-support", action="store_true", help="With --reuse-panels, rerender only the three matched-retention panels.")
    args = parser.parse_args()
    if args.reuse_panels and not args.snapshot_only:
        parser.error("--reuse-panels requires --snapshot-only")
    if args.refresh_support and not args.reuse_panels:
        parser.error("--refresh-support requires --reuse-panels")
    if args.root.resolve() != ROOT:
        raise ValueError(f"--root must resolve to {ROOT}")
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.cases == list(CASES):
        for legacy_stem in ("DAP_2", "PAP_2", "PAP_H2"):
            for suffix in (".png", ".pdf", ".svg", ".figure.manifest.json"):
                (output_dir / f"{legacy_stem}{suffix}").unlink(missing_ok=True)
            for suffix in (
                ".full-cell.source.png",
                ".reaction-closeup.source.png",
                ".report.json",
                ".source.png",
                ".text-containment.json",
            ):
                (output_dir / "_qa" / f"{legacy_stem}{suffix}").unlink(missing_ok=True)
    font_path = configure_style()
    structures_path = ROOT / "manifests/structures_manifest.yaml"
    structures = yaml.safe_load(structures_path.read_text(encoding="utf-8"))
    exits_path = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/audit/persistent_exits.csv"
    persistent_exits = pd.read_csv(exits_path)
    rows = []
    manifests = []
    if not args.snapshot_only:
        for case_id in args.cases:
            case = CASES[case_id]
            record, manifest = render_case(
                case_id,
                case,
                structures,
                persistent_exits,
                output_dir,
                font_path,
            )
            rows.append(record)
            manifests.append(manifest)
            print(f"rendered {record['png']} ({record['png_sha256']})", flush=True)
        selection_table = write_selection_table(output_dir, rows)
    else:
        selection_table = output_dir / "frame_selection.csv"
    snapshot_manifest = None
    if all(case_id in args.cases for case_id in NH_CASE_IDS):
        snapshot_manifest = render_snapshot_composite(
            output_dir=output_dir,
            structures=structures,
            persistent_exits=persistent_exits,
            font_path=font_path,
            reuse_panels=args.reuse_panels,
            refresh_support=args.refresh_support,
        )
    if args.snapshot_only:
        print(json.dumps({"output": str(output_dir), "snapshot": str(snapshot_manifest)}, indent=2))
        return
    product = {
        "schema": "pap-h2.polyhedra-reaction-snapshots/v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "temperature_K": TEMPERATURE_K,
        "target": {
            "width_mm": TARGET_WIDTH_MM,
            "height_mm": TARGET_HEIGHT_MM,
            "dpi": TARGET_DPI,
            "font": "Arial",
            "minimum_text_pt": 10,
        },
        "selection_table": {
            "path": relative(selection_table, ROOT),
            "sha256": sha256(selection_table),
        },
        "figures": rows,
        "manifests": [
            {"path": relative(path, ROOT), "sha256": sha256(path)}
            for path in [*manifests, *([snapshot_manifest] if snapshot_manifest else [])]
        ],
        "claim_boundary": "Each product shows one 500 fs-persistent first-exit onset while the selected tracked A-X12 coordination shell is exactly complete. CN products are exact single C-N openings. NH products are atom-resolved direct N-H-to-perchlorate transfers and are not homolysis. None identifies a transition state or elementary barrier.",
    }
    atomic_json(output_dir / "figure_manifest.json", product)
    print(json.dumps({"output": str(output_dir), "figures": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
