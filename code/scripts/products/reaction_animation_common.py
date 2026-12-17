#!/usr/bin/env python3
"""Exact ReacNet graph and MatterVis scene helpers for reaction animations."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase.data import chemical_symbols
from scipy.spatial import ConvexHull

from mat_viewer.config import atom_radius
from mat_viewer.loader.lammps_batch import index_lammps_dump

from _lib import legacy_npt300 as nptlib
from _lib.heating_colors import ATOM_COLORS, POLYHEDRON_COLORS
import render_heating_polyhedron_mp4 as poly


ANIMATION_ASE_CUTOFF_MULT = 1.20


@dataclass(frozen=True)
class ComponentGraph:
    species: str
    atom_ids: tuple[int, ...]
    bonds: tuple[tuple[int, int, int], ...]

    @property
    def atom_set(self) -> set[int]:
        return set(self.atom_ids)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_ids(value: object) -> tuple[int, ...]:
    text = "" if value is None else str(value)
    if text.lower() == "nan":
        return ()
    return tuple(int(item) for item in text.split(";") if item)


def parse_bonds(value: object) -> tuple[tuple[int, int, int], ...]:
    text = "" if value is None else str(value)
    if text.lower() == "nan":
        return ()
    result = []
    for item in text.split(";"):
        if not item:
            continue
        separator = "," if "," in item else "-"
        left, right, order = item.split(separator)
        result.append((int(left), int(right), int(order)))
    return tuple(result)


def read_timeline(path: Path) -> dict[int, tuple[ComponentGraph, ...]]:
    rows: dict[int, list[ComponentGraph]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            timestep = int(row["Timestep"])
            rows.setdefault(timestep, []).append(
                ComponentGraph(
                    species=row["Species"],
                    atom_ids=parse_ids(row["AtomIDs"]),
                    bonds=parse_bonds(row["BondIDs"]),
                )
            )
    return {key: tuple(value) for key, value in rows.items()}


def validate_components(components: tuple[ComponentGraph, ...], natoms: int) -> dict:
    seen: set[int] = set()
    bond_count = 0
    potassium_bonds = 0
    for component in components:
        atoms = component.atom_set
        if len(atoms) != len(component.atom_ids):
            raise ValueError("duplicate atom in ReacNet component")
        overlap = seen.intersection(atoms)
        if overlap:
            raise ValueError(f"atoms occur in multiple ReacNet components: {sorted(overlap)[:5]}")
        seen.update(atoms)
        for left, right, _ in component.bonds:
            if left not in atoms or right not in atoms:
                raise ValueError("ReacNet bond endpoint lies outside its component")
            bond_count += 1
    expected = set(range(natoms))
    if seen != expected:
        raise ValueError(
            f"ReacNet component partition mismatch: missing={len(expected-seen)} extra={len(seen-expected)}"
        )
    return {"component_count": len(components), "bond_count": bond_count, "potassium_bonds": potassium_bonds}


def make_sparse_dump(source: Path, target: Path, frame_indices: list[int]) -> dict[int, int]:
    dump = index_lammps_dump(source)
    mapping = {index: int(dump.records[index].timestep) for index in frame_indices}
    wanted = set(mapping.values())
    found: set[int] = set()
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as reader, target.open("wb") as writer:
        while True:
            marker = reader.readline()
            if not marker:
                break
            if marker != b"ITEM: TIMESTEP\n":
                raise ValueError(f"unexpected dump marker: {marker!r}")
            timestep_line = reader.readline()
            timestep = int(timestep_line)
            number_marker = reader.readline()
            natoms_line = reader.readline()
            natoms = int(natoms_line)
            box_marker = reader.readline()
            box_lines = [reader.readline() for _ in range(3)]
            atom_marker = reader.readline()
            atom_lines = [reader.readline() for _ in range(natoms)]
            if timestep in wanted:
                writer.writelines(
                    [marker, timestep_line, number_marker, natoms_line, box_marker, *box_lines, atom_marker, *atom_lines]
                )
                found.add(timestep)
    if found != wanted:
        raise ValueError(f"sparse dump missed timesteps {sorted(wanted-found)}")
    return mapping


def ensure_timeline(
    *,
    root: Path,
    model: str,
    variant: str,
    material: str,
    temperature: int,
    seed: int,
    track_id: str,
    trajectory: Path,
    frame_indices: list[int],
    elements: list[str],
) -> tuple[Path, dict[int, int], Path]:
    runtime = root / (
        f"runtime/reacnet/{model}/{variant}/reaction-animations/"
        f"{material}/T{temperature}/seed-{seed}/{track_id}"
    )
    sparse = runtime / "selected_frames.lammpstrj"
    output = runtime / "reacnet-output"
    receipt = runtime / "timeline_receipt.json"
    frame_map = make_sparse_dump(trajectory, sparse, frame_indices)
    requested_hash = hashlib.sha256(
        json.dumps(frame_map, sort_keys=True).encode("utf-8")
    ).hexdigest()
    timeline = output / "molecules.csv"
    if receipt.is_file() and timeline.is_file():
        old = json.loads(receipt.read_text())
        if (
            old.get("frame_map_sha256") == requested_hash
            and old.get("trajectory_sha256") == sha256(trajectory)
            and old.get("timeline_sha256") == sha256(timeline)
            and old.get("ase_cutoff_mult") == ANIMATION_ASE_CUTOFF_MULT
        ):
            return timeline, frame_map, receipt
    overlay = root / "_tmp/reacnet-output-dir-overlay"
    if not (overlay / "reacnetgenerator/__init__.py").is_file():
        raise FileNotFoundError("validated ReacNet output-dir overlay is missing")
    launcher = runtime / "run_reacnet_overlay.py"
    launcher.write_text(
        "import runpy, sys\n"
        f"sys.path.insert(0, {str(overlay)!r})\n"
        "runpy.run_module('reacnetgenerator', run_name='__main__')\n",
        encoding="utf-8",
    )
    if output.exists():
        shutil.rmtree(output)
    command = [
        "/aisi-nas/researcher/conda_env/deepmd-dpa4-t211/bin/python",
        str(launcher),
        "--type", "dump", "-i", str(sparse), "-a", *elements,
        "-n", "4", "--nohmm", "--stepinterval", "1", "--maxspecies", "50",
        "--items", "species,reactions", "--use-ase", "--ase-cutoff-mult",
        str(ANIMATION_ASE_CUTOFF_MULT),
        "--ase-pair-cutoffs", "K-H:0,K-C:0,K-N:0,K-O:0,K-Cl:0,K-K:0",
        "--show-molecule-time", "--molecule-timestep", *map(str, sorted(frame_map.values())),
        "--output-dir", str(output),
    ]
    runtime.mkdir(parents=True, exist_ok=True)
    log = runtime / "reacnet.log"
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False)
    if result.returncode or not timeline.is_file():
        raise RuntimeError(f"isolated ReacNet timeline failed; see {log}")
    payload = {
        "schema": "pap-h2.reaction-animation-timeline/v2",
        "command": command,
        "trajectory": str(trajectory),
        "trajectory_sha256": sha256(trajectory),
        "sparse_dump": str(sparse),
        "sparse_dump_sha256": sha256(sparse),
        "timeline": str(timeline),
        "timeline_sha256": sha256(timeline),
        "frame_map": {str(key): value for key, value in frame_map.items()},
        "frame_map_sha256": requested_hash,
        "ase_cutoff_mult": ANIMATION_ASE_CUTOFF_MULT,
        "canonical_sidecars_modified": False,
    }
    receipt.write_text(json.dumps(payload, indent=2) + "\n")
    return timeline, frame_map, receipt


def component_containing(components: tuple[ComponentGraph, ...], atom_id: int) -> ComponentGraph:
    matches = [component for component in components if atom_id in component.atom_set]
    if len(matches) != 1:
        raise ValueError(f"expected one component containing atom {atom_id}, got {len(matches)}")
    return matches[0]


def minimum_image_vector(frame, left: int, right: int) -> np.ndarray:
    vector = np.asarray(frame.positions[right] - frame.positions[left], dtype=float)
    inverse = np.linalg.inv(np.asarray(frame.cell, dtype=float))
    fractional = vector @ inverse
    return (fractional - np.rint(fractional)) @ frame.cell


def unwrap_component(frame, component: ComponentGraph, anchor_atom_id: int) -> dict[int, np.ndarray]:
    if anchor_atom_id not in component.atom_set:
        raise ValueError("anchor atom is absent from focus component")
    adjacency: dict[int, list[int]] = {atom: [] for atom in component.atom_ids}
    for left, right, _ in component.bonds:
        adjacency[left].append(right)
        adjacency[right].append(left)

    def bfs_unwrap(seed: int, seed_position: np.ndarray) -> dict[int, np.ndarray]:
        """Unwrap the bonded piece reachable from ``seed`` into a contiguous
        set of Cartesian positions, following minimum-image bond vectors."""
        local: dict[int, np.ndarray] = {seed: seed_position}
        queue = [seed]
        while queue:
            left = queue.pop(0)
            for right in adjacency[left]:
                candidate = local[left] + minimum_image_vector(frame, left, right)
                if right not in local:
                    local[right] = candidate
                    queue.append(right)
                elif np.linalg.norm(local[right] - candidate) > 0.35:
                    raise ValueError("inconsistent periodic closure in ReacNet component")
        return local

    # The anchor's bonded piece is unwrapped at the origin; ReacNet components
    # merged for the local view (e.g. a parent fragment that split at the C-H
    # transfer, plus the perchlorate acceptor) are internally connected but
    # mutually disconnected, so each remaining piece is unwrapped from its own
    # seed and then shifted to the anchor's periodic image via the seed atom.
    positions = bfs_unwrap(anchor_atom_id, np.zeros(3, dtype=float))
    anchor_global = np.asarray(frame.positions[anchor_atom_id], dtype=float)
    inverse = np.linalg.inv(np.asarray(frame.cell, dtype=float))
    remaining = [atom for atom in component.atom_ids if atom not in positions]
    while remaining:
        seed = remaining[0]
        seed_global = np.asarray(frame.positions[seed], dtype=float)
        shift = seed_global - anchor_global
        shift = (shift @ inverse - np.rint(shift @ inverse)) @ np.asarray(frame.cell, dtype=float)
        piece = bfs_unwrap(seed, shift)
        positions.update(piece)
        remaining = [atom for atom in remaining if atom not in positions]
    return positions



def canonical_color(symbol: str) -> str:
    if symbol not in ATOM_COLORS:
        raise KeyError(f"missing canonical Heating atom color for {symbol}")
    return ATOM_COLORS[symbol]


def current_component_atoms(
    components: tuple[ComponentGraph, ...],
    lineage_ids: set[int],
) -> set[int]:
    """All atoms in current components intersecting immutable lineage IDs."""
    lineage_ids = set(lineage_ids)
    return {
        atom
        for component in components
        if component.atom_set.intersection(lineage_ids)
        for atom in component.atom_ids
    }


def singleton_atom_ids(components: tuple[ComponentGraph, ...]) -> set[int]:
    """Atom IDs represented by exact one-atom, zero-bond components."""
    return {
        component.atom_ids[0]
        for component in components
        if len(component.atom_ids) == 1 and not component.bonds
    }


def build_full_scene(
    frame,
    components,
    focus: ComponentGraph,
    focus_anchor: int,
    polyhedra: list[dict],
    reaction_context_ids: set[int] | None = None,
    parent_ids: set[int] | None = None,
) -> dict:
    parent_ids = set(parent_ids or ())
    donor_lineage = parent_ids | {focus_anchor}
    highlight_ids = current_component_atoms(components, donor_lineage)
    context_ids = current_component_atoms(
        components, set(reaction_context_ids or ())
    ) - highlight_ids
    singleton_ids = singleton_atom_ids(components)
    atoms = []
    positions = np.asarray(frame.positions, dtype=float) - np.asarray(frame.origin, dtype=float)
    for atom_id, (position, number) in enumerate(zip(positions, frame.atomic_numbers)):
        symbol = chemical_symbols[int(number)]
        focused = atom_id in highlight_ids
        context = atom_id in context_ids
        # Follow the EAP-8 tracked-lineage logic: every atom in each current
        # component intersecting the donor or acceptor lineage is promoted.
        # Thus, if an original perchlorate O later belongs to H2O, that whole
        # current H2O component is rendered as ball-and-stick.
        if focused or context:
            style, opacity, group = "ball_stick", 1.0, ("focus" if focused else "reaction_context")
            radius = (
                atom_radius(symbol)
                if atom_id in singleton_ids
                else atom_radius(symbol) * (4.0 if atom_id == focus_anchor else 3.0)
            )
        else:
            style, opacity, group = "wireframe", 0.18, "background"
            radius = atom_radius(symbol)
        atoms.append(
            {
                "cart": position,
                "elem": symbol,
                "label": f"{symbol}{atom_id + 1}",
                "occ": 1.0,
                "color": canonical_color(symbol),
                "atom_radius": radius,
                "_render_style": style,
                "_render_opacity_scale": opacity,
                "_render_opacity_group_id": group,
            }
        )
    inverse = np.linalg.inv(np.asarray(frame.cell, dtype=float))
    bonds = []
    max_bond = 0.0
    potassium_bonds = 0
    for component in components:
        for left, right, order in component.bonds:
            start = positions[left]
            delta = positions[right] - start
            delta = (delta @ inverse - np.rint(delta @ inverse)) @ frame.cell
            end = start + delta
            max_bond = max(max_bond, float(np.linalg.norm(delta)))
            if frame.atomic_numbers[left] == 19 or frame.atomic_numbers[right] == 19:
                potassium_bonds += 1
            emphasized = (
                (left in highlight_ids or left in context_ids)
                and (right in highlight_ids or right in context_ids)
            )
            bonds.append(
                {
                    "i": left,
                    "j": right,
                    "start": start,
                    "end": end,
                    "level": order,
                    "alpha": 1.0 if emphasized else 0.18,
                    "_render_style": "stick" if emphasized else "wireframe",
                    "_render_radius_scale": 1.0 if emphasized else 1.65,
                }
            )
    return {
        "atoms": atoms,
        "bonds": bonds,
        "matrix": np.asarray(frame.cell, dtype=float),
        "display_mode": "unit_cell",
        "polyhedra": polyhedra,
        "graph_metrics": {
            "component_count": len(components),
            "bond_count": len(bonds),
            "maximum_bond_A": max_bond,
            "potassium_bonds": potassium_bonds,
            "focus_atom_count": len(highlight_ids),
            "reaction_context_atom_count": len(context_ids),
            "singleton_atom_count": len(singleton_ids),
            "promoted_singleton_atom_count": len(
                singleton_ids.intersection(highlight_ids | context_ids)
            ),
            "focus_anchor": focus_anchor,
        },
    }


def _component_near_focus(frame, component, focus_positions, cutoff: float):
    anchor = component.atom_ids[0]
    unwrapped = unwrap_component(frame, component, anchor)
    coordinates = np.asarray(list(unwrapped.values()))
    center = coordinates.mean(axis=0)
    frame_anchor = np.asarray(frame.positions[anchor], dtype=float)
    focus_anchor_global = np.asarray(frame.positions[next(iter(focus_positions))], dtype=float)
    vector = frame_anchor - focus_anchor_global
    inverse = np.linalg.inv(np.asarray(frame.cell, dtype=float))
    vector = (vector @ inverse - np.rint(vector @ inverse)) @ frame.cell
    translated = {atom: position - center + vector for atom, position in unwrapped.items()}
    distance = float(
        np.min(
            np.linalg.norm(
                np.asarray(list(translated.values()))[:, None, :]
                - np.asarray(list(focus_positions.values()))[None, :, :],
                axis=2,
            )
        )
    )
    return translated, distance <= cutoff, distance


def build_local_scene(
    frame,
    components,
    focus: ComponentGraph,
    focus_anchor: int,
    *,
    neighbor_cutoff_A: float = 7.5,
    fade_start_A: float = 4.5,
    reaction_context_ids: set[int] | None = None,
    acceptor_atom_ids: set[int] | None = None,
) -> dict:
    reaction_context_ids = set(reaction_context_ids or ())
    acceptor_atom_ids = set(acceptor_atom_ids or ())
    focus_positions = unwrap_component(frame, focus, focus_anchor)
    selected: list[tuple[ComponentGraph, dict[int, np.ndarray], str, float]] = [
        (focus, focus_positions, "focus", 0.0)
    ]
    for component in components:
        if component is focus or component.atom_set.intersection(focus.atom_set):
            continue
        positions, near, distance = _component_near_focus(
            frame, component, focus_positions, neighbor_cutoff_A
        )
        context = bool(component.atom_set.intersection(reaction_context_ids))
        if near or context:
            selected.append((component, positions, "reaction_context" if context else "environment", distance))
    atom_order = sorted({atom for component, _, _, _ in selected for atom in component.atom_ids})
    local_index = {atom: index for index, atom in enumerate(atom_order)}
    position_lookup: dict[int, np.ndarray] = {}
    focus_ids = focus.atom_set
    singleton_ids = singleton_atom_ids(components)
    atoms = []
    for component, positions, role, distance in selected:
        focused = role == "focus"
        context = role == "reaction_context"
        if focused:
            opacity = 1.0
        elif context:
            # The perchlorate acceptor and decomposition-product fragments are
            # rendered fully solid, matching the snapshot close-up where donor
            # and acceptor share one opaque ball-and-stick representation.
            opacity = 1.0
        else:
            fraction = np.clip(
                (distance - fade_start_A) / max(neighbor_cutoff_A - fade_start_A, 1e-8),
                0.0,
                1.0,
            )
            opacity = float(0.34 * (1.0 - fraction) ** 1.4 + 0.035)
        for atom_id in component.atom_ids:
            position_lookup[atom_id] = positions[atom_id]
            symbol = chemical_symbols[int(frame.atomic_numbers[atom_id])]
            atoms.append(
                (
                    local_index[atom_id],
                    {
                        "cart": positions[atom_id],
                        "elem": symbol,
                        "label": f"{symbol}{atom_id + 1}",
                        "occ": 1.0,
                        "color": canonical_color(symbol),
                        "atom_radius": atom_radius(symbol) * (
                            1.0 if atom_id in acceptor_atom_ids or atom_id in singleton_ids else
                            1.35 if focused else 1.08 if context else 1.0
                        ),
                        "_render_style": "ball_stick" if focused or context else "wireframe",
                        "_render_opacity_scale": opacity,
                        "_render_opacity_group_id": role,
                    },
                )
            )
    atoms = [item for _, item in sorted(atoms)]
    bonds = []
    max_bond = 0.0
    for component, _, role, distance in selected:
        focused = role == "focus"
        context = role == "reaction_context"
        opacity = 1.0 if focused or context else float(0.34 * (1.0 - np.clip((distance-fade_start_A)/max(neighbor_cutoff_A-fade_start_A,1e-8),0,1)) ** 1.4 + 0.035)
        for left, right, order in component.bonds:
            start, end = position_lookup[left], position_lookup[right]
            length = float(np.linalg.norm(end - start))
            max_bond = max(max_bond, length)
            bonds.append(
                {
                    "i": local_index[left],
                    "j": local_index[right],
                    "start": start,
                    "end": end,
                    "level": order,
                    "alpha": opacity,
                    "_render_style": "stick" if focused or context else "wireframe",
                    "_render_radius_scale": (
                        1.0 if focused or {left, right} <= acceptor_atom_ids else 1.8
                    ),
                }
            )
    focus_coordinates = np.asarray([focus_positions[atom] for atom in focus.atom_ids])
    return {
        "atoms": atoms,
        "bonds": bonds,
        "matrix": np.eye(3) * 100.0,
        "display_mode": "cluster",
        "atom_positions_by_id": {
            str(atom): position_lookup[atom].tolist() for atom in atom_order
        },
        "graph_metrics": {
            "focus_atom_count": len(focus.atom_ids),
            "focus_bond_count": len(focus.bonds),
            "environment_component_count": len(selected) - 1,
            "reaction_context_atom_count": int(sum(atom in reaction_context_ids for atom in atom_order)),
            "singleton_atom_count": len(singleton_ids),
            "visible_singleton_atom_count": len(singleton_ids.intersection(atom_order)),
            "maximum_bond_A": max_bond,
            "focus_extent_A": np.ptp(focus_coordinates, axis=0).tolist(),
            "focus_anchor": focus_anchor,
        },
    }


def target_polyhedra(frame, *, site: int, a_batch, x_batch, b_indices, ledger) -> tuple[list[dict], dict]:
    proxy = type("Proxy", (), {"positions": frame.positions, "cell": frame.cell})()
    a_centers, _ = nptlib.batch_centers(proxy, a_batch)
    x_centers, _ = nptlib.batch_centers(proxy, x_batch)
    a_shells = poly._tracked_shells(a_centers, x_centers, frame.cell, tracked_ligands=ledger["a_ligands"])
    b_centers = frame.positions[b_indices]
    b_shells = poly._tracked_shells(b_centers, x_centers, frame.cell, tracked_ligands=ledger["b_ligands"])
    target_x = set(map(int, ledger["a_ligands"][site]))
    b_sites = [
        index for index, ligands in enumerate(ledger["b_ligands"])
        if target_x.intersection(map(int, ligands))
    ]
    frame_index = int(frame.source_index)
    a_visible = bool(
        frame_index < int(ledger["a_chemical_exit_frame"][site])
        and frame_index < int(ledger["a_shell_loss_frame"][site])
        and frame_index < int(ledger["a_cshm_collapse_frame"][site])
    )
    b_visible = {
        index: bool(
            frame_index < int(ledger["b_shell_loss_frame"][index])
            and frame_index < int(ledger["b_cshm_collapse_frame"][index])
        )
        for index in b_sites
    }
    overlays = []
    site_records = []
    for kind, site_id, shell, color in [
        ("A-X12", site, a_shells[site], POLYHEDRON_COLORS["A-X12"]),
        *[("B-X6", index, b_shells[index], POLYHEDRON_COLORS["B-X6"]) for index in b_sites],
    ]:
        if (kind == "A-X12" and not a_visible) or (
            kind == "B-X6" and not b_visible[site_id]
        ):
            continue
        distances = np.linalg.norm(shell - (a_centers[site] if kind == "A-X12" else b_centers[site_id]), axis=1)
        cutoff = 8.0 if kind == "A-X12" else float(np.max(distances) + 1e-6)
        if not np.all(distances <= cutoff):
            continue
        try:
            faces = ConvexHull(shell).simplices.tolist()
        except Exception:
            continue
        overlays.append(
            {
                "vertices": shell.tolist(),
                "faces": faces,
                "color": color,
                # Match the released polyhedra_reaction_snapshots draw_polyhedra
                # fill/edge opacities (A-X12 56/255, B-X6 72/255; edges 142/158)
                # so the cages read as solid rather than nearly transparent.
                "opacity": (56 if kind == "A-X12" else 72) / 255.0,
                "edge_opacity": (142 if kind == "A-X12" else 158) / 255.0,
                "spec_id": f"{kind}:{site_id}",
            }
        )
        site_records.append({"kind": kind, "site_id": int(site_id), "max_distance_A": float(distances.max())})
    return overlays, {
        "target_a_site": site,
        "neighbor_b_sites": b_sites,
        "target_a_eligible": a_visible,
        "neighbor_b_eligible": b_visible,
        "rendered_sites": site_records,
    }
