#!/usr/bin/env python3
"""Analyze A-site chemistry and A--X packing during 300 K NPT equilibration.

MolCrysKit supplies the molecular topology, ring definitions, and polyhedral
shape references.  The LAMMPS dump reader below is intentionally limited to
coordinate transport; it never infers molecules or bonds.  K--O coordination
edges are removed from the MolCrysKit graph only when defining covalent ClO4
moieties for molecule-centred A--X packing analysis.

The production workflow is the dedicated 300 K zero-shot NPT ensemble.  All
time-window and sampling choices are command-line parameters.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import islice, product
from pathlib import Path
from typing import Iterable, Iterator

import networkx as nx
import numpy as np
import pandas as pd
from ase.data import atomic_masses, atomic_numbers
from ase.io import read
from molcrys_kit.analysis import (
    angular_rmsd_vs_ideals,
    classify_shell,
    find_ring_systems,
)
from molcrys_kit.io import read_mol_crystal
from scipy.spatial import ConvexHull, cKDTree


MATERIAL_ORDER = ["DAP-2", "PAP-2", "PAP-H2", "PAP-H4"]
A_FORMULAS = {
    "DAP-2": Counter({"C": 6, "H": 14, "N": 2}),
    "PAP-2": Counter({"C": 4, "H": 12, "N": 2}),
    "PAP-H2": Counter({"C": 5, "H": 14, "N": 2}),
    "PAP-H4": Counter({"C": 5, "H": 14, "N": 2}),
}
X_FORMULA = Counter({"Cl": 1, "O": 4})


@dataclass
class Fragment:
    indices: np.ndarray
    symbols: tuple[str, ...]
    edges: tuple[tuple[int, int], ...]
    reference_positions: np.ndarray
    ring: tuple[int, ...] | None = None
    h_site_labels: dict[int, str] | None = None
    bond_labels: dict[tuple[int, int], str] | None = None


@dataclass
class DumpFrame:
    timestep: int
    cell: np.ndarray
    positions: np.ndarray
    atom_types: np.ndarray


@dataclass
class FragmentBatch:
    indices: np.ndarray
    parents: np.ndarray
    depths: np.ndarray
    reference_positions: np.ndarray
    masses: np.ndarray
    heavy_indices: np.ndarray
    ring_indices: np.ndarray | None
    h_queries: dict[str, tuple[np.ndarray, np.ndarray]]
    bond_queries: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MolCrysKit-centred analysis of 300 K NPT trajectories."
    )
    parser.add_argument("--root", default=".", help="Repository root.")
    parser.add_argument(
        "--runtime-root",
        default="runtime/npt300/zero-shot",
        help="Dedicated zero-shot NPT runtime directory under root.",
    )
    parser.add_argument(
        "--structures-manifest",
        default="runtime/structures/structures_manifest.json",
    )
    parser.add_argument(
        "--materials", nargs="+", default=MATERIAL_ORDER, choices=MATERIAL_ORDER
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[26090101, 26090102, 26090103]
    )
    parser.add_argument(
        "--trajectory-template",
        default="{material}/seed-{seed}/trajectory.lammpstrj",
        help="Path template relative to runtime-root.",
    )
    parser.add_argument(
        "--thermo-template",
        default="{material}/seed-{seed}/thermo.csv",
        help="Thermodynamics path template relative to runtime-root.",
    )
    parser.add_argument("--timestep-fs", type=float, default=0.5)
    parser.add_argument("--dump-interval-steps", type=int, default=20)
    parser.add_argument(
        "--equilibration-ps",
        type=float,
        default=20.0,
        help="Trajectory prefix excluded from production statistics.",
    )
    parser.add_argument("--production-ps", type=float, default=200.0)
    parser.add_argument(
        "--analysis-interval-fs",
        type=float,
        default=100.0,
        help="Interval for full A-site, contact, bond, and cage descriptors.",
    )
    parser.add_argument(
        "--orientation-interval-fs",
        type=float,
        default=10.0,
        help="Finest interval used for A-cation inertia/orientation descriptors.",
    )
    parser.add_argument(
        "--sampling-intervals-fs",
        nargs="+",
        type=float,
        default=[10.0, 20.0, 50.0, 100.0],
        help="Intervals tested in the sampling and C2 convergence tables.",
    )
    parser.add_argument("--max-lag-ps", type=float, default=50.0)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--block-c2-lag-ps", type=float, default=10.0)
    parser.add_argument("--equilibration-block-ps", type=float, default=5.0)
    parser.add_argument(
        "--shape-interval-fs",
        type=float,
        default=50000.0,
        help="Interval for the comparatively expensive angular ideal-shape score.",
    )
    parser.add_argument(
        "--contact-interval-fs",
        type=float,
        default=1000.0,
        help="Interval for H--O site-exposure statistics.",
    )
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument(
        "--a-x-cutoff",
        type=float,
        default=8.0,
        help="Hard A-centroid--ClO4-centroid shell cutoff in angstrom.",
    )
    parser.add_argument(
        "--contact-cutoff",
        type=float,
        default=2.6,
        help="H--O distance used only for close-contact fractions.",
    )
    parser.add_argument("--cshm-random-inits", type=int, default=2)
    parser.add_argument("--cshm-max-iter", type=int, default=20)
    parser.add_argument("--outputs-dir", default="results")
    return parser.parse_args()


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def counts(symbols: Iterable[str]) -> Counter:
    return Counter(symbols)


def iter_lammps_dump(path: Path) -> Iterator[DumpFrame]:
    """Yield id-sorted restricted-triclinic LAMMPS dump frames.

    The production dump has one string element column. Removing it as bytes
    lets NumPy parse the numeric block in C without changing coordinate
    transport or topology semantics.
    """
    atom_prefix = re.compile(
        rb"(?m)^([0-9]+)[ \t]+([0-9]+)[ \t]+[^ \t\r\n]+[ \t]+"
    )
    with path.open("rb") as stream:
        while True:
            marker = stream.readline()
            if not marker:
                return
            if marker.strip() != b"ITEM: TIMESTEP":
                raise ValueError(f"{path}: expected TIMESTEP, got {marker!r}")
            timestep = int(stream.readline())
            if stream.readline().strip() != b"ITEM: NUMBER OF ATOMS":
                raise ValueError(f"{path}: missing atom count header")
            atom_count = int(stream.readline())
            box_header = stream.readline().strip().decode()
            if not box_header.startswith("ITEM: BOX BOUNDS"):
                raise ValueError(f"{path}: missing BOX BOUNDS")
            bounds = [
                np.fromstring(stream.readline().decode(), sep=" ").tolist()
                for _ in range(3)
            ]
            if any(len(row) == 3 for row in bounds):
                xlo_b, xhi_b, xy = bounds[0]
                ylo_b, yhi_b, xz = bounds[1]
                zlo, zhi, yz = bounds[2]
                xlo = xlo_b - min(0.0, xy, xz, xy + xz)
                xhi = xhi_b - max(0.0, xy, xz, xy + xz)
                ylo = ylo_b - min(0.0, yz)
                yhi = yhi_b - max(0.0, yz)
            else:
                (xlo, xhi), (ylo, yhi), (zlo, zhi) = bounds
                xy = xz = yz = 0.0
            cell = np.array(
                [[xhi - xlo, 0.0, 0.0], [xy, yhi - ylo, 0.0], [xz, yz, zhi - zlo]],
                dtype=float,
            )
            origin = np.array([xlo, ylo, zlo], dtype=float)
            atom_header = stream.readline().strip().decode().split()[2:]
            if {"xu", "yu", "zu"}.issubset(atom_header):
                coordinate_names = ("xu", "yu", "zu")
            elif {"x", "y", "z"}.issubset(atom_header):
                coordinate_names = ("x", "y", "z")
            else:
                raise ValueError(f"{path}: unsupported ATOMS columns {atom_header}")
            expected_header = ["id", "type", "element", *coordinate_names]
            if atom_header != expected_header:
                raise ValueError(
                    f"{path}: expected columns {expected_header}, got {atom_header}"
                )
            block = b"".join(islice(stream, atom_count))
            if block.count(b"\n") != atom_count:
                raise ValueError(f"{path}: truncated atom block at step {timestep}")
            cleaned = atom_prefix.sub(rb"\g<1> \g<2> ", block)
            numeric = np.fromstring(cleaned.decode("ascii"), sep=" ")
            if numeric.size != atom_count * 5:
                raise ValueError(
                    f"{path}: parsed {numeric.size} values at step {timestep}; "
                    f"expected {atom_count * 5}"
                )
            numeric = numeric.reshape(atom_count, 5)
            ids = numeric[:, 0].astype(int)
            atom_types = numeric[:, 1].astype(int)
            positions = numeric[:, 2:5]
            order = np.argsort(ids)
            if not np.array_equal(ids[order], np.arange(1, atom_count + 1)):
                raise ValueError(f"{path}: atom ids are not exactly 1..N")
            atom_types = atom_types[order]
            positions = positions[order] - origin
            inv_cell = np.linalg.inv(cell)
            fractional = positions @ inv_cell
            fractional -= np.floor(fractional)
            yield DumpFrame(
                timestep=timestep,
                cell=cell,
                positions=fractional @ cell,
                atom_types=atom_types,
            )


def match_mck_to_lammps(mck_atoms, lammps_atoms) -> np.ndarray:
    """Map MolCrysKit concatenated indices to the serialized LAMMPS order."""
    if len(mck_atoms) != len(lammps_atoms):
        raise ValueError("MCK/LAMMPS atom counts differ")
    mck_symbols = np.asarray(mck_atoms.get_chemical_symbols())
    lmp_symbols = np.asarray(lammps_atoms.get_chemical_symbols())
    if counts(mck_symbols) != counts(lmp_symbols):
        raise ValueError("MCK/LAMMPS compositions differ")
    if not np.allclose(
        mck_atoms.cell.cellpar(), lammps_atoms.cell.cellpar(), atol=2e-4
    ):
        raise ValueError("MCK/LAMMPS cell metrics differ")
    mck_frac = np.mod(mck_atoms.get_scaled_positions(wrap=True), 1.0)
    lmp_frac = np.mod(lammps_atoms.get_scaled_positions(wrap=True), 1.0)
    mapping = np.full(len(mck_atoms), -1, dtype=int)
    for symbol in sorted(set(mck_symbols)):
        left = np.flatnonzero(mck_symbols == symbol)
        right = np.flatnonzero(lmp_symbols == symbol)
        tree = cKDTree(lmp_frac[right], boxsize=1.0)
        distance, nearest = tree.query(mck_frac[left], k=1)
        chosen = right[nearest]
        if float(np.max(distance)) > 2e-4 or len(set(chosen.tolist())) != len(chosen):
            raise ValueError(f"failed exact periodic atom mapping for {symbol}")
        mapping[left] = chosen
    if np.any(mapping < 0) or len(set(mapping.tolist())) != len(mapping):
        raise ValueError("MCK/LAMMPS mapping is not bijective")
    return mapping


def unwrap_fragment(
    positions: np.ndarray, cell: np.ndarray, edges: Iterable[tuple[int, int]]
) -> np.ndarray:
    """Unwrap one covalent fragment through its fixed MolCrysKit graph."""
    positions = np.asarray(positions, dtype=float)
    if len(positions) <= 1:
        return positions.copy()
    adjacency: dict[int, list[int]] = defaultdict(list)
    for left, right in edges:
        adjacency[left].append(right)
        adjacency[right].append(left)
    inv_cell = np.linalg.inv(cell)
    result = np.full_like(positions, np.nan)
    result[0] = positions[0]
    queue: deque[int] = deque([0])
    while queue:
        left = queue.popleft()
        for right in adjacency[left]:
            if np.isfinite(result[right]).all():
                continue
            frac = (positions[right] - positions[left]) @ inv_cell
            frac -= np.rint(frac)
            result[right] = result[left] + frac @ cell
            queue.append(right)
    if not np.isfinite(result).all():
        raise ValueError("fragment graph is disconnected")
    return result


def inertia_features(positions: np.ndarray, symbols: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, float, float]:
    masses = np.array([atomic_masses[atomic_numbers[symbol]] for symbol in symbols])
    center = np.average(positions, axis=0, weights=masses)
    xyz = positions - center
    tensor = np.eye(3) * np.sum(masses * np.sum(xyz * xyz, axis=1))
    tensor -= np.einsum("i,ij,ik->jk", masses, xyz, xyz)
    values, vectors = np.linalg.eigh(tensor)
    values = np.maximum(values, 0.0)
    denom = float(np.sum(values) ** 2)
    anisotropy = (
        1.5 * float(np.sum((values - np.mean(values)) ** 2)) / denom
        if denom > 0
        else 0.0
    )
    rg = math.sqrt(float(np.sum(masses * np.sum(xyz * xyz, axis=1)) / masses.sum()))
    return values, vectors, anisotropy, rg


def aligned_rmsd(current: np.ndarray, reference: np.ndarray, heavy: np.ndarray) -> float:
    mobile = current[heavy] - current[heavy].mean(axis=0)
    target = reference[heavy] - reference[heavy].mean(axis=0)
    u, _, vt = np.linalg.svd(mobile.T @ target)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    diff = mobile @ rotation - target
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def cp_total_amplitude(positions: np.ndarray, ring: tuple[int, ...]) -> float:
    """Cremer--Pople Q using the same reference-plane definition as MCK."""
    coords = positions[list(ring)]
    centered = coords - coords.mean(axis=0)
    n = len(coords)
    j = np.arange(n)
    r1 = np.sin(2.0 * np.pi * j / n) @ centered
    r2 = np.cos(2.0 * np.pi * j / n) @ centered
    normal = np.cross(r1, r2)
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        return float("nan")
    z = centered @ (normal / norm)
    return float(np.sqrt(np.sum(z * z)))


def seven_ring_labels(graph: nx.Graph) -> tuple[dict[int, str], dict[tuple[int, int], str]]:
    cycles = [cycle for cycle in nx.cycle_basis(graph) if len(cycle) == 7]
    if not cycles:
        return {}, {}
    ring = graph.subgraph(cycles[0]).copy()
    nitrogens = [node for node in ring if graph.nodes[node]["element"] == "N"]
    if len(nitrogens) != 2:
        return {}, {}
    paths = sorted(nx.all_simple_paths(ring, nitrogens[0], nitrogens[1], cutoff=6), key=len)
    if len(paths) != 2:
        return {}, {}
    sites: dict[int, str] = {}
    edge_labels: dict[tuple[int, int], str] = {}
    for arc, path in zip(("short", "long"), paths):
        for left, right in zip(path, path[1:]):
            edge_labels[tuple(sorted((left, right)))] = arc
        carbons = path[1:-1]
        for index, node in enumerate(carbons):
            sites[node] = (
                "short_alpha"
                if arc == "short"
                else "long_beta" if index == len(carbons) // 2 else "long_alpha"
            )
    return sites, edge_labels


def annotate_a_fragment(fragment: Fragment, material: str, mck_molecule) -> Fragment:
    graph = nx.Graph()
    for index, symbol in enumerate(fragment.symbols):
        graph.add_node(index, element=symbol)
    graph.add_edges_from(fragment.edges)
    rings = [
        (item.ring_size, item.ring_atoms, item.classification)
        for item in find_ring_systems(mck_molecule, max_ring_size=12)
    ]
    ring = None
    wanted = 7 if material in {"PAP-H2", "PAP-H4"} else 6 if material == "PAP-2" else None
    if wanted is not None:
        candidates = [item for item in rings if item[0] == wanted]
        if candidates:
            ring = tuple(candidates[0][1])
    site_labels, arc_labels = seven_ring_labels(graph) if wanted == 7 else ({}, {})
    h_sites: dict[int, str] = {}
    for atom, data in graph.nodes(data=True):
        if data["element"] != "H":
            continue
        heavy_neighbours = [node for node in graph.neighbors(atom) if graph.nodes[node]["element"] != "H"]
        if len(heavy_neighbours) != 1:
            continue
        parent = heavy_neighbours[0]
        element = graph.nodes[parent]["element"]
        if element == "N":
            h_sites[atom] = "n_h"
        elif element == "C" and wanted == 7:
            h_sites[atom] = f"c_h_{site_labels.get(parent, 'unassigned')}"
        elif element == "C":
            h_sites[atom] = "c_h_equivalent"
    bond_labels: dict[tuple[int, int], str] = {}
    for left, right in graph.edges:
        elements = sorted((graph.nodes[left]["element"], graph.nodes[right]["element"]))
        if elements not in (["C", "N"], ["C", "C"]):
            continue
        prefix = "c_n" if elements == ["C", "N"] else "c_c"
        edge = tuple(sorted((left, right)))
        if wanted == 7:
            label = f"{prefix}_{arc_labels.get(edge, 'unassigned')}_arc"
        elif material == "DAP-2":
            label = f"{prefix}_bridge"
        else:
            label = f"{prefix}_equivalent"
        bond_labels[edge] = label
    fragment.ring = ring
    fragment.h_site_labels = h_sites
    fragment.bond_labels = bond_labels
    return fragment


def build_fragments(
    material: str,
    cif_path: Path,
    lammps_data: Path,
    elements_by_type: list[str],
) -> tuple[list[Fragment], list[Fragment], tuple[str, ...], np.ndarray]:
    crystal = read_mol_crystal(str(cif_path))
    mck_atoms = crystal.to_ase()
    z_of_type = {index + 1: atomic_numbers[symbol] for index, symbol in enumerate(elements_by_type)}
    lammps_atoms = read(
        lammps_data,
        format="lammps-data",
        atom_style="atomic",
        Z_of_type=z_of_type,
    )
    mapping = match_mck_to_lammps(mck_atoms, lammps_atoms)
    reference_cell = np.asarray(lammps_atoms.cell.array, dtype=float)
    reference_positions = np.asarray(lammps_atoms.positions, dtype=float)
    all_symbols = tuple(lammps_atoms.get_chemical_symbols())
    site_globals = {
        (record.molecule_index, record.local_index): record.global_index
        for record in crystal.get_site_records()
    }

    a_fragments: list[Fragment] = []
    x_fragments: list[Fragment] = []
    for molecule_index, molecule in enumerate(crystal.molecules):
        molecule_symbols = tuple(molecule.get_chemical_symbols())
        mck_global_indices = np.asarray(
            [site_globals[(molecule_index, local)] for local in range(len(molecule))],
            dtype=int,
        )
        molecule_indices = mapping[mck_global_indices]
        graph = molecule.get_graph()
        nx.set_node_attributes(
            graph, {index: symbol for index, symbol in enumerate(molecule_symbols)}, "element"
        )
        if counts(molecule_symbols) == A_FORMULAS[material]:
            edges = tuple(tuple(sorted(edge)) for edge in graph.edges)
            local_positions = unwrap_fragment(reference_positions[molecule_indices], reference_cell, edges)
            fragment = Fragment(
                indices=np.asarray(molecule_indices, dtype=int),
                symbols=molecule_symbols,
                edges=edges,
                reference_positions=local_positions,
            )
            a_fragments.append(annotate_a_fragment(fragment, material, molecule))
        else:
            non_k = [index for index, symbol in enumerate(molecule_symbols) if symbol != "K"]
            covalent = graph.subgraph(non_k).copy()
            for component in nx.connected_components(covalent):
                local = sorted(component)
                component_symbols = tuple(molecule_symbols[index] for index in local)
                if counts(component_symbols) != X_FORMULA:
                    continue
                reverse = {old: new for new, old in enumerate(local)}
                edges = tuple(
                    tuple(sorted((reverse[left], reverse[right])))
                    for left, right in covalent.subgraph(local).edges
                )
                indices = np.asarray([molecule_indices[index] for index in local], dtype=int)
                local_positions = unwrap_fragment(reference_positions[indices], reference_cell, edges)
                x_fragments.append(
                    Fragment(
                        indices=indices,
                        symbols=component_symbols,
                        edges=edges,
                        reference_positions=local_positions,
                    )
                )
    if len(a_fragments) != 192 or len(x_fragments) != 576:
        raise ValueError(
            f"{material}: expected 192 A and 576 ClO4, got "
            f"{len(a_fragments)} and {len(x_fragments)}"
        )
    return a_fragments, x_fragments, all_symbols, reference_cell


def fragment_batch(fragments: list[Fragment]) -> FragmentBatch:
    """Compile fixed MolCrysKit fragment graphs for vectorized frame analysis."""
    atom_counts = {len(fragment.indices) for fragment in fragments}
    if len(atom_counts) != 1:
        raise ValueError("fragment batch contains unequal atom counts")
    atom_count = atom_counts.pop()
    parents = np.full((len(fragments), atom_count), -1, dtype=int)
    depths = np.full_like(parents, -1)
    h_queries_raw: dict[str, list[tuple[int, int]]] = defaultdict(list)
    bond_queries_raw: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    for molecule_index, fragment in enumerate(fragments):
        adjacency: dict[int, list[int]] = defaultdict(list)
        for left, right in fragment.edges:
            adjacency[left].append(right)
            adjacency[right].append(left)
        parents[molecule_index, 0] = 0
        depths[molecule_index, 0] = 0
        queue: deque[int] = deque([0])
        while queue:
            left = queue.popleft()
            for right in adjacency[left]:
                if depths[molecule_index, right] >= 0:
                    continue
                parents[molecule_index, right] = left
                depths[molecule_index, right] = depths[molecule_index, left] + 1
                queue.append(right)
        if np.any(depths[molecule_index] < 0):
            raise ValueError("fragment graph is disconnected")
        for local_index, label in (fragment.h_site_labels or {}).items():
            h_queries_raw[label].append((molecule_index, local_index))
        for (left, right), label in (fragment.bond_labels or {}).items():
            bond_queries_raw[label].append((molecule_index, left, right))

    heavy = [
        np.flatnonzero(np.asarray(fragment.symbols) != "H") for fragment in fragments
    ]
    if len({len(indices) for indices in heavy}) != 1:
        raise ValueError("fragment batch contains unequal heavy-atom counts")
    ring_values = [fragment.ring for fragment in fragments]
    if all(ring is None for ring in ring_values):
        ring_indices = None
    elif any(ring is None for ring in ring_values):
        raise ValueError("fragment batch mixes ring and non-ring molecules")
    else:
        ring_indices = np.asarray(ring_values, dtype=int)

    return FragmentBatch(
        indices=np.stack([fragment.indices for fragment in fragments]),
        parents=parents,
        depths=depths,
        reference_positions=np.stack(
            [fragment.reference_positions for fragment in fragments]
        ),
        masses=np.asarray(
            [
                [atomic_masses[atomic_numbers[symbol]] for symbol in fragment.symbols]
                for fragment in fragments
            ],
            dtype=float,
        ),
        heavy_indices=np.stack(heavy),
        ring_indices=ring_indices,
        h_queries={
            label: (
                np.asarray([item[0] for item in values], dtype=int),
                np.asarray([item[1] for item in values], dtype=int),
            )
            for label, values in h_queries_raw.items()
        },
        bond_queries={
            label: (
                np.asarray([item[0] for item in values], dtype=int),
                np.asarray([item[1] for item in values], dtype=int),
                np.asarray([item[2] for item in values], dtype=int),
            )
            for label, values in bond_queries_raw.items()
        },
    )


def unwrap_batch(
    positions: np.ndarray, cell: np.ndarray, batch: FragmentBatch
) -> np.ndarray:
    """Unwrap all same-role fragments through their fixed topology graphs."""
    wrapped = positions[batch.indices]
    result = np.full_like(wrapped, np.nan)
    result[:, 0] = wrapped[:, 0]
    inv_cell = np.linalg.inv(cell)
    for depth in range(1, int(np.max(batch.depths)) + 1):
        molecule, local = np.nonzero(batch.depths == depth)
        parent = batch.parents[molecule, local]
        delta_fractional = (
            wrapped[molecule, local] - wrapped[molecule, parent]
        ) @ inv_cell
        delta_fractional -= np.rint(delta_fractional)
        result[molecule, local] = (
            result[molecule, parent] + delta_fractional @ cell
        )
    if not np.isfinite(result).all():
        raise ValueError("batched fragment unwrapping failed")
    return result


def batch_centers(
    frame: DumpFrame, batch: FragmentBatch
) -> tuple[np.ndarray, np.ndarray]:
    xyz = unwrap_batch(frame.positions, frame.cell, batch)
    centers = xyz.mean(axis=1)
    inv_cell = np.linalg.inv(frame.cell)
    fractional = centers @ inv_cell
    centers = (fractional - np.floor(fractional)) @ frame.cell
    return centers, xyz


def batch_a_features(
    xyz: np.ndarray, batch: FragmentBatch
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return moments, axes, anisotropy, Rg, aligned RMSD, and ring Q."""
    masses = batch.masses
    center = np.sum(masses[:, :, None] * xyz, axis=1) / masses.sum(axis=1)[:, None]
    shifted = xyz - center[:, None, :]
    radial = np.sum(shifted * shifted, axis=2)
    tensor = (
        np.eye(3)[None, :, :] * np.sum(masses * radial, axis=1)[:, None, None]
        - np.einsum("mn,mni,mnj->mij", masses, shifted, shifted)
    )
    moments, axes = np.linalg.eigh(tensor)
    moments = np.maximum(moments, 0.0)
    denominator = np.sum(moments, axis=1) ** 2
    anisotropy = np.divide(
        1.5 * np.sum((moments - moments.mean(axis=1)[:, None]) ** 2, axis=1),
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    radius_gyration = np.sqrt(
        np.sum(masses * radial, axis=1) / masses.sum(axis=1)
    )

    molecule = np.arange(len(xyz))[:, None]
    mobile = xyz[molecule, batch.heavy_indices]
    target = batch.reference_positions[molecule, batch.heavy_indices]
    mobile = mobile - mobile.mean(axis=1)[:, None, :]
    target = target - target.mean(axis=1)[:, None, :]
    covariance = np.einsum("mni,mnj->mij", mobile, target)
    left, _, right_t = np.linalg.svd(covariance)
    rotation = left @ right_t
    reflected = np.linalg.det(rotation) < 0
    left[reflected, :, -1] *= -1
    rotation = left @ right_t
    difference = mobile @ rotation - target
    rmsd = np.sqrt(np.mean(np.sum(difference * difference, axis=2), axis=1))

    if batch.ring_indices is None:
        ring_q = np.full(len(xyz), np.nan)
    else:
        ring = xyz[molecule, batch.ring_indices]
        ring = ring - ring.mean(axis=1)[:, None, :]
        count = ring.shape[1]
        index = np.arange(count)
        r1 = np.einsum(
            "n,mni->mi", np.sin(2.0 * np.pi * index / count), ring
        )
        r2 = np.einsum(
            "n,mni->mi", np.cos(2.0 * np.pi * index / count), ring
        )
        normal = np.cross(r1, r2)
        normal_norm = np.linalg.norm(normal, axis=1)
        unit = np.divide(
            normal,
            normal_norm[:, None],
            out=np.full_like(normal, np.nan),
            where=normal_norm[:, None] > 1e-12,
        )
        height = np.einsum("mni,mi->mn", ring, unit)
        ring_q = np.sqrt(np.sum(height * height, axis=1))
    return moments, axes, anisotropy, radius_gyration, rmsd, ring_q



def periodic_centers(
    frame: DumpFrame, fragments: list[Fragment]
) -> tuple[np.ndarray, list[np.ndarray]]:
    centers = []
    unwrapped = []
    inv_cell = np.linalg.inv(frame.cell)
    for fragment in fragments:
        xyz = unwrap_fragment(frame.positions[fragment.indices], frame.cell, fragment.edges)
        center = xyz.mean(axis=0)
        fractional = center @ inv_cell
        center = (fractional - np.floor(fractional)) @ frame.cell
        centers.append(center)
        unwrapped.append(xyz)
    return np.asarray(centers), unwrapped


def shell_features(
    a_centers: np.ndarray,
    x_centers: np.ndarray,
    cell: np.ndarray,
    cutoff: float,
    score_shapes: bool,
) -> tuple[dict[str, float], list[np.ndarray]]:
    inv_cell = np.linalg.inv(cell)
    delta_frac = (x_centers[None, :, :] - a_centers[:, None, :]) @ inv_cell
    delta_frac -= np.rint(delta_frac)
    vectors = delta_frac @ cell
    distances = np.linalg.norm(vectors, axis=2)
    nearest = np.argpartition(distances, 12, axis=1)[:, :12]
    rows = np.arange(len(a_centers))[:, None]
    selected_vectors = vectors[rows, nearest]
    selected_distances = distances[rows, nearest]
    ordered_distances = np.sort(distances, axis=1)
    cn = np.sum(distances <= cutoff, axis=1)
    radial_mean = selected_distances.mean(axis=1)
    radial_cv = selected_distances.std(axis=1) / radial_mean
    offsets = np.linalg.norm(selected_vectors.mean(axis=1), axis=1) / radial_mean
    angular_rmsd = []
    cuboctahedron = []
    if score_shapes:
        for shell in selected_vectors:
            score = angular_rmsd_vs_ideals(shell, center=np.zeros(3))["best_match"]
            angular_rmsd.append(float(score["angular_rmsd"]) if score else np.nan)
            cuboctahedron.append(bool(score and score["name"] == "cuboctahedron"))
    payload = {
        "cage_cn_mean": float(np.mean(cn)),
        "cage_cn12_fraction": float(np.mean(cn == 12)),
        "cage_radius_A": float(np.mean(radial_mean)),
        "cage_d12_A": float(np.mean(ordered_distances[:, 11])),
        "cage_d13_A": float(np.mean(ordered_distances[:, 12])),
        "cage_d13_minus_d12_A": float(
            np.mean(ordered_distances[:, 12] - ordered_distances[:, 11])
        ),
        "cage_radial_cv": float(np.mean(radial_cv)),
        "cage_center_offset_fraction": float(np.mean(offsets)),
        "cage_angular_rmsd_deg": (
            float(np.nanmean(angular_rmsd)) if angular_rmsd else np.nan
        ),
        "cage_cuboctahedron_fraction": (
            float(np.mean(cuboctahedron)) if cuboctahedron else np.nan
        ),
    }
    return payload, [np.asarray(shell) for shell in selected_vectors]


def representative_shell(shells: list[np.ndarray]) -> tuple[np.ndarray, dict[str, float]]:
    """Select the shell nearest the median radial and angular descriptors."""
    descriptors = []
    for shell in shells:
        radii = np.linalg.norm(shell, axis=1)
        radial_mean = float(np.mean(radii))
        score = angular_rmsd_vs_ideals(shell, center=np.zeros(3))["best_match"]
        descriptors.append(
            [
                float(np.std(radii) / radial_mean),
                float(np.linalg.norm(np.mean(shell, axis=0)) / radial_mean),
                float(score["angular_rmsd"]) if score else np.nan,
            ]
        )
    values = np.asarray(descriptors, dtype=float)
    center = np.nanmedian(values, axis=0)
    scale = np.nanmedian(np.abs(values - center), axis=0)
    scale = np.where(scale > 1e-12, scale, np.nanstd(values, axis=0))
    scale = np.where(scale > 1e-12, scale, 1.0)
    distance = np.nansum(((values - center) / scale) ** 2, axis=1)
    index = int(np.nanargmin(distance))
    return shells[index], {
        "shell_index": index,
        "radial_cv": float(values[index, 0]),
        "center_offset_fraction": float(values[index, 1]),
        "angular_rmsd_deg": float(values[index, 2]),
    }


def shell_geometry(shell: np.ndarray) -> dict[str, float | list[float]]:
    """Convex-hull and rank diagnostics for one explicit A--X12 shell."""
    hull = ConvexHull(shell)
    centered = shell - shell.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    return {
        "convex_hull_volume_A3": float(hull.volume),
        "convex_hull_area_A2": float(hull.area),
        "planarity_ratio_s3_over_s1": float(singular[-1] / singular[0]),
        "selected_neighbor_distances_A": sorted(
            np.linalg.norm(shell, axis=1).astype(float).tolist()
        ),
    }


def interval_stride(interval_fs: float, base_interval_fs: float, name: str) -> int:
    ratio = interval_fs / base_interval_fs
    rounded = int(round(ratio))
    if rounded < 1 or not np.isclose(ratio, rounded, rtol=0.0, atol=1e-9):
        raise ValueError(
            f"{name}={interval_fs:g} fs must be a positive integer multiple "
            f"of {base_interval_fs:g} fs"
        )
    return rounded


def orientation_correlation(axes: np.ndarray, max_lag_frames: int) -> np.ndarray:
    """Compute P2 orientational correlation exactly via tensor FFT."""
    if axes.ndim != 3 or axes.shape[2] != 3:
        raise ValueError("axes must have shape (frames, molecules, 3)")
    max_lag_frames = min(max_lag_frames, len(axes) - 1)
    if max_lag_frames < 0:
        raise ValueError("orientation series is empty")
    fft_size = 1 << (2 * len(axes) - 1).bit_length()
    autocorrelation_sum = np.zeros(max_lag_frames + 1, dtype=float)
    for left in range(3):
        for right in range(3):
            series = axes[:, :, left] * axes[:, :, right]
            spectrum = np.fft.rfft(series, n=fft_size, axis=0)
            autocorrelation = np.fft.irfft(
                spectrum.conjugate() * spectrum, n=fft_size, axis=0
            )[: max_lag_frames + 1]
            autocorrelation_sum += autocorrelation.sum(axis=1)
    origins = (len(axes) - np.arange(max_lag_frames + 1)) * axes.shape[1]
    dot_squared = autocorrelation_sum / origins
    return 0.5 * (3.0 * dot_squared - 1.0)


def thermo_blocks(
    path: Path,
    material: str,
    seed: int,
    timestep_fs: float,
    equilibration_ps: float,
    production_ps: float,
    block_ps: float,
) -> list[dict]:
    """Summarize equilibration blocks and the full production reference."""
    thermo = pd.read_csv(path)
    thermo["time_ps"] = thermo["step"] * timestep_fs * 1e-3
    expected_end = equilibration_ps + production_ps
    if float(thermo["time_ps"].max()) + 1e-9 < expected_end:
        raise ValueError(
            f"{path}: ends at {thermo['time_ps'].max():g} ps, expected {expected_end:g}"
        )
    metrics = [
        "temperature_K",
        "pressure_bar",
        "volume_A3",
        "density_g_cm3",
        "total_energy_eV",
        "maximum_force_eV_A",
    ]
    windows: list[tuple[str, int, float, float, pd.DataFrame]] = []
    block_count = int(math.ceil(equilibration_ps / block_ps))
    for index in range(block_count):
        start = index * block_ps
        stop = min((index + 1) * block_ps, equilibration_ps)
        selected = thermo[
            (thermo["time_ps"] >= start)
            & (
                (thermo["time_ps"] < stop)
                if stop < equilibration_ps
                else (thermo["time_ps"] <= stop)
            )
        ]
        windows.append(("equilibration", index, start, stop, selected))
    production = thermo[
        (thermo["time_ps"] >= equilibration_ps)
        & (thermo["time_ps"] <= expected_end)
    ]
    windows.append(
        ("production_reference", -1, equilibration_ps, expected_end, production)
    )

    rows: list[dict] = []
    for phase, index, start, stop, selected in windows:
        if selected.empty:
            raise ValueError(f"{path}: empty thermo window {start:g}--{stop:g} ps")
        row: dict[str, float | int | str] = {
            "material": material,
            "seed": seed,
            "phase": phase,
            "block": index,
            "start_ps": start,
            "stop_ps": stop,
            "observations": len(selected),
        }
        time = selected["time_ps"].to_numpy(dtype=float)
        for metric in metrics:
            values = selected[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1))
            row[f"{metric}_slope_per_ps"] = (
                float(np.polyfit(time, values, 1)[0]) if len(values) > 1 else np.nan
            )
        rows.append(row)
    return rows


def nearest_oxygen_distances(
    frame: DumpFrame,
    oxygen_indices: np.ndarray,
    query_positions: np.ndarray,
) -> np.ndarray:
    oxygen = frame.positions[oxygen_indices]
    translations = np.asarray(list(product((-1, 0, 1), repeat=3)), dtype=float) @ frame.cell
    images = (oxygen[:, None, :] + translations[None, :, :]).reshape(-1, 3)
    tree = cKDTree(images)
    distances, _ = tree.query(query_positions, k=1)
    return np.asarray(distances, dtype=float)



def summarize_seed_rows(
    frame_rows: pd.DataFrame,
    rotation: pd.DataFrame,
    primary_interval_fs: float,
) -> pd.DataFrame:
    numeric = [
        column
        for column in frame_rows.columns
        if column not in {"material", "seed", "timestep", "time_ps"}
        and pd.api.types.is_numeric_dtype(frame_rows[column])
    ]
    seed = frame_rows.groupby(["material", "seed"], as_index=False)[numeric].mean()
    primary = rotation[
        np.isclose(rotation["sampling_interval_fs"], primary_interval_fs)
    ]
    c2_rows = []
    for (material, seed_value), group in primary.groupby(["material", "seed"]):
        ordered = group.sort_values("lag_ps")
        index_10 = (ordered["lag_ps"] - 10.0).abs().idxmin()
        c2_rows.append(
            {
                "material": material,
                "seed": seed_value,
                "rotation_c2_10ps": float(ordered.loc[index_10, "c2"]),
                "rotation_c2_end": float(ordered.iloc[-1]["c2"]),
                "rotation_c2_end_lag_ps": float(ordered.iloc[-1]["lag_ps"]),
            }
        )
    seed = seed.merge(pd.DataFrame(c2_rows), on=["material", "seed"], how="left")
    rows = []
    for material, group in seed.groupby("material"):
        row: dict[str, float | int | str] = {
            "material": material,
            "replicas": len(group),
        }
        for column in [item for item in seed.columns if item not in {"material", "seed"}]:
            row[column] = float(group[column].mean())
            row[f"{column}_between_seed_std"] = float(group[column].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if args.max_frames < 0:
        raise ValueError("max-frames must be >= 0")
    positive = [
        args.timestep_fs,
        args.dump_interval_steps,
        args.equilibration_ps,
        args.production_ps,
        args.analysis_interval_fs,
        args.orientation_interval_fs,
        args.shape_interval_fs,
        args.contact_interval_fs,
        args.max_lag_ps,
        args.blocks,
        args.block_c2_lag_ps,
        args.equilibration_block_ps,
        args.a_x_cutoff,
        args.contact_cutoff,
        args.cshm_random_inits,
        args.cshm_max_iter,
    ]
    if any(value <= 0 for value in positive):
        raise ValueError("time, count, and distance controls must all be positive")
    if args.max_lag_ps > args.production_ps / 4.0 + 1e-12:
        raise ValueError("max-lag-ps cannot exceed one quarter of production-ps")

    base_interval_fs = args.timestep_fs * args.dump_interval_steps
    orientation_stride = interval_stride(
        args.orientation_interval_fs, base_interval_fs, "orientation-interval-fs"
    )
    analysis_stride = interval_stride(
        args.analysis_interval_fs, base_interval_fs, "analysis-interval-fs"
    )
    shape_stride = interval_stride(
        args.shape_interval_fs, base_interval_fs, "shape-interval-fs"
    )
    contact_stride = interval_stride(
        args.contact_interval_fs, base_interval_fs, "contact-interval-fs"
    )
    if analysis_stride % orientation_stride:
        raise ValueError("analysis-interval-fs must be a multiple of orientation-interval-fs")
    if shape_stride % analysis_stride or contact_stride % analysis_stride:
        raise ValueError(
            "shape/contact intervals must be multiples of analysis-interval-fs"
        )
    sampling_strides = {
        float(interval): interval_stride(
            float(interval), args.orientation_interval_fs, "sampling-intervals-fs"
        )
        for interval in args.sampling_intervals_fs
    }
    primary_interval_fs = min(sampling_strides)
    production_start_step = int(
        round(args.equilibration_ps * 1000.0 / args.timestep_fs)
    )
    production_end_step = int(
        round(
            (args.equilibration_ps + args.production_ps)
            * 1000.0
            / args.timestep_fs
        )
    )
    if production_start_step % args.dump_interval_steps:
        raise ValueError("equilibration boundary must coincide with a dump frame")
    if production_end_step % args.dump_interval_steps:
        raise ValueError("production endpoint must coincide with a dump frame")

    root = Path(args.root).resolve()
    runtime = resolve(root, args.runtime_root)
    manifest_path = resolve(root, args.structures_manifest)
    manifest = json.loads(manifest_path.read_text())
    outputs = resolve(root, args.outputs_dir)
    outputs.mkdir(parents=True, exist_ok=True)

    static_rows: list[dict] = []
    frame_rows: list[dict] = []
    site_rows: list[dict] = []
    bond_rows: list[dict] = []
    rotation_rows: list[dict] = []
    sampling_rows: list[dict] = []
    block_rows: list[dict] = []
    equilibration_rows: list[dict] = []
    validation: list[dict] = []

    for material in args.materials:
        item = manifest["materials"][material]
        elements_by_type = list(item["elements_by_lammps_type"])
        a_fragments, x_fragments, expected_symbols, _reference_cell = build_fragments(
            material,
            Path(item["supercell_cif"]),
            Path(item["lammps_data"]),
            elements_by_type,
        )
        a_batch = fragment_batch(a_fragments)
        x_batch = fragment_batch(x_fragments)
        type_by_symbol = {
            symbol: index + 1 for index, symbol in enumerate(elements_by_type)
        }
        expected_types = np.asarray(
            [type_by_symbol[symbol] for symbol in expected_symbols], dtype=int
        )

        reference_inertia = []
        reference_anisotropy = []
        reference_rg = []
        reference_q = []
        for fragment in a_fragments:
            values, _, anisotropy, rg = inertia_features(
                fragment.reference_positions, fragment.symbols
            )
            reference_inertia.append(values)
            reference_anisotropy.append(anisotropy)
            reference_rg.append(rg)
            if fragment.ring is not None:
                reference_q.append(
                    cp_total_amplitude(fragment.reference_positions, fragment.ring)
                )
        mean_inertia = np.mean(reference_inertia, axis=0)
        gaps = [mean_inertia[1] - mean_inertia[0], mean_inertia[2] - mean_inertia[1]]
        unique_axis_rank = 0 if gaps[0] >= gaps[1] else 2
        static_rows.append(
            {
                "material": material,
                "a_formula": "".join(
                    f"{element}{number if number != 1 else ''}"
                    for element, number in sorted(A_FORMULAS[material].items())
                ),
                "a_molecules": len(a_fragments),
                "a_atoms": len(a_fragments[0].indices),
                "ring_size": len(a_fragments[0].ring) if a_fragments[0].ring else np.nan,
                "moment_I1_amu_A2": float(mean_inertia[0]),
                "moment_I2_amu_A2": float(mean_inertia[1]),
                "moment_I3_amu_A2": float(mean_inertia[2]),
                "I1_over_I3": float(mean_inertia[0] / mean_inertia[2]),
                "I2_over_I3": float(mean_inertia[1] / mean_inertia[2]),
                "inertia_anisotropy": float(np.mean(reference_anisotropy)),
                "radius_gyration_A": float(np.mean(reference_rg)),
                "ring_Q_A": float(np.mean(reference_q)) if reference_q else np.nan,
                "orientation_axis_rank": unique_axis_rank + 1,
                "orientation_axis_definition": (
                    "principal inertia axis separated by the larger adjacent eigenvalue gap"
                ),
                "mck_topology_source": str(item["supercell_cif"]),
                "ordered_realization": str(item["ordered_cif"]),
                "structure_sanity_status": item["full_sanity_status"],
            }
        )

        oxygen_indices = np.asarray(
            [
                fragment.indices[index]
                for fragment in x_fragments
                for index, symbol in enumerate(fragment.symbols)
                if symbol == "O"
            ],
            dtype=int,
        )
        query_labels = []
        query_molecules = []
        query_locals = []
        for label in sorted(a_batch.h_queries):
            molecules, locals_ = a_batch.h_queries[label]
            query_labels.extend([label] * len(molecules))
            query_molecules.extend(molecules.tolist())
            query_locals.extend(locals_.tolist())
        query_labels_array = np.asarray(query_labels)
        query_molecules_array = np.asarray(query_molecules, dtype=int)
        query_locals_array = np.asarray(query_locals, dtype=int)

        for seed in args.seeds:
            relative_dump = args.trajectory_template.format(
                material=material, seed=seed
            )
            relative_thermo = args.thermo_template.format(
                material=material, seed=seed
            )
            dump = runtime / relative_dump
            thermo = runtime / relative_thermo
            equilibration_rows.extend(
                thermo_blocks(
                    thermo,
                    material,
                    seed,
                    args.timestep_fs,
                    args.equilibration_ps,
                    args.production_ps,
                    args.equilibration_block_ps,
                )
            )

            axes_over_time: list[np.ndarray] = []
            fast_seed_rows: list[dict] = []
            seed_frame_rows: list[dict] = []
            processed_full = 0
            last_shells: list[np.ndarray] = []
            last_time_ps = np.nan
            type_checked = False

            for frame in iter_lammps_dump(dump):
                if not type_checked:
                    if not np.array_equal(frame.atom_types, expected_types):
                        raise ValueError(
                            f"{dump}: id-sorted LAMMPS types differ from structure manifest"
                        )
                    type_checked = True
                if frame.timestep < production_start_step:
                    continue
                if frame.timestep > production_end_step:
                    break
                relative_step = frame.timestep - production_start_step
                if relative_step % args.dump_interval_steps:
                    raise ValueError(
                        f"{dump}: step {frame.timestep} is off the declared dump grid"
                    )
                relative_frame = relative_step // args.dump_interval_steps
                if relative_frame % orientation_stride:
                    continue

                time_ps = frame.timestep * args.timestep_fs * 1e-3
                a_centers, a_xyz = batch_centers(frame, a_batch)
                (
                    inertia_values,
                    inertia_axes,
                    inertia_anisotropy,
                    rg_values,
                    rmsd_values,
                    q_values,
                ) = batch_a_features(a_xyz, a_batch)
                axes = inertia_axes[:, :, unique_axis_rank]
                axes_over_time.append(axes)
                fast_row = {
                    "material": material,
                    "seed": seed,
                    "timestep": frame.timestep,
                    "time_ps": time_ps,
                    "moment_I1_amu_A2": float(np.mean(inertia_values[:, 0])),
                    "moment_I2_amu_A2": float(np.mean(inertia_values[:, 1])),
                    "moment_I3_amu_A2": float(np.mean(inertia_values[:, 2])),
                    "moment_I1_molecule_std_amu_A2": float(np.std(inertia_values[:, 0])),
                    "moment_I2_molecule_std_amu_A2": float(np.std(inertia_values[:, 1])),
                    "moment_I3_molecule_std_amu_A2": float(np.std(inertia_values[:, 2])),
                    "inertia_anisotropy": float(np.mean(inertia_anisotropy)),
                    "radius_gyration_A": float(np.mean(rg_values)),
                    "conformational_rmsd_A": float(np.mean(rmsd_values)),
                    "ring_Q_A": (
                        float(np.nanmean(q_values))
                        if a_batch.ring_indices is not None
                        else np.nan
                    ),
                }
                fast_seed_rows.append(fast_row)
                if relative_frame % analysis_stride:
                    continue

                x_centers, _ = batch_centers(frame, x_batch)
                score_shapes = relative_frame % shape_stride == 0
                cage, shells = shell_features(
                    a_centers,
                    x_centers,
                    frame.cell,
                    args.a_x_cutoff,
                    score_shapes=score_shapes,
                )
                last_shells = shells
                last_time_ps = time_ps
                row = {
                    **fast_row,
                    "cell_volume_A3": float(abs(np.linalg.det(frame.cell))),
                    **cage,
                }
                frame_rows.append(row)
                seed_frame_rows.append(row)
                processed_full += 1

                if (
                    len(query_molecules_array)
                    and relative_frame % contact_stride == 0
                ):
                    query_positions = a_xyz[
                        query_molecules_array, query_locals_array
                    ]
                    h_o = nearest_oxygen_distances(
                        frame, oxygen_indices, query_positions
                    )
                    for label in sorted(set(query_labels)):
                        values = h_o[query_labels_array == label]
                        site_rows.append(
                            {
                                "material": material,
                                "seed": seed,
                                "timestep": frame.timestep,
                                "time_ps": time_ps,
                                "site": label,
                                "observations": len(values),
                                "mean_nearest_O_A": float(np.mean(values)),
                                "q10_nearest_O_A": float(np.quantile(values, 0.10)),
                                "minimum_nearest_O_A": float(np.min(values)),
                                "close_contact_fraction": float(
                                    np.mean(values <= args.contact_cutoff)
                                ),
                            }
                        )
                for label, (molecules, left, right) in a_batch.bond_queries.items():
                    values = np.linalg.norm(
                        a_xyz[molecules, left] - a_xyz[molecules, right], axis=1
                    )
                    bond_rows.append(
                        {
                            "material": material,
                            "seed": seed,
                            "timestep": frame.timestep,
                            "time_ps": time_ps,
                            "bond_class": label,
                            "observations": len(values),
                            "mean_length_A": float(np.mean(values)),
                            "std_length_A": float(np.std(values)),
                            "q95_length_A": float(np.quantile(values, 0.95)),
                            "maximum_length_A": float(np.max(values)),
                        }
                    )
                if args.max_frames and processed_full >= args.max_frames:
                    break

            if not axes_over_time or not seed_frame_rows:
                raise ValueError(f"{dump}: no production frames selected")
            axes_array = np.asarray(axes_over_time)
            fast = pd.DataFrame(fast_seed_rows)
            seed_frames = pd.DataFrame(seed_frame_rows)
            fast_numeric = [
                column
                for column in fast.columns
                if column not in {"material", "seed", "timestep", "time_ps"}
            ]

            for interval_fs, stride in sorted(sampling_strides.items()):
                sampled_axes = axes_array[::stride]
                sampled_fast = fast.iloc[::stride]
                requested_lag_frames = int(
                    round(args.max_lag_ps / (interval_fs * 1e-3))
                )
                c2 = orientation_correlation(sampled_axes, requested_lag_frames)
                lag_ps = np.arange(len(c2)) * interval_fs * 1e-3
                for lag_frame, (lag, value) in enumerate(zip(lag_ps, c2)):
                    rotation_rows.append(
                        {
                            "material": material,
                            "seed": seed,
                            "sampling_interval_fs": interval_fs,
                            "lag_frames": lag_frame,
                            "lag_ps": float(lag),
                            "origins": len(sampled_axes) - lag_frame,
                            "c2": float(value),
                        }
                    )
                convergence = {
                    "material": material,
                    "seed": seed,
                    "sampling_interval_fs": interval_fs,
                    "observations": len(sampled_fast),
                    "actual_max_lag_ps": float(lag_ps[-1]),
                    "rotation_c2_end": float(c2[-1]),
                }
                index_10 = int(np.argmin(np.abs(lag_ps - 10.0)))
                convergence["rotation_c2_10ps"] = float(c2[index_10])
                for column in fast_numeric:
                    convergence[column] = float(sampled_fast[column].mean())
                sampling_rows.append(convergence)

            block_width_ps = args.production_ps / args.blocks
            for block_index in range(args.blocks):
                start_ps = args.equilibration_ps + block_index * block_width_ps
                stop_ps = start_ps + block_width_ps
                if block_index == args.blocks - 1:
                    fast_mask = fast["time_ps"].between(start_ps, stop_ps)
                    frame_mask = seed_frames["time_ps"].between(start_ps, stop_ps)
                else:
                    fast_mask = (fast["time_ps"] >= start_ps) & (
                        fast["time_ps"] < stop_ps
                    )
                    frame_mask = (seed_frames["time_ps"] >= start_ps) & (
                        seed_frames["time_ps"] < stop_ps
                    )
                selected_fast = fast.loc[fast_mask]
                selected_frames = seed_frames.loc[frame_mask]
                if selected_fast.empty or selected_frames.empty:
                    continue
                block = {
                    "material": material,
                    "seed": seed,
                    "block": block_index,
                    "start_ps": start_ps,
                    "stop_ps": stop_ps,
                    "orientation_observations": len(selected_fast),
                    "full_descriptor_observations": len(selected_frames),
                }
                for column in fast_numeric:
                    block[column] = float(selected_fast[column].mean())
                for column in selected_frames.columns:
                    if column.startswith(("cell_", "cage_")):
                        block[column] = float(selected_frames[column].mean())
                selected_axes = axes_array[fast_mask.to_numpy()]
                block_lag_frames = int(
                    round(
                        args.block_c2_lag_ps
                        / (args.orientation_interval_fs * 1e-3)
                    )
                )
                block_c2 = orientation_correlation(selected_axes, block_lag_frames)
                block["rotation_c2"] = float(block_c2[-1])
                block["rotation_lag_ps"] = (
                    len(block_c2) - 1
                ) * args.orientation_interval_fs * 1e-3
                block_rows.append(block)

            median_shell, shell_descriptor = representative_shell(last_shells)
            shape = classify_shell(
                median_shell,
                center=np.zeros(3),
                cn=12,
                n_random_inits=args.cshm_random_inits,
                max_iter=args.cshm_max_iter,
                max_strip=0,
                top_k=3,
                include_topology=False,
            )
            validation.append(
                {
                    "material": material,
                    "seed": seed,
                    "source_frame_time_ps": float(last_time_ps),
                    "source_frame": (
                        "final selected production frame; shell nearest the "
                        "within-frame multivariate median"
                    ),
                    "center": "A-site all-atom geometric centroid",
                    "ligand": "ClO4 all-atom geometric centroid",
                    "hard_cutoff_A": args.a_x_cutoff,
                    "selected_neighbor_count": 12,
                    "neighbor_rule": (
                        "12 nearest periodic ClO4 centroids; hard-cutoff CN is "
                        "reported separately and does not define the shell"
                    ),
                    "representative_descriptor": shell_descriptor,
                    **shell_geometry(median_shell),
                    "mck_cshm": shape,
                    "mck_topology_source": str(item["supercell_cif"]),
                    "structure_sanity_report": item["full_sanity_report"],
                }
            )
            print(
                f"{material} seed {seed}: {len(fast)} orientation frames, "
                f"{len(seed_frames)} full descriptor frames",
                flush=True,
            )

    static = pd.DataFrame(static_rows)
    frames = pd.DataFrame(frame_rows)
    sites = pd.DataFrame(site_rows)
    bonds = pd.DataFrame(bond_rows)
    rotation = pd.DataFrame(rotation_rows)
    sampling = pd.DataFrame(sampling_rows)
    blocks = pd.DataFrame(block_rows)
    equilibration = pd.DataFrame(equilibration_rows)
    summary = summarize_seed_rows(frames, rotation, primary_interval_fs)

    static.to_csv(outputs / "a_site_static.csv", index=False)
    frames.to_csv(outputs / "a_site_npt_frames.csv", index=False)
    summary.to_csv(outputs / "a_site_npt_summary.csv", index=False)
    sites.to_csv(outputs / "a_site_contacts.csv", index=False)
    bonds.to_csv(outputs / "a_site_bond_geometry.csv", index=False)
    rotation.to_csv(outputs / "a_site_rotation.csv", index=False)
    sampling.to_csv(outputs / "a_site_sampling_convergence.csv", index=False)
    blocks.to_csv(outputs / "a_site_block_convergence.csv", index=False)
    equilibration.to_csv(outputs / "a_site_equilibration.csv", index=False)
    (outputs / "a_site_polyhedra_validation.json").write_text(
        json.dumps(
            {
                "analysis": "MolCrysKit molecular-centroid A--X12 polyhedra",
                "ensemble": (
                    "one ordered realization per structure; three independent "
                    "zero-shot NPT replicas per material"
                ),
                "coordinate_transport": (
                    "id-sorted restricted-triclinic LAMMPS dump reader; "
                    "MolCrysKit topology only; no trajectory bond inference"
                ),
                "structure_manifest": str(manifest_path),
                "parameters": {
                    "timestep_fs": args.timestep_fs,
                    "dump_interval_steps": args.dump_interval_steps,
                    "equilibration_ps": args.equilibration_ps,
                    "production_ps": args.production_ps,
                    "analysis_interval_fs": args.analysis_interval_fs,
                    "orientation_interval_fs": args.orientation_interval_fs,
                    "sampling_intervals_fs": sorted(sampling_strides),
                    "shape_interval_fs": args.shape_interval_fs,
                    "contact_interval_fs": args.contact_interval_fs,
                    "max_lag_ps": args.max_lag_ps,
                    "blocks": args.blocks,
                    "block_c2_lag_ps": args.block_c2_lag_ps,
                    "a_x_cutoff_A": args.a_x_cutoff,
                    "contact_cutoff_A": args.contact_cutoff,
                    "cshm_random_inits": args.cshm_random_inits,
                    "cshm_max_iter": args.cshm_max_iter,
                },
                "records": validation,
            },
            indent=2,
        )
        + "\n"
    )
    print(summary.to_string(index=False))



if __name__ == "__main__":
    main()
