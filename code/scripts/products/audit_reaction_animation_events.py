#!/usr/bin/env python3
"""Build the atom-resolved event table for Heating reaction animations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml
from ase.data import chemical_symbols

ROOT = Path(__file__).resolve().parents[2]
MATTERVIS = ROOT / "algorithm" / "MatterVis"
SCRIPTS = ROOT / "scripts"
for _path in (MATTERVIS, SCRIPTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import networkx as nx  # noqa: E402
from ase.data import atomic_numbers as ASE_ATOMIC_NUMBERS  # noqa: E402
from ase.data import covalent_radii as ASE_COVALENT_RADII  # noqa: E402

from mat_viewer.loader.lammps_batch import index_lammps_dump, read_lammps_frame  # noqa: E402
from pathway_classifier import classify_pathway_details, seven_ring_labels  # noqa: E402
from postprocess_common import split_reaction_side  # noqa: E402
from _lib import legacy_npt300 as nptlib  # noqa: E402


TEMPERATURE_K = 1666
CH_PATHWAYS = {
    "c_h_short_alpha": ("PAP_H2_CH_C2alpha", "C2-α-H → ClO₄⁻"),
    "c_h_long_alpha": ("PAP_H2_CH_C3alpha", "C3-α-H → ClO₄⁻"),
    "c_h_equivalent": None,  # material-specific; resolved via CH_EQUIVALENT below
}
CH_OPERATIONS = {
    "c_h_short_alpha": "H-:C_short_alpha",
    "c_h_long_alpha": "H-:C_long_alpha",
    "c_h_long_beta": "H-:C_long_beta",
    "c_h_equivalent": "H-:C",
}
# Seven-ring arc/position labels emitted by pathway_classifier.seven_ring_labels.
# ``equivalent`` marks materials (DAP-2, PAP-2) whose ring carbons are all
# equivalent C-H donors, so no arc/position label applies and every parent
# carbon is a candidate donor.
CH_DONOR_LABELS = {
    "c_h_short_alpha": "short_alpha",
    "c_h_long_alpha": "long_alpha",
    "c_h_long_beta": "long_beta",
    "c_h_equivalent": "equivalent",
}
# PAP-H2 CH channels are drawn from the PAP-H2 trajectory; DAP-2 and PAP-2 each
# contribute one equivalent C-H channel from their own trajectories.
CH_MATERIALS = {
    "c_h_short_alpha": "PAP-H2",
    "c_h_long_alpha": "PAP-H2",
    "c_h_long_beta": "PAP-H2",
}
# Material-specific equivalent C-H tracks (single class per the channel policy).
CH_EQUIVALENT = {
    "DAP-2": ("DAP_2_CH", "C-H → ClO₄⁻"),
    "PAP-2": ("PAP_2_CH", "C-H → ClO₄⁻"),
}
# Persistence gate matching the NH/CN "500 fs-persistent first exit" convention.
# The si01-10fs variant stores frames every 10 fs, so 500 fs is 50 frames.
CH_PERSISTENCE_FRAMES = 50
CH_BOND_MULTIPLIER = 1.20
ANIMATION_ASE_CUTOFF_MULT = 1.20
PERC_SMILES = "[O][Cl]([O])([O])[O]"
HPERC_SMILES = "[H][O][Cl]([O])([O])[O]"
CH_SEARCH_HALF_WINDOW = 45
CH_SEARCH_HALF_WINDOW_BY_PATHWAY = {
    "c_h_long_beta": 2000,
}
EXPECTED_SIX = {
    "DAP_2_CN",
    "PAP_2_CN",
    "PAP_H2_CN",
    "DAP_2_NH",
    "PAP_2_NH",
    "PAP_H2_NH",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path: Path, parent: Path = ROOT) -> str:
    return os.path.relpath(path, parent)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def parse_ids(text: str) -> list[int]:
    if pd.isna(text):
        return []
    return [int(value) for value in str(text).split(";") if value != ""]


def optional_int(value) -> int | None:
    return None if pd.isna(value) else int(value)


def optional_bool(value) -> bool | None:
    return None if pd.isna(value) else bool(value)


def parse_bonds(text: str) -> list[tuple[int, int, int]]:
    if pd.isna(text):
        return []
    bonds = []
    for item in str(text).split(";"):
        if not item:
            continue
        separator = "," if "," in item else "-"
        left, right, order = item.split(separator)
        bonds.append((int(left), int(right), int(order)))
    return bonds


def molecule_count(species_line: str) -> int:
    _, separator, values = species_line.partition(":")
    if not separator:
        raise ValueError(f"invalid species line: {species_line[:80]!r}")
    fields = values.split()
    if len(fields) % 2:
        raise ValueError("species line does not contain species/count pairs")
    return sum(int(fields[index + 1]) for index in range(0, len(fields), 2))


def read_selected_components(
    timeline_path: Path,
    timesteps: set[int] | None = None,
) -> dict[int, list[dict]]:
    """Read atom-resolved components from a sparse ReacNet timeline CSV."""
    selected: dict[int, list[dict]] = defaultdict(list)
    data = pd.read_csv(timeline_path)
    required = {"Timestep", "Species", "AtomIDs", "BondIDs"}
    if not required.issubset(data.columns):
        raise ValueError(f"molecule timeline lacks columns {sorted(required)}")
    if timesteps is not None:
        data = data[data["Timestep"].isin(timesteps)]
    for row in data.itertuples(index=False):
        selected[int(row.Timestep)].append(
            {
                "species": row.Species,
                "atom_ids": parse_ids(row.AtomIDs),
                "bonds": parse_bonds(row.BondIDs),
            }
        )
    return dict(selected)


def make_sparse_dump(source: Path, target: Path, frame_indices: set[int]) -> dict[int, int]:
    """Copy selected trajectory frames and retain original timesteps."""
    dump = index_lammps_dump(source)
    timesteps = {index: int(dump.records[index].timestep) for index in frame_indices}
    wanted = set(timesteps.values())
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
        raise ValueError(f"sparse dump missed timesteps {sorted(wanted - found)}")
    return timesteps


def run_sparse_reacnet(
    root: Path,
    trajectory: Path,
    seed: int,
    frame_indices: set[int],
    elements: list[str],
    material: str = "PAP-H2",
    track_id: str | None = None,
) -> tuple[Path, dict[int, int], dict]:
    runtime = root / (
        "runtime/reacnet/ft_iter7/reaction-animations/"
        f"{material}/T1666/seed-{seed}/"
        + (f"{track_id}/audit-event" if track_id else "ch-event-components")
    )
    sparse = runtime / "selected_frames.lammpstrj"
    output_dir = runtime / "reacnet-output"
    runtime.mkdir(parents=True, exist_ok=True)
    timesteps = make_sparse_dump(trajectory, sparse, frame_indices)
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
    if output_dir.exists():
        shutil.rmtree(output_dir)
    command = [
        "/aisi-nas/researcher/conda_env/deepmd-dpa4-t211/bin/python",
        str(launcher),
        "--type",
        "dump",
        "-i",
        str(sparse),
        "-a",
        *elements,
        "-n",
        "4",
        "--nohmm",
        "--stepinterval",
        "1",
        "--maxspecies",
        "50",
        "--items",
        "species,reactions",
        "--use-ase",
        "--ase-cutoff-mult",
        str(ANIMATION_ASE_CUTOFF_MULT),
        "--ase-pair-cutoffs",
        "K-H:0,K-C:0,K-N:0,K-O:0,K-Cl:0,K-K:0",
        "--show-molecule-time",
        "--molecule-timestep",
        *map(str, sorted(timesteps.values())),
        "--output-dir",
        str(output_dir),
    ]
    log = runtime / "reacnet.log"
    with log.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False)
    if completed.returncode:
        raise RuntimeError(f"sparse ReacNet failed for seed {seed}; see {log}")
    timeline = output_dir / "molecules.csv"
    if not timeline.is_file() or timeline.stat().st_size == 0:
        raise RuntimeError(f"sparse ReacNet did not create {timeline}")
    receipt = {
        "seed": seed,
        "command": command,
        "source_trajectory": relative(trajectory),
        "source_trajectory_sha256": sha256(trajectory),
        "sparse_dump": relative(sparse),
        "sparse_dump_sha256": sha256(sparse),
        "timeline": relative(timeline),
        "timeline_sha256": sha256(timeline),
        "frame_to_timestep": {str(key): value for key, value in sorted(timesteps.items())},
        "canonical_sidecars_modified": False,
    }
    atomic_json(runtime / "receipt.json", receipt)
    return timeline, timesteps, receipt


def component_with_overlap(components: list[dict], atom_ids: set[int]) -> dict:
    ranked = sorted(
        components,
        key=lambda row: (len(atom_ids.intersection(row["atom_ids"])), -len(row["atom_ids"])),
        reverse=True,
    )
    if not ranked or not atom_ids.intersection(ranked[0]["atom_ids"]):
        raise ValueError("no component overlaps the tracked parent")
    return ranked[0]


def component_containing(components: list[dict], atom_id: int) -> dict:
    matches = [row for row in components if atom_id in row["atom_ids"]]
    if len(matches) != 1:
        raise ValueError(f"expected one component containing atom {atom_id}, got {len(matches)}")
    return matches[0]


def element_map(frame) -> dict[int, str]:
    return {
        atom_id: chemical_symbols[int(number)]
        for atom_id, number in enumerate(frame.atomic_numbers)
    }


def pbc_distance(frame, left: int, right: int) -> float:
    positions = np.asarray(frame.positions, dtype=float)
    vector = positions[right] - positions[left]
    cell = np.asarray(frame.cell, dtype=float)
    fractional = vector @ np.linalg.inv(cell)
    vector = (fractional - np.rint(fractional)) @ cell
    return float(np.linalg.norm(vector))


def _pbc_distances(positions: np.ndarray, cell: np.ndarray, source: int, targets: np.ndarray) -> np.ndarray:
    """Minimum-image distances from one atom to a set of target atoms."""
    if len(targets) == 0:
        return np.empty(0, dtype=float)
    vectors = positions[targets] - positions[source]
    fractional = vectors @ np.linalg.inv(cell)
    vectors = (fractional - np.rint(fractional)) @ cell
    return np.linalg.norm(vectors, axis=1)


def _covalent_cutoff(symbol_a: str, symbol_b: str) -> float:
    return CH_BOND_MULTIPLIER * (
        ASE_COVALENT_RADII[ASE_ATOMIC_NUMBERS[symbol_a]]
        + ASE_COVALENT_RADII[ASE_ATOMIC_NUMBERS[symbol_b]]
    )


def _parent_covalent_graph(frame, parent_ids: list[int], elements: dict[int, str]) -> nx.Graph:
    """Instantaneous covalent graph of a parent cation at a single frame."""
    positions = np.asarray(frame.positions, dtype=float)
    cell = np.asarray(frame.cell, dtype=float)
    order = np.asarray(parent_ids, dtype=int)
    graph = nx.Graph()
    for atom in parent_ids:
        graph.add_node(atom, element=elements[atom])
    for atom in parent_ids:
        distances = _pbc_distances(positions, cell, atom, order)
        for neighbor, distance in zip(order, distances):
            neighbor = int(neighbor)
            if neighbor <= atom:
                continue
            if distance <= _covalent_cutoff(elements[atom], elements[neighbor]):
                graph.add_edge(atom, neighbor)
    return graph


def find_persistent_ch_transfer(
    dump,
    frames_cache: dict[int, object],
    parent_ids: list[int],
    elements: dict[int, str],
    expected_label: str,
    exit_frame: int,
    oxygen_ids: np.ndarray,
    chlorine_ids: np.ndarray,
    n_total: int,
    exact_validator: Callable[[int, int, dict], bool] | None = None,
    search_half_window: int = CH_SEARCH_HALF_WINDOW,
) -> dict | None:
    """Locate the earliest persistent donor-labelled C–H → perchlorate transfer.

    A qualifying transfer requires, at some onset frame f in a window around the
    audited persistent A-site exit, that a hydrogen bonded to a donor carbon with
    the requested label at frame ``f-1`` becomes bonded to a perchlorate oxygen
    at frame ``f`` and that the donor C–H bond does not reform for
    ``CH_PERSISTENCE_FRAMES`` frames (the 500 fs dehydrogenation-persistence gate
    used by the NH/CN tracks). ``expected_label`` is a seven-ring arc/position
    label (``short_alpha``/``long_alpha``/``long_beta``) for PAP-H2, or
    ``"equivalent"`` for DAP-2/PAP-2 where every parent carbon is a candidate
    donor. The acceptor is required to be a genuine perchlorate oxygen at onset;
    downstream perchlorate decomposition after the transfer is permitted.
    """

    def frame(index: int):
        if index not in frames_cache:
            frames_cache[index] = read_lammps_frame(dump, index, sort_by_id=True)
        return frames_cache[index]

    ch_cutoff = _covalent_cutoff("C", "H")
    oh_cutoff = _covalent_cutoff("O", "H")
    clo_cutoff = _covalent_cutoff("Cl", "O")

    reference = frame(max(0, exit_frame - 1))
    graph = _parent_covalent_graph(reference, parent_ids, elements)
    if expected_label == "equivalent":
        # DAP-2 / PAP-2: all parent carbons are equivalent C-H donors.
        donor_carbons = [atom for atom in parent_ids if elements[atom] == "C"]
    else:
        donor_carbons = [
            atom for atom, label in seven_ring_labels(graph)[0].items()
            if label == expected_label
        ]
    donor_hydrogens = sorted(
        {
            neighbor
            for carbon in donor_carbons
            for neighbor in graph.neighbors(carbon)
            if elements[neighbor] == "H"
        }
    )
    if not donor_carbons or not donor_hydrogens:
        return None

    donor_array = np.asarray(donor_carbons, dtype=int)
    low = max(1, exit_frame - search_half_window)
    high = min(n_total - 1, exit_frame + search_half_window)

    best: dict | None = None
    for hydrogen in donor_hydrogens:
        for onset in range(low, high):
            previous = frame(onset - 1)
            current = frame(onset)
            prev_pos = np.asarray(previous.positions, dtype=float)
            prev_cell = np.asarray(previous.cell, dtype=float)
            cur_pos = np.asarray(current.positions, dtype=float)
            cur_cell = np.asarray(current.cell, dtype=float)
            donor_distances = _pbc_distances(prev_pos, prev_cell, hydrogen, donor_array)
            if donor_distances.min() > ch_cutoff:
                continue
            donor = int(donor_array[int(donor_distances.argmin())])
            oxygen_distances = _pbc_distances(cur_pos, cur_cell, hydrogen, oxygen_ids)
            nearest = int(oxygen_distances.argmin())
            if oxygen_distances[nearest] > oh_cutoff:
                continue
            acceptor_o = int(oxygen_ids[nearest])
            chlorine_distances = _pbc_distances(cur_pos, cur_cell, acceptor_o, chlorine_ids)
            if chlorine_distances.min() > clo_cutoff:
                continue  # accepting oxygen is not part of a perchlorate at onset
            acceptor_cl = int(chlorine_ids[int(chlorine_distances.argmin())])
            perchlorate_distances = _pbc_distances(
                cur_pos, cur_cell, acceptor_cl, oxygen_ids,
            )
            perchlorate_order = np.argsort(perchlorate_distances)[:4]
            if (
                len(perchlorate_order) != 4
                or float(perchlorate_distances[perchlorate_order[-1]]) > clo_cutoff
                or acceptor_o not in set(oxygen_ids[perchlorate_order].tolist())
            ):
                continue  # require transfer to a geometrically complete ClO4 group
            persistence = 0
            for probe in range(onset, min(n_total, onset + CH_PERSISTENCE_FRAMES + 10)):
                probe_frame = frame(probe)
                probe_pos = np.asarray(probe_frame.positions, dtype=float)
                probe_cell = np.asarray(probe_frame.cell, dtype=float)
                if _pbc_distances(probe_pos, probe_cell, hydrogen, np.asarray([donor]))[0] > ch_cutoff:
                    persistence += 1
                else:
                    break
            if persistence < CH_PERSISTENCE_FRAMES:
                continue
            candidate = {
                "donor_atom_id_zero_based": donor,
                "lost_h_atom_id_zero_based": int(hydrogen),
                "acceptor_o_atom_id_zero_based": acceptor_o,
                "acceptor_cl_atom_id_zero_based": acceptor_cl,
                "transition_frame": onset,
                "transition_previous_frame": onset - 1,
                "persistence_frames": persistence,
            }
            if exact_validator is not None and not exact_validator(
                onset - 1, onset, candidate,
            ):
                continue
            if best is None or candidate["transition_frame"] < best["transition_frame"]:
                best = candidate
    return best


def _a_site_fragments(root: Path, material: str) -> list[list[int]]:
    """Zero-based atom lists of the material's A-site cations (frame-0 topology)."""
    structures = yaml.safe_load((root / "manifests/structures_manifest.yaml").read_text())
    item = structures["materials"][material]
    elements = list(item["elements_by_lammps_type"])
    a_fragments, _, _, _ = nptlib.build_fragments(
        material,
        Path(item["supercell_cif"]),
        Path(item["lammps_data"]),
        elements,
    )
    return [sorted(int(atom) for atom in fragment.indices) for fragment in a_fragments]


def _is_direct_perchlorate_reaction(reaction: str) -> bool:
    """Exact parent + ClO4 -> parent-H + HClO4 reactionabcd shape."""
    left, right = reaction.split("->", 1)
    reactants = split_reaction_side(left)
    products = split_reaction_side(right)
    return (
        len(reactants) == 2
        and reactants.count(PERC_SMILES) == 1
        and products.count(HPERC_SMILES) == 1
    )


def find_reactionabcd_ch_transfer(
    root: Path,
    material: str,
    seed: int,
    expected_label: str,
    preferred_frame: int | None = None,
) -> dict | None:
    """Resolve the paper's C-H transfer statistic to one atom-level event.

    ReacNetGenerator's ``reactionabcd`` counts each accepted A+B->C+D change
    between adjacent analyzed frames after unchanged species are cancelled.
    The matching aggregate row is classified by graph mapping, then resolved
    to atom IDs through ``reactionevent.csv`` and an exact two-frame component
    graph. No persistence rule is added beyond that ReacNet statistic.
    """
    analysis = yaml.safe_load((root / "configs/heating_analysis_variants.yaml").read_text())
    material_config = analysis["materials"][material]
    reaction_path = root / (
        "runtime/reacnet/ft_iter7/reacnet-si01-10fs/sidecars/"
        f"{material}/T1666/seed-{seed}/reactions"
    )
    reaction_audit_path = root / (
        "data/heating/ft_iter7/reacnet-si01-10fs/audit/"
        "h2hpz_direct_perchlorate_transfers.csv"
    )
    full_event_path = root / (
        "runtime/reacnet/ft_iter7/reaction-animations/"
        f"{material}/T1666/seed-{seed}/full-event-audit/reacnet-output/reactionevent.csv"
    )
    for path in (reaction_path, reaction_audit_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    reaction_audit = pd.read_csv(reaction_audit_path)
    indexed = reaction_audit[
        (reaction_audit["material"] == material)
        & (reaction_audit["temperature_K"] == TEMPERATURE_K)
        & (reaction_audit["seed"] == seed)
    ]
    candidates: list[tuple[str, int]] = []
    for row in indexed.itertuples(index=False):
        reaction = str(row.reaction)
        if not _is_direct_perchlorate_reaction(reaction):
            continue
        reactants = set(split_reaction_side(reaction.split("->", 1)[0]))
        details = classify_pathway_details(
            reaction,
            material_config["parent_formula"],
            material_config["topology"],
            material_config["b_site"],
            parent_smiles=reactants - {PERC_SMILES},
        )
        if details["operation"] == f"H-:C_{expected_label}":
            candidates.append((reaction, int(row.occurrence)))
    if not candidates:
        return None
    if len(candidates) != 1:
        raise RuntimeError(
            f"expected one exact {expected_label} reactionabcd row, got {len(candidates)}"
        )
    reaction, occurrence = candidates[0]
    left, right = reaction.split("->", 1)
    matched_indices = []
    if full_event_path.is_file():
        with full_event_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["Reactant"] == left and row["Product"] == right:
                    matched_indices.append(int(row["Timestep_Index"]))
        if len(matched_indices) != occurrence:
            raise RuntimeError(
                f"reactionabcd occurrence {occurrence} != reactionevent rows {len(matched_indices)}"
            )
    elif preferred_frame is not None:
        matched_indices = [int(preferred_frame)]
    else:
        raise FileNotFoundError(full_event_path)

    trajectory = root / (
        f"runtime/heating/ft_iter7/{material}/T1666/seed-{seed}/dump_nvt_freq-100.lammpstrj"
    )
    dump = index_lammps_dump(trajectory)
    first = read_lammps_frame(dump, 0, sort_by_id=True)
    elements = element_map(first)
    parent_fragments = _a_site_fragments(root, material)
    if full_event_path.is_file():
        track_runtime = root / (
            "runtime/reacnet/ft_iter7/reacnet-si01-10fs/reaction-animations/"
            f"{material}/T1666/seed-{seed}/{CH_PATHWAYS['c_h_long_beta'][0]}"
        )
        receipt_path = track_runtime / "timeline_receipt.json"
        timeline_path = track_runtime / "reacnet-output/molecules.csv"
        frame_map_key = "frame_map"
    else:
        track_runtime = root / (
            "runtime/reacnet/ft_iter7/reaction-animations/"
            f"{material}/T1666/seed-{seed}/"
            f"{CH_PATHWAYS['c_h_long_beta'][0]}_seed{seed}_frame{preferred_frame}/audit-event"
        )
        receipt_path = track_runtime / "receipt.json"
        timeline_path = track_runtime / "reacnet-output/molecules.csv"
        frame_map_key = "frame_to_timestep"
    track_receipt = json.loads(receipt_path.read_text())
    frame_timesteps = {
        int(frame): int(timestep)
        for frame, timestep in track_receipt[frame_map_key].items()
    }
    needed_timesteps = {
        frame_timesteps[index]
        for event_index in matched_indices
        for index in (event_index, event_index + 1)
    }
    components = read_selected_components(
        timeline_path,
        timesteps=needed_timesteps,
    )
    for event_index in sorted(matched_indices):
        previous_index, current_index = event_index, event_index + 1
        if previous_index not in frame_timesteps or current_index not in frame_timesteps:
            raise RuntimeError(
                f"full-track timeline omits reactionevent frames {previous_index}/{current_index}"
            )
        previous_components = components[frame_timesteps[previous_index]]
        current_components = components[frame_timesteps[current_index]]
        previous_frame = read_lammps_frame(dump, previous_index, sort_by_id=True)
        for site, parent_ids in enumerate(parent_fragments):
            previous_parent = component_containing(previous_components, parent_ids[0])
            if set(previous_parent["atom_ids"]) != set(parent_ids):
                continue
            exact = direct_ch_transfer(
                previous_components,
                current_components,
                set(parent_ids),
                elements,
            )
            if exact is None:
                continue
            if exact["current_acceptor_species"] != HPERC_SMILES:
                continue
            graph = _parent_covalent_graph(previous_frame, parent_ids, elements)
            donor = exact["donor_atom_id_zero_based"]
            if seven_ring_labels(graph)[0].get(donor) != expected_label:
                continue
            return {
                **exact,
                "acceptor_cl_atom_id_zero_based": next(
                    atom
                    for atom in exact["acceptor_atom_ids_zero_based"]
                    if elements[atom] == "Cl"
                ),
                "transition_frame": current_index,
                "transition_previous_frame": previous_index,
                "persistence_frames": 0,
                "parent_atom_ids_zero_based": list(parent_ids),
                "site": site,
                "reactionabcd": reaction,
                "reactionabcd_occurrence": occurrence,
                "reactionevent_index": event_index,
                "reactionevent_path": (
                    relative(full_event_path) if full_event_path.is_file() else None
                ),
                "event_component_timeline": relative(timeline_path),
                "event_component_receipt": relative(receipt_path),
                "reactionabcd_path": relative(reaction_path),
            }
    return None


def perchlorate_acceptor_set(
    frame,
    acceptor_cl: int,
    oxygen_ids: np.ndarray,
) -> list[int]:
    """Reference perchlorate atoms: the accepting Cl plus its four nearest O.

    The membership is resolved from a frame where the perchlorate is intact
    (the caller passes the initial frame), because at the transfer frame the
    ion is thermally distorted and an instantaneous nearest-neighbour search
    can capture a foreign oxygen while a genuine ligand has swung outward.
    """
    positions = np.asarray(frame.positions, dtype=float)
    cell = np.asarray(frame.cell, dtype=float)
    distances = _pbc_distances(positions, cell, acceptor_cl, oxygen_ids)
    order = np.argsort(distances)[:4]
    shell = sorted(int(oxygen_ids[index]) for index in order)
    return sorted([int(acceptor_cl), *shell])


def direct_ch_transfer(
    previous_components: list[dict],
    current_components: list[dict],
    parent_ids: set[int],
    elements: dict[int, str],
) -> dict | None:
    previous_parent = component_with_overlap(previous_components, parent_ids)
    heavy_parent = {atom for atom in parent_ids if elements[atom] != "H"}
    current_parent = component_with_overlap(current_components, heavy_parent)
    if not heavy_parent.issubset(current_parent["atom_ids"]):
        return None
    lost = set(previous_parent["atom_ids"]).difference(current_parent["atom_ids"])
    if len(lost) != 1:
        return None
    lost_h = next(iter(lost))
    if elements.get(lost_h) != "H":
        return None
    previous_bonds = {frozenset((left, right)) for left, right, _ in previous_parent["bonds"]}
    donor_candidates = [
        atom
        for atom in previous_parent["atom_ids"]
        if elements.get(atom) == "C" and frozenset((atom, lost_h)) in previous_bonds
    ]
    if len(donor_candidates) != 1:
        return None
    donor = donor_candidates[0]
    product = component_containing(current_components, lost_h)
    product_atoms = set(product["atom_ids"])
    product_bonds = {frozenset((left, right)) for left, right, _ in product["bonds"]}
    acceptor_oxygen = [
        atom
        for atom in product_atoms
        if elements.get(atom) == "O" and frozenset((atom, lost_h)) in product_bonds
    ]
    chlorine = [atom for atom in product_atoms if elements.get(atom) == "Cl"]
    oxygen = [atom for atom in product_atoms if elements.get(atom) == "O"]
    if len(acceptor_oxygen) != 1 or len(chlorine) != 1 or len(oxygen) != 4:
        return None
    acceptor_o = acceptor_oxygen[0]
    previous_acceptor = component_containing(previous_components, chlorine[0])
    previous_acceptor_atoms = set(previous_acceptor["atom_ids"])
    if lost_h in previous_acceptor_atoms:
        return None
    if previous_acceptor_atoms != set(chlorine + oxygen):
        return None
    if product_atoms != previous_acceptor_atoms | {lost_h}:
        return None
    return {
        "donor_atom_id_zero_based": donor,
        "lost_h_atom_id_zero_based": lost_h,
        "acceptor_o_atom_id_zero_based": acceptor_o,
        "acceptor_atom_ids_zero_based": sorted(previous_acceptor_atoms),
        "previous_parent_species": previous_parent["species"],
        "current_parent_species": current_parent["species"],
        "previous_acceptor_species": previous_acceptor["species"],
        "current_acceptor_species": product["species"],
    }


def direct_ch_transfer_to_intact_perchlorate(
    previous_components: list[dict],
    current_components: list[dict],
    candidate: dict,
    elements: dict[int, str],
) -> dict | None:
    """Validate the audited C–H/H–O edge without requiring parent completeness.

    A persistent C–H exit can fragment the parent component in the same frame
    as transfer. The donor C–H edge and the complete ClO4/H product component
    are therefore the exact gates; retaining every other parent atom is not.
    """
    donor = int(candidate["donor_atom_id_zero_based"])
    hydrogen = int(candidate["lost_h_atom_id_zero_based"])
    acceptor = int(candidate["acceptor_o_atom_id_zero_based"])
    previous_parent = component_with_overlap(previous_components, {donor, hydrogen})
    previous_bonds = {
        frozenset((left, right)) for left, right, _ in previous_parent["bonds"]
    }
    if frozenset((donor, hydrogen)) not in previous_bonds:
        return None
    product = component_with_overlap(current_components, {hydrogen})
    product_atoms = set(product["atom_ids"])
    chlorines = [atom for atom in product_atoms if elements.get(atom) == "Cl"]
    oxygens = [atom for atom in product_atoms if elements.get(atom) == "O"]
    product_bonds = {
        frozenset((left, right)) for left, right, _ in product["bonds"]
    }
    if len(chlorines) != 1 or len(oxygens) != 4 or acceptor not in oxygens:
        return None
    if frozenset((hydrogen, acceptor)) not in product_bonds:
        return None
    previous_acceptor = component_containing(previous_components, chlorines[0])
    previous_acceptor_atoms = set(previous_acceptor["atom_ids"])
    if previous_acceptor_atoms != set(chlorines + oxygens):
        return None
    if product_atoms != previous_acceptor_atoms | {hydrogen}:
        return None
    return {
        "donor_atom_id_zero_based": donor,
        "lost_h_atom_id_zero_based": hydrogen,
        "acceptor_o_atom_id_zero_based": acceptor,
        "acceptor_cl_atom_id_zero_based": chlorines[0],
        "acceptor_atom_ids_zero_based": sorted(previous_acceptor_atoms),
    }


def load_existing_six(root: Path) -> list[dict]:
    selection_path = root / (
        "figures/heating/ft_iter7/reacnet-si01-10fs/"
        "polyhedra_reaction_snapshots/frame_selection.csv"
    )
    data = pd.read_csv(selection_path)
    rows = []
    for row in data.to_dict("records"):
        track_id = str(row["case_id"]).replace("-", "_")
        if track_id not in EXPECTED_SIX:
            continue
        rows.append(
            {
                "track_id": track_id,
                "material": row["material"],
                "channel": "CN" if row["channel"] == "cn_opening" else "NH",
                "channel_class": row["display_operation"],
                "temperature_K": int(row["temperature_K"]),
                "seed": int(row["seed"]),
                "site": int(row["site"]),
                "transition_previous_frame": int(row["frame"]) - 1,
                "transition_frame": int(row["frame"]),
                "timestep": int(row["timestep"]),
                "time_ps": float(row["time_ps"]),
                "operation": row["operation"],
                "donor_atom_id_zero_based": optional_int(row.get("donor_n_atom_id_zero_based")),
                "lost_h_atom_id_zero_based": optional_int(row.get("lost_h_atom_id_zero_based")),
                "acceptor_o_atom_id_zero_based": optional_int(row.get("acceptor_o_atom_id_zero_based")),
                "acceptor_atom_ids_zero_based": (
                    None
                    if pd.isna(row.get("acceptor_atom_ids_zero_based"))
                    else row.get("acceptor_atom_ids_zero_based")
                ),
                "assignment_status": (
                    row.get("assignment_status")
                    if row["channel"] == "nh_to_perchlorate"
                    else "confirmed_exact_cn_opening"
                ),
                "reactionevent_reconciled": optional_bool(row.get("reactionevent_reconciled")),
                "selection_rule": row["selection_rule"],
                "selection_source": relative(selection_path),
            }
        )
    if {row["track_id"] for row in rows} != EXPECTED_SIX:
        raise RuntimeError("existing snapshot selection does not contain the expected six tracks")
    return rows


def find_ch_rows(root: Path) -> tuple[list[dict], list[Path]]:
    """Select one audited A-site C–H → perchlorate transfer per CH channel.

    Five channels are resolved: the three PAP-H2 arc/position channels
    (short-arc α, long-arc α, long-arc β) and one equivalent C-H channel each for
    DAP-2 and PAP-2. Short-arc α, long-arc α, and equivalent channels follow the
    500 fs-persistent first-exit convention. Long-arc β follows the paper's
    canonical ReacNetGenerator statistic: the exact
    parent+ClO4→C3-beta-dehydrogenated-parent+HClO4 ``reactionabcd`` row is
    resolved to an adjacent-frame occurrence through ``reactionevent.csv`` and
    then to atoms through the exact two-frame component graph. PAP-H2 donor
    identity is verified topologically against ``seven_ring_labels``;
    DAP-2/PAP-2 accept any parent carbon. No additional persistence filter is
    applied to the ReacNetGenerator A+B→C+D occurrence.
    """
    exits_path = root / "data/heating/ft_iter7/reacnet-si01-10fs/audit/persistent_exits.csv"
    exits = pd.read_csv(exits_path)
    inputs = [exits_path]
    structures = yaml.safe_load((root / "manifests/structures_manifest.yaml").read_text())

    # Channel specs: (pathway_key, material, track_id, label, donor_label).
    channel_specs: list[tuple[str, str, str, str, str]] = []
    for pathway in ("c_h_short_alpha", "c_h_long_alpha"):
        track_id, label = CH_PATHWAYS[pathway]
        channel_specs.append((pathway, "PAP-H2", track_id, label, CH_DONOR_LABELS[pathway]))
    for material, (track_id, label) in CH_EQUIVALENT.items():
        channel_specs.append(("c_h_equivalent", material, track_id, label, "equivalent"))

    best_by_channel: dict[str, dict] = {}
    exact_cache: dict[tuple, dict | None] = {}
    element_names_by_material: dict[str, list[str]] = {}
    for pathway, material, track_id, label, donor_label in channel_specs:
        element_names_by_material[material] = list(
            structures["materials"][material]["elements_by_lammps_type"]
        )
        if pathway == "c_h_long_beta":
            # Use the exact A+B->C+D statistic reported for the paper: locate
            # the parent+ClO4 -> C3-beta-dehydrogenated-parent+HClO4
            # reactionabcd row, then recover a complete atom-resolved HClO4
            # product. Seed 26083102/frame 940 is the clean canonical
            # occurrence selected for the production video.
            beta_seed = 26083102
            beta_previous_frame = 940
            trajectory = root / (
                f"runtime/heating/ft_iter7/{material}/T1666/seed-{beta_seed}/dump_nvt_freq-100.lammpstrj"
            )
            if not trajectory.is_file():
                raise FileNotFoundError(trajectory)
            elements = element_map(
                read_lammps_frame(index_lammps_dump(trajectory), 0, sort_by_id=True)
            )
            oxygen_ids = np.asarray(
                [atom for atom, symbol in elements.items() if symbol == "O"], dtype=int
            )
            transfer = find_reactionabcd_ch_transfer(
                root,
                material,
                beta_seed,
                donor_label,
                preferred_frame=beta_previous_frame,
            )
            if transfer is None:
                raise RuntimeError(
                    "no exact reactionabcd C3-β-to-perchlorate event found "
                    f"for {track_id} on seed {beta_seed}"
                )
            beta_site = int(transfer["site"])
            best_by_channel[track_id] = {
                "pathway": pathway,
                "material": material,
                "label": label,
                "seed": beta_seed,
                "site": int(beta_site),
                "trajectory": trajectory,
                "oxygen_ids": oxygen_ids,
                "transfer": transfer,
                "parent_atom_ids": list(transfer["parent_atom_ids_zero_based"]),
                "assignment_status": "confirmed_reactionabcd_complete_hclo4_transfer",
                "selection_rule": (
                    "exact ReacNetGenerator reactionabcd parent+ClO4 -> "
                    "C3-beta-dehydrogenated parent+HClO4 occurrence from seed "
                    "26083102; atom-resolved frame 940->941 validated as intact "
                    "H2hpz plus intact ClO4 before transfer and complete "
                    "[H][O][Cl]([O])([O])[O] after transfer; donor arc/position "
                    "verified via seven_ring_labels; decomposed HClOx products excluded"
                ),
                "_sort_key": (transfer["transition_frame"], beta_seed, int(beta_site)),
            }
            continue
        material_exits = exits[
            (exits["material"] == material)
            & (exits["temperature_K"] == TEMPERATURE_K)
            & ~exits["censored"].astype(bool)
            & (exits["persistence_fs"] == 500)
            & (exits["pathway"] == pathway)
        ].copy()
        candidate_seeds = sorted(
            {
                int(seed)
                for seed in material_exits["seed"].unique()
                if (
                    root
                    / f"runtime/heating/ft_iter7/{material}/T1666/seed-{int(seed)}/dump_nvt_freq-100.lammpstrj"
                ).is_file()
            }
        )
        for seed in candidate_seeds:
            trajectory = root / (
                f"runtime/heating/ft_iter7/{material}/T1666/seed-{seed}/dump_nvt_freq-100.lammpstrj"
            )
            dump = index_lammps_dump(trajectory)
            n_total = len(dump.records)
            first = read_lammps_frame(dump, 0, sort_by_id=True)
            elements = element_map(first)
            oxygen_ids = np.asarray(
                [atom for atom, symbol in elements.items() if symbol == "O"], dtype=int
            )
            chlorine_ids = np.asarray(
                [atom for atom, symbol in elements.items() if symbol == "Cl"], dtype=int
            )
            frames_cache: dict[int, object] = {0: first}
            seed_exits = material_exits[material_exits["seed"] == seed]
            for exit_row in seed_exits.sort_values("exit_frame").itertuples(index=False):
                parent_ids = parse_ids(exit_row.parent_atom_ids_zero_based)

                def exact_validator(previous_frame, current_frame, candidate):
                    cache_key = (
                        material,
                        int(seed),
                        int(previous_frame),
                        int(current_frame),
                        tuple(parent_ids),
                    )
                    if cache_key not in exact_cache:
                        timeline, frame_timesteps, _ = run_sparse_reacnet(
                            root,
                            trajectory,
                            seed,
                            {previous_frame, current_frame},
                            element_names_by_material[material],
                            material=material,
                        )
                        components = read_selected_components(timeline)
                        exact = direct_ch_transfer_to_intact_perchlorate(
                            components[frame_timesteps[previous_frame]],
                            components[frame_timesteps[current_frame]],
                            candidate,
                            elements,
                        )
                        exact_cache[cache_key] = exact
                    exact = exact_cache[cache_key]
                    return (
                        exact is not None
                        and int(exact["donor_atom_id_zero_based"])
                        == int(candidate["donor_atom_id_zero_based"])
                        and int(exact["lost_h_atom_id_zero_based"])
                        == int(candidate["lost_h_atom_id_zero_based"])
                        and int(exact["acceptor_o_atom_id_zero_based"])
                        == int(candidate["acceptor_o_atom_id_zero_based"])
                    )

                transfer = find_persistent_ch_transfer(
                    dump,
                    frames_cache,
                    parent_ids,
                    elements,
                    donor_label,
                    int(exit_row.exit_frame),
                    oxygen_ids,
                    chlorine_ids,
                    n_total,
                    exact_validator=exact_validator,
                    search_half_window=CH_SEARCH_HALF_WINDOW_BY_PATHWAY.get(
                        pathway, CH_SEARCH_HALF_WINDOW,
                    ),
                )
                if transfer is None:
                    continue
                incumbent = best_by_channel.get(track_id)
                key = (transfer["transition_frame"], seed, int(exit_row.site))
                if incumbent is not None and incumbent["_sort_key"] <= key:
                    continue
                best_by_channel[track_id] = {
                    "pathway": pathway,
                    "material": material,
                    "label": label,
                    "seed": seed,
                    "site": int(exit_row.site),
                    "trajectory": trajectory,
                    "oxygen_ids": oxygen_ids,
                    "transfer": transfer,
                    "parent_atom_ids": parse_ids(exit_row.parent_atom_ids_zero_based),
                    "assignment_status": "confirmed_persistent_perchlorate_transfer",
                    "selection_rule": (
                        "earliest 500 fs-persistent A-site C-H dehydrogenation whose "
                        "lost proton bonds to an intact perchlorate oxygen at transfer "
                        "onset; "
                        + (
                            "donor arc/position verified topologically via seven_ring_labels"
                            if material == "PAP-H2"
                            else "equivalent ring-carbon donor per the A-site reaction-channel policy"
                        )
                        + "; downstream perchlorate decomposition after transfer is permitted"
                    ),
                    "_sort_key": key,
                }

    missing = [spec[2] for spec in channel_specs if spec[2] not in best_by_channel]
    if missing:
        raise RuntimeError(
            "no persistent C–H → perchlorate transfer found for tracks: "
            + ", ".join(missing)
        )

    selected_rows: list[dict] = []
    for _, material, track_id, _, _ in channel_specs:
        chosen = best_by_channel[track_id]
        pathway = chosen["pathway"]
        label = chosen["label"]
        seed = chosen["seed"]
        trajectory = chosen["trajectory"]
        transfer = chosen["transfer"]
        frame_index = int(transfer["transition_frame"])
        previous_frame = int(transfer["transition_previous_frame"])

        sidecar = root / (
            "runtime/reacnet/ft_iter7/reacnet-si01-10fs/sidecars/"
            f"{material}/T1666/seed-{seed}"
        )
        species_path = sidecar / "species"
        moname_path = sidecar / "moname"
        for path in (species_path, moname_path, trajectory):
            if not path.is_file():
                raise FileNotFoundError(path)

        # Sparse ReacNet component timeline over the selected frame pair for
        # atom-resolved provenance. C3-beta was already selected by the exact
        # canonical reactionabcd/reactionevent row; the sparse graph rechecks
        # the atom assignment at that frame pair.
        timeline, frame_timesteps, _ = run_sparse_reacnet(
            root,
            trajectory,
            seed,
            {previous_frame, frame_index},
            element_names_by_material[material],
            material=material,
            track_id=track_id,
        )
        inputs.extend((species_path, moname_path, trajectory, timeline, timeline.parent.parent / "receipt.json"))

        dump = index_lammps_dump(trajectory)
        reference = read_lammps_frame(dump, 0, sort_by_id=True)
        previous = read_lammps_frame(dump, previous_frame, sort_by_id=True)
        current = read_lammps_frame(dump, frame_index, sort_by_id=True)
        donor = int(transfer["donor_atom_id_zero_based"])
        lost_h = int(transfer["lost_h_atom_id_zero_based"])
        acceptor_o = int(transfer["acceptor_o_atom_id_zero_based"])
        acceptor_cl = int(transfer["acceptor_cl_atom_id_zero_based"])
        acceptor_atoms = perchlorate_acceptor_set(reference, acceptor_cl, chosen["oxygen_ids"])
        if acceptor_o not in acceptor_atoms:
            raise RuntimeError(
                f"{track_id}: accepting oxygen {acceptor_o} is absent from its perchlorate {acceptor_atoms}"
            )

        verified = (
            "donor arc/position verified topologically via seven_ring_labels"
            if material == "PAP-H2"
            else "equivalent ring-carbon donor per the A-site reaction-channel policy"
        )
        _ = verified  # retained for provenance narration parity across channels; selection_rule carried in chosen
        selected_rows.append(
            {
                "track_id": track_id,
                "material": material,
                "channel": "CH",
                "channel_class": label,
                "temperature_K": TEMPERATURE_K,
                "seed": seed,
                "site": int(chosen["site"]),
                "transition_previous_frame": previous_frame,
                "transition_frame": frame_index,
                "timestep": int(current.timestep),
                "time_ps": float(current.timestep * 0.1 / 1000.0),
                "operation": CH_OPERATIONS[pathway],
                "donor_atom_id_zero_based": donor,
                "lost_h_atom_id_zero_based": lost_h,
                "acceptor_o_atom_id_zero_based": acceptor_o,
                "acceptor_atom_ids_zero_based": acceptor_atoms,
                "parent_atom_ids_zero_based": list(chosen["parent_atom_ids"]),
                "previous_donor_h_distance_A": pbc_distance(previous, donor, lost_h),
                "current_donor_h_distance_A": pbc_distance(current, donor, lost_h),
                "previous_h_o_distance_A": pbc_distance(previous, lost_h, acceptor_o),
                "current_h_o_distance_A": pbc_distance(current, lost_h, acceptor_o),
                "persistence_frames": int(transfer["persistence_frames"]),
                "persistence_fs": int(transfer["persistence_frames"]) * 10,
                "assignment_status": chosen["assignment_status"],
                "reactionevent_reconciled": transfer.get("reactionevent_path") is not None,
                "component_event_reconciled": pathway == "c_h_long_beta",
                "selection_rule": chosen["selection_rule"],
                "selection_source": (
                    transfer["reactionabcd_path"]
                    if pathway == "c_h_long_beta"
                    else relative(exits_path)
                ),
                "reactionabcd": transfer.get("reactionabcd"),
                "reactionabcd_occurrence": transfer.get("reactionabcd_occurrence"),
                "reactionevent_index": transfer.get("reactionevent_index"),
                "reactionevent_path": transfer.get("reactionevent_path"),
                "event_component_timeline": transfer.get("event_component_timeline"),
                "event_component_receipt": transfer.get("event_component_receipt"),
                "source_trajectory": relative(trajectory),
                "sidecar_species": relative(species_path),
                "sidecar_moname": relative(moname_path),
                "component_timeline": relative(timeline),
                "component_timeline_receipt": relative(timeline.parent.parent / "receipt.json"),
            }
        )

    return selected_rows, list(dict.fromkeys(inputs))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({key for row in rows for key in row})
    preferred = [
        "track_id",
        "material",
        "channel",
        "channel_class",
        "temperature_K",
        "seed",
        "site",
        "transition_previous_frame",
        "transition_frame",
        "timestep",
        "time_ps",
        "operation",
    ]
    fields = preferred + [field for field in fields if field not in preferred]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            shown = dict(row)
            for field, value in shown.items():
                if isinstance(value, list):
                    shown[field] = ";".join(map(str, value))
            writer.writerow(shown)


def git_revision(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if root != ROOT.resolve():
        raise ValueError(f"this audited product is bound to repository root {ROOT}")
    if args.model != "ft_iter7" or args.variant != "reacnet-si01-10fs":
        raise ValueError("this event audit is defined only for ft_iter7/reacnet-si01-10fs")
    existing = load_existing_six(root)
    ch_rows, ch_inputs = find_ch_rows(root)
    rows = sorted(existing + ch_rows, key=lambda row: row["track_id"])
    ch_track_ids = {
        value[0] for value in CH_PATHWAYS.values() if value is not None
    } | {track_id for track_id, _ in CH_EQUIVALENT.values()}
    expected = EXPECTED_SIX | ch_track_ids
    if {row["track_id"] for row in rows} != expected or len(rows) != len(expected):
        raise RuntimeError("event table is not the exact ten-track contract")
    output = args.output.resolve()
    write_csv(output, rows)
    snapshot_selection = root / (
        "figures/heating/ft_iter7/reacnet-si01-10fs/"
        "polyhedra_reaction_snapshots/frame_selection.csv"
    )
    inputs = [snapshot_selection, *ch_inputs]
    reacnet = root / "algorithm/reacnetgenerator"
    manifest = {
        "schema": "pap-h2.reaction-animation-events/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "variant": args.variant,
        "temperature_K": TEMPERATURE_K,
        "event_table": relative(output),
        "event_table_sha256": sha256(output),
        "tracks": rows,
        "inputs": [
            {"path": relative(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in dict.fromkeys(inputs)
        ],
        "reacnet": {
            "source": relative(reacnet),
            "revision": git_revision(reacnet),
            "branch": subprocess.check_output(
                ["git", "-C", str(reacnet), "branch", "--show-current"], text=True
            ).strip(),
            "canonical_sidecars_modified": False,
            "selection_mode": (
                "canonical reactionabcd A+B->C+D statistics with reactionevent "
                "atom-resolution for C3-beta; persistent first-exit selection "
                "for the other tracks"
            ),
        },
        "pap_2_nh_provenance": {
            "selected": "site 191/frame 93 from the released reaction-snapshot product",
            "known_conflict": "audit/nh_transfer_snapshot_events.csv and source CASES retain site 11/frame 43",
        },
        "claim_boundary": (
            "Rows identify 10 fs-resolved ReacNet component-graph transitions, "
            "reactionabcd occurrences, and persistent first exits as declared per track. "
            "They are not transition states, elementary barriers, or DSC activation-energy paths."
        ),
    }
    atomic_json(output.with_suffix(".manifest.json"), manifest)
    print(json.dumps({"event_table": str(output), "tracks": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())