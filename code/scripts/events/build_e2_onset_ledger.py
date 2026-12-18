#!/usr/bin/env python3
"""Build an immutable atom-identified first-exit onset ledger.

The chemical clock remains the canonical 500 fs persistent first exit.  This
script classifies only the immediate f-1 -> f transition and never searches a
wider temporal window.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from ase.data import chemical_symbols

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
for path in (ROOT / "scripts", ROOT / "algorithm" / "MatterVis"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
from mat_viewer.loader.lammps_batch import index_lammps_dump, read_lammps_frame  # noqa: E402

EXITS = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/audit/persistent_exits.csv"
STRUCTURES = ROOT / "manifests/structures_manifest.yaml"
TIMELINE_ROOT = ROOT / "runtime/reacnet/ft_iter7/reacnet-si01-e2-atom-timeline/sidecars"
MATERIALS = ("DAP-2", "PAP-2", "PAP-H2")
TEMPERATURE = 1666
PERSISTENCE_FS = 500.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atom_set(text: object) -> frozenset[int]:
    return frozenset(int(value) for value in str(text).split(";") if value and value != "nan")


def bond_set(text: object) -> frozenset[tuple[int, int]]:
    bonds = []
    for value in str(text).split(";"):
        if not value or value == "nan":
            continue
        left, right, _ = value.split("-", 2)
        bonds.append(tuple(sorted((int(left), int(right)))))
    return frozenset(bonds)


def ids(values) -> str:
    return ";".join(str(value) for value in sorted(values))


def bonds(values) -> str:
    return ";".join(f"{left}-{right}" for left, right in sorted(values))


def unique(rows: list[dict], predicate) -> tuple[dict | None, int]:
    matches = [row for row in rows if predicate(row)]
    return (matches[0] if len(matches) == 1 else None), len(matches)


def read_timeline(path: Path, needed_frames: set[int]) -> dict[int, list[dict]]:
    by_frame: dict[int, list[dict]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            timestep = int(row["Timestep"])
            if timestep % 100:
                raise ValueError(f"{path}: timestep {timestep} is not on the 100-step si01 grid")
            frame = timestep // 100
            if frame not in needed_frames:
                continue
            by_frame.setdefault(frame, []).append({
                "species": row["Species"],
                "atoms": atom_set(row["AtomIDs"]),
                "bonds": bond_set(row["BondIDs"]),
            })
    missing = sorted(needed_frames - set(by_frame))
    if missing:
        raise ValueError(f"{path}: missing {len(missing)} requested frames; first={missing[:5]}")
    return by_frame


def read_reaction_events(path: Path, needed_indices: set[int]) -> dict[int, list[tuple[str, str]]]:
    by_index: dict[int, list[tuple[str, str]]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            index = int(row["Timestep_Index"])
            if index in needed_indices:
                by_index.setdefault(index, []).append((row["Reactant"], row["Product"]))
    return by_index


def atom_symbols(material: str, seed: int, structures: dict) -> np.ndarray:
    item = structures["materials"][material]
    elements = list(item["elements_by_lammps_type"])
    path = ROOT / f"runtime/heating/ft_iter7/{material}/T{TEMPERATURE}/seed-{seed}/dump_nvt_freq-100.lammpstrj"
    index = index_lammps_dump(path)
    frame = read_lammps_frame(index, 0, type_map=elements, sort_by_id=True)
    return np.asarray([chemical_symbols[number] for number in frame.atomic_numbers])


def formula(atom_ids: frozenset[int], symbols: np.ndarray) -> str:
    counts = Counter(symbols[list(atom_ids)])
    return "".join(f"{symbol}{counts[symbol] if counts[symbol] != 1 else ''}" for symbol in ("H", "C", "N", "O", "Cl", "K") if counts[symbol])


def event_reconciliation(
    events: list[tuple[str, str]], donor_species: str, descendant_species: set[str],
    acceptor_species: str, destination_species: str,
) -> dict:
    donor_matches = [
        (left, right) for left, right in events
        if donor_species in left.split("+")
        and any(species in right.split("+") for species in descendant_species)
    ]
    destination_matches = [
        (left, right) for left, right in events
        if acceptor_species
        and acceptor_species in left.split("+")
        and destination_species in right.split("+")
    ]
    return {
        "reactionevent_rows_at_transition": len(events),
        "reactionevent_donor_match_count": len(donor_matches),
        "reactionevent_acceptor_match_count": len(destination_matches),
        "reactionevent_reconciled": bool(donor_matches) and (not acceptor_species or bool(destination_matches)),
    }


def classify_nh_exit(record: dict, before: list[dict], after: list[dict], symbols: np.ndarray) -> dict:
    heavy = atom_set(record["parent_heavy_ids_zero_based"])
    donor, donor_count = unique(
        before,
        lambda row: row["species"] == record["parent_smiles"] and heavy <= row["atoms"],
    )
    result = {
        "donor_match_count": donor_count,
        "donor_species_before": donor["species"] if donor else "",
        "donor_atom_ids_zero_based": ids(donor["atoms"]) if donor else "",
        "donor_n_atom_id_zero_based": "",
        "lost_h_atom_id_zero_based": "",
        "descendant_species_after": "",
        "destination_match_count": 0,
        "destination_species_after": "",
        "destination_atom_ids_zero_based": "",
        "destination_formula": "",
        "acceptor_match_count": 0,
        "acceptor_species_before": "",
        "acceptor_atom_ids_zero_based": "",
        "acceptor_formula": "",
        "broken_donor_h_bond": "",
        "formed_h_acceptor_bond": "",
        "assignment_status": "unresolved",
        "unresolved_reason": "",
    }
    if donor is None:
        result["unresolved_reason"] = "donor_membership_not_unique"
        return result

    descendants = [row for row in after if row["atoms"] & heavy]
    result["descendant_species_after"] = " || ".join(sorted(row["species"] for row in descendants))
    descendant_atoms = frozenset().union(*(row["atoms"] for row in descendants)) if descendants else frozenset()
    lost_atoms = donor["atoms"] - descendant_atoms
    lost_h = sorted(atom for atom in lost_atoms if symbols[atom] == "H")
    if len(lost_h) != 1:
        result["unresolved_reason"] = "lost_h_not_unique"
        return result
    hydrogen = lost_h[0]
    result["lost_h_atom_id_zero_based"] = hydrogen

    destination, destination_count = unique(after, lambda row: hydrogen in row["atoms"])
    result["destination_match_count"] = destination_count
    if destination is None:
        result["unresolved_reason"] = "destination_membership_not_unique"
        return result
    result["destination_species_after"] = destination["species"]
    result["destination_atom_ids_zero_based"] = ids(destination["atoms"])
    result["destination_formula"] = formula(destination["atoms"], symbols)

    broken = sorted(bond for bond in donor["bonds"] if hydrogen in bond and bond not in destination["bonds"])
    formed = sorted(bond for bond in destination["bonds"] if hydrogen in bond and bond not in donor["bonds"])
    result["broken_donor_h_bond"] = bonds(broken)
    result["formed_h_acceptor_bond"] = bonds(formed)
    if len(broken) != 1:
        result["unresolved_reason"] = "broken_donor_h_bond_not_unique"
        return result
    donor_partner = next(atom for atom in broken[0] if atom != hydrogen)
    result["donor_n_atom_id_zero_based"] = donor_partner
    if symbols[donor_partner] != "N":
        result["assignment_status"] = "coupled_or_reclassified"
        result["unresolved_reason"] = "broken_bond_partner_is_not_n"
        return result

    if destination["atoms"] == frozenset({hydrogen}) and not formed:
        result["assignment_status"] = "confirmed_explicit_h"
        return result

    destination_heavy = destination["atoms"] - {hydrogen}
    acceptor, acceptor_count = unique(
        before,
        lambda row: row is not donor and row["atoms"] == destination_heavy,
    )
    result["acceptor_match_count"] = acceptor_count
    if acceptor is None:
        result["unresolved_reason"] = "acceptor_membership_not_unique"
        return result
    result["acceptor_species_before"] = acceptor["species"]
    result["acceptor_atom_ids_zero_based"] = ids(acceptor["atoms"])
    result["acceptor_formula"] = formula(acceptor["atoms"], symbols)
    if len(formed) != 1:
        result["unresolved_reason"] = "formed_h_acceptor_bond_not_unique"
        return result
    acceptor_partner = next(atom for atom in formed[0] if atom != hydrogen)
    if acceptor_partner not in acceptor["atoms"]:
        result["unresolved_reason"] = "formed_bond_partner_not_in_acceptor"
        return result

    if (
        symbols[acceptor_partner] == "O"
        and formula(acceptor["atoms"], symbols) == "O4Cl"
        and formula(destination["atoms"], symbols) == "HO4Cl"
    ):
        result["assignment_status"] = "confirmed_direct_perchlorate"
    else:
        result["assignment_status"] = "confirmed_other_transfer"
    return result


def main() -> None:
    structures = yaml.safe_load(STRUCTURES.read_text())
    exits = pd.read_csv(EXITS)
    exits = exits[
        exits.material.isin(MATERIALS)
        & (exits.temperature_K == TEMPERATURE)
        & (exits.persistence_fs == PERSISTENCE_FS)
    ].copy()
    if len(exits) != 1728:
        raise ValueError(f"expected 1728 first exits, got {len(exits)}")

    output = []
    source_files = []
    for (material, seed), group in exits.groupby(["material", "seed"], sort=True):
        sidecar = TIMELINE_ROOT / material / f"T{TEMPERATURE}" / f"seed-{seed}"
        nh_group = group[group.operation == "H-:N"]
        needed_frames = set(nh_group.exit_frame.astype(int)) | set(nh_group.exit_frame.astype(int) - 1)
        timeline = read_timeline(sidecar / "molecules", needed_frames)
        event_indices = set(nh_group.exit_frame.astype(int) - 1)
        reaction_events = read_reaction_events(sidecar / "reactionevent", event_indices)
        symbols = atom_symbols(material, int(seed), structures)
        source_files.append({
            "material": material,
            "seed": int(seed),
            "molecules": str(sidecar / "molecules"),
            "molecules_sha256": sha256(sidecar / "molecules"),
            "reactionevent": str(sidecar / "reactionevent"),
            "reactionevent_sha256": sha256(sidecar / "reactionevent"),
        })
        for record in group.to_dict("records"):
            frame = int(record["exit_frame"])
            row = dict(record)
            row["transition_index"] = frame - 1
            row["transition_previous_frame"] = frame - 1
            row["transition_frame"] = frame
            if record["operation"] == "H-:N":
                classified = classify_nh_exit(record, timeline[frame - 1], timeline[frame], symbols)
                row.update(classified)
                descendants = set(value for value in classified["descendant_species_after"].split(" || ") if value)
                row.update(event_reconciliation(
                    reaction_events.get(frame - 1, []),
                    classified["donor_species_before"],
                    descendants,
                    classified["acceptor_species_before"],
                    classified["destination_species_after"],
                ))
            else:
                row.update({
                    "donor_match_count": 0,
                    "donor_species_before": "",
                    "donor_atom_ids_zero_based": "",
                    "donor_n_atom_id_zero_based": "",
                    "lost_h_atom_id_zero_based": "",
                    "descendant_species_after": "",
                    "destination_match_count": 0,
                    "destination_species_after": "",
                    "destination_atom_ids_zero_based": "",
                    "destination_formula": "",
                    "acceptor_match_count": 0,
                    "acceptor_species_before": "",
                    "acceptor_atom_ids_zero_based": "",
                    "acceptor_formula": "",
                    "broken_donor_h_bond": "",
                    "formed_h_acceptor_bond": "",
                    "assignment_status": "not_exact_nh",
                    "unresolved_reason": "not_exact_nh_operation",
                    "reactionevent_rows_at_transition": len(reaction_events.get(frame - 1, [])),
                    "reactionevent_donor_match_count": 0,
                    "reactionevent_acceptor_match_count": 0,
                    "reactionevent_reconciled": False,
                })
            row["molecule_timeline_source"] = str(sidecar / "molecules")
            row["reactionevent_source"] = str(sidecar / "reactionevent")
            output.append(row)
        print(f"linked {material}/{seed}", flush=True)

    links = pd.DataFrame(output).sort_values(["material", "seed", "site"])
    target = OUT / "e2_first_exit_atom_links.csv"
    links.to_csv(target, index=False)
    nh = links[links.operation == "H-:N"].copy()
    summary = (
        nh.groupby(["material", "seed", "assignment_status"], as_index=False)
        .size().rename(columns={"size": "count"})
    )
    totals = nh.groupby(["material", "seed"], as_index=False).size().rename(columns={"size": "exact_nh_total"})
    summary = summary.merge(totals, on=["material", "seed"], validate="many_to_one")
    summary["conditional_fraction"] = summary["count"] / summary["exact_nh_total"]
    summary["initial_site_fraction"] = summary["count"] / 192.0
    summary.to_csv(OUT / "e2_attribution_by_seed.csv", index=False)

    reasons = (
        nh.groupby(["material", "seed", "assignment_status", "unresolved_reason"], dropna=False, as_index=False)
        .size().rename(columns={"size": "count"})
    )
    reasons.to_csv(OUT / "e2_unresolved_reasons.csv", index=False)
    manifest = {
        "schema": "pap-h2.route-b-e2-onset/v1",
        "rows": int(len(links)),
        "exact_nh_rows": int(len(nh)),
        "assignment_counts": {key: int(value) for key, value in nh.assignment_status.value_counts().items()},
        "reactionevent_reconciled_rows": int(nh.reactionevent_reconciled.sum()),
        "frame_contract": "persistent first exit f linked only across molecule frames f-1 -> f; reaction-event index j=f-1",
        "classification_contract": "same lost H atom; exact pre-event acceptor atom set; explicit N-H and formed H-acceptor bond checks",
        "claim_limits": [
            "graph assignment is not an independent proton charge or spin measurement",
            "the ledger reports immediate onset destination, not later H fate",
            "non-N-H first exits are retained but not acceptor-classified",
        ],
        "inputs": source_files,
        "output": str(target),
        "output_sha256": sha256(target),
    }
    (OUT / "e2_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: manifest[key] for key in ("rows", "exact_nh_rows", "assignment_counts", "reactionevent_reconciled_rows")}, indent=2))


if __name__ == "__main__":
    main()
