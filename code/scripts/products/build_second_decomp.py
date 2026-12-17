#!/usr/bin/env python3
"""Enumerate two-edit A-site candidates and search exact ordered raw-DAG evidence."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys

import networkx as nx
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _lib.second_decomp import (CLASSES, atom_types_from_lammps, edge, edges, enumerate_candidates,
                               formula, graph_from_component, graph_smiles, parent_graph, sha256)


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def read_bonds(values):
    return {edge(*map(int, bond.split("-")[:2])) for bond in values}


def scan_database(path, material, seed, parent, lookup, elements, accepted, config):
    """Read every eligible one-edit occurrence and its producer/consumer events.

    No residence gate is applied to the second step. Detached H is excluded from
    the A-side structure, but the before/after event IDs retain its full context.
    """
    receipt = record(path)
    stamp = (path.stat().st_size, path.stat().st_mtime_ns)
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA temp_store=MEMORY")
    metadata = {r[0]: json.loads(r[1]) for r in db.execute("SELECT key,value FROM metadata")}
    if (metadata["material"] != material or metadata["seed"] != seed
            or metadata["last_traced_frame"] != config["last_frame"]
            or metadata["source_map_sha256"] != config["source_map_sha256"]):
        raise ValueError("DAG scope/provenance does not match explicit input manifest")

    @lru_cache(maxsize=16000)
    def component(cid):
        row = dict(db.execute("SELECT * FROM components WHERE id=?", (int(cid),)).fetchone())
        row["atoms"] = frozenset(json.loads(row["atoms"]))
        row["bonds"] = read_bonds(json.loads(row["bonds"]))
        return row

    def event(eid):
        row = dict(db.execute("SELECT * FROM events WHERE id=?", (int(eid),)).fetchone())
        for key in ("before_ids", "after_ids"):
            row[key] = json.loads(row[key])
        return row

    sources = list(db.execute("SELECT atom,initial_component,source_unit FROM sources WHERE source='A'"))
    owners = {int(r[0]): int(r[1]) for r in sources}
    units = {int(r[1]): r[2] for r in sources}
    roots = {}
    for cid in sorted(units):
        root = component(cid)
        if root["born_frame"] != 0:
            raise ValueError("A root is not an initial occurrence")
        graph = nx.Graph()
        graph.add_nodes_from((a, {"element": elements[a]}) for a in root["atoms"])
        graph.add_edges_from(root["bonds"])
        matcher = nx.algorithms.isomorphism.GraphMatcher(graph, parent,
                    node_match=lambda a, b: a["element"] == b["element"])
        mapping = next(matcher.isomorphisms_iter(), None)
        if mapping is None:
            raise ValueError("initial A graph is not isomorphic to the SMILES-validated reference")
        roots[cid] = {**root, "map": mapping, "heavy": frozenset(a for a in root["atoms"] if elements[a] in {"C", "N"})}
    if len(roots) != 192:
        raise ValueError(f"expected 192 initial A sites, got {len(roots)}")
    accepted_frames = {frozenset(map(int, row.parent_heavy_ids_zero_based.split(";"))): int(row.exit_frame)
                       for row in accepted.itertuples() if not bool(row.censored)}
    parent_formula = formula(parent)
    h_count = sum(d["element"] == "H" for _, d in parent.nodes(data=True))
    one_h_formula = parent_formula.replace(f"H{h_count}", f"H{h_count - 1}")
    first_states = {}
    counts = Counter()
    for row in db.execute("SELECT id,atoms,bonds,producer,born_frame FROM components WHERE formula IN (?,?)",
                          (parent_formula, one_h_formula)):
        counts["formula_screened_components"] += 1
        atoms = frozenset(json.loads(row["atoms"]))
        heavy = frozenset(a for a in atoms if elements[a] in {"C", "N"})
        root_ids = {owners.get(a) for a in heavy}
        if len(root_ids) != 1 or None in root_ids:
            continue
        root_id = next(iter(root_ids))
        root = roots[root_id]
        if heavy != root["heavy"] or not atoms <= root["atoms"]:
            continue
        bonds = read_bonds(json.loads(row["bonds"]))
        missing = root["bonds"] - bonds
        if len(missing) != 1 or bonds - root["bonds"] or not row["producer"]:
            continue
        first_edge = next(iter(missing))
        removed = root["atoms"] - atoms
        expected_removed = {a for a in first_edge if elements[a] == "H"}
        if removed != expected_removed:
            continue
        producer = event(row["producer"])
        if not any(component(cid)["atoms"] == root["atoms"] and component(cid)["bonds"] == root["bonds"]
                   for cid in producer["before_ids"]):
            counts["one_edit_not_produced_from_intact_parent"] += 1
            continue
        first_states[row["id"]] = {"root": root_id, "first_edge": first_edge,
                                   "event": row["producer"], "frame": row["born_frame"]}
    counts["eligible_first_step_occurrences"] = len(first_states)
    # TEMP tables are memory-only; the source database remains opened mode=ro.
    db.execute("CREATE TEMP TABLE wanted(id INTEGER PRIMARY KEY)")
    db.executemany("INSERT INTO wanted VALUES (?)", ((cid,) for cid in first_states))
    cursor = db.execute("SELECT e.id,e.frame,e.before_ids,e.after_ids,j.value AS first_id "
                        "FROM events e,json_each(e.before_ids) j JOIN wanted w ON w.id=j.value ORDER BY e.id")
    seen = set()
    matched = Counter()
    for row in cursor:
        cid = int(row["first_id"])
        if cid in seen:
            raise ValueError("component consumed more than once in occurrence DAG")
        seen.add(cid)
        counts["consumed_first_step_occurrences"] += 1
        first = first_states[cid]
        root = roots[first["root"]]
        products = [component(i) for i in json.loads(row["after_ids"])]
        descendants = [c for c in products if c["atoms"] & root["heavy"]]
        atoms = frozenset(a for c in descendants for a in c["atoms"])
        bonds = {b for c in descendants for b in c["bonds"]}
        if not atoms <= root["atoms"] or {a for a in atoms if elements[a] in {"C", "N"}} != root["heavy"]:
            counts["second_step_external_or_mixed_A_inventory"] += 1
            continue
        missing = root["bonds"] - bonds
        if len(missing) != 2 or first["first_edge"] not in missing or bonds - root["bonds"]:
            counts["second_step_not_one_additional_pure_deletion"] += 1
            continue
        removed = root["atoms"] - atoms
        if removed != {a for b in missing for a in b if elements[a] == "H"}:
            counts["second_step_inventory_mismatch"] += 1
            continue
        second_edge = next(iter(missing - {first["first_edge"]}))
        mapped = tuple(edge(root["map"][a], root["map"][b]) for a, b in (first["first_edge"], second_edge))
        candidate = lookup[mapped]
        anchored = accepted_frames.get(root["heavy"]) == first["frame"]
        candidate["raw_ordered_occurrences"] += 1
        candidate["first_step_accepted_exit_occurrences"] += int(anchored)
        candidate.setdefault("_sites", set()).add((seed, units[first["root"]]))
        counts["matched_ordered_occurrences"] += 1
        matched[candidate["id"]] += 1
        example = {"seed": seed, "source_unit": units[first["root"]], "initial_component": first["root"],
                   "first_event": first["event"], "second_event": int(row["id"]), "intermediate_component": cid,
                   "first_frame": first["frame"], "second_frame": int(row["frame"]),
                   "first_time_fs": first["frame"] * config["frame_fs"],
                   "second_time_fs": int(row["frame"]) * config["frame_fs"],
                   "first_step_matches_accepted_exit": anchored,
                   "first_broken_bond_global": list(first["first_edge"]), "second_broken_bond_global": list(second_edge),
                   "second_event_before_components": json.loads(row["before_ids"]),
                   "second_event_after_components": json.loads(row["after_ids"]),
                   "A_product_components": [c["id"] for c in descendants],
                   "global_to_parent_atom_map": {str(a): i for a, i in sorted(root["map"].items())}}
        example["detached_H_after_second_step"] = [
            {"atom": a, "component": c["id"], "graph_smiles": c["graph"],
             "neighbors": sorted(b if a == aa else aa for aa, b in c["bonds"] if a in (aa, b))}
            for a in sorted(removed) for c in products if a in c["atoms"] and not c["atoms"] & root["heavy"]
        ]
        example_rank = lambda e: (not e["first_step_matches_accepted_exit"], e["first_frame"], e["second_frame"], e["seed"])
        old = [e for e in candidate["examples"] if e["seed"] == seed]
        if not old or example_rank(example) < example_rank(old[0]):
            candidate["examples"] = [e for e in candidate["examples"] if e["seed"] != seed] + [example]
    db.close()
    if stamp != (path.stat().st_size, path.stat().st_mtime_ns):
        raise ValueError("source DAG changed during read-only evidence scan")
    return {"input": receipt, "material": material, "seed": seed, "metadata": metadata,
            "A_sites_checked": len(roots), "counts": dict(counts), "candidate_counts": dict(matched),
            "unconsumed_first_states_at_end": len(first_states) - len(seen)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.input_manifest.read_text())
    if config["schema"] != "pap-h2.second-decomp-input/v1":
        raise ValueError("unsupported input manifest")
    registry = json.loads((ROOT / config["site_registry"]).read_text())
    structures = yaml.safe_load((ROOT / config["structures_manifest"]).read_text())["materials"]
    exits = pd.read_csv(ROOT / config["persistent_exits"])
    config["source_map_sha256"] = sha256(ROOT / config["source_atom_stages"])
    inputs = [record(args.input_manifest), record(Path(__file__)), record(ROOT / "scripts/_lib/second_decomp.py")]
    inputs += [record(ROOT / config[k]) for k in ("site_registry", "structures_manifest", "persistent_exits", "source_atom_stages")]
    material_results = {}
    for material, item in config["materials"].items():
        selected = exits[exits.material.eq(material) & exits.temperature_K.eq(config["temperature_K"])]
        parent_smiles = selected.parent_smiles.unique()
        if len(parent_smiles) != 1:
            raise ValueError("expected one explicit parent graph per material")
        parent = parent_graph(ROOT / item["parent_xyz"], registry["materials"][material], parent_smiles[0])
        candidates, lookup, automorphisms = enumerate_candidates(parent, material)
        structure = structures[material]
        lammps_path = Path(structure["lammps_data"])
        elements = atom_types_from_lammps(lammps_path, structure["elements_by_lammps_type"])
        inputs += [record(ROOT / item["parent_xyz"]), record(lammps_path)]
        receipts = []
        for source in item["databases"]:
            print(f"Scanning {material} seed {source['seed']} ({len(candidates)} ordered variants)", flush=True)
            receipt = scan_database(ROOT / source["path"], material, source["seed"], parent, lookup, elements,
                                    selected[selected.seed.eq(source["seed"])], config)
            receipts.append(receipt)
            print(json.dumps(receipt["counts"]), flush=True)
        for candidate in candidates:
            candidate["status"] = "detected" if candidate["raw_ordered_occurrences"] else "not detected"
            candidate["detected_A_sites"] = len(candidate.pop("_sites", set()))
        material_results[material] = {"stem": item["stem"], "parent_xyz": item["parent_xyz"],
            "parent_reference_smiles": parent_smiles[0], "parent_graph_smiles": graph_smiles(parent),
            "atoms": [{"index": i, **parent.nodes[i]} for i in parent], "bonds": [list(e) for e in sorted(edges(parent))],
            "operation_classes": CLASSES[material], "automorphism_count": automorphisms,
            "ordered_atom_pair_count": len(lookup), "candidates": candidates, "database_receipts": receipts}
    result = {"schema": "pap-h2.second-decomp-review/v1", "config": config, "inputs": inputs,
              "scope": "all declared 1666 K DAGs; 0–100 ps, 10 fs frames; pure first deletion from exact intact parent followed immediately by a second pure deletion on the same mapped A skeleton",
              "not_detected_meaning": "No matching ordered raw graph pair in the declared databases and bounded two-deletion alphabet; not proof of chemical impossibility.",
              "limitations": ["Raw graph detections can include cutoff chatter; no second-step persistence filter or elementary-mechanism claim.",
                              "Counts are event occurrences, not rates, molecular yields or first-exit populations.",
                              "Candidate coordinates are frozen ORCA-parent coordinates, not relaxed second-step geometries.",
                              "Explicit-atom graph SMILES do not assign product charge, spin or formal bond order.",
                              "Graph automorphisms ignore crystal environment and stereochemistry; orbit counts retain every original ordered bond pair.",
                              "C-C opening is included only as an exploratory structure-review extension."],
              "materials": material_results}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / "second_decomp_catalog.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    rows = [{"material": m, **{k: c[k] for k in ("id", "first_class", "second_class", "status", "formula", "component_count", "equivalent_ordered_atom_edits", "raw_ordered_occurrences", "first_step_accepted_exit_occurrences", "detected_A_sites", "final_graph_id", "product_graph_smiles")}}
            for m, data in material_results.items() for c in data["candidates"]]
    pd.DataFrame(rows).to_csv(args.output_dir / "second_decomp_summary.csv", index=False)
    print(json.dumps({"catalog": str(target), "variants": len(rows), "detected": sum(r["status"] == "detected" for r in rows)}))


if __name__ == "__main__":
    main()