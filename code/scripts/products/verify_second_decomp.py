#!/usr/bin/env python3
"""Verify accepted-cohort next events and checkpoint two-edit-like occupancy."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _lib.second_decomp import atom_types_from_lammps, sha256
from _lib.second_decomp_verification import ReadOnlyDAG, StateClassifier, gated_class, ids, next_event_set, transition, union_state


def receipt(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def write_csv(rows, path):
    data = pd.DataFrame(rows)
    for column in data:
        if any(isinstance(v, (list, tuple, dict)) for v in data[column]):
            data[column] = data[column].map(lambda v: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, tuple, dict)) else v)
    data.to_csv(path, index=False)


def verify_database(path, material, seed, exits, data, elements, scope, checkpoints):
    database_receipt = receipt(path)
    expected = next(r["input"]["sha256"] for r in data["database_receipts"] if r["seed"] == seed)
    if database_receipt["sha256"] != expected:
        raise ValueError("DAG hash differs from the audited second-step catalog input")
    reader = ReadOnlyDAG(path, elements, scope["last_frame"])
    frame_fs, horizon = scope["frame_fs"], scope["last_frame"]
    try:
        if (reader.metadata["material"] != material or reader.metadata["seed"] != seed
                or reader.metadata["last_traced_frame"] != horizon or reader.metadata["frames"] != horizon + 1
                or reader.metadata["source_map_sha256"] != sha256(ROOT / scope["source_atom_stages"])):
            raise ValueError("DAG metadata/source-map mismatch")
        if reader.indexed_events != reader.metadata["events"]:
            raise ValueError("event consumer index is incomplete")
        root_lookup = {frozenset(a): root for root, a in reader.root_atoms.items()}
        if len(root_lookup) != 192 or len(exits) != 192:
            raise ValueError("expected 192 A sites and accepted-exit records per seed")
        cohort, requests = {}, defaultdict(set)
        for row in exits.itertuples(index=False):
            root = root_lookup.get(ids(row.parent_atom_ids_zero_based))
            if root is None or root in cohort:
                raise ValueError("accepted site cannot be uniquely matched by initial atom membership")
            heavy = frozenset(a for a in reader.root_atoms[root] if elements[a] in {"C", "N"})
            if heavy != ids(row.parent_heavy_ids_zero_based):
                raise ValueError("accepted heavy-atom membership mismatch")
            censored = str(row.censored).lower() == "true"
            frame = horizon + 1 if censored else int(row.exit_frame)
            if not censored and (frame * frame_fs != row.exit_time_fs or row.persistence_fs != 500):
                raise ValueError("accepted onset time/resolution mismatch")
            unit = {reader.sources[a]["unit"] for a in reader.root_atoms[root]}
            if len(unit) != 1:
                raise ValueError("nonunique source-unit label")
            cohort[root] = {"root": root, "site": int(row.site), "source_unit": unit.pop(),
                            "exit_frame": frame, "censored": censored, "heavy": heavy,
                            "parent_smiles": row.parent_smiles, "accepted_operation": str(row.operation)}
            if not censored:
                requests[max(0, frame - 1)].add(root)
                requests[frame].add(root)
        for frame in checkpoints:
            requests[frame].update(cohort)
        carriers, snapshots = reader.snapshots(requests, checkpoints)
        classifier = StateClassifier(data, elements, reader.heavy_owner)
        records, alignments = [], {}
        def components(cids):
            return [reader.comp(cid) for cid in sorted(set(cids))]
        def strict_parent(cids, site):
            return len(cids) == 1 and reader.comp(cids[0]).raw_graph == site["parent_smiles"]
        for root, site in sorted(cohort.items()):
            frame = site["exit_frame"]
            row = {"material": material, "seed": seed, "site": site["site"], "source_unit": site["source_unit"],
                   "initial_component": root, "accepted_operation": site["accepted_operation"],
                   "first_exit_censored": site["censored"], "exit_frame": None if site["censored"] else frame,
                   "exit_time_fs": None if site["censored"] else frame * frame_fs,
                   "anchor_status": "first_exit_censored" if site["censored"] else "unresolved",
                   "first_class": "unresolved", "successor_status": "not_evaluated"}
            if site["censored"] or frame <= 0:
                records.append(row); alignments[root] = row["anchor_status"]; continue
            before_ids, after_ids = carriers[root, frame - 1], carriers[root, frame]
            before, after = components(before_ids), components(after_ids)
            before_state, after_state = classifier.classify(root, before), classifier.classify(root, after)
            anchor_events = {c.consumer for c in before if c.death == frame and c.consumer}
            anchor_events.update(c.producer for c in after if c.born == frame and c.producer)
            aligned = strict_parent(before_ids, site) and not strict_parent(after_ids, site) and bool(anchor_events)
            row.update({"anchor_status": "aligned" if aligned else "raw_parent_or_event_mismatch",
                        "anchor_event_ids": sorted(anchor_events), "anchor_before_components": sorted(before_ids),
                        "anchor_after_components": sorted(after_ids), "pre_anchor_class": before_state["state_class"],
                        "first_product_class": after_state["state_class"],
                        "strict_parent_before": strict_parent(before_ids, site), "strict_parent_after": strict_parent(after_ids, site)})
            first = transition(before, after, site["heavy"], elements, after_state, len(anchor_events))
            row["first_class"] = first["change_class"]
            alignments[root] = row["anchor_status"]
            if not aligned:
                records.append(row); continue
            next_frame, next_ids = next_event_set(after, horizon)
            if next_frame is None:
                row.update(successor_status="right_censored_no_successor", next_event_ids=[],
                           waiting_fs=(horizon - frame) * frame_fs, successor_right_censored=True)
                records.append(row); continue
            events = [reader.event(eid) for eid in next_ids]
            if next_frame <= frame or any(e["frame"] != next_frame for e in events):
                raise ValueError("successor must be strictly later than the aligned onset")
            consumed = {cid for event in events for cid in event["before"]}
            produced = {cid for event in events for cid in event["after"]
                        if reader.comp(cid).atoms & site["heavy"]}
            next_carriers = components((set(after_ids) - consumed) | produced)
            next_state = classifier.classify(root, next_carriers)
            result = transition(after, next_carriers, site["heavy"], elements, next_state, len(events))
            end_frame, end_events = next_event_set(next_carriers, horizon)
            first_atoms, first_bonds = union_state(after)
            final_atoms, final_bonds = union_state(next_carriers)
            root_component = reader.comp(root)
            exact_return = final_atoms == root_component.atoms and final_bonds == root_component.bonds
            raw_return = strict_parent([c.cid for c in next_carriers], site)
            row.update({"successor_status": "observed", "next_event_ids": list(next_ids), "next_frame": next_frame,
                        "waiting_fs": (next_frame - frame) * frame_fs, "successor_right_censored": False,
                        "second_class": result["change_class"], "successor_flags": result,
                        "next_before_context": sorted({cid for e in events for cid in e["before"]}),
                        "next_after_context": sorted({cid for e in events for cid in e["after"]}),
                        "next_site_carriers": [c.cid for c in next_carriers],
                        "second_product_class": next_state["state_class"], "second_state_id": next_state["state_id"],
                        "second_state_family": next_state["state_family"],
                        "exact_original_atom_bond_recovery": exact_return, "raw_parent_recovery": raw_return,
                        "raw_parent_recovery_inside_500fs": raw_return and (next_frame - frame) * frame_fs < 500,
                        "second_component_residence_fs": ((horizon if end_frame is None else end_frame) - next_frame) * frame_fs,
                        "second_residence_right_censored": end_frame is None, "second_state_next_events": list(end_events),
                        "first_carrier_contains_foreign_H": any(elements[a] == "H" for a in first_atoms - root_component.atoms),
                        "second_carrier_contains_foreign_H": any(elements[a] == "H" for a in final_atoms - root_component.atoms)})
            records.append(row)
        site_rows, weight_rows, coverage = [], [], []
        for frame in checkpoints:
            states = {}
            for root, site in sorted(cohort.items()):
                cids = carriers[root, frame]
                comps = components(cids)
                state = classifier.classify(root, comps)
                states[root] = state
                gated = gated_class(state, frame, site["exit_frame"], site["censored"])
                if frame >= site["exit_frame"] and alignments[root] != "aligned":
                    gated = ("alignment_unresolved", "", "")
                site_rows.append({"material": material, "seed": seed, "frame": frame, "time_fs": frame * frame_fs,
                                  "site": site["site"], "source_unit": site["source_unit"], "initial_component": root,
                                  "carrier_ids": sorted(cids), "raw_state_class": state["state_class"],
                                  "raw_state_id": state["state_id"], "raw_state_family": state["state_family"],
                                  "gated_state_class": gated[0], "gated_state_id": gated[1], "gated_state_family": gated[2],
                                  "component_count": state["component_count"], "mixed_A_heavy": state["mixed_A_heavy"],
                                  "external_elements": state["external_elements"]})
            totals = Counter()
            for cid in snapshots[frame]:
                c = reader.comp(cid)
                owners = {reader.heavy_owner[a] for a in c.atoms if a in reader.heavy_owner}
                state = states[next(iter(owners))] if len(owners) == 1 else None
                matched = state is not None and state["state_class"] == "two_edit_like"
                raw_label = (state["state_id"], state["state_family"]) if matched else ("other", "not_two_edit_like")
                for atom in c.atoms:
                    if atom not in reader.weights:
                        continue  # Explicit unmapped_K inventory is excluded from A/X weights.
                    source = reader.sources[atom]
                    gated_label = raw_label
                    if source["source"] == "A":
                        origin = cohort[source["root"]]
                        if origin["censored"] or frame < origin["exit_frame"]:
                            gated_label = ("other", "not_two_edit_like")
                        elif alignments[source["root"]] != "aligned":
                            gated_label = ("unresolved", "gate_alignment_unresolved")
                    for mode, label in (("raw", raw_label), ("accepted_gated", gated_label)):
                        totals[mode, source["source"], *label] += reader.weights[atom]
            for mode in ("raw", "accepted_gated"):
                for source, expected in (("A", 192), ("X", 576)):
                    actual = sum(v for k, v in totals.items() if k[:2] == (mode, source))
                    if not np.isclose(actual, expected, atol=1e-7):
                        raise ValueError("checkpoint source-equivalent conservation failed")
                    coverage.append({"material": material, "seed": seed, "frame": frame, "mode": mode,
                                     "source": source, "source_equivalents": actual, "expected": expected})
            for (mode, source, state_id, family), weight in totals.items():
                weight_rows.append({"material": material, "seed": seed, "frame": frame, "time_fs": frame * frame_fs,
                                    "mode": mode, "source": source, "state_id": state_id, "state_family": family,
                                    "source_equivalents": weight, "percent_of_768": weight / 768 * 100})
        stats = {"material": material, "seed": seed, "input": database_receipt,
                 "metadata": reader.metadata, "initial_sites": len(cohort), "indexed_events": reader.indexed_events,
                 "anchor_status_counts": dict(Counter(r["anchor_status"] for r in records)),
                 "successor_status_counts": dict(Counter(r["successor_status"] for r in records)),
                 "raw_recovery_inside_window": sum(r.get("raw_parent_recovery_inside_500fs", False) for r in records),
                 "checkpoint_count": len(checkpoints), "tracked_atom_partition_verified": True,
                 "all_source_totals_verified": True}
        return records, site_rows, weight_rows, coverage, list(classifier.states.values()), stats
    finally:
        reader.close()


def summaries(next_rows, site_rows, weight_rows, dictionary):
    next_frame, sites, weights = pd.DataFrame(next_rows), pd.DataFrame(site_rows), pd.DataFrame(weight_rows)
    for column in ("second_class", "waiting_fs"):
        if column not in next_frame:
            next_frame[column] = None
    branch_rows = []
    outcomes = sorted(set(next_frame.loc[next_frame.successor_status.eq("observed"), "second_class"].dropna()) | {"no_successor"})
    first_classes = sorted(next_frame.loc[next_frame.anchor_status.eq("aligned"), "first_class"].unique())
    for (material, seed), group in next_frame.groupby(["material", "seed"]):
        aligned = group[group.anchor_status.eq("aligned")]
        for first in first_classes:
            cohort = aligned[aligned.first_class.eq(first)]
            for outcome in outcomes:
                selected = cohort[cohort.successor_status.eq("right_censored_no_successor")] if outcome == "no_successor" else cohort[cohort.get("second_class").eq(outcome)]
                branch_rows.append({"material": material, "seed": seed, "first_class": first, "second_class": outcome,
                                    "count": len(selected), "conditional_denominator": len(cohort),
                                    "fraction": len(selected) / len(cohort) if len(cohort) else None,
                                    "waiting_median_fs": selected.waiting_fs.median() if len(selected) else None,
                                    "initial_site_denominator": len(group), "aligned_denominator": len(aligned)})
    state_rows = []
    for mode in ("raw", "gated"):
        class_col, id_col, family_col = (mode + suffix for suffix in ("_state_class", "_state_id", "_state_family"))
        for material, group in sites.groupby("material"):
            keys = sorted(set(zip(group[class_col], group[id_col], group[family_col]))
                          | {("two_edit_like", s["state_id"], s["state_family"]) for s in dictionary[material]})
            for (seed, frame), snapshot in group.groupby(["seed", "frame"]):
                if len(snapshot) != 192:
                    raise ValueError("site checkpoint denominator changed")
                counts = Counter(zip(snapshot[class_col], snapshot[id_col], snapshot[family_col]))
                for key in keys:
                    state_rows.append({"material": material, "seed": seed, "frame": frame,
                                       "time_fs": snapshot.time_fs.iloc[0], "mode": mode,
                                       "state_class": key[0], "state_id": key[1], "state_family": key[2],
                                       "site_count": counts[key], "percent_of_192": counts[key] / 192 * 100})
    # Explicit zeros before seed-level pooling; do not treat individual sites as replicas.
    dense_weights = []
    for material, group in weights.groupby("material"):
        keys = sorted(set(zip(group.state_id, group.state_family))
                  | {(s["state_id"], s["state_family"]) for s in dictionary[material]})
        index = group.set_index(["seed", "frame", "mode", "source", "state_id", "state_family"])
        for seed in sorted(group.seed.unique()):
            for frame in sorted(group.frame.unique()):
                time_fs = int(group[group.frame.eq(frame)].time_fs.iloc[0])
                for mode in ("raw", "accepted_gated"):
                    for source in ("A", "X"):
                        for state_id, family in keys:
                            key = (seed, frame, mode, source, state_id, family)
                            value = float(index.loc[key, "source_equivalents"]) if key in index.index else 0.
                            dense_weights.append({"material": material, "seed": seed, "frame": frame, "time_fs": time_fs,
                                                  "mode": mode, "source": source, "state_id": state_id,
                                                  "state_family": family, "source_equivalents": value, "percent_of_768": value / 768 * 100})
    return branch_rows, state_rows, dense_weights


def pool_seed_values(data, keys, value):
    return data.groupby(keys, dropna=False)[value].agg(
        mean="mean", sd="std", seed_min="min", seed_max="max", n_seeds="count").reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--material", choices=["DAP-2", "PAP-2", "PAP-H2"])
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    config = json.loads(args.input_manifest.read_text())
    if config["schema"] != "pap-h2.second-decomp-verification-input/v1" or set(config["materials"]) != {"DAP-2", "PAP-2", "PAP-H2"}:
        raise ValueError("unexpected verification scope")
    source_path, catalog_path = ROOT / config["source_manifest"], ROOT / config["catalog"]
    scope, catalog = json.loads(source_path.read_text()), json.loads(catalog_path.read_text())
    frames = sorted({t // scope["frame_fs"] for t in config["checkpoints_fs"]})
    if any(t % scope["frame_fs"] for t in config["checkpoints_fs"]) or max(frames) > scope["last_frame"]:
        raise ValueError("checkpoints do not match native frame spacing")
    exits = pd.read_csv(ROOT / scope["persistent_exits"])
    exits = exits[exits.material.isin(config["materials"]) & exits.temperature_K.eq(scope["temperature_K"])]
    structures = yaml.safe_load((ROOT / scope["structures_manifest"]).read_text())["materials"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    next_rows, site_rows, weight_rows, coverage, states, runs = [], [], [], [], {}, []
    for material in config["materials"]:
        if args.material and material != args.material:
            continue
        structure = structures[material]
        elements = atom_types_from_lammps(Path(structure["lammps_data"]), structure["elements_by_lammps_type"])
        for source in scope["materials"][material]["databases"]:
            seed = source["seed"]
            if args.seed and seed != args.seed:
                continue
            print(f"Verifying {material} seed {seed}", flush=True)
            result = verify_database(ROOT / source["path"], material, seed, exits[exits.material.eq(material) & exits.seed.eq(seed)],
                                     catalog["materials"][material], elements, scope, frames)
            nr, sr, wr, cr, dictionary, run = result
            next_rows.extend(nr); site_rows.extend(sr); weight_rows.extend(wr); coverage.extend(cr)
            states[material] = dictionary; runs.append(run)
            print(json.dumps({k: run[k] for k in ("material", "seed", "anchor_status_counts", "successor_status_counts", "raw_recovery_inside_window")}), flush=True)
    if not runs:
        raise ValueError("no requested input trajectory found")
    branches, occupancy, weighted = summaries(next_rows, site_rows, weight_rows, states)
    outputs = {"site_next_events.csv": next_rows, "site_checkpoint_audit.csv": site_rows,
               "branch_by_seed.csv": branches, "state_occupancy_by_seed.csv": occupancy,
               "state_source_equivalents_by_seed.csv": weighted, "conservation_audit.csv": coverage}
    for name, rows in outputs.items():write_csv(rows, args.output_dir / name)
    site_data, weight_data = pd.DataFrame(occupancy), pd.DataFrame(weighted)
    site_keys = ["material", "frame", "time_fs", "mode", "state_class", "state_id", "state_family"]
    site_pooled = pool_seed_values(site_data, site_keys, "percent_of_192")
    source_seed = weight_data.groupby(["material", "seed", "frame", "time_fs", "mode", "state_id", "state_family"], as_index=False).source_equivalents.sum()
    source_seed["percent_of_768"] = source_seed.source_equivalents / 768 * 100
    source_pooled = pool_seed_values(source_seed, ["material", "frame", "time_fs", "mode", "state_id", "state_family"], "percent_of_768")
    family_sites = site_data.groupby(["material", "seed", "frame", "time_fs", "mode", "state_class", "state_family"], as_index=False).percent_of_192.sum()
    family_source = source_seed.groupby(["material", "seed", "frame", "time_fs", "mode", "state_family"], as_index=False).percent_of_768.sum()
    pooled = {
        "state_site_occupancy_pooled.csv": site_pooled,
        "state_source_occupancy_pooled.csv": source_pooled,
        "family_site_occupancy_pooled.csv": pool_seed_values(family_sites, ["material", "frame", "time_fs", "mode", "state_class", "state_family"], "percent_of_192"),
        "family_source_occupancy_pooled.csv": pool_seed_values(family_source, ["material", "frame", "time_fs", "mode", "state_family"], "percent_of_768"),
    }
    for name, table in pooled.items():table.to_csv(args.output_dir / name, index=False)
    (args.output_dir / "state_dictionary.json").write_text(json.dumps(states, indent=2) + "\n")
    report = {"schema": "pap-h2.second-decomp-verification/v1", "config": config, "runs": runs,
              "status": "computed_requires_scientific_review", "initial_sites": len(next_rows),
              "is_full_nine_trajectory_run": len(runs) == 9,
              "run_filter": {"material": args.material, "seed": args.seed},
              "inputs": [receipt(p) for p in (args.input_manifest, source_path, catalog_path, ROOT / scope["persistent_exits"],
                                               ROOT / scope["structures_manifest"], ROOT / scope["source_atom_stages"])],
              "code": [receipt(Path(__file__)), receipt(ROOT / "scripts/_lib/second_decomp_verification.py"), receipt(ROOT / "scripts/_lib/second_decomp.py")],
              "outputs": [receipt(args.output_dir / name) for name in [*outputs, *pooled, "state_dictionary.json"]],
              "definitions": {"successor": config["successor_definition"],
                              "residence": "until the next C/N-carrier occurrence event, not a coalesced chemical-state lifetime; censored at 100 ps",
                              "source_equivalents": "unique live components belonging to a graph-matched whole-site two-edit-like state, possibly disconnected; A atom gate uses its own source site's onset; other and unresolved retain total 768",
                              "statistics": "three trajectories are the replication unit; no site-level significance tests",
                              "scope": "No plots, manuscript, DAG, current Sankey assignments or original population tables were modified"}}
    (args.output_dir / "analysis_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"initial_sites": len(next_rows), "runs": len(runs), "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()