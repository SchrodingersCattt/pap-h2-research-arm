#!/usr/bin/env python3
"""Independently re-index consumers in SQLite and audit second-step statistics."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _lib.second_decomp import atom_types_from_lammps, graph_smiles, sha256
from _lib.second_decomp_verification import Component, StateClassifier, gated_class, ids, next_event_set, state_graph, transition, union_state


def unpack(value):
    return json.loads(value) if isinstance(value, str) and value else []


def check(manifest_path):
    folder = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    if not manifest["is_full_nine_trajectory_run"] or manifest["initial_sites"] != 1728:
        raise ValueError("full validation requires the complete nine-trajectory cohort")
    for item in [*manifest["inputs"], *manifest["code"], *manifest["outputs"], *[r["input"] for r in manifest["runs"]]]:
        path = Path(item["path"])
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError("input/code/output hash mismatch: " + str(path))
    config = manifest["config"]
    scope = json.loads((ROOT / config["source_manifest"]).read_text())
    catalog = json.loads((ROOT / config["catalog"]).read_text())
    exits = pd.read_csv(ROOT / scope["persistent_exits"])
    exits = exits[exits.material.isin(config["materials"]) & exits.temperature_K.eq(scope["temperature_K"])]
    structures = yaml.safe_load((ROOT / scope["structures_manifest"]).read_text())["materials"]
    events = pd.read_csv(folder / "site_next_events.csv").fillna({"second_state_id": "", "second_state_family": ""})
    snapshots = pd.read_csv(folder / "site_checkpoint_audit.csv").fillna({"raw_state_id": "", "gated_state_id": "", "raw_state_family": "", "gated_state_family": ""})
    weights = pd.read_csv(folder / "state_source_equivalents_by_seed.csv")
    sites = pd.read_csv(folder / "state_occupancy_by_seed.csv").fillna({"state_id": "", "state_family": ""})
    if events.duplicated(["material", "seed", "initial_component"]).any() or snapshots.duplicated(["material", "seed", "initial_component", "frame"]).any():
        raise ValueError("duplicate site/event or site/checkpoint rows")
    runs = []
    for run in manifest["runs"]:
        material, seed = run["material"], run["seed"]
        event_rows = events[events.material.eq(material) & events.seed.eq(seed)]
        snapshot_rows = snapshots[snapshots.material.eq(material) & snapshots.seed.eq(seed)]
        selected_exits = exits[exits.material.eq(material) & exits.seed.eq(seed)].set_index("site")
        if len(event_rows) != 192 or not event_rows.anchor_status.eq("aligned").all():
            raise ValueError("incomplete aligned cohort; cannot silently validate a filtered subset")
        wanted = set()
        for column in ("anchor_before_components", "anchor_after_components", "next_site_carriers"):
            for value in event_rows[column]:wanted.update(unpack(value))
        for value in snapshot_rows.carrier_ids:wanted.update(unpack(value))
        path = Path(run["input"]["path"])
        stamp = path.stat().st_size, path.stat().st_mtime_ns
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute("CREATE TEMP TABLE watched(id INTEGER PRIMARY KEY)")
            db.executemany("INSERT INTO watched VALUES (?)", ((int(cid),) for cid in sorted(wanted)))
            consumers = {}
            # Independent SQL JSON expansion, not the analyzer's numpy index.
            query = "SELECT j.value,e.id,e.frame FROM events e,json_each(e.before_ids) j JOIN watched w ON w.id=j.value"
            for cid, eid, frame in db.execute(query):
                if cid in consumers:
                    raise ValueError("duplicate consumer in independent SQL index")
                consumers[int(cid)] = (int(eid), int(frame))
            cache = {}
            def comp(cid):
                cid = int(cid)
                if cid not in cache:
                    raw, atoms, bonds, producer, born = db.execute("SELECT graph,atoms,bonds,producer,born_frame FROM components WHERE id=?", (cid,)).fetchone()
                    consumer, death = consumers.get(cid, (0, scope["last_frame"] + 1))
                    cache[cid] = Component(cid, born, death, producer, consumer, frozenset(json.loads(atoms)),
                                           frozenset(tuple(sorted(map(int, b.split("-")[:2]))) for b in json.loads(bonds)), raw)
                return cache[cid]
            def component_list(cids):return [comp(cid) for cid in sorted(set(cids))]
            def event(eid):
                frame, before, after = db.execute("SELECT frame,before_ids,after_ids FROM events WHERE id=?", (int(eid),)).fetchone()
                return frame, json.loads(before), json.loads(after)
            structure = structures[material]
            elements = atom_types_from_lammps(Path(structure["lammps_data"]), structure["elements_by_lammps_type"])
            sources = {a: (r, s) for a, r, s in db.execute("SELECT atom,initial_component,source FROM sources")}
            source_counts = Counter(sources.values())
            heavy_owner = {a: r for a, (r, s) in sources.items() if s == "A" and elements[a] in {"C", "N"}}
            classifier = StateClassifier(catalog["materials"][material], elements, heavy_owner)
            roots = {}
            identity_only_after_successor = 0
            for row in event_rows.itertuples(index=False):
                accepted = selected_exits.loc[row.site]
                root = int(row.initial_component)
                if comp(root).atoms != ids(accepted.parent_atom_ids_zero_based) or int(row.exit_frame) != int(accepted.exit_frame):
                    raise ValueError("accepted membership/onset mismatch")
                roots[root] = accepted
                heavy = ids(accepted.parent_heavy_ids_zero_based)
                before = component_list(unpack(row.anchor_before_components))
                after = component_list(unpack(row.anchor_after_components))
                if len(before) != 1 or before[0].raw_graph != accepted.parent_smiles:
                    raise ValueError("anchor not preceded by raw parent")
                if not all(c.born <= row.exit_frame - 1 < c.death for c in before) or not all(c.born <= row.exit_frame < c.death for c in after):
                    raise ValueError("anchor interval convention mismatch")
                anchor_ids = {c.consumer for c in before if c.death == row.exit_frame and c.consumer}
                anchor_ids.update(c.producer for c in after if c.born == row.exit_frame and c.producer)
                if anchor_ids != set(unpack(row.anchor_event_ids)):
                    raise ValueError("anchor event set mismatch")
                first_state = classifier.classify(root, after)
                if transition(before, after, heavy, elements, first_state, len(anchor_ids))["change_class"] != row.first_class:
                    raise ValueError("first-event reporting class mismatch")
                frame, next_ids = next_event_set(after, scope["last_frame"])
                if list(next_ids) != unpack(row.next_event_ids) or frame != row.next_frame:
                    raise ValueError("successor is not the earliest immediate carrier consumer")
                consumed, produced = set(), set()
                for eid in next_ids:
                    actual_frame, b, a = event(eid)
                    if actual_frame != frame:raise ValueError("tied event frame mismatch")
                    consumed.update(b); produced.update(a)
                expected = ({c.cid for c in after} - consumed) | {cid for cid in produced if comp(cid).atoms & heavy}
                if expected != set(unpack(row.next_site_carriers)):
                    raise ValueError("unchanged or newly produced carrier was dropped")
                if consumed != set(unpack(row.next_before_context)) or produced != set(unpack(row.next_after_context)):
                    raise ValueError("full event context mismatch")
                result = component_list(expected)
                state = classifier.classify(root, result)
                change = transition(after, result, heavy, elements, state, len(next_ids))
                if state["state_id"] != row.second_state_id or state["state_class"] != row.second_product_class or change != unpack(row.successor_flags) or change["change_class"] != row.second_class:
                    raise ValueError("successor connectivity/classification mismatch")
                if row.waiting_fs != (frame - row.exit_frame) * scope["frame_fs"]:
                    raise ValueError("waiting-time mismatch")
                death, following = next_event_set(result, scope["last_frame"])
                residence = ((scope["last_frame"] if death is None else death) - frame) * scope["frame_fs"]
                if row.second_component_residence_fs != residence or bool(row.second_residence_right_censored) != (death is None):
                    raise ValueError("residence/horizon mismatch")
                if list(following) != unpack(row.second_state_next_events):
                    raise ValueError("post-successor consumer set mismatch")
                raw_recovery = len(result) == 1 and result[0].raw_graph == accepted.parent_smiles
                if bool(row.raw_parent_recovery) != raw_recovery or bool(row.raw_parent_recovery_inside_500fs) != (raw_recovery and row.waiting_fs < 500):
                    raise ValueError("parent-recovery audit mismatch")
                if following:
                    lost, new = set(), set()
                    for eid in following:
                        _, b, a = event(eid);lost.update(b);new.update(a)
                    next_state = component_list(({c.cid for c in result} - lost) | {cid for cid in new if comp(cid).atoms & heavy})
                    identity_only_after_successor += graph_smiles(state_graph(result, elements)) == graph_smiles(state_graph(next_state, elements))
            expected_weights = Counter()
            expected_sites = Counter()
            for frame, group in snapshot_rows.groupby("frame"):
                matched_components = {}
                if len(group) != 192:raise ValueError("checkpoint site coverage mismatch")
                for row in group.itertuples(index=False):
                    root = int(row.initial_component);accepted = roots[root]
                    current = component_list(unpack(row.carrier_ids))
                    if not all(c.born <= frame < c.death for c in current):raise ValueError("checkpoint component not live")
                    state = classifier.classify(root, current)
                    if (state["state_class"], state["state_id"], state["state_family"]) != (row.raw_state_class, row.raw_state_id, row.raw_state_family):
                        raise ValueError("checkpoint classification mismatch")
                    gated = gated_class(state, frame, int(accepted.exit_frame), bool(accepted.censored))
                    if gated != (row.gated_state_class, row.gated_state_id, row.gated_state_family):raise ValueError("checkpoint gate mismatch")
                    for mode, values in (("raw", (row.raw_state_class, row.raw_state_id, row.raw_state_family)), ("gated", gated)):
                        expected_sites[frame, mode, *values] += 1
                    if state["state_class"] == "two_edit_like":
                        for c in current:
                            if c.cid in matched_components:raise ValueError("same component assigned to multiple matched sites")
                            matched_components[c.cid] = state["state_id"]
                for cid, state_id in matched_components.items():
                    for atom in comp(cid).atoms:
                        origin, source = sources[atom]
                        if source not in {"A", "X"}:continue
                        value = 1 / source_counts[origin, source]
                        expected_weights[frame, "raw", source, state_id] += value
                        if source == "X" or (not bool(roots[origin].censored) and frame >= roots[origin].exit_frame):
                            expected_weights[frame, "accepted_gated", source, state_id] += value
                for mode in ("raw", "accepted_gated"):
                    for source, total in (("A", 192), ("X", 576)):
                        expected_weights[frame, mode, source, "other"] = total - sum(v for k, v in expected_weights.items() if k[:3] == (frame, mode, source))
            for row in weights[weights.material.eq(material) & weights.seed.eq(seed)].itertuples(index=False):
                if not np.isclose(row.source_equivalents, expected_weights[row.frame, row.mode, row.source, row.state_id], atol=1e-8):
                    raise ValueError("source-equivalent occupancy mismatch")
            for row in sites[sites.material.eq(material) & sites.seed.eq(seed)].itertuples(index=False):
                if row.site_count != expected_sites[row.frame, row.mode, row.state_class, row.state_id, row.state_family]:
                    raise ValueError("site-count occupancy mismatch")
            runs.append({"material": material, "seed": seed, "checked_anchors_and_next_events": len(event_rows),
                         "checked_site_checkpoints": len(snapshot_rows), "independent_sql_consumers": len(consumers),
                         "same_connectivity_at_following_carrier_event": int(identity_only_after_successor),
                         "source_equivalent_and_site_counts_reproduced": True})
            print(json.dumps(runs[-1]), flush=True)
        finally:
            db.close()
            if stamp != (path.stat().st_size, path.stat().st_mtime_ns):raise ValueError("source database changed during validation")
    for mode in ("raw", "gated"):
        totals = sites[sites['mode'].eq(mode)].groupby(["material", "seed", "frame"]).site_count.sum()
        if not totals.eq(192).all():raise ValueError("site totals do not conserve 192")
    for (material, seed, frame, mode, source), total in weights.groupby(["material", "seed", "frame", "mode", "source"]).source_equivalents.sum().items():
        if not np.isclose(total, 192 if source == "A" else 576):raise ValueError("source totals do not conserve 192/576")
    branches = pd.read_csv(folder / "branch_by_seed.csv")
    for _, group in branches.groupby(["material", "seed", "first_class"]):
        denominator = group.conditional_denominator.iloc[0]
        if group['count'].sum() != denominator:raise ValueError("conditional outcome counts do not close")
        if denominator and not np.isclose(group.fraction.sum(), 1):raise ValueError("conditional fractions do not close")
        if not denominator and group.fraction.notna().any():raise ValueError("undefined conditional fractions became zeros")
    def verify_pool(filename, data, keys, value):
        expected = data.groupby(keys, dropna=False)[value].agg(mean="mean", sd="std", seed_min="min", seed_max="max", n_seeds="count").reset_index()
        actual = pd.read_csv(folder / filename).fillna({k: "" for k in ("state_class", "state_id", "state_family") if k in keys})
        if not actual.n_seeds.eq(3).all():raise ValueError("pooled statistic does not use three seed trajectories")
        pd.testing.assert_frame_equal(actual[expected.columns].sort_values(keys).reset_index(drop=True),
                                      expected.sort_values(keys).reset_index(drop=True), check_dtype=False, check_exact=False, atol=1e-10)
    verify_pool("state_site_occupancy_pooled.csv", sites, ["material", "frame", "time_fs", "mode", "state_class", "state_id", "state_family"], "percent_of_192")
    source_seed = weights.groupby(["material", "seed", "frame", "time_fs", "mode", "state_id", "state_family"], as_index=False).source_equivalents.sum()
    source_seed["percent_of_768"] = source_seed.source_equivalents / 768 * 100
    verify_pool("state_source_occupancy_pooled.csv", source_seed, ["material", "frame", "time_fs", "mode", "state_id", "state_family"], "percent_of_768")
    family_sites = sites.groupby(["material", "seed", "frame", "time_fs", "mode", "state_class", "state_family"], as_index=False).percent_of_192.sum()
    family_source = source_seed.groupby(["material", "seed", "frame", "time_fs", "mode", "state_family"], as_index=False).percent_of_768.sum()
    verify_pool("family_site_occupancy_pooled.csv", family_sites, ["material", "frame", "time_fs", "mode", "state_class", "state_family"], "percent_of_192")
    verify_pool("family_source_occupancy_pooled.csv", family_source, ["material", "frame", "time_fs", "mode", "state_family"], "percent_of_768")
    return {"schema": "pap-h2.second-decomp-verification-qa/v1", "passed": True, "runs": runs,
            "analysis_manifest_sha256": sha256(manifest_path), "validator_sha256": sha256(Path(__file__)),
            "limitations": "Same-connectivity next events show why raw component residence must not be called full chemical-state lifetime; only 14 checkpoints were surveyed for occupancy."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    result = check(args.manifest)
    (args.manifest.parent / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"passed": result["passed"], "runs": len(result["runs"])}))


if __name__ == "__main__":
    main()