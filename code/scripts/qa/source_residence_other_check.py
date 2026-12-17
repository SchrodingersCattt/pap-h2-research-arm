#!/usr/bin/env python3
"""Independently join grey endpoints against SQLite atoms and consumer events.

Does not use ReadOnlyDAG or the audit's pooling/classification functions.
Graph serialization and LAMMPS element loading share the established helpers.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import networkx as nx
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _lib.second_decomp import atom_types_from_lammps, graph_smiles, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.audit_dir
    manifest_path = directory / "analysis_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for item in manifest["inputs"] + manifest["code"] + manifest["outputs"]:
        if sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError("changed evidence: " + item["path"])
    audit = pd.read_csv(directory / "atom_transfer_audit.csv.gz", keep_default_na=False)
    inventory = pd.read_csv(directory / "component_inventory.csv.gz", keep_default_na=False)
    graphs = json.loads((directory / "graph_dictionary.json").read_text())
    dag = json.loads((ROOT / manifest["config"]["dag_manifest"]).read_text())
    structures = yaml.safe_load((ROOT / dag["structures_manifest"]).read_text())["materials"]
    receipts = []
    for run in manifest["runs"]:
        material, seed = run["material"], run["seed"]
        path = Path(run["database"]["path"])
        if sha256(path) != run["database"]["sha256"]:
            raise ValueError("database hash mismatch")
        spec = structures[material]
        elements = atom_types_from_lammps(Path(spec["lammps_data"]), spec["elements_by_lammps_type"])
        local = audit[audit.material.eq(material) & audit.seed.eq(seed)]
        inv = inventory[inventory.material.eq(material) & inventory.seed.eq(seed)].set_index("component")
        selected = set(local.source_component) | set(local.target_component)
        if selected != set(inv.index):
            raise ValueError("component inventory coverage mismatch")
        print(f"Checking {material} {seed}: {len(local)} transfers", flush=True)
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            consumers = {}
            # SQLite expands before_ids independently of the primary reader's array index.
            sql = "SELECT e.id,e.frame,j.value FROM events e,json_each(e.before_ids) j"
            for event, frame, cid in db.execute(sql):
                if cid not in selected or frame > dag["last_frame"]:
                    continue
                if cid in consumers:
                    raise ValueError("duplicate consumer")
                consumers[cid] = (event, frame)
            sources = {a: (root, source, unit) for a, root, source, unit in db.execute("SELECT atom,initial_component,source,source_unit FROM sources")}
            sizes = Counter((r, s) for r, s, _ in sources.values())
            occurrences = {}
            for cid in selected:
                raw, atoms, bonds, formula, producer, born = db.execute(
                    "SELECT graph,atoms,bonds,formula,producer,born_frame FROM components WHERE id=?", (int(cid),)).fetchone()
                atoms = set(json.loads(atoms))
                bonds = {tuple(sorted(map(int, b.split("-")[:2]))) for b in json.loads(bonds)}
                event, death = consumers.get(cid, (0, dag["last_frame"] + 1))
                row = inv.loc[cid]
                if (row.born_frame, row.death_frame_exclusive, row.producer_event, row.consumer_event) != (born, death, producer or 0, event):
                    raise ValueError("occurrence interval/event mismatch")
                if atoms != set(json.loads(row.atoms)) or bonds != {tuple(b) for b in json.loads(row.bonds)}:
                    raise ValueError("atom/bond inventory mismatch")
                if producer:
                    produced_frame, after = db.execute("SELECT frame,after_ids FROM events WHERE id=?", (producer,)).fetchone()
                    if produced_frame != born or cid not in json.loads(after):
                        raise ValueError("producer event mismatch")
                gid = hashlib.sha256(raw.encode()).hexdigest()[:20]
                if row.graph_id != gid or graphs[gid]["raw_graph"] != raw or graphs[gid]["raw_formula"] != formula:
                    raise ValueError("graph identity mismatch")
                graph = nx.Graph()
                graph.add_nodes_from((a, {"element": elements[a]}) for a in atoms)
                graph.add_edges_from(bonds)
                if graph_smiles(graph) != graphs[gid]["canonical_graph"]:
                    raise ValueError("raw graph does not represent actual component connectivity")
                occurrences[cid] = (atoms, born, death, gid)
            for row in local.itertuples(index=False):
                root, source, unit = sources[row.atom_id_zero_based]
                if source != row.source or str(unit) != str(row.source_unit) or not np.isclose(row.weight, 1 / sizes[root, source], atol=1e-12, rtol=0):
                    raise ValueError("initial source identity or weight mismatch")
                for cid, frame, gid in ((row.source_component, row.from_frame, row.source_graph_id),
                                        (row.target_component, row.to_frame, row.target_graph_id)):
                    atoms, born, death, actual_gid = occurrences[cid]
                    if row.atom_id_zero_based not in atoms or not born <= frame < death or gid != actual_gid:
                        raise ValueError("invalid live atom endpoint")
            receipts.append({"material": material, "seed": seed, "components": len(selected), "atom_transfers": len(local)})
        finally:
            db.close()
        if sha256(path) != run["database"]["sha256"]:
            raise ValueError("database changed during validation")
    keys = ["material", "from_rank", "to_rank", "from_stage", "to_stage", "source_role", "source_node"]
    flows = pd.read_csv(directory / "flows_pooled.csv")
    if set(map(tuple, audit[keys].drop_duplicates().values)) != set(map(tuple, flows[keys].values)):
        raise ValueError("pooled flow coverage mismatch")
    for row in flows.to_dict("records"):
        mask = np.ones(len(audit), dtype=bool)
        for k in keys:
            mask &= audit[k].eq(row[k])
        values = [audit.loc[mask & audit.seed.eq(s), "weight"].sum() for s in (26083101, 26083102, 26083103)]
        if not np.allclose([np.mean(values), np.std(values, ddof=1)], [row["mean_weight"], row["sd_weight"]], atol=1e-10, rtol=0):
            raise ValueError("pooled flow mean/SD mismatch")
    result = {"schema": "pap-h2.source-residence-other-validation/v1", "passed": True,
              "audit_manifest_sha256": sha256(manifest_path), "validator_sha256": sha256(Path(__file__)), "runs": receipts,
              "checks": ["all input/output/code and database hashes", "SQLite json_each consumer intervals",
                         "producer event membership", "exact atom/bond inventories", "raw graph matches actual connectivity",
                         "both live endpoints and selected atom membership", "original source identity and weights",
                         "independent three-seed flow mean and sample SD"],
              "limits": ["Does not independently reclassify scientific families or rebuild gating/selection.",
                         "Shares graph serializer and LAMMPS element helper, not the occurrence reader or pooling routine."]}
    (directory / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print("All grey endpoints and pooled flows passed.")


if __name__ == "__main__":
    main()