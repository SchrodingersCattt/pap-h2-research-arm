#!/usr/bin/env python3
"""Summarize verified data and audit second H-loss donor classes from parent graphs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import sys

import networkx as nx
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _lib.second_decomp import atom_types_from_lammps, classify_parent_edges, graph_smiles, sha256, smiles_graph


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-manifest", required=True, type=Path)
    parser.add_argument("--species-catalog", required=True, type=Path)
    parser.add_argument("--display-selection", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    folder = args.analysis_manifest.parent
    manifest = json.loads(args.analysis_manifest.read_text())
    validation_path = folder / "validation.json"
    validation = json.loads(validation_path.read_text())
    if not validation["passed"] or validation["analysis_manifest_sha256"] != sha256(args.analysis_manifest):
        raise ValueError("an independently validated full analysis is required")
    for item in [*manifest["inputs"], *manifest["code"], *manifest["outputs"]]:
        if sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError("analysis table changed since validation")
    scope = json.loads((ROOT / manifest["config"]["source_manifest"]).read_text())
    structures = yaml.safe_load((ROOT / scope["structures_manifest"]).read_text())["materials"]
    events = pd.read_csv(folder / "site_next_events.csv")
    dictionary = json.loads((folder / "state_dictionary.json").read_text())
    catalog = json.loads((ROOT / manifest["config"]["catalog"]).read_text())
    cohort_rows, fine_rows, fine_counts, opportunity_rows = [], [], [], []
    for run in manifest["runs"]:
        material, seed = run["material"], run["seed"]
        cohort = events[events.material.eq(material) & events.seed.eq(seed)]
        cohort_rows.append({"material": material, "seed": seed, "initial_sites": len(cohort),
                            "waiting_median_fs": float(cohort.waiting_fs.median()),
                            "component_residence_median_fs": float(cohort.second_component_residence_fs.median()),
                            "component_residence_le20_percent": 100 * float(cohort.second_component_residence_fs.le(20).mean()),
                            "next_product_two_edit_like_percent": 100 * float(cohort.second_product_class.eq("two_edit_like").mean())})
        nh = cohort[cohort.first_class.eq("N-H_loss")]
        path = Path(run["input"]["path"])
        if sha256(path) != run["input"]["sha256"]:
            raise ValueError("DAG changed before donor-site audit")
        stamp = path.stat().st_size, path.stat().st_mtime_ns
        st = structures[material]
        elements = atom_types_from_lammps(Path(st["lammps_data"]), st["elements_by_lammps_type"])
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        site_counts, opportunities = Counter(), set()
        try:
            for row in nh.itertuples(index=False):
                atoms, bonds = db.execute("SELECT atoms,bonds FROM components WHERE id=?", (int(row.initial_component),)).fetchone()
                parent = nx.Graph()
                parent.add_nodes_from((a, {"element": elements[a]}) for a in json.loads(atoms))
                parent.add_edges_from(tuple(map(int, b.split("-")[:2])) for b in json.loads(bonds))
                mapping = classify_parent_edges(parent, material)
                donor_classes, available = {}, Counter()
                for (a, b), label in mapping.items():
                    if "H" in (elements[a], elements[b]):
                        donor_classes[b if elements[a] == "H" else a] = label
                        available[label] += 1
                opportunities.add(tuple(sorted(available.items())))
                flags = json.loads(row.successor_flags)
                lost_sites = [donor_classes[b if elements[a] == "H" else a]
                              for a, b in flags["removed_A_incident_bonds"] if "H" in (elements[a], elements[b])]
                single_ch = row.second_class == "C-H_loss"
                if single_ch and (len(lost_sites) != 1 or lost_sites[0] == "N-H"):
                    raise ValueError("single second C-H event does not map to one original donor class")
                outcome = lost_sites[0] if single_ch else row.second_class
                site_counts[outcome] += 1
                fine_rows.append({"material": material, "seed": seed, "site": row.site,
                                  "initial_component": row.initial_component, "next_event_ids": row.next_event_ids,
                                  "second_class": row.second_class, "fine_outcome": outcome,
                                  "removed_A_incident_bonds": flags["removed_A_incident_bonds"],
                                  "lost_H_site_classes": lost_sites})
            if len(opportunities) != 1 or sum(site_counts.values()) != len(nh):
                raise ValueError("parent opportunity counts or first-NH cohort closure mismatch")
            available = dict(next(iter(opportunities)))
            ch_total = int(nh.second_class.eq("C-H_loss").sum())
            for outcome in sorted(set(site_counts) | ({"C2-H", "C3a-H", "C3b-H"} if material == "PAP-H2" else {"C-H"})):
                is_ch = outcome in {"C-H", "C2-H", "C3a-H", "C3b-H"}
                fine_counts.append({"material": material, "seed": seed, "fine_outcome": outcome,
                                    "count": site_counts[outcome], "first_NH_denominator": len(nh),
                                    "given_first_NH_percent": 100 * site_counts[outcome] / len(nh),
                                    "second_CH_denominator": ch_total,
                                    "within_second_CH_percent": 100 * site_counts[outcome] / ch_total if is_ch and ch_total else None,
                                    "available_CH_bond_fraction": available.get(outcome, 0) / sum(v for k, v in available.items() if k != "N-H") if is_ch else None})
            opportunity_rows.append({"material": material, "seed": seed, "initial_NH_bonds": available["N-H"],
                                     "NH_bonds_after_single_NH_loss": available["N-H"] - 1,
                                     "initial_CH_bonds": sum(v for k, v in available.items() if k != "N-H"),
                                     "counts_by_parent_class": available})
        finally:
            db.close()
            if stamp != (path.stat().st_size, path.stat().st_mtime_ns):
                raise ValueError("DAG changed during donor-site audit")
    old_names = {}
    for row in pd.read_csv(args.species_catalog).itertuples(index=False):
        if isinstance(row.raw_graph, str):
            old_names.setdefault(graph_smiles(smiles_graph(row.raw_graph)), []).append(row.display_name)
    hidden = set(json.loads(args.display_selection.read_text())["hidden_species"])
    pooled = pd.read_csv(folder / "state_source_occupancy_pooled.csv")
    pooled = pooled[pooled['mode'].eq("accepted_gated") & ~pooled.state_id.isin(["other", "unresolved"])]
    display_times = manifest["config"]["display_checkpoints_fs"]
    rankings = []
    for material, states in dictionary.items():
        candidates = {c["id"]: c for c in catalog["materials"][material]["candidates"]}
        for state in states:
            subset = pooled[pooled.material.eq(material) & pooled.state_id.eq(state["state_id"])]
            peak = subset.loc[subset['mean'].idxmax()]
            display = subset[subset.time_fs.isin(display_times)]
            shown_peak = display.loc[display['mean'].idxmax()]
            names = old_names.get(state["smiles"], [])
            rankings.append({"material": material, "state_id": state["state_id"], "state_family": state["state_family"],
                             "operation_compositions": sorted({" + ".join(sorted((candidates[n]["first_class"], candidates[n]["second_class"]))) for n in state["candidate_ids"]}),
                             "survey_peak_percent_of_768": float(peak['mean']), "survey_peak_time_fs": int(peak.time_fs),
                             "survey_peak_sd": float(peak.sd), "survey_peak_seed_min": float(peak.seed_min), "survey_peak_seed_max": float(peak.seed_max),
                             "display_peak_percent_of_768": float(shown_peak['mean']), "display_peak_time_fs": int(shown_peak.time_fs),
                             "existing_registry_names": names, "existing_names_currently_visible": [n for n in names if n not in hidden]})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables = {"cohort_by_seed.csv": cohort_rows, "NH_successor_donor_audit.csv": fine_rows,
              "NH_successor_classes_by_seed.csv": fine_counts, "parent_H_opportunities.csv": opportunity_rows,
              "state_rankings.csv": rankings}
    for name, rows in tables.items():
        table = pd.DataFrame(rows)
        for col in table:
            table[col] = table[col].map(lambda v: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict, tuple)) else v)
        table.to_csv(args.output_dir / name, index=False)
    report = {"schema": "pap-h2.second-decomp-verification-summary/v1", "passed": True,
              "input_analysis": record(args.analysis_manifest), "independent_validation": record(validation_path),
              "additional_inputs": [record(args.species_catalog), record(args.display_selection)],
              "code": [record(Path(__file__)), record(ROOT / "scripts/_lib/second_decomp.py")],
              "outputs": [record(args.output_dir / n) for n in tables],
              "unique_final_state_counts": {m: len(s) for m, s in dictionary.items()},
              "no_individual_state_reaches_1_5_percent": all(r["survey_peak_percent_of_768"] < 1.5 for r in rankings),
              "NH_cohort_rows": len(fine_rows),
              "limitations": "Opportunity fractions are bond-count context, not a fitted kinetic null model; only three trajectories per material. No new figure or manuscript claim is made."}
    (args.output_dir / "summary_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": True, "NH_cohort_rows": len(fine_rows), "unique_states": report["unique_final_state_counts"]}))


if __name__ == "__main__":
    main()