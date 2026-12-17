#!/usr/bin/env python3
"""Resolve the actual grey destinations of plotted A-product-state ribbons."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _lib.second_decomp import atom_types_from_lammps, graph_smiles, sha256, smiles_graph
from _lib.second_decomp_verification import ReadOnlyDAG
from _lib.source_residence_figure import read_species_key, residence_style
from products.build_source_residence_display import gate_first_exit

SEEDS = (26083101, 26083102, 26083103)
ATOM_KEYS = ["material", "seed", "source", "atom_id_zero_based"]
FLOW_KEYS = ["material", "from_rank", "to_rank", "from_stage", "to_stage", "source_role", "source_node"]
RESIDUAL = "below-threshold products"


def record(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def check_record(item, base=ROOT):
    path = base / item["path"]
    if sha256(path) != item["sha256"]:
        raise ValueError("source hash mismatch: " + str(path))


def canonical(text):
    return graph_smiles(smiles_graph(text))


def atom_links(molecular, labels):
    """Pair the same weighted atoms across selected checkpoints, not event branches."""
    result = []
    if molecular.duplicated(ATOM_KEYS + ["stage_label"]).any():
        raise ValueError("duplicate atom/checkpoint rows")
    for rank, (left_label, right_label) in enumerate(zip(labels, labels[1:])):
        left = molecular[molecular.stage_label.eq(left_label)]
        right = molecular[molecular.stage_label.eq(right_label)]
        merged = left.merge(right, on=ATOM_KEYS, suffixes=("_left", "_right"), validate="one_to_one")
        if len(merged) != len(left) or len(merged) != len(right):
            raise ValueError("missing atom at an adjacent selected checkpoint")
        if not np.allclose(merged.source_weight_left, merged.source_weight_right, atol=1e-12, rtol=0):
            raise ValueError("source atom weight changed across checkpoints")
        if not merged.source_unit_id_left.eq(merged.source_unit_id_right).all():
            raise ValueError("initial source unit changed across checkpoints")
        branch = merged.get("main_branch_left", pd.Series(None, index=merged.index, dtype=object))
        branch = branch.where(branch.notna() & branch.astype(str).ne(""), merged.parent_branch_left)
        result.append(pd.DataFrame({**{k: merged[k] for k in ATOM_KEYS},
            "source_unit": merged.source_unit_id_left, "main_branch": branch.astype(str),
            "from_rank": rank, "to_rank": rank + 1, "from_stage": left_label, "to_stage": right_label,
            "source_node": merged.node_left, "target_node": merged.node_right,
            "source_ungated_name": merged.ungated_node_left, "target_ungated_name": merged.ungated_node_right,
            "weight": merged.source_weight_left}))
    return pd.concat(result, ignore_index=True)


def grey_links(links, roles, hidden, allowed):
    result = links.copy()
    result["source_role"] = result.source_node.map(roles)
    result = result[result.source_role.isin(allowed) & result.target_node.isin(set(hidden) | {RESIDUAL})].copy()
    result["residual_origin"] = np.where(result.target_node.eq(RESIDUAL), "inherited_residual", "hidden_named_species")
    return result


def pool(data, keys):
    if not set(data.seed).issubset(SEEDS):
        raise ValueError("unexpected seed in three-seed pooling")
    per_seed = data.groupby(keys + ["seed"], dropna=False).weight.sum().unstack("seed", fill_value=0).reindex(columns=SEEDS, fill_value=0)
    result = per_seed.mean(axis=1).rename("mean_weight").to_frame()
    result["sd_weight"] = per_seed.std(axis=1, ddof=1)
    result["seed_min"] = per_seed.min(axis=1)
    result["seed_max"] = per_seed.max(axis=1)
    result["percent_of_768"] = result.mean_weight / 768 * 100
    return result.reset_index()


def describe_component(component, elements, heavy_owner, roots):
    """Composition/topology only; does not assign a mechanism or electronic state."""
    counts = Counter(elements[a] for a in component.atoms)
    owners = sorted({heavy_owner[a] for a in component.atoms if a in heavy_owner})
    result = {"element_counts": dict(counts), "A_heavy_owners": owners, "mixed_A_heavy": len(owners) > 1,
              "contains_oxygen": bool(counts["O"]), "complete_single_A_heavy_inventory": False,
              "original_A_heavy_skeleton_intact": False, "net_H_deficit": None}
    if not owners:
        category = "H_only_component" if set(counts) <= {"H"} else "no_A_heavy_H_O_Cl_or_other"
    elif len(owners) > 1:
        category = "mixed_A_oxygenated_carrier" if counts["O"] else "mixed_A_CHN_or_adduct_carrier"
    else:
        root = roots[owners[0]]
        original_heavy = {a for a in root.atoms if elements[a] in {"C", "N"}}
        current_heavy = {a for a in component.atoms if elements[a] in {"C", "N"}}
        original_bonds = {e for e in root.bonds if set(e) <= original_heavy}
        current_bonds = {e for e in component.bonds if set(e) <= current_heavy}
        complete = current_heavy == original_heavy
        intact = complete and original_bonds == current_bonds
        result.update(complete_single_A_heavy_inventory=complete, original_A_heavy_skeleton_intact=intact,
                      heavy_bonds_missing=len(original_bonds - current_bonds), heavy_bonds_added=len(current_bonds - original_bonds))
        if not complete:
            category = "single_A_oxygenated_fragment" if counts["O"] else "single_A_CHN_or_adduct_fragment"
        elif counts["O"]:
            category = "single_A_oxygenated_intact_skeleton" if intact else "single_A_oxygenated_opened_or_rearranged"
        elif set(counts) - {"C", "H", "N"}:
            category = "single_A_other_adduct"
        elif intact:
            deficit = sum(elements[a] == "H" for a in root.atoms) - counts["H"]
            result["net_H_deficit"] = deficit
            category = "intact_A_H_depleted" if deficit > 0 else "intact_A_H_enriched_or_rearranged"
        else:
            category = "single_A_CHN_opened_or_rearranged"
    result["target_category"] = category
    return result


def save_table(data, path):
    data = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    for col in data:
        if any(isinstance(v, (list, tuple, dict)) for v in data[col]):
            data[col] = data[col].map(lambda v: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, tuple, dict)) else v)
    data.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.input_manifest.read_text())
    if config["schema"] != "pap-h2.source-residence-other-audit-input/v1":
        raise ValueError("unsupported audit manifest")
    data_dir, figure_path = ROOT / config["data_dir"], ROOT / config["figure_manifest"]
    plots = data_dir / "plots"
    figure = json.loads(figure_path.read_text())
    for item in figure["inputs"]:check_record(item, plots)
    for key in ("plotter", "palette"):check_record(figure[key])
    selection_path = Path(figure["display_selection"]["path"])
    check_record(figure["display_selection"])
    selection = json.loads(selection_path.read_text())
    display_path = plots / "source_residence_display_manifest.json"
    display = json.loads(display_path.read_text())
    labels = display["selected_stage_labels"]
    exits_path = Path(display["persistent_exits"]["path"])
    check_record(display["persistent_exits"])
    raw_path = plots / "source_residence_atom_stages.csv.gz"
    molecular = pd.read_csv(raw_path)
    molecular = molecular[molecular.stage_kind.eq("time") & molecular.stage_label.isin(labels)].copy()
    molecular["ungated_node"] = molecular.node
    molecular["display_stage_rank"] = molecular.stage_label.map({s: i for i, s in enumerate(labels)})
    molecular, _ = gate_first_exit(molecular, pd.read_csv(exits_path))
    links = atom_links(molecular, labels)
    raw_links_path = plots / "source_residence_display_links.csv"
    expected = pd.read_csv(raw_links_path)
    link_keys = ["material", "source", "main_branch", "from_rank", "to_rank", "from_stage", "to_stage", "source_node", "target_node"]
    replayed = pool(links, link_keys).set_index(link_keys)
    stored = expected.set_index(link_keys)
    if set(replayed.index) != set(stored.index) or not np.allclose(replayed.mean_weight, stored.mean_weight.reindex(replayed.index), atol=1e-10):
        raise ValueError("per-atom replay does not match current plotted link inputs")
    if not np.allclose(replayed.sd_weight, stored.sd_weight.reindex(replayed.index), atol=1e-10):
        raise ValueError("per-seed replay variability mismatch")
    catalog_path = plots / "source_residence_species_catalog.csv"
    key_path = plots / "source_residence_display_species_key.csv"
    opening_path = plots / "source_residence_opening_graph_audit.csv"
    catalog = pd.read_csv(catalog_path)
    _, key = read_species_key(key_path, catalog)
    style = residence_style(key)
    roles = {name: row["role"] for name, row in style["by_name"].items()}
    selected = grey_links(links, roles, selection["hidden_species"], config["source_roles"])
    links["source_role"] = links.source_node.map(roles)
    outgoing = pool(links[links.source_role.isin(config["source_roles"])], FLOW_KEYS).rename(columns={"mean_weight": "outgoing_mean_weight"})
    flows = pool(selected, FLOW_KEYS).merge(outgoing[FLOW_KEYS + ["outgoing_mean_weight"]], on=FLOW_KEYS, validate="one_to_one")
    flows["percent_of_source_outgoing"] = 100 * flows.mean_weight / flows.outgoing_mean_weight
    registry = defaultdict(set)
    for table in (catalog, pd.read_csv(opening_path)):
        for row in table.itertuples(index=False):registry[canonical(row.raw_graph)].add(row.display_name)
    name_graphs = defaultdict(set)
    for graph, names in registry.items():
        for name in names:name_graphs[name].add(graph)
    state_dict_path = ROOT / config["state_dictionary"]
    states = json.loads(state_dict_path.read_text())
    second_like = {m: {s["smiles"]: s["state_id"] for s in values if s["component_count"] == 1} for m, values in states.items()}
    dag_path, second_path = ROOT / config["dag_manifest"], ROOT / config["second_step_catalog"]
    dag, second = json.loads(dag_path.read_text()), json.loads(second_path.read_text())
    if set(dag["materials"]) != set(figure["materials"]) or set(figure["materials"]) != {"DAP-2", "PAP-2", "PAP-H2"}:
        raise ValueError("material scope mismatch")
    structures_path = ROOT / dag["structures_manifest"]
    structures = yaml.safe_load(structures_path.read_text())["materials"]
    label_frames = {}
    for label, group in molecular.groupby("stage_label"):
        times = group.stage_value.unique() * 1000 / dag["frame_fs"]
        if len(times) != 1 or not float(times[0]).is_integer():raise ValueError("non-native checkpoint")
        label_frames[label] = int(times[0])
    inputs = [record(p) for p in (args.input_manifest, figure_path, selection_path, display_path, exits_path, raw_path,
                                   raw_links_path, catalog_path, key_path, opening_path, dag_path, second_path, state_dict_path, structures_path)]
    code_paths = [Path(__file__), ROOT / "scripts/products/build_source_residence_display.py",
                  ROOT / "scripts/_lib/source_residence_figure.py", ROOT / "scripts/_lib/heating_colors.py",
                  ROOT / "scripts/_lib/second_decomp.py", ROOT / "scripts/_lib/second_decomp_verification.py"]
    code = [record(p) for p in code_paths]
    audit_rows, component_rows, graphs, runs = [], {}, {}, []
    for material, spec in dag["materials"].items():
        structure = structures[material]
        elements = atom_types_from_lammps(Path(structure["lammps_data"]), structure["elements_by_lammps_type"])
        inputs.append(record(Path(structure["lammps_data"])))
        for source in spec["databases"]:
            seed, database_path = source["seed"], ROOT / source["path"]
            expected_hash = next(r["input"]["sha256"] for r in second["materials"][material]["database_receipts"] if r["seed"] == seed)
            database = record(database_path)
            if database["sha256"] != expected_hash:raise ValueError("DAG changed from verified evidence")
            print(f"Resolving {material} seed {seed}", flush=True)
            reader = ReadOnlyDAG(database_path, elements, dag["last_frame"])
            try:
                if reader.metadata["source_map_sha256"] != sha256(raw_path) or reader.metadata["material"] != material or reader.metadata["seed"] != seed:
                    raise ValueError("DAG/atom-stage provenance mismatch")
                frames = sorted(label_frames.values())
                _, full = reader.snapshots({f: set() for f in frames}, frames)
                local = selected[selected.material.eq(material) & selected.seed.eq(seed)]
                needed = defaultdict(set)
                for row in local.itertuples(index=False):
                    needed[label_frames[row.from_stage]].add(row.atom_id_zero_based)
                    needed[label_frames[row.to_stage]].add(row.atom_id_zero_based)
                atom_components = {}
                for frame in frames:
                    for cid in full[frame]:
                        component = reader.comp(cid)
                        for atom in component.atoms & needed[frame]:atom_components[frame, atom] = component
                roots = {r: reader.comp(r) for r in reader.root_atoms}
                metadata = {}
                def describe(c, frame):
                    if c.cid not in metadata:
                        description = describe_component(c, elements, reader.heavy_owner, roots)
                        raw_formula = reader.db.execute("SELECT formula FROM components WHERE id=?", (c.cid,)).fetchone()[0]
                        parsed = Counter()
                        for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", raw_formula):parsed[element] += int(count or 1)
                        if parsed != Counter(elements[a] for a in c.atoms):raise ValueError("raw formula/atom inventory disagreement")
                        graph_id = hashlib.sha256(c.raw_graph.encode()).hexdigest()[:20]
                        normalized = canonical(c.raw_graph)
                        graph_record = {"raw_graph": c.raw_graph, "canonical_graph": normalized,
                                        "raw_formula": raw_formula, "registered_names": sorted(registry.get(normalized, set()))}
                        if graph_id in graphs and graphs[graph_id] != graph_record:raise ValueError("graph hash collision or formula mismatch")
                        graphs[graph_id] = graph_record
                        metadata[c.cid] = {**description, "graph_id": graph_id, "raw_formula": raw_formula,
                                           "two_edit_like_graph_id": second_like[material].get(normalized, "")}
                    value = metadata[c.cid]
                    component_rows[material, seed, c.cid] = {"material": material, "seed": seed, "component": c.cid,
                        "born_frame": c.born, "death_frame_exclusive": c.death, "producer_event": c.producer,
                        "consumer_event": c.consumer, "atoms": sorted(c.atoms), "bonds": [list(b) for b in sorted(c.bonds)], **value}
                    if not c.born <= frame < c.death:raise ValueError("joined component is not live at checkpoint")
                    return value
                for row in local.to_dict("records"):
                    atom = int(row["atom_id_zero_based"])
                    left_frame, right_frame = label_frames[row["from_stage"]], label_frames[row["to_stage"]]
                    left, right = atom_components[left_frame, atom], atom_components[right_frame, atom]
                    a, b = describe(left, left_frame), describe(right, right_frame)
                    if not np.isclose(row["weight"], reader.weights[atom], atol=1e-12) or reader.sources[atom]["source"] != row["source"]:
                        raise ValueError("initial-source atom weight/identity mismatch")
                    verified = graphs[a["graph_id"]]["canonical_graph"] in name_graphs[row["source_node"]]
                    audit_rows.append({**row, "from_frame": left_frame, "to_frame": right_frame,
                                       "source_component": left.cid, "target_component": right.cid,
                                       "source_graph_id": a["graph_id"], "target_graph_id": b["graph_id"],
                                       "source_role_graph_verified": verified,
                                       "target_formula": b["raw_formula"], "target_category": b["target_category"],
                                       "target_net_H_deficit": b["net_H_deficit"], "target_mixed_A_heavy": b["mixed_A_heavy"],
                                       "target_two_edit_like_graph_id": b["two_edit_like_graph_id"]})
                runs.append({"material": material, "seed": seed, "database": database,
                             "selected_atom_transfers": len(local), "full_checkpoint_atom_partition_verified": True})
            finally:
                reader.close()
    resolved = pd.DataFrame(audit_rows)
    if len(resolved) != len(selected):raise ValueError("not every selected atom transfer was resolved")
    if not resolved.source_role_graph_verified.all():
        raise ValueError("source role names disagree with live raw graphs")
    graph_keys = FLOW_KEYS + ["residual_origin", "target_node", "target_graph_id", "target_formula", "target_category", "target_two_edit_like_graph_id"]
    graph_pooled = pool(resolved, graph_keys)
    graph_totals = graph_pooled.groupby(FLOW_KEYS).mean_weight.sum()
    if not np.allclose(flows.set_index(FLOW_KEYS).mean_weight.reindex(graph_totals.index), graph_totals, atol=1e-10):
        raise ValueError("graph-resolved weights do not reproduce displayed grey flows")
    denominators = flows[FLOW_KEYS + ["mean_weight"]].rename(columns={"mean_weight": "grey_flow_mean_weight"})
    graph_pooled = graph_pooled.merge(denominators, on=FLOW_KEYS, validate="many_to_one")
    graph_pooled["percent_of_this_grey_flow"] = 100 * graph_pooled.mean_weight / graph_pooled.grey_flow_mean_weight
    family_pooled = pool(resolved, FLOW_KEYS + ["residual_origin", "target_category"])
    family_pooled = family_pooled.merge(denominators, on=FLOW_KEYS, validate="many_to_one")
    family_pooled["percent_of_this_grey_flow"] = 100 * family_pooled.mean_weight / family_pooled.grey_flow_mean_weight
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables = {"atom_transfer_audit.csv.gz": resolved, "component_inventory.csv.gz": list(component_rows.values()),
              "flow_by_seed.csv": selected.groupby(FLOW_KEYS + ["seed", "source", "main_branch", "target_node", "residual_origin"], as_index=False).weight.sum(),
              "flows_pooled.csv": flows, "target_graphs_pooled.csv": graph_pooled, "target_families_pooled.csv": family_pooled}
    for name, table in tables.items():save_table(table, args.output_dir / name)
    (args.output_dir / "graph_dictionary.json").write_text(json.dumps(graphs, indent=2) + "\n")
    for item in [*inputs, *code]:check_record(item)
    manifest = {"schema": "pap-h2.source-residence-other-audit/v1", "config": config,
                "selected_stage_labels": labels, "inputs": inputs, "code": code, "runs": runs,
                "outputs": [record(args.output_dir / n) for n in [*tables, "graph_dictionary.json"]],
                "checks": {"all_plotted_link_means_and_sd_replayed": True, "all_grey_transfers_graph_resolved": True,
                           "graph_weights_reconcile_to_plotted_flows": True,
                           "all_source_role_graphs_verified": bool(resolved.source_role_graph_verified.all())},
                "source_role_graph_mismatch_count": int((~resolved.source_role_graph_verified).sum()),
                "grey_atom_transfers": len(resolved), "raw_target_graphs": int(resolved.target_graph_id.nunique()),
                "limits": ["Adjacent checkpoints can contain many intervening events; not direct reaction arrows.",
                           "Weights are original source-atom equivalents, not molecular yields or event counts.",
                           "Only inflows from the four requested product roles are decomposed, not the entire grey node.",
                           "Composition and original-heavy-skeleton categories do not assign charge, spin or elementary mechanisms."]}
    (args.output_dir / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"atom_transfers": len(resolved), "target_graphs": manifest["raw_target_graphs"], "checks": manifest["checks"]}))


if __name__ == "__main__":
    main()