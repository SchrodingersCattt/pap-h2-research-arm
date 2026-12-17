#!/usr/bin/env python3
"""Recover exact pure A-site representative product graphs from raw checkpoints.

The recovered name describes explicit-atom connectivity only, not bond order,
charge, spin, an elementary event, or the atom's first-exit pathway.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from rdkit import Chem

from build_source_residence_other_subclasses import sha256

ROOT = Path(__file__).resolve().parents[2]
STEM = "source_residence_"
# Explicit operation-to-representative contract: no mixed operation is eligible.
OPERATIONS = {
    ("DAP-2", "break:C-N_bridge"): ("DAP-2 C-N bridge-open connectivity", "C-N", "C-N/T"),
    ("DAP-2", "break:C-C_bridge"): ("DAP-2 C-C bridge-open connectivity", "C-C", "C-C/T"),
    ("PAP-2", "break:C-N_equivalent"): ("PAP-2 C-N ring-open connectivity", "C-N", "C-N/T"),
    ("PAP-2", "break:C-C_equivalent"): ("PAP-2 C-C ring-open connectivity", "C-C", "C-C/T"),
    ("PAP-H2", "break:C-N_short_arc"): ("PAP-H2 C2 C-N-open connectivity", "C-N", "C2-CN/T"),
    ("PAP-H2", "break:C-N_long_arc"): ("PAP-H2 C3 C-N-open connectivity", "C-N", "C3-CN/T"),
    ("PAP-H2", "break:C-C_long_arc"): ("PAP-H2 C3 C-C-open connectivity", "C-C", "C3-CC/T"),
    ("PAP-H2", "H-:C_short_alpha"): ("1,4-diazepane-1,4-diium-2-yl", "C-H", r"C2-$\alpha$-H"),
    ("PAP-H2", "H-:C_long_alpha"): ("PAP-H2 C3-alpha C-H-loss connectivity", "C-H", r"C3-$\alpha$-H"),
    ("PAP-H2", "H-:C_long_beta"): ("PAP-H2 C3-beta C-H-loss connectivity", "C-H", r"C3-$\beta$-H"),
}
ATOM_KEYS = ["material", "seed", "source", "source_unit_id", "atom_id_zero_based"]


def raw_topology(smiles: str) -> nx.Graph:
    molecule = Chem.MolFromSmiles(smiles, sanitize=False)
    if molecule is None:
        raise ValueError(f"invalid raw graph: {smiles}")
    graph = nx.Graph()
    graph.add_nodes_from((a.GetIdx(), {"element": a.GetSymbol()}) for a in molecule.GetAtoms())
    graph.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in molecule.GetBonds())
    return graph


def xyz_topology(path: Path) -> nx.Graph:
    lines = path.read_text().splitlines()
    atoms = [(row.split()[0], np.array([float(v) for v in row.split()[1:4]]))
             for row in lines[2:2 + int(lines[0])]]
    if len(atoms) != int(lines[0]):
        raise ValueError(f"truncated representative: {path}")
    graph = nx.Graph()
    graph.add_nodes_from((i, {"element": element}) for i, (element, _) in enumerate(atoms))
    graph.add_edges_from((i, j) for i, (element, xyz) in enumerate(atoms)
                         for j, (other, other_xyz) in enumerate(atoms[:i])
                         if np.linalg.norm(xyz - other_xyz) < (1.35 if "H" in (element, other) else 1.95))
    return graph


def same_connectivity(raw: str, representative: Path) -> bool:
    return nx.is_isomorphic(raw_topology(raw), xyz_topology(representative),
                           node_match=lambda left, right: left["element"] == right["element"])


def representatives() -> dict[tuple[str, str], Path]:
    # This registry identifies the init_decomp geometries, including corrected
    # PAP-H2 C3-alpha/beta paths; never guess from species names.
    from sys import path
    path.insert(0, str(ROOT / "scripts"))
    from plot_init_decomp_levels import LEVELS
    paths = {}
    for (material, operation), (_, _, label) in OPERATIONS.items():
        matches = [ROOT / (stem + ".xyz") for _, entry, _, _, stem, _ in LEVELS[material]
                   if entry == label]
        if len(matches) != 1 or not matches[0].is_file():
            raise ValueError(f"missing unique init_decomp geometry: {material} {label}")
        paths[material, operation] = matches[0]
    return paths


def formula(raw: str) -> str:
    molecule = Chem.MolFromSmiles(raw, sanitize=False)
    counts = {}
    for atom in molecule.GetAtoms():
        counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
    return "".join(f"{element}{counts[element] if counts[element] != 1 else ''}"
                   for element in ("C", "H", "N") if element in counts)


def recover(raw_checkpoints: Path, data_dir: Path) -> dict:
    plots = data_dir / "plots"
    stages_path = plots / (STEM + "atom_stages.csv.gz")
    exits_path = data_dir / "audit" / "persistent_exits.csv"
    prior_stage_sha256 = sha256(stages_path)
    inputs = {"raw_checkpoints": raw_checkpoints, "persistent_exits": exits_path,
              **{f"geometry:{m}:{op}": p
                                                   for (m, op), p in representatives().items()}}
    exits = pd.read_csv(exits_path)
    exits = exits[(exits.temperature_K == 1666) & (~exits.censored)]
    checkpoints = pd.read_csv(raw_checkpoints)
    stages = pd.read_csv(stages_path)
    if checkpoints.duplicated(ATOM_KEYS + ["time_ps"]).any() or stages.duplicated(
            ATOM_KEYS + ["stage_rank"]).any():
        raise ValueError("duplicate atom/time keys")
    if set(checkpoints.material) != {"DAP-2", "PAP-2", "PAP-H2"}:
        raise ValueError("unexpected checkpoint materials")
    catalog = pd.read_csv(plots / (STEM + "species_catalog.csv"))
    mapping = pd.read_csv(plots / (STEM + "species_mapping.csv"))
    key = pd.read_csv(plots / (STEM + "display_species_key.csv"))
    index = pd.read_csv(plots / (STEM + "species_index.csv"))
    graph_records = []
    geometry_paths = representatives()
    for (material, operation), (name, role, _) in OPERATIONS.items():
        descendants = exits[(exits.material == material) & (exits.operation == operation)].descendant.unique()
        if len(descendants) != 1:
            raise ValueError(f"expected one pure-operation descendant: {material} {operation}: {descendants}")
        graph = descendants[0]
        geometry = geometry_paths[material, operation]
        if not same_connectivity(graph, geometry):
            raise ValueError(f"init_decomp explicit-atom connectivity mismatch: {material} {operation}")
        old = catalog.loc[catalog.raw_graph.eq(graph), "display_name"]
        if len(old) > 1:
            raise ValueError(f"ambiguous catalog graph: {graph}")
        graph_records.append({"material": material, "operation": operation, "raw_graph": graph,
                              "display_name": old.iloc[0] if len(old) else name, "role": role,
                              "representative": str(geometry.relative_to(ROOT)),
                              "representative_sha256": sha256(geometry), "formula": formula(graph)})
    audit = pd.DataFrame(graph_records)
    if audit.duplicated(["material", "raw_graph"]).any() or audit.display_name.duplicated().any():
        raise ValueError("ambiguous opening graph/name")
    selected = checkpoints.merge(audit[["material", "raw_graph", "display_name", "operation"]],
                                 on=["material", "raw_graph"], how="inner", validate="many_to_one")
    selected = selected[selected.source.eq("A")]
    selected["stage_label"] = selected.time_ps.map(lambda t: f"{t:g} ps")
    selected = selected.rename(columns={"raw_graph": "matched_raw_graph"})
    joined = stages.merge(selected[ATOM_KEYS + ["stage_label", "matched_raw_graph", "display_name", "operation"]],
                          on=ATOM_KEYS + ["stage_label"], how="left", validate="one_to_one", indicator=True)
    matched = joined.matched_raw_graph.notna() & joined.stage_kind.eq("time")
    if len(joined) != len(stages) or matched.sum() != len(selected):
        raise ValueError("checkpoint and atom stages do not agree on exact atom/time coverage")
    if not (joined.loc[matched, "node"].eq("below-threshold products") |
            joined.loc[matched, "node"].eq(joined.loc[matched, "display_name"])).all():
        raise ValueError("pure graph is already named differently; refusing to overwrite")
    matched_weights = selected[ATOM_KEYS + ["stage_label", "source_weight"]].rename(
        columns={"source_weight": "checkpoint_weight"})
    weights = joined.loc[matched, ATOM_KEYS + ["stage_label", "source_weight"]].merge(
        matched_weights, on=ATOM_KEYS + ["stage_label"], validate="one_to_one")
    if len(weights) != matched.sum() or not np.allclose(weights.source_weight, weights.checkpoint_weight):
        raise ValueError("checkpoint/stage weights do not agree")
    mask = matched & joined.node.eq("below-threshold products")
    before = stages.groupby(["material", "seed", "source", "stage_label"], dropna=False).source_weight.sum()
    stages.loc[mask.to_numpy(), "node"] = joined.loc[mask, "display_name"].to_numpy()
    after = stages.groupby(["material", "seed", "source", "stage_label"], dropna=False).source_weight.sum()
    if not before.equals(after):
        raise ValueError("source-equivalent totals changed")
    existing = set(catalog.raw_graph)
    new = audit[~audit.raw_graph.isin(existing)]
    if new.empty and not all(name in set(catalog.display_name) for name in audit.display_name):
        raise ValueError("graph catalog conflicts with recovered names")
    next_internal = max(int(s[1:]) for member in mapping.member_internal_codes for s in member.split("|")) + 1
    next_display = max(int(s[1:]) for s in key.display_code) + 1
    for record in new.to_dict("records"):
        name, graph, material = record["display_name"], record["raw_graph"], record["material"]
        pooled = stages[(stages.node == name) & (stages.stage_kind == "time")].groupby(
            ["material", "seed", "stage_label"]).source_weight.sum().groupby(level=[0, 2]).mean()
        internal = f"S{next_internal:02}"; display = f"S{next_display:02}"
        next_internal += 1; next_display += 1
        catalog.loc[len(catalog)] = [graph, name, record["formula"], record["formula"],
                                     float(pooled.max()), False, 7.68,
                                     f"pure persistent-exit {record['operation']}; explicit-atom graph matches {record['representative']}; bond order/charge/spin unresolved"]
        mapping.loc[len(mapping)] = [display, name, name, record["formula"], internal, False, graph]
        key.loc[len(key)] = [display, name, internal, name, record["formula"], False, False]
        row = {"species_code": internal, "display_name": name}
        for candidate in ("DAP-2", "PAP-2", "PAP-H2"):
            labels = stages[(stages.node == name) & (stages.material == candidate) &
                            (stages.stage_kind == "time")].stage_value
            row[candidate + "_first"] = f"{labels.min():g} ps" if not labels.empty else None
            row[candidate + "_last"] = f"{labels.max():g} ps" if not labels.empty else None
        index.loc[len(index)] = row
    outputs = {"atom_stages.csv.gz": stages, "species_catalog.csv": catalog,
               "species_mapping.csv": mapping, "display_species_key.csv": key,
               "species_index.csv": index}
    for suffix, frame in outputs.items():
        frame.to_csv(plots / (STEM + suffix), index=False,
                     compression="gzip" if suffix.endswith(".gz") else None)
    audit_path = plots / (STEM + "opening_graph_audit.csv")
    audit.to_csv(audit_path, index=False)
    manifest = {"schema": "pap-h2.source-residence-pure-products/v2",
                "scope": "1666 K pure C–H-loss and C–N/C–C-opening descendants; identical raw checkpoint connectivity only",
                "limitations": "explicit-atom connectivity only; no bond order, charge, spin, event ordering or mixed H+skeleton attribution; no C2 C-C recovery without a pure graph",
                "inputs": {name: {"path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                                 "sha256": sha256(path)}
                           for name, path in inputs.items()},
                "prior_atom_stage_sha256": prior_stage_sha256,
                "checks": {"unique_pure_graph_per_operation": True, "init_decomp_topology_matches": True,
                           "only_exact_checkpoint_atom_time": True, "source_totals_conserved": True},
                "matched_rows": int(matched.sum()), "newly_recovered_rows_this_run": int(mask.sum()),
                "named_opening_rows": int(stages[stages.node.isin(audit.display_name)].shape[0]),
                "graphs": audit.to_dict("records"),
                "outputs": {suffix: sha256(plots / (STEM + suffix)) for suffix in outputs}}
    manifest["outputs"]["opening_graph_audit.csv"] = sha256(audit_path)
    (data_dir / (STEM + "opening_recovery_manifest.json")).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-checkpoints", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(recover(args.raw_checkpoints.resolve(), args.data_dir.resolve()), indent=2))


if __name__ == "__main__":
    main()