#!/usr/bin/env python3
"""Select a fixed cross-material display inventory from pooled checkpoint means.

This upstream presentation-selection step never edits the input populations.
The renderer reads its explicit, hash-bound mapping rather than applying a
scientific abundance cutoff itself. Fractions are source equivalents, not yields.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib.heating_colors import _SHARED_SWATCHES
from _lib.source_residence_figure import read_species_key, residence_style, unified_product_tables, display_link_totals
from _lib.source_residence_selection import PROTECTED_CHLORINE_PAIRS, apply_selection


def record(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def select_inventory(nodes: pd.DataFrame, style: dict, threshold_percent: float) -> tuple[dict, pd.DataFrame]:
    if not 0 < threshold_percent < 100:
        raise ValueError("threshold must lie strictly between 0 and 100 percent")
    aliases = {name: group[0] for group in _SHARED_SWATCHES for name in group}
    aliases["hydrogencarbonate"] = "carbonic acid"
    protected_roles = {"parent", "recovered parent", "N-H", "C-H", "C-N", "C-C"}
    protected_names = {"oxidane", "oxidanium", "oxidanyl", "carbon dioxide", "molecular nitrogen", "below-threshold products"}
    protected_names.update(name for pair in PROTECTED_CHLORINE_PAIRS for name in pair)
    group_names = {}
    protected = set()
    for name, item in style["by_name"].items():
        group = "role:" + item["role"] if item["role"] in protected_roles else aliases.get(name, name)
        group_names.setdefault(group, []).append(name)
        if item["role"] in protected_roles or name in protected_names:
            protected.add(group)
    lookup = {name: group for group, names in group_names.items() for name in names}
    if set(nodes.node) - set(lookup):
        raise ValueError("unregistered node names in selection input")
    local = nodes.copy()
    local["display_group"] = local.node.map(lookup)
    values = local.groupby(["material", "stage_rank", "stage_label", "display_group"]).mean_weight.sum()
    checkpoints = nodes[["material", "stage_rank", "stage_label"]].drop_duplicates().sort_values(["material", "stage_rank"])
    rows, groups, hidden = [], [], []
    for group, names in sorted(group_names.items()):
        samples = []
        for checkpoint in checkpoints.itertuples(index=False):
            weight = float(values.get((*checkpoint, group), 0.0))
            samples.append({"material": checkpoint.material, "stage_rank": checkpoint.stage_rank,
                            "stage_label": checkpoint.stage_label, "display_group": group,
                            "members": " | ".join(sorted(names)), "mean_source_equivalents": weight,
                            "mean_percent_of_768": 100 * weight / 768})
        peak = max(row["mean_percent_of_768"] for row in samples)
        keep = group in protected or peak >= threshold_percent
        reason = "protected display identity" if group in protected else "at or above threshold" if keep else "below threshold at every selected checkpoint and material"
        groups.append({"group": group, "members": sorted(names), "peak_mean_percent": peak,
                       "protected": group in protected, "retain": keep, "reason": reason})
        if not keep:
            hidden.extend(names)
        rows.extend({**row, "retain": keep, "reason": reason} for row in samples)
    return {"threshold_percent": threshold_percent, "denominator": 768,
            "selection_rule": "retain protected identities or global maximum pooled checkpoint mean >= threshold; one fixed mapping across materials and checkpoints",
            "statistical_scope": "three-seed pooled mean source-site equivalents; not molecular yield, event frequency, lifetime or full-trajectory maximum",
            "hidden_species": sorted(hidden), "groups": groups,
            "protected_chlorine_pairs": [list(pair) for pair in PROTECTED_CHLORINE_PAIRS],
            "residual_node": "below-threshold products", "residual_label": "other products"}, pd.DataFrame(rows)


def ribbon_salience(nodes: pd.DataFrame, links: pd.DataFrame, style: dict, selection: dict) -> list[dict]:
    """Audit actual grouped links, without inflating thin ribbons or changing selection."""
    n, e = unified_product_tables(nodes, links)
    _, e, _, _ = apply_selection(n, e, style, selection)
    e = display_link_totals(e)
    dark_pair_members = {pair[0] for pair in PROTECTED_CHLORINE_PAIRS}
    result = []
    for group in selection["groups"]:
        if not group["retain"]:
            continue
        fractions = e.loc[e.target_node.isin(group["members"]) & e.mean_weight.gt(0), "mean_weight"] / 768 * 100
        median = float(fractions.median()) if len(fractions) else None
        priority = (median is not None and median < .25 and group["peak_mean_percent"] <= 6
                    and not group["group"].startswith("role:")
                    and group["group"] not in dark_pair_members | {"below-threshold products"})
        result.append({"group": group["group"], "members": group["members"],
                       "peak_mean_percent": group["peak_mean_percent"], "positive_ribbon_count": len(fractions),
                       "median_ribbon_percent_of_768": median,
                       "fraction_ribbons_below_0_25_percent": float((fractions < .25).mean()) if len(fractions) else None,
                       "bright_color_priority": priority})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", required=True, type=Path)
    parser.add_argument("--links", required=True, type=Path)
    parser.add_argument("--species-key", required=True, type=Path)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--threshold-percent", required=True, type=float)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    nodes = pd.read_csv(args.nodes)
    _, key = read_species_key(args.species_key, pd.read_csv(args.catalog))
    style = residence_style(key)
    selection, audit = select_inventory(nodes, style, args.threshold_percent)
    selection["ribbon_salience"] = ribbon_salience(nodes, pd.read_csv(args.links), style, selection)
    selection["salience_rule"] = "retained peak <=6% and median positive displayed ribbon <0.25% of 768; protect fixed role anchors and dark members of chemical pairs from lightness overrides"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / "source_residence_selection_audit.csv"
    audit.to_csv(audit_path, index=False)
    selection.update({"schema": "pap-h2.source-residence-selection/v1",
                      "inputs": [record(p) for p in (args.nodes, args.links, args.species_key, args.catalog)],
                      "builder": record(Path(__file__)), "audit": record(audit_path)})
    path = args.output_dir / "source_residence_selection_manifest.json"
    path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(path), "hidden_species": selection["hidden_species"],
                      "retained_groups": sum(g["retain"] for g in selection["groups"])}, indent=2))


if __name__ == "__main__":
    main()