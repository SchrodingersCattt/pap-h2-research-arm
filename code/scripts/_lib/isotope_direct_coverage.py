"""Reconcile exact direct-transfer occurrences with rate-bearing reactions."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from _lib import legacy_heating as legacy
from _lib.legacy_species import role_for
from pathway_classifier import classify_pathway_details


def initial_parent_from_species(species_path, formula):
    _, species = legacy.read_species(species_path)
    parents = [(float(np.sum(series)), smiles) for smiles, series in species.items()
               if role_for(smiles, formula) == "parent_A"]
    if not parents:
        raise ValueError(f"no parent A-site species in {species_path}")
    return max(parents)[1]


def is_exact_direct(reaction, parent, material_config, policy, classifier=classify_pathway_details):
    if not isinstance(reaction, str) or reaction.count("->") != 1:
        return False
    left, right = reaction.split("->", 1)
    reactants, products = legacy.split_reaction_side(left), legacy.split_reaction_side(right)
    if not (len(reactants) == 2 and reactants.count(parent) == 1 and
            reactants.count(policy["perchlorate_smiles"]) == 1 and len(products) == 2 and
            products.count(policy["protonated_perchlorate_smiles"]) == 1):
        return False
    details = classifier(reaction, material_config["parent_formula"], material_config["topology"],
                         material_config["b_site"], parent_smiles={parent})
    return details.get("operation") == policy["operation"] and details.get("pathway") == policy["pathway"]


def reconcile_counts(raw_counts, rate_counts):
    """Return every reaction in either source, retaining missing or mismatched counts."""
    rows = []
    for reaction in sorted(set(raw_counts) | set(rate_counts)):
        raw = int(raw_counts.get(reaction, 0))
        rated = int(rate_counts.get(reaction, 0))
        rows.append({"reaction": reaction, "raw_occurrences": raw, "rate_occurrences": rated,
                     "difference": rated - raw, "status": "matched" if raw == rated else "mismatch"})
    return rows


def audit_record(record, species_path, reaction_path, rate_table, material_config, policy):
    parent = initial_parent_from_species(species_path, material_config["parent_formula"])
    raw_counts = Counter()
    with Path(reaction_path).open(encoding="utf-8", errors="strict") as f:
        for line in f:
            fields = line.split()
            if len(fields) < 2:
                continue
            occurrence, reaction = int(fields[0]), fields[1]
            if occurrence > 0 and is_exact_direct(reaction, parent, material_config, policy):
                raw_counts[reaction] += occurrence
    selected = rate_table[(rate_table["material"] == record["material"]) &
                          (rate_table["temperature_K"] == int(record["temperature_K"])) &
                          (rate_table["seed"] == int(record["seed"])) &
                          (rate_table["operation"] == policy["operation"]) &
                          (rate_table["pathway"] == policy["pathway"])]
    rate_counts = Counter()
    for row in selected.itertuples(index=False):
        if is_exact_direct(row.reaction, parent, material_config, policy):
            rate_counts[row.reaction] += int(row.occurrence)
    detail = reconcile_counts(raw_counts, rate_counts)
    key = {"material": record["material"], "temperature_K": int(record["temperature_K"]), "seed": int(record["seed"])}
    summary = {**key, "parent_smiles": parent, "raw_reactions": len(raw_counts),
               "raw_occurrences": int(sum(raw_counts.values())), "rate_reactions": len(rate_counts),
               "rate_occurrences": int(sum(rate_counts.values())),
               "mismatched_reactions": sum(row["status"] != "matched" for row in detail),
               "status": "passed" if raw_counts == rate_counts else "incomplete"}
    return summary, [{**key, **row} for row in detail]


def coverage_tables(records, rates, science, policy):
    summaries, details = [], []
    for record in records:
        sidecars = record.get("sidecars") or {}
        if not sidecars.get("species") or not sidecars.get("reactions"):
            raise ValueError("direct coverage audit requires species and reaction sidecars")
        summary, rows = audit_record(record, sidecars["species"], sidecars["reactions"], rates,
                                     science["materials"][record["material"]], policy)
        summaries.append(summary)
        details.extend(rows)
    return pd.DataFrame(summaries), pd.DataFrame(details, columns=["material", "temperature_K", "seed", "reaction",
        "raw_occurrences", "rate_occurrences", "difference", "status"])
