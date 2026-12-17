"""I/O and mass-conserving application of an explicitly precomputed display map."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROTECTED_CHLORINE_PAIRS = (
    ("perchlorate", "perchloric acid"),
    ("chlorine trioxide", "chloric acid"),
    ("chlorine dioxide", "HClO2 connectivity state"),
    ("chlorine monoxide", "hypochlorous acid"),
    ("chlorine atom", "hydrogen chloride"),
)


def read_selection(path: Path, nodes_path: Path) -> dict:
    selection = json.loads(path.read_text())
    if selection.get("schema") != "pap-h2.source-residence-selection/v1" or selection.get("denominator") != 768:
        raise ValueError("unsupported source-residence display selection")
    inputs = {Path(r["path"]).resolve(): r for r in selection["inputs"]}
    if nodes_path.resolve() not in inputs:
        raise ValueError("selection is not bound to these display nodes")
    for record in [*selection["inputs"], selection["audit"]]:
        if hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("stale display-selection input or audit")
    hidden = [name for g in selection["groups"] if not g["retain"] for name in g["members"]]
    if sorted(hidden) != selection["hidden_species"] or any(g["protected"] and not g["retain"] for g in selection["groups"]):
        raise ValueError("inconsistent or unprotected selection mapping")
    return selection


def apply_selection(nodes: pd.DataFrame, links: pd.DataFrame, style: dict, selection: dict):
    """Map both endpoints and sum weights; never filter out mass or recompute a cutoff."""
    hidden = set(selection["hidden_species"])
    residual = selection["residual_node"]
    if hidden - set(style["by_name"]) or residual in hidden:
        raise ValueError("selection contains unknown or residual identities")
    protected_roles = {"parent", "recovered parent", "N-H", "C-H", "C-N", "C-C"}
    protected_names = {"oxidane", "oxidanium", "oxidanyl", "carbon dioxide", "molecular nitrogen"}
    protected_names.update(name for pair in PROTECTED_CHLORINE_PAIRS for name in pair)
    if hidden & protected_names or any(style["by_name"][name]["role"] in protected_roles for name in hidden):
        raise ValueError("cannot hide protected A-site states")
    mapping = {name: residual for name in hidden}
    original = nodes.groupby(["material", "source", "stage_rank"]).mean_weight.sum()
    n, e, styled = nodes.copy(deep=True), links.copy(deep=True), deepcopy(style)
    n["node"] = n.node.replace(mapping)
    n = n.groupby(["material", "source", "stage_rank", "stage_label", "node"], as_index=False).mean_weight.sum()
    n["fraction_of_768"] = n.mean_weight / 768
    n["display_source"] = n.source
    e["source_node"] = e.source_node.replace(mapping)
    e["target_node"] = e.target_node.replace(mapping)
    columns = ["material", "source", "target_source", "from_rank", "to_rank", "source_node", "target_node", "main_branch"]
    e = e.groupby(columns, as_index=False, dropna=False).mean_weight.sum()
    observed = n.groupby(["material", "source", "stage_rank"]).mean_weight.sum()
    checks = {"selection_preserves_source_totals": bool(np.allclose(original, observed.reindex(original.index))),
              "selection_hidden_nodes_absent": not bool(set(n.node) & hidden),
              "selection_nonnegative": bool(n.mean_weight.ge(0).all() and e.mean_weight.ge(0).all())}
    identity = ["material", "source", "stage_rank", "node"]
    for label, source, rank, node in (("outgoing", "source", "from_rank", "source_node"),
                                      ("incoming", "target_source", "to_rank", "target_node")):
        actual = e.groupby(["material", source, rank, node]).mean_weight.sum()
        actual.index.names = identity
        expected = n[n.stage_rank.isin(e[rank])].groupby(identity).mean_weight.sum()
        checks["selection_" + label + "_node_conservation"] = (
            set(actual.index) == set(expected.index)
            and bool(np.allclose(expected, actual.reindex(expected.index))))
    if not all(checks.values()):
        raise ValueError(f"display grouping violates conservation: {checks}")
    styled["hidden_species"] = sorted(hidden)
    gray = styled["by_name"][residual]["color"]
    for item in styled["name_level_entries"]:
        if item["name"] in hidden:
            item.update(color=gray, display_aggregate=residual)
        if item["name"] == residual:
            item["label"] = selection["residual_label"]
    # deepcopy preserves aliases between the name registry and the entry list.
    for item in styled["records"]:
        if set(item["names"]).issubset(hidden):
            item.update(color=gray, display_aggregate=residual)
        if residual in item["names"]:
            item["label"] = selection["residual_label"]
    styled["visual_entries"] = [r for r in styled["visual_entries"] if not set(r["names"]).issubset(hidden)]
    return n, e, styled, checks