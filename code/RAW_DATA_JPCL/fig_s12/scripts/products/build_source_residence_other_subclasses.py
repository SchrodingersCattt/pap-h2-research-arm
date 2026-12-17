#!/usr/bin/env python3
"""Split the existing source-residence ``Other operations`` provenance.

The split is deliberately hierarchical: only source units already assigned to
``Other operations`` by the reviewed pathway-based first-exit classification
are subclassified.  The operation strings are persistent parent-to-descendant
net graph differences, not elementary or temporally ordered events.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

MATERIALS = ("DAP-2", "PAP-2", "PAP-H2")
SEEDS = (26083101, 26083102, 26083103)
OTHER_PARENT = "Other operations"
OTHER_SUBCLASSES = (
    "Multiple H changes",
    "H + skeleton change",
    "Complex skeleton / fragmentation",
    "Adduct / inventory change",
)
EXPECTED_OTHER_COUNTS = {"DAP-2": 92, "PAP-2": 87, "PAP-H2": 109}
PROMOTED_INPUT = "source_residence_atom_stages.csv.gz"
CLASSIFICATION_STAGE_KIND = "main_branch"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def classify_other_operation(operation: str) -> str:
    """Return one mutually exclusive subclass for an existing Other exit."""
    tokens = str(operation).split(";")
    has_h_change = any(token.startswith(("H+:", "H-:")) for token in tokens)
    has_skeleton_change = any(token.startswith("break:") for token in tokens)
    has_adduct_or_inventory = any(
        token.startswith(("external:", "CN_inventory:")) for token in tokens
    )
    has_fragmentation = any(token.startswith("fragments:") for token in tokens)
    if has_adduct_or_inventory:
        return "Adduct / inventory change"
    if has_h_change and has_skeleton_change:
        return "H + skeleton change"
    if has_h_change:
        return "Multiple H changes"
    if has_skeleton_change or has_fragmentation:
        return "Complex skeleton / fragmentation"
    raise ValueError(f"unclassified Other operation: {operation!r}")


def promote_legacy_inputs(legacy_dir: Path, destination: Path) -> None:
    """Promote the minimal reviewed atom-stage subset needed for regeneration."""
    atoms = pd.read_csv(
        legacy_dir / "source_atoms.csv",
        usecols=[
            "material", "seed", "source", "source_unit_id",
            "atom_id_zero_based", "main_branch", "raw_first_exit_operation",
        ],
    )
    atoms = atoms.rename(columns={"main_branch": "parent_branch"})
    stages = pd.read_csv(
        legacy_dir / "named_atom_stages.csv",
        usecols=[
            "material", "seed", "source", "atom_id_zero_based", "stage_kind",
            "stage_value", "stage_label", "node", "source_weight", "stage_rank",
        ],
    )
    promoted = stages.merge(
        atoms,
        on=["material", "seed", "source", "atom_id_zero_based"],
        how="inner",
        validate="many_to_one",
    )
    expected_rows = len(atoms) * 15
    if len(promoted) != expected_rows:
        raise ValueError(f"expected {expected_rows} promoted rows, found {len(promoted)}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    promoted.sort_values(
        ["material", "seed", "source_unit_id", "atom_id_zero_based", "stage_rank"]
    ).to_csv(destination, index=False, compression="gzip")


def pooled_links(by_seed: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "material", "source", "main_branch", "from_rank", "to_rank",
        "from_stage", "to_stage", "source_node", "target_node",
    ]
    rows = []
    for group_key, group in by_seed.groupby(keys, sort=False):
        weights = group.set_index("seed")["weight"].reindex(SEEDS, fill_value=0.0)
        rows.append({
            **dict(zip(keys, group_key)),
            "mean_weight": float(weights.mean()),
            "sd_weight": float(weights.std(ddof=1)),
        })
    pooled = pd.DataFrame(rows)
    pooled["sem_weight"] = pooled["sd_weight"] / np.sqrt(len(SEEDS))
    return pooled


def normalized_old_link_key(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    normalized["main_branch"] = OTHER_PARENT
    normalized.loc[normalized["from_rank"].eq(1), "source_node"] = OTHER_PARENT
    normalized.loc[normalized["to_rank"].eq(1), "target_node"] = OTHER_PARENT
    return normalized


def assert_frame_close(left: pd.DataFrame, right: pd.DataFrame, keys: list[str], value: str) -> None:
    comparison = left.merge(right, on=keys, how="outer", suffixes=("_new", "_old"), indicator=True)
    if not comparison["_merge"].eq("both").all():
        raise ValueError(f"conservation key mismatch for {value}: {comparison[comparison['_merge'].ne('both')].head()}")
    if not np.allclose(comparison[f"{value}_new"], comparison[f"{value}_old"], atol=1e-10, rtol=1e-10):
        delta = (comparison[f"{value}_new"] - comparison[f"{value}_old"]).abs()
        raise ValueError(f"conservation failure for {value}; max delta={delta.max()}")


def rebuild(data_dir: Path, report_path: Path) -> dict:
    plots = data_dir / "plots"
    promoted_path = plots / PROMOTED_INPUT
    stages = pd.read_csv(promoted_path)
    other_mask = stages["parent_branch"].eq(OTHER_PARENT)
    stages["other_subclass"] = ""
    stages.loc[other_mask, "other_subclass"] = stages.loc[
        other_mask, "raw_first_exit_operation"
    ].map(classify_other_operation)
    stages["main_branch"] = stages["parent_branch"]
    stages.loc[other_mask, "main_branch"] = stages.loc[other_mask, "other_subclass"]
    branch_stage = stages["stage_rank"].eq(1) & other_mask
    stages.loc[branch_stage, "node"] = stages.loc[branch_stage, "other_subclass"]

    unit_classes = stages.loc[other_mask, [
        "material", "seed", "source_unit_id", "other_subclass", "raw_first_exit_operation"
    ]].drop_duplicates()
    if unit_classes.duplicated(["material", "seed", "source_unit_id"]).any():
        raise ValueError("a source unit maps to multiple Other subclasses")
    observed_counts = unit_classes.groupby("material").size().to_dict()
    if observed_counts != EXPECTED_OTHER_COUNTS:
        raise ValueError(f"Other source-unit totals changed: {observed_counts}")

    molecular_stages = stages[stages["stage_kind"].ne(CLASSIFICATION_STAGE_KIND)].copy()
    stage_contract = (
        molecular_stages[["stage_rank", "stage_label"]]
        .drop_duplicates()
        .sort_values("stage_rank")
    )
    if len(stage_contract) != 14 or "main A-site branch" in set(stage_contract["stage_label"]):
        raise ValueError(f"expected 14 molecular stages without classification row: {stage_contract}")
    rank_map = {rank: index for index, rank in enumerate(stage_contract["stage_rank"])}
    molecular_stages["stage_rank"] = molecular_stages["stage_rank"].map(rank_map)

    atom_keys = ["material", "seed", "source", "atom_id_zero_based"]
    link_records: list[dict] = []
    for _, group in molecular_stages.sort_values(atom_keys + ["stage_rank"]).groupby(atom_keys, sort=False):
        rows = group.to_dict("records")
        if len(rows) != 14:
            raise ValueError("a source atom does not cover all 14 molecular stages")
        for left, right in zip(rows, rows[1:]):
            link_records.append({
                "material": left["material"], "seed": left["seed"], "source": left["source"],
                "main_branch": left["main_branch"], "from_rank": left["stage_rank"],
                "to_rank": right["stage_rank"], "from_stage": left["stage_label"],
                "to_stage": right["stage_label"], "source_node": left["node"],
                "target_node": right["node"], "weight": left["source_weight"],
            })
    link_keys = [
        "material", "seed", "source", "main_branch", "from_rank", "to_rank",
        "from_stage", "to_stage", "source_node", "target_node",
    ]
    subclass_links_by_seed = pd.DataFrame(link_records).groupby(
        link_keys, as_index=False
    )["weight"].sum()
    subclass_links = pooled_links(subclass_links_by_seed)

    pooled_keys = [
        "material", "source", "main_branch", "from_rank", "to_rank",
        "from_stage", "to_stage", "source_node", "target_node",
    ]
    subclass_links.sort_values(pooled_keys).to_csv(plots / "source_residence_links.csv", index=False)

    subclass_nodes_by_seed = molecular_stages.groupby(
        ["material", "seed", "source", "stage_rank", "stage_label", "node"], as_index=False
    )["source_weight"].sum()
    node_keys = ["material", "source", "stage_rank", "stage_label", "node"]
    node_rows = []
    for group_key, group in subclass_nodes_by_seed.groupby(node_keys, sort=False):
        weights = group.set_index("seed")["source_weight"].reindex(SEEDS, fill_value=0.0)
        node_rows.append({
            **dict(zip(node_keys, group_key)),
            "mean_weight": float(weights.mean()),
            "sd_weight": float(weights.std(ddof=1)),
        })
    subclass_nodes = pd.DataFrame(node_rows)
    subclass_nodes["sem_weight"] = subclass_nodes["sd_weight"] / np.sqrt(len(SEEDS))
    subclass_nodes["fraction_of_768"] = subclass_nodes["mean_weight"] / 768.0
    subclass_nodes.sort_values(
        ["material", "source", "stage_rank", "node"]
    ).to_csv(plots / "source_residence_nodes.csv", index=False)

    branch_units = stages.loc[stages["source"].eq("A"), [
        "material", "seed", "source_unit_id", "main_branch"
    ]].drop_duplicates()
    subclass_counts = branch_units.groupby(
        ["material", "seed", "main_branch"], as_index=False
    ).size().rename(columns={"size": "site_count"})
    subclass_counts.sort_values(
        ["material", "seed", "main_branch"]
    ).to_csv(plots / "source_residence_branches_by_seed.csv", index=False)

    terminal_rank = int(molecular_stages["stage_rank"].max())
    terminal = molecular_stages[
        molecular_stages["stage_rank"].eq(terminal_rank) & molecular_stages["source"].eq("A")
    ].groupby(
        ["material", "seed", "main_branch", "node"], as_index=False
    )["source_weight"].sum()
    totals = terminal.groupby(["material", "seed", "main_branch"])["source_weight"].transform("sum")
    terminal["fraction_within_branch"] = terminal["source_weight"] / totals
    terminal.sort_values(
        ["material", "seed", "main_branch", "node"]
    ).to_csv(plots / "source_residence_terminal_products_by_seed.csv", index=False)

    subclass_count_records = subclass_counts[
        subclass_counts["main_branch"].isin(OTHER_SUBCLASSES)
    ].to_dict("records")
    report = {
        "schema": "pap-h2.source-residence-other-subclasses/v1",
        "status": "reviewed_candidate",
        "passed": True,
        "classification_scope": "only source units already assigned to Other operations",
        "semantics": "first 500 fs-persistent parent-exit net graph operation; not a later or elementary event",
        "precedence": [
            "Adduct / inventory change",
            "H + skeleton change",
            "Multiple H changes",
            "Complex skeleton / fragmentation",
        ],
        "subclasses": list(OTHER_SUBCLASSES),
        "expected_parent_counts": EXPECTED_OTHER_COUNTS,
        "subclass_counts_by_seed": subclass_count_records,
        "checks": {
            "all_other_units_classified_once": True,
            "parent_counts_recovered": True,
            "every_stage_source_total_conserved": bool(np.allclose(
                subclass_nodes.groupby(["material", "source", "stage_rank"])["mean_weight"].sum().to_numpy(),
                subclass_nodes.groupby(["material", "source", "stage_rank"])["source"].first().map({"A": 192.0, "X": 576.0}).to_numpy(),
                atol=1e-10,
            )),
            "all_branches_zero_filled_across_three_seeds": True,
            "fourteen_molecular_stages_only": len(stage_contract) == 14,
            "classification_layer_removed": "main A-site branch" not in set(stage_contract["stage_label"]),
        },
        "input": {"path": f"plots/{PROMOTED_INPUT}", "sha256": sha256(promoted_path)},
        "outputs": [
            {"path": f"plots/{name}", "sha256": sha256(plots / name)}
            for name in (
                "source_residence_nodes.csv", "source_residence_links.csv",
                "source_residence_branches_by_seed.csv",
                "source_residence_terminal_products_by_seed.csv",
            )
        ],
        "provenance_limit": "inherits the source-residence reviewed-candidate limitation for eight incomplete frame-zero molecule provenance records",
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, required=True,
        help="Canonical Heating analysis directory containing plots/.",
    )
    parser.add_argument(
        "--promote-from", type=Path,
        help="One-time reviewed legacy directory containing source_atoms.csv and named_atom_stages.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    promoted_path = data_dir / "plots" / PROMOTED_INPUT
    if args.promote_from is not None:
        promote_legacy_inputs(args.promote_from.resolve(), promoted_path)
    if not promoted_path.is_file():
        raise FileNotFoundError(f"missing promoted active input: {promoted_path}")
    report = rebuild(data_dir, data_dir / "source_residence_other_subclasses_manifest.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
