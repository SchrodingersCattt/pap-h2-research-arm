#!/usr/bin/env python3
"""Build an explicit source-residence display table from atom-stage provenance."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

MATERIALS = ("DAP-2", "PAP-2", "PAP-H2")
SEEDS = (26083101, 26083102, 26083103)
DEFAULT_STAGE_LABELS = ("0 ps", "1 ps", "5 ps", "20 ps", "40 ps", "60 ps", "100 ps")
SOURCE_DENOMINATORS = {"A": 192.0, "X": 576.0}
RAW_NAME = "source_residence_atom_stages.csv.gz"
NODE_NAME = "source_residence_display_nodes.csv"
LINK_NAME = "source_residence_display_links.csv"
MANIFEST_NAME = "source_residence_display_manifest.json"
AUDIT_NAME = "source_residence_display_gating_audit.csv"
RECOVERED_PREFIX = "recovered parent: "


def gate_first_exit(molecular: pd.DataFrame, exits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply accepted onset times by initial atom membership, never by site numbering."""
    exits = exits[exits["temperature_K"].eq(1666) & exits["material"].isin(molecular["material"].unique())
                  & exits["seed"].isin(molecular["seed"].unique())].copy()
    if not exits["persistence_fs"].eq(500).all():
        raise ValueError("Expected accepted 500 fs persistent exits")
    membership = []
    for row in exits.to_dict("records"):
        censored = str(row["censored"]).lower()
        if censored not in {"true", "false"}:
            raise ValueError("Invalid censoring flag")
        onset = np.inf if censored == "true" else float(row["exit_time_fs"])
        if censored == "false" and not np.isfinite(onset):
            raise ValueError("Missing accepted onset")
        for atom in str(row["parent_atom_ids_zero_based"]).split(";"):
            membership.append({"material": row["material"], "seed": row["seed"],
                               "atom_id_zero_based": int(atom), "accepted_site": row["site"],
                               "accepted_onset_fs": onset})
    keys = ["material", "seed", "atom_id_zero_based"]
    members = pd.DataFrame(membership)
    if members.duplicated(keys).any():
        raise ValueError("Overlapping accepted parent memberships")
    a = molecular[molecular["source"].eq("A")].copy()
    initial = a[a["stage_value"].eq(0)][keys + ["node"]].rename(columns={"node": "initial_parent"})
    a = a.merge(initial, on=keys, validate="many_to_one").merge(members, on=keys, how="left", validate="many_to_one")
    if a["accepted_site"].isna().any():
        raise ValueError("A source atoms missing from accepted parent memberships")
    unit_keys = ["material", "seed", "accepted_site"]
    if not a.groupby(unit_keys)["initial_parent"].nunique().eq(1).all():
        raise ValueError("Accepted parent membership has inconsistent stage-zero names")
    initial_weights = a[a["stage_value"].eq(0)].groupby(unit_keys)["source_weight"].sum()
    counts = exits.groupby(["material", "seed"]).size()
    if len(initial_weights) != len(exits) or not np.allclose(initial_weights, 1):
        raise ValueError("Incomplete accepted parent membership or non-unit source weights")
    a["raw_node"] = a["node"]
    unexited = a["stage_value"].mul(1000).lt(a["accepted_onset_fs"])
    recovered = ~unexited & a["raw_node"].eq(a["initial_parent"])
    a.loc[unexited, "node"] = a.loc[unexited, "initial_parent"]
    a.loc[recovered, "node"] = RECOVERED_PREFIX + a.loc[recovered, "initial_parent"]
    rows = []
    for (material, seed, label), group in a.groupby(["material", "seed", "stage_label"]):
        time_fs = float(group["stage_value"].iloc[0]) * 1000
        accepted = exits[exits["material"].eq(material) & exits["seed"].eq(seed)]
        expected = int((accepted["censored"].astype(str).str.lower().eq("true") | accepted["exit_time_fs"].gt(time_fs)).sum())
        actual = float(group.loc[group["node"].eq(group["initial_parent"]), "source_weight"].sum())
        if not np.isclose(actual, expected):
            raise ValueError("Unexited A weights disagree with main-evo accepted first exits")
        rows.append({"material": material, "seed": seed, "stage_label": label, "time_fs": time_fs,
                     "initial_A_units": int(counts.loc[(material, seed)]),
                     "main_evo_unexited": expected, "gated_unexited_weight": actual,
                     "raw_parent_weight": float(group.loc[group["raw_node"].eq(group["initial_parent"]), "source_weight"].sum()),
                     "recovered_parent_weight": float(group.loc[group["node"].str.startswith(RECOVERED_PREFIX), "source_weight"].sum()),
                     "changed_weight": float(group.loc[group["node"].ne(group["raw_node"]), "source_weight"].sum()),
                     "parent_name": group["initial_parent"].iloc[0]})
    x = molecular[molecular["source"].eq("X")].copy()
    return pd.concat([a[molecular.columns], x], ignore_index=True), pd.DataFrame(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pooled(records: pd.DataFrame, keys: list[str], value: str) -> pd.DataFrame:
    grouped = records.groupby(keys + ["seed"], as_index=False)[value].sum()
    rows = []
    for group_key, group in grouped.groupby(keys, sort=False):
        values = group.set_index("seed")[value].reindex(SEEDS, fill_value=0.0)
        rows.append({
            **dict(zip(keys, group_key)),
            "mean_weight": float(values.mean()),
            "sd_weight": float(values.std(ddof=1)),
        })
    out = pd.DataFrame(rows)
    out["sem_weight"] = out["sd_weight"] / np.sqrt(len(SEEDS))
    return out


def build(data_dir: Path, stage_labels: tuple[str, ...], persistent_exits: Path) -> dict:
    plots = data_dir / "plots"
    raw_path = plots / RAW_NAME
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)
    if len(stage_labels) < 2 or len(set(stage_labels)) != len(stage_labels):
        raise ValueError("stage labels must contain at least two unique values")
    raw = pd.read_csv(raw_path)
    molecular = raw[raw["stage_kind"].eq("time")].copy()
    observed_labels = (
        molecular[["stage_rank", "stage_label"]]
        .drop_duplicates()
        .sort_values("stage_rank")["stage_label"]
        .tolist()
    )
    missing = [label for label in stage_labels if label not in observed_labels]
    if missing:
        raise ValueError(f"requested display stages are absent: {missing}")
    stage_rank_map = {label: index for index, label in enumerate(stage_labels)}
    molecular = molecular[molecular["stage_label"].isin(stage_labels)].copy()
    molecular["display_stage_rank"] = molecular["stage_label"].map(stage_rank_map)
    atom_keys = ["material", "seed", "source", "atom_id_zero_based"]
    coverage = molecular.groupby(atom_keys)["stage_label"].nunique()
    expected_atoms = len(molecular.groupby(atom_keys))
    if len(coverage) != expected_atoms or not coverage.eq(len(stage_labels)).all():
        raise ValueError("selected display stages do not cover every material/seed/source atom")
    if set(molecular["seed"]) != set(SEEDS):
        raise ValueError("unexpected seed set in atom-stage input")

    molecular, gating_audit = gate_first_exit(molecular, pd.read_csv(persistent_exits))
    if not gating_audit["initial_A_units"].eq(192).all():
        raise ValueError("Expected 192 initial A units per seed")

    node_keys = ["material", "source", "display_stage_rank", "stage_label", "node"]
    nodes = pooled(molecular, node_keys, "source_weight")
    nodes = nodes.rename(columns={"display_stage_rank": "stage_rank"})
    nodes["fraction_of_768"] = nodes["mean_weight"] / 768.0
    nodes = nodes.sort_values(["material", "source", "stage_rank", "node"]).reset_index(drop=True)

    link_rows = []
    for atom_key, group in molecular.sort_values(atom_keys + ["display_stage_rank"]).groupby(atom_keys, sort=False):
        rows = group.to_dict("records")
        if len(rows) != len(stage_labels):
            raise ValueError(f"atom does not cover selected stages: {atom_key}")
        for left, right in zip(rows, rows[1:]):
            branch = left.get("main_branch")
            if pd.isna(branch) or str(branch) == "":
                branch = left.get("parent_branch")
            link_rows.append({
                "material": left["material"],
                "seed": int(left["seed"]),
                "source": left["source"],
                "main_branch": str(branch),
                "from_rank": int(left["display_stage_rank"]),
                "to_rank": int(right["display_stage_rank"]),
                "from_stage": left["stage_label"],
                "to_stage": right["stage_label"],
                "source_node": left["node"],
                "target_node": right["node"],
                "weight": float(left["source_weight"]),
            })
    links_by_seed = pd.DataFrame(link_rows)
    link_keys = [
        "material", "source", "main_branch", "from_rank", "to_rank",
        "from_stage", "to_stage", "source_node", "target_node",
    ]
    links = pooled(links_by_seed, link_keys, "weight")
    links = links.sort_values(link_keys).reset_index(drop=True)

    for source, denominator in SOURCE_DENOMINATORS.items():
        totals = nodes[nodes["source"].eq(source)].groupby(["material", "stage_rank"])["mean_weight"].sum()
        if not np.allclose(totals.to_numpy(), denominator, atol=1e-10):
            raise ValueError(f"node conservation failed for source {source}")
        link_totals = links[links["source"].eq(source)].groupby(["material", "from_rank"])["mean_weight"].sum()
        if not np.allclose(link_totals.to_numpy(), denominator, atol=1e-10):
            raise ValueError(f"link conservation failed for source {source}")

    nodes.to_csv(plots / NODE_NAME, index=False)
    links.to_csv(plots / LINK_NAME, index=False)
    gating_audit.to_csv(plots / AUDIT_NAME, index=False)
    manifest = {
        "schema": "pap-h2.source-residence-display/v2",
        "builder": {"path": "scripts/products/build_source_residence_display.py", "sha256": sha256(Path(__file__))},
        "persistent_exits": {"path": str(persistent_exits.resolve()), "sha256": sha256(persistent_exits)},
        "gating_audit": {"path": AUDIT_NAME, "sha256": sha256(plots / AUDIT_NAME)},
        "gate": "A atoms matched by initial membership; t < accepted onset remains original parent; t >= onset uses named snapshot; returned parent named recovered parent",
        "limitations": ["Accepted 500 fs persistence is not recomputed; onset is not shifted by 500 fs",
                        "X remains raw/current; labels are source-conditioned, not necessarily whole-component states",
                        "No post-exit species lifetime filter; recovered parent is a named parent graph, not renewed survival",
                        "Raw atom-stage provenance and exact opening product roles are preserved"],
        "status": "reviewed_candidate",
        "raw_input": {"path": RAW_NAME, "sha256": sha256(raw_path)},
        "selected_stage_labels": list(stage_labels),
        "selected_stage_count": len(stage_labels),
        "raw_molecular_stage_count": len(observed_labels),
        "source_denominators": SOURCE_DENOMINATORS,
        "normalization": "A/X provenance weights 192/576; renderer unifies named states into 768-equivalent checkpoint columns",
        "outputs": [
            {"path": NODE_NAME, "sha256": sha256(plots / NODE_NAME)},
            {"path": LINK_NAME, "sha256": sha256(plots / LINK_NAME)},
        ],
        "checks": {
            "all_materials": True,
            "all_seeds": True,
            "all_selected_stages_covered": True,
            "node_conservation": True,
            "link_conservation": True,
            "nonadjacent_links_rebuilt_from_atom_stages": True,
            "accepted_500fs_onsets_reused": True,
            "unexited_A_matches_accepted_sites": bool(np.allclose(
                gating_audit["gated_unexited_weight"], gating_audit["main_evo_unexited"])),
        },
    }
    (plots / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--persistent-exits", type=Path, required=True)
    parser.add_argument("--stage-label", action="append", dest="stage_labels")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labels = tuple(args.stage_labels or DEFAULT_STAGE_LABELS)
    print(json.dumps(build(args.data_dir.resolve(), labels, args.persistent_exits.resolve()), indent=2))


if __name__ == "__main__":
    main()

