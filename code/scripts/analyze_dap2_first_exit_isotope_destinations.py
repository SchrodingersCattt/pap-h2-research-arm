"""Summarize initial H/D candidate origins and destinations at N-H-class exits."""
from __future__ import annotations

import argparse
from itertools import product
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def verify_table(table_path: Path, manifest_path: Path, relative_table: str,
                 required_item: str | None = None) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if required_item and required_item not in manifest.get("items", []):
        raise ValueError(f"{manifest_path} lacks required analysis item {required_item}")
    entries = [item for item in manifest.get("tables", []) if item.get("path") == relative_table]
    if len(entries) != 1 or not table_path.is_file() or sha256(table_path) != entries[0].get("sha256"):
        raise ValueError(f"source table is not hash-bound to its analysis manifest: {table_path}")
    return manifest


def isotope_events(labels: pd.DataFrame, destinations: pd.DataFrame,
                   channel_id: str, pathway: str) -> pd.DataFrame:
    event_keys = ["material", "temperature_K", "seed", "site", "exit_frame"]
    required_labels = set(event_keys + ["pathway", "candidate_initial_h_atom_ids_one_based",
                                        "resolved_atom_id_one_based", "initial_isotope_label"])
    required_destinations = set(event_keys + ["h_atom", "pathway", "channels", "acceptor", "destination"])
    if required_labels - set(labels.columns) or required_destinations - set(destinations.columns):
        raise ValueError("first-exit isotope or destination table lacks required fields")
    if labels.duplicated(event_keys).any():
        raise ValueError("first-exit isotope table contains duplicate event keys")
    dest = destinations[(destinations["pathway"] == pathway) & destinations["channels"].fillna("").map(
        lambda value: channel_id in str(value).split(";"))].copy()
    dest["h_atom"] = pd.to_numeric(dest["h_atom"], errors="raise").astype(int)
    label_rows = labels[labels["pathway"] == pathway].copy()
    label_rows["resolved_atom_id_one_based"] = pd.to_numeric(
        label_rows["resolved_atom_id_one_based"], errors="coerce"
    )
    resolved = label_rows[label_rows["resolved_atom_id_one_based"].notna()].copy()
    resolved["h_atom"] = resolved["resolved_atom_id_one_based"].astype(int)
    join_keys = event_keys + ["h_atom"]
    merged = resolved.merge(dest[join_keys + ["acceptor", "destination"]], on=join_keys,
                            how="left", validate="one_to_one")
    if merged[["acceptor", "destination"]].isna().any().any():
        raise ValueError("resolved initial-isotope candidate is unmatched to its destination row")
    unresolved = label_rows[label_rows["resolved_atom_id_one_based"].isna()].copy()
    unresolved["h_atom"] = np.nan
    unresolved["acceptor"] = "unresolved"
    unresolved["destination"] = "unresolved"
    cols = list(label_rows.columns) + ["h_atom", "acceptor", "destination"]
    return pd.concat([merged.reindex(columns=cols), unresolved.reindex(columns=cols)], ignore_index=True)


def summarize_sample(sample_id: str, frame: pd.DataFrame):
    candidate_rows = []
    category_rows = []
    for (temperature, label), group in frame.groupby(["temperature_K", "initial_isotope_label"], dropna=False):
        resolved = group[group["acceptor"] != "unresolved"]
        candidate_rows.append({
            "sample_id": sample_id, "temperature_K": int(temperature),
            "initial_isotope_label": label, "first_exit_candidates": int(len(group)),
            "resolved_candidates": int(len(resolved)), "unresolved_candidates": int(len(group) - len(resolved)),
            "scope": "single initial-site atom candidate per N-H-class first exit where resolvable",
        })
        for stage, column in (("exit_onset", "acceptor"), ("plus_500fs", "destination")):
            if resolved.empty:
                continue
            counts = resolved[column].value_counts(dropna=False)
            for category, count in counts.items():
                category_rows.append({
                    "sample_id": sample_id, "temperature_K": int(temperature),
                    "initial_isotope_label": label, "stage": stage,
                    "category": str(category), "candidate_count": int(count),
                    "resolved_candidate_fraction": float(count / len(resolved)),
                    "resolved_candidate_denominator": int(len(resolved)),
                })
    return pd.DataFrame(candidate_rows), pd.DataFrame(category_rows)


def mixed_seed_table(frame: pd.DataFrame, temperature: int, acceptor_category: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected = frame[(frame["temperature_K"] == temperature) &
                     (frame["initial_isotope_label"].isin(["initial-D", "initial-H"]))].copy()
    rows = []
    for seed, group in selected.groupby("seed"):
        for label in ("initial-D", "initial-H"):
            candidates = group[group["initial_isotope_label"] == label]
            if candidates.empty:
                raise ValueError(f"missing {label} candidates for mixed-sample seed {seed}")
            rows.append({
                "seed": int(seed), "initial_isotope_label": label,
                "resolved_candidates": int(len(candidates)),
                "acceptor_category_count": int((candidates["acceptor"] == acceptor_category).sum()),
                "acceptor_category_fraction": float((candidates["acceptor"] == acceptor_category).mean()),
                "destination_500fs_category_count": int((candidates["destination"] == acceptor_category).sum()),
                "destination_500fs_category_fraction": float((candidates["destination"] == acceptor_category).mean()),
            })
    seed_frame = pd.DataFrame(rows).sort_values(["seed", "initial_isotope_label"]).reset_index(drop=True)
    seeds = sorted(seed_frame["seed"].unique())
    if len(seeds) != int(len(seeds)) or len(seeds) != 3:
        raise ValueError(f"expected three mixed-sample seed clusters, found {len(seeds)}")
    boot_rows = []
    for stage, count_column in (("exit_onset", "acceptor_category_count"),
                                ("plus_500fs", "destination_500fs_category_count")):
        differences = []
        for picks in product(seeds, repeat=len(seeds)):
            boot = pd.concat([seed_frame[seed_frame["seed"] == seed] for seed in picks], ignore_index=True)
            values = {}
            for label in ("initial-D", "initial-H"):
                group = boot[boot["initial_isotope_label"] == label]
                numerator = int(group[count_column].sum())
                denominator = int(group["resolved_candidates"].sum())
                values[label] = numerator / denominator
            differences.append(100.0 * (values["initial-H"] - values["initial-D"]))
        point = {}
        for label in ("initial-D", "initial-H"):
            group = seed_frame[seed_frame["initial_isotope_label"] == label]
            point[label] = int(group[count_column].sum()) / int(group["resolved_candidates"].sum())
        interval = np.percentile(differences, [2.5, 97.5])
        boot_rows.append({
            "temperature_K": temperature, "stage": stage,
            "category": acceptor_category,
            "initial_D_fraction": point["initial-D"], "initial_H_fraction": point["initial-H"],
            "H_minus_D_fraction_pp": 100.0 * (point["initial-H"] - point["initial-D"]),
            "H_minus_D_boot_ci_2p5_pp": float(interval[0]),
            "H_minus_D_boot_ci_97p5_pp": float(interval[1]),
            "bootstrap_resamples": len(differences), "seed_clusters": len(seeds),
            "method": "paired seed-cluster resampling within the same 50% sample",
        })
    return seed_frame, pd.DataFrame(boot_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True, help="new output directory")
    args = parser.parse_args()
    config_path = resolve(args.config)
    output = resolve(args.output_dir)
    if output.exists():
        raise FileExistsError(f"preserving existing output; choose a new directory: {output}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema") != "pap-h2.dap2-initial-isotope-first-exit-destinations/v1":
        raise ValueError("unsupported configuration schema")
    loaded = {}
    source_manifests = {}
    input_records = []
    for key, source in config["sources"].items():
        sample_paths = {name: resolve(source[name]) for name in
                        ("labels", "labels_manifest", "destinations", "events_manifest")}
        label_manifest = verify_table(sample_paths["labels"], sample_paths["labels_manifest"],
                                      "audit/isotope_initial_first_exits.csv", "isotope_labels")
        event_manifest = verify_table(sample_paths["destinations"], sample_paths["events_manifest"],
                                       "audit/h_destination_events.csv", "channel_rates")
        if sorted(label_manifest.get("input_identity", [])) != sorted(event_manifest.get("input_identity", [])):
            raise ValueError(f"label and destination inputs differ for {key}")
        labels = pd.read_csv(sample_paths["labels"])
        destinations = pd.read_csv(sample_paths["destinations"])
        merged = isotope_events(labels, destinations, config["channel_id"], config["pathway"])
        loaded[key] = {"sample_id": source["sample_id"], "events": merged}
        source_manifests[key] = {
            "input_identity": sorted(event_manifest.get("input_identity", [])),
            "labels_manifest": str(sample_paths["labels_manifest"]),
            "events_manifest": str(sample_paths["events_manifest"]),
        }
        for role, table_key, table in (("labels", "labels", sample_paths["labels"]),
                                       ("destinations", "destinations", sample_paths["destinations"]),
                                       ("labels_manifest", "labels_manifest", sample_paths["labels_manifest"]),
                                       ("events_manifest", "events_manifest", sample_paths["events_manifest"])):
            input_records.append({"sample": key, "role": role, "path": str(table),
                                  "bytes": table.stat().st_size, "sha256": sha256(table)})

    candidate_tables, category_tables = [], []
    for key, payload in loaded.items():
        candidates, categories = summarize_sample(payload["sample_id"], payload["events"])
        candidate_tables.append(candidates)
        category_tables.append(categories)
    candidates = pd.concat(candidate_tables, ignore_index=True)
    categories = pd.concat(category_tables, ignore_index=True)
    mixed = loaded["random_50"]["events"]
    seed_table, mixed_bootstrap = mixed_seed_table(
        mixed, int(config["mixed_temperature_K"]), "HClO4 (intact ClO4)"
    )

    output.mkdir(parents=True, exist_ok=False)
    (output / "tables").mkdir()
    (output / "audit").mkdir()
    outputs = {
        "tables/initial_isotope_candidate_counts.csv": candidates,
        "tables/initial_isotope_candidate_destinations.csv": categories,
        "tables/random50_1666_hclo4_candidates_by_seed.csv": seed_table,
        "tables/random50_1666_hclo4_candidate_fraction_difference.csv": mixed_bootstrap,
    }
    for relative, frame in outputs.items():
        frame.to_csv(output / relative, index=False)
    output_records = [{"path": relative, "bytes": (output / relative).stat().st_size,
                       "sha256": sha256(output / relative), "rows": int(len(frame))}
                      for relative, frame in outputs.items()]
    manifest = {
        "schema": "pap-h2.dap2-initial-isotope-first-exit-destinations-analysis/v1",
        "campaign": "heating", "model": config["model"], "material": config["material"],
        "output_dir": str(output),
        "config": {"path": str(config_path), "sha256": sha256(config_path)},
        "analysis_software": {"path": str(Path(__file__).resolve()),
                              "sha256": sha256(Path(__file__).resolve()),
                              "pandas_version": pd.__version__, "numpy_version": np.__version__},
        "sources": input_records, "source_manifest_identities": source_manifests,
        "channel_id": config["channel_id"], "pathway": config["pathway"],
        "mixed_temperature_K": int(config["mixed_temperature_K"]),
        "bootstrap": config["bootstrap"], "outputs": output_records,
        "claim_boundary": config["claim_boundary"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(output), "outputs": output_records,
                      "analysis_manifest": str(output / "analysis_manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
