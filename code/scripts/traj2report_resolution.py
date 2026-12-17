#!/usr/bin/env python3
"""Build and validate the PAP-H2 reaction-resolution ladder.

This command only reads sealed traj2report/chemical and report artifacts. It
does not rerun ReacNet, edit existing formula/SMILES reports, or infer a
mechanism from a projected key.

The output separates nested member -> generation-center classes from the
orthogonal complete-preparation and display partitions. Post-generation events
are represented by an explicitly count-only profile until a source-event suffix
canonicalizer is approved.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCHEMA = "traj2report-resolution-v1"
MEMBER_FIELDS = [
    "member_id", "run", "component", "material", "product",
    "generation_family_id", "generation_key_sha256",
    "full_preparation_route_id", "display_path_id", "branch_dag_id",
    "branch_dag_status", "post_generation_variant_id",
    "post_generation_variant_resolution", "post_generation_events",
    "post_generation_nonproduct_states", "first_generation_event",
    "final_birth", "source_partition", "local_issues", "unique_H_site",
    "recipient_known", "hflow_available", "source_trace_verified",
]


def packed(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value: Any) -> str:
    return hashlib.sha256(packed(value).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def repo_root_from_manifest(path: Path) -> Path:
    path = path.resolve()
    return path.parent.parent if path.parent.name == "manifests" else path.parent


def resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_input_manifest(path: Path) -> tuple[Path, dict[str, Any]]:
    manifest = load_json(path)
    require(manifest.get("schema") == "traj2report-resolution-input-v1",
            f"unexpected input manifest schema: {manifest.get('schema')}")
    return repo_root_from_manifest(path), manifest


def run_from_center(path: Path) -> str:
    suffix = ".generation.sqlite"
    require(path.name.endswith(suffix), f"not a centers database: {path}")
    return path.name[:-len(suffix)]


def metadata(db: sqlite3.Connection) -> dict[str, str]:
    return dict(db.execute("select key,value from metadata"))


def generation_key(case: dict[str, Any]) -> dict[str, Any]:
    key = case.get("key", {})
    return {
        "material": case.get("material"),
        "product": case.get("formula"),
        "states": key.get("states", []),
        "before_states": key.get("before_states", []),
        "operators": key.get("operators", []),
        "nn_milestone": key.get("nn_milestone"),
    }


def post_generation_profile(case: dict[str, Any]) -> dict[str, Any]:
    witness = case.get("witness", [])
    count = sum(
        item.get("disposition") == "post_generation_exchange_or_reformation"
        for item in witness
    )
    return {
        "post_generation_events": int(case.get("post_generation_events", 0)),
        "post_generation_nonproduct_states": int(
            case.get("post_generation_nonproduct_states", 0)
        ),
        "post_generation_witness_rows": int(count),
        "resolution": "count_profile_only_v1",
    }


def branch_descriptor(case: dict[str, Any]) -> tuple[str | None, str]:
    if case.get("formula") == "N2":
        return None, "not_computed_two_anchor_dependency_dag"
    return case.get("mainline"), "single_anchor_inherits_generation_key"


def load_members(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    out = {(row["run"], int(row["component"])): row for row in rows}
    require(len(out) == len(rows), "duplicate run/component member in members.csv")
    return out


def load_display_paths(path: Path) -> dict[tuple[str, int], str]:
    data = load_json(path)
    out: dict[tuple[str, int], str] = {}
    for item in data["paths"]:
        heading = item.get("heading")
        path_id = (
            f"{item['material']}:{item['product']}:P{heading:05d}"
            if heading is not None
            else f"{item['material']}:{item['product']}:EMPTY"
        )
        for run, _bit, component in item["members"]:
            key = (run, int(component))
            require(key not in out, f"member appears in multiple display paths: {key}")
            out[key] = path_id
    return out


def collect_cases(repo_root: Path, manifest: dict[str, Any],
                  members: dict[tuple[str, int], dict[str, str]],
                  display_paths: dict[tuple[str, int], str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    runtime = resolve_path(repo_root, manifest["generation_runtime_root"])
    centers = sorted(runtime.glob(manifest.get("generation_glob", "*.generation.sqlite")))
    require(centers, f"no generation databases under {runtime}")
    records: list[dict[str, Any]] = []
    center_meta: dict[str, Any] = {}
    for center in centers:
        run = run_from_center(center)
        with sqlite3.connect(center) as db:
            meta = metadata(db)
            require(meta.get("schema") == "chemical-center-generation-v4-heavy-rings",
                    f"{run}: unexpected generation schema {meta.get('schema')}")
            center_meta[run] = {
                "path": str(center.relative_to(repo_root)),
                "bytes": center.stat().st_size,
                "metadata_schema": meta.get("schema"),
                "source": meta.get("source"),
                "source_seals": json.loads(meta["source_seals"])
                if meta.get("source_seals") else None,
            }
            query = "select component,mainline,preparation_route,evidence from cases order by component"
            for component, mainline, route, evidence in db.execute(query):
                case = json.loads(evidence)
                key = (run, int(component))
                member = members.get(key)
                require(member is not None, f"center case missing from members.csv: {key}")
                require(case["mainline"] == mainline, f"mainline mismatch: {key}")
                require(case["preparation_route"] == route, f"route mismatch: {key}")
                profile = post_generation_profile(case)
                profile_id = "PGP" + digest(profile)[:20]
                branch_id, branch_status = branch_descriptor(case)
                records.append({
                    "member_id": f"{run}:{component}",
                    "run": run,
                    "component": int(component),
                    "material": member["material"],
                    "product": member["formula"],
                    "generation_family_id": mainline,
                    "generation_key_sha256": digest(generation_key(case)),
                    "full_preparation_route_id": route,
                    "display_path_id": display_paths.get(key),
                    "branch_dag_id": branch_id,
                    "branch_dag_status": branch_status,
                    "post_generation_variant_id": profile_id,
                    "post_generation_variant_resolution": profile["resolution"],
                    "post_generation_events": profile["post_generation_events"],
                    "post_generation_nonproduct_states": profile["post_generation_nonproduct_states"],
                    "first_generation_event": case.get("first_generation_event"),
                    "final_birth": case.get("final_birth"),
                    "source_partition": packed(case.get("source_partition")),
                    "local_issues": packed(case.get("local_issues", [])),
                    "unique_H_site": case.get("unique_H_site"),
                    "recipient_known": case.get("recipient_known"),
                    "hflow_available": case.get("hflow_available"),
                    "source_trace_verified": case.get("source_trace_verified"),
                })
    return records, center_meta


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    member_ids = {row["member_id"] for row in records}
    generation = Counter(row["generation_family_id"] for row in records)
    prep = Counter(row["full_preparation_route_id"] for row in records)
    display = Counter(row["display_path_id"] for row in records)
    branch = Counter(row["branch_dag_id"] for row in records if row["branch_dag_id"])
    profiles = Counter(row["post_generation_variant_id"] for row in records)
    prep_to_generation: dict[str, set[str]] = defaultdict(set)
    display_to_generation: dict[str, set[str]] = defaultdict(set)
    for row in records:
        prep_to_generation[row["full_preparation_route_id"]].add(row["generation_family_id"])
        display_to_generation[row["display_path_id"]].add(row["generation_family_id"])
    return {
        "schema": SCHEMA,
        "final_members": len(records),
        "unique_member_ids": len(member_ids),
        "generation_families": len(generation),
        "full_preparation_routes": len(prep),
        "display_path_groups": len(display),
        "branch_dag_families_computed": len(branch),
        "branch_dag_members_uncomputed": sum(
            row["branch_dag_status"] == "not_computed_two_anchor_dependency_dag"
            for row in records
        ),
        "post_generation_profiles_count_only": len(profiles),
        "generation_family_member_distribution": dict(Counter(generation.values())),
        "nestedness": {
            "member_to_generation": all(bool(row["generation_family_id"]) for row in records),
            "prep_route_to_generation": all(len(values) == 1 for values in prep_to_generation.values()),
            "display_path_to_generation": all(len(values) == 1 for values in display_to_generation.values()),
            "prep_routes_split_across_generation_families": sum(
                len(values) > 1 for values in prep_to_generation.values()
            ),
            "display_paths_mixing_generation_families": sum(
                len(values) > 1 for values in display_to_generation.values()
            ),
        },
        "axis_interpretation": {
            "generation_family": "member projection to the first isolated target generation prefix",
            "full_preparation_route": "orthogonal exact preparation-route evidence; not nested with generation family",
            "display_path": "orthogonal reader projection; not nested with generation family",
            "post_generation_profile": "count-only suffix profile; not a chemical suffix equivalence",
            "branch_dag": "single-anchor inheritance only; N2 two-anchor DAG intentionally uncomputed",
        },
    }


def write_outputs(output_root: Path, manifest_path: Path, input_manifest: dict[str, Any],
                  records: list[dict[str, Any]], center_meta: dict[str, Any],
                  summary: dict[str, Any]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    members_path = output_root / "members.csv"
    with members_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MEMBER_FIELDS)
        writer.writeheader()
        writer.writerows(records)

    families: dict[str, dict[str, Any]] = {}
    profiles: dict[str, dict[str, Any]] = {}
    for row in records:
        family = families.setdefault(row["generation_family_id"], {
            "generation_family_id": row["generation_family_id"],
            "generation_key_sha256": row["generation_key_sha256"],
            "material": row["material"], "product": row["product"], "members": [],
        })
        family["members"].append(row["member_id"])
        profile = profiles.setdefault(row["post_generation_variant_id"], {
            "post_generation_variant_id": row["post_generation_variant_id"],
            "resolution": row["post_generation_variant_resolution"],
            "members": [],
            "post_generation_events": row["post_generation_events"],
            "post_generation_nonproduct_states": row["post_generation_nonproduct_states"],
        })
        profile["members"].append(row["member_id"])

    family_path = output_root / "generation_families.jsonl"
    with family_path.open("w", encoding="utf-8") as stream:
        for key in sorted(families):
            item = families[key]
            item["member_count"] = len(item["members"])
            stream.write(packed(item) + "\n")

    profile_path = output_root / "post_generation_profiles.jsonl"
    with profile_path.open("w", encoding="utf-8") as stream:
        for key in sorted(profiles):
            item = profiles[key]
            item["member_count"] = len(item["members"])
            stream.write(packed(item) + "\n")

    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output_files = {}
    for path in [members_path, family_path, profile_path, summary_path]:
        output_files[str(path.relative_to(output_root))] = {
            "bytes": path.stat().st_size, "sha256": file_sha256(path)
        }
    output_manifest = {
        "schema": SCHEMA,
        "input_manifest": str(manifest_path),
        "input_manifest_sha256": file_sha256(manifest_path),
        "input_spec": input_manifest,
        "center_databases": center_meta,
        "resolution_levels": [
            {"id": "R0", "name": "member", "status": "complete"},
            {"id": "R1", "name": "generation_prefix", "status": "complete"},
            {"id": "R2", "name": "anchor_operator_mainline", "status": "complete"},
            {"id": "R3", "name": "post_generation_profile", "status": "count_only"},
            {"id": "R4", "name": "dependency_branch_dag", "status": "partial"},
            {"id": "R5", "name": "paper_representative", "status": "not_computed"},
        ],
        "projection_contract": {
            "generation_key": "material/product + projected states + ordered anchor operators; full DAG remains referenced",
            "post_generation": "events after first_generation_event are retained as a count-only profile and excluded from generation_family_id",
            "branch_dag": "single-anchor classes inherit generation mainline; N2 two-anchor dependency DAG is intentionally left uncomputed",
            "identity": "atom IDs, seed, component and source partition are evidence fields, never generation-family keys",
            "mechanistic_boundary": "observed connectivity projections, not elementary mechanisms, electron states or barriers",
        },
        "summary": summary,
        "outputs": output_files,
    }
    (output_root / "resolution_manifest.json").write_text(
        json.dumps(output_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def build(manifest_path: Path, output_root: Path) -> None:
    repo_root, manifest = load_input_manifest(manifest_path)
    members = load_members(resolve_path(repo_root, manifest["members"]))
    display_paths = load_display_paths(resolve_path(repo_root, manifest["display_paths"]))
    records, center_meta = collect_cases(repo_root, manifest, members, display_paths)
    require(len(records) == int(manifest["expected_final_members"]),
            f"expected {manifest['expected_final_members']} members, got {len(records)}")
    require(set(display_paths) == set(members),
            "display path membership does not cover the same member set as members.csv")
    write_outputs(output_root, manifest_path, manifest, records, center_meta, summarize(records))


def validate(output_root: Path) -> None:
    manifest = load_json(output_root / "resolution_manifest.json")
    require(manifest.get("schema") == SCHEMA, "unexpected resolution manifest schema")
    summary = manifest["summary"]
    with (output_root / "members.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == summary["final_members"], "member count changed")
    require(len({row["member_id"] for row in rows}) == len(rows), "duplicate member IDs")
    require(all(row["generation_family_id"] for row in rows), "member without generation family")
    require(summary["nestedness"]["member_to_generation"], "member projection failed")
    for relative, info in manifest["outputs"].items():
        path = output_root / relative
        require(path.is_file(), f"missing output: {relative}")
        require(path.stat().st_size == info["bytes"], f"size changed: {relative}")
        require(file_sha256(path) == info["sha256"], f"hash changed: {relative}")
    print(json.dumps({"state": "complete", "passed": True, "final_members": len(rows),
                      "generation_families": summary["generation_families"],
                      "display_path_groups": summary["display_path_groups"],
                      "full_preparation_routes": summary["full_preparation_routes"],
                      "branch_dag_members_uncomputed": summary["branch_dag_members_uncomputed"]},
                     ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--input-manifest", required=True, type=Path)
    build_parser.add_argument("--output-root", required=True, type=Path)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.input_manifest, args.output_root)
    else:
        validate(args.output_root)


if __name__ == "__main__":
    main()