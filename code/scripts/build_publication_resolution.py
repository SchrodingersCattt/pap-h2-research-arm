#!/usr/bin/env python3
"""Build the bounded publication-resolution tables from sealed generation cases."""
from __future__ import annotations
import argparse, csv, hashlib, json, sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

SCHEMA = "traj2report-publication-v1"


def packed(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value: Any) -> str:
    return hashlib.sha256(packed(value).encode()).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def root_from_manifest(path: Path) -> Path:
    path = path.resolve()
    return path.parent.parent if path.parent.name == "manifests" else path.parent


def resolve(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else root / p


def operation_signature(case: dict[str, Any]) -> tuple[Any, ...]:
    key = case["key"]
    ops = []
    for op in key.get("operators", []):
        changes = tuple(sorted(
            (x[0], x[1], bool(x[3]), bool(x[4]))
            for x in op.get("changes", [])
        ))
        hflows = tuple(sorted((x[0], x[1]) for x in op.get("hflows", [])))
        if changes or hflows:
            ops.append((changes, hflows))
    return (
        key.get("material"),
        case["formula"],
        tuple(ops),
        bool(key.get("nn_milestone")),
    )


def initiation_signature(case: dict[str, Any]) -> tuple[Any, ...]:
    full = operation_signature(case)
    return (full[0], full[1], full[2][0] if full[2] else None)


def load_members(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {(r["run"], int(r["component"])): r for r in rows}


def build(manifest_path: Path, output_root: Path) -> None:
    manifest = load_json(manifest_path)
    require(manifest["schema"] == "traj2report-publication-input-v1", "bad input schema")
    root = root_from_manifest(manifest_path)
    members = load_members(resolve(root, manifest["members"]))
    runtime = resolve(root, manifest["generation_runtime_root"])
    records = []
    for db_path in sorted(runtime.glob(manifest.get("generation_glob", "*.generation.sqlite"))):
        run = db_path.name.removesuffix(".generation.sqlite")
        with sqlite3.connect(db_path) as db:
            meta = dict(db.execute("select key,value from metadata"))
            require(meta.get("schema") == "chemical-center-generation-v4-heavy-rings",
                    f"{run}: wrong generation schema")
            for component, mainline, route, evidence in db.execute(
                "select component,mainline,preparation_route,evidence from cases order by component"
            ):
                key = (run, int(component))
                member = members.get(key)
                require(member is not None, f"missing member {key}")
                case = json.loads(evidence)
                op_sig = operation_signature(case)
                init_sig = initiation_signature(case)
                records.append({
                    "member_id": f"{run}:{component}",
                    "run": run,
                    "component": int(component),
                    "material": member["material"],
                    "product": member["formula"],
                    "publication_family_id": "PF" + digest(op_sig)[:20],
                    "initiation_class_id": "PI" + digest(init_sig)[:20],
                    "generation_family_id": mainline,
                    "full_preparation_route_id": route,
                    "post_generation_events": int(case.get("post_generation_events", 0)),
                    "post_generation_nonproduct_states": int(
                        case.get("post_generation_nonproduct_states", 0)
                    ),
                    "publication_signature": packed(op_sig),
                    "initiation_signature": packed(init_sig),
                })
    require(len(records) == int(manifest["expected_final_members"]),
            f"expected {manifest['expected_final_members']} members, got {len(records)}")
    records.sort(key=lambda r: r["member_id"])
    output_root.mkdir(parents=True, exist_ok=True)

    member_fields = list(records[0])
    with (output_root / "members.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=member_fields)
        writer.writeheader()
        writer.writerows(records)

    family_groups = defaultdict(list)
    init_groups = defaultdict(list)
    for r in records:
        family_groups[r["publication_family_id"]].append(r)
        init_groups[r["initiation_class_id"]].append(r)

    family_rows = []
    for fid, rows in sorted(family_groups.items()):
        family_rows.append({
            "publication_family_id": fid,
            "material": rows[0]["material"],
            "product": rows[0]["product"],
            "member_count": len(rows),
            "generation_family_count": len({r["generation_family_id"] for r in rows}),
            "preparation_route_count": len({r["full_preparation_route_id"] for r in rows}),
            "representative_member": rows[0]["member_id"],
            "publication_signature": rows[0]["publication_signature"],
        })
    with (output_root / "operation_families.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(family_rows[0]))
        writer.writeheader()
        writer.writerows(family_rows)

    denominators = defaultdict(int)
    for r in records:
        denominators[(r["material"], r["product"])] += 1
    init_rows = []
    for iid, rows in sorted(init_groups.items()):
        init_rows.append({
            "initiation_class_id": iid,
            "material": rows[0]["material"],
            "product": rows[0]["product"],
            "member_count": len(rows),
            "fraction_of_material_product": len(rows) / denominators[(rows[0]["material"], rows[0]["product"])],
            "operation_family_count": len({r["publication_family_id"] for r in rows}),
            "representative_member": rows[0]["member_id"],
            "initiation_signature": rows[0]["initiation_signature"],
        })
    with (output_root / "initiation_classes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(init_rows[0]))
        writer.writeheader()
        writer.writerows(init_rows)

    by_cell = defaultdict(lambda: {"members": 0, "families": set(), "initiations": set()})
    for r in records:
        cell = by_cell[(r["material"], r["product"])]
        cell["members"] += 1
        cell["families"].add(r["publication_family_id"])
        cell["initiations"].add(r["initiation_class_id"])
    report = [
        "# Publication-resolution reaction tables", "",
        "Scope: nine ft_iter7/reacnet-si01-10fs trajectories at 1666 K.",
        "The member universe is fixed to the 11,877 final members in the sealed chemical runtime.", "",
        "## Publication projection", "",
        "- Operation families preserve the ordered sequence of non-empty anchor bond-change categories and H-flow bond pairs.",
        "- Exact H donor/recipient motifs, remote carriers, atom IDs, preparation routes and post-generation events remain provenance or variants.",
        "- Initiation classes retain only the first non-empty anchor operation. They are descriptors of observed initiation, not elementary mechanisms.",
        "- Formula, SMILES and complete DAG evidence remain available through the member-level identifiers.", "",
        "| Material | Product | Members | Operation families | Initiation classes |",
        "|---|---|---:|---:|---:|",
    ]
    for (material, product), cell in sorted(by_cell.items()):
        report.append(
            f"| {material} | {product} | {cell['members']} | "
            f"{len(cell['families'])} | {len(cell['initiations'])} |"
        )
    report += [
        "",
        f"Total operation families: {len(family_rows):,}.",
        f"Total initiation classes: {len(init_rows):,}.",
        "",
        "## Claim boundary",
        "These tables are observed connectivity projections for publication summarization.",
        "They do not establish elementary mechanisms, electronic states, barriers, causal order, or complete chemical possibilities.",
        "Generation-after-exit exchange is not folded into the operation-family key.",
    ]
    (output_root / "publication_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    outputs = {}
    for p in [
        output_root / "members.csv",
        output_root / "operation_families.csv",
        output_root / "initiation_classes.csv",
        output_root / "publication_report.md",
    ]:
        outputs[p.name] = {"bytes": p.stat().st_size, "sha256": file_hash(p)}
    out_manifest = {
        "schema": SCHEMA,
        "input_manifest": str(manifest_path),
        "input_manifest_sha256": file_hash(manifest_path),
        "scope": manifest["scope"],
        "resolution": {
            "operation_family": "ordered non-empty anchor changes plus H-flow bond pairs; exact contexts omitted",
            "initiation_class": "first non-empty operation of the operation-family signature",
            "post_generation": "excluded from both keys and retained as member-level counts",
            "publication_boundary": "descriptor tables, not elementary-mechanism classification",
        },
        "counts": {
            "members": len(records),
            "operation_families": len(family_rows),
            "initiation_classes": len(init_rows),
        },
        "outputs": outputs,
    }
    (output_root / "publication_manifest.json").write_text(
        json.dumps(out_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def validate(output_root: Path) -> None:
    manifest = load_json(output_root / "publication_manifest.json")
    require(manifest["schema"] == SCHEMA, "bad publication manifest schema")
    with (output_root / "members.csv").open(encoding="utf-8", newline="") as f:
        members = list(csv.DictReader(f))
    require(len(members) == manifest["counts"]["members"], "member count mismatch")
    require(len({r["member_id"] for r in members}) == len(members), "duplicate members")
    require(len({r["publication_family_id"] for r in members}) == manifest["counts"]["operation_families"],
            "operation family count mismatch")
    require(len({r["initiation_class_id"] for r in members}) == manifest["counts"]["initiation_classes"],
            "initiation count mismatch")
    for name, info in manifest["outputs"].items():
        path = output_root / name
        require(path.is_file(), f"missing output {name}")
        require(path.stat().st_size == info["bytes"], f"size changed {name}")
        require(file_hash(path) == info["sha256"], f"hash changed {name}")
    print(json.dumps({"state": "complete", "passed": True, **manifest["counts"]}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--input-manifest", required=True, type=Path)
    b.add_argument("--output-root", required=True, type=Path)
    v = sub.add_parser("validate")
    v.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.input_manifest, args.output_root)
    else:
        validate(args.output_root)


if __name__ == "__main__":
    main()