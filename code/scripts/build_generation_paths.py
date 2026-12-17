#!/usr/bin/env python3
"""Export first-generation stepwise paths from sealed chemical generation cases."""
from __future__ import annotations
import argparse, csv, hashlib, json, sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCHEMA = "traj2report-generation-paths-v1"


def packed(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value: Any) -> str:
    return hashlib.sha256(packed(value).encode()).hexdigest()


def file_hash(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise RuntimeError(msg)


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def root_from_manifest(path: Path) -> Path:
    path=path.resolve()
    return path.parent.parent if path.parent.name=="manifests" else path.parent


def resolve(root: Path, value: str) -> Path:
    p=Path(value)
    return p if p.is_absolute() else root/p


def source_equations(db: sqlite3.Connection, ids: list[int]) -> dict[int,str]:
    out={}
    unique=sorted(set(ids))
    for start in range(0,len(unique),800):
        chunk=unique[start:start+800]
        marks=",".join("?" for _ in chunk)
        rows=db.execute(
            f"select id,before_ids,after_ids,equation from events where id in ({marks})",chunk
        ).fetchall()
        component_ids=set()
        decoded=[]
        for event_id,before_ids,after_ids,equation in rows:
            before=json.loads(before_ids); after=json.loads(after_ids)
            component_ids.update(before); component_ids.update(after)
            decoded.append((int(event_id),before,after,equation))
        formulas={}
        if component_ids:
            cm=sorted(component_ids)
            cmarks=",".join("?" for _ in cm)
            formulas=dict(db.execute(
                f"select id,formula from components where id in ({cmarks})",cm
            ).fetchall())
        for event_id,before,after,equation in decoded:
            if equation is None:
                left=" + ".join(sorted(formulas[c] for c in before))
                right=" + ".join(sorted(formulas[c] for c in after))
                equation=f"{left} -> {right}"
            out[event_id]=equation
    missing=set(unique)-set(out)
    require(not missing,f"missing source generation events: {sorted(missing)[:5]}")
    return out


def build(manifest_path: Path, output_root: Path) -> None:
    manifest=load_json(manifest_path)
    require(manifest["schema"]=="traj2report-generation-paths-input-v1","bad input schema")
    root=root_from_manifest(manifest_path)
    members_path=resolve(root,manifest["members"])
    members={}
    with members_path.open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            members[(row["run"],int(row["component"]))]=row
    runtime=resolve(root,manifest["generation_runtime_root"])
    paths=defaultdict(list)
    member_rows=[]
    for gen_path in sorted(runtime.glob(manifest.get("generation_glob","*.generation.sqlite"))):
        run=gen_path.name.removesuffix(".generation.sqlite")
        with sqlite3.connect(gen_path) as gen:
            meta=dict(gen.execute("select key,value from metadata"))
            require(meta.get("schema")=="chemical-center-generation-v4-heavy-rings",
                    f"{run}: wrong generation schema")
            cases=[]
            event_ids=[]
            for component,evidence in gen.execute("select component,evidence from cases"):
                case=json.loads(evidence)
                key=(run,int(component))
                require(key in members,f"missing member {key}")
                limit=int(case["first_generation_trace_index"])
                ids=[
                    int(item["event"]) for item in case.get("witness",[])[:limit+1]
                    if item.get("event") not in (None,0)
                    and item.get("disposition")=="generation_step"
                ]
                event_ids.extend(ids)
                cases.append((int(component),case,ids))
        source=sqlite3.connect(meta["source"])
        equations=source_equations(source,event_ids)
        for component,case,ids in cases:
            row=members[(run,component)]
            seq=tuple(equations[i] for i in ids)
            path_id="GP"+digest((row["material"],row["formula"],seq))[:20]
            member_id=f"{run}:{component}"
            paths[path_id].append({
                "member_id":member_id,"run":run,"component":component,
                "material":row["material"],"product":row["formula"],
                "generation_family_id":case["mainline"],
                "first_generation_event":case.get("first_generation_event"),
            })
            member_rows.append({
                "member_id":member_id,"run":run,"component":component,
                "material":row["material"],"product":row["formula"],
                "generation_path_id":path_id,
                "generation_family_id":case["mainline"],
                "first_generation_event":case.get("first_generation_event"),
                "step_count":len(seq),
            })
        source.close()
    require(len(member_rows)==int(manifest["expected_final_members"]),
            f"expected {manifest['expected_final_members']} members, got {len(member_rows)}")
    output_root.mkdir(parents=True,exist_ok=True)
    member_rows.sort(key=lambda r:r["member_id"])
    with (output_root/"members.csv").open("w",encoding="utf-8",newline="") as f:
        fields=list(member_rows[0])
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(member_rows)

    records=[]
    # Reconstruct sequence from member path by reading a deterministic member
    # from the source path index kept during the first pass.
    path_sequences={}
    for run in sorted(runtime.glob(manifest.get("generation_glob","*.generation.sqlite"))):
        run_id=run.name.removesuffix(".generation.sqlite")
        with sqlite3.connect(run) as gen:
            meta=dict(gen.execute("select key,value from metadata"))
            cases=[]
            ids=[]
            for component,evidence in gen.execute("select component,evidence from cases"):
                case=json.loads(evidence); limit=int(case["first_generation_trace_index"])
                ev=[
                    int(item["event"]) for item in case.get("witness",[])[:limit+1]
                    if item.get("event") not in (None,0)
                    and item.get("disposition")=="generation_step"
                ]
                ids.extend(ev); cases.append((component,case,ev))
        source=sqlite3.connect(meta["source"]); eqs=source_equations(source,ids)
        for component,case,ev in cases:
            row=members[(run_id,int(component))]
            seq=tuple(eqs[i] for i in ev)
            pid="GP"+digest((row["material"],row["formula"],seq))[:20]
            path_sequences[pid]=seq
        source.close()
    for pid,rows in sorted(paths.items()):
        seq=path_sequences[pid]
        records.append({
            "generation_path_id":pid,
            "material":rows[0]["material"],"product":rows[0]["product"],
            "member_count":len(rows),"step_count":len(seq),
            "representative_member":rows[0]["member_id"],
            "equations":json.dumps(list(seq),ensure_ascii=False),
        })
    with (output_root/"paths.csv").open("w",encoding="utf-8",newline="") as f:
        fields=list(records[0]); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(records)
    by=defaultdict(list)
    for r in records: by[(r["material"],r["product"])].append(r["step_count"])
    summary={"schema":SCHEMA,"members":len(member_rows),"paths":len(records),
             "by_material_product":{}}
    for k,a in sorted(by.items()):
        a=sorted(a); n=len(a)
        summary["by_material_product"][f"{k[0]}:{k[1]}"]={
            "paths":n,"steps_total":sum(a),"min":min(a),"median":a[n//2],
            "max":max(a),"mean":sum(a)/n
        }
    (output_root/"summary.json").write_text(
        json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    report=["# First-generation stepwise paths","",
            "Each path stops at the first generation_step that produces the target product.",
            "Each row is the sealed source-event equation for that generation step.",
            "Preparation events, projected excursions, post-generation exchange and reformation are excluded from the path sequence.",
            "These are observed NET equations, not elementary mechanisms or barriers.","",
            "| Material | Product | Paths | Median steps | Max steps |",
            "|---|---|---:|---:|---:|"]
    for k,v in summary["by_material_product"].items():
        m,p=k.split(":",1)
        report.append(f"| {m} | {p} | {v['paths']} | {v['median']} | {v['max']} |")
    (output_root/"README.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    outputs={}
    for p in ["members.csv","paths.csv","summary.json","README.md"]:
        q=output_root/p; outputs[p]={"bytes":q.stat().st_size,"sha256":file_hash(q)}
    out={"schema":SCHEMA,"input_manifest":str(manifest_path),
         "input_manifest_sha256":file_hash(manifest_path),
         "scope":manifest["scope"],
         "definition":"generation_step source equations from first_generation_trace_index; target endpoint included",
         "excluded":"ligand_or_cofactor_preparation, projected_excursion_or_side_variation, post-generation events",
         "counts":summary,"outputs":outputs}
    (output_root/"path_manifest.json").write_text(
        json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def validate(output_root: Path) -> None:
    manifest=load_json(output_root/"path_manifest.json")
    require(manifest["schema"]==SCHEMA,"bad path manifest schema")
    with (output_root/"members.csv").open(encoding="utf-8",newline="") as f:
        members=list(csv.DictReader(f))
    with (output_root/"paths.csv").open(encoding="utf-8",newline="") as f:
        paths=list(csv.DictReader(f))
    require(len(members)==manifest["counts"]["members"],"member count mismatch")
    require(len(paths)==manifest["counts"]["paths"],"path count mismatch")
    require(len({r["member_id"] for r in members})==len(members),"duplicate members")
    for name,info in manifest["outputs"].items():
        p=output_root/name; require(p.is_file(),f"missing {name}")
        require(p.stat().st_size==info["bytes"],f"size changed {name}")
        require(file_hash(p)==info["sha256"],f"hash changed {name}")
    print(json.dumps({"state":"complete","passed":True,"members":len(members),"paths":len(paths)},ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    b=sub.add_parser("build"); b.add_argument("--input-manifest",required=True,type=Path); b.add_argument("--output-root",required=True,type=Path)
    v=sub.add_parser("validate"); v.add_argument("--output-root",required=True,type=Path)
    args=parser.parse_args()
    if args.command=="build": build(args.input_manifest,args.output_root)
    else: validate(args.output_root)


if __name__=="__main__": main()