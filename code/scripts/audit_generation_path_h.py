#!/usr/bin/env python3
import argparse,csv,json,sqlite3
from collections import Counter
from pathlib import Path

def require(x,m):
    if not x: raise RuntimeError(m)

def build(root,out):
    runtime=root/"data/traj2report/runtime/chemical"
    rows=[]; totals=Counter(); path_totals=Counter()
    for gen_path in sorted(runtime.glob("*.generation.sqlite")):
        run=gen_path.name.removesuffix(".generation.sqlite")
        hpath=root/"runtime/chemical/hydrogen_flow"/f"{run}.hflow.sqlite"
        with sqlite3.connect(gen_path) as gen:
            meta=dict(gen.execute("select key,value from metadata"))
            source=sqlite3.connect(meta["source"])
            hflow=sqlite3.connect(hpath)
            cases=[]
            event_ids=[]
            for comp,evidence in gen.execute("select component,evidence from cases"):
                case=json.loads(evidence); limit=int(case["first_generation_trace_index"])
                ids=[int(x["event"]) for x in case["witness"][:limit+1]
                     if x.get("event") not in (None,0) and x.get("disposition")=="generation_step"]
                event_ids.extend(ids); cases.append((int(comp),case,ids))
            events={}
            comps=set()
            for start in range(0,len(set(event_ids)),800):
                ids=sorted(set(event_ids))[start:start+800]
                if not ids: continue
                q=",".join("?" for _ in ids)
                for eid,before,after in source.execute(
                    f"select id,before_ids,after_ids from events where id in ({q})",ids):
                    b=json.loads(before); a=json.loads(after); events[int(eid)]=(b,a); comps.update(b); comps.update(a)
            formulas={}
            for start in range(0,len(comps),800):
                ids=sorted(comps)[start:start+800]
                if not ids: continue
                q=",".join("?" for _ in ids)
                formulas.update(dict(source.execute(f"select id,formula from components where id in ({q})",ids)))
            hids={c for c in comps if formulas.get(c)=="H"}
            hrows={}
            for start in range(0,len(hids),800):
                ids=sorted(hids)[start:start+800]
                if not ids: continue
                q=",".join("?" for _ in ids)
                for comp,atom,provider,consumer,old_status,classification,proved,evidence in hflow.execute(
                    f"select component,atom,provider,consumer,old_status,classification,compound_flow_proved,evidence from hydrogen_flow where component in ({q})",ids):
                    hrows[int(comp)]=(classification,int(proved))
            for comp,case,ids in cases:
                counts=Counter(); unresolved=[]
                for eid in ids:
                    before,after=events[eid]
                    hs=[c for c in before+after if formulas.get(c)=="H"]
                    if not hs:
                        status="NONE"
                    else:
                        classes=[hrows.get(c,(None,0)) for c in hs]
                        if any(c[0]=="CENSORED" for c in classes):
                            status="CENSORED_H"
                        elif any(c[0] is None or c[1]!=1 for c in classes):
                            status="UNRESOLVED_ORPHAN_H"
                        else:
                            status="RESOLVED_SAME_H"
                            if any(c[0]=="MULTICENTER" for c in classes): status="RESOLVED_MULTICENTER_H"
                        if status.startswith("UNRESOLVED") or status.startswith("CENSORED"):
                            unresolved.append(eid)
                    counts[status]+=1; totals[status]+=1
                row={"member_id":f"{run}:{comp}","run":run,"component":comp,
                     "material":case["key"].get("material"),"product":case["formula"],
                     "generation_steps":len(ids),"h_status_counts":json.dumps(dict(counts),ensure_ascii=False),
                     "unresolved_or_censored_event_ids":json.dumps(unresolved)}
                rows.append(row)
            hflow.close(); source.close()
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8",newline="") as f:
        fields=list(rows[0]); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(json.dumps({"members":len(rows),"event_status_counts":dict(totals)},ensure_ascii=False))
def main():
    p=argparse.ArgumentParser(); p.add_argument("--root",type=Path,required=True); p.add_argument("--output",type=Path,required=True); a=p.parse_args(); build(a.root,a.output)
if __name__=="__main__": main()