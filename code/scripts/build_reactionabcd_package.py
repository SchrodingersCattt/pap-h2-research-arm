#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,hashlib,json,re,gzip,shutil
from collections import Counter,defaultdict
from pathlib import Path

SCHEMA="traj2report-reactionabcd-package-v1"

def digest(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()

def parse_side(text):
 return [x for x in text.split("+") if x]

def atom_counts(graph):
 # reactionabcd graph strings use bracketed atom symbols
 c=Counter(re.findall(r"\[([A-Z][a-z]?)",graph))
 return c

def formula(graph):
 c=atom_counts(graph)
 return "".join(k+(str(v) if v!=1 else "") for k,v in sorted(c.items()))

def family(graph):
 f=formula(graph)
 if f=="H2O" or f in {"HO","H3O"}: return "H2O/OH"
 if f=="CO2" or (c:=atom_counts(graph)).get("C") and c.get("O") and not c.get("N"): return "COx"
 if f=="N2" or (c:=atom_counts(graph)).get("N",0)>=2 and c.get("C",0)==0: return "NOx/N2"
 if f=="HCl" or "Cl" in atom_counts(graph) and atom_counts(graph).get("H",0): return "HCl"
 if "Cl" in atom_counts(graph) and "O" in atom_counts(graph): return "ClOx"
 if "C" in atom_counts(graph) and "N" in atom_counts(graph): return "A-derived"
 return "other"

def normalize(r):
 a,b=r.split("->",1)
 return " + ".join(sorted(parse_side(a)))+" -> "+" + ".join(sorted(parse_side(b)))

def main():
 p=argparse.ArgumentParser(); p.add_argument("--manifest",required=True,type=Path); p.add_argument("--exact-parent",required=True,type=Path); p.add_argument("--output-root",required=True,type=Path); a=p.parse_args()
 m=json.loads(a.manifest.read_text()); root=a.manifest.resolve().parent.parent
 exact={}
 if a.exact_parent.exists():
  with a.exact_parent.open(encoding="utf-8",newline="") as f:
   for r in csv.DictReader(f):
    exact[normalize(r["reaction"].replace(" ",""))]=r.get("operation","")
 rows=[]; agg=defaultdict(lambda:{"occurrence":0,"trajectory_count":set(),"operation":"","product_family":""}); edges=defaultdict(int)
 for rec in m["records"]:
  if int(rec.get("temperature_K",0))!=1666 or rec.get("material") not in {"DAP-2","PAP-2","PAP-H2"}: continue
  path=Path(rec["source_sidecars"]["reactions"]["path"])
  with path.open(encoding="utf-8",errors="replace") as f:
   for line_no,line in enumerate(f,1):
    fields=line.split(maxsplit=1)
    if len(fields)!=2: continue
    occ=int(fields[0]); raw=fields[1].strip(); nr=normalize(raw)
    left,right=raw.split("->",1); lp=parse_side(left); rp=parse_side(right)
    pf=Counter(family(x) for x in rp); target=pf.most_common(1)[0][0] if pf else "other"
    sf=Counter(family(x) for x in lp); source=sf.most_common(1)[0][0] if sf else "other"
    op=exact.get(normalize(raw),"")
    row={"material":rec["material"],"temperature_K":1666,"seed":int(rec["seed"]),"line":line_no,"occurrence":occ,"reactionabcd":raw,"normalized_reaction":nr,"molecularity":len(lp),"reactant_family":source,"product_family":target,"operation":op}
    rows.append(row)
    key=(rec["material"],nr)
    agg[key]["occurrence"]+=occ; agg[key]["trajectory_count"].add(int(rec["seed"])); agg[key]["operation"]=op; agg[key]["product_family"]=target
    edges[(rec["material"],source,target)]+=occ
 a.output_root.mkdir(parents=True,exist_ok=True)
 with (a.output_root/"reactionabcd_ledger.csv").open("w",encoding="utf-8",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 ar=[]
 for (mat,nr),v in sorted(agg.items()):
  ar.append({"material":mat,"normalized_reaction":nr,"occurrence_total":v["occurrence"],"trajectory_count":len(v["trajectory_count"]),"operation":v["operation"],"product_family":v["product_family"]})
 with (a.output_root/"reactionabcd_reactions.csv").open("w",encoding="utf-8",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(ar[0])); w.writeheader(); w.writerows(ar)
 er=[{"material":k[0],"reactant_family":k[1],"product_family":k[2],"occurrence_total":v} for k,v in sorted(edges.items())]
 with (a.output_root/"downstream_product_edges.csv").open("w",encoding="utf-8",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(er[0])); w.writeheader(); w.writerows(er)
 summary={"schema":SCHEMA,"temperature_K":1666,"materials":["DAP-2","PAP-2","PAP-H2"],"reactionabcd_rows":len(rows),"normalized_reactions":len(ar),"downstream_edges":len(er),"claim_boundary":"raw reactionabcd occurrence ledger and downstream product-family edges; not conserved atom flow, elementary mechanisms, barriers, or molecule yields"}
 (a.output_root/"README.md").write_text("# reactionabcd and downstream product package\n\nRaw reactionabcd rows are retained with trajectory, occurrence, source line, operation lookup, reactant family and product family. The downstream edge table continues the network to H2O/OH, COx, HCl, N2/NOx and other products. A row is an observed ReacNet graph reaction, not an elementary arrow-pushing mechanism.\n\n"+json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
 # Compress the two complete ledgers for versioned delivery; the manifest points
 # to the compressed bytes, while the small edge/README files remain readable.
 for name in ["reactionabcd_ledger.csv","reactionabcd_reactions.csv"]:
  src=a.output_root/name; dst=a.output_root/(name+".gz")
  with src.open("rb") as inp, gzip.open(dst,"wb",compresslevel=9) as out:
   shutil.copyfileobj(inp,out)
  src.unlink()
 outputs={}
 for name in ["reactionabcd_ledger.csv.gz","reactionabcd_reactions.csv.gz","downstream_product_edges.csv","README.md"]:
  q=a.output_root/name; outputs[name]={"bytes":q.stat().st_size,"sha256":digest(q)}
 manifest={"schema":SCHEMA,"input_manifest":str(a.manifest),"run_manifest_sha256":digest(a.manifest),"exact_parent":str(a.exact_parent),"summary":summary,"outputs":outputs}
 (a.output_root/"reactionabcd_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
 print(json.dumps(summary,ensure_ascii=False))

if __name__=="__main__": main()