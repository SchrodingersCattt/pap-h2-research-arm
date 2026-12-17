#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,hashlib,json,re
from collections import Counter,defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,Rectangle

COLORS={
 "A-derived":"#547AA5","ClOx":"#7A5195","COx":"#E69F00",
 "H2O/OH":"#2E77B2","HCl":"#D1495B","NOx/N2":"#3A923A",
 "other":"#999999","H2O":"#2E77B2","CO2":"#E69F00","N2":"#3A923A",
 "downstream":"#777777","unknown":"#BBBBBB"
}
CANONICAL={
 "H-:N":"N-H transfer / loss","H-:C":"C-H transfer / loss",
 "break:C-N_bridge":"C-N opening","break:C-N_equivalent":"C-N opening",
 "break:C-N_short_arc":"C-N opening","break:C-N_long_arc":"C-N opening",
 "H-:C_short_alpha":"C-H transfer / loss","H-:C_long_alpha":"C-H transfer / loss",
 "H-:C_long_beta":"C-H transfer / loss"
}

def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()

def atoms(graph):
 from collections import Counter
 return Counter(re.findall(r"\[([A-Z][a-z]?)",graph))

def product_label(rxn):
 if "->" not in rxn:return "other"
 rhs=rxn.split("->",1)[1]
 terms=[x.strip() for x in rhs.split("+") if x.strip()]
 for term in terms:
  a=atoms(term)
  if a=={"C":1,"O":2}: return "CO2"
  if a=={"H":2,"O":1}: return "H2O"
  if a=={"H":1,"Cl":1}: return "HCl"
  if a=={"N":2}: return "N2"
 return "other"

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--package",type=Path,required=True)
 ap.add_argument("--output-root",type=Path,required=True)
 args=ap.parse_args()
 pkg=args.package; out=args.output_root; out.mkdir(parents=True,exist_ok=True)
 counts=defaultdict(int)
 rows=0
 with (pkg/"reactionabcd_reactions.csv").open(encoding="utf-8",newline="") as f:
  for r in csv.DictReader(f):
   rows+=1
   mat=r["material"]; op=r["operation"] or "downstream"
   op_label=CANONICAL.get(op,op if op else "downstream")
   pf=r["product_family"]
   target=product_label(r["normalized_reaction"])
   occ=int(r["occurrence_total"])
   counts[(mat,"operation","A-site operation",op_label)]+=occ
   counts[(mat,"family",op_label,pf)]+=occ
   if target in {"CO2","H2O","HCl","N2"}:
    counts[(mat,"product",pf,target)]+=occ
 materials=["DAP-2","PAP-2","PAP-H2"]
 node_columns=["A-site operation","intermediate family","terminal product"]
 fig,axes=plt.subplots(3,1,figsize=(10.5,8.2),dpi=150)
 node_records=[]
 edge_records=[]
 for ax,mat in zip(axes,materials):
  ops=Counter(); fam=Counter(); prod=Counter()
  for (m,stage,source,target),n in counts.items():
   if m!=mat:continue
   if stage=="operation":ops[target]+=n
   elif stage=="family":fam[target]+=n
   elif stage=="product":prod[target]+=n
  # retain canonical operations and all terminal products observed
  op_nodes=[x for x,n in ops.most_common(10)]
  fam_nodes=[x for x,n in fam.most_common() if n>0]
  prod_nodes=[x for x,n in [("CO2",prod["CO2"]),("H2O",prod["H2O"]),("HCl",prod["HCl"]),("N2",prod["N2"])] if n>0]
  cols=[op_nodes,fam_nodes,prod_nodes]; xs=[.06,.50,.90]; ypos=[]
  for ci,nodes in enumerate(cols):
   denom=sum((ops if ci==0 else fam if ci==1 else prod).get(x,0) for x in nodes) or 1
   step=.86/max(len(nodes),1); d={}
   for i,node in enumerate(nodes):
    h=max(.025,step*.72); y=.06+i*step
    d[node]=(y,y+h); color=COLORS.get(node,COLORS.get("downstream","#999"))
    ax.add_patch(Rectangle((xs[ci]-.008,y),.016,h,facecolor=color,edgecolor="white",lw=.4,zorder=5))
    label=CANONICAL.get(node,node)
    ax.text(xs[ci]+(.015 if ci<2 else -.015),y+h/2,label,ha="left" if ci<2 else "right",va="center",fontsize=6.5,color="#222")
    node_records.append({"material":mat,"stage":node_columns[ci],"node":node,"occurrence":(ops if ci==0 else fam if ci==1 else prod).get(node,0)})
    d[node]=(y,y+h)
   ypos.append(d)
  # edges use counts dictionary and normalized widths
  for i in range(2):
   left,right=ypos[i],ypos[i+1]
   for a,(ya,yb) in left.items():
    for b,(yc,yd) in right.items():
     stage="family" if i==0 else "product"
     n=counts.get((mat,stage,a,b),0)
     if n<=0:continue
     edge_records.append({"material":mat,"stage":stage,"source":a,"target":b,"occurrence":n})
     width=max(.35,min(5.5,0.35+1.7*(n/max(1,max((v for k,v in counts.items() if k[0]==mat and k[1]==stage),default=1)))**.35))
     ax.add_patch(FancyArrowPatch((xs[i]+.012,(ya+yb)/2),(xs[i+1]-.012,(yc+yd)/2),arrowstyle="-|>",mutation_scale=5,linewidth=width,color=COLORS.get(b,"#999"),alpha=.35,connectionstyle="arc3,rad=0.03"))
  ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off"); ax.set_title(mat,loc="left",fontweight="bold",fontsize=10)
  if mat=="DAP-2":
   ax.text(.06,1.04,"observed A-site operation",ha="left",fontsize=7,color="#555")
   ax.text(.50,1.04,"downstream intermediate family",ha="center",fontsize=7,color="#555")
   ax.text(.90,1.04,"terminal products",ha="right",fontsize=7,color="#555")
 fig.suptitle("A-site initiation and downstream product network at 1666 K",x=.06,ha="left",fontweight="bold",fontsize=12)
 fig.text(.06,.015,"Links are occurrence-weighted reactionabcd aggregates; terminal nodes are CO₂, H₂O, HCl, and N₂ when present. Graph transitions are observed NET evidence, not elementary mechanisms.",fontsize=6.8)
 fig.subplots_adjust(left=.03,right=.97,top=.92,bottom=.06,hspace=.42)
 for ext in ["pdf","svg","png"]:
  fig.savefig(out/f"reaction_scheme_1666.{ext}",dpi=600 if ext=="png" else None,bbox_inches="tight")
 plt.close(fig)
 with (out/"reaction_scheme_nodes.csv").open("w",encoding="utf-8",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(node_records[0]));w.writeheader();w.writerows(node_records)
 with (out/"reaction_scheme_edges.csv").open("w",encoding="utf-8",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(edge_records[0]));w.writeheader();w.writerows(edge_records)
 manifest={"schema":"pap-h2.reaction-scheme-attached-style/v1","scope":{"temperature_K":1666,"materials":materials},"input_package":str(pkg),"reactionabcd_rows_scanned":rows,"claim_boundary":"operation to intermediate family to terminal product aggregate; raw reactionabcd list remains in the data package; not atom-conserved flow, elementary mechanism, or molecule yield","outputs":{}}
 for p in ["reaction_scheme_nodes.csv","reaction_scheme_edges.csv","reaction_scheme_1666.pdf","reaction_scheme_1666.svg","reaction_scheme_1666.png"]:
  q=out/p; manifest["outputs"][p]={"bytes":q.stat().st_size,"sha256":sha(q)}
 (out/"figure_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
 print(json.dumps(manifest,ensure_ascii=False,indent=2))
if __name__=="__main__":main()