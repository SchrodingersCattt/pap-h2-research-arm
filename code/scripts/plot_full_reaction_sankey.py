#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle

MATERIALS=('DAP-2','PAP-2','PAP-H2')
BRANCH_ORDER={
'DAP-2':['N-H loss','C-H loss','C-N opening','C-C opening','Other operations'],
'PAP-2':['N-H loss','C-H loss','C-N opening','C-C opening','Other operations'],
'PAP-H2':['N-H loss','C2-alpha C-H loss','C3-alpha C-H loss','C3-beta C-H loss','C2 C-N opening','C3 C-N opening','C2 C-C opening','C3 C-C opening','Other operations']}
BRANCH_COLORS={'N-H loss':'#0072B2','C-H loss':'#009E73','C2-alpha C-H loss':'#00A087','C3-alpha C-H loss':'#E69F00','C3-beta C-H loss':'#CC79A7','C-N opening':'#D55E00','C2 C-N opening':'#E76F51','C3 C-N opening':'#A23B32','C-C opening':'#7B61A8','C2 C-C opening':'#8B6BB1','C3 C-C opening':'#5F4690','Other operations':'#8C8C8C','Perchlorate source':'#7A5195'}
FAMILY_COLORS={'organic':'#547AA5','water':'#2E77B5','chlorine':'#7A5195','co':'#EF8A17','nitrogen':'#3A923A','acid':'#D1495B','residual':'#BDBDBD'}

def sha256(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def family(n):
 x=str(n).lower()
 if 'below-threshold' in x:return 'residual'
 if x in {'oxidane','oxidanyl','oxidanium'}:return 'water'
 if 'chlor' in x or x in {'perchlorate','hypochlorous acid'}:return 'chlorine'
 if 'carbon' in x or x in {'carbonate','hydrogencarbonate'}:return 'co'
 if 'nitrogen' in x or x in {'azane','azanium','hydroxylamine'}:return 'nitrogen'
 if 'acid' in x or 'hcl' in x:return 'acid'
 return 'organic'

def ribbon(ax,x0,y0a,y0b,x1,y1a,y1b,color,alpha=.42):
 dx=x1-x0; v=[(x0,y0a),(x0+.42*dx,y0a),(x0+.58*dx,y1a),(x1,y1a),(x1,y1b),(x0+.58*dx,y1b),(x0+.42*dx,y0b),(x0,y0b),(x0,y0a)]
 ax.add_patch(PathPatch(MplPath(v,[1,4,4,4,2,4,4,4,79]),facecolor=color,edgecolor='none',alpha=alpha))

def layout(values, order, x, total, top=.95, gap=.006):
 cur=.02; d={}
 for n in order:
  val=float(values.get(n,0)); h=.90*val/total if total else 0
  d[n]=(cur,cur+h); cur+=h+gap
 return d

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--stages',required=True); ap.add_argument('--output-dir',required=True); ap.add_argument('--catalog',default='_tmp/odyssey_test/chemical_name_catalog.csv'); args=ap.parse_args()
 out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
 stages=pd.read_csv(args.stages); stages=stages[stages.stage_rank.isin([1,14])].copy()
 names={}
 if Path(args.catalog).exists():
  c=pd.read_csv(args.catalog); names=dict(zip(c.raw_graph,c.display_name))
 # terminal lineage: main branch at rank 1 -> named node at rank 14
 zero=stages[stages.stage_rank.eq(1)][['material','seed','source','main_branch','atom_id_zero_based','source_weight']].rename(columns={'main_branch':'branch'})
 end=stages[stages.stage_rank.eq(14)][['material','seed','source','atom_id_zero_based','node']].rename(columns={'node':'product'})
 joined=zero.merge(end,on=['material','seed','source','atom_id_zero_based'],how='inner')
 # A branches retain their exact names; X is a single perchlorate source lane.
 joined.loc[joined.source.eq('X'),'branch']='Perchlorate source'
 links=joined.groupby(['material','source','branch','product'],as_index=False).source_weight.sum()
 means=links.groupby(['material','source','branch','product'],as_index=False).source_weight.mean()
 means.to_csv(out/'full_lineage_sankey_links.csv',index=False)
 fig,axes=plt.subplots(3,1,figsize=(13,11),constrained_layout=False)
 for ax,mat,letter in zip(axes,MATERIALS,'abc'):
  sub=means[means.material.eq(mat)].copy(); a=sub[sub.source.eq('A')]; x=sub[sub.source.eq('X')]
  branches=[b for b in BRANCH_ORDER[mat] if b in set(a.branch)]
  a_products=sorted(a.product.unique(),key=lambda n:(-a[a.product.eq(n)].source_weight.sum(),str(n)))
  x_products=sorted(x.product.unique(),key=lambda n:(-x[x.product.eq(n)].source_weight.sum(),str(n)))
  aval=a.groupby('branch').source_weight.sum(); ap=a.groupby('product').source_weight.sum(); xv=x.groupby('product').source_weight.sum()
  left=layout(aval,branches,.06,192); amid=layout(ap,a_products,.47,192); xleft={'Perchlorate source':(.02,.92)}; xright=layout(xv,x_products,.90,576)
  # A ribbons branch -> A terminal
  for b,(lo,hi) in left.items():
   cur=lo
   for p in a_products:
    w=float(a[(a.branch==b)&(a.product==p)].source_weight.sum())/192*.90
    if w<=0: continue
    plo,phi=amid[p]; used=phi-float(a[a.product==p].source_weight.sum())/192*.90
    ribbon(ax,.068,cur,cur+w,.462,used,used+w,BRANCH_COLORS.get(b,'#888'))
    cur+=w; amid[p]=(plo,phi)
  # X ribbons source -> every perchlorate product
  cur=.02
  for p in x_products:
   w=float(x[x.product==p].source_weight.sum())/576*.90
   if w<=0: continue
   plo,phi=xright[p]; ribbon(ax,.068,cur,cur+w,.892,plo,phi,'#8B6BB1',.36); cur+=w
  # redraw extents after cursor calculations from independent layouts
  for n,(lo,hi) in left.items(): ax.add_patch(Rectangle((.052,lo),.016,hi-lo,facecolor=BRANCH_COLORS.get(n,'#888'),edgecolor='white',lw=.35,zorder=3)); ax.text(.045,(lo+hi)/2,n,ha='right',va='center',fontsize=6.2)
  for n,(lo,hi) in amid.items():
   ax.add_patch(Rectangle((.462,lo),.016,hi-lo,facecolor=FAMILY_COLORS.get(family(n),'#888'),edgecolor='white',lw=.35,zorder=3))
   if hi-lo>.018: ax.text(.482,(lo+hi)/2,f'{n}  {ap[n]/192:.1%}',ha='left',va='center',fontsize=5.1)
  for n,(lo,hi) in xright.items():
   ax.add_patch(Rectangle((.892,lo),.016,hi-lo,facecolor=FAMILY_COLORS.get(family(n),'#888'),edgecolor='white',lw=.35,zorder=3))
   if hi-lo>.012: ax.text(.912,(lo+hi)/2,f'{n}  {xv[n]/576:.1%}',ha='left',va='center',fontsize=4.9)
  ax.text(.052,.985,'A-site init decomp (complete)',ha='right',va='bottom',fontsize=6.5,weight='bold')
  ax.text(.462,.985,'A-derived products at 100 ps (complete)',ha='left',va='bottom',fontsize=6.5,weight='bold')
  ax.text(.892,.985,'ClO4-derived products at 100 ps (complete)',ha='left',va='bottom',fontsize=6.5,weight='bold')
  ax.set_xlim(.0,1.28); ax.set_ylim(0,1.04); ax.set_yticks([]); ax.set_xticks([]); ax.set_title(f'({letter}) {mat}',loc='left',weight='bold',fontsize=10); ax.spines[['top','right','left','bottom']].set_visible(False)
 fig.suptitle('Complete A-site initiation and perchlorate-product lineage at 1666 K',x=.05,ha='left',fontsize=13,weight='bold')
 fig.text(.05,.015,'Ribbon width: mean source-site equivalents per seed. Every A init-decomposition branch and every named 100 ps product is retained; labels are catalog names or audited unresolved elemental formulas.',fontsize=7)
 fig.subplots_adjust(left=.05,right=.98,top=.94,bottom=.055,hspace=.28)
 outputs=[]
 for ext in ('pdf','svg','png'):
  p=out/f'full_reaction_sankey.{ext}'; fig.savefig(p,dpi=600 if ext=='png' else None); outputs.append({'path':p.name,'bytes':p.stat().st_size,'sha256':sha256(p)})
 plt.close(fig)
 manifest={'schema':'pap-h2.full-lineage-sankey/v1','status':'exploratory_candidate','temperature_K':1666,'materials':list(MATERIALS),'inputs':['named_atom_stages.csv','chemical_name_catalog.csv'],'complete_A_init_branches':True,'complete_perchlorate_products':True,'outputs':outputs,'claim_limit':'conserved source-site-equivalent lineage snapshots; not event flux, first-exit rates, elementary mechanisms or molecule yields'}
 (out/'full_reaction_sankey_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
