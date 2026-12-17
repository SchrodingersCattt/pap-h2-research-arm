#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle

MATERIALS=('DAP-2','PAP-2','PAP-H2')
BRANCHES={'DAP-2':['N-H loss','C-H loss','C-N opening','C-C opening','Other operations'],'PAP-2':['N-H loss','C-H loss','C-N opening','C-C opening','Other operations'],'PAP-H2':['N-H loss','C2-alpha C-H loss','C3-alpha C-H loss','C3-beta C-H loss','C2 C-N opening','C3 C-N opening','C2 C-C opening','C3 C-C opening','Other operations']}
BC={'N-H loss':'#0072B2','C-H loss':'#009E73','C2-alpha C-H loss':'#00A087','C3-alpha C-H loss':'#E69F00','C3-beta C-H loss':'#CC79A7','C-N opening':'#D55E00','C2 C-N opening':'#E76F51','C3 C-N opening':'#A23B32','C-C opening':'#7B61A8','C2 C-C opening':'#8B6BB1','C3 C-C opening':'#5F4690','Other operations':'#8C8C8C','Perchlorate source':'#7A5195'}
NC={'parent':'#454545','organic':'#547AA5','nitrogen':'#3A923A','carbon_oxygen':'#EF8A17','water':'#2E77B5','small_acid':'#D1495B','chlorine':'#7A5195','residual':'#BDBDBD'}
KEY={'isocyanic acid / isocyanate':'#C43C39','carbon dioxide':'#E69F00','oxidane':'#2E77B5','hydrogen chloride':'#D1495B'}
def sha256(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def family(n):
 x=str(n).lower()
 if n=='below-threshold products':return 'residual'
 if n in {'oxidane','oxidanyl','oxidanium'}:return 'water'
 if n in {'hydrogen chloride','hypochlorous acid'}:return 'small_acid'
 if 'chlor' in x or 'perchlor' in x:return 'chlorine'
 if n in {'carbon dioxide','carbon monoxide','carbonic acid','carbonate','hydrogencarbonate'}:return 'carbon_oxygen'
 if n in {'molecular nitrogen','nitrogen monoxide','nitrogen dioxide','nitrate','nitrous acid','nitric acid','dinitrogen monoxide','azane','azanium','hydroxylamine'}:return 'nitrogen'
 return 'organic'
def ribbon(ax,x0,y0a,y0b,x1,y1a,y1b,c,a=.55):
 dx=x1-x0; v=[(x0,y0a),(x0+.38*dx,y0a),(x0+.62*dx,y1a),(x1,y1a),(x1,y1b),(x0+.62*dx,y1b),(x0+.38*dx,y0b),(x0,y0b),(x0,y0a)]
 ax.add_patch(PathPatch(MplPath(v,[1,4,4,4,2,4,4,4,79]),facecolor=c,edgecolor='none',alpha=a,zorder=1))
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--stages',required=True); ap.add_argument('--links',required=True); ap.add_argument('--output-dir',required=True); ap.add_argument('--material',choices=MATERIALS); args=ap.parse_args()
 out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True); st=pd.read_csv(args.stages); lk=pd.read_csv(args.links); mats=[args.material] if args.material else list(MATERIALS); outputs=[]; summary={}
 for mat in mats:
  # X is always one separate perchlorate lane; A retains the full canonical branch list.
  ss=st[(st.material==mat)&st.stage_rank.between(0,14)].copy(); ss.loc[ss.source.eq('X'),'main_branch']='Perchlorate source'
  branches=BRANCHES[mat]+['Perchlorate source']; ss=ss[ss.main_branch.isin(branches)]
  labels=ss.groupby('stage_rank').stage_label.first().sort_index(); ranks=list(labels.index); t=[]
  for r in ranks: t.append(0.0 if r==0 else (0.05 if r==1 else float(str(labels[r]).split()[0])))
  x=np.array([.03+.88*np.log10(1+z)/np.log10(101) for z in t]); bar=.0035
  n=len(branches); fig,axes=plt.subplots(n,1,figsize=(18,max(8,n*1.25)),sharex=True,squeeze=False); axes=axes[:,0]
  for ax,branch in zip(axes,branches):
   q=ss[ss.main_branch.eq(branch)].copy(); total=192.0 if branch!='Perchlorate source' else 576.0
   # Exact pooled node allocations from the atom-stage table.
   byseed=q.groupby(['seed','stage_rank','node']).source_weight.sum().reset_index(); nw=byseed.groupby(['stage_rank','node']).source_weight.mean()
   ext=[]; orders=[]
   for r in ranks:
    vals=nw.loc[r] if r in nw.index.get_level_values(0) else pd.Series(dtype=float); vals=vals[vals>1e-12]; order=list(vals.sort_values(ascending=False).index); orders.append(order); cur=.025; e={}
    for node in order:
     h=float(vals[node])/total*.93; e[node]=(cur,cur+h); cur+=h+.004
    ext.append(e)
   # Exact adjacent-stage pooled links, no min/max approximation.
   ll=lk[(lk.material==mat)&(lk.source.eq('A' if branch!='Perchlorate source' else 'X'))&(lk.main_branch.eq(branch))].copy()
   sc=[{z:v[0] for z,v in e.items()} for e in ext]; tc=[{z:v[0] for z,v in e.items()} for e in ext]
   for i,(r0,r1) in enumerate(zip(ranks,ranks[1:])):
    z=ll[(ll.from_rank==r0)&(ll.to_rank==r1)]
    for row in z.itertuples():
     if row.source_node not in sc[i] or row.target_node not in tc[i+1]: continue
     h=float(row.mean_weight)/total*.93
     if h<=1e-8: continue
     y0=sc[i][row.source_node]; y1=tc[i+1][row.target_node]; c=KEY.get(row.target_node,BC.get(branch,NC.get(family(row.target_node),'#888')))
     ribbon(ax,x[i]+bar/2,y0,y0+h,x[i+1]-bar/2,y1,y1+h,c,.50 if branch!='Perchlorate source' else .30); sc[i][row.source_node]+=h; tc[i+1][row.target_node]+=h
   for i,e in enumerate(ext):
    for node,(lo,hi) in e.items():
     c=KEY.get(node,BC.get(node,NC.get(family(node),'#888'))); ax.add_patch(Rectangle((x[i]-bar/2,lo),bar,hi-lo,facecolor=c,edgecolor='white',lw=.25,zorder=3))
   ax.text(x[0]-.008,.50,branch,ha='right',va='center',fontsize=6.7,weight='bold',color=BC.get(branch,'#444'))
   # All final products are labelled; source lane is explicit in the branch name.
   vals=nw.loc[ranks[-1]] if ranks[-1] in nw.index.get_level_values(0) else pd.Series(dtype=float)
   for node,(lo,hi) in ext[-1].items():
    frac=float(vals.get(node,0))/total; yy=(lo+hi)/2; ax.plot([x[-1]+bar/2,x[-1]+.008,x[-1]+.014],[yy,yy,yy],color='#777',lw=.25,clip_on=False); ax.text(x[-1]+.016,yy,f'{node} {frac:.1%}',ha='left',va='center',fontsize=4.8)
   # Highlight mechanistically useful intermediates wherever they occur.
   for node,c in KEY.items():
    for i,e in enumerate(ext):
     if node in e and e[node][1]-e[node][0]>.025:
      lo,hi=e[node]; ax.add_patch(Rectangle((x[i]-bar*.9,lo),bar*1.8,hi-lo,fill=False,edgecolor=c,lw=.8,zorder=4)); ax.text(x[i]+.008,(lo+hi)/2,node,fontsize=4.4,color=c,bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=.1)); break
   ax.set_ylim(0,1); ax.set_yticks([]); ax.spines[['top','right','left','bottom']].set_visible(False)
  axes[-1].set_xlim(-.11,1.32); axes[-1].set_xticks(x,['0','branch','0.1','1','5','10','20','30','40','50','60','70','80','90','100']); axes[-1].tick_params(axis='x',labelsize=6); axes[-1].set_xlabel('time (ps)',fontsize=7)
  fig.suptitle(f'{mat}: complete init-decomposition branch → intermediate → final-product evolution (1666 K)',x=.05,ha='left',fontsize=12,weight='bold'); fig.text(.05,.012,'Each horizontal lane is one complete A-site init-decomposition branch or the complete ClO₄ source lane. Ribbon width is exact pooled source-site allocation from adjacent named-link stages; all final nodes are labelled.',fontsize=6.8); fig.subplots_adjust(left=.14,right=.80,top=.95,bottom=.055,hspace=.10)
  for extn in ('pdf','svg','png'):
   p=out/f'branch_resolved_{mat}.{extn}'; fig.savefig(p,dpi=600 if extn=='png' else None); outputs.append({'path':p.name,'bytes':p.stat().st_size,'sha256':sha256(p)})
  plt.close(fig); summary[mat]={'branches':branches,'stage_count':len(ranks),'terminal_nodes':{b:int(ss[(ss.main_branch==b)&(ss.stage_rank==ranks[-1])].node.nunique()) for b in branches}}
 (out/'branch_resolved_manifest.json').write_text(json.dumps({'schema':'pap-h2.branch-resolved-sankey/v2','status':'exploratory_candidate','temperature_K':1666,'materials':mats,'inputs':['named_atom_stages.csv','named_links.csv'],'complete_A_init_branches':True,'complete_perchlorate_products':True,'outputs':outputs,'summary':summary,'claim_limit':'conserved source-atom lineage snapshots; not event flux, elementary barriers or molecule yields'},indent=2)+'\n'); print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
