#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, re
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
NC={'organic':'#547AA5','nitrogen':'#3A923A','carbon_oxygen':'#EF8A17','water':'#2E77B5','small_acid':'#D1495B','chlorine':'#7A5195','residual':'#BDBDBD'}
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
def ribbon(ax,x0,y0a,y0b,x1,y1a,y1b,c,a=.60):
 dx=x1-x0; v=[(x0,y0a),(x0+.38*dx,y0a),(x0+.62*dx,y1a),(x1,y1a),(x1,y1b),(x0+.62*dx,y1b),(x0+.38*dx,y0b),(x0,y0b),(x0,y0a)]
 ax.add_patch(PathPatch(MplPath(v,[1,4,4,4,2,4,4,4,79]),facecolor=c,edgecolor='none',alpha=a,zorder=1))
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--stages',required=True); ap.add_argument('--links',required=True); ap.add_argument('--output-dir',required=True); args=ap.parse_args()
 out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True); st=pd.read_csv(args.stages); lk=pd.read_csv(args.links); outputs=[]; index={}
 for mat in MATERIALS:
  ss=st[st.material.eq(mat)].copy(); ss.loc[ss.source.eq('X'),'main_branch']='Perchlorate source'; labels=ss.groupby('stage_rank').stage_label.first().sort_index(); ranks=list(labels.index); times=[0.0 if r==0 else (0.05 if r==1 else float(str(labels[r]).split()[0])) for r in ranks]; x=np.array([.05,.12,.19]+[.27+.66*np.log10(1+t)/np.log10(101) for t in times[3:]]);
  for branch in BRANCHES[mat]+['Perchlorate source']:
   q=ss[ss.main_branch.eq(branch)].copy();
   if q.empty: continue
   total=192.0 if branch!='Perchlorate source' else 576.0; byseed=q.groupby(['seed','stage_rank','node']).source_weight.sum().reset_index(); nw=byseed.groupby(['stage_rank','node']).source_weight.mean(); ext=[]; orders=[]
   for r in ranks:
    vals=nw.loc[r] if r in nw.index.get_level_values(0) else pd.Series(dtype=float); vals=vals[vals>1e-12]; order=list(vals.sort_values(ascending=False).index); orders.append(order); cur=.05; e={}
    for node in order: h=float(vals[node])/total*.88; e[node]=(cur,cur+h); cur+=h+.006
    ext.append(e)
   ll=lk[(lk.material==mat)&(lk.source.eq('A' if branch!='Perchlorate source' else 'X'))&(lk.main_branch.eq(branch))]; sc=[{n:v[0] for n,v in e.items()} for e in ext]; tc=[{n:v[0] for n,v in e.items()} for e in ext]
   fig,ax=plt.subplots(figsize=(16,3.7));
   for i,(r0,r1) in enumerate(zip(ranks,ranks[1:])):
    z=ll[(ll.from_rank==r0)&(ll.to_rank==r1)]
    for row in z.itertuples():
     if row.source_node not in sc[i] or row.target_node not in tc[i+1]: continue
     h=float(row.mean_weight)/total*.88
     if h<=1e-8: continue
     y0=sc[i][row.source_node]; y1=tc[i+1][row.target_node]; c=KEY.get(row.target_node,BC.get(branch,NC.get(family(row.target_node),'#888'))); ribbon(ax,x[i]+.003,y0,y0+h,x[i+1]-.003,y1,y1+h,c,.58 if branch!='Perchlorate source' else .34); sc[i][row.source_node]+=h; tc[i+1][row.target_node]+=h
   for i,e in enumerate(ext):
    for node,(lo,hi) in e.items():
     c=KEY.get(node,BC.get(node,NC.get(family(node),'#888'))); ax.add_patch(Rectangle((x[i]-.004,lo),.008,hi-lo,facecolor=c,edgecolor='white',lw=.3,zorder=3))
   vals=nw.loc[ranks[-1]] if ranks[-1] in nw.index.get_level_values(0) else pd.Series(dtype=float)
   final_items=[(node,(lo+hi)/2,float(vals.get(node,0))/total) for node,(lo,hi) in ext[-1].items()]
   final_items.sort(key=lambda z:z[1]); gap=min(.055,.88/max(1,len(final_items)-1)); label_y={}
   for j,(node,yy,frac) in enumerate(final_items): label_y[node]=.08+j*gap
   for node,yy,frac in final_items:
    ly=label_y[node]; ax.plot([x[-1]+.004,x[-1]+.025,.92],[yy,yy,ly],color='#777',lw=.28,clip_on=False); ax.text(.935,ly,f'{node}  {frac:.1%}',ha='left',va='center',fontsize=6.0,clip_on=False)
   key_i=0
   for node,c in KEY.items():
    hits=[(i,e[node]) for i,e in enumerate(ext) if node in e]
    if hits:
     i,(lo,hi)=max(hits,key=lambda z:z[1][1]-z[1][0]); yy=(lo+hi)/2; ax.add_patch(Rectangle((x[i]-.007,lo),.014,max(hi-lo,.004),fill=False,edgecolor=c,lw=1.0,zorder=4)); ax.plot([x[i],x[i]+.01],[yy,1.03+key_i*.045],color=c,lw=.35,clip_on=False); ax.text(x[i]+.012,1.03+key_i*.045,node,fontsize=5.8,color=c,va='center',bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=.15),zorder=5); key_i+=1
   ax.set_xlim(0,1.35); ax.set_ylim(0,1.20); ax.set_yticks([]); ax.set_xticks(x,['0','branch','0.1','1','5','10','20','30','40','50','60','70','80','90','100']); ax.tick_params(axis='x',labelsize=7); ax.set_xlabel('time (ps)',fontsize=8); ax.set_title(f'{mat} — {branch} — exact source-lineage Sankey at 1666 K',loc='left',weight='bold',fontsize=10,pad=14); ax.text(.07,1.04,'all adjacent-stage links retained; final labels are complete for this lane',transform=ax.transAxes,fontsize=6.5)
   stem=re.sub(r'[^A-Za-z0-9]+','_',branch).strip('_'); files=[]
   for extn in ('pdf','svg','png'):
    p=out/f'{mat}_{stem}.{extn}'; fig.savefig(p,dpi=600 if extn=='png' else None,bbox_inches='tight'); outputs.append({'path':p.name,'bytes':p.stat().st_size,'sha256':sha256(p)}); files.append(p.name)
   plt.close(fig); index.setdefault(mat,{})[branch]={'files':files,'terminal_nodes':int(q[q.stage_rank.eq(ranks[-1])].node.nunique())}
 (out/'branch_resolved_index.json').write_text(json.dumps({'schema':'pap-h2.branch-resolved-sankey/v3','temperature_K':1666,'inputs':['named_atom_stages.csv','named_links.csv'],'outputs':outputs,'index':index,'claim_limit':'exact source-atom lineage snapshots, not event flux or elementary pathways'},indent=2)+'\n'); print(json.dumps(index,indent=2))
if __name__=='__main__':main()

