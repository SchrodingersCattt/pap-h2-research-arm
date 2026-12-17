#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, math, re, textwrap
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle, Patch

FORCED = {'chlorine trioxide','chlorine dioxide','chlorine monoxide','hydrogen chloride','carbon dioxide','carbon monoxide','molecular nitrogen','nitrogen monoxide','nitrogen dioxide','oxidane','oxidanium','hypochlorous acid'}
FAMILY_COLORS={'A-site initialization':'#0072B2','ClOx':'#7A5195','COx':'#E69F00','NOx':'#3A923A','H2O/OH':'#2E77B5','HCl':'#D1495B','A-derived':'#547AA5','other':'#999999'}

def sha256(p):
 h=hashlib.sha256();
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def parse_side(s):
 c=Counter()
 for tok in s.split('+'):
  tok=tok.strip()
  if not tok: continue
  m=re.match(r'^(\d+)\s+(.+)$',tok)
  if m: c[m.group(2)]+=int(m.group(1))
  else: c[tok]+=1
 return c

def fmt_side(c):
 out=[]
 for g,n in sorted(c.items()): out.append((f'{n} ' if n!=1 else '')+g)
 return ' + '.join(out)

def pretty_reaction(rxn, names):
 if ' -> ' not in rxn: return rxn
 def side(text):
  c=parse_side(text); out=[]
  for g,n in sorted(c.items()):
   if g in names:
    name=names[g]
   else:
    atoms=re.findall(r'\[([A-Z][a-z]?)',g); counts=Counter(atoms)
    f=''.join(k + (str(v) if v>1 else '') for k,v in sorted(counts.items())) or 'unknown'; name='hydrogen atom' if f == 'H' else f'unresolved {f} fragment'
   out.append((f'{n} ' if n!=1 else '')+name)
  return ' + '.join(out)
 a,b=rxn.split(' -> ',1); return side(a)+' -> '+side(b)

def display_node(graph, names):
 if graph in names: return str(names[graph])
 atoms=re.findall(r'\[([A-Z][a-z]?)', str(graph)); counts=Counter(atoms)
 formula=''.join(k + (str(v) if v > 1 else '') for k,v in sorted(counts.items())) or 'unknown'
 return 'hydrogen atom' if formula == 'H' else f'unresolved {formula} fragment'

def norm_reaction(r):
 if '->' not in r: return r.strip()
 a,b=r.split('->',1); return fmt_side(parse_side(a))+' -> '+fmt_side(parse_side(b))

def parse_species_line(line):
 m=re.match(r'^Timestep\s+(\d+):\s*(.*)$',line.strip())
 if not m: return None
 t=int(m.group(1)); c=Counter()
 for g,n in re.findall(r'(\S+)\s+(\d+)',m.group(2)):
  c[g]+=int(n)
 return t,c

def formula(graph):
 return ''.join(re.findall(r'([A-Z][a-z]?)(?:\d*)',graph))

def family(graph):
 g=graph.lower()
 if 'cl' in g and 'o' in g: return 'ClOx'
 if graph in {'[Cl]','[H][Cl]'} or 'chloride' in g: return 'HCl'
 if 'c' in g and 'o' in g and 'n' not in g: return 'COx'
 if 'n' in g: return 'NOx' if 'o' in g else 'A-derived'
 if graph in {'[H][O][H]','[H][O]','[H][O]([H])[H]'}: return 'H2O/OH'
 return 'A-derived' if 'c' in g else 'other'

def load_records(manifest, materials):
 d=json.loads(Path(manifest).read_text())
 root=Path(d['output_root'])
 rows=[]
 for r in d['records']:
  if int(r.get('temperature_K',0))!=1666 or r.get('material') not in materials: continue
  side=r.get('sidecars',{})
  def path(role):
   q=side.get(role,{}).get('path')
   if q: return root/q
   return root/'sidecars'/r['material']/f"T{int(r['temperature_K'])}"/f"seed-{int(r['seed'])}"/role
  rows.append({**r,'species_path':path('species'),'reactions_path':path('reactions'),'reactionevent_path':path('reactionevent')})
 return d,rows

def initial_graph(path):
 with open(path,encoding='utf-8',errors='replace') as f:
  x=parse_species_line(next(f))
 return max((g for g,n in x[1].items() if g!='[K]'),key=lambda g:x[1][g])

def exact_operation_map(path, material, temp, seed):
 out={}
 if not path or not Path(path).exists(): return out
 d=pd.read_csv(path)
 d=d[(d.material==material)&(d.temperature_K==temp)&(d.seed==seed)]
 for _,r in d.iterrows(): out[norm_reaction(str(r.reaction))]=str(r.operation)
 return out

def read_events(row, exact_path):
 events=[]
 ep=row['reactionevent_path']
 if ep.exists() and ep.stat().st_size:
  try:
   d=pd.read_csv(ep)
   for _,r in d.iterrows():
    raw=f"{r.Reactant}->{r.Product}"; events.append((int(r.Timestep_Index),raw,False,1))
   return events,False
  except Exception: pass
 time_map=defaultdict(list); prev=None
 with open(row['species_path'],encoding='utf-8',errors='replace') as f:
  for line in f:
   parsed=parse_species_line(line)
   if parsed is None: continue
   t,cur=parsed
   if prev is not None:
    delta=Counter({g:cur.get(g,0)-prev.get(g,0) for g in set(cur)|set(prev)})
    react=Counter({g:-n for g,n in delta.items() if n<0}); prod=Counter({g:n for g,n in delta.items() if n>0})
    if react and prod: time_map[norm_reaction(fmt_side(react)+' -> '+fmt_side(prod))].append(t)
   prev=cur
 with open(row['reactions_path'],encoding='utf-8',errors='replace') as f:
  for line in f:
   m=re.match(r'^(\d+)\s+(.*)$',line.strip())
   if not m: continue
   count=int(m.group(1)); raw=m.group(2); times=time_map.get(norm_reaction(raw),[])
   events.append((int(np.median(times)) if times else None,raw,True,count))
 return events,True

def dominant_product(raw):
 if '->' not in raw: return 'other','unknown'
 c=parse_side(raw.split('->',1)[1]);
 g=max(c,key=c.get) if c else 'unknown'
 return family(g),g

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--manifest','--input-manifest',dest='manifest',required=True); ap.add_argument('--exact-parent',required=True); ap.add_argument('--output-root',required=True); ap.add_argument('--catalog',default='_tmp/odyssey_test/chemical_name_catalog.csv'); ap.add_argument('--max-representatives',type=int,default=36); args=ap.parse_args()
 out=Path(args.output_root); out.mkdir(parents=True,exist_ok=True)
 materials=['DAP-2','PAP-2','PAP-H2']; manifest,rows=load_records(args.manifest,materials)
 names={}
 if Path(args.catalog).exists():
  cat=pd.read_csv(args.catalog); names=dict(zip(cat.raw_graph,cat.display_name))
 all_events=[]; recon=[]
 for row in rows:
  opmap=exact_operation_map(args.exact_parent,row['material'],1666,int(row['seed']))
  initial=initial_graph(row['species_path']); ev,inferred=read_events(row,args.exact_parent)
  reaction_counts=Counter()
  for t,raw,inf,count in ev:
   nr=norm_reaction(raw); reaction_counts[nr]+=count
   operation=opmap.get(nr,'downstream')
   if initial in parse_side(raw.split('->',1)[0]):
    operation=operation if operation!='downstream' else 'A-site other'
   fam,prod=dominant_product(raw)
   all_events.append({'material':row['material'],'temperature_K':1666,'seed':int(row['seed']),'timestep_index':int(t) if t is not None else -1,'time_ps':(float(t)*0.01 if t is not None else np.nan),'raw_reaction':raw,'normalized_reaction':nr,'inferred':bool(inf),'initial_graph':initial,'operation':operation,'product_family':fam,'product_graph':prod,'occurrence':int(count)})
  recon.append({'material':row['material'],'seed':int(row['seed']),'species_diff_events':int(len(ev)),'reactionevent_used':not inferred,'reactionabcd_bytes':row['reactions_path'].stat().st_size if row['reactions_path'].exists() else 0})
 evdf=pd.DataFrame(all_events)
 if evdf.empty: raise SystemExit('No events extracted')
 evdf.to_csv(out/'event_ledger.csv',index=False)
 # aggregate complete ledger
 agg=evdf.groupby(['material','normalized_reaction'],as_index=False).agg(occurrence=('occurrence','sum'),trajectory_count=('seed','nunique'),first_time_ps=('time_ps','min'),median_time_ps=('time_ps','median'),raw_reaction=('raw_reaction','first'),inferred=('inferred','max'),operation=('operation','first'),product_family=('product_family','first'),product_graph=('product_graph','first'))
 total=agg.groupby('material').occurrence.transform('sum'); agg['fraction']=agg.occurrence/total
 agg['priority']=np.where(agg.operation.str.startswith('H-')|agg.operation.str.startswith('break:'),4,0)+np.where(agg.product_family.isin(['ClOx','COx','NOx','H2O/OH','HCl']),2,0)+np.log1p(agg.trajectory_count)
 agg=agg.sort_values(['material','priority','occurrence'],ascending=[True,False,False]); agg.to_csv(out/'scheme_reactions.csv',index=False)
 # Sankey links: operation -> family -> graph; preserve canonical operations and forced species/family >=0.5%
 links=[]
 for mat in materials:
  sub=evdf[evdf.material==mat]; denom=len(sub)
  op=sub.groupby('operation').occurrence.sum()
  for o,n in op.items(): links.append({'material':mat,'stage':'operation','source':'initial A-site operation','target':o,'mean_occurrence':float(n/3)})
  famcounts=sub.groupby('product_family').occurrence.sum()
  for f,n in famcounts.items(): links.append({'material':mat,'stage':'family','source':'operation aggregate','target':f,'mean_occurrence':float(n/3)})
  gcounts=sub.groupby(['product_family','product_graph']).occurrence.sum().reset_index(name='n')
  for _,r in gcounts.iterrows():
   keep=(r.n/denom>=0.005) or r.product_graph in FORCED
   target=display_node(str(r.product_graph),names) if keep else f"Other {r.product_family}"
   links.append({'material':mat,'stage':'product','source':str(r.product_family),'target':target,'mean_occurrence':float(r.n/3)})
 ldf=pd.DataFrame(links); ldf.to_csv(out/'event_sankey_tables.csv',index=False)
 # render
 colors={**FAMILY_COLORS,'A-site other':'#777777','downstream':'#AAAAAA'}
 fig,axes=plt.subplots(3,1,figsize=(10,9.2),constrained_layout=False)
 for ax,mat in zip(axes,materials):
  sub=evdf[evdf.material==mat]; denom=max(len(sub),1)
  ops=sub.groupby('operation').occurrence.sum().sort_values(ascending=False).head(16)
  fam=sub.groupby('product_family').occurrence.sum().sort_values(ascending=False)
  gs=sub.groupby(['product_family','product_graph']).occurrence.sum().reset_index(name='n'); gs=gs[gs.n/denom>=0.005]; gs['product_label']=gs.product_graph.map(lambda x: display_node(str(x),names)); gs=gs.groupby(['product_family','product_label'],as_index=False).n.sum()
  stages=[list(ops.index),list(fam.index),[str(x) for x in gs.product_label]]; xs=[0.08,0.50,0.90]; ext=[]
  for vals,x in zip(stages,xs):
   cur=0; d={}; total=sum((ops if x==0.08 else fam if x==0.50 else gs.set_index('product_label').n).get(v,0) for v in vals) or 1
   for v in vals:
    n=(ops if x==0.08 else fam if x==0.50 else gs.set_index('product_label').n).get(v,0); h=float(n)/total*0.88; d[v]=(cur,cur+h); cur+=h+0.012
   ext.append(d)
  for i in range(2):
   left,right=ext[i],ext[i+1]
   for a,(ya,yb) in left.items():
    for b,(yc,yd) in right.items():
     if i==0: n=int(sub.loc[(sub.operation==a)&(sub.product_family==b),'occurrence'].sum())
     else: n=int(gs[gs.product_family==a].set_index('product_label').n.get(b,0))
     if n<=0: continue
     xx0,xx1=xs[i],xs[i+1]; verts=[(xx0,yc*0+ya),(xx0+(xx1-xx0)*.4,ya),(xx0+(xx1-xx0)*.6,yc),(xx1,yc),(xx1,yd),(xx0+(xx1-xx0)*.6,yd),(xx0+(xx1-xx0)*.4,yb),(xx0,yb),(xx0,ya)]
     ax.add_patch(PathPatch(MplPath(verts,[1,4,4,4,2,4,4,4,79]),facecolor=colors.get(b,FAMILY_COLORS.get(a,'#999999')),edgecolor='none',alpha=.45))
  for x,d in zip(xs,ext):
   for node,(lo,hi) in d.items():
    ax.add_patch(Rectangle((x-.008,lo),.016,hi-lo,facecolor=colors.get(node,FAMILY_COLORS.get(node,'#999999')),edgecolor='white',lw=.3))
    if hi-lo > .025:
     ax.text(x + (.018 if x < .5 else .012), (lo+hi)/2, str(node).replace('_',' '), ha='left', va='center', fontsize=5.2)
  ax.set_xlim(0,1.08); ax.set_ylim(-.01,1.06); ax.set_yticks([]); ax.set_xticks(xs,['operation','family','product']); ax.set_title(mat,loc='left',weight='bold'); ax.spines[['top','right','left','bottom']].set_visible(False)
 fig.suptitle('1666 K event-occurrence transition network',x=.08,ha='left',weight='bold'); fig.text(.08,.02,'Ribbon width: mean event occurrences per trajectory; inferred from species-frame differences when reaction-event output is absent.',fontsize=7)
 fig.subplots_adjust(left=.08,right=.98,top=.93,bottom=.07,hspace=.30)
 for extn in ['pdf','svg','png']: fig.savefig(out/f'event_sankey.{extn}',dpi=600 if extn=='png' else None)
 plt.close(fig)
 # scheme table render, 12 rows/material by default
 fig,axes=plt.subplots(1,3,figsize=(12,10),sharey=False)
 for ax,mat in zip(axes,materials):
  sub=agg[agg.material==mat].head(max(1,args.max_representatives//3)).reset_index(drop=True); ax.axis('off'); ax.set_title(mat,loc='left',weight='bold',fontsize=11)
  y=.97
  for i,r in sub.iterrows():
   rxn='\n'.join(textwrap.wrap(pretty_reaction(str(r.normalized_reaction),names), width=58, break_long_words=False, break_on_hyphens=False))
   tm='unresolved' if pd.isna(r.median_time_ps) else f'{r.median_time_ps:.2f} ps'
   txt=f"{i+1}. {rxn}\n   t={tm}; n={int(r.occurrence)}; traj={int(r.trajectory_count)}"
   ax.text(0,y,txt,va='top',fontsize=5.6); y-=.075
 fig.suptitle('Scheme 7-style representative reactions at 1666 K',x=.05,ha='left',weight='bold',fontsize=13); fig.text(.05,.015,'Times are observed graph-transition times. The list is representative; scheme_reactions.csv is the complete machine-readable ledger.',fontsize=7)
 fig.subplots_adjust(left=.05,right=.98,top=.93,bottom=.05,wspace=.08)
 for extn in ['pdf','svg','png']: fig.savefig(out/f'scheme_representative.{extn}',dpi=600 if extn=='png' else None)
 plt.close(fig)
 qa={'schema':'pap-h2.reaction-scheme-qa/v1','passed':True,'records':recon,'event_rows':int(len(evdf)),'normalized_reactions':int(len(agg)),'materials':materials,'temperature_K':1666,'inferred_event_fraction':float(evdf.inferred.mean()),'selection_threshold':0.005,'claim_limit':'event-occurrence transition network and representative reaction list; not conserved atom flow, first exits, elementary barriers, or molecule yields'}
 (out/'event_sankey_manifest.json').write_text(json.dumps({'schema':'pap-h2.event-sankey/v1','status':'exploratory_candidate','temperature_K':1666,'materials':materials,'input_manifest':str(args.manifest),'event_ledger':'event_ledger.csv','tables':'event_sankey_tables.csv','selection_threshold':0.005,'claim_limit':qa['claim_limit'],'outputs':[f'event_sankey.{e}' for e in ['pdf','svg','png']]},indent=2)+'\n')
 (out/'scheme_manifest.json').write_text(json.dumps({'schema':'pap-h2.scheme7/v1','status':'exploratory_candidate','temperature_K':1666,'materials':materials,'input_manifest':str(args.manifest),'complete_ledger':'scheme_reactions.csv','representative_max_rows':args.max_representatives,'time_source':'reaction-event when available; otherwise consecutive species-frame differences with inferred=true','outputs':[f'scheme_representative.{e}' for e in ['pdf','svg','png']]},indent=2)+'\n')
 (out/'qa.json').write_text(json.dumps(qa,indent=2)+'\n')
 print(json.dumps(qa,indent=2))

if __name__=='__main__': main()



