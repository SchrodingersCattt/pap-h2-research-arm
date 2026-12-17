#!/usr/bin/env python3
"""Render trajectory-derived A-X12/B-X6 polyhedra frame by frame."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull

MATERIALS={"DAP-2":("K",304),"PAP-2":("K",272),"PAP-H2":("K",296),"PAP-H4":("N",656)}
COLORS={"A-X12":"#4A90C4","B-X6":"#C97A50"}

def frames(path, wanted):
    wanted=set(wanted); out=[]
    with open(path,encoding='utf-8',errors='replace') as f:
        while True:
            line=f.readline()
            if not line: break
            if not line.startswith('ITEM: TIMESTEP'): continue
            timestep=int(f.readline().strip())
            if not f.readline().startswith('ITEM: NUMBER OF ATOMS'): raise ValueError('bad dump')
            n=int(f.readline().strip())
            if not f.readline().startswith('ITEM: BOX BOUNDS'): raise ValueError('bad box')
            bounds=[list(map(float,f.readline().split()[:2])) for _ in range(3)]
            header=f.readline().strip().split()[2:]
            rows=[]
            for _ in range(n):
                fields=f.readline().split()
                if timestep in wanted:
                    rows.append(fields)
            if timestep in wanted:
                index={name:i for i,name in enumerate(header)}
                elements=np.array([r[index['element']] for r in rows])
                positions=np.array([[float(r[index['x']]),float(r[index['y']]),float(r[index['z']])] for r in rows])
                cell=np.array([b[1]-b[0] for b in bounds])
                out.append((timestep,elements,positions,cell,np.array([b[0] for b in bounds])))
                if len(out)==len(wanted): break
    return out

def union_components(elements, positions, cell):
    mask=np.isin(elements,['C','N']); ids=np.flatnonzero(mask); xyz=positions[ids]
    if len(ids)==0:return []
    diff=xyz[:,None,:]-xyz[None,:,:]; diff-=np.rint(diff/cell)*cell
    dist=np.sqrt(np.sum(diff*diff,axis=2)); parent=np.arange(len(ids))
    def find(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def join(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[b]=a
    ii,jj=np.where((dist<1.85)&(dist>0))
    for a,b in zip(ii,jj): join(int(a),int(b))
    groups={}
    for i in range(len(ids)): groups.setdefault(find(i),[]).append(ids[i])
    return [np.array(v,dtype=int) for v in groups.values() if len(v)>=4]

def min_image(points, center, cell):
    d=points-center; d-=np.rint(d/cell)*cell; return d

def geometry(elements, positions, cell, origin_frac, div, center_species):
    origin=origin_frac*cell; sub=cell/div
    frac=(positions-origin)/cell
    center_ids=np.flatnonzero(elements==center_species)
    centers=[]
    for idx in center_ids:
        f=(positions[idx]-origin)/cell
        if np.all(f>=0)&np.all(f<1/div): centers.append(positions[idx])
    components=union_components(elements,positions,cell)
    acenters=[]
    for ids in components:
        ref=positions[ids[0]]; unwrapped=ref+min_image(positions[ids],ref,cell); c=unwrapped.mean(axis=0)
        f=(c-origin)/cell
        if np.all(f>=0)&np.all(f<1/div): acenters.append(c)
    ligand=positions[elements=='Cl']
    hulls=[]
    for c in acenters:
        d=min_image(ligand,c,cell); order=np.argsort(np.linalg.norm(d,axis=1))[:12]
        if len(order)==12: hulls.append(('A-X12',c+d[order]))
    for c in centers:
        d=min_image(ligand,c,cell); order=np.argsort(np.linalg.norm(d,axis=1))[:6]
        if len(order)==6: hulls.append(('B-X6',c+d[order]))
    return hulls, sub, origin

def draw(hulls, sub, origin, current, material, temperature):
    fig=plt.figure(figsize=(7.2,6.4),dpi=110); ax=fig.add_subplot(111,projection='3d')
    for kind,points in hulls:
        q=points-origin
        try:
            h=ConvexHull(q); faces=[q[s] for s in h.simplices]
            ax.add_collection3d(Poly3DCollection(faces,facecolors=COLORS[kind],edgecolors=COLORS[kind],alpha=0.16,linewidths=0.35))
            ax.scatter(q[:,0],q[:,1],q[:,2],s=2,color=COLORS[kind],alpha=.8)
        except Exception: pass
    ax.set_xlim(0,sub[0]); ax.set_ylim(0,sub[1]); ax.set_zlim(0,sub[2]); ax.set_box_aspect(sub)
    ax.set_xlabel('x (A)'); ax.set_ylabel('y (A)'); ax.set_zlabel('z (A)')
    na=sum(k=='A-X12' for k,_ in hulls); nb=sum(k=='B-X6' for k,_ in hulls)
    ax.set_title(f'{material} | {temperature} K | t={current:.2f} ps | A-X12: {na}  B-X6: {nb}',fontsize=10)
    fig.tight_layout(); fig.canvas.draw(); im=Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3]).convert('P',palette=Image.Palette.ADAPTIVE); plt.close(fig); return im

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--output',required=True); p.add_argument('--temperature',type=int,default=2500); p.add_argument('--seed',type=int,default=26083101); p.add_argument('--material',choices=list(MATERIALS)); args=p.parse_args()
    font_manager.findfont('Arial',fallback_to_default=False); plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial'],'font.size':8})
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True); div=np.array([4.,3.,2.]); origin_frac=np.array([.25,1/3,.5]); times=np.arange(0,3.01,.2); wanted=[int(round(t/0.0001)) for t in times]; manifest={'temperature_K':args.temperature,'seed':args.seed,'frame_times_ps':times.tolist(),'materials':{}}
    targets={args.material:MATERIALS[args.material]} if args.material else MATERIALS
    for material,(center_species,_) in targets.items():
        path=Path(args.root)/'runtime'/'heating'/'ft_iter7'/material/f'T{args.temperature}'/f'seed-{args.seed}'/'dump_nvt_freq-100.lammpstrj'
        fs=frames(path,wanted); images=[]
        for (step,elements,positions,cell,lo),current in zip(fs,times):
            hulls,sub,origin=geometry(elements,positions,cell,origin_frac,div,center_species); images.append(draw(hulls,sub,origin,current,material,args.temperature))
        gif=out/f'{material.replace("-","_")}_trajectory_polyhedra.gif'; images[0].save(gif,save_all=True,append_images=images[1:],duration=180,loop=0,optimize=False); manifest['materials'][material]={'path':str(gif),'frames':len(images),'bytes':gif.stat().st_size}
    (out/'trajectory_animation_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')

if __name__=='__main__': main()
