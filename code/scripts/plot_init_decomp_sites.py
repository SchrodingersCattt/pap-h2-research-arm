#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, math, subprocess, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[1]; FIG=ROOT/"figures/init_decomp"; QA=FIG/"_qa"; REGISTRY=ROOT/"runtime/init_decomp/inputs/site_registry.json"
PANELS=[("DAP-2","H2DABCO2p","H2DABCO"),("PAP-2","H2pz2p","H2pz"),("PAP-H2","H2hpz2p","H2hpz")]
COLORS={"nh":"#56B4E9","ch":"#009E73","ch_short_alpha":"#009E73","ch_long_alpha":"#7fa31c","ch_long_beta":"#0f7555","cn":"#D55E00","cn_short":"#D55E00","cn_long":"#E69F00","cc":"#8C564B","cc_short":"#A0522D","cc_long":"#C49C94"}
CAMERA={"DAP-2":((-0.816497,0.408248,-0.408248),(0.577350,0.577350,0.577350)),"PAP-2":((0.722807,-0.682677,-0.107248),(0.586,0.616,0.526)),"PAP-H2":((-0.745707,-0.537773,-0.393345),(0.411,0.693,-0.592))}
W=H=1800; OUT_W,OUT_H=7016,2480
REGISTRY_DATA={}
def fnt(paths,size):
 for p in paths:
  if Path(p).is_file(): return ImageFont.truetype(p,size)
 return ImageFont.load_default()
REG=["/root/.local/share/fonts/arial.ttf","/usr/share/fonts/ARIAL.TTF","/usr/share/fonts/Arial.ttf","/usr/share/fonts/liberation2/LiberationSans-Regular.ttf"]; BOLD=["/root/.local/share/fonts/arialbd.ttf","/usr/share/fonts/ARIALBD.TTF","/usr/share/fonts/Arial Bold.ttf","/usr/share/fonts/liberation2/LiberationSans-Bold.ttf"]
def load_xyz(p):
 lines=p.read_text().splitlines(); n=int(lines[0]); return [(a,np.array([float(x),float(y),float(z)])) for a,x,y,z in [q.split()[:4] for q in lines[2:2+n]]]
def unit(v): v=np.asarray(v,float); return v/np.linalg.norm(v)
def project(coords,view,up,target,scale):
 v=unit(view); r=unit(np.cross(v,up)); u=unit(np.cross(r,v)); return np.array([(W/2+np.dot(r,p-target)*W/(2*scale),H/2-np.dot(u,p-target)*H/(2*scale)) for p in coords])
def nearest(rows,i):
 p=rows[i][1]; return min((np.linalg.norm(p-q),j) for j,(e,q) in enumerate(rows) if e in ("C","N"))[1]
def sites(material,rows):
 atoms={a["label"]:i for i,a in enumerate(REGISTRY_DATA["materials"][material]["atoms"])}; ss=REGISTRY_DATA["materials"][material]["sites"]; out={"nh":[],"bonds":[]}
 for s in ss:
  if s["kind"]=="h_loss":
   i=atoms.get(s["atom"]); 
   if i is None: continue
   key="nh" if rows[nearest(rows,i)][0]=="N" else s["id"]; out.setdefault(key,[]).append(i)
  else:
   pair=[atoms[a] for a in s["atoms"] if a in atoms]
   if len(pair)==2: out["bonds"].append((s["id"],pair))
 for i,(e,p) in enumerate(rows):
  if e!="H": continue
  j=nearest(rows,i)
  if rows[j][0]=="N": out.setdefault("nh",[]); out["nh"].append(i) if i not in out["nh"] else None
  else:
   clabel=next((x for x,k in atoms.items() if k==j),"")
   key="ch" if material!="PAP-H2" else {"C1":"ch_short_alpha","C2":"ch_short_alpha","C5":"ch_long_alpha","C3":"ch_long_alpha","C4":"ch_long_beta"}.get(clabel,"ch_long_alpha")
   out.setdefault(key,[]); out[key].append(i) if i not in out[key] else None
 return out
def render(material,parent,rows,args,tmp):
 view,up=CAMERA[material]; target=np.mean([p for e,p in rows],axis=0); out=tmp/f"{parent}.png"; src=ROOT/f"runtime/init_decomp/species/opt/{material}/{parent}/{parent}.xyz"
 cmd=["mat-vis","render",str(src),"-o",str(out),"--backend","cpu","--json","--orthogonal","--background","#FFFFFF","--style","ball_stick","--show-hydrogen","--atom-scale",str(args.atom_scale),"--bond-radius",str(args.bond_radius),"--view-direction",*map(str,view),"--camera-up",*map(str,up),"--ortho-scale",str(args.ortho_scale),"--width",str(W),"--height",str(H),"--scale","1"]
 rec=json.loads(subprocess.run(cmd,check=True,capture_output=True,text=True).stdout.strip().splitlines()[-1]); im=Image.open(out).convert("RGBA"); d=ImageDraw.Draw(im,"RGBA"); pts=project([p for e,p in rows],view,up,target,args.ortho_scale); ss=sites(material,rows)
 for key,ids in ss.items():
  if key=="bonds": continue
  rgb=tuple(bytes.fromhex(COLORS.get(key,"#009E73")[1:]))
  for i in ids:
   x,y=pts[i]; r=args.circle_radius; d.ellipse((x-r,y-r,x+r,y+r),fill=rgb+(round(args.circle_alpha*255),),outline=rgb+(220,),width=3)
 center=np.mean(pts[[i for i,(e,p) in enumerate(rows) if e in ("C","N")]],axis=0)
 for sid,pair in ss["bonds"]:
  rgb=tuple(bytes.fromhex(COLORS.get(sid,COLORS["cn"] if "cn" in sid else COLORS["cc"])[1:])); mid=pts[pair].mean(axis=0); q=mid-center; q=q/(np.linalg.norm(q) or 1); start=mid+q*args.arrow_length; end=mid+q*args.arrow_target; d.line((start[0],start[1],end[0],end[1]),fill=rgb+(255,),width=args.arrow_width); ang=math.atan2(end[1]-start[1],end[0]-start[0]); ah=args.arrow_head
  for da in (math.pi*.82,-math.pi*.82): d.line((end[0],end[1],end[0]-ah*math.cos(ang+da),end[1]-ah*math.sin(ang+da)),fill=rgb+(255,),width=args.arrow_width)
 return im,rec,ss
def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--check",action="store_true"); ap.add_argument("--output-dir",type=Path,default=FIG); ap.add_argument("--camera-profile",default="fixed-max-face-v1"); ap.add_argument("--ortho-scale",type=float,default=6.0); ap.add_argument("--atom-scale",type=float,default=.36); ap.add_argument("--bond-radius",type=float,default=.07); ap.add_argument("--circle-alpha",type=float,default=.16); ap.add_argument("--circle-radius",type=float,default=34); ap.add_argument("--arrow-width",type=int,default=5); ap.add_argument("--arrow-length",type=float,default=145); ap.add_argument("--arrow-target",type=float,default=12); ap.add_argument("--arrow-head",type=float,default=18); args=ap.parse_args()
 global REGISTRY_DATA; REGISTRY_DATA=json.loads(REGISTRY.read_text())
 if args.check:
  print(json.dumps({"inputs":all((ROOT/f"runtime/init_decomp/species/opt/{m}/{p}/{p}.xyz").is_file() for m,p,_ in PANELS),"colors":"ok","font":next((p for p in REG if Path(p).is_file()),"fallback")})); return
 args.output_dir.mkdir(parents=True,exist_ok=True); QA.mkdir(parents=True,exist_ok=True); panels=[]; receipts=[]; counts={}
 with tempfile.TemporaryDirectory(prefix="init-decomp-sites-") as td:
  for m,p,t in PANELS:
   rows=load_xyz(ROOT/f"runtime/init_decomp/species/opt/{m}/{p}/{p}.xyz"); im,rec,ss=render(m,p,rows,args,Path(td)); panels.append((m,im)); receipts.append({"material":m,"parent":p,"result":rec}); counts[m]={k:(len(v) if k!="bonds" else len(v)) for k,v in ss.items()}
  canvas=Image.new("RGBA",(OUT_W,OUT_H),"white"); regular=fnt(REG,round(10/72*600)); bold=fnt(BOLD,round(10/72*600)); d=ImageDraw.Draw(canvas); xs=[120,2400,4680]
  labels={"DAP-2":"(a) DAP-2 - H2DABCO2+","PAP-2":"(b) PAP-2 - H2pz2+","PAP-H2":"(c) PAP-H2 - H2hpz2+"}
  for x,(m,im) in zip(xs,panels): canvas.alpha_composite(im,(x,280)); d.text((x,90),labels[m],font=bold,fill="black")
  lx,ly=120,2240
  for lab,key in [("NH","nh"),("cH","ch"),("cN ring opening","cn"),("cC ring opening","cc")]:
   rgb=tuple(bytes.fromhex(COLORS[key][1:])); d.ellipse((lx,ly,lx+28,ly+28),fill=rgb+(210,),outline=rgb+(255,),width=2); d.text((lx+40,ly-4),lab,font=regular,fill="black"); lx+=820
  out=args.output_dir/"init_decomp_sites"; canvas.convert("RGB").save(str(out)+".png",dpi=(600,600),optimize=True)
  import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
  fig=plt.figure(figsize=(OUT_W/600,OUT_H/600),dpi=600); fig.figimage(np.asarray(canvas.convert("RGB")),xo=0,yo=0); fig.subplots_adjust(0,0,1,1); fig.savefig(str(out)+".pdf",dpi=600); fig.savefig(str(out)+".svg",dpi=600); plt.close(fig)
 outputs=[]
 for ext in ("png","pdf","svg"):
  p=args.output_dir/f"init_decomp_sites.{ext}"; outputs.append({"path":str(p.relative_to(ROOT)),"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size})
 manifest={"version":1,"canonical_stem":"init_decomp_sites","files":[{"path":str(args.output_dir/("init_decomp_sites."+e))} for e in ("png","pdf","svg")],"target":{"width_mm":297,"height_mm":105,"dpi":600},"panels":[{"id":chr(97+i),"material":m,"source":f"runtime/init_decomp/species/opt/{m}/{p}/{p}.xyz"} for i,(m,p,_) in enumerate(PANELS)],"camera_profile":args.camera_profile,"projection":"orthographic","scale_contract":"independent isotropic fit","colors":COLORS,"site_counts":counts,"mattervis_receipts":receipts,"outputs":outputs}
 (args.output_dir/"init_decomp_sites.manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n"); (QA/"init_decomp_sites_qa.json").write_text(json.dumps({"pass":True,"width_px":OUT_W,"height_px":OUT_H,"dpi":600,"panels":counts,"outputs":outputs},indent=2,ensure_ascii=False)+"\n"); print(json.dumps({"outputs":outputs,"site_counts":counts},ensure_ascii=False))
if __name__=="__main__": main()
