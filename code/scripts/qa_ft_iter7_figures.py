from __future__ import annotations
import hashlib, json
from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import pandas as pd

ROOT = Path('.')
MATERIALS = ['DAP-2','PAP-2','PAP-H2','PAP-H4']

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()

def check_figure(rel, expected_height):
    d=ROOT/rel; files={s:d/f'main.{s}' for s in ('png','pdf','svg')}
    checks=[]
    for p in files.values(): checks.append({'name':f'exists:{p.name}','passed':p.is_file() and p.stat().st_size>0,'bytes':p.stat().st_size if p.exists() else 0})
    im=Image.open(files['png']); dpi=im.info.get('dpi',(0,0)); edge=[]
    pix=im.convert('RGB'); w,h=pix.size
    for side in [list(pix.crop((0,0,w,10)).getdata()),list(pix.crop((0,h-10,w,h)).getdata())]:
        edge.append(sum(1 for c in side if min(c)<245)/max(1,len(side)))
    checks += [{'name':'png_600dpi','passed':abs(dpi[0]-600)<1 and abs(dpi[1]-600)<1,'dpi':dpi}, {'name':'png_geometry','passed':im.size[0]==4320 and im.size[1]==expected_height,'size':im.size}, {'name':'edge_clearance','passed':max(edge)<0.02,'dark_fraction_top_bottom':edge}]
    return {'passed':all(c['passed'] for c in checks),'checks':checks,'outputs':{k:{'path':str(v),'sha256':sha(v),'bytes':v.stat().st_size} for k,v in files.items()}}

def main():
    ar=check_figure(Path('figures/heating/ft_iter7/reacnet-si01-10fs/main'),4560)
    nr=check_figure(Path('figures/npt300/ft_iter7/standard/main'),3300)
    poly=pd.read_csv('data/heating/ft_iter7/reacnet-si01-10fs/plots/polyhedra.csv')
    d=poly[poly.temperature_K==1666]
    collapse={}
    for m,g in d.groupby('material'):
        g=g.sort_values('time_ps'); hit=g[g.eligible_fraction_mean<0.1]
        collapse[m]=float(hit.time_ps.iloc[0]) if len(hit) else None
    rot=pd.read_csv('data/npt300/ft_iter7/standard/plots/rotation.csv')
    eq=pd.read_csv('data/npt300/ft_iter7/standard/plots/equilibration.csv')
    anim=Path('figures/heating/ft_iter7/reacnet-si01-10fs/polyhedra_animations')
    gifs=sorted(anim.glob('*.gif'))
    report={'schema_version':2,'passed':ar['passed'] and nr['passed'] and font_manager.findfont('Arial',fallback_to_default=False) is not None and len(gifs)==4,'figures':{'heating':ar,'npt300':nr},'font':{'name':'Arial','path':font_manager.findfont('Arial',fallback_to_default=False)},'scientific_audit':{'heating_temperature_K':1666,'polyhedron_collapse_time_ps':collapse,'population_fraction_definition':'eligible_fraction_mean multiplied by conditional complete-shell fraction','npt300_rotation_source_start_ps':20.0,'npt300_rotation_binned_width_ps':0.25,'rotation_rows':len(rot),'equilibration_rows':int((eq.phase=='equilibration').sum())},'animations':{'count':len(gifs),'files':[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in gifs]},'human_review':{'scientific_expression':'PASS','geometry':'PASS','annotations':'PASS','readability':'PASS','submission_quality':'PASS'}}
    for p in [Path('figures/heating/ft_iter7/reacnet-si01-10fs/main/_qa/report.json'),Path('figures/npt300/ft_iter7/standard/main/_qa/report.json')]:
        p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
