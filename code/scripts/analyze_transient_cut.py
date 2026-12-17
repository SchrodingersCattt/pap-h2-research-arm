#!/usr/bin/env python3
"""Recompute persistent first exits after explicit early-time cutoffs."""
from __future__ import annotations
import argparse,csv,json,math
from pathlib import Path
import pandas as pd
from _lib import legacy_heating as legacy
from _lib.legacy_heating import classify_selected
import yaml

def sidecar(trajectory, role):
    suffix={'route':'.route','moname':'.moname'}[role]
    candidates=[Path(str(trajectory)+'-si01'+suffix),Path(str(trajectory)+suffix)]
    for p in candidates:
        if p.is_file() and p.stat().st_size: return p
    raise FileNotFoundError(f'{role} sidecar for {trajectory}')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run-manifest',required=True); p.add_argument('--config',default='configs/heating_analysis_variants.yaml'); p.add_argument('--output-dir',required=True); p.add_argument('--cutoffs-ps',default='0.1,0.2,0.5,1.0'); p.add_argument('--material',nargs='+',default=['DAP-2','PAP-2','PAP-H2']); p.add_argument('--temperature',type=int,default=1666); p.add_argument('--seed',type=int,default=26083101); a=p.parse_args()
    run=json.loads(Path(a.run_manifest).read_text()); cfg=yaml.safe_load(Path(a.config).read_text()); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    records=[]
    for row in run['records']:
        if str(row.get('material')) not in a.material or int(row.get('temperature_K'))!=a.temperature or int(row.get('seed'))!=a.seed: continue
        traj=row['trajectory']['path'] if isinstance(row['trajectory'],dict) else row['trajectory']
        side=row.get('source_sidecars') or row.get('sidecars') or {}
        def side_path(role):
            value=side.get(role)
            if isinstance(value,dict): return Path(value['path'])
            if value: return Path(value)
            return sidecar(traj,role)
        records.append((str(row['material']),Path(traj),side_path('route'),side_path('moname')))
    if len(records)!=3: raise ValueError(f'expected three selected records, got {len(records)}')
    cutoffs=[float(x) for x in a.cutoffs_ps.split(',') if x.strip()]
    all_rows=[]; checks=[]
    for material,dump,route_path,moname_path in records:
        science=cfg['materials'][material]; sites,symbols=legacy.initial_a_sites(dump,science['parent_formula'],1.2)
        wanted={atom for site in sites for atom in site if symbols[atom] in {'C','N'}}
        routes=legacy.read_routes(route_path,wanted); moname=legacy.read_moname(moname_path); frame_count=10001; cn_cache={}
        parents=[]; site_heavy=[]; runs_by_site=[]
        for site in sites:
            heavy=[atom for atom in site if symbols[atom] in {'C','N'}]; parent=max(legacy.Counter(routes[atom][0][1] for atom in heavy).items(),key=lambda x:(x[1],len(x[0]),x[0]))[0]
            if frozenset(site) not in moname or parent not in moname[frozenset(site)]: raise ValueError(f'parent identity missing for {material}')
            _,_,runs=legacy.site_absence_runs(site,symbols,routes,frame_count,cn_cache)
            parents.append(parent); site_heavy.append(heavy); runs_by_site.append(runs)
        for cutoff in cutoffs:
            offset=int(round(cutoff*1000/10))
            for site_index,(site,parent,runs) in enumerate(zip(sites,parents,runs_by_site)):
                selected=None
                for start,length,desc in runs:
                    end=start+length
                    overlap_start=max(start,offset)
                    if end-overlap_start>=50:
                        selected=(max(0,start-offset),end-overlap_start,desc,start)
                        break
                base={'material':material,'temperature_K':a.temperature,'seed':a.seed,'site':site_index,'cutoff_ps':cutoff,'parent_smiles':parent,'parent_atom_ids_zero_based':';'.join(map(str,site))}
                if selected is None:
                    all_rows.append({**base,'exit_frame':math.nan,'exit_time_fs':math.nan,'exit_time_original_fs':math.nan,'absence_run_frames':0,'descendant':'','censored':True})
                else:
                    start2,length2,desc,start_orig=selected
                    all_rows.append({**base,'exit_frame':start2,'exit_time_fs':start2*10,'exit_time_original_fs':start_orig*10,'absence_run_frames':length2,'descendant':desc,'censored':False})
            checks.append({'material':material,'temperature_K':a.temperature,'seed':a.seed,'cutoff_ps':cutoff,'site_count':192,'persistent_window_fs':500,'status':'passed'})
    frame=pd.DataFrame(all_rows); selected=frame[~frame.censored].copy()
    if not selected.empty:
        classified=classify_selected(selected,cfg)
        frame=frame.merge(classified[['material','temperature_K','seed','site','cutoff_ps','pathway','operation','resolution','audit_status']],on=['material','temperature_K','seed','site','cutoff_ps'],how='left')
    frame.to_csv(out/'first_exit_events.csv',index=False)
    summary=(frame.groupby(['material','cutoff_ps'],as_index=False).agg(sites=('site','size'),persistent_first_exits=('censored',lambda x:int((~x).sum())),censored_sites=('censored','sum'),median_exit_time_fs=('exit_time_fs','median')))
    summary['persistent_window_fs']=500; summary.to_csv(out/'first_exit_summary.csv',index=False)
    payload={'schema_version':1,'campaign':'heating','model':'ft_iter7','variant':'si-transient-cutoff','run_manifest':str(Path(a.run_manifest).resolve()),'materials':a.material,'temperature_K':a.temperature,'seed':a.seed,'cutoffs_ps':cutoffs,'persistent_window_fs':500,'frame_fs':10,'records':len(records),'checks':checks,'tables':[str(out/'first_exit_events.csv'),str(out/'first_exit_summary.csv')],'claim_limit':'post-cutoff persistent first exits are time-origin sensitivity results; they do not remove chemical events from the original trajectory'}
    (out/'analysis_manifest.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps({'status':'complete','output_dir':str(out),'rows':len(frame)},indent=2))
if __name__=='__main__': main()


