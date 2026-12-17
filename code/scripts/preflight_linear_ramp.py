#!/usr/bin/env python3
"""Preflight the explicit nine-trajectory PAP-H2 linear-ramp campaign."""
from __future__ import annotations
import argparse,csv,hashlib,json,subprocess,tempfile
from pathlib import Path
ROOT=Path('/aisi-nas/researcher/personal/pap-h2')
ENV=Path('/aisi-nas/researcher/conda_env/deepmd-dpa4-t211')
MATS={'DAP-2','PAP-2','PAP-H2'}; RAMPS={0.2:('0p2ps',10021),2.0:('2ps',10201),10.0:('10ps',11001)}
def sha(path):
 h=hashlib.sha256();
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser(); p.add_argument('--manifest',default='manifests/linear_ramp_experiments.csv'); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
 mp=(ROOT/a.manifest).resolve() if not Path(a.manifest).is_absolute() else Path(a.manifest)
 rows=list(csv.DictReader(mp.open(encoding='utf-8')))
 fail=[]
 if len(rows)!=9: fail.append(f'expected 9 records, got {len(rows)}')
 if {r['material'] for r in rows}!=MATS: fail.append('material matrix mismatch')
 if sorted(float(r['ramp_ps']) for r in rows)!=[0.2,0.2,0.2,2.0,2.0,2.0,10.0,10.0,10.0]: fail.append('ramp matrix mismatch')
 for r in rows:
  m=r['material']; ramp=float(r['ramp_ps']);
  if m not in MATS or ramp not in RAMPS: fail.append(f'bad record {r}'); continue
  if r['seed']!='26083101' or r['temperature_K']!='1666': fail.append('seed/temperature mismatch')
  if int(r['expected_frames'])!=RAMPS[ramp][1]: fail.append(f'frame expectation mismatch {r}')
  for key in ('start_restart',):
   if not Path(r[key]).is_file(): fail.append(f'missing {key}: {r[key]}')
  for i in range(4):
   x=Path(f"{ROOT}/runtime/npt300/ft_iter7/{m}/seed-26090101/compressed_iter7_{i}.pt2")
   if not x.is_file(): fail.append(f'missing model {x}')
  data=ROOT/f'runtime/structures/{m}/conf.lmp'
  if not data.is_file(): fail.append(f'missing data {data}')
 if fail: raise SystemExit('\n'.join(fail))
 smoke_result=None
 if a.smoke:
  r=rows[0]; m=r['material']; ramp=float(r['ramp_ps']); out=Path(tempfile.mkdtemp(prefix='linear-ramp-smoke-',dir='/tmp'))
  models=[str(ROOT/f'runtime/npt300/ft_iter7/{m}/seed-26090101/compressed_iter7_{i}.pt2') for i in range(4)]
  cmd=[str(ENV/'bin/python'),str(ROOT/'scripts/render_linear_ramp_input.py'),'--structure-manifest',str(ROOT/'runtime/structures/structures_manifest.json'),'--material',m,'--experiment-seed','26083101','--start-restart',r['start_restart'],'--target-temperature','1666','--ramp-ps',str(ramp),'--production-ps','0.01','--models',*models,'--output',str(out/'in.lmp')]
  subprocess.run(cmd,check=True)
  lmp=str(ENV/'kokkos/a800/bin/lmp')
  proc=subprocess.run([lmp,'-in','in.lmp'],cwd=out,stdout=(out/'stdout.log').open('w'),stderr=subprocess.STDOUT)
  if proc.returncode: raise SystemExit(f'smoke LAMMPS failed: {proc.returncode}; see {out}/stdout.log')
  smoke_result={'status':'passed','directory':str(out),'record':f"{m}|{ramp}ps"}
 print(json.dumps({'status':'valid','records':len(rows),'smoke':smoke_result},indent=2))
if __name__=='__main__': main()
