#!/usr/bin/env python3
"""Validate linear-ramp trajectory frame count and thermo continuity."""
from __future__ import annotations
import argparse,csv,json,math
from pathlib import Path
def count_frames(path):
    n=0
    with Path(path).open(encoding='utf-8',errors='replace') as h:
        for line in h:
            if line.strip()=='ITEM: TIMESTEP': n+=1
    return n
p=argparse.ArgumentParser(); p.add_argument('--trajectory',required=True); p.add_argument('--expected-frames',required=True,type=int); p.add_argument('--thermo',required=True); p.add_argument('--expected-final-step',required=True,type=int); p.add_argument('--summary',required=True); a=p.parse_args()
frames=count_frames(a.trajectory); rows=list(csv.DictReader(Path(a.thermo).open(encoding='utf-8')))
fail=[]
if frames!=a.expected_frames: fail.append(f'frame_count={frames}, expected={a.expected_frames}')
if not rows: fail.append('empty thermo')
if rows and int(float(rows[-1]['step']))!=a.expected_final_step: fail.append('thermo final step mismatch')
for row in rows:
    for k in ('temperature_K','pressure_bar','volume_A3'):
        if not math.isfinite(float(row[k])): fail.append(f'nonfinite {k}')
summary={'passed':not fail,'failures':fail,'frame_count':frames,'expected_frames':a.expected_frames,'thermo_rows':len(rows),'expected_final_step':a.expected_final_step}
Path(a.summary).write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
if fail: raise SystemExit('; '.join(fail))
