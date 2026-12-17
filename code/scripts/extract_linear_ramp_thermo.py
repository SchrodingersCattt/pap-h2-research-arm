#!/usr/bin/env python3
"""Extract finite temperature/pressure rows from a linear-ramp LAMMPS log."""
from __future__ import annotations
import argparse,csv,math,re
from pathlib import Path
FIELDS=('step','atoms','temperature_K','potential_energy_eV','kinetic_energy_eV','total_energy_eV','pressure_bar','volume_A3','density_g_cm3','maximum_force_eV_A')
p=argparse.ArgumentParser(); p.add_argument('--log',required=True); p.add_argument('--output',required=True); p.add_argument('--expected-final-step',required=True,type=int); p.add_argument('--ramp-steps',required=True,type=int); a=p.parse_args()
text=Path(a.log).read_text(encoding='utf-8',errors='replace'); marker='LINEAR_RAMP_MD_BEGIN'
if marker not in text: raise ValueError('missing LINEAR_RAMP_MD_BEGIN marker')
rows={}
for line in text.rsplit(marker,1)[1].splitlines():
    f=line.split()
    if len(f)!=len(FIELDS) or not re.fullmatch(r'\d+',f[0]): continue
    vals=[float(x) for x in f]
    if not all(math.isfinite(x) for x in vals): raise ValueError(f'non-finite thermo row: {line}')
    rows[int(vals[0])]=vals
if a.expected_final_step not in rows: raise ValueError('missing final thermo step')
with Path(a.output).open('w',newline='',encoding='utf-8') as h:
    w=csv.writer(h); w.writerow([*FIELDS,'time_ps','phase'])
    for step in sorted(rows):
        phase='ramp' if step<=a.ramp_steps else 'target'
        w.writerow([*rows[step],step*0.0001,phase])
