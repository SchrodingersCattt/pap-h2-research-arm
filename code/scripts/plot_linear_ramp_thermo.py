#!/usr/bin/env python3
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path('/aisi-nas/researcher/personal/pap-h2'); materials=['DAP-2','PAP-2','PAP-H2']; ramps=[('0p2ps','0.2 ps'),('2ps','2 ps'),('10ps','10 ps')]
rows=[]
for tag,label in ramps:
 for material in materials:
  p=ROOT/f'runtime/heating_ramping/ft_iter7/si-linear-ramp-{tag}'/material/f'ramp-{tag}'/'seed-26083101'/'thermo.csv'; f=pd.read_csv(p); f['ramp_tag']=tag; f['ramp_label']=label; f['material']=material; rows.append(f)
data=pd.concat(rows,ignore_index=True); out_data=ROOT/'data/heating/ft_iter7/si-linear-ramp-thermo/plots'; out_data.mkdir(parents=True,exist_ok=True); data.to_csv(out_data/'thermo_timeseries.csv',index=False)
fig,axes=plt.subplots(3,2,figsize=(10,9)); colors={'DAP-2':'#4A90C4','PAP-2':'#C97A50','PAP-H2':'#3DA882'}
for i,(tag,label) in enumerate(ramps):
 for material in materials:
  f=data[(data.ramp_tag==tag)&(data.material==material)]; axes[i,0].plot(f.time_ps,f.temperature_K,label=material,color=colors[material],lw=1.0); axes[i,1].plot(f.time_ps,f.pressure_bar,label=material,color=colors[material],lw=1.0)
 axes[i,0].set_title(label); axes[i,1].set_title(label); axes[i,0].set_ylabel('Temperature (K)'); axes[i,1].set_ylabel('Pressure (bar)'); axes[i,0].grid(alpha=.2); axes[i,1].grid(alpha=.2)
axes[-1,0].set_xlabel('Time (ps)'); axes[-1,1].set_xlabel('Time (ps)'); axes[0,0].legend(frameon=False,fontsize=8,ncol=3); fig.tight_layout()
out_fig=ROOT/'figures/heating/ft_iter7/si-linear-ramp-thermo'; out_fig.mkdir(parents=True,exist_ok=True)
for ext,dpi in [('png',600),('pdf',None),('svg',None)]: fig.savefig(out_fig/f'thermo_temperature_pressure.{ext}',dpi=dpi,bbox_inches='tight')
manifest={'schema_version':1,'figure':'si-linear-ramp-thermo','inputs':[str(out_data/'thermo_timeseries.csv')],'outputs':[str(out_fig/f'thermo_temperature_pressure.{e}') for e in ('png','pdf','svg')],'contract':{'materials':materials,'ramps_ps':[0.2,2.0,10.0],'fixed_volume':True,'claim_limit':'temperature and pressure diagnostics; no volume-causality claim'}}; (out_fig/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n'); print(json.dumps(manifest,indent=2))
