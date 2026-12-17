"""Prepare plot-ready revision-control tables without modifying source tables."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from .contracts import file_record

MATERIALS = ('DAP-2', 'PAP-2', 'PAP-H2')
FAMILIES = ('PX-NH', 'PX-CH', 'PX-CN')


def prepare(threshold: pd.DataFrame, rates: pd.DataFrame):
    subset = threshold[(threshold.material.isin(MATERIALS)) &
        (threshold.temperature_K == 1666) &
        (threshold['shell'].isin(['A-X12', 'B-X6'])) &
        (threshold.persistence_fs.isin([100, 500, 1000]))].copy()
    keys = ['material', 'shell', 'quantile', 'persistence_fs']
    grouped = subset.groupby(keys, as_index=False).agg(
        fraction_flagged=('fraction_collapsed', 'mean'), seeds=('seed', 'nunique'))
    if len(grouped) != 72 or not (grouped.seeds == 3).all():
        raise ValueError('threshold table must contain three seeds for all specified groups')
    grouped['percent_flagged'] = grouped.fraction_flagged * 100.0
    rates = rates[rates.material.isin(MATERIALS) & rates.channel_id.isin(FAMILIES)].copy()
    if len(rates) != 45 or rates.duplicated(['material','channel_id','temperature_K']).any():
        raise ValueError('expected 45 unique material, family, temperature rate observations')
    rates['residual_log_rate'] = rates.log_rate - rates.fit_log_rate
    return grouped, rates[['material','channel_id','temperature_K','residual_log_rate']]


def run(*, threshold_input: Path, rates_input: Path, fit_range: Path,
        input_manifest: Path, analysis_config: Path, structures_manifest: Path,
        output_dir: Path, entry_script: Path) -> None:
    threshold, residual = prepare(pd.read_csv(threshold_input), pd.read_csv(rates_input))
    output = output_dir / 'plots'; output.mkdir(parents=True, exist_ok=True)
    files = [output / 'revision_cshm_sensitivity.csv', output / 'revision_channel_residuals.csv']
    for frame,path in zip((threshold,residual),files):
        tmp=path.with_name('.'+path.name+'.tmp'); frame.to_csv(tmp,index=False,float_format='%.10g'); os.replace(tmp,path)
    record={'schema':'pap-h2.revision-controls-analysis/v1',
      'generated_utc':datetime.now(timezone.utc).isoformat(),
      'inputs':{key:file_record(value) for key,value in {
          'threshold':threshold_input,'arrhenius':rates_input,'fit_range':fit_range,
          'input_manifest':input_manifest,'config':analysis_config,'structures':structures_manifest}.items()},
      'analysis_software':[file_record(entry_script),file_record(Path(__file__))],
      'parameters':{'temperature_K':1666,'shells':['A-X12','B-X6'],
        'persistence_fs':[100,500,1000],'aggregation':'equal-weight mean of three seeds',
        'residual':'observed ln(rate) minus five-temperature fit ln(rate)'},
      'outputs':[file_record(p,root=output_dir) for p in files],
      'claim_boundary':'CShM threshold crossings and persistent K–Cl6 support loss are separate observables. Fit residuals cover only 1666–2500 K.'}
    manifest=output_dir/'revision_controls_analysis_manifest.json'; tmp=manifest.with_name('.'+manifest.name+'.tmp')
    tmp.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8'); os.replace(tmp,manifest)
    print(json.dumps({'status':'complete','manifest':str(manifest)}))
