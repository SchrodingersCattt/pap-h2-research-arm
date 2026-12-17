"""Fit-range sensitivity for the measured persistent-first-exit rate table."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .contracts import file_record, sha256_file

R_J_MOL_K = 8.31446261815324
FAMILIES = ("PX-NH", "PX-CH", "PX-CN")
MATERIALS = ("DAP-2", "PAP-2", "PAP-H2")
TEMPERATURES = (1666, 1818, 2000, 2222, 2500)


def calculate(frame: pd.DataFrame) -> pd.DataFrame:
    """Fit all five points and each four-point endpoint-trimmed window.

    The input rates were themselves measured in the simulation. These fits
    describe rate estimates, not independent trajectories or elementary barriers.
    """
    required = {"material", "channel_id", "temperature_K", "log_rate"}
    if not required.issubset(frame.columns):
        raise ValueError(f"missing required fit columns: {sorted(required-set(frame.columns))}")
    selected = frame[frame.material.isin(MATERIALS) & frame.channel_id.isin(FAMILIES)]
    rows = []
    for material in MATERIALS:
        for family in FAMILIES:
            group = selected[(selected.material == material) & (selected.channel_id == family)].sort_values('temperature_K')
            if tuple(group.temperature_K.astype(int)) != TEMPERATURES:
                raise ValueError(f"expected exactly five canonical temperatures for {material}/{family}")
            x = 1000.0 / group.temperature_K.to_numpy(float)
            y = group.log_rate.to_numpy(float)
            if not np.isfinite(y).all():
                raise ValueError(f"non-finite rate for {material}/{family}")
            for window, indices, held in (
                ('1666-2500', range(5), None),
                ('1666-2222', range(4), 4),
                ('1818-2500', range(1, 5), 0),
            ):
                ix = np.array(list(indices))
                slope, intercept = np.polyfit(x[ix], y[ix], 1)
                fit = slope * x[ix] + intercept
                sst = float(np.sum((y[ix] - np.mean(y[ix])) ** 2))
                r2 = 1.0 - float(np.sum((y[ix] - fit) ** 2)) / sst
                rows.append({
                    'material': material, 'channel_id': family, 'fit_window_K': window,
                    'n_temperatures': len(ix), 'ea_kJ_mol': -slope * R_J_MOL_K,
                    'ln_A_s_inverse': intercept, 'r2': r2,
                    'held_out_temperature_K': None if held is None else TEMPERATURES[held],
                    'held_out_residual_log_rate': None if held is None else float(y[held] - (slope*x[held] + intercept)),
                })
    return pd.DataFrame(rows)


def run(*, fit_input: Path, source_manifest: Path, input_manifest: Path,
        analysis_config: Path, structures_manifest: Path, output_dir: Path,
        entry_script: Path, repo_root: Path) -> None:
    source = json.loads(source_manifest.read_text(encoding='utf-8'))
    expected = source.get('inputs', {}).get('sha256')
    actual = sha256_file(fit_input)
    source_match = 'byte-for-byte'
    if expected != actual:
        raw = fit_input.read_bytes()
        crlf = raw.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        if not expected or hashlib.sha256(crlf).hexdigest() != expected:
            raise ValueError('Arrhenius input does not match the cited projection manifest')
        source_match = 'verified LF-to-CRLF conversion; original source hash retained'
    result = calculate(pd.read_csv(fit_input))
    plots = output_dir / 'plots'
    plots.mkdir(parents=True, exist_ok=True)
    output = plots / 'channel_fit_range_sensitivity.csv'
    tmp = output.with_name('.' + output.name + '.tmp')
    result.to_csv(tmp, index=False, float_format='%.8g')
    os.replace(tmp, output)
    record = {
        'schema': 'pap-h2.channel-fit-range-sensitivity/v1',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'inputs': {k: file_record(v) for k, v in {
            'arrhenius': fit_input, 'source_manifest': source_manifest,
            'reacnet_input_manifest': input_manifest, 'analysis_config': analysis_config,
            'structures_manifest': structures_manifest}.items()},
        'analysis_software': [file_record(entry_script), file_record(Path(__file__))],
        'source_equivalence': {'method': source_match, 'source_recorded_sha256': expected, 'current_sha256': actual},
        'parameters': {'materials': MATERIALS, 'channel_ids': FAMILIES,
            'temperatures_K': TEMPERATURES, 'windows': ['1666-2500','1666-2222','1818-2500'],
            'regression': 'unweighted least squares of ln(rate) against 1000/T',
            'held_out_residual': 'observed ln(rate) minus fit prediction at excluded endpoint'},
        'outputs': [file_record(output, root=output_dir)],
        'claim_boundary': 'Sensitivity of apparent persistent first-exit slopes to the two endpoint trims within the simulated temperature range; no inference about unobserved low-temperature kinetics.'
    }
    manifest = output_dir / 'channel_fit_range_analysis_manifest.json'
    tmp_manifest = manifest.with_name('.' + manifest.name + '.tmp')
    tmp_manifest.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp_manifest, manifest)
    print(json.dumps({'status':'complete','csv':str(output),'manifest':str(manifest)}))
