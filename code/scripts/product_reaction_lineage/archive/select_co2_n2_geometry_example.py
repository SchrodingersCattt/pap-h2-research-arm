"""Explicitly screen early PAP-H2 CO2 examples; retain negative geometry evidence."""
import csv
import json

from analyze_co2_n2 import HERE, geometries, trace, write_json


def main():
    rows = []
    for r in csv.DictReader((HERE/'co2_n2_census.csv').open()):
        if r['material'] != 'PAP-H2' or r['target'] != 'CO2' or int(r['residence_fs']) < 500:
            continue
        for k in ('seed', 'component', 'birth_frame', 'producer', 'residence_fs', 'net_target_change'):
            r[k] = int(r[k])
        r['death_frame'] = int(r['death_frame']) if r['death_frame'] else None
        r['censored'] = r['censored'] == 'True'
        r['birth_ps'] = float(r['birth_ps'])
        rows.append(r)
    candidates, seen = [], set()
    for r in sorted(rows, key=lambda r: (r['birth_frame'], r['seed'])):
        key = r['seed'], r['atoms']
        if key in seen:
            continue
        seen.add(key)
        candidates.append(dict(target=r, atom_paths=[dict(atom=int(a)) for a in r['atoms'].split(';')]))
        if len(candidates) == 6:
            break
    geometries(candidates)
    passing = []
    for c in candidates:
        # Reporting diagnostic only, not a species census filter or chemical proof.
        c['near_linear_samples'] = sum(g['OCO_angle_deg'] >= 160 and all(1.05 <= d <= 1.35 for d in g['CO_distances_A']) for g in c['geometry'])
        c['passes_reporting_diagnostic'] = c['near_linear_samples'] >= 2
        if c['passes_reporting_diagnostic']:
            passing.append(c)
    assert passing, 'No supported early candidate; retain uncertainty rather than fabricate.'
    chosen = min(passing, key=lambda c: (c['target']['birth_frame'], c['target']['seed']))
    old = json.loads((HERE/'co2_n2_example_PAP-H2_CO2.audit.json').read_text())
    write_json('co2_n2_early_bent_PAP-H2_CO2.audit.json', old)
    ex = trace(chosen['target'])
    ex['geometry'] = chosen['geometry']
    ex['geometry_requested_frames'] = chosen['geometry_requested_frames']
    for p in ex['atom_paths']:
        p['element'] = next(a['element'] for a in chosen['atom_paths'] if a['atom']==p['atom'])
    write_json('co2_n2_example_PAP-H2_CO2.audit.json', ex)
    write_json('co2_n2_geometry_screen.audit.json', dict(
        protocol='First six distinct seed+atom sets by birth among PAP-H2 CO2 entries with residence >=500 fs; same 14 predeclared sparse times. Choose earliest with >=2 samples angle >=160 deg and both CO in 1.05–1.35 A. This is a reporting diagnostic, NOT a species or mechanistic classification threshold. All candidates including failures retained.',
        candidates=candidates, chosen_component=ex['target']['component'], chosen_seed=ex['target']['seed']))
    examples = [json.loads(p.read_text()) for p in sorted(HERE.glob('co2_n2_example_*.audit.json'))]
    write_json('co2_n2_examples.index.json', [dict(target=e['target'], atom_sources=e['atom_paths'], geometry=e['geometry'],
        raw_event_count=len(e['events']), exact_excursion_count=len(e['exact_closed_excursions']),
        retained_event_count=len(e['retained_event_ids']), net_cluster_count=len(e['connected_50fs_net_clusters']),
        last_cluster=e['connected_50fs_net_clusters'][-1], full_target_spine_net=e['full_target_spine_net']) for e in examples])
    print('Chosen', ex['target'])
    print('Geometry', ex['geometry'])
    print('Sources', [(p['atom'],p['element'],p['source_unit']) for p in ex['atom_paths']])
    print('Net', ex['full_target_spine_net']['equation'])


if __name__ == '__main__':
    main()