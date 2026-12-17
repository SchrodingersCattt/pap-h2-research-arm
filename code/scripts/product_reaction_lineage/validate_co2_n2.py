"""Independent artifact/occurrence checks; no database writes or inferred chemistry."""
import csv
import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

from lineage_paths import ANALYSIS_DIR, resolve_historical_data_path

HERE = ANALYSIS_DIR


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    audit = json.loads((HERE/'co2_n2_census.audit.json').read_text())
    with (HERE/'co2_n2_census.csv').open() as f:
        rows = list(csv.DictReader(f))
    counts = Counter((r['material'], int(r['seed']), r['target']) for r in rows)
    def formula_side(text):
        total = Counter()
        for term in text.split(' + '):
            match = re.fullmatch(r'(?:(\d+) )?([A-Za-z0-9]+)', term)
            assert match, term
            coeff = int(match[1] or 1)
            for element, n in re.findall(r'([A-Z][a-z]?)(\d*)', match[2]):
                total[element] += coeff*int(n or 1)
        return total
    equations = {r['direct_equation'] for r in rows if ' -> ' in r['direct_equation']}
    for equation in equations:
        left, right = equation.split(' -> ')
        assert formula_side(left) == formula_side(right), equation
    assert len(audit['provenance']) == 9 and len(audit['summary']) == 18
    for s in audit['summary']:
        key = s['material'], s['seed'], s['target']
        rr = [r for r in rows if (r['material'], int(r['seed']), r['target']) == key]
        assert counts[key] == s['component_entries']
        assert len({r['atoms'] for r in rr}) == s['distinct_atom_sets']
        assert sum(r['censored']=='True' for r in rr) == s['final_stock']
        assert sum(int(r['residence_fs'])>=500 for r in rr) == s['entries_ge_500fs']
        for r in rr:
            end = 10000 if r['censored']=='True' else int(r['death_frame'])
            assert int(r['residence_fs']) == 10*(end-int(r['birth_frame']))
    database_checks = []
    for p in audit['provenance']:
        path = resolve_historical_data_path(p['database'])
        assert sha(path) == p['database_sha256']
        db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)
        actual = dict(db.execute("SELECT formula,count(*) FROM components WHERE formula IN ('CO2','N2') GROUP BY formula"))
        for target in ('CO2', 'N2'):
            assert actual.get(target, 0) == counts[p['material'], p['seed'], target]
        db.close()
        database_checks.append(dict(material=p['material'], seed=p['seed'], unchanged=True, formula_census_equal=True))
    example_checks = []
    for path in sorted(HERE.glob('co2_n2_example_*.audit.json')):
        e = json.loads(path.read_text())
        cc = {int(k): v for k,v in e['components'].items()}
        ee = {v['id']: v for v in e['events']}
        def atom_counts(ids):
            return Counter(a for c in ids for a in cc[c]['atoms'])
        def identity(c):
            return cc[c]['graph'], tuple(cc[c]['atoms']), tuple(cc[c]['bonds'])
        for event in ee.values():
            assert atom_counts(event['before']) == atom_counts(event['after'])
        for cycle in e['exact_closed_excursions']:
            delta = Counter(identity(c) for eid in cycle for c in ee[eid]['after'])
            delta.subtract(identity(c) for eid in cycle for c in ee[eid]['before'])
            assert not +delta and not -delta
        partition = [eid for cycle in e['exact_closed_excursions'] for eid in cycle]+e['retained_event_ids']
        assert Counter(partition) == Counter(ee.keys())
        for p in e['atom_paths']:
            chain = p['component_path']
            assert chain[0] == p['initial_component'] and chain[-1] == e['target']['component']
            assert cc[chain[0]]['born_frame'] == 0
            for c in chain:
                assert p['atom'] in cc[c]['atoms']
            for before, after in zip(chain, chain[1:]):
                ev = ee[cc[after]['producer']]
                assert before in ev['before'] and after in ev['after']
                assert [c for c in ev['before'] if p['atom'] in cc[c]['atoms']] == [before]
        assert set(p['atom'] for p in e['atom_paths']) == set(map(int, e['target']['atoms'].split(';')))
        clusters = e['connected_50fs_net_clusters']
        assert Counter(i for c in clusters for i in c['event_ids']) == Counter(ee.keys())
        for cluster in clusters+[e['full_target_spine_net']]:
            left = Counter(c for eid in cluster['event_ids'] for c in ee[eid]['before'])
            right = Counter(c for eid in cluster['event_ids'] for c in ee[eid]['after'])
            common = left & right
            assert dict(left-common) == {int(k):v for k,v in cluster['before_occurrences'].items()}
            assert dict(right-common) == {int(k):v for k,v in cluster['after_occurrences'].items()}
            assert dict(common) == {int(k):v for k,v in cluster['cancelled_occurrences'].items()}
        assert str(e['target']['component']) in e['full_target_spine_net']['after_occurrences']
        g = e['geometry']
        assert g and g[0]['frame'] == e['target']['birth_frame']
        if e['target']['residence_fs'] >= 500:
            assert any(x['frame'] >= e['target']['birth_frame']+49 for x in g)
        example_checks.append(dict(file=path.name, target=e['target']['target'], material=e['target']['material'],
            events_balanced=len(ee), target_atoms_traced=len(e['atom_paths']), exact_cycles_checked=len(e['exact_closed_excursions']),
            occurrence_cancellation_checked=True, geometry_frames=len(g)))
    inputs = json.loads((HERE/'co2_n2_report_inputs.json').read_text())
    assert sum(r['entry_count'] for r in inputs['first_vs_repeat']) == len(rows)
    assert sum(r['entry_count'] for r in inputs['source_counts']) == len(rows)
    assert inputs['representative_count'] == len(example_checks) == 5
    stages = json.loads((HERE/'co2_n2_PAP2_CO2_readable_stages.audit.json').read_text())['stages']
    source = json.loads((HERE/'co2_n2_example_PAP-2_CO2.audit.json').read_text())
    events = {e['id']: e for e in source['events']}
    for stage in stages:
        left = Counter(c for eid in stage['event_ids'] for c in events[eid]['before'])
        right = Counter(c for eid in stage['event_ids'] for c in events[eid]['after'])
        common = left & right
        assert dict(left-common) == {int(k):v for k,v in stage['before_occurrences'].items()}
        assert dict(right-common) == {int(k):v for k,v in stage['after_occurrences'].items()}
    screen = json.loads((HERE/'co2_n2_geometry_screen.audit.json').read_text())
    assert len(screen['candidates']) == 6
    for c in screen['candidates']:
        n = sum(g['OCO_angle_deg']>=160 and all(1.05<=d<=1.35 for d in g['CO_distances_A']) for g in c['geometry'])
        assert n == c['near_linear_samples']
        assert (n>=2) == c['passes_reporting_diagnostic']
    chosen = min((c for c in screen['candidates'] if c['passes_reporting_diagnostic']), key=lambda c:(c['target']['birth_frame'],c['target']['seed']))
    assert (chosen['target']['component'],chosen['target']['seed']) == (screen['chosen_component'],screen['chosen_seed'])
    result = dict(status='PASS', databases=database_checks, census_entries=len(rows), examples=example_checks,
        distinct_direct_equations_element_balance_checked=len(equations),
        readable_stages_checked=len(stages), reporting_geometry_candidates_checked=6, report_input_totals_checked=True,
        limitations='Species equality checked by generator against all 90009 original frames; validator independently checks census against DB formula totals and hashes, atom/event ancestry and net cancellation. Sparse geometry is diagnostic, not continuous electronic validation.')
    (HERE/'co2_n2_validation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()