"""Independent occurrence replay and negative tests for delivered HCl artifacts."""
import copy
import csv
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
import analyze_hcl as h
import finalize_hcl as f
from lineage_paths import resolve_historical_data_path


def formula_counts(text):
    result = Counter()
    for element, n in re.findall(r'([A-Z][a-z]?)(\d*)', text):
        result[element] += int(n or 1)
    return result


def rejects(call):
    try:
        call()
    except AssertionError:
        return True
    raise AssertionError('Negative test accepted invalid input')


def validate():
    audit = json.loads((h.HERE/'hcl_routes.audit.json').read_text())
    census = json.loads((h.OUT/'census.audit.json').read_text())
    rows = list(csv.DictReader((h.OUT/'occurrences.csv').open()))
    result = dict(status='PASS', route_checks=[], census_checks=[], negative_tests={})
    for prov, summary in zip(census['provenance'], census['summary']):
        assert h.s.digest(resolve_historical_data_path(prov['database'])) == prov['sha256']
        rr = [r for r in rows if r['material']==summary['material'] and int(r['seed'])==summary['seed']]
        assert len(rr) == summary['entries']
        assert len({r['atoms'] for r in rr}) == summary['distinct_pairs']
        assert sum(r['censored']=='True' for r in rr) == summary['end_stock']
        stock = np.zeros(10001, dtype=int)
        for r in rr:
            b = int(r['birth_frame'])
            d = int(r['death_frame']) if r['death_frame'] else None
            assert int(r['residence_fs']) == ((10000 if d is None else d)-b)*10
            assert r['H_source']=='A' and r['Cl_source']=='X'
            assert r['H_initial_component'] != r['Cl_initial_component']
            stock[b:10001 if d is None else d] += 1
        assert h.s.digest(Path(prov['species'])) == prov['species_sha256']
        frames = 0
        with Path(prov['species']).open() as stream:
            for line in stream:
                tok = line.split()
                assert int(tok[1][:-1]) == frames*100
                count = sum(int(n) for graph,n in zip(tok[2::2],tok[3::2])
                            if Counter(re.findall(r'\[([A-Z][a-z]?)',graph)) == {'H':1,'Cl':1} and '.' not in graph)
                assert count == stock[frames]
                frames += 1
        assert frames == 10001
        result['census_checks'].append(dict(material=summary['material'], seed=summary['seed'],
            entries=len(rr), frames_verified=frames, database_hash_unchanged=True))
    for ex in audit['routes']:
        cs = {int(k):v for k,v in ex['components'].items()}
        roots = ex['complete_initial_components']
        db = h.s.connect(resolve_historical_data_path(ex['database']))
        c = h.Closure(db)
        rec = next(r for r in h.records() if r['material']==ex['target']['material'] and r['seed']==ex['target']['seed'])
        with Path(rec['trajectory']['path']).open() as stream:
            _, _, raw = h.s.frame_read(stream)
        types = h.s.STRUCTURES['materials'][rec['material']]['elements_by_lammps_type']
        elements = {a:types[t-1] for a,(t,xyz) in raw.items()}
        for cid, comp in cs.items():
            original = c.comp(cid)
            assert all(comp[k] == v for k,v in original.items())
            assert formula_counts(comp['formula']) == Counter(elements[a] for a in comp['atoms'])
            assert comp['canonical_graph_smiles'] == f.canonical(comp, elements)
        for e in ex['events']:
            assert e == c.event(e['id'])
        for root in roots:
            assert cs[root]['producer'] in (0,None) and cs[root]['born_frame']==0
            for atom in cs[root]['atoms']:
                src = db.execute('SELECT initial_component,source,source_unit FROM sources WHERE atom=?',(atom,)).fetchone()
                assert src[0]==root and src[1] in ('A','X')
                assert ex['sources'][str(atom)] == dict(initial_component=src[0],source=src[1],source_unit=src[2])
        live = set(roots)
        for e in ex['events']:
            assert all(cid in live for cid in e['before'])
            assert not set(e['after']) & live
            assert Counter(a for cid in e['before'] for a in cs[cid]['atoms']) == Counter(a for cid in e['after'] for a in cs[cid]['atoms'])
            live.difference_update(e['before'])
            live.update(e['after'])
        assert ex['target']['component'] in live
        assert not any(cs[cid]['formula'] in ('H','Cl') for cid in live)
        assert Counter(a for cid in live for a in cs[cid]['atoms']) == Counter(a for cid in roots for a in cs[cid]['atoms'])
        assert [eid for st in ex['STEP'] for eid in st['event_ids']] == [e['id'] for e in ex['events']]
        events = {e['id']:e for e in ex['events']}
        for st in ex['STEP']+[ex['full_net']]:
            left = Counter(cid for eid in st['event_ids'] for cid in events[eid]['before'])
            right = Counter(cid for eid in st['event_ids'] for cid in events[eid]['after'])
            common = left & right
            assert dict(common) == {int(k):v for k,v in st['cancelled_occurrences'].items()}
            left -= common
            right -= common
            assert dict(left)=={int(k):v for k,v in st['before'].items()}
            assert dict(right)=={int(k):v for k,v in st['after'].items()}
            for side, counter in [('before',left),('after',right)]:
                assert {p['id']:p['count'] for p in st[side+'_payloads']} == dict(counter)
                for p in st[side+'_payloads']:
                    assert all(p[k]==v for k,v in cs[p['id']].items())
            for ret in st['exact_identity_returns']:
                assert f.identity(cs[ret['before']]) == f.identity(cs[ret['after']])
                left[ret['before']] -= ret['count']
                right[ret['after']] -= ret['count']
            assert dict(+left)=={int(k):v for k,v in st['net_before'].items()}
            assert dict(+right)=={int(k):v for k,v in st['net_after'].items()}
            assert Counter(a for cid,n in left.items() for a in cs[cid]['atoms'] for _ in range(n)) == Counter(a for cid,n in right.items() for a in cs[cid]['atoms'] for _ in range(n))
        # Every added consumer is real and has fully replayed inputs.
        for add in ex['recapture_additions']:
            assert add['singleton_component'] in events[add['consumer_event']]['before']
        r = ex['target']
        assert r['residence_fs'] > 500
        for g in ex['geometry']:
            cell = np.array(g['cell_A'])
            a,b = np.array(g['positions_A'])
            frac = (b-a) @ np.linalg.inv(cell)
            frac -= np.rint(frac)
            d = min(np.linalg.norm((frac+np.array([i,j,k]))@cell) for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1))
            assert abs(d-g['HCl_distance_A']) < 1e-10 and d < g['cutoff_A']
        assert {r['birth_frame'],r['birth_frame']+50} <= {g['frame'] for g in ex['geometry']}
        result['route_checks'].append(dict(material=r['material'], events=len(ex['events']),
            source_roots=len(roots), complete_initial_AX_closure=True, STEP_count=len(ex['STEP']),
            stored_events_and_payloads_equal_database=True, free_H_or_Cl_final_boundary=0,
            original_graph_smiles_verified=len(cs), geometry_points=len(ex['geometry'])))
        result['negative_tests'][r['material']+'_missing_precursor'] = rejects(lambda: f.replay(ex['events'][1:],cs,roots,elements))
        damaged = copy.deepcopy(ex['events'])
        damaged[0]['after'] = []
        result['negative_tests'][r['material']+'_atom_loss'] = rejects(lambda: f.replay(damaged,cs,roots,elements))
        wrong = dict(cs[r['component']], graph='[H].[Cl]')
        result['negative_tests'][r['material']+'_disconnected_HCl'] = rejects(lambda: f.canonical(wrong,elements))
        db.close()
    assert len(result['route_checks']) == 3 and len(result['census_checks']) == 9
    h.s.write_json('hcl_validation.json',result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    validate()