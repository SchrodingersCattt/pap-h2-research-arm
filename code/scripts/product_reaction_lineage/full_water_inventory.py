"""Full-time water identity inventory; first use is measured before frame update.

No time/top-N truncation. Source identities are taken from the original stage map.
Formula identity is not used to infer component identity.
"""
import csv
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby

from complete_water_chains import HERE, MATERIALS, SEEDS, closure, equation
from verify_existing import formula
from water_stream import STAGES


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def scan(job):
    material, seed, origins = job
    path = HERE / 'timeline' / material / str(seed) / 'dump_nvt_freq-100.lammpstrj.molecules.csv'
    seen, initial, selected, counts = set(), {}, [], Counter()
    previous, left, last = {}, {}, -1
    first_atom = {}
    with path.open() as f:
        for ts, rows in groupby(csv.DictReader(f), lambda r: int(r['Timestep'])):
            frame = ts // 100
            assert ts == (last + 1) * 100
            current, right, waters = {}, {}, []
            for row in rows:
                aa = tuple(sorted(map(int, row['AtomIDs'].split(';'))))
                bb = tuple(sorted(row['BondIDs'].split(';'))) if row['BondIDs'] else ()
                key = (row['Species'], aa, bb)
                current[key] = dict(graph=key[0], atoms=aa, bonds=bb, formula=formula(key[0]))
                for a in aa:
                    assert a not in right
                    right[a] = key
                if current[key]['formula'] == 'H2O':
                    waters.append(key)
            if frame == 0:
                # The published A/X map excludes potassium; do not invent B IDs.
                assert set(origins) <= set(right)
                assert all(formula(right[a][0]) == 'K' for a in set(right) - set(origins))
                initial = {a: {'graph': k[0], 'atoms': k[1],
                               'source': origins.get(a, ('unmapped_K', None))[0],
                               'unit': origins.get(a, ('unmapped_K', None))[1]} for a, k in right.items()}
            else:
                assert right.keys() == left.keys()
            now = set()
            for k in waters:
                aa = k[1]
                now.update(aa)
                for a in aa:
                    first_atom.setdefault(a, frame)
                if frame == 0 or k in previous:
                    continue
                counts['water_component_entries'] += 1
                x = [a for a in aa if origins[a][0] == 'X']
                a_h = [a for a in aa if origins[a][0] == 'A']
                assert len(x) == 1 and len(a_h) == 2
                fresh = not (set(aa) & seen)
                first_x = x[0] not in seen
                counts['all_three_first_use'] += fresh
                counts['first_X_oxygen_use'] += first_x
                counts['recycling_or_exchange_entries'] += not fresh
                if fresh or first_x:
                    components = previous | current
                    affected = closure(aa, left, right, components)
                    before = sorted({left[a] for a in affected})
                    after = sorted({right[a] for a in affected})
                    net = sum(current[c]['formula'] == 'H2O' for c in after) - sum(previous[c]['formula'] == 'H2O' for c in before)
                    selected.append(dict(frame=frame, target_atoms=aa,
                        all_three_first_use=fresh, first_X_oxygen_use=first_x,
                        previously_water_atoms=sorted(set(aa) & seen),
                        initial_sources=[initial[a] for a in aa],
                        equation=equation(before, after, components), net_water=net,
                        before=[components[c] for c in before], after=[components[c] for c in after]))
            seen.update(now)
            previous, left, last = current, right, frame
    assert last == 10000
    ledger = HERE / f'water_events_{material}_{seed}.csv'
    lookup = {(r['frame'], tuple(r['target_atoms'])): r for r in selected}
    types = Counter()
    with ledger.open() as f:
        for line, r in enumerate(csv.DictReader(f), 2):
            counts['net_water_ledger_entries'] += 1
            key = (int(r['frame']), tuple(map(int, r['water_atoms'].split(';'))))
            types[(r['X_O_precursor'], r['equation'])] += 1
            if key in lookup:
                target = lookup[key]
                assert target['net_water'] > 0 and target['equation'] == r['equation']
                target['ledger_line'] = line
    for r in selected:
        assert ('ledger_line' in r) == (r['net_water'] > 0)
    result = dict(material=material, seed=seed, frames=last+1, last_scanned_frame=last,
        timeline=str(path), timeline_sha256=digest(path), ledger_sha256=digest(ledger),
        source_map_sha256=digest(STAGES), counts=dict(counts),
        all_three_first_use_last_frame=max(r['frame'] for r in selected if r['all_three_first_use']),
        first_X_oxygen_last_frame=max(r['frame'] for r in selected if r['first_X_oxygen_use']),
        first_water_frame_by_atom=first_atom, selected=selected)
    # Count X oxygens using their complete initial ClO4 units: four O per unit.
    result['initial_X_oxygen_count'] = 4 * len({v['unit'] for v in initial.values() if v['source']=='X'})
    dest = HERE / f'full_inventory_{material}_{seed}.json'
    dest.write_text(json.dumps(result, separators=(',', ':'))+'\n')
    summary = {k:v for k,v in result.items() if k not in ('selected','first_water_frame_by_atom')}
    print(json.dumps(summary), flush=True)
    return summary


def main():
    maps = {(m,s): {} for m in MATERIALS for s in SEEDS}
    with gzip.open(STAGES, 'rt') as f:
        for r in csv.DictReader(f):
            key = (r['material'], int(r['seed']))
            if key in maps and r['stage_rank'] == '0':
                maps[key][int(r['atom_id_zero_based'])] = (r['source'], r['source_unit_id'])
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(scan, [(m,s,maps[m,s]) for m,s in maps]))
    (HERE / 'full_inventory_summary.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()