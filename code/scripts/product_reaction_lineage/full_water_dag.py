"""Store full-time, full-reactant ancestry once, as an occurrence/event DAG.

Every changed connected component of the adjacent-frame bipartite overlap graph
is one balanced event. Occurrence IDs are never reused after consumption, even
if the same atom/bond identity recurs. Thus recycling cannot create DAG cycles.
Oxygen spines are an explicitly narrower display index, NOT all-reactant chains.
"""
import csv
import gzip
import hashlib
import json
import sqlite3
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import groupby

from complete_water_chains import HERE, MATERIALS, SEEDS, elements
from full_water_inventory import digest
from verify_existing import formula, side
from water_stream import STAGES

formula = cache(formula)
elements = cache(elements)


def packed(value):
    return json.dumps(value, separators=(',', ':'))


def reaction(before, after):
    a = Counter(c['formula'] for c in before)
    b = Counter(c['formula'] for c in after)
    common = a & b
    a -= common
    b -= common
    return side(a) + ' -> ' + side(b) if a or b else None


def partition(seed, left, right):
    """Visit each component once; avoid repeated atom-level large-molecule scans."""
    before, after = {}, {}
    pending = [seed]
    while pending:
        old = pending.pop()
        if old['id'] in before:
            continue
        before[old['id']] = old
        for atom in old['atoms']:
            new = right[atom]
            if new['id'] in after:
                continue
            after[new['id']] = new
            pending.extend(left[a] for a in new['atoms'] if left[a]['id'] not in before)
    return list(before.values()), list(after.values())


def build(job):
    material, seed, origins = job
    census = json.loads((HERE / f'full_inventory_{material}_{seed}.json').read_text())
    assert digest(STAGES) == census['source_map_sha256']
    path = HERE / 'timeline' / material / str(seed) / 'dump_nvt_freq-100.lammpstrj.molecules.csv'
    assert digest(path) == census['timeline_sha256']
    selected = {(r['frame'], tuple(r['target_atoms'])): r for r in census['selected']}
    # Only oxygen identities observed to reach water; no inferred atom numbering.
    oxygen_targets = {a for r in census['selected'] for a in r['target_atoms'] if origins[a][0]=='X'}
    spine_state = {a: (0, '', 0) for a in oxygen_targets}
    dbpath = HERE / f'full_dag_{material}_{seed}.sqlite'
    if dbpath.exists():
        raise FileExistsError(f'Refusing to overwrite {dbpath}')
    db = sqlite3.connect(dbpath)
    db.executescript('''
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        PRAGMA cache_size=-131072;
        CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE components(id INTEGER PRIMARY KEY, graph TEXT, atoms TEXT,
            bonds TEXT, formula TEXT, producer INTEGER, born_frame INTEGER);
        CREATE TABLE events(id INTEGER PRIMARY KEY, frame INTEGER,
            before_ids TEXT, after_ids TEXT, parents TEXT, equation TEXT);
        CREATE TABLE sources(atom INTEGER PRIMARY KEY, initial_component INTEGER,
            source TEXT, source_unit TEXT);
        CREATE TABLE water_entries(id INTEGER PRIMARY KEY, frame INTEGER,
            component INTEGER, event INTEGER, atoms TEXT, oxygen INTEGER,
            first_all INTEGER, first_oxygen INTEGER, ledger_line INTEGER);
        CREATE TABLE oxygen_spines(id INTEGER PRIMARY KEY, oxygen INTEGER,
            event INTEGER, previous INTEGER, formula_hash TEXT, equation_count INTEGER);
        CREATE TABLE first_water_paths(water_id INTEGER PRIMARY KEY, spine INTEGER,
            formula_hash TEXT, equation_count INTEGER, first_all INTEGER,
            first_oxygen INTEGER);
    ''')
    prev, left, seen = {}, {}, set()
    cid = eid = wid = sid = 0
    counts = Counter()
    ledger_path = HERE / f'water_events_{material}_{seed}.csv'
    assert digest(ledger_path) == census['ledger_sha256']
    ledger_file = ledger_path.open()
    ledger = iter(enumerate(csv.DictReader(ledger_file), 2))
    pending_ledger = next(ledger, None)
    with path.open() as f:
        last = -1
        for ts, rows in groupby(csv.DictReader(f), lambda r: int(r['Timestep'])):
            frame = ts // 100
            assert ts == (last+1)*100
            current, right, new_components = {}, {}, []
            for r in rows:
                aa = tuple(sorted(map(int, r['AtomIDs'].split(';'))))
                bb = tuple(sorted(r['BondIDs'].split(';'))) if r['BondIDs'] else ()
                key = (r['Species'], aa, bb)
                c = prev.get(key)
                if c is None:
                    cid += 1
                    c = dict(id=cid, graph=key[0], atoms=aa, bonds=bb,
                             formula=formula(key[0]), producer=0, born_frame=frame)
                    assert sum(elements(key[0]).values()) == len(aa)
                    new_components.append(c)
                current[key] = c
                for a in aa:
                    assert a not in right
                    right[a] = c
            if frame == 0:
                initial_atoms = set(right)
                assert set(origins) <= initial_atoms
                assert all(right[a]['formula']=='K' for a in initial_atoms-set(origins))
                db.executemany('INSERT INTO sources VALUES (?,?,?,?)',
                    [(a,c['id'],*origins.get(a, ('unmapped_K',None))) for a,c in right.items()])
            else:
                assert set(right) == initial_atoms
            changed = {c['id']: c for k,c in prev.items() if k not in current}
            event_rows, net_by_event, eq_by_event, spine_rows = [], {}, {}, []
            while changed:
                before, after = partition(next(iter(changed.values())), left, right)
                ids_a = {a for c in before for a in c['atoms']}
                ids_b = {a for c in after for a in c['atoms']}
                assert ids_a == ids_b
                assert sum((elements(c['graph']) for c in before), Counter()) == sum((elements(c['graph']) for c in after), Counter())
                assert all(c['id'] in changed and c['born_frame'] < frame for c in before)
                assert all(c['born_frame'] == frame and c['producer'] == 0 for c in after)
                eid += 1
                parents = sorted({c['producer'] for c in before} - {0})
                assert all(p < eid for p in parents)
                eq = reaction(before, after)
                event_rows.append((eid, frame, packed(sorted(c['id'] for c in before)),
                    packed(sorted(c['id'] for c in after)), packed(parents), eq))
                net_by_event[eid] = sum(c['formula']=='H2O' for c in after)-sum(c['formula']=='H2O' for c in before)
                eq_by_event[eid] = eq
                for c in before:
                    del changed[c['id']]
                for c in after:
                    c['producer'] = eid
                for a in ids_a & oxygen_targets:
                    if a in seen:
                        continue
                    previous, signature, n = spine_state[a]
                    if eq:
                        signature = hashlib.sha256((signature+'\0'+eq).encode()).hexdigest()
                        n += 1
                    sid += 1
                    spine_rows.append((sid,a,eid,previous,signature,n))
                    spine_state[a] = (sid,signature,n)
            db.executemany('INSERT INTO components VALUES (?,?,?,?,?,?,?)',
                [(c['id'],c['graph'],packed(c['atoms']),packed(c['bonds']),c['formula'],c['producer'],frame) for c in new_components])
            db.executemany('INSERT INTO events VALUES (?,?,?,?,?,?)', event_rows)
            db.executemany('INSERT INTO oxygen_spines VALUES (?,?,?,?,?,?)', spine_rows)
            ledger_now = {}
            while pending_ledger and int(pending_ledger[1]['frame']) == frame:
                line, r = pending_ledger
                key = tuple(map(int,r['water_atoms'].split(';')))
                assert key not in ledger_now
                ledger_now[key] = (line,r)
                pending_ledger = next(ledger,None)
            if pending_ledger:
                assert int(pending_ledger[1]['frame']) > frame
            waters = [c for c in current.values() if c['formula']=='H2O']
            now = {a for c in waters for a in c['atoms']}
            water_rows, path_rows = [], []
            for c in waters:
                if frame == 0 or c['born_frame'] != frame:
                    continue
                aa = c['atoms']
                xx = [a for a in aa if origins[a][0]=='X']
                assert len(xx)==1 and sum(origins[a][0]=='A' for a in aa)==2
                oxygen = xx[0]
                fresh, first_x = not (set(aa) & seen), oxygen not in seen
                entry = ledger_now.pop(aa,None)
                event = c['producer']
                assert (entry is not None) == (net_by_event[event] > 0)
                if entry:
                    assert entry[1]['equation'] == eq_by_event[event]
                    counts['net_water_ledger_entries'] += 1
                wid += 1
                water_rows.append((wid,frame,c['id'],event,packed(aa),oxygen,int(fresh),int(first_x),entry[0] if entry else None))
                counts['water_component_entries'] += 1
                counts['all_three_first_use'] += fresh
                counts['first_X_oxygen_use'] += first_x
                counts['recycling_or_exchange_entries'] += not fresh
                if fresh or first_x:
                    r = selected.pop((frame,aa))
                    assert r['all_three_first_use']==fresh and r['first_X_oxygen_use']==first_x
                    assert r['equation'] == eq_by_event[event]
                    spine, sig, n = spine_state[oxygen]
                    path_rows.append((wid,spine,sig,n,int(fresh),int(first_x)))
            assert not ledger_now
            db.executemany('INSERT INTO water_entries VALUES (?,?,?,?,?,?,?,?,?)',water_rows)
            db.executemany('INSERT INTO first_water_paths VALUES (?,?,?,?,?,?)',path_rows)
            seen.update(now)
            prev, left, last = current, right, frame
            if frame % 1000 == 0:
                db.commit()
                print(material,seed,'frame',frame,'events',eid,'components',cid,flush=True)
    assert last==10000 and pending_ledger is None and not selected
    assert dict(counts) == census['counts'], (counts,census['counts'])
    ledger_file.close()
    db.executescript('''
        CREATE INDEX water_frame ON water_entries(frame);
        CREATE INDEX event_frame ON events(frame);
    ''')
    summary = dict(material=material,seed=seed,last_traced_frame=last,
        frames=last+1,events=eid,component_occurrences=cid,oxygen_spine_nodes=sid,
        counts=dict(counts),first_water_paths=db.execute('SELECT count(*) FROM first_water_paths').fetchone()[0],
        oxygen_spine_formula_families=db.execute('SELECT count(DISTINCT formula_hash) FROM first_water_paths').fetchone()[0],
        full_reactant_ancestry='shared DAG for every water entry, not separately enumerated histories',
        timeline_sha256=census['timeline_sha256'],ledger_sha256=census['ledger_sha256'],
        source_map_sha256=census['source_map_sha256'],
        validation='all-frame live component replay; per-event atom/element balance; acyclic producer dependencies; full ledger equality')
    db.executemany('INSERT INTO metadata VALUES (?,?)',[(k,packed(v)) for k,v in summary.items()])
    db.commit()
    assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    db.close()
    summary['database_bytes'] = dbpath.stat().st_size
    (HERE / f'full_dag_{material}_{seed}.summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('DONE',packed(summary),flush=True)
    return summary


def main():
    maps = {(m,s): {} for m in MATERIALS for s in SEEDS}
    with gzip.open(STAGES,'rt') as f:
        for r in csv.DictReader(f):
            key = (r['material'],int(r['seed']))
            if key in maps and r['stage_rank']=='0':
                maps[key][int(r['atom_id_zero_based'])] = (r['source'],r['source_unit_id'])
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(build,[(m,s,maps[m,s]) for m,s in maps]))
    (HERE / 'full_dag_summary.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()