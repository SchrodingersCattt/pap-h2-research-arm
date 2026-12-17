"""Independent persisted-DAG replay and equality with all 209 old expanded chains."""
import json
import sqlite3
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import groupby

from complete_water_chains import HERE, MATERIALS, SEEDS, elements
from full_water_inventory import digest
from verify_existing import formula, side

elements = cache(elements)
formula = cache(formula)


def connect(path):
    return sqlite3.connect(f'file:{path}?mode=ro', uri=True)


def ancestors(db, root):
    return db.execute('''WITH RECURSIVE a(id) AS (
        VALUES (?) UNION SELECT j.value FROM a JOIN events e ON e.id=a.id,
        json_each(e.parents) j)
        SELECT e.id,e.frame,e.before_ids,e.after_ids,e.parents,e.equation
        FROM events e JOIN a ON a.id=e.id ORDER BY e.id''', (root,)).fetchall()


def canonical(db, ids):
    result = []
    for cid in ids:
        graph, aa, bb = db.execute('SELECT graph,atoms,bonds FROM components WHERE id=?',(cid,)).fetchone()
        result.append((graph,tuple(json.loads(aa)),tuple(json.loads(bb))))
    return tuple(sorted(result))


def validate(job):
    material, seed = job
    path = HERE / f'full_dag_{material}_{seed}.sqlite'
    db = connect(path)
    metadata = {k:json.loads(v) for k,v in db.execute('SELECT key,value FROM metadata')}
    assert metadata['last_traced_frame'] == 10000
    assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    component_groups = iter(groupby(db.execute('SELECT id,graph,atoms,bonds,formula,producer,born_frame FROM components ORDER BY id'),lambda r:r[6]))
    event_groups = iter(groupby(db.execute('SELECT id,frame,before_ids,after_ids,parents,equation FROM events ORDER BY id'),lambda r:r[1]))
    water_groups = iter(groupby(db.execute('SELECT id,frame,component,event,atoms,oxygen,first_all,first_oxygen,ledger_line FROM water_entries ORDER BY id'),lambda r:r[1]))
    cg, eg, wg = next(component_groups,None), next(event_groups,None), next(water_groups,None)
    live, atom_owner, seen = {}, {}, set()
    observed = Counter()
    total_events = 0
    for frame in range(10001):
        new = {}
        if cg and cg[0] == frame:
            for r in cg[1]:
                cid, graph, aa, bb, ff, producer, born = r
                atoms, bonds = tuple(json.loads(aa)), tuple(json.loads(bb))
                assert ff==formula(graph) and len(atoms)==sum(elements(graph).values())
                assert (producer==0)==(frame==0)
                new[cid] = (graph,atoms,bonds,ff,producer,born)
            cg = next(component_groups,None)
        if frame==0:
            live.update(new)
            for cid,c in new.items():
                for a in c[1]:
                    assert a not in atom_owner
                    atom_owner[a]=cid
            initial_atoms = set(atom_owner)
            new.clear()
        events = list(eg[1]) if eg and eg[0]==frame else []
        if eg and eg[0]==frame:
            eg = next(event_groups,None)
        for eid, f, before_json, after_json, parents_json, eq in events:
            before_ids, after_ids = json.loads(before_json), json.loads(after_json)
            before, after = [live[i] for i in before_ids], [new[i] for i in after_ids]
            assert all(c[5]<frame for c in before)
            assert all(c[4]==eid and c[5]==frame for c in after)
            assert sorted({c[4] for c in before}-{0})==json.loads(parents_json)
            assert all(p<eid for p in json.loads(parents_json))
            aa = [a for c in before for a in c[1]]
            bb = [a for c in after for a in c[1]]
            assert len(aa)==len(set(aa)) and len(bb)==len(set(bb)) and set(aa)==set(bb)
            assert sum((elements(c[0]) for c in before),Counter())==sum((elements(c[0]) for c in after),Counter())
            ac,bc = Counter(c[3] for c in before),Counter(c[3] for c in after)
            common=ac&bc
            ac-=common
            bc-=common
            assert eq==(side(ac)+' -> '+side(bc) if ac or bc else None)
            for cid,c in zip(before_ids,before):
                assert all(atom_owner[a]==cid for a in c[1])
                del live[cid]
            for cid,c in zip(after_ids,after):
                live[cid]=new.pop(cid)
                for a in c[1]:
                    atom_owner[a]=cid
            total_events+=1
        assert not new and set(atom_owner)==initial_atoms
        waters = {cid:c for cid,c in live.items() if c[3]=='H2O'}
        expected = {cid for cid,c in waters.items() if c[5]==frame and frame>0}
        water_rows = list(wg[1]) if wg and wg[0]==frame else []
        if wg and wg[0]==frame:
            wg = next(water_groups,None)
        assert {r[2] for r in water_rows}==expected
        for wid,f,cid,event,aa,oxygen,first_all,first_x,line in water_rows:
            c=live[cid]
            assert c[4]==event and tuple(json.loads(aa))==c[1]
            assert first_all==int(not(set(c[1])&seen))
            assert first_x==int(oxygen not in seen)
            assert oxygen in c[1]
            observed['water_component_entries']+=1
            observed['all_three_first_use']+=first_all
            observed['first_X_oxygen_use']+=first_x
            observed['recycling_or_exchange_entries']+=not first_all
            observed['net_water_ledger_entries']+=line is not None
        seen.update(a for c in waters.values() for a in c[1])
    assert cg is None and eg is None and wg is None
    assert observed==Counter(metadata['counts']) and total_events==metadata['events']
    old=json.loads((HERE/f'complete_chains_{material}_{seed}.json').read_text())
    matched=0
    for chain in old['chains']:
        candidates=db.execute('SELECT event,atoms FROM water_entries WHERE frame=?',(chain['frame'],)).fetchall()
        root=next(e for e,aa in candidates if json.loads(aa)==chain['target_atoms'])
        actual={(r[1],canonical(db,json.loads(r[2])),canonical(db,json.loads(r[3]))) for r in ancestors(db,root)}
        def old_key(ids):
            return tuple(sorted((old['components'][i]['graph'],tuple(old['components'][i]['atoms']),tuple(old['components'][i]['bonds'])) for i in ids))
        expected={(r['frame'],old_key(r['before']),old_key(r['after'])) for r in chain['events']}
        assert actual==expected, (chain['id'],len(actual),len(expected))
        matched+=1
    # Quantify a genuinely late full-reactant ancestry, without serializing it
    # once for every water recrossing. UNION memoizes shared ancestors.
    latest=db.execute('SELECT id,event,frame FROM water_entries WHERE first_oxygen=1 ORDER BY frame DESC,id DESC LIMIT 1').fetchone()
    late_events=ancestors(db,latest[1])
    result=dict(material=material,seed=seed,validated_frames=10001,
        last_traced_frame=10000,validated_events=total_events,validated_water_entries=observed['water_component_entries'],
        old_expanded_chains_exactly_matched=matched,
        latest_first_oxygen_water_id=latest[0],latest_first_oxygen_frame=latest[2],
        latest_first_oxygen_full_ancestor_events=len(late_events),
        database_sha256=digest(path),all_checks_passed=True)
    db.close()
    (HERE/f'full_dag_validation_{material}_{seed}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return result


def main():
    jobs=[(m,s) for m in MATERIALS for s in SEEDS]
    # A database file may exist while its producer is still writing it.
    # Completion manifests, not file existence, gate independent readers.
    assert all((HERE/f'full_dag_{m}_{s}.summary.json').is_file() for m,s in jobs), 'Finish all DAG builds before validation'
    results, pending=[],[]
    for m,s in jobs:
        saved=HERE/f'full_dag_validation_{m}_{s}.json'
        if saved.is_file():
            result=json.loads(saved.read_text())
            if result['all_checks_passed'] and result['database_sha256']==digest(HERE/f'full_dag_{m}_{s}.sqlite'):
                results.append(result)
                continue
        pending.append((m,s))
    with ProcessPoolExecutor(max_workers=3) as pool:
        results.extend(pool.map(validate,pending))
    results.sort(key=lambda r:(MATERIALS.index(r['material']),r['seed']))
    (HERE/'full_dag_validation.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()