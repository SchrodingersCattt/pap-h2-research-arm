"""HCl-only, immutable DAG analysis. All outputs remain beside this script."""
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
from rdkit import Chem
import analyze_co2_n2 as s

from lineage_paths import ANALYSIS_DIR

HERE = ANALYSIS_DIR
OUT = HERE / 'hcl_census'


def records():
    return [r for r in s.MANIFEST['records'] if r['temperature_K'] == 1666
            and (HERE / f"full_dag_{r['material']}_{r['seed']}.sqlite").exists()]


def census():
    OUT.mkdir(exist_ok=True)
    rows, summaries, provenance = [], [], []
    for rec in records():
        mat, seed = rec['material'], rec['seed']
        print('Census HCl', mat, seed, flush=True)
        path = HERE / f'full_dag_{mat}_{seed}.sqlite'
        checksum = s.digest(path)
        db = s.connect(path)
        with Path(rec['trajectory']['path']).open() as f:
            frame, _, raw = s.frame_read(f)
        assert frame == 0
        types = s.STRUCTURES['materials'][mat]['elements_by_lammps_type']
        elements = {a: types[v[0]-1] for a, v in raw.items()}
        sources = {a: (i, t, u) for a, i, t, u in db.execute('SELECT * FROM sources')}
        selected = {}
        for cid, graph, aa, bb, formula, producer, birth in db.execute("SELECT * FROM components WHERE formula IN ('HCl','ClH')"):
            aa, bb = json.loads(aa), json.loads(bb)
            assert Counter(elements[a] for a in aa) == {'H': 1, 'Cl': 1}
            assert len(bb) == 1 and set(map(int, bb[0].split('-')[:2])) == set(aa)
            h = next(a for a in aa if elements[a] == 'H')
            cl = next(a for a in aa if elements[a] == 'Cl')
            selected[cid] = dict(material=mat, seed=seed, target='HCl', component=cid,
                graph=graph, atoms=';'.join(map(str, sorted(aa))), hydrogen=h, chlorine=cl,
                H_source=sources[h][1], Cl_source=sources[cl][1],
                H_initial_component=sources[h][0], Cl_initial_component=sources[cl][0],
                H_source_unit=sources[h][2], Cl_source_unit=sources[cl][2],
                independent_initial_origins=sources[h][0] != sources[cl][0],
                producer=producer, birth_frame=birth, death_frame=None, censored=True)
        for eid, frame, before in db.execute('SELECT id,frame,before_ids FROM events'):
            for cid in json.loads(before):
                if cid in selected:
                    assert selected[cid]['death_frame'] is None
                    selected[cid].update(death_frame=frame, censored=False)
        stock = np.zeros(10001, dtype=int)
        seen = set()
        for row in sorted(selected.values(), key=lambda r: (r['birth_frame'], r['component'])):
            b, d = row['birth_frame'], row['death_frame']
            row.update(birth_ps=b*.01, residence_fs=((10000 if d is None else d)-b)*10,
                       first_pair_formation=row['atoms'] not in seen)
            seen.add(row['atoms'])
            stock[b:10001 if d is None else d] += 1
        species = s.RUN / rec['sidecars']['species']['path']
        sh = s.digest(species)
        assert sh == rec['sidecars']['species']['sha256']
        frames = 0
        with species.open() as f:
            for line in f:
                tok = line.split()
                assert int(tok[1][:-1]) == frames*100
                n = sum(int(n) for g, n in zip(tok[2::2], tok[3::2])
                        if Counter(re.findall(r'\[([A-Z][a-z]?)', g)) == {'H': 1, 'Cl': 1} and '.' not in g)
                assert n == stock[frames], (mat, seed, frames, n, stock[frames])
                frames += 1
        assert frames == 10001
        rr = list(selected.values())
        life = [r['residence_fs'] for r in rr]
        summary = dict(material=mat, seed=seed, entries=len(rr), distinct_pairs=len(seen),
            reentries=len(rr)-len(seen), end_stock=int(stock[-1]),
            entries_ge_500fs=sum(t >= 500 for t in life), censored=sum(r['censored'] for r in rr),
            median_residence_fs=float(np.median(life)) if life else None,
            min_residence_fs=min(life, default=None), max_residence_fs=max(life, default=None),
            H_from_A=sum(r['H_source'] == 'A' for r in rr),
            Cl_from_X=sum(r['Cl_source'] == 'X' for r in rr),
            independent_origins=sum(r['independent_initial_origins'] for r in rr),
            species_frames_verified=frames)
        summaries.append(summary)
        rows.extend(rr)
        db.close()
        assert s.digest(path) == checksum
        provenance.append(dict(material=mat, seed=seed, database=str(path), sha256=checksum,
            database_unchanged=True, species=str(species), species_sha256=sh,
            trajectory=rec['trajectory'], trajectory_hash_status='Manifest hash; not rehashed'))
    assert len(summaries) == 9
    s.write_csv('hcl_census/occurrences.csv', rows)
    s.write_csv('hcl_census/summary.csv', summaries)
    s.write_json('hcl_census/census.audit.json', dict(summary=summaries, provenance=provenance,
        definition='Exact connected H-Cl occurrences, all 10001 frames / 0–100 ps; final survivors right-censored. 500 fs is diagnostic, not census filtering. Pair uniqueness is per run.',
        run_manifest_sha256=s.digest(s.RUN/'run_manifest.json'),
        structures_manifest_sha256=s.digest(s.ROOT/'manifests/structures_manifest.yaml')))
    return rows


class Closure:
    def __init__(self, db):
        self.db = db
        self.comp = lru_cache(None)(self._comp)
        self.event = lru_cache(None)(self._event)

    def _comp(self, cid):
        x = self.db.execute('SELECT * FROM components WHERE id=?', (cid,)).fetchone()
        return dict(id=x[0], graph=x[1], atoms=json.loads(x[2]), bonds=json.loads(x[3]),
                    formula=x[4], producer=x[5], born_frame=x[6])

    def _event(self, eid):
        x = self.db.execute('SELECT id,frame,before_ids,after_ids FROM events WHERE id=?', (eid,)).fetchone()
        return dict(id=x[0], frame=x[1], before=json.loads(x[2]), after=json.loads(x[3]))

    def expand(self, targets, events=None):
        events = {} if events is None else events
        pending, visited = list(targets), set()
        while pending:
            cid = pending.pop()
            if cid in visited:
                continue
            visited.add(cid)
            producer = self.comp(cid)['producer']
            if producer and producer not in events:
                e = self.event(producer)
                events[producer] = e
                pending.extend(e['before'])
        return sorted(events.values(), key=lambda e: (e['frame'], e['id']))

    def compose(self, events):
        left = Counter(c for e in events for c in e['before'])
        right = Counter(c for e in events for c in e['after'])
        cancelled = left & right
        left -= cancelled
        right -= cancelled
        atoms = lambda side: Counter(a for c, n in side.items() for a in self.comp(c)['atoms'] for _ in range(n))
        assert atoms(left) == atoms(right)
        formula = lambda side: s.side(Counter(self.comp(c)['formula'] for c in side.elements()))
        return dict(event_ids=[e['id'] for e in events], frames=[events[0]['frame'], events[-1]['frame']],
                    before=dict(left), after=dict(right), cancelled_occurrences=dict(cancelled),
                    netformula=formula(left)+' -> '+formula(right), atom_balance=True)


def screen(rows):
    candidates = []
    for rec in records():
        mat, seed = rec['material'], rec['seed']
        db = s.connect(HERE/f'full_dag_{mat}_{seed}.sqlite')
        c = Closure(db)
        # Small explicitly documented earliest-entry screen, not a mechanism census.
        rr = sorted((r for r in rows if r['material'] == mat and r['seed'] == seed
                     and r['residence_fs'] > 500 and r['H_source'] == 'A' and r['Cl_source'] == 'X'),
                    key=lambda r: (r['birth_frame'], r['component']))[:12]
        for r in rr:
            es = c.expand([r['component']])
            net = c.compose(es)
            cand = dict(target=r, event_count=len(es), initial_count=len(net['before']),
                        final_count=len(net['after']), singleton_outputs=[cid for cid in net['after'] if len(c.comp(cid)['atoms']) == 1],
                        netformula=net['netformula'])
            candidates.append(cand)
        print('Screen', mat, seed, [(x['target']['birth_frame'], x['event_count'], x['initial_count'], len(x['singleton_outputs'])) for x in candidates if x['target']['material']==mat and x['target']['seed']==seed], flush=True)
        db.close()
    s.write_json('hcl_census/candidate_screen.json', candidates)
    return candidates


def recapture(c, es, target):
    """Close dangling H/Cl coproducts through real consumers, with all partners."""
    consumers = {}
    for eid, frame, before in c.db.execute('SELECT id,frame,before_ids FROM events'):
        for cid in json.loads(before):
            consumers[cid] = (eid, frame)
    added, blocked = [], []
    for iteration in range(100):
        net = c.compose(es)
        dangling = [cid for cid in net['after'] if c.comp(cid)['formula'] in ('H', 'Cl')]
        if not dangling:
            return es, added, []
        changed = False
        events = {e['id']: e for e in es}
        for cid in dangling:
            consumer = consumers.get(cid)
            if consumer is None or consumer[1] > target['birth_frame']+50:
                blocked.append(dict(component=cid, consumer=consumer, reason='No recapture within representative birth +500 fs'))
                continue
            e = c.event(consumer[0])
            if target['component'] in e['before']:
                blocked.append(dict(component=cid, consumer=consumer, reason='Would consume representative HCl'))
                continue
            if e['id'] not in events:
                old = set(events)
                events[e['id']] = e
                es = c.expand(e['before'], events)
                added.append(dict(singleton_component=cid, consumer_event=e['id'],
                                  singleton_formula=c.comp(cid)['formula'],
                                  added_events=sorted(set(events)-old)))
                changed = True
        if not changed:
            return es, added, blocked
    raise AssertionError('H recapture did not converge')


def routes():
    candidates = json.loads((OUT/'candidate_screen.json').read_text())
    for mat in ('DAP-2', 'PAP-2', 'PAP-H2'):
        chosen = min((x for x in candidates if x['target']['material'] == mat),
                     key=lambda x: (x['event_count'], x['target']['birth_frame'], x['target']['seed']))
        r = chosen['target']
        path = HERE/f"full_dag_{mat}_{r['seed']}.sqlite"
        checksum = s.digest(path)
        db = s.connect(path)
        c = Closure(db)
        original = c.expand([r['component']])
        es, additions, blocked = recapture(c, original, r)
        net = c.compose(es)
        print('Recaptured', mat, len(original), '->', len(es), 'events;', len(additions), 'H recaptures; blocked', blocked, flush=True)
        print(net['netformula'], flush=True)
        s.write_json(f'hcl_census/route_{mat}.work.json', dict(target=r, events=es,
            components={cid:c.comp(cid) for e in es for cid in e['before']+e['after']},
            original_ancestor_event_ids=[e['id'] for e in original], recapture_additions=additions,
            recapture_blocked=blocked, full_net=net,
            sources={a:dict(initial_component=i, source=t, source_unit=u) for a,i,t,u in db.execute('SELECT * FROM sources')},
            database=str(path), database_sha256=checksum))
        db.close()
        assert s.digest(path) == checksum


if __name__ == '__main__':
    import sys
    if '--routes' not in sys.argv:
        screen(census())
    else:
        routes()