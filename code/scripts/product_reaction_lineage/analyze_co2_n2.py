"""Read-only nine-run target census; target-atom spines, not inferred mechanisms."""
import csv
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from lineage_paths import ANALYSIS_DIR

HERE = ANALYSIS_DIR
ROOT = HERE.parents[1]
RUN = ROOT / 'runtime/reacnet/ft_iter7/reacnet-si01-10fs'
MANIFEST = json.loads((RUN / 'run_manifest.json').read_text())
STRUCTURES = yaml.safe_load((ROOT / 'manifests/structures_manifest.yaml').read_text())
TARGETS = ('CO2', 'N2')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(name, data):
    (HERE / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def write_csv(name, rows):
    if not rows:
        return
    with (HERE / name).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def connect(path):
    # Network-mounted SQLite random reads are very slow. The source is only read;
    # deserialize into RAM and prohibit SQL writes there as well.
    db = sqlite3.connect(':memory:')
    db.deserialize(path.read_bytes())
    db.execute('PRAGMA query_only=ON')
    return db


def frame_read(f):
    assert f.readline().strip() == 'ITEM: TIMESTEP'
    step = int(f.readline())
    assert f.readline().strip() == 'ITEM: NUMBER OF ATOMS'
    n = int(f.readline())
    box_header = f.readline()
    bounds = [list(map(float, f.readline().split())) for _ in range(3)]
    xy, xz, yz = (bounds[0][2], bounds[1][2], bounds[2][2]) if 'xy' in box_header else (0., 0., 0.)
    xlo = bounds[0][0] - min(0., xy, xz, xy + xz)
    xhi = bounds[0][1] - max(0., xy, xz, xy + xz)
    ylo = bounds[1][0] - min(0., yz)
    yhi = bounds[1][1] - max(0., yz)
    cell = np.array([[xhi-xlo, 0, 0], [xy, yhi-ylo, 0], [xz, yz, bounds[2][1]-bounds[2][0]]])
    cols = f.readline().split()[2:]
    assert all(k in cols for k in ('id', 'type', 'x', 'y', 'z'))
    rows = {}
    for _ in range(n):
        r = dict(zip(cols, f.readline().split()))
        rows[int(r['id'])-1] = (int(r['type']), np.array([float(r[k]) for k in ('x', 'y', 'z')]))
    return step // 100, cell, rows


def topology(atoms, bonds, elements, target):
    aa = set(atoms)
    edges = []
    for bond in bonds:
        a, b, order = map(int, bond.split('-'))
        assert a in aa and b in aa and a != b
        edges.append((a, b))
    if target == 'N2':
        return len(aa) == 2 and Counter(elements[a] for a in aa) == {'N': 2} and len(edges) == 1
    carbon = [a for a in aa if elements[a] == 'C']
    return (len(aa) == 3 and Counter(elements[a] for a in aa) == {'C': 1, 'O': 2}
            and len(edges) == 2 and len(set(tuple(sorted(e)) for e in edges)) == 2
            and all(carbon[0] in e for e in edges))


def side(counter):
    return ' + '.join((str(n)+' ' if n != 1 else '')+s for s, n in sorted(counter.items()) if n)


def census():
    summaries, all_entries, classes, provenance = [], [], Counter(), []
    for rec in MANIFEST['records']:
        if rec['temperature_K'] != 1666:
            continue
        mat, seed = rec['material'], rec['seed']
        dbpath = HERE / f'full_dag_{mat}_{seed}.sqlite'
        if not dbpath.exists():
            continue
        print('Census', mat, seed, flush=True)
        before_hash = digest(dbpath)
        db = connect(dbpath)
        with Path(rec['trajectory']['path']).open() as f:
            frame, _, raw = frame_read(f)
        assert frame == 0
        types = STRUCTURES['materials'][mat]['elements_by_lammps_type']
        elements = {a: types[v[0]-1] for a, v in raw.items()}
        sources = {a: (initial, source, unit) for a, initial, source, unit in db.execute('SELECT * FROM sources')}
        selected = {}
        rejected = Counter()
        graphnames = defaultdict(set)
        for cid, graph, atoms, bonds, target, producer, birth in db.execute("SELECT * FROM components WHERE formula IN ('CO2','N2')"):
            atoms, bonds = json.loads(atoms), json.loads(bonds)
            if not topology(atoms, bonds, elements, target):
                rejected[target] += 1
                continue
            graphnames[target].add(graph)
            selected[cid] = dict(material=mat, seed=seed, target=target, component=cid,
                graph=graph, atoms=';'.join(map(str, atoms)), birth_frame=birth,
                producer=producer, death_frame=None, censored=True,
                atom_sources=';'.join(f'{a}:{sources[a][1]}:{sources[a][2]}' for a in atoms))
        for eid, frame, before in db.execute('SELECT id,frame,before_ids FROM events'):
            for cid in json.loads(before):
                if cid in selected:
                    assert selected[cid]['death_frame'] is None
                    selected[cid]['death_frame'] = frame
                    selected[cid]['censored'] = False
        stocks = {t: np.zeros(10001, dtype=int) for t in TARGETS}
        for row in selected.values():
            birth, death = row['birth_frame'], row['death_frame']
            row['birth_ps'] = birth * .01
            row['residence_fs'] = ((10000 if death is None else death)-birth)*10
            stocks[row['target']][birth:10001 if death is None else death] += 1
            if row['producer']:
                before, after, eq = db.execute('SELECT before_ids,after_ids,equation FROM events WHERE id=?', (row['producer'],)).fetchone()
                b = Counter(db.execute('SELECT formula FROM components WHERE id=?', (c,)).fetchone()[0] for c in json.loads(before))
                a = Counter(db.execute('SELECT formula FROM components WHERE id=?', (c,)).fetchone()[0] for c in json.loads(after))
                row['direct_equation'] = eq or '(formula-silent topology change)'
                row['net_target_change'] = a[row['target']]-b[row['target']]
            else:
                row['direct_equation'], row['net_target_change'] = '(initial)', 0
            classes[(mat, seed, row['target'], row['direct_equation'], row['net_target_change'])] += 1
        species = RUN / rec['sidecars']['species']['path']
        species_hash = digest(species)
        assert species_hash == rec['sidecars']['species']['sha256']
        mismatches = []
        frames = 0
        with species.open() as f:
            for line in f:
                tok = line.split()
                assert tok[0] == 'Timestep' and int(tok[1][:-1]) == frames*100
                count = Counter()
                for graph, n in zip(tok[2::2], tok[3::2]):
                    es = Counter(re.findall(r'\[([A-Z][a-z]?)', graph))
                    if es == {'C': 1, 'O': 2}:
                        count['CO2'] += int(n)
                    elif es == {'N': 2}:
                        count['N2'] += int(n)
                for t in TARGETS:
                    if count[t] != stocks[t][frames]:
                        mismatches.append((frames, t, count[t], int(stocks[t][frames])))
                frames += 1
        assert frames == 10001 and not mismatches, mismatches[:10]
        for t in TARGETS:
            rr = [r for r in selected.values() if r['target'] == t]
            lifetimes = [r['residence_fs'] for r in rr]
            summaries.append(dict(material=mat, seed=seed, target=t, status='OBSERVED' if rr else 'NOT OBSERVED',
                component_entries=len(rr), distinct_atom_sets=len({r['atoms'] for r in rr}),
                final_stock=int(stocks[t][-1]), entries_ge_500fs=sum(x >= 500 for x in lifetimes),
                median_residence_fs=float(np.median(lifetimes)) if lifetimes else None,
                max_residence_fs=max(lifetimes, default=None), censored_entries=sum(r['censored'] for r in rr),
                graph_identities=sorted(graphnames[t]), rejected_formula_only=rejected[t],
                species_frames_verified=frames, species_mismatches=0))
        all_entries.extend(selected.values())
        db.close()
        after_hash = digest(dbpath)
        assert before_hash == after_hash
        provenance.append(dict(material=mat, seed=seed, database=str(dbpath), database_sha256=before_hash,
            database_unchanged=True, species=str(species), species_sha256=species_hash,
            trajectory=rec['trajectory'], trajectory_hash_status='manifest hash; sparse coordinates read, not rehashed',
            timeline_sha256=json.loads((HERE/f'full_dag_{mat}_{seed}.summary.json').read_text())['timeline_sha256']))
    assert len(provenance) == 9
    write_csv('co2_n2_census.csv', all_entries)
    write_csv('co2_n2_summary.csv', summaries)
    write_csv('co2_n2_direct_classes.csv', [dict(material=k[0], seed=k[1], target=k[2], equation=k[3], net_target_change=k[4], entry_count=n) for k, n in sorted(classes.items())])
    write_json('co2_n2_census.audit.json', dict(summary=summaries, provenance=provenance,
        scope='Nine 1666 K trajectories; 0–100 ps, 10 fs snapshots. Entries are component occurrences, NOT yields or pathway counts.',
        lifetime='Birth to first consumption; surviving final components right-censored at 100 ps. 500 fs diagnostic, never exclusion.',
        structures_manifest_sha256=digest(ROOT/'manifests/structures_manifest.yaml'), run_manifest_sha256=digest(RUN/'run_manifest.json')))
    return all_entries, summaries


def trace(row):
    dbpath = HERE / f"full_dag_{row['material']}_{row['seed']}.sqlite"
    db = connect(dbpath)

    @lru_cache(None)
    def comp(cid):
        r = db.execute('SELECT * FROM components WHERE id=?', (cid,)).fetchone()
        return dict(id=r[0], graph=r[1], atoms=json.loads(r[2]), bonds=json.loads(r[3]), formula=r[4], producer=r[5], born_frame=r[6])

    @lru_cache(None)
    def event(eid):
        r = db.execute('SELECT id,frame,before_ids,after_ids FROM events WHERE id=?', (eid,)).fetchone()
        return dict(id=r[0], frame=r[1], before=json.loads(r[2]), after=json.loads(r[3]))

    atom_paths = []
    ids = set()
    for atom in map(int, row['atoms'].split(';')):
        cid = row['component']
        path = []
        while True:
            c = comp(cid)
            assert atom in c['atoms']
            path.append(cid)
            if not c['producer']:
                break
            e = event(c['producer'])
            ids.add(e['id'])
            owners = [b for b in e['before'] if atom in comp(b)['atoms']]
            assert len(owners) == 1
            cid = owners[0]
        src = db.execute('SELECT initial_component,source,source_unit FROM sources WHERE atom=?', (atom,)).fetchone()
        assert cid == src[0] and comp(cid)['born_frame'] == 0
        atom_paths.append(dict(atom=atom, element=None, source=src[1], source_unit=src[2], initial_component=cid,
            initial_formula=comp(cid)['formula'], component_path=list(reversed(path))))
    events = sorted((event(eid) for eid in ids), key=lambda e: (e['frame'], e['id']))
    def identity(cid):
        c = comp(cid)
        return (c['graph'], tuple(c['atoms']), tuple(c['bonds']))
    def balance(left, right):
        a = Counter(a for cid, n in left.items() for a in comp(cid)['atoms'] for _ in range(n))
        b = Counter(a for cid, n in right.items() for a in comp(cid)['atoms'] for _ in range(n))
        assert a == b
    for e in events:
        balance(Counter(e['before']), Counter(e['after']))
    # Exact full atom/bond/graph state restoration only; never formula-only H deletion.
    delta, stack, keys, seen, cycles = Counter(), [], [frozenset()], {frozenset(): 0}, []
    for e in events:
        delta.update(identity(c) for c in e['after'])
        delta.subtract(identity(c) for c in e['before'])
        key = frozenset((i, n) for i, n in delta.items() if n)
        if key in seen:
            n = seen[key]
            cycles.append([x['id'] for x in stack[n:]]+[e['id']])
            stack = stack[:n]
            for old in keys[n+1:]:
                seen.pop(old)
            keys = keys[:n+1]
        else:
            stack.append(e)
            keys.append(key)
            seen[key] = len(stack)
    # Compose connected event clusters via occurrence IDs, with <=50 fs total span.
    # Use original events: removed excursions have distinct occurrence endpoints;
    # do not silently equate those occurrence IDs in any net balance.
    clusters = []
    for e in events:
        if clusters and e['frame']-clusters[-1][0]['frame'] <= 5 and set(e['before']) & {c for x in clusters[-1] for c in x['after']}:
            clusters[-1].append(e)
        else:
            clusters.append([e])
    def compose(es):
        left = Counter(c for e in es for c in e['before'])
        right = Counter(c for e in es for c in e['after'])
        common = left & right
        left -= common
        right -= common
        balance(left, right)
        a = Counter()
        b = Counter()
        for cid, n in left.items():
            a[comp(cid)['formula']] += n
        for cid, n in right.items():
            b[comp(cid)['formula']] += n
        equal = a & b
        aa, bb = a-equal, b-equal
        return dict(event_ids=[e['id'] for e in es], start_frame=es[0]['frame'], end_frame=es[-1]['frame'],
            before_occurrences=dict(left), after_occurrences=dict(right), cancelled_occurrences=dict(common),
            equation=side(aa)+' -> '+side(bb) if aa or bb else '(formula-silent; atom/bond changes retained)',
            full_equation=side(a)+' -> '+side(b))
    out = dict(target=row, atom_paths=atom_paths, events=events,
        exact_closed_excursions=cycles, retained_event_ids=[e['id'] for e in stack],
        connected_50fs_net_clusters=[compose(es) for es in clusters],
        full_target_spine_net=compose(events),
        scope='Every target atom traced to frame 0. Full partners retained in events/DB, but their remote ancestries are not expanded. NET equations are not elementary steps; external inputs may enter at later times.')
    used = {cid for e in events for cid in e['before']+e['after']}
    used.update(p['initial_component'] for p in atom_paths)
    out['components'] = {cid: comp(cid) for cid in sorted(used)}
    db.close()
    return out


def geometries(examples):
    groups = defaultdict(list)
    for ex in examples:
        groups[(ex['target']['material'], ex['target']['seed'])].append(ex)
    for (mat, seed), exs in groups.items():
        rec = next(r for r in MANIFEST['records'] if r['material'] == mat and r['seed'] == seed and r['temperature_K'] == 1666)
        requests = defaultdict(list)
        for ex in exs:
            r = ex['target']
            birth = r['birth_frame']
            last = 10000 if r['death_frame'] is None else r['death_frame']-1
            ex['geometry_requested_frames'] = sorted({min(birth+offset, last) for offset in list(range(0,51,5))+[100,200]} | {last})
            for frame in ex['geometry_requested_frames']:
                requests[frame].append(ex)
            ex['geometry'] = []
        print('Geometry', mat, seed, sorted(requests), flush=True)
        types = STRUCTURES['materials'][mat]['elements_by_lammps_type']
        # Sequential header scan, parse coordinates only for requested sparse frames.
        with Path(rec['trajectory']['path']).open() as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                assert line.strip() == 'ITEM: TIMESTEP'
                frame = int(f.readline())//100
                if frame > max(requests):
                    break
                if frame not in requests:
                    assert f.readline().strip() == 'ITEM: NUMBER OF ATOMS'
                    n = int(f.readline())
                    for _ in range(n+5):
                        f.readline()
                    continue
                f.seek(pos)
                frame, cell, raw = frame_read(f)
                inv = np.linalg.inv(cell)
                def vec(a, b):
                    frac = (raw[b][1]-raw[a][1]) @ inv
                    # Enumerate adjacent lattice vectors for triclinic minimum image.
                    frac -= np.rint(frac)
                    candidates = [(frac+np.array([i,j,k])) @ cell for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1)]
                    return min(candidates, key=np.linalg.norm)
                for ex in requests[frame]:
                    atoms = list(map(int, ex['target']['atoms'].split(';')))
                    for p in ex['atom_paths']:
                        p['element'] = types[raw[p['atom']][0]-1]
                    g = dict(frame=frame, time_ps=frame*.01, atoms_zero_based=atoms)
                    if ex['target']['target'] == 'CO2':
                        c = next(a for a in atoms if types[raw[a][0]-1] == 'C')
                        oo = [a for a in atoms if types[raw[a][0]-1] == 'O']
                        v, w = (vec(c,o) for o in oo)
                        g.update(carbon=c, oxygens=oo, CO_distances_A=[float(np.linalg.norm(v)), float(np.linalg.norm(w))],
                            OCO_angle_deg=float(np.degrees(np.arccos(np.clip(np.dot(v,w)/np.linalg.norm(v)/np.linalg.norm(w), -1, 1)))))
                    else:
                        g['NN_distance_A'] = float(np.linalg.norm(vec(*atoms)))
                    ex['geometry'].append(g)
        assert all([g['frame'] for g in ex['geometry']] == ex['geometry_requested_frames'] for ex in exs)


def main():
    entries, summaries = census()
    examples = []
    for mat in ('DAP-2', 'PAP-2', 'PAP-H2'):
        for target in TARGETS:
            rows = [r for r in entries if r['material'] == mat and r['target'] == target]
            if not rows:
                continue
            strong = [r for r in rows if r['residence_fs'] >= 500]
            # Earliest persistent example; if absent, longest observed short example.
            row = min(strong, key=lambda r: (r['birth_frame'], r['seed'])) if strong else max(rows, key=lambda r: r['residence_fs'])
            print('Trace', mat, target, row['seed'], row['birth_ps'], row['residence_fs'], flush=True)
            examples.append(trace(row))
    geometries(examples)
    for ex in examples:
        r = ex['target']
        write_json(f"co2_n2_example_{r['material']}_{r['target']}.audit.json", ex)
    write_json('co2_n2_examples.index.json', [dict(target=e['target'], atom_sources=e['atom_paths'], geometry=e['geometry'],
        raw_event_count=len(e['events']), exact_excursion_count=len(e['exact_closed_excursions']),
        retained_event_count=len(e['retained_event_ids']), net_cluster_count=len(e['connected_50fs_net_clusters']),
        last_cluster=e['connected_50fs_net_clusters'][-1], full_target_spine_net=e['full_target_spine_net']) for e in examples])
    print('Completed nine-run census and', len(examples), 'source-traced geometry examples', flush=True)


if __name__ == '__main__':
    main()