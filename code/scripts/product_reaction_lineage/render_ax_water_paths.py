"""All first-X waters: exact A-H/A-H/X-O occurrence-lineage union, not full DAG expansion.

Run with no arguments to render, then --validate to independently rewalk the
persisted index and parse every equation in every primary document.
"""
import argparse
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache

from complete_water_chains import HERE, MATERIALS, SEEDS
from finalize_full_water_coverage import formula_side
from full_water_inventory import digest
from render_formula_only import atoms, latex
from validate_full_water_dag import connect
from verify_existing import side


def packed(value):
    return json.dumps(value, separators=(',', ':'))


def signature(sequence):
    return hashlib.sha256(packed(sequence).encode()).hexdigest()


def load(material, seed):
    path = HERE / f'full_dag_{material}_{seed}.sqlite'
    assert path.with_suffix('.summary.json').is_file()
    db = connect(path)
    components = [None] * (db.execute('SELECT max(id) FROM components').fetchone()[0] + 1)
    for cid, aa, producer, born, formula in db.execute(
            'SELECT id,atoms,producer,born_frame,formula FROM components'):
        components[cid] = (tuple(json.loads(aa)), producer, born, formula)
    events = [None] * (db.execute('SELECT max(id) FROM events').fetchone()[0] + 1)
    for eid, frame, before, after, equation in db.execute(
            'SELECT id,frame,before_ids,after_ids,equation FROM events'):
        events[eid] = (frame, tuple(json.loads(before)), tuple(json.loads(after)), equation)
    sources = {a: (c, s, u) for a, c, s, u in db.execute('SELECT * FROM sources')}
    waters = {r[0]: r[1:] for r in db.execute(
        'SELECT id,frame,component,event,atoms,oxygen,first_all,first_oxygen,ledger_line '
        'FROM water_entries WHERE first_oxygen=1 ORDER BY id')}
    assert len(waters) == db.execute('SELECT count(*) FROM first_water_paths WHERE first_oxygen=1').fetchone()[0]
    db.close()
    return path, components, events, sources, waters


def checker(components, events):
    @cache
    def check(eid):
        frame, before, after, equation = events[eid]
        left = [a for cid in before for a in components[cid][0]]
        right = [a for cid in after for a in components[cid][0]]
        assert len(left) == len(set(left)) and sorted(left) == sorted(right)
        assert all(components[c][2] < frame for c in before)
        assert all(components[c][1:3] == (eid, frame) for c in after)
        a = Counter(components[c][3] for c in before)
        b = Counter(components[c][3] for c in after)
        common = a & b
        a -= common
        b -= common
        assert equation == (side(a) + ' -> ' + side(b) if a or b else None)
        if equation:
            a, b = equation.split(' -> ')
            assert atoms(a) == atoms(b)
        return True
    return check


def render(material):
    families, records = {}, []
    database_hashes = {}
    totals = Counter()
    for seed in SEEDS:
        path, components, events, sources, waters = load(material, seed)
        database_hashes[path.name] = digest(path)
        check = checker(components, events)
        for wid, (frame, target, root, aa, oxygen, fresh, first_x, ledger) in waters.items():
            aa = json.loads(aa)
            assert tuple(aa) == components[target][0] and components[target][3] == 'H2O'
            assert components[target][1:3] == (root, frame)
            assert sorted(sources[a][1] for a in aa) == ['A', 'A', 'X']
            assert sources[oxygen][1] == 'X' and oxygen in aa
            branches, union = [], set()
            for atom in aa:
                cid, cids, eids = target, [target], []
                while components[cid][1]:
                    eid = components[cid][1]
                    check(eid)
                    assert cid in events[eid][2] and atom in components[cid][0]
                    previous = [c for c in events[eid][1] if atom in components[c][0]]
                    assert len(previous) == 1
                    cid = previous[0]
                    assert components[cid][1] < eid
                    cids.append(cid)
                    eids.append(eid)
                initial, source, unit = sources[atom]
                assert cid == initial and components[cid][2] == 0
                assert atom in components[cid][0]
                cids.reverse()
                eids.reverse()
                union.update(eids)
                branches.append(dict(atom=atom, source=source, source_unit=unit,
                    initial_component=initial, component_path=cids, event_path=eids))
            ordered = sorted(union, key=lambda e: (events[e][0], e))
            assert ordered[-1] == root
            sequence = tuple(events[e][3] for e in ordered if events[e][3])
            assert sequence
            if sequence not in families:
                families[sequence] = dict(formula_family=signature(sequence), instances=0)
            family = families[sequence]
            family['instances'] += 1
            records.append(dict(material=material, seed=seed, database=path.name,
                water_id=wid, frame=frame, time_ps=frame * .01, target_component=target,
                target_atoms=aa, oxygen=oxygen, first_all=bool(fresh), first_oxygen=bool(first_x),
                ledger_line=ledger, full_ancestry_root_event=root, atom_paths=branches,
                union_event_ids=ordered, formula_silent_event_ids=[e for e in ordered if not events[e][3]],
                formula_family=family['formula_family']))
            totals.update(targets=1, branches=3, union_event_instances=len(ordered),
                branch_event_links=sum(len(b['event_path']) for b in branches),
                equation_instances=len(sequence), formula_silent_event_instances=len(ordered)-len(sequence))
        print(material, seed, 'traced', len(waters), 'targets', flush=True)
        check.cache_clear()
        del components, events, sources, waters, check
    output = HERE / f'{material}.AX_water_paths.md'
    catalog = []
    with output.open('w') as f:
        for number, sequence in enumerate(sorted(families, key=lambda s: (len(s), s)), 1):
            family = families[sequence]
            family['block'] = number
            rows = [latex(a) + r' &\longrightarrow ' + latex(b)
                    for a, b in (eq.split(' -> ') for eq in sequence)]
            f.write('$$\n\\begin{aligned}\n' + ' \\\\\n'.join(rows) + '\n\\end{aligned}\n$$\n\n')
            catalog.append(dict(**family, equations=len(sequence)))
    by_hash = {v['formula_family']: v for v in families.values()}
    assert len(by_hash) == len(families), 'Hash collision; exact tuples, not hashes, define grouping'
    index = HERE / f'{material}.AX_water_path_index.jsonl.gz'
    with gzip.open(index, 'wt') as f:
        for r in records:
            r.update(display_file=output.name, block=by_hash[r['formula_family']]['block'])
            f.write(packed(r) + '\n')
    report = dict(material=material, **totals, blocks=len(families),
        equations=sum(len(s) for s in families), display_file=output.name,
        display_bytes=output.stat().st_size, display_sha256=digest(output),
        index_file=index.name, index_bytes=index.stat().st_size, index_sha256=digest(index),
        database_sha256=database_hashes, families=catalog)
    (HERE / f'{material}.AX_render_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(packed({k: v for k, v in report.items() if k not in ('families', 'database_sha256')}), flush=True)
    return {k: v for k, v in report.items() if k != 'families'}


def read_blocks(path):
    """Strict equation-only grammar; reconstruct formulas independently of renderer."""
    with path.open() as f:
        while True:
            line = f.readline()
            if not line:
                return
            assert line == '$$\n'
            assert f.readline() == '\\begin{aligned}\n'
            sequence = []
            last = False
            for line in f:
                if line == '\\end{aligned}\n':
                    break
                assert not last
                text = line.rstrip('\n')
                last = not text.endswith(' \\\\')
                if not last:
                    text = text[:-3]
                a, b = map(formula_side, text.split(r' &\longrightarrow '))
                assert atoms(a) == atoms(b)
                sequence.append(a + ' -> ' + b)
            assert sequence and last
            assert f.readline() == '$$\n'
            assert f.readline() in ('\n', '')
            yield tuple(sequence)


def validate(material):
    report = json.loads((HERE / f'{material}.AX_render_summary.json').read_text())
    assert digest(HERE / report['display_file']) == report['display_sha256']
    assert digest(HERE / report['index_file']) == report['index_sha256']
    sequences = list(read_blocks(HERE / report['display_file']))
    assert len(sequences) == len(set(sequences)) == report['blocks']
    assert [len(s) for s in sequences] == sorted(len(s) for s in sequences)
    assert sum(map(len, sequences)) == report['equations']
    records = {s: [] for s in SEEDS}
    with gzip.open(HERE / report['index_file'], 'rt') as f:
        for line in f:
            r = json.loads(line)
            assert r['material'] == material and r['display_file'] == report['display_file']
            records[r['seed']].append(r)
    counts, family_counts = Counter(), Counter()
    for seed in SEEDS:
        path, components, events, sources, waters = load(material, seed)
        assert digest(path) == report['database_sha256'][path.name]
        census = {(r['frame'], tuple(r['target_atoms'])): r for r in json.loads(
            (HERE / f'full_inventory_{material}_{seed}.json').read_text())['selected']
            if r['first_X_oxygen_use']}
        check = checker(components, events)
        for r in records[seed]:
            frame, target, root, aa, oxygen, fresh, first_x, ledger = waters.pop(r['water_id'])
            aa = json.loads(aa)
            assert (frame, target, root, aa, oxygen, bool(fresh), bool(first_x), ledger) == (
                r['frame'], r['target_component'], r['full_ancestry_root_event'], r['target_atoms'],
                r['oxygen'], r['first_all'], r['first_oxygen'], r['ledger_line'])
            assert r['database'] == path.name and r['time_ps'] == frame * .01
            raw = census.pop((frame, tuple(aa)))
            assert raw['all_three_first_use'] == bool(fresh) and raw.get('ledger_line') == ledger
            assert components[target] == (tuple(aa), root, frame, 'H2O')
            assert sorted(b['source'] for b in r['atom_paths']) == ['A', 'A', 'X']
            assert sorted(b['atom'] for b in r['atom_paths']) == sorted(aa)
            assert sources[oxygen][1] == 'X'
            union = set()
            for branch, origin in zip(r['atom_paths'], raw['initial_sources']):
                atom = branch['atom']
                initial, source, unit = sources[atom]
                assert (branch['initial_component'], branch['source'], branch['source_unit']) == (initial, source, unit)
                assert (source, unit) == (origin['source'], origin['unit'])
                cp, ep = branch['component_path'], branch['event_path']
                assert len(cp) == len(ep) + 1 and cp[0] == initial and cp[-1] == target
                assert components[initial][1:3] == (0, 0)
                cursor = target
                # Rewalk every producer backwards; no omitted, bypassed or extra links.
                for position in range(len(ep)-1, -1, -1):
                    eid = ep[position]
                    assert cursor == cp[position+1] and components[cursor][1] == eid
                    check(eid)
                    assert cursor in events[eid][2]
                    owners = [c for c in events[eid][1] if atom in components[c][0]]
                    assert owners == [cp[position]] and atom in components[cursor][0]
                    cursor = owners[0]
                    assert components[cursor][1] < eid
                assert cursor == initial and atom in components[initial][0]
                union.update(ep)
                counts['branch_event_links'] += len(ep)
            ordered = sorted(union, key=lambda e: (events[e][0], e))
            assert ordered == r['union_event_ids'] and ordered[-1] == root
            assert r['formula_silent_event_ids'] == [e for e in ordered if not events[e][3]]
            sequence = tuple(events[e][3] for e in ordered if events[e][3])
            assert sequence == sequences[r['block']-1] and signature(sequence) == r['formula_family']
            family_counts[r['block']] += 1
            counts.update(targets=1, branches=3, union_event_instances=len(ordered),
                equation_instances=len(sequence), formula_silent_event_instances=len(ordered)-len(sequence))
        assert not waters and not census
        counts['distinct_events_checked'] += check.cache_info().currsize
        check.cache_clear()
        del components, events, sources, waters, check
        print(material, seed, 'independently validated', flush=True)
    for key in ('targets', 'branches', 'branch_event_links', 'union_event_instances',
                'equation_instances', 'formula_silent_event_instances'):
        assert counts[key] == report[key]
    for family in report['families']:
        block = family['block']
        assert family_counts[block] == family['instances']
        assert signature(sequences[block-1]) == family['formula_family']
        assert len(sequences[block-1]) == family['equations']
    result = dict(material=material, **counts, blocks=len(sequences), equations=report['equations'],
        all_checks_passed=True, equation_only=True, exact_three_atom_links=True,
        all_sources_frame_zero_AAX=True, all_first_X_targets_covered=True,
        every_equation_matches_exact_union=True, display_bytes=report['display_bytes'],
        display_sha256=report['display_sha256'], index_sha256=report['index_sha256'])
    (HERE / f'{material}.AX_validation.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(validate if args.validate else render, MATERIALS))
    assert sum(r['targets'] for r in results) == 15595
    output = 'AX_validation.json' if args.validate else 'AX_render_summary.json'
    (HERE / output).write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2), flush=True)