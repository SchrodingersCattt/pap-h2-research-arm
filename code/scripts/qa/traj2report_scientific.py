"""Targeted real-data acceptance; no source/cache/H-census rewrites."""
import argparse
import gc
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib.traj2report.core import component, digest, read_db, require
from _lib.traj2report.terminal import packed, signature
from _lib.traj2report.chemical_report import chemical_export, validate_chemical_export


def test_h_bridge_is_not_organic_ring_and_h_evidence_is_retained():
    from _lib.traj2report.chemical import rings, center_state, actual_operators
    from _lib.traj2report.chemical_report import features
    symbols = {0: 'C', 1: 'N', 2: 'H'}
    before = dict(atoms=(0, 1, 2), bonds=((0, 1, 1), (0, 2, 1), (1, 2, 1)))
    after = dict(before, bonds=((0, 2, 1), (1, 2, 1)))
    assert rings([before], symbols, (0,)) == []
    state = center_state([before], symbols, (0,))
    assert state[1] == () and '[H]' in state[0]
    op = actual_operators([before], [after], symbols, (0,))
    assert op['changes'] == [('break', 'C-N', 1, True, False)]
    assert '开环C-N' not in features(dict(formula='CO2', key=dict(operators=[op])))
    unbridged = dict(before, bonds=((0, 1, 1), (1, 2, 1)))
    assert center_state([unbridged], symbols, (0,)) != state
    h_op = actual_operators([before], [unbridged], symbols, (0,))
    assert h_op['issues'] == [('MULTICENTER_DIRECT', 2)] and h_op['hflows']
    assert not any(change[-1] for change in h_op['changes'])
    assert before['bonds'] == ((0, 1, 1), (0, 2, 1), (1, 2, 1))


def test_full_heavy_cycle_with_pendant_h_has_exact_ring_edges():
    from _lib.traj2report.chemical import rings, center_state, actual_operators
    from _lib.traj2report.chemical_report import operator_words, state_words
    for element, pair in (('N', 'C-N'), ('C', 'C-C')):
        symbols = {**{i: 'C' for i in range(7)}, 4: element, 7: 'H'}
        edges = tuple((i, (i + 1) % 7, 1) for i in range(7))
        before = dict(atoms=tuple(symbols), bonds=edges + ((0, 7, 1),))
        after = dict(before, bonds=tuple(e for e in before['bonds'] if e[:2] != (3, 4)))
        found = rings([before], symbols, (0,))
        assert len(found) == 1 and set(found[0][0]) == set(range(7))
        assert found[0][1] == {tuple(sorted((a, b))) for a, b, _ in edges}
        assert center_state([before], symbols, (0,))[1] == (7,)
        assert rings([after], symbols, (0,)) == []
        assert center_state([after], symbols, (0,))[1] == ()
        op = actual_operators([before], [after], symbols, (0,), center_only=True)
        assert op['changes'] == [('break', pair, 1, False, True)]
        assert '重原子环上键；其他环可保留' in operator_words(op)
        assert '7元重原子环' in state_words(center_state([before], symbols, (0,)))


def test_heavy_ring_and_h_bridge_atom_permutations_are_invariant():
    from itertools import permutations
    from _lib.traj2report.chemical import rings, center_state, actual_operators
    # O must remain in the heavy graph; this is not a C/N-only graph.
    for symbols, bonds, size in (
        ({0: 'C', 1: 'N', 2: 'H'}, ((0, 1, 1), (1, 2, 1), (2, 0, 1)), ()),
        ({0: 'C', 1: 'N', 2: 'O', 3: 'H'}, ((0, 1, 1), (1, 2, 1), (2, 0, 1), (0, 3, 1)), (3,)),
    ):
        before = dict(atoms=tuple(symbols), bonds=bonds)
        after = dict(before, bonds=bonds[1:])
        state = center_state([before], symbols, (0,))
        op = actual_operators([before], [after], symbols, (0,))
        assert state[1] == size
        for ids in permutations([31 + 7 * i for i in symbols]):
            mapping = dict(zip(symbols, ids))
            sy = {mapping[a]: s for a, s in symbols.items()}
            def renamed(c):
                return dict(atoms=tuple(reversed(ids)), bonds=tuple(
                    (mapping[b], mapping[a], o) for a, b, o in reversed(c['bonds'])))
            rb, ra = renamed(before), renamed(after)
            assert center_state([rb], sy, (mapping[0],)) == state
            assert actual_operators([rb], [ra], sy, (mapping[0],)) == op
            rr = rings([rb], sy, (mapping[0],))
            assert tuple(sorted(len(c) for c, _ in rr)) == size
            assert all(sy[a] != 'H' for c, _ in rr for a in c)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def inventory(root):
    result = {}
    for path in sorted((root / 'runtime/chemical').glob('*.generation.sqlite')):
        with read_db(path) as db:
            cases = [json.loads(r[0]) for r in db.execute('select evidence from cases order by component')]
        result[path.name] = dict(final_selection_and_preparation_sha256=signature([
            (c['component'], c['formula'], c['preparation_route'], c['final_origins']) for c in cases]),
            first_skeleton_endpoints_sha256=signature([
                (c['component'], c['first_generation_component'], c['first_generation_event']) for c in cases]))
    return result


def snapshot(root):
    path = root / 'chemical/qa-inputs.json'
    require(not path.exists(), 'do not replace acceptance baseline')
    repo = root.parent.parent
    protected = json.loads((root / 'chemical/protected-inputs.json').read_text())
    require(all(digest(p) == h for p, h in protected.items()), 'old protected hash changed')
    for folder in ('manuscripts', 'figures'):
        for p in (repo / folder).rglob('*'):
            if p.is_file():
                protected[str(p.resolve())] = digest(p)
    for p in (root / 'runtime/chemical/export-acceptance').glob('*'):
        if p.is_file():
            protected[str(p.resolve())] = digest(p)
    save(path, dict(protected=protected, inventory=inventory(root)))
    print('Acceptance baseline:', len(protected), 'protected files', flush=True)


def n2_check(root, fixture=None):
    """Independent occurrence scan, without CenterView/nn_intervals/loop_erased."""
    rows, sample = [], None
    for bank in sorted((root / 'runtime/chemical').glob('*.generation.sqlite')):
        with read_db(bank) as db:
            md = dict(db.execute('select * from metadata'))
            cases = [json.loads(r[0]) for r in db.execute("select evidence from cases where json_extract(evidence,'$.formula')='N2'")]
        if not cases:
            continue
        run = bank.name.removesuffix('.generation.sqlite')
        selected = {a for c in cases for a in c['anchors']}
        history = defaultdict(list)
        with read_db(md['source']) as db:
            for row in db.execute('select * from components order by producer,id'):
                overlap = selected.intersection(json.loads(row[2]))
                for a in overlap:
                    history[a].append(row)
            frames = dict(db.execute('select id,frame from events'))
            for case in cases:
                anchors = set(case['anchors'])
                changes = defaultdict(dict)
                for a in anchors:
                    for row in history[a]:
                        changes[row[5]][a] = row
                current, connected, starts, failures, observations = {}, False, [], [], []
                for eid, replacements in sorted(changes.items()):
                    current.update(replacements)
                    comps = {row[0]: row for row in current.values()}
                    present = any({a, b} == anchors for row in comps.values() for a, b, _ in component(row)['bonds'])
                    if present != connected:
                        observations.append(dict(event=eid, frame=frames.get(eid, 0), connected=present))
                        if present:
                            starts.append(eid)
                        else:
                            failures.append(dict(formation_event=starts[-1], break_event=eid))
                    connected = present
                    if len(comps) == 1 and next(iter(comps.values()))[4] == 'N2':
                        first_cid = next(iter(comps))
                        release = eid
                        observations.append(dict(event=eid, frame=frames[eid], connected=present, independent_release=True))
                        break
                require(connected and starts, 'N2 release lacks connected interval')
                require(release == case['first_generation_event'] and first_cid == case['first_generation_component'], 'first independent release changed')
                require(case['first_nn_event'] == starts[0], 'first encounter metadata changed')
                if not fixture:
                    require(case['productive_nn_event'] == starts[-1], 'wrong productive interval')
                    require(starts[-1] in {t['event'] for t in case['transitions']}, 'productive connection not retained')
                    require([{k: f[k] for k in ('formation_event', 'break_event')} for f in case['failed_nn_attempts']] == failures,
                            'failed encounters omitted')
                    all_witness = {w['event'] for w in case['witness']}
                    require(set(changes) == all_witness, 'coupled/post-generation witness omitted')
                result = dict(run=run, final_component=case['component'], anchors=sorted(anchors),
                    first_encounter=starts[0], productive_connection=starts[-1], first_independent_release=release,
                    first_independent_component=first_cid,
                    first_encounter_ps=frames[starts[0]] / 100,
                    productive_connection_ps=frames[starts[-1]] / 100,
                    release_ps=frames[release] / 100,
                    failed_attempts=[dict(f, interval_fs=(frames[f['break_event']]-frames[f['formation_event']])*10) for f in failures],
                    all_final_N_from_A=all(o['role'] == 'A' for o in case['final_origins']),
                    A_units=len({o['unit'] for o in case['final_origins']}))
                require(result['all_final_N_from_A'], 'unexpected non-A final N')
                rows.append(result)
                if run == 'PAP-H2_26083103' and case['component'] == 593570:
                    eids = (94575, 94650, 141403, 175843)
                    events = [db.execute('select * from events where id=?', (eid,)).fetchone() for eid in eids]
                    cids = sorted({c for e in events for side in (2, 3) for c in json.loads(e[side])})
                    sample = dict(result, source=md['source'], source_sha256=digest(md['source']),
                        scope='Actual full boundaries of four events; compressed selected N-N bond changes through first release, not a synthetic complete DAG',
                        events=events, components=[db.execute('select * from components where id=?', (cid,)).fetchone() for cid in cids],
                        bond_observations=[dict(event=0, frame=0, connected=False)] + observations)
        del history
        gc.collect()
    if fixture:
        require(sample is not None and not fixture.exists(), 'fixture must be new and real')
        save(fixture, sample)
        print('Wrote actual compact event fixture', fixture, flush=True)
        return
    require(len(rows) == 59, 'wrong all-final N2 coverage')
    save(root / 'chemical/n2-productive-validation.json', dict(passed=True, cases=rows,
        productive_intervals_verified=len(rows), first_encounters_failed=sum(bool(r['failed_attempts']) for r in rows),
        ten_fs_first_intervals=sum(bool(r['failed_attempts']) and r['failed_attempts'][0]['interval_fs'] == 10 for r in rows),
        no_residence_cutoff=True, all_final_N_from_A=True, physical_events_deleted=0))
    print('Independently verified all', len(rows), 'productive N2 intervals', flush=True)


def exports(root):
    results = []
    for run, cid, format in [('PAP-2_26083101', 586473, 'formula'), ('PAP-H2_26083103', 593570, 'smiles')]:
        output = root / 'runtime/chemical/export-acceptance/v4-heavy-rings' / f'{run}_C{cid}.complete.{format}.md'
        if not output.exists():
            chemical_export(SimpleNamespace(output_root=str(root), run=run, component=cid, format=format, output=str(output)))
        results.append(validate_chemical_export(root, output))
        print('Semantic export accepted:', run, flush=True)
        gc.collect()
    save(root / 'chemical/export-validation.json', dict(passed=True, scope='two full member exports only', runs=results))


def finish(root, test_xml, all_test_xml=None):
    baseline = json.loads((root / 'chemical/qa-inputs.json').read_text())
    require(all(digest(p) == h for p, h in baseline['protected'].items()), 'protected source/manuscript/figure/old export changed')
    require(inventory(root) == baseline['inventory'], 'final selection/preparation/first skeleton endpoint changed')
    validation = json.loads((root / 'chemical/validation.json').read_text())
    exports = json.loads((root / 'chemical/export-validation.json').read_text())
    n2 = json.loads((root / 'chemical/n2-productive-validation.json').read_text())
    suites = ET.parse(test_xml).getroot().iter('testsuite')
    tests, failures, errors = 0, 0, 0
    for suite in suites:
        tests += int(suite.get('tests', 0))
        failures += int(suite.get('failures', 0))
        errors += int(suite.get('errors', 0))
    require(not (failures or errors) and tests >= 198, 'tests incomplete')
    require(validation['passed'] and exports['passed'] and n2['passed'], 'acceptance incomplete')
    from _lib.traj2report.chemical import SCHEMA, RULE
    require(validation['schema'] == SCHEMA and validation['rule'] == RULE, 'superseded ring definition')
    for test in (test_h_bridge_is_not_organic_ring_and_h_evidence_is_retained,
                 test_full_heavy_cycle_with_pendant_h_has_exact_ring_edges,
                 test_heavy_ring_and_h_bridge_atom_permutations_are_invariant):
        test()
    require(all(digest(r['output']) == r['output_sha256'] for r in validation['runs']), 'generation bank changed')
    repo = root.parent.parent
    files = [repo / 'scripts/_lib/traj2report' / (name + '.py') for name in ('chemical', 'chemical_report', 'hydrogen_flow')]
    files += [Path(__file__).resolve(), repo / 'tests/test_traj2report_chemical.py', repo / 'tests/fixtures/traj2report_n2_failed_pair.json']
    all_tests = None
    if all_test_xml is not None:
        report = ET.parse(all_test_xml).getroot()
        counts = {k: sum(int(s.get(k, 0)) for s in report.iter('testsuite'))
                  for k in ('tests', 'failures', 'errors', 'skipped')}
        all_tests = dict(counts, passed=not (counts['failures'] or counts['errors']),
            failed_cases=[c.get('classname', '') + '::' + c.get('name', '')
                          for c in report.iter('testcase') if c.find('failure') is not None or c.find('error') is not None],
            report=str(all_test_xml), sha256=digest(all_test_xml),
            limitation='Repository-wide failures are reported separately; chemical acceptance does not waive them.')
    save(root / 'chemical/qa.json', dict(passed=True, tests=tests, failures=failures, errors=errors,
        scope='chemical-report acceptance', all_repository_tests=all_tests,
        protected_files_byte_exact=len(baseline['protected']), original_protected_file_count=validation['protected_file_count'],
        full_real_runs=len(validation['runs']), final_members_recomputed=validation['final_molecules'],
        mainlines=validation['mainlines'], full_preparation_variants=validation['full_preparation_variants'],
        final_selection_preparation_and_first_skeleton_endpoint_unchanged=True,
        local_h_recomputed=sum(r['local_h_independently_recomputed'] for r in validation['runs']),
        n2_productive_intervals=n2['productive_intervals_verified'], export_members=2,
        export_events_verified=sum(r['events_independently_verified'] for r in exports['runs']),
        closed_compound_nets_verified=sum(r['closed_compound_nets_verified'] for r in exports['runs']),
        unclosed_expression_stages=sum(r['unclosed_expression_stages'] for r in exports['runs']),
        code_sha256={str(p.relative_to(repo)): digest(p) for p in files}, test_xml_sha256=digest(test_xml),
        heavy_atom_ring_regressions_passed=True, classification_schema=SCHEMA,
        commits_created=False, pushed=False, H_census_rerun=False))
    print('Chemical acceptance checks complete; repository-wide test status:', all_tests, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['snapshot', 'fixture', 'n2', 'exports', 'finish'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--fixture', type=Path)
    parser.add_argument('--test-xml', type=Path)
    parser.add_argument('--all-test-xml', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == 'snapshot':
        snapshot(root)
    elif args.action == 'fixture':
        require(args.fixture is not None, 'explicit fixture path required')
        n2_check(root, args.fixture)
    elif args.action == 'n2':
        n2_check(root)
    elif args.action == 'exports':
        exports(root)
    else:
        finish(root, args.test_xml, args.all_test_xml)