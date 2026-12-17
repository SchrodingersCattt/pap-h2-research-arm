"""FINAL stock, complete chemical NET equivalence and raw H audit semantics."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from _lib.traj2report.core import initialize, replay, digest, typed_signature
from _lib.traj2report.terminal import (final_inventory, final_species, verify_hydrogen,
    equivalence_graph, exact_form, prepare_run, group_cases, write_collection,
    route_export, validate_terminal_run)
from test_traj2report import fixture, configuration, seal


def rows(db):
    return ({r[0]: r for r in db.execute('select * from components order by id')},
            {r[0]: r for r in db.execute('select * from events order by id')},
            {r[0]: r[1:] for r in db.execute('select * from sources')})


def form(cs, es, sources, symbols, target, groups=None):
    graph, labels, colors = equivalence_graph(cs, es, sources, symbols,
                                            groups or [[e] for e in es], target)
    return exact_form(graph, labels, colors)[0]


def test_final_not_first_entry_and_no_residence_filter(tmp_path):
    db, types = fixture(tmp_path / 'source')
    cs, es, _ = rows(db)
    selected, consumers, live = final_inventory(cs, es, 5)
    assert selected == [8, 9, 10, 11]
    assert set(selected) <= live
    assert 2 not in selected and 7 not in selected  # two consumed water entries
    assert cs[11][6] == 4  # born at the last frame, retained without residence test
    assert consumers[7] == 4


def test_surviving_initial_stock_distinct(tmp_path):
    db, _ = fixture(tmp_path / 'source')
    cs, es, _ = rows(db)
    cs[99] = (99, '[H]Cl', '[20,21]', '["20-21-1"]', 'HCl', 0, 0)
    selected, _, _ = final_inventory(cs, es, 5)
    assert 99 in selected and cs[99][5] == 0


def test_final_inventory_rejects_double_consumption(tmp_path):
    db, _ = fixture(tmp_path / 'source')
    cs, es, _ = rows(db)
    es[4] = (4, 4, '[2]', '[11]', '[1]', '')
    with pytest.raises(ValueError, match='consumed'):
        final_inventory(cs, es, 5)


def test_species_uses_final_frame_not_accumulated_entries(tmp_path):
    p = tmp_path / 'species'
    p.write_text('Timestep 0: [H]O[H] 40\nTimestep 100: [H]O[H] 2 O=C=O 3 N#N 1 [H]Cl 4\n')
    assert final_species(p, 2, 100) == dict(H2O=2, CO2=3, N2=1, HCl=4)
    with pytest.raises(ValueError, match='frame count'):
        final_species(p, 3, 100)


def renumber(cs, es, sources, symbols):
    atom = {a: 1000 + 7 * a for a in symbols}
    comp = {c: 9000 + c * 11 for c in cs}
    event = {e: 12000 + e * 3 for e in es}
    cc = {}
    for cid, graph, atoms, bonds, formula, producer, frame in cs.values():
        bb = []
        for b in json.loads(bonds):
            a, z, o = map(int, b.split('-'))
            bb.append(f'{atom[a]}-{atom[z]}-{o}')
        cc[comp[cid]] = (comp[cid], graph, json.dumps([atom[a] for a in reversed(json.loads(atoms))]),
                         json.dumps(bb[::-1]), formula, event.get(producer, 0), frame * 37)
    ee = {event[e]: (event[e], frame * 37,
                     json.dumps([comp[c] for c in reversed(json.loads(before))]),
                     json.dumps([comp[c] for c in reversed(json.loads(after))]),
                     json.dumps([event[p] for p in json.loads(parents)]), equation)
          for e, frame, before, after, parents, equation in es.values()}
    ss = {atom[a]: (comp[root], role, 'other_seed:' + str(comp[root])) for a, (root, role, _) in sources.items()}
    return cc, ee, ss, {atom[a]: s for a, s in symbols.items()}, comp


def test_exact_ids_time_seed_and_input_order_invariant(tmp_path):
    db, symbols = fixture(tmp_path / 'source')
    cs, es, sources = rows(db)
    cc, ee, ss, sy, mapping = renumber(cs, es, sources, symbols)
    assert form(cs, es, sources, symbols, 11) == form(cc, ee, ss, sy, mapping[11])


def test_same_last_reaction_different_preparation_does_not_merge(tmp_path):
    db, symbols = fixture(tmp_path / 'source')
    cs, es, sources = rows(db)
    first = form(cs, es, sources, symbols, 11)
    # Keep the final water->water event exactly, change the precursor network.
    changed = dict(es)
    changed[3] = (3, 3, '[1]', es[3][3], '[]', es[3][5])
    del changed[1], changed[2]
    assert first != form(cs, changed, sources, symbols, 11)


def test_same_formula_isomer_does_not_merge(tmp_path):
    db, symbols = fixture(tmp_path / 'source')
    cs, es, sources = rows(db)
    first = form(cs, es, sources, symbols, 11)
    modified = dict(cs)
    c = list(cs[6])
    bonds = [(a, b, 1) for a, b in [(0,1),(1,2),(2,4),(0,3),(4,5),(5,6),(6,7),(7,8),(8,9)]]
    c[1] = typed_signature(tuple(symbols[a] for a in range(10)), tuple(bonds))
    c[3] = json.dumps([f'{a}-{b}-{o}' for a, b, o in bonds])
    modified[6] = tuple(c)
    assert first != form(modified, es, sources, symbols, 11)


@pytest.mark.parametrize('role', ['A', 'X'])
def test_same_vs_different_source_unit_never_merges(tmp_path, role):
    db, symbols = fixture(tmp_path / 'source')
    cs, es, sources = rows(db)
    sources = {a: (r, role, unit) for a, (r, _, unit) in sources.items()}
    first = form(cs, es, sources, symbols, 9)
    changed = dict(sources)
    changed[2] = (999, role, 'distinct-unit')  # the two target N atoms now have different original units
    assert first != form(cs, es, changed, symbols, 9)


def test_independent_branch_interleaving_not_route_identity():
    cs = {i: (i, '[N]', f'[{a}]', '[]', 'N', p, f)
          for i, a, p, f in [(1,0,0,0),(2,1,0,0),(3,0,1,1),(4,1,2,2)]}
    cs[5] = (5, 'N#N', '[0,1]', '["0-1-3"]', 'N2', 3, 3)
    es = {1:(1,1,'[1]','[3]','[]',''), 2:(2,2,'[2]','[4]','[]',''),
          3:(3,3,'[3,4]','[5]','[1,2]','')}
    sources = {0:(1,'A','a'),1:(2,'A','b')}
    symbols = {0:'N',1:'N'}
    before = form(cs, es, sources, symbols, 5)
    es[1] = (1,2,*es[1][2:])
    es[2] = (2,1,*es[2][2:])
    assert before == form(cs, es, sources, symbols, 5)


def test_dag_sharing_not_unfolded_tree_equivalence():
    # Distinguish two coproducts of one preparation from two independent events.
    cs = {1:(1,'N#N','[0,1]','["0-1-3"]','N2',0,0),
          2:(2,'[N]','[0]','[]','N',1,1), 3:(3,'[N]','[1]','[]','N',1,1),
          4:(4,'N#N','[0,1]','["0-1-3"]','N2',2,2)}
    es = {1:(1,1,'[1]','[2,3]','[]',''),2:(2,2,'[2,3]','[4]','[1]','')}
    sources, sy = {0:(1,'A','a'),1:(1,'A','a')}, {0:'N',1:'N'}
    a = form(cs, es, sources, sy, 4)
    es[1] = (1,1,'[1]','[2]','[]','')
    es[3] = (3,1,'[1]','[3]','[]','')
    assert a != form(cs, es, sources, sy, 4)


@pytest.mark.parametrize('mode', ['same', 'different', 'multi', 'censored'])
def test_terminal_global_h_rechecks_exact_source_sink(tmp_path, mode):
    src = tmp_path / 'source'
    db, symbols = fixture(src, mode)
    out = initialize(src, tmp_path / 'out')
    replay(db, 5, 10, out, symbols)
    cs, es, _ = rows(out)
    _, consumed, _ = final_inventory(cs, es, 5)
    pairs, status, _ = verify_hydrogen(out, cs, es, consumed, 10, 5)
    assert len(pairs) == (mode in ('same', 'different'))
    if mode == 'multi':
        assert status == {'NOT_READY_ambiguous_counterpart': 1}
    out.execute('update hydrogen set atom=999')
    with pytest.raises(ValueError, match='isolated H'):
        verify_hydrogen(out, cs, es, consumed, 10, 5)


def prepare_fixture(tmp_path):
    source = tmp_path / 'source.sqlite'
    db, symbols = fixture(source)
    record, cfg = configuration(tmp_path, symbols)
    species = tmp_path / 'species'
    species.write_text(''.join(f'Timestep {i * 100}: ' +
                              ('[H]O[H] 1 O=C=O 1 N#N 1 [H]Cl 1' if i in (1,3,4) else '') + '\n' for i in range(5)))
    record['species'] = str(species)
    cfg['steps_per_frame'] = 100
    runtime, directory = tmp_path / 'runtime', tmp_path / 'terminal'
    runtime.mkdir()
    directory.mkdir()
    out = initialize(source, runtime / 'test_1.sqlite')
    report = replay(db, 5, 10, out, symbols)
    seal(out, record, cfg, report)
    out.close()
    db.close()
    return record, cfg, runtime, directory


def test_end_to_end_inventory_bank_all_routes_and_both_expressions(tmp_path):
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    protected = digest(record['path'])
    result = prepare_run(record, cfg, runtime, directory)
    assert result['counts'] == dict.fromkeys(('H2O','CO2','N2','HCl'), 1)
    assert {c['component'] for c in result['cases']} == {8,9,10,11}
    routes, proof = group_cases(result['cases'], directory)
    assert len(routes) == 4 and proof['hash_only_merges'] == 0
    write_collection(directory, routes, [result])
    validation = validate_terminal_run(directory, 'test_1', result)
    assert validation['final_molecules'] == 4
    assert validation['net_blocks_checked'] == 4
    assert len(list((directory / 'formula').glob('*.md'))) == 4
    for fmt in ('formula', 'smiles'):
        for route in routes:
            output = tmp_path / f'{route["route"]}.{fmt}.md'
            route_export(directory, route['route'], fmt, output)
            assert 'original A' in output.read_text()
            assert '## B1' in output.read_text()
    assert digest(record['path']) == protected


@pytest.mark.parametrize('operation', ['prepare', 'resume', 'validate'])
def test_terminal_binds_current_raw_types_and_restores_original_identity(tmp_path, monkeypatch, operation):
    from _lib.traj2report import cli
    from _lib.traj2report.core import read_db
    from _lib.traj2report.terminal import resume_run
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    database = runtime / 'test_1.sqlite'
    with read_db(database) as db:
        original_identity, original_types = cli.input_identity(record, cfg, db)
        assert original_identity == dict(db.execute('select * from completion'))['input_identity_sha256']
    if operation != 'prepare':
        result = prepare_run(record, cfg, runtime, directory)
        routes, _ = group_cases(result['cases'], directory)
        write_collection(directory, routes, [result])
    protected = {p: digest(p) for p in [Path(record['path']), database, *directory.glob('*.sqlite')]}
    calls = []
    actual_input_identity = cli.input_identity

    def counted_identity(*args):
        calls.append(True)
        return actual_input_identity(*args)

    monkeypatch.setattr(cli, 'input_identity', counted_identity)

    def run():
        if operation == 'prepare':
            return prepare_run(record, cfg, runtime, directory)
        if operation == 'resume':
            return resume_run(record, cfg, runtime, directory, result)
        return validate_terminal_run(directory, 'test_1', result)

    raw = Path(record['trajectory'])
    original_raw = raw.read_bytes()
    assert b'\n1 2\n' in original_raw  # first atom C -> N, without touching sealed DBs
    raw.write_bytes(original_raw.replace(b'\n1 2\n', b'\n1 3\n', 1))
    with read_db(database) as db:
        changed_identity, changed_types = actual_input_identity(record, cfg, db)
    assert changed_identity != original_identity and changed_types[0] != original_types[0]
    with pytest.raises(ValueError, match='effective input identity changed'):
        run()
    assert len(calls) == 1
    assert not list(directory.glob('*.partial'))
    assert all(digest(p) == h for p, h in protected.items())

    raw.write_bytes(original_raw)
    with read_db(database) as db:
        assert actual_input_identity(record, cfg, db) == (original_identity, original_types)
        assert dict(db.execute('select * from completion'))['input_identity_sha256'] == original_identity
    restored = run()
    assert len(calls) == 2  # exactly one binding per attempt, not per terminal candidate
    if operation == 'validate':
        assert restored['final_molecules'] == 4
    else:
        assert restored['seals']['input_identity_sha256'] == original_identity
        assert sum(restored['counts'].values()) == 4
    assert all(digest(p) == h for p, h in protected.items())


@pytest.mark.parametrize('fmt', ['formula', 'smiles'])
def test_mixed_readiness_class_caption_is_not_canonical_member_status(tmp_path, fmt):
    # Rendering-only mixed-readiness fixture; H readiness is not a route color.
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    result = prepare_run(record, cfg, runtime, directory)
    case = result['cases'][-1]
    assert not case['not_ready']
    routes, _ = group_cases([dict(case), dict(case, seed=99, not_ready=True)], directory)
    route = routes[0]
    assert len(routes) == 1 and not route['canonical_member']['not_ready']
    assert route['status'] == 'NOT_READY_H_in_preparation' and route['not_ready_members'] == 1
    write_collection(directory, routes, [result])
    text = (directory / fmt / f'{case["material"]}_{case["formula"]}.md').read_text()
    assert '**Class status: NOT_READY_H_in_preparation; NOT_READY members: 1/2.**' in text
    assert 'Canonical-member evidence only: READY same-H checked;' in text
    assert '**READY' not in text
    output = tmp_path / f'mixed.{fmt}.md'
    route_export(directory, route['route'], fmt, output)
    text = output.read_text()
    assert 'class status: NOT_READY_H_in_preparation; NOT_READY members: 1/2.' in text
    steps = text.split('\n## B')[1:]
    assert len(steps) == 4
    assert all('Canonical-member evidence only: READY; observed NET, not elementary.' in step for step in steps)


def test_forced_hash_collision_requires_actual_structural_comparison(tmp_path):
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    result = prepare_run(record, cfg, runtime, directory)
    cases = [dict(c, material='same', formula='test', signature='forced-collision') for c in result['cases']]
    routes, proof = group_cases(cases, directory)
    assert len(routes) == 4
    assert proof['candidate_members_exactly_checked'] == 4
    assert proof['bucket_splits'] == 3


def test_same_actual_member_compared_exactly_not_digest_only(tmp_path):
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    result = prepare_run(record, cfg, runtime, directory)
    c = result['cases'][0]
    routes, proof = group_cases([dict(c), dict(c, seed=99)], directory)
    assert len(routes) == 1 and routes[0]['multiplicity'] == 2
    assert len(routes[0]['structural_proofs']) == 2
    assert proof['candidate_members_exactly_checked'] == 2


@pytest.mark.parametrize('extra_cycles', [0, 1, 3])
def test_identical_NET_h_cycles_and_internal_sequence_merge(extra_cycles):
    # Same H2O -> H2O boundary, with explicit O-H dissociation/recombination
    # inside a single verified NET. Raw component/event counts may differ.
    sources = {0: (1, 'A', 'a'), 1: (1, 'A', 'a'), 2: (1, 'A', 'a')}
    symbols = {0: 'O', 1: 'H', 2: 'H'}
    water = lambda cid, p: (cid, '[H]O[H]', '[0,1,2]', '["0-1-1","0-2-1"]', 'H2O', p, p)
    cs = {1: water(1, 0), 2: water(2, 1)}
    es = {1: (1, 1, '[1]', '[2]', '[]', '')}
    expected = form(cs, es, sources, symbols, 2, [[1]])
    cs, es, current = {1: water(1, 0)}, {}, 1
    for cycle in range(extra_cycles + 1):
        e = 2 * cycle + 1
        oh, h, end = 3 * cycle + 2, 3 * cycle + 3, 3 * cycle + 4
        cs[oh] = (oh, '[H][O]', '[0,1]', '["0-1-1"]', 'HO', e, e)
        cs[h] = (h, '[H]', '[2]', '[]', 'H', e, e)
        cs[end] = water(end, e + 1)
        es[e] = (e, e, json.dumps([current]), json.dumps([oh, h]), json.dumps([e - 1] if e > 1 else []), '')
        es[e + 1] = (e + 1, e + 1, json.dumps([h, oh]), json.dumps([end]), json.dumps([e]), '')
        current = end
    assert form(cs, es, sources, symbols, current, [list(es)]) == expected
    cc, ee, ss, sy, mapping = renumber(cs, es, sources, symbols)
    assert form(cc, ee, ss, sy, mapping[current], [list(ee)[::-1]]) == expected
    # If recrossings are separate NET steps, the documented rule preserves them.
    assert form(cs, es, sources, symbols, current) != expected


def test_non_target_source_incidence_is_not_route_color(tmp_path):
    db, symbols = fixture(tmp_path / 'source')
    cs, es, sources = rows(db)
    target_atoms = set(json.loads(cs[9][2]))
    changed = {a: ((999, role, 'different') if a not in target_atoms else (r, role, unit))
               for a, (r, role, unit) in sources.items()}
    assert form(cs, es, sources, symbols, 9) == form(cs, es, changed, symbols, 9)


def test_root_supply_multiplicity_and_sharing_are_chemical_relations():
    from _lib.traj2report.terminal import net_equivalence_graph
    def canonical(chemicals, blocks, roots):
        return exact_form(*net_equivalence_graph(chemicals, blocks, roots, 9, []))[0]
    chemicals = {1: ('N', '[N]'), 2: ('N', '[N]'), 9: ('N2', 'N#N')}
    two_roots = canonical(chemicals, {1: ([1, 2], [9])}, {1: 'A', 2: 'A'})
    one_root = canonical(chemicals, {1: ([1], [9])}, {1: 'A'})
    assert two_roots != one_root


def test_target_twins_have_explicit_swap_and_export_all_preparations(tmp_path):
    # Duplicate endpoint fixture for symbolic identity (real distinct twin
    # endpoints are also tested below directly against complete NET graphs).
    from _lib.traj2report.terminal import net_equivalence_graph
    chemicals = {1: ('N2', 'N#N'), 2: ('N', '[N]'), 3: ('N', '[N]')}
    blocks = {7: ([1], [2, 3])}
    a = exact_form(*net_equivalence_graph(chemicals, blocks, {1: 'A'}, 2, [('A', [('N', 1)])]))[0]
    b = exact_form(*net_equivalence_graph(chemicals, blocks, {1: 'A'}, 3, [('A', [('N', 1)])]))[0]
    assert a == b
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    result = prepare_run(record, cfg, runtime, directory)
    case = result['cases'][-1]
    routes, proof = group_cases([dict(case), dict(case)], directory)
    assert proof['terminal_twin_merges_proven'] == 1
    assert routes[0]['structural_proofs'][1]['permutation']['all_other_NET_component_root_vertices'] == 'fixed'
    write_collection(directory, routes, [result])
    texts = []
    for fmt in ('formula', 'smiles'):
        output = tmp_path / f'full.{fmt}.md'
        route_export(directory, routes[0]['route'], fmt, output)
        texts.append(output.read_text())
    headings = [[line for line in text.splitlines() if line.startswith('## B')] for text in texts]
    assert headings[0] == headings[1] == ['## B1', '## B2', '## B3', '## B4']
    assert all('## Initial inputs' in text and 'Outputs:' in text for text in texts)


def test_distinct_real_terminal_twins_with_independent_bank_replay(tmp_path):
    # Atom-balanced CN4 -> C + 2 N2; two distinct final endpoints, not copies
    # of a case and not digest equality. The complete source is sealed/replayed.
    from _lib.traj2report.recipes import refine_candidates
    source = tmp_path / 'source.sqlite'
    db, _ = fixture(source)
    for table in ('components', 'events', 'sources'):
        db.execute(f'delete from {table}')
    symbols = dict.fromkeys(range(4), 'N')
    symbols[4] = 'C'  # A roots must contain both C and N in the source contract.
    db.executemany('insert into components values(?,?,?,?,?,?,?)', [
        (1, '[C][N][N][N][N]', '[4,0,1,2,3]', '["4-0-1","0-1-1","1-2-1","2-3-1"]', 'CN4', 0, 0),
        (2, 'N#N', '[0,1]', '["0-1-3"]', 'N2', 1, 1),
        (3, 'N#N', '[2,3]', '["2-3-3"]', 'N2', 1, 1),
        (4, '[C]', '[4]', '[]', 'C', 1, 1)])
    db.execute('insert into events values(1,1,\'[1]\',\'[2,3,4]\',\'[]\',\'CN4 -> C + 2 N2\')')
    db.executemany('insert into sources values(?,1,\'A\',\'A:1\')', [(a,) for a in symbols])
    db.commit()
    record, cfg = configuration(tmp_path, symbols)
    species = tmp_path / 'species'
    species.write_text('Timestep 0: [C][N][N][N][N] 1\n' + ''.join(f'Timestep {i * 100}: N#N 2 [C] 1\n' for i in range(1, 5)))
    record['species'], cfg['steps_per_frame'] = str(species), 100
    runtime, directory = tmp_path / 'runtime', tmp_path / 'terminal'
    runtime.mkdir()
    directory.mkdir()
    out = initialize(source, runtime / 'test_1.sqlite')
    report = replay(db, 5, 10, out, symbols)
    seal(out, record, cfg, report)
    out.close()
    db.close()
    result = prepare_run(record, cfg, runtime, directory)
    cases, _ = refine_candidates(result['cases'], directory)
    routes, proof = group_cases(cases, directory, refined=True)
    assert len(routes) == 1 and routes[0]['multiplicity'] == 2
    assert {c['component'] for c in routes[0]['members']} == {2, 3}
    assert proof['terminal_twin_merges_proven'] == 1
    assert proof['full_NET_canonical_forms_checked'] == 0
    write_collection(directory, routes, [result])
    assert validate_terminal_run(directory, 'test_1', result)['final_molecules'] == 2


def test_cli_route_id_alias_exports_whole_markdown(tmp_path, monkeypatch):
    from _lib.traj2report.cli import main
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    result = prepare_run(record, cfg, runtime, directory)
    routes, _ = group_cases(result['cases'], directory)
    write_collection(directory, routes, [result])
    output = tmp_path / 'route.md'
    monkeypatch.setattr(sys, 'argv', ['traj2report', 'route-export', '--route-directory', str(directory),
                                    '--route-id', routes[0]['route'], '--format', 'smiles', '--output', str(output)])
    main()
    assert '## Initial inputs' in output.read_text()
    assert '## B1' in output.read_text()


def test_exact_water_return_normalizes_before_recipe_and_exact_comparison(tmp_path):
    import sqlite3
    from _lib.traj2report.terminal import normalize_run, candidate_form
    from _lib.traj2report.recipes import refine_candidates
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    raw = prepare_run(record, cfg, runtime, directory)
    result = normalize_run(raw, directory)
    water = next(c for c in result['cases'] if c['component'] == 11)
    assert (water['birth'], water['state_component'], water['state_birth'], water['block']) == (4, 7, 3, 3)
    assert water['exact_return_chain'] == [4]
    # A second bank ending before the extra return, with identical preparation.
    with sqlite3.connect(directory / 'normalized/test_1.sqlite') as src, sqlite3.connect(directory / 'other.sqlite') as dst:
        src.backup(dst)
        dst.execute('delete from cases where component=11')
        dst.execute("insert into cases values(7,'H2O',3,3,'newly_formed',3,'', '[1]',0)")
    earlier = dict(water, run='other', component=7, birth=3, born_frame=3,
                   state_component=7, state_birth=3, exact_return_chain=[])
    enriched, _ = refine_candidates([water, earlier], directory)
    assert enriched[0]['candidate_key'] == enriched[1]['candidate_key']
    assert candidate_form(water, directory, None)[0] == candidate_form(earlier, directory, None)[0]
    routes, proof = group_cases(enriched, directory, refined=True)
    assert len(routes) == 1 and proof['hash_only_merges'] == 0


def test_exact_return_rejects_same_formula_different_bonds():
    from _lib.traj2report.net import exact_return_aliases
    cs = {1: (1, '[H]O[H]', '[0,1,2]', '["0-1-1","0-2-1"]', 'H2O', 0, 0),
          2: (2, '[H]O[H]', '[0,1,2]', '["0-1-2","0-2-1"]', 'H2O', 1, 1)}
    assert exact_return_aliases(cs, [1], [2]) is None
    cs[2] = (2, '[H]O[H]', '[2,0,1]', '["2-0-1","1-0-1"]', 'H2O', 1, 1)
    assert exact_return_aliases(cs, [1], [2]) == {2: 1}


def test_exact_return_rejects_same_graph_atom_exchange():
    from _lib.traj2report.net import exact_return_aliases
    def water(cid, atoms, bonds):
        return (cid, '[H]O[H]', json.dumps(atoms), json.dumps(bonds), 'H2O', 0, 0)
    cs = {1: water(1, [0,1,2], ['0-1-1','0-2-1']), 2: water(2, [3,4,5], ['3-4-1','3-5-1']),
          3: water(3, [0,1,5], ['0-1-1','0-5-1']), 4: water(4, [3,4,2], ['3-4-1','3-2-1'])}
    assert exact_return_aliases(cs, [1,2], [3,4]) is None


def test_normalized_final_stock_sources_and_full_export(tmp_path):
    from _lib.traj2report.terminal import normalize_run
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    raw = prepare_run(record, cfg, runtime, directory)
    protected = {p: digest(p) for p in [Path(record['path']), runtime / 'test_1.sqlite', directory / 'test_1.sqlite']}
    result = normalize_run(raw, directory)
    assert result['counts'] == raw['counts']
    assert [(c['component'], c['birth'], c['kind'], c['roots']) for c in result['cases']] == [
        (c['component'], c['birth'], c['kind'], c['roots']) for c in raw['cases']]
    assert result['normalization']['exact_return_blocks'] == 1
    routes, _ = group_cases(result['cases'], directory)
    write_collection(directory, routes, [result])
    checked = validate_terminal_run(directory, 'test_1', result)
    assert checked['normalized_final_exact_identities'] and checked['final_molecules'] == 4
    route = next(r for r in routes if r['formula'] == 'H2O')
    for fmt in ('formula', 'smiles'):
        out = tmp_path / f'normalized.{fmt}.md'
        route_export(directory, route['route'], fmt, out)
        text = out.read_text()
        assert 'raw birth 4' in text and 'normalized state c7' in text
        assert '## B3' in text and '## B4' not in text
        assert 'exact-return' in text
    assert all(digest(p) == h for p, h in protected.items())


@pytest.mark.parametrize('corruption,match', [
    ("update aliases set supplied=output", 'alias'),
    ("update blocks set preparations='[]' where id=3", 'preparation')])
def test_normalized_alias_reverse_and_missing_preparation_fail(tmp_path, corruption, match):
    import sqlite3
    from _lib.traj2report.terminal import normalize_run
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    result = normalize_run(prepare_run(record, cfg, runtime, directory), directory)
    routes, _ = group_cases(result['cases'], directory)
    write_collection(directory, routes, [result])
    with sqlite3.connect(directory / 'normalized/test_1.sqlite') as bank:
        bank.execute(corruption)
    with pytest.raises(ValueError, match=match):
        validate_terminal_run(directory, 'test_1', result)


@pytest.mark.parametrize('retained_h', [False, True])
def test_return_H_audit_preserved_but_readiness_rederived_locally(tmp_path, retained_h):
    import sqlite3
    from _lib.traj2report.net import net_block
    from _lib.traj2report.terminal import normalize_run, packed
    source = tmp_path / 'source.sqlite'
    db, _ = fixture(source)
    for table in ('components', 'events', 'sources'):
        db.execute(f'delete from {table}')
    symbols = {0:'C', 1:'N', 2:'O', 3:'H', 4:'H'}
    if retained_h:
        symbols.update({5:'C', 6:'N', 7:'H'})
    def c(cid, atoms, bonds, formula, producer):
        pos = {a:i for i,a in enumerate(atoms)}
        graph = typed_signature(tuple(symbols[a] for a in atoms), tuple((pos[a],pos[b],o) for a,b,o in bonds))
        db.execute('insert into components values(?,?,?,?,?,?,?)', (cid,graph,packed(atoms),
            packed([f'{a}-{b}-{o}' for a,b,o in bonds]),formula,producer,producer))
    initial_bonds = [(0,1,1),(0,2,1),(2,3,1),(0,4,1)]
    c(1,[0,1,2,3,4],initial_bonds,'CH2NO',0)
    c(2,[0,1],[(0,1,1)],'CN',1)
    c(3,[2,3],[(2,3,1)],'HO',1)
    c(4,[4],[],'H',1)
    c(5,[0,1,2,3,4],initial_bonds,'CH2NO',2)
    c(6,[0,1],[(0,1,1)],'CN',3)
    c(7,[2,3,4],[(2,3,1),(2,4,1)],'H2O',3)
    if retained_h:
        c(0,[5,6,7],[(5,6,1),(5,7,1)],'CHN',0)
        c(9,[5,6],[(5,6,1)],'CN',3)
        c(10,[7],[],'H',3)
    db.executemany('insert into events values(?,?,?,?,?,?)', [
        (1,1,'[1]','[2,3,4]','[]','CH2NO -> CN + H + HO'),
        (2,2,'[2,3,4]','[5]','[1]','CN + H + HO -> CH2NO'),
        (3,3,packed([0,5] if retained_h else [5]),packed([6,7,9,10] if retained_h else [6,7]),'[2]',
         'CH2NO + CHN -> 2 CN + H + H2O' if retained_h else 'CH2NO -> CN + H2O')])
    db.executemany('insert into sources values(?,?,?,?)', [(a,1 if a<5 else 0,'A',f'A:{1 if a<5 else 0}') for a in symbols])
    db.commit()
    record, cfg = configuration(tmp_path, symbols)
    species = tmp_path / 'species'
    species.write_text(''.join(f'Timestep {i*100}: '+('[H]O[H] 1' if i>=3 else '')+'\n' for i in range(5)))
    record['species'], cfg['steps_per_frame'] = str(species), 100
    runtime, directory = tmp_path / 'runtime', tmp_path / 'terminal'
    runtime.mkdir(); directory.mkdir()
    out = initialize(source, runtime / 'test_1.sqlite')
    report = replay(db,5,10,out,symbols)
    seal(out,record,cfg,report)
    cs, es, _ = rows(out)
    out.close(); db.close()
    result = prepare_run(record,cfg,runtime,directory)
    assert result['cases'][0]['not_ready']
    # Explicit tiny convex NET containing the locally ambiguous exact return.
    block = net_block([1,2],es,None,cs)
    with sqlite3.connect(directory / 'test_1.sqlite') as bank:
        bank.execute('delete from blocks where id in (1,2)')
        bank.execute('insert into blocks values(?,?,?,?,?,?,?,?,?,?)', (1,'[1,2]','[1]','[5]','[]','[[1,0]]',
            block['formula_equation'],block['reaction_smiles'],1,'audit-only'))
        bank.execute('update blocks set parents=\'[1]\',preparations=? where id=3',
                     (packed([[0,0],[5,1]] if retained_h else [[5,1]]),))
    result = normalize_run(result,directory)
    assert result['normalization']['removed_locally_not_ready_blocks'] == 1
    assert result['cases'][0]['not_ready'] == retained_h
    routes, _ = group_cases(result['cases'],directory)
    write_collection(directory,routes,[result])
    assert validate_terminal_run(directory,'test_1',result)['normalized_not_ready_endpoints'] == int(retained_h)


def test_initial_stock_exact_return_alias_not_raw_earlier_birth(tmp_path):
    from _lib.traj2report.terminal import normalize_run
    source = tmp_path / 'source.sqlite'
    db, _ = fixture(source)
    for table in ('components', 'events', 'sources'):
        db.execute(f'delete from {table}')
    db.executemany('insert into components values(?,?,?,?,?,?,?)', [
        (1,'[H]O[H]','[0,1,2]','["0-1-1","0-2-1"]','H2O',0,0),
        (2,'[H][O]','[0,1]','["0-1-1"]','HO',1,1),
        (3,'[H]','[2]','[]','H',1,1),
        (4,'[H]O[H]','[0,1,2]','["0-1-1","0-2-1"]','H2O',2,2)])
    db.executemany('insert into events values(?,?,?,?,?,?)', [
        (1,1,'[1]','[2,3]','[]','H2O -> H + HO'),(2,2,'[2,3]','[4]','[1]','H + HO -> H2O')])
    db.executemany("insert into sources values(?,1,'initial_stock','initial_stock:1')",[(a,) for a in range(3)])
    db.commit()
    symbols = {0:'O',1:'H',2:'H'}
    record,cfg = configuration(tmp_path,symbols)
    species = tmp_path/'species'
    species.write_text(''.join(f'Timestep {i*100}: '+('[H]O[H] 1' if i!=1 else '')+'\n' for i in range(5)))
    record['species'],cfg['steps_per_frame'] = str(species),100
    runtime,directory = tmp_path/'runtime',tmp_path/'terminal'
    runtime.mkdir(); directory.mkdir()
    out = initialize(source,runtime/'test_1.sqlite')
    report = replay(db,5,10,out,symbols)
    seal(out,record,cfg,report)
    out.close(); db.close()
    result = normalize_run(prepare_run(record,cfg,runtime,directory),directory)
    case, = result['cases']
    assert (case['component'],case['birth'],case['kind']) == (4,2,'newly_formed')
    assert (case['state_component'],case['state_birth'],case['block'],case['roots']) == (1,0,0,[1])
    from _lib.traj2report.recipes import refine_candidates
    cases,_ = refine_candidates(result['cases'],directory)
    routes,_ = group_cases(cases,directory,refined=True)
    write_collection(directory,routes,[result])
    assert validate_terminal_run(directory,'test_1',result)['normalized_final_exact_identities']


def test_normalized_production_entry_and_independent_validation(tmp_path):
    from types import SimpleNamespace
    from _lib.traj2report.terminal import run_terminal, validate_terminal
    _, cfg, _, _ = prepare_fixture(tmp_path)
    manifest = tmp_path / 'inputs.json'
    manifest.write_text(json.dumps(cfg))
    protected = tmp_path / 'export.audit.json'
    protected.write_bytes(b'{ "user_changed": true }\n')
    before = protected.read_bytes()
    run_terminal(SimpleNamespace(input_manifest=str(manifest),output_root=str(tmp_path),workers=1,resume=False))
    audit = json.loads((tmp_path/'terminal.audit.json').read_text())
    assert audit['state'] == 'complete' and audit['total_final_molecules'] == 4
    assert audit['normalization']['exact_return_blocks'] == 1
    assert audit['before_normalization']['distinct_routes'] == 4
    validate_terminal(tmp_path,workers=1)
    validation = json.loads((tmp_path/'terminal.validation.json').read_text())
    assert validation['passed'] and validation['state'] == 'complete'
    assert protected.read_bytes() == before