"""Chemical NET candidates must not reintroduce discarded raw microhistory."""
import json
import sqlite3

from _lib.traj2report.core import digest
from _lib.traj2report.recipes import RecipePool, refine_candidates, candidate_index
from _lib.traj2report.terminal import (prepare_run, resume_run, group_cases,
                                     equivalence_graph, exact_form)
from test_traj2report_terminal import prepare_fixture, renumber, rows
from test_traj2report import fixture


def test_hash_cons_exact_payload_checks_even_when_all_hashes_collide():
    pool = RecipePool(hash_function=lambda _: b'forced collision')
    a = pool.intern(('C-N', []))
    b = pool.intern(('C=N', []))
    assert a != b
    assert pool.intern(('C-N', [])) == a
    assert pool.intern(('product', [a, a])) != pool.intern(('product', [a]))
    assert pool.intern(('product', [a])) != pool.intern(('product', [b]))


def test_stable_recipe_key_ignores_pool_insertion_order():
    a, b = RecipePool(), RecipePool()
    a0 = a.intern(('A',))
    b.intern(('unrelated',))
    b0 = b.intern(('A',))
    ar = a.intern(('B', a0), ('B', a.stable[a0]))
    br = b.intern(('B', b0), ('B', b.stable[b0]))
    assert a0 != b0 and a.stable[ar] == b.stable[br]


def test_candidate_acceleration_and_readonly_resume(tmp_path):
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    result = prepare_run(record, cfg, runtime, directory)
    protected = {p: digest(p) for p in [runtime / 'test_1.sqlite', directory / 'test_1.sqlite']}
    resumed = resume_run(record, cfg, runtime, directory, result)
    assert resumed['cases'] == result['cases']
    enriched, proof = refine_candidates(result['cases'], directory)
    assert proof['runs'][0]['net_blocks'] == 4
    assert proof['runs'][0]['exact_interned_recipes'] > 0
    routes, grouping = group_cases(enriched, directory, refined=True)
    assert len(routes) == sum(r['multiplicity'] for r in routes) == 4
    assert grouping['hash_only_merges'] == 0
    assert all(digest(p) == h for p, h in protected.items())


def test_candidate_seed_time_and_case_order_invariant(tmp_path):
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    result = prepare_run(record, cfg, runtime, directory)
    first, _ = refine_candidates([dict(c) for c in result['cases']], directory)
    second, _ = refine_candidates([dict(c, seed=923, born_frame=123456)
                                  for c in reversed(result['cases'])], directory)
    assert {c['component']: c['candidate_key'] for c in first} == {
        c['component']: c['candidate_key'] for c in second}


def test_refined_collisions_still_require_full_exact_member_comparison(tmp_path):
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    result = prepare_run(record, cfg, runtime, directory)
    c = result['cases'][0]
    enriched, accelerator = refine_candidates([dict(c), dict(c, seed=99)], directory)
    routes, proof = group_cases(enriched, directory, refined=True)
    assert accelerator['local_graphs_exactly_checked'] == 0
    assert len(routes) == 1 and routes[0]['multiplicity'] == 2
    assert proof['candidate_members_exactly_checked'] == 2
    assert len(routes[0]['structural_proofs']) == 2


def test_different_preparation_isomer_changes_recipe_candidate(tmp_path):
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    result = prepare_run(record, cfg, runtime, directory)
    first, _, _ = candidate_index('test_1', [dict(c) for c in result['cases']], directory)
    # Deliberately corrupt a synthetic precursor graph; the accelerator alone
    # must distinguish it even before the separate seal validator rejects it.
    with sqlite3.connect(runtime / 'test_1.sqlite') as db:
        db.execute("update components set graph='[C]([N])[N]([H])[H][O][O][O][Cl][H]' where id=6")
    second, _, _ = candidate_index('test_1', [dict(c) for c in result['cases']], directory)
    assert [c['chemical_recipe_bucket'] for c in first] != [c['chemical_recipe_bucket'] for c in second]


def test_anchored_local_graph_atom_component_event_ids_invariant(tmp_path):
    db, symbols = fixture(tmp_path / 'source')
    cs, es, sources = rows(db)
    cc, ee, ss, sy, mapping = renumber(cs, es, sources, symbols)
    def local(c, e, s, types, target, cc, sc):
        g, labels, colors = equivalence_graph(c, e, s, types, [list(e)], target,
                                            component_colors=cc, source_colors=sc)
        return exact_form(g, labels, colors)[0]
    assert local(cs, es, sources, symbols, 11, {1: 'prep'}, {1: 'source'}) == local(
        cc, ee, ss, sy, mapping[11], {mapping[1]: 'prep'}, {mapping[1]: 'source'})


def test_repeated_identical_source_colors_do_not_collapse_physical_units(tmp_path):
    db, symbols = fixture(tmp_path / 'source')
    cs, es, sources = rows(db)
    changed = dict(sources)
    changed[2] = (999, 'A', 'different_A')
    forms = []
    for s in (sources, changed):
        g, labels, colors = equivalence_graph(cs, es, s, symbols, [list(es)], 9,
                                            source_colors={1: 'same_color', 999: 'same_color'})
        forms.append(exact_form(g, labels, colors)[0])
    assert forms[0] != forms[1]


def test_h_counterpart_status_is_audit_only_not_route_identity(tmp_path):
    db, symbols = fixture(tmp_path / 'source')
    cs, es, sources = rows(db)
    forms = []
    for status in ('READY', 'NOT_READY_ambiguous_counterpart'):
        g, labels, colors = equivalence_graph(cs, es, sources, symbols, [list(es)], 9,
                                            hydrogen_colors={1: [status]})
        forms.append(exact_form(g, labels, colors)[0])
    assert forms[0] == forms[1]


def test_crossbank_raw_signatures_and_internal_trace_do_not_split(tmp_path):
    from _lib.traj2report.terminal import candidate_form
    record, cfg, runtime, directory = prepare_fixture(tmp_path)
    result = prepare_run(record, cfg, runtime, directory)
    with sqlite3.connect(directory / 'test_1.sqlite') as src, sqlite3.connect(directory / 'other.sqlite') as dst:
        src.backup(dst)
        dst.execute("update blocks set signature='different raw history'")
        for bid, raw in dst.execute('select id,raw_events from blocks').fetchall():
            dst.execute('update blocks set raw_events=? where id=?', (json.dumps(json.loads(raw)[::-1] * 2), bid))
    a = dict(result['cases'][0])
    b = dict(a, run='other', signature='different strict raw target signature', seed=234)
    enriched, _ = refine_candidates([a, b], directory)
    assert enriched[0]['candidate_key'] == enriched[1]['candidate_key']
    routes, proof = group_cases(enriched, directory, refined=True)
    assert len(routes) == 1 and routes[0]['multiplicity'] == 2
    assert proof['full_NET_canonical_forms_checked'] == 2
    assert proof['terminal_twin_merges_proven'] == 0
    assert candidate_form(a, directory, False)[0] == candidate_form(b, directory, False)[0]


def test_equal_unfolded_chemical_recipes_do_not_erase_shared_supply():
    from _lib.traj2report.terminal import net_equivalence_graph
    # Balanced chemical graphs: one C4 supply -> 2 C2 -> C4, versus two
    # independent C4 supplies -> 4 C2 -> C4 + 2 unused C2 coproducts.
    # The unfolded recipe for both selected inputs is identical, but the full
    # supply DAG and its root multiplicity are not. No raw atom decoration.
    chemicals = {1: ('C4', '[C][C][C][C]'), 4: ('C4', '[C][C][C][C]'),
                 **{c: ('C2', '[C][C]') for c in (2, 3, 5, 6)},
                 9: ('C4', '[C][C][C][C]')}
    shared = {10: ([1], [2, 3]), 20: ([2, 3], [9])}
    independent = {10: ([1], [2, 5]), 11: ([4], [3, 6]), 20: ([2, 3], [9])}
    pool = RecipePool()
    def recipe(blocks, roots):
        producers = {c: pool.intern(('initial', 'A', chemicals[c])) for c in roots}
        for bid, (before, after) in blocks.items():
            token = pool.intern((sorted((chemicals[c], producers[c]) for c in before),
                                 sorted(chemicals[c] for c in after)))
            producers.update((c, token) for c in after)
        return producers[9]
    assert recipe(shared, [1]) == recipe(independent, [1, 4])
    a = exact_form(*net_equivalence_graph(chemicals, shared, {1: 'A'}, 9, []))[0]
    b = exact_form(*net_equivalence_graph(chemicals, independent, {1: 'A', 4: 'A'}, 9, []))[0]
    assert a != b