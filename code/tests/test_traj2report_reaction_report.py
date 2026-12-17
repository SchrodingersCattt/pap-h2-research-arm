"""Species reporting acceptance tests: no production labels, counts or old reports."""
import ast
import json
import re
import sqlite3
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts._lib.traj2report import reaction_report as rr
from scripts._lib.traj2report.core import component, digest, graph_signature
from test_traj2report_equations import Graph, assert_links, external, intervening, sealed_fixture


def species(graph, formula):
    return dict(graph=graph, formula=formula)


def save(g, path, cases=None):
    return rr.write_evidence(path, run='DAP-2_1', material='DAP-2', events=g.events,
        components=g.components, sources=g.sources, symbols=g.symbols,
        cases=g.cases() if cases is None else cases, hrows=g.hrows(), frames=20)


def water_exchange():
    g = Graph({0: 'O', 1: 'H', 2: 'H', 3: 'O', 4: 'H', 5: 'H'})
    a = g.compound((0, 1, 2), ((0, 1, 1), (0, 2, 1)))
    b = g.compound((3, 4, 5), ((3, 4, 1), (3, 5, 1)))
    g.event([a, b], [((0, 1, 4), ((0, 1, 1), (0, 4, 1))), ((3, 2, 5), ((3, 2, 1), (3, 5, 1)))])
    return g


def co2_paths(lengths):
    """Distinct complete chronological paths, including long post-generation tails."""
    g = Graph({a: s for i in range(len(lengths)) for a, s in
               ((3 * i, 'C'), (3 * i + 1, 'O'), (3 * i + 2, 'O'))})
    firsts = []
    for i, length in enumerate(lengths):
        atoms = (3 * i, 3 * i + 1, 3 * i + 2)
        a, b, c = atoms
        chain, star = ((a, b, 1), (b, c, 1)), ((a, b, 1), (a, c, 1))
        stock = g.compound(atoms, chain)
        for step in range(length):
            stock, = g.event([stock], [(atoms, star if step % 2 == 0 else chain)])
            if not step:
                firsts.append((g.components[stock][5], stock))
    cases = g.cases()
    for case, (event, cid) in zip(cases, firsts):
        case.update(first_generation_event=event, first_generation_component=cid,
                    first_generation_trace_index=0)
    return g, cases


def fifo_branches():
    """Native raw e1 -> e2, independent e3, joint e4; no isolated H/contraction."""
    g = Graph({0: 'C', 1: 'Cl', 2: 'O', 3: 'O', 4: 'Cl'})
    donor = g.compound((0, 1), ((0, 1, 1),))
    oxygen = g.compound((2,))
    independent = g.compound((3, 4), ((3, 4, 1),))
    carbon, _ = g.event([donor], [((0,), ()), ((1,), ())])
    co, = g.event([carbon, oxygen], [((0, 2), ((0, 2, 1),))])
    oxygen, _ = g.event([independent], [((3,), ()), ((4,), ())])
    g.event([co, oxygen], [((0, 2, 3), ((0, 2, 1), (0, 3, 1)))])
    return g


def crossing_h_nets():
    """Two actual same-H transfers [e1,e3] and [e2,e4], then joint N2 birth."""
    g = Graph({0: 'N', 1: 'H', 2: 'N', 3: 'H', 4: 'O', 5: 'O'})
    a = g.compound((0, 1), ((0, 1, 1),))
    b = g.compound((2, 3), ((2, 3, 1),))
    oa, ob = g.compound((4,)), g.compound((5,))
    na, ha = g.event([a], [((0,), ()), ((1,), ())])
    nb, hb = g.event([b], [((2,), ()), ((3,), ())])
    a, = g.event([na, ha, oa], [((0, 1, 4), ((0, 4, 1), (1, 4, 1)))])
    b, = g.event([nb, hb, ob], [((2, 3, 5), ((2, 5, 1), (3, 5, 1)))])
    g.event([a, b], [((0, 2), ((0, 2, 1),)), ((1, 4), ((1, 4, 1),)), ((3, 5), ((3, 5, 1),))])
    return g


def formula_sides(db, sequence):
    """Independent chemistry assertion, not the display helper's implementation."""
    result = []
    for rid in sequence:
        terms = db.execute('SELECT before_terms,after_terms FROM reactions WHERE id=?', (rid,)).fetchone()
        result.append(tuple(sorted((db.execute('SELECT formula FROM species WHERE id=?', (sid,)).fetchone()[0], n)
                                  for sid, n in json.loads(side)) for side in terms))
    return result


FIFO_CHEMISTRY = [([('CCl', 1)], [('C', 1), ('Cl', 1)]),
                  ([('C', 1), ('O', 1)], [('CO', 1)]),
                  ([('ClO', 1)], [('Cl', 1), ('O', 1)]),
                  ([('CO', 1), ('O', 1)], [('CO2', 1)])]


def legacy_stage(stage, g):
    """Model a completed old-worker export, including obsolete display wording."""
    (stage / 'evidence').mkdir(parents=True)
    path = stage / 'evidence/DAP-2_1.sqlite'
    summary = save(g, path)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE metadata SET value=? WHERE id='limitations'", (json.dumps('legacy macro order'),))
        db.execute('DELETE FROM path_groups')
        for mid, product, main, post in db.execute(
                'SELECT id,product,generation_nets,postgeneration_nets FROM members ORDER BY id'):
            refs = [sorted(json.loads(main)), sorted(json.loads(post))]
            seq = [[db.execute('SELECT reaction FROM netinstances WHERE id=?', (n,)).fetchone()[0]
                    for n in side] for side in refs]
            seq = [[r for r in side if r] for side in seq]
            pid = rr._id('P', (product, *seq))
            db.execute('INSERT OR IGNORE INTO path_groups VALUES (?,?,?,?)', (pid, product, *map(rr.packed, seq)))
            db.execute("UPDATE members SET path_group=?,mainsequence=?,postsequence=?,generation_nets=?,"
                       "postgeneration_nets=?,milestones='{}' WHERE id=?",
                       (pid, *map(rr.packed, seq), *map(rr.packed, refs), mid))
    with patch.object(rr, 'PAGE_SIZE', 1):
        files = rr.render(stage, [summary])
    # Simulate a now-unused, explicitly manifest-listed old path page too.
    orphan = stage / 'paths/DAP-2_CO2-999999.md'
    orphan.parent.mkdir(exist_ok=True)
    orphan.write_text('obsolete path page\n')
    files[str(orphan.relative_to(stage))] = dict(bytes=orphan.stat().st_size, sha256=digest(orphan))
    files['evidence/DAP-2_1.sqlite'] = dict(bytes=path.stat().st_size, sha256=digest(path))
    report = dict(schema=rr.SCHEMA, status='COMPLETE_OBSERVED_REACTION_REPORT', runs=[summary],
        selected_runs=['DAP-2_1'], all_approved_runs=True, files=files, inputs_unchanged=True,
        input_files_sha256={str(stage.parent / 'protected-upstream.sqlite'): 'original-input-hash'},
        exporter_sha256='old-worker-code-sha', limitations='legacy macro order', workers=9)
    (stage / 'report.json').write_text(json.dumps(report))
    return report


class SpeciesTests(unittest.TestCase):
    def test_counter_matches_actual_reacnet_method(self):
        # Execute the actual pure method without importing ReacNet native DPS.
        path = Path(__file__).resolve().parents[1] / 'algorithm/reacnetgenerator/reacnetgenerator/_reaction.py'
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ReactionsFinder')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_filterreactionpair')
        namespace = dict(Counter=Counter, np=np)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
        o, oo = species('[O]', 'O'), species('[O][O]', 'O2')
        c, isomer = species('[C][C][O]', 'C2O'), species('[C][O][C]', 'C2O')
        observations = [([o, o, c], [oo, c]), ([c], [isomer]), ([isomer], [c]),
                        ([o, o], [oo]), ([c, o], [c, o]), ([oo], [o, o])]
        expected = Counter()
        for before, after in observations:
            graphs = [graph_signature(c['graph'])[1] for c in before + after]
            reaction = (list(range(1, len(before) + 1)), list(range(len(before) + 1, len(graphs) + 1)))
            pair = namespace['_filterreactionpair'](SimpleNamespace(mname=np.array(graphs)), reaction)
            if pair:
                expected[tuple(tuple(sorted(Counter(s.split('+')).items())) for s in pair)] += 1
        self.assertEqual(rr.reactionabcd_counts(observations), expected)

    def test_isomer_formula_not_cancelled_or_coalesced(self):
        a, b = species('[C][C][O]', 'C2O'), species('[C][O][C]', 'C2O')
        record = rr.normalize_reaction([a, a, b], [b, b, b])
        self.assertEqual([x['coefficient'] for x in record['before']], [2])
        self.assertEqual([x['coefficient'] for x in record['after']], [2])
        self.assertNotEqual(record['before'][0]['id'], record['after'][0]['id'])
        o = species('[O]', 'O')
        record = rr.normalize_reaction([a, b], [o])
        text = rr._term_text(record, 'formula', {t['id']: '#' for t in record['before'] + record['after']})
        self.assertEqual(text.count('`C2O`'), 2)
        self.assertNotIn('2 `C2O`', text)

    def test_duplicates_directions_and_canonical_spelling(self):
        o, oo = species('[O]', 'O'), species('[O][O]', 'O2')
        forward = rr.normalize_reaction([o, o], [oo])
        reverse = rr.normalize_reaction([oo], [o, o])
        self.assertEqual(forward['before'][0]['coefficient'], 2)
        self.assertNotEqual(forward['id'], reverse['id'])
        self.assertIsNone(rr.normalize_reaction([species('[O][C][C]', 'C2O')], [species('[C][C][O]', 'C2O')]))

    def test_formula_mismatch_and_implicit_h_fail(self):
        with self.assertRaisesRegex(ValueError, 'graph/formula'):
            rr.normalize_reaction([species('[O]', 'H2O')], [species('[O]', 'O')])
        with self.assertRaisesRegex(ValueError, 'multiple formulas'):
            rr.normalize_reaction([species('[H][O][H]', 'H2O')], [species('[H][O][H]', 'OH2')])
        with self.assertRaisesRegex(ValueError, 'explicit H'):
            rr.species_record(species('[OH2]', 'H2O'))


class EvidenceTests(unittest.TestCase):
    def test_native_fifo_quotient_is_not_raw_witness_chemistry_order(self):
        g = fifo_branches()
        self.assertEqual(g.hrows(), [])
        self.assertEqual(g.plan()['groups'], [[1], [3], [2], [4]])
        self.assertEqual([w['event'] for w in g.cases()[0]['witness']], [1, 2, 3, 4])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.sqlite'; summary = save(g, path)
            with sqlite3.connect(path) as db:
                main, refs, witness, text = db.execute(
                    'SELECT mainsequence,generation_nets,witness_nets,milestones FROM members').fetchone()
                self.assertEqual(formula_sides(db, json.loads(main)), FIFO_CHEMISTRY)
                self.assertEqual(json.loads(refs), [1, 3, 2, 4])
                self.assertEqual(json.loads(witness), [1, 3, 2, 4])
                self.assertEqual(db.execute('SELECT raw_events,parents FROM netinstances ORDER BY id').fetchall(),
                                 [('[1]', '[]'), ('[3]', '[]'), ('[2]', '[1]'), ('[4]', '[2,3]')])
                intervals = json.loads(text)['net_witness_intervals']
                self.assertEqual([(intervals[str(n)]['min_position'], intervals[str(n)]['max_position'])
                                  for n in (1, 2, 3, 4)], [(0, 0), (2, 2), (1, 1), (3, 3)])
            self.assertEqual(rr.validate_evidence(path), summary)

    def test_crossing_same_h_intervals_preserve_full_mapping_and_branches(self):
        g = crossing_h_nets()
        self.assertEqual(g.plan()['groups'], [[1, 3], [2, 4], [5]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.sqlite'; summary = save(g, path)
            with sqlite3.connect(path) as db:
                refs, witness, text = db.execute(
                    'SELECT generation_nets,witness_nets,milestones FROM members').fetchone()
                self.assertEqual(json.loads(refs), [1, 2, 3])
                self.assertEqual(json.loads(witness), [1, 2, 1, 2, 3])
                milestones = json.loads(text)
                self.assertEqual(milestones['display_order'], 'first_raw_witness_appearance_per_phase')
                self.assertFalse(milestones['linear_chemical_sequence'])
                self.assertEqual(milestones['position_basis'], 'zero_based_full_case_witness')
                intervals = milestones['net_witness_intervals']
                self.assertEqual(intervals['1'], dict(min_position=0, max_position=2, witness_count=2,
                    noncontiguous=True, interleaving_gaps=[[1, 1]]))
                self.assertEqual(intervals['2'], dict(min_position=1, max_position=3, witness_count=2,
                    noncontiguous=True, interleaving_gaps=[[2, 2]]))
                self.assertEqual(intervals['3'], dict(min_position=4, max_position=4, witness_count=1,
                    noncontiguous=False, interleaving_gaps=[]))
                self.assertEqual(db.execute('SELECT parents FROM netinstances ORDER BY id').fetchall(),
                                 [('[]',), ('[]',), ('[1,2]',)])
            self.assertEqual(rr.validate_evidence(path), summary)

    def test_null_exchange_keeps_atoms_parents_members_and_no_equation(self):
        g = water_exchange()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.sqlite'
            summary = save(g, path)
            self.assertEqual((summary['null_nets'], summary['members']), (1, 2))
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute('SELECT count(*) FROM reactions').fetchone()[0], 0)
                row = db.execute('SELECT raw_events,before_ids,after_ids,parents,membermask,reaction,flags FROM netinstances').fetchone()
                self.assertEqual(row[:6], ('[1]', '[1,2]', '[3,4]', '[]', '0x3', None))
                self.assertIn('NULL_CHEMISTRY', row[6])
                self.assertEqual(db.execute('SELECT count(*) FROM members').fetchone()[0], 2)
            self.assertEqual(rr.validate_evidence(path), summary)

    def test_global_count_not_multiplied_by_final_members(self):
        g = Graph({0: 'H', 1: 'Cl', 2: 'H', 3: 'Cl'})
        a = g.compound((0, 1, 2, 3), ((0, 1, 1), (1, 3, 1), (3, 2, 1)))
        g.event([a], [((0, 1), ((0, 1, 1),)), ((2, 3), ((2, 3, 1),))])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.sqlite'; save(g, path)
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute('SELECT raw_count,net_count FROM reactions').fetchall(), [(1, 1)])
                self.assertEqual(db.execute('SELECT raw_count,net_count FROM reaction_products').fetchall(), [(1, 1)])
                self.assertEqual(db.execute('SELECT membermask FROM netinstances').fetchone()[0], '0x3')
            rr.validate_evidence(path)

    def test_equal_chemistry_different_atoms_merge_paths_but_supply_variants_survive(self):
        g = Graph({0: 'H', 1: 'Cl', 2: 'Cl', 3: 'H', 4: 'Cl', 5: 'Cl'})
        a = g.compound((0, 1, 2), ((0, 1, 1), (1, 2, 1)))
        b = g.compound((3, 4, 5), ((3, 4, 1), (4, 5, 1)))
        g.event([a], [((0, 1), ((0, 1, 1),)), ((2,), ())])
        g.event([b], [((3, 4), ((3, 4, 1),)), ((5,), ())])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.sqlite'; save(g, path)
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute('SELECT raw_count,net_count FROM reactions').fetchall(), [(2, 2)])
                self.assertEqual(db.execute('SELECT count(*) FROM path_groups').fetchone()[0], 1)
                rows = db.execute('SELECT path_group,generation_nets,case_json FROM members ORDER BY id').fetchall()
                self.assertEqual(rows[0][0], rows[1][0])
                self.assertNotEqual(rows[0][1], rows[1][1])
                self.assertNotEqual(json.loads(rows[0][2])['final_origins'], json.loads(rows[1][2])['final_origins'])
            rr.validate_evidence(path)

    def test_h_integrated_closure_imports_external_preparation(self):
        g = external()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.sqlite'; summary = save(g, path)
            self.assertEqual((summary['source_events'], summary['integrated_nets']), (3, 2))
            with sqlite3.connect(path) as db:
                rows = db.execute('SELECT id,raw_events,parents,membermask FROM netinstances ORDER BY id').fetchall()
                provider = next(r for r in rows if 1 in json.loads(r[1]))
                preparation = next(r for r in rows if json.loads(r[1]) == [2])
                self.assertEqual(json.loads(provider[1]), [1, 3])
                self.assertEqual(json.loads(provider[2]), [preparation[0]])
                self.assertTrue(all(r[3] == '0x1' for r in rows))
                self.assertEqual(db.execute('SELECT sum(raw_count),sum(net_count) FROM reaction_products').fetchone(), (3, 2))
            rr.validate_evidence(path)

    def test_full_witness_not_local_transitions_and_all_late_history(self):
        g = Graph({0: 'C', 1: 'O', 2: 'O'})
        stock = g.compound((0, 1, 2), ((0, 1, 1), (1, 2, 1)))
        co2, = g.event([stock], [((0, 1, 2), ((0, 1, 1), (0, 2, 1)))])
        reform, = g.event([co2], [((0, 1, 2), ((0, 1, 1), (1, 2, 1)))])
        final, = g.event([reform], [((0, 1, 2), ((0, 1, 1), (0, 2, 1)))])
        cases = g.cases()
        cases[0].update(first_generation_event=1, first_generation_component=co2,
                        first_generation_trace_index=0, transitions=[dict(event=3)],
                        failed_nn_attempts=[dict(formation_event=1, break_event=2, witness_events=[1, 2])])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.sqlite'; save(g, path, cases)
            with sqlite3.connect(path) as db:
                row = db.execute('SELECT mainsequence,postsequence,witness_nets,case_json FROM members').fetchone()
                self.assertEqual([len(json.loads(s)) for s in row[:3]], [1, 2, 3])
                self.assertEqual(json.loads(row[3]), cases[0])
            rr.validate_evidence(path)

    def test_internal_milestone_not_fabricated_at_boundary(self):
        g = Graph({0: 'C', 1: 'O', 2: 'O', 3: 'H', 4: 'N'})
        stock = g.compound((0, 1, 2, 3), ((0, 1, 1), (0, 2, 1), (0, 3, 1)))
        nitrogen = g.compound((4,))
        first, h = g.event([stock], [((0, 1, 2), ((0, 1, 1), (0, 2, 1))), ((3,), ())])
        changed, = g.event([first, h], [((0, 1, 2, 3), ((0, 1, 1), (0, 2, 1), (1, 3, 1)))])
        final, h = g.event([changed], [((0, 1, 2), ((0, 1, 1), (0, 2, 1))), ((3,), ())])
        g.event([nitrogen, h], [((3, 4), ((3, 4, 1),))])
        cases = g.cases()
        cases[0].update(first_generation_event=1, first_generation_component=first, first_generation_trace_index=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.sqlite'; save(g, path, cases)
            with sqlite3.connect(path) as db:
                milestones = json.loads(db.execute('SELECT milestones FROM members').fetchone()[0])
                self.assertTrue(milestones['first_generation_event']['raw_only'])
                self.assertTrue(milestones['first_generation_event']['target_internal'])
                self.assertEqual(milestones['generation_post_overlap'], [1])
                b = db.execute('SELECT before_ids,after_ids,internal FROM netinstances WHERE id=1').fetchone()
                self.assertIn(first, json.loads(b[2]))
                self.assertNotIn(first, json.loads(b[0]) + json.loads(b[1]))
            rr.validate_evidence(path)

    def test_failed_nn_witnesses_not_erased_by_generation_projection(self):
        g = Graph({0: 'N', 1: 'N', 2: 'H', 3: 'C'})
        donor = g.compound((0, 2), ((0, 2, 1),))
        n1, carbon = g.compound((1,)), g.compound((3,))
        n0, h = g.event([donor], [((0,), ()), ((2,), ())])
        failed, = g.event([n0, n1], [((0, 1), ((0, 1, 1),))])
        n0, n1 = g.event([failed], [((0,), ()), ((1,), ())])
        joined, = g.event([n0, n1, h], [((0, 1, 2), ((0, 1, 1), (0, 2, 1)))])
        final, h = g.event([joined], [((0, 1), ((0, 1, 1),)), ((2,), ())])
        g.event([carbon, h], [((2, 3), ((2, 3, 1),))])
        cases = g.cases()
        cases[0].update(first_generation_component=failed, first_generation_event=2,
            first_nn_event=2, productive_nn_event=4,
            transitions=[dict(event=4), dict(event=5)],
            failed_nn_attempts=[dict(formation_event=2, break_event=3, witness_events=[2, 3])])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.sqlite'; save(g, path, cases)
            with sqlite3.connect(path) as db:
                row = db.execute('SELECT witness_nets,case_json FROM members').fetchone()
                self.assertEqual(len(json.loads(row[0])), 5)
                self.assertEqual(json.loads(row[1])['failed_nn_attempts'], cases[0]['failed_nn_attempts'])
                retained = {e for (text,) in db.execute('SELECT raw_events FROM netinstances') for e in json.loads(text)}
                self.assertEqual(retained, set(g.events))
            rr.validate_evidence(path)

    def test_initial_target_root_has_no_invented_reaction(self):
        g = Graph({0: 'H', 1: 'Cl'})
        cid = g.compound((0, 1), ((0, 1, 1),))
        cases = g.cases()
        cases[0]['witness'] = [dict(event=0, before=[], after=[cid], disposition='initial')]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.sqlite'; summary = save(g, path, cases)
            self.assertEqual((summary['members'], summary['integrated_nets']), (1, 0))
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute('SELECT membermask FROM roots').fetchone()[0], '0x1')
                self.assertEqual(db.execute('SELECT mainsequence FROM members').fetchone()[0], '[]')
            rr.validate_evidence(path)

    def test_direct_bound_h_stays_raw_not_fake_free_h(self):
        g = Graph({0: 'O', 1: 'H', 2: 'H', 3: 'Cl'})
        a = g.compound((0, 1), ((0, 1, 1),)); b = g.compound((2, 3), ((2, 3, 1),))
        g.event([a, b], [((0, 1, 2), ((0, 1, 1), (0, 2, 1))), ((3,), ())])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.sqlite'; save(g, path)
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute('SELECT count(*) FROM hydrogen_flow').fetchone()[0], 0)
                self.assertEqual(db.execute('SELECT raw_count,net_count FROM reactions').fetchall(), [(1, 1)])
            rr.validate_evidence(path)

    def test_coupled_and_multicenter_flags_are_distinct(self):
        for multicenter in (False, True):
            with self.subTest(multicenter=multicenter), tempfile.TemporaryDirectory() as tmp:
                g = external()
                if multicenter:
                    row = list(g.components[1])
                    bonds = json.loads(row[3]) + ['0-3-1']
                    row[3] = json.dumps(bonds)
                    atoms = json.loads(row[2])
                    row[1] = rr.typed_signature(tuple(g.symbols[a] for a in atoms),
                        tuple((atoms.index(a), atoms.index(b), o)
                              for a, b, o in (map(int, bond.split('-')) for bond in bonds)))
                    g.components[1] = tuple(row)
                kind = 'MULTICENTER' if multicenter else 'COUPLED_TRANSFER'
                self.assertEqual({json.loads(t)['classification'] for _, t in g.hrows()}, {kind})
                path = Path(tmp) / 'run.sqlite'; save(g, path)
                expected = 'MULTISITE_OBSERVED' if multicenter else 'COUPLED_TRANSFER'
                unwanted = 'COUPLED_TRANSFER' if multicenter else 'MULTISITE_OBSERVED'
                with sqlite3.connect(path) as db:
                    flags = [json.loads(t) for t, in db.execute('SELECT flags FROM netinstances')]
                    self.assertEqual(sum(expected in f for f in flags), 1)
                    self.assertTrue(all(unwanted not in f for f in flags))
                    totals = Counter()
                    for text, in db.execute('SELECT flags FROM reaction_products'):
                        totals.update(json.loads(text))
                    self.assertEqual(totals, {expected: 1})
                rr.validate_evidence(path)

    def test_unselected_root_graph_inventory_and_bonds_are_checked(self):
        changes = [
            (2, '[7]', 'bond outside'),
            (2, '[7,7]', 'duplicate atoms'),
            (2, '[7,999]', 'bond outside|unknown atom'),
            (3, '[]', 'disconnected component'),
            (3, '["7-8-1","8-7-1"]', 'duplicate bond'),
            (3, '["7-9-1"]', 'bond outside'),
            (1, '[O]', 'graph/formula'),
        ]
        for field, value, error in changes:
            with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as tmp:
                g = external(); g.symbols.update({7: 'O', 8: 'O'})
                cid = g.compound((7, 8), ((7, 8, 1),))
                row = list(g.components[cid]); row[field] = value; g.components[cid] = tuple(row)
                with self.assertRaisesRegex(ValueError, error):
                    save(g, Path(tmp) / 'bad.sqlite')
        with tempfile.TemporaryDirectory() as tmp:
            g = external(); g.symbols.update({7: 'O', 8: 'O'})
            cid = g.compound((7, 8), ((7, 8, 1),))
            row = list(g.components[cid]); row[1], row[4] = '[O]', 'O'; g.components[cid] = tuple(row)
            with self.assertRaisesRegex(ValueError, 'graph atom inventory'):
                save(g, Path(tmp) / 'bad.sqlite')

    def test_same_equation_from_root_and_nonroot_counts_each_actual_event(self):
        g, cases = co2_paths([3])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.sqlite'; summary = save(g, path, cases)
            self.assertEqual((summary['source_events'], summary['integrated_nets']), (3, 3))
            with sqlite3.connect(path) as db:
                forward = db.execute('SELECT reaction FROM events WHERE id=1').fetchone()[0]
                self.assertEqual(db.execute('SELECT raw_count,net_count FROM reactions WHERE id=?',
                                           (forward,)).fetchone(), (2, 2))
                self.assertEqual(db.execute('SELECT raw_count,net_count FROM reaction_products WHERE reaction=?',
                                           (forward,)).fetchone(), (2, 2))
                self.assertEqual(db.execute('SELECT membermask FROM roots').fetchall(), [('0x1',)])
            rr.validate_evidence(path)

    def test_missing_parts_members_or_final_target_fail(self):
        for change, message in ((lambda g, c: c.clear(), 'member coverage'),
            (lambda g, c: c[0].update(first_generation_component=999), 'first generation'),
            (lambda g, c: c[0]['witness'][-1].update(after=[1]), 'first generation|final target'),
            (lambda g, c: c[0].update(final_birth=999), 'target/birth')):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as tmp:
                g = external(); cases = g.cases(); change(g, cases)
                with self.assertRaisesRegex(ValueError, message):
                    save(g, Path(tmp) / 'bad.sqlite', cases)
        g = intervening(); row = list(g.events[2]); row[4] = '[]'; g.events[2] = tuple(row)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, 'dependencies'):
            save(g, Path(tmp) / 'bad.sqlite')

    def test_occurrence_balance_precedes_species_cancellation(self):
        g = water_exchange(); row = list(g.components[3]); row[2] = '[0,1,5]'; row[3] = '["0-1-1","0-5-1"]'; g.components[3] = tuple(row)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, 'atom imbalance'):
            save(g, Path(tmp) / 'bad.sqlite')

    def test_independent_replay_detects_counts_null_parent_and_member_tamper(self):
        changes = ['UPDATE reactions SET net_count=net_count+1',
                   "UPDATE netinstances SET parents='[999]' WHERE id=1",
                   "UPDATE members SET witness_nets='[]'",
                   'DELETE FROM members']
        for change in changes:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'run.sqlite'; save(external(), path)
                with sqlite3.connect(path) as db:
                    db.execute(change)
                with self.assertRaises(ValueError):
                    rr.validate_evidence(path)


class RefreshTests(unittest.TestCase):
    def test_refresh_changes_display_only_and_regenerates_both_views_without_orphans(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source, stage = root / 'old', root / 'fresh'
            original = legacy_stage(source, fifo_branches())
            (source / 'unlisted-note.md').write_text('not an exporter-owned file\n')
            before_files = {str(p.relative_to(source)): digest(p) for p in source.rglob('*') if p.is_file()}
            source_db = source / 'evidence/DAP-2_1.sqlite'
            with sqlite3.connect(source_db) as db:
                schema = db.execute('SELECT sql FROM sqlite_master ORDER BY name').fetchall()
                tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
                before = {t: db.execute(f'SELECT * FROM {t} ORDER BY id').fetchall() for t in tables}
                old_main = json.loads(before['members'][0][4])
                self.assertEqual(formula_sides(db, old_main), [FIFO_CHEMISTRY[i] for i in (0, 2, 1, 3)])
            # No source planning/typing/canonicalization or scientific replay in refresh.
            with patch.object(rr, '_populate', side_effect=AssertionError('no source replay')), \
                 patch.object(rr.eq, 'plan_equations', side_effect=AssertionError('no replanning')), \
                 patch.object(rr, 'species_record', side_effect=AssertionError('no canonicalization')), \
                 patch.object(rr, '_worker', side_effect=AssertionError('no workers')):
                result = rr.refresh_display(refresh_input=source, staging_output_root=stage)
            self.assertEqual(before_files, {str(p.relative_to(source)): digest(p)
                                           for p in source.rglob('*') if p.is_file()})
            target_db = stage / 'evidence/DAP-2_1.sqlite'
            self.assertNotEqual(source_db.stat().st_ino, target_db.stat().st_ino)
            with sqlite3.connect(target_db) as db:
                self.assertEqual(db.execute('SELECT sql FROM sqlite_master ORDER BY name').fetchall(), schema)
                after = {t: db.execute(f'SELECT * FROM {t} ORDER BY id').fetchall() for t in tables}
                for table in set(tables) - {'members', 'path_groups'}:
                    self.assertEqual(after[table], before[table], table)
                for old, new in zip(before['members'], after['members']):
                    self.assertEqual((new[:3], new[-1]), (old[:3], old[-1]))
                    self.assertEqual(new[8], old[8])  # Full raw event -> NET mapping.
                self.assertNotEqual(after['path_groups'], before['path_groups'])
                main = json.loads(after['members'][0][4])
                self.assertEqual(formula_sides(db, main), FIFO_CHEMISTRY)
                pid = after['members'][0][3]
                page = (stage / 'paths/DAP-2_CO2-000001.md').read_text()
                self.assertIn(f'## {pid}', page)
                for heading, field in (('分子式序列', 'formula'), ('SMILES 序列', 'graph')):
                    section = page.split(f'#### {heading}\n', 1)[1].split('<details>', 1)[0].split('#### ', 1)[0]
                    lines = re.findall(r'^\d+\. (.*)$', section, re.M)
                    self.assertEqual(len(lines), 4)
                    for line, rid in zip(lines, main):
                        self.assertIn(f'.md#{rid})', line)
                        terms = db.execute('SELECT before_terms,after_terms FROM reactions WHERE id=?', (rid,)).fetchone()
                        sides = []
                        for side in terms:
                            labels = []
                            for sid, n in json.loads(side):
                                label = db.execute(f'SELECT {field} FROM species WHERE id=?', (sid,)).fetchone()[0]
                                labels.append((f'{n} ' if n > 1 else '') + f'`{label}`')
                            sides.append(' + '.join(labels))
                        chemical = re.sub(r' \[[^\]]+\]\([^)]*\)', '', line.split(' （')[0])
                        self.assertEqual(chemical, ' → '.join(sides))
            checks = result['refresh']['immutable_table_checks']['evidence/DAP-2_1.sqlite']
            self.assertTrue(checks['unchanged'])
            self.assertEqual(checks['before'], checks['after'])
            self.assertEqual(set(checks['before']), set(tables) - {'path_groups'})
            for table, info in checks['before'].items():
                self.assertEqual(info['rows'], len(before[table]))
            self.assertEqual(result['input_files_sha256'], original['input_files_sha256'])
            self.assertEqual(result['refresh']['source_report_sha256'], before_files['report.json'])
            self.assertEqual(result['refresh']['original_report_sha256'], before_files['report.json'])
            self.assertEqual(result['refresh']['source_exporter_sha256'], 'old-worker-code-sha')
            self.assertTrue(result['refresh']['exporter_file_hash_changed'])
            self.assertIsNone(result['refresh']['source_worker_code_sha256'])
            self.assertIn('not proof of imported worker code', result['refresh']['source_exporter_hash_scope'])
            self.assertFalse(result['refresh']['initial_input_snapshot_rechecked'])
            self.assertEqual(result['semantic_validation'], 'NOT_PERFORMED')
            self.assertNotIn('unlisted-note.md', result['files'])
            self.assertFalse((stage / 'unlisted-note.md').exists())
            retired = result['refresh']['omitted_source_output_paths']
            self.assertIn('paths/DAP-2_CO2-999999.md', retired)
            self.assertIn('catalog/DAP-2-reactions-000002.md', retired)
            self.assertTrue(all(not (stage / p).exists() for p in retired))
            self.assertEqual(set(result['files']), {str(p.relative_to(stage)) for p in stage.rglob('*')
                                                   if p.is_file() and p.name != 'report.json'})
            for relative, info in result['files'].items():
                self.assertEqual((digest(stage / relative), (stage / relative).stat().st_size),
                                 (info['sha256'], info['bytes']))
            for relative in ('README.md', 'formula/DAP-2_CO2.md', 'smiles/DAP-2_CO2.md'):
                self.assertIn('首次出现展示，不是宏步骤执行顺序', (stage / relative).read_text())
            rr.validate_evidence(target_db)  # Also supports unchanged old metadata wording.
            assert_links(self, stage)

    def test_refresh_crossing_h_intervals_and_postgeneration_are_rebuilt(self):
        for g, cases in ((crossing_h_nets(), None), co2_paths([5])):
            with self.subTest(events=len(g.events)), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); source, stage = root / 'old', root / 'fresh'
                # Preserve an early first-generation split for the post-phase fixture.
                if cases is not None:
                    with patch.object(g, 'cases', return_value=cases):
                        legacy_stage(source, g)
                else:
                    legacy_stage(source, g)
                result = rr.refresh_display(refresh_input=source, staging_output_root=stage)
                with sqlite3.connect(stage / 'evidence/DAP-2_1.sqlite') as db:
                    main, post, witness, milestones = db.execute(
                        'SELECT mainsequence,postsequence,witness_nets,milestones FROM members').fetchone()
                    if cases is None:
                        self.assertEqual(json.loads(witness), [1, 2, 1, 2, 3])
                        self.assertEqual(json.loads(milestones)['net_witness_intervals']['1']['interleaving_gaps'], [[1, 1]])
                    else:
                        self.assertEqual((len(json.loads(main)), len(json.loads(post))), (1, 4))
                self.assertTrue(result['refresh']['immutable_table_checks']['evidence/DAP-2_1.sqlite']['unchanged'])
                rr.validate_evidence(stage / 'evidence/DAP-2_1.sqlite')

    def test_refresh_rejects_changed_scientific_evidence(self):
        for statement in ('UPDATE reactions SET net_count=net_count+1',
                          "UPDATE members SET case_json='{}'",
                          "UPDATE metadata SET value='{\"changed\":true}' WHERE id='bindings'",
                          "UPDATE netinstances SET parents='[]'"):
            with self.subTest(statement=statement), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); source, stage = root / 'old', root / 'fresh'
                legacy_stage(source, fifo_branches())
                with sqlite3.connect(source / 'evidence/DAP-2_1.sqlite') as db:
                    db.execute(statement)
                with patch.object(rr, '_refresh_evidence', side_effect=AssertionError('must check hashes first')):
                    with self.assertRaisesRegex(ValueError, 'changed.*(evidence|manifest)'):
                        rr.refresh_display(refresh_input=source, staging_output_root=stage)
                self.assertFalse((stage / 'report.json').exists())

    def test_refresh_rebuilds_group_counts_and_keeps_original_report_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'old'
            g, cases = co2_paths([3, 3])
            with patch.object(g, 'cases', return_value=cases):
                report = legacy_stage(source, g)
            bank = source / 'evidence/DAP-2_1.sqlite'
            with sqlite3.connect(bank) as db:
                pid, product, main, post = db.execute('SELECT * FROM path_groups').fetchone()
                db.execute('INSERT INTO path_groups VALUES (?,?,?,?)', ('obsolete-group', product, main, post))
                db.execute("UPDATE members SET path_group='obsolete-group' WHERE id=1")
            report['runs'][0]['tables']['path_groups'] = 2
            # Old workers can hash the newly edited on-disk exporter at completion.
            report['exporter_sha256'] = digest(rr.__file__)
            report['files']['evidence/DAP-2_1.sqlite'] = dict(bytes=bank.stat().st_size, sha256=digest(bank))
            (source / 'report.json').write_text(json.dumps(report))
            original_sha = digest(source / 'report.json')
            first = rr.refresh_display(refresh_input=source, staging_output_root=root / 'first')
            second = rr.refresh_display(refresh_input=root / 'first', staging_output_root=root / 'second')
            self.assertEqual(first['runs'][0]['tables']['path_groups'], 1)
            self.assertEqual(first['runs'][0]['tables']['members'], 2)
            self.assertFalse(first['refresh']['exporter_file_hash_changed'])
            self.assertIsNone(first['refresh']['source_worker_code_sha256'])
            self.assertEqual(first['refresh']['display_revision'], 'first-raw-witness-appearance-v1')
            self.assertEqual(second['refresh']['original_report_sha256'], original_sha)
            self.assertEqual(second['refresh']['source_report_sha256'], digest(root / 'first/report.json'))
            self.assertFalse(second['refresh']['exporter_file_hash_changed'])
            with sqlite3.connect(root / 'second/evidence/DAP-2_1.sqlite') as db:
                self.assertEqual(db.execute('SELECT count(*) FROM path_groups').fetchone()[0], 1)
                self.assertEqual(db.execute('SELECT DISTINCT path_group FROM members').fetchall(), [(pid,)])
            rr.validate_evidence(root / 'second/evidence/DAP-2_1.sqlite')
            assert_links(self, root / 'second')

    def test_refresh_all_banks_are_verified_before_any_display_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in (1, 2):
                sealed_fixture(root, f'DAP-2_{seed}')
            source, stage = root / 'old', root / 'fresh'
            rr.run_report(output_root=root, staging_output_root=source)
            with sqlite3.connect(source / 'evidence/DAP-2_2.sqlite') as db:
                db.execute('UPDATE reactions SET raw_count=raw_count+1')
            with patch.object(rr, '_refresh_evidence', side_effect=AssertionError('must verify all banks first')):
                with self.assertRaisesRegex(ValueError, 'changed.*(evidence|manifest)'):
                    rr.refresh_display(refresh_input=source, staging_output_root=stage)
            self.assertFalse((stage / 'report.json').exists())

    def test_refresh_requires_complete_manifest_safe_fresh_destination_and_closed_banks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'old'
            with self.assertRaisesRegex(ValueError, 'COMPLETE'):
                rr.refresh_display(refresh_input=source, staging_output_root=root / 'fresh')
            report = legacy_stage(source, fifo_branches())
            for destination in (source, source / 'nested', root, root / 'protected-upstream.sqlite',
                                root / 'protected-upstream.sqlite/child'):
                with self.subTest(destination=destination), self.assertRaisesRegex(ValueError, 'exists|overlaps'):
                    rr.refresh_display(refresh_input=source, staging_output_root=destination)
            manifest = source / 'report.json'
            report['status'] = 'RUNNING'
            manifest.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'COMPLETE'):
                rr.refresh_display(refresh_input=source, staging_output_root=root / 'fresh')
            report['status'] = 'COMPLETE_OBSERVED_REACTION_REPORT'
            report['files']['../escape.md'] = dict(bytes=0, sha256='')
            manifest.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'unsafe'):
                rr.refresh_display(refresh_input=source, staging_output_root=root / 'fresh')
            del report['files']['../escape.md']
            manifest.write_text(json.dumps(report))
            (source / 'evidence/DAP-2_1.sqlite-wal').write_bytes(b'unfinished')
            with self.assertRaisesRegex(ValueError, 'closed standalone'):
                rr.refresh_display(refresh_input=source, staging_output_root=root / 'fresh')
            self.assertFalse((root / 'fresh/report.json').exists())

    def test_refresh_cli_routes_only_explicit_refresh_options(self):
        result = dict(status='COMPLETE_OBSERVED_REACTION_REPORT', selected_runs=[], total_bytes=0, seconds=0)
        with patch('sys.argv', ['reaction_report', '--refresh-input', '/complete', '--staging-output-root', '/fresh']), \
             patch.object(rr, 'refresh_display', return_value=result) as refresh, \
             patch.object(rr, 'run_report', side_effect=AssertionError('no production run')), patch('builtins.print'):
            rr.main()
        refresh.assert_called_once_with(refresh_input='/complete', staging_output_root='/fresh')
        with patch('sys.argv', ['reaction_report', '--refresh-input', '/complete', '--staging-output-root', '/fresh',
                                '--workers', '9']), self.assertRaisesRegex(ValueError, 'without workers'):
            rr.main()


class DeliveryTests(unittest.TestCase):
    def test_public_cli_dispatches_species_report(self):
        from unittest.mock import patch
        from scripts._lib.traj2report.cli import main
        with patch('sys.argv', ['traj2report.py', 'reaction-report', '--output-root', 'source',
                               '--staging-output-root', 'fresh', '--workers', '3']):
            with patch('scripts._lib.traj2report.reaction_report.run_report') as build:
                main()
        build.assert_called_once_with(output_root='source', staging_output_root='fresh', workers=3)

    def test_json_catalog_matches_sqlite_terms_and_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp); (stage / 'evidence').mkdir()
            path = stage / 'evidence/DAP-2_1.sqlite'
            summary = save(external(), path)
            rr.render(stage, [summary])
            records = [json.loads(line) for line in (stage / 'catalog/DAP-2-reactions.jsonl').read_text().splitlines()]
            self.assertEqual([r['id'] for r in records], sorted(r['id'] for r in records))
            with sqlite3.connect(path) as db:
                expected = []
                for rid, left, right, raw, net in db.execute('SELECT * FROM reactions ORDER BY id'):
                    item = dict(id=rid, raw_count=raw, net_count=net)
                    for key, text in (('before', left), ('after', right)):
                        item[key] = []
                        for sid, n in json.loads(text):
                            graph, formula = db.execute('SELECT graph,formula FROM species WHERE id=?', (sid,)).fetchone()
                            item[key].append(dict(id=sid, graph=graph, formula=formula, coefficient=n))
                    expected.append(item)
                self.assertEqual(records, expected)
                self.assertEqual(sum(r['raw_count'] for r in records), summary['source_events'] - summary['null_raw'])
                self.assertEqual(sum(r['net_count'] for r in records), summary['integrated_nets'] - summary['null_nets'])
            self.assertEqual((stage / 'catalog/PAP-2-reactions.jsonl').read_text(), '')
            assert_links(self, stage)

    def test_every_path_expands_both_complete_sequences_and_all_members(self):
        # 21 chemistry-sequence groups / 22 members; the duplicated 49-step path
        # has 48 post-generation steps, not a 45-step cap or a representative.
        g, cases = co2_paths(list(range(1, 40, 2)) + [49, 49])
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp); (stage / 'evidence').mkdir()
            path = stage / 'evidence/DAP-2_1.sqlite'
            summary = rr.write_evidence(path, run='DAP-2_1', material='DAP-2',
                events=g.events, components=g.components, sources=g.sources, symbols=g.symbols,
                cases=cases, hrows=g.hrows(), frames=len(g.events) + 1)
            self.assertEqual((summary['members'], summary['source_events'], summary['integrated_nets']), (22, 498, 498))
            rr.render(stage, [summary])
            pages = sorted((stage / 'paths').glob('DAP-2_CO2-*.md'))
            self.assertEqual(len(pages), 2)
            self.assertEqual([p.read_text().count('\n## P') for p in pages], [20, 1])
            text = '\n'.join(p.read_text() for p in pages)
            with sqlite3.connect(path) as db:
                groups = db.execute('SELECT id,mainsequence,postsequence FROM path_groups ORDER BY id').fetchall()
                self.assertEqual(len(groups), 21)
                self.assertEqual(max(len(json.loads(post)) for _, _, post in groups), 48)
                for pid, main, post in groups:
                    block = re.search(rf'\n## {pid}\n(.*?)(?=\n## P|\Z)', text, re.S)[1]
                    initial, late = block.split('<details>\n<summary>生成后完整步骤</summary>\n', 1)
                    tail, members_text = late.split('</details>', 1)
                    for section, sequence in ((initial, json.loads(main)), (tail, json.loads(post))):
                        for heading, field in (('分子式序列', 'formula'), ('SMILES 序列', 'graph')):
                            rendered = re.search(rf'#### {heading}\n(.*?)(?=\n#### |\Z)', section, re.S)[1]
                            lines = re.findall(r'^\d+\. (.*)$', rendered, re.M)
                            self.assertEqual(len(lines), len(sequence))
                            for line, rid in zip(lines, sequence):
                                self.assertIn(f'.md#{rid})', line)
                                terms = db.execute('SELECT before_terms,after_terms FROM reactions WHERE id=?', (rid,)).fetchone()
                                sides = []
                                for side in terms:
                                    items = []
                                    for sid, n in json.loads(side):
                                        label = db.execute(f'SELECT {field} FROM species WHERE id=?', (sid,)).fetchone()[0]
                                        items.append((f'{n} ' if n > 1 else '') + f'`{label}`')
                                    sides.append(' + '.join(items))
                                # Compare actual chemical text to SQLite independently
                                # of the renderer's _term_text and _load_catalog helpers.
                                chemical = re.sub(r' \[[^\]]+\]\([^)]*\)', '', line.split(' （')[0])
                                self.assertEqual(chemical, ' → '.join(sides))
                    expected_members = db.execute('SELECT id,component FROM members WHERE path_group=? ORDER BY id', (pid,)).fetchall()
                    actual_members = re.findall(r'^- \[DAP-2_1/C(\d+)\].*members.id=(\d+)$', members_text, re.M)
                    self.assertEqual([(int(bit), int(cid)) for cid, bit in actual_members], expected_members)
                    self.assertIn('`roots.membermask`', members_text)
                    self.assertIn('`netinstances.parents`', members_text)
                self.assertEqual(len(re.findall(r'^- \[DAP-2_1/C', text, re.M)), 22)
            for view in ('formula', 'smiles'):
                main = (stage / view / 'DAP-2_CO2.md').read_text()
                roots = main.split('## 初始完整分子库存\n')[1].split('## 观测反应式：')[0]
                self.assertNotIn(' → ', roots)
                self.assertIn('22 个初始实例', roots)
                self.assertLess(main.index('### R'), main.index('## 全部路径'))
            self.assertIn('| DAP-2 | CO2 | 22 | 2 | 21 |', (stage / 'README.md').read_text())
            rr.validate_evidence(path)
            assert_links(self, stage)

    def test_sealed_generation_source_and_h_inputs_readonly_with_deleted_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); graph, _ = sealed_fixture(root)
            (root / 'README.md').unlink()
            before = {str(p): digest(p) for p in root.rglob('*') if p.is_file()}
            stage = root / 'new-report'
            result = rr.run_report(output_root=root, staging_output_root=stage)
            self.assertEqual(len(result['main_documents']), 24)
            self.assertNotIn(str(root / 'export.audit.json'), result['input_files_sha256'])
            self.assertEqual(before, {p: digest(p) for p in before})
            self.assertTrue(result['inputs_unchanged'])
            rr.validate_evidence(stage / 'evidence/DAP-2_1.sqlite')
            text = (stage / 'formula/DAP-2_H2O.md').read_text()
            self.assertIn('整合 NET 频次：**1**', text)
            self.assertNotIn('全运行 raw 次数', text)
            self.assertLess(text.index('初始完整分子库存'), text.index('观测反应式：'))
            self.assertLess(text.index('观测反应式：'), text.index('全部路径与证据'))
            self.assertLess(text.index('### R'), 1600)
            self.assertIn(f'`{graph.components[1][4]}`', text)
            self.assertIn('`[H]', text)
            self.assertIn('"COUPLED_TRANSFER":1', text)
            self.assertNotIn('"MULTISITE_OBSERVED":', text)
            readme = (stage / 'README.md').read_text()
            rows = [line for line in readme.splitlines() if re.match(r'\| (DAP-2|PAP-2|PAP-H2) \|', line)]
            self.assertEqual(len(rows), 12)
            for material in rr.eq.MATERIALS:
                for product in rr.TARGETS:
                    row = next(r for r in rows if r.startswith(f'| {material} | {product} |'))
                    for view in ('formula', 'smiles'):
                        self.assertIn(f'({view}/{material}_{product}.md)', row)
            self.assertIn('| DAP-2 | H2O | 1 | 1 | 1 |', readme)
            self.assertIn('均不是机理数', readme)
            for relative, info in result['files'].items():
                self.assertEqual(digest(stage / relative), info['sha256'])
            self.assertEqual(set(result['files']), {str(p.relative_to(stage)) for p in stage.rglob('*')
                                                   if p.is_file() and p.name != 'report.json'})
            assert_links(self, stage)
            with self.assertRaisesRegex(ValueError, 'already exists'):
                rr.run_report(output_root=root, staging_output_root=stage)

    def test_censored_null_empty_and_paginated_surfaces(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(rr, 'PAGE_SIZE', 1):
            stage = Path(tmp); (stage / 'evidence').mkdir()
            summary = save(external(censored=True), stage / 'evidence/DAP-2_1.sqlite')
            rr.render(stage, [summary])
            main = (stage / 'formula/DAP-2_H2O.md').read_text()
            self.assertIn('"OPEN_CENSORED":1', main)
            assert_links(self, stage)
        with tempfile.TemporaryDirectory() as tmp, patch.object(rr, 'PAGE_SIZE', 1):
            stage = Path(tmp); (stage / 'evidence').mkdir()
            summary = save(external(), stage / 'evidence/DAP-2_1.sqlite')
            rr.render(stage, [summary])
            self.assertTrue((stage / 'formula/DAP-2_H2O-reactions-000002.md').is_file())
            self.assertIn('后续反应式', (stage / 'formula/DAP-2_H2O.md').read_text())
            assert_links(self, stage)
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp); (stage / 'evidence').mkdir()
            summary = save(water_exchange(), stage / 'evidence/DAP-2_1.sqlite')
            rr.render(stage, [summary])
            text = (stage / 'formula/DAP-2_H2O.md').read_text()
            self.assertIn('净物种不变的 NET 另存次数：1', text)
            self.assertIn('最终成员数：2', text)
            self.assertIn('未运行', (stage / 'formula/PAP-2_H2O.md').read_text())
            assert_links(self, stage)

    def test_spawn_nine_synthetic_runs_no_fixed_member_or_label_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for material in reversed(rr.eq.MATERIALS):
                for seed in (8, 13, 312):
                    sealed_fixture(root, f'{material}_{seed}')
            parallel = rr.run_report(output_root=root, staging_output_root=root / 'parallel', workers=2)
            serial = rr.run_report(output_root=root, staging_output_root=root / 'serial')
            self.assertEqual(len(parallel['runs']), 9)
            self.assertEqual(parallel['files'], serial['files'])
            self.assertEqual(len(parallel['main_documents']), 24)
            for material in rr.eq.MATERIALS:
                text = (root / f'parallel/formula/{material}_H2O.md').read_text()
                self.assertIn('整合 NET 频次：**3**', text)
            assert_links(self, root / 'parallel')

    def test_wal_source_preserved_and_invalid_bank_no_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); _, connection = sealed_fixture(root, wal=True)
            try:
                source = root / 'runtime/DAP-2_1.sqlite'
                wal = Path(str(source) + '-wal')
                before = (digest(source), digest(wal))
                rr.run_report(output_root=root, staging_output_root=root / 'stage')
                self.assertEqual((digest(source), digest(wal)), before)
            finally:
                connection.close()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); sealed_fixture(root)
            bank = root / 'runtime/chemical/DAP-2_1.generation.sqlite'
            with sqlite3.connect(bank) as db:
                db.execute('DELETE FROM cases')
            with self.assertRaisesRegex(ValueError, 'hash'):
                rr.run_report(output_root=root, staging_output_root=root / 'failed', workers=2)
            self.assertFalse((root / 'failed/report.json').exists())

    def test_fail_closed_parameters(self):
        for n in (0, -1, 1.5, True):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, 'positive integer'):
                rr.run_report(output_root='/missing', staging_output_root='/missing2', workers=n)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'keep.sqlite'; path.write_text('keep')
            with self.assertRaises(FileExistsError):
                save(external(), path)
            self.assertEqual(path.read_text(), 'keep')


if __name__ == '__main__':
    unittest.main()