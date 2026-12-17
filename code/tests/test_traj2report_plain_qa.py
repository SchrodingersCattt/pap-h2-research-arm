"""Independent checker tests: sealed real SQLite fixtures, rehashed tampering.

Production normalization is used only to produce fixtures, never expectations.
All files modified here belong to TemporaryDirectory instances.
"""
import ast
import copy
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts._lib.traj2report import plain
from scripts._lib.traj2report.core import digest
from scripts.qa import traj2report_plain as qa
from test_traj2report_equations import Graph, external, sealed_fixture
from test_traj2report_plain import current_h_location, long_carrier_path, project, transient_co2_h_macro
from test_traj2report_reaction_report import co2_paths, crossing_h_nets, fifo_branches, water_exchange


def write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def row(graph, formula):
    return (0, graph, '[]', '[]', formula, 0, 0)


def temporary_co2():
    """CO2 inside a SAME-H macro is consumed; final CO2 is born later."""
    g = Graph({0: 'C', 1: 'O', 2: 'O', 3: 'H', 4: 'H'})
    initial = g.compound((0, 1, 2, 3, 4), ((0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 4, 1)))
    temporary, h1, h2 = g.event([initial], [((0, 1, 2), ((0, 1, 1), (0, 2, 1))),
                                          ((3,), ()), ((4,), ())])
    formate, = g.event([temporary, h1, h2], [((0, 1, 2, 3, 4),
                                            ((0, 1, 1), (0, 2, 1), (1, 3, 1), (0, 4, 1)))])
    g.event([formate], [((0, 1, 2), ((0, 1, 1), (0, 2, 1))), ((3, 4), ((3, 4, 1),))])
    cases = g.cases()
    cases[0].update(first_generation_event=1, first_generation_component=temporary,
                    transitions=[dict(event=1)])
    return g, cases


class IndependentCarrierTests(unittest.TestCase):
    """Known physics expectations never come from the production path planner."""
    def replay(self, g, cases=None):
        db = g.db()
        self.addCleanup(db.close)
        source = qa.Source(db, max(20, len(g.events) + 1))
        qa.check_atom_elements(source, g.symbols)
        case = (g.cases() if cases is None else cases)[0]
        return source, qa.replay_carriers(source, case, source.groups(), g.symbols)

    def test_co2_inside_h_macro_not_reader_endpoint(self):
        g, cases = temporary_co2()
        source, path = self.replay(g, cases)
        self.assertEqual(source.groups(), [[1, 2], [3]])
        moves = path['physical_steps']
        self.assertEqual([m['net'] for m in moves], [0, 1])
        self.assertEqual(source.rows[moves[0]['after_state']['components'][0]][4], 'CH2O2')
        self.assertEqual(path['final_carrier_state']['components'], [cases[0]['component']])
        self.assertEqual(path['selected_nets'], [0, 1])

    def test_loop_erasure_is_full_state_not_formula_and_keeps_last_exit(self):
        g, cases = co2_paths([5])
        _, path = self.replay(g, cases)
        states = [path['initial_carrier_state']] + [s['after_state'] for s in path['physical_steps']]
        self.assertEqual(states[0]['signature'], states[2]['signature'])
        self.assertNotEqual(states[0]['signature'], states[1]['signature'])
        self.assertNotEqual(states[0]['components'], states[2]['components'])
        self.assertEqual(path['selected_nets'], [4])
        self.assertEqual(qa.erase_loops(['A', 'B', 'C', 'B', 'D']), [0, 3])
        self.assertEqual(qa.erase_loops(['A', 'B', 'A']), [])

    def test_final_h_identity_changes_full_marked_state_despite_chemical_null(self):
        g = water_exchange()
        source, path = self.replay(g)
        self.assertNotEqual(path['initial_carrier_state']['signature'], path['final_carrier_state']['signature'])
        self.assertEqual(path['selected_nets'], [0])
        b = qa.boundary(source, [1])
        self.assertIsNone(qa.normalize(*([source.rows[c] for c in b[s]] for s in ('before', 'after'))))
        self.assertEqual(path['final_carrier_state']['final_atoms_in_carriers'], [0, 1, 4])
        self.assertRegex(path['final_carrier_state']['signature'], r'^[a-f0-9]{64}$')

    def test_two_nitrogen_anchor_carriers_merge_without_local_milestones(self):
        g = Graph({0: 'N', 1: 'N'})
        a, b = g.compound((0,)), g.compound((1,))
        target, = g.event([a, b], [((0, 1), ((0, 1, 1),))])
        cases = g.cases()
        cases[0]['transitions'] = []
        _, path = self.replay(g, cases)
        self.assertEqual(path['initial_carrier_state']['anchor_components'], [[0, a], [1, b]])
        self.assertEqual(path['initial_carrier_state']['components'], [a, b])
        self.assertEqual(path['final_carrier_state']['components'], [target])

    def test_global_source_pass_not_case_times_all_nets_and_wrong_order_rejected(self):
        g = fifo_branches()
        db = g.db()
        self.addCleanup(db.close)
        source = qa.Source(db, 20)
        groups = source.groups()
        with patch.object(qa, 'boundary', wraps=qa.boundary) as count:
            qa.replay_all_carriers(source, g.cases(), groups, g.symbols)
        self.assertEqual(count.call_count, len(groups))
        with self.assertRaisesRegex(ValueError, 'current physical carrier'):
            qa.replay_all_carriers(source, g.cases(), [[2], [1], [3], [4]], g.symbols)

    def test_source_typing_not_smiles_atom_order_and_wrong_types_rejected(self):
        g = water_exchange()
        source, _ = self.replay(g)
        wrong = dict(g.symbols)
        wrong[0], wrong[1] = wrong[1], wrong[0]
        with self.assertRaisesRegex(ValueError, 'typed component full graph'):
            qa.check_atom_elements(source, wrong)
        wrong.pop(0)
        with self.assertRaisesRegex(ValueError, 'source coverage'):
            qa.check_atom_elements(source, wrong)

    def test_role_coloring_canonicalizes_renumbering_but_not_other_final_atoms(self):
        g = Graph({0: 'C', 1: 'O', 2: 'O', 3: 'O'})
        wrong = g.compound((0, 1, 3), ((0, 1, 1), (0, 3, 1)))
        right = g.compound((0, 1, 2), ((0, 1, 1), (0, 2, 1)))
        db = g.db()
        self.addCleanup(db.close)
        source = qa.Source(db, 20)
        old = qa.carrier_state(source, {wrong}, {0}, {0, 1, 2}, g.symbols)
        new = qa.carrier_state(source, {right}, {0}, {0, 1, 2}, g.symbols)
        self.assertNotEqual(old['signature'], new['signature'])
        renamed = Graph({7: 'C', 11: 'O', 13: 'O'})
        cid = renamed.compound((13, 7, 11), ((7, 11, 1), (7, 13, 1)))
        other_db = renamed.db()
        self.addCleanup(other_db.close)
        other = qa.Source(other_db, 20)
        same = qa.carrier_state(other, {cid}, {7}, {7, 11, 13}, renamed.symbols)
        self.assertEqual(new['signature'], same['signature'])

    def test_remote_bond_order_changes_full_state_not_just_local_environment(self):
        g = long_carrier_path(4)
        db = g.db()
        self.addCleanup(db.close)
        source = qa.Source(db, 20)
        base = source.comp(1)
        old = qa.carrier_state(source, {1}, {0}, {0, 1, 2}, g.symbols)
        changed = dict(base, bonds=tuple((a, b, 2 if a == 5 else n) for a, b, n in base['bonds']))
        with patch.object(source, 'comp', return_value=changed):
            new = qa.carrier_state(source, {1}, {0}, {0, 1, 2}, g.symbols)
        self.assertNotEqual(old['signature'], new['signature'])


class NormalizationTests(unittest.TestCase):
    def test_full_isomer_counters_cancel_only_same_species_and_native_repetition(self):
        a, b = row('[C][C][O]', 'C2O'), row('[C][O][C]', 'C2O')
        record = qa.normalize([a, a, a, b], [a, b, b, b])
        self.assertEqual(qa.pair(record)[0], '2 C2O -> 2 C2O')
        before, after = qa.pair(record)[1].split(' -> ')
        self.assertEqual(before, 'CCO + CCO')
        self.assertEqual(after, 'COC + COC')
        self.assertNotEqual(record['before'][0]['id'], record['after'][0]['id'])
        self.assertIsNone(qa.normalize([a, a, b], [a, b, a]))

    def test_formula_coefficients_are_per_full_species_not_isomer_formula(self):
        a, b = row('[C][C][O]', 'C2O'), row('[C][O][C]', 'C2O')
        c = row('[C][C][O][C][O][C]', 'C4O2')
        record = qa.normalize([a, b, b], [c, b])
        self.assertEqual(qa.pair(record)[0], 'C2O + C2O -> C4O2')
        self.assertEqual([t['coefficient'] for t in record['before']], [1, 1])

    def test_graph_formula_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, 'graph/formula'):
            qa.normalize([row('[C][C][O]', 'CO2')], [row('[C][O][C]', 'C2O')])

    def test_uncancelled_boundary_counts_full_isomers_and_identical_species(self):
        a, b = row('[C][C][O]', 'C2O'), row('[C][O][C]', 'C2O')
        record = qa.normalize([a, a, b], [a, b, b], cancel=False)
        self.assertTrue(record['id'].startswith('U'))
        self.assertEqual(qa.pair(record), ('2 C2O + C2O -> C2O + 2 C2O',
                                          'CCO + CCO + COC -> CCO + COC + COC'))
        self.assertNotEqual(record['id'], qa.normalize([a, a, b], [a, b, b])['id'])

    def test_checker_has_no_renderer_or_production_planner_import(self):
        tree = ast.parse(Path(qa.__file__).read_text())
        imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        self.assertFalse(any(m and m.endswith(('.plain', '.reaction_report', '.equations')) for m in imports))
        self.assertNotIn('normalize_reaction', {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)})


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, graph, cases=None):
        cases = graph.cases() if cases is None else cases
        path = self.root / f'run{len(list(self.root.glob("*.json")))}.json'
        result = project(graph, path, cases)
        return qa.load(path), cases, result

    def check(self, graph, audit, cases):
        db = graph.db()
        try:
            source = qa.Source(db, max(20, len(graph.events) + 1))
            return qa.check_projection(audit, source, cases, iter(graph.hrows()), 'PAP-H2_1', 'PAP-H2')
        finally:
            db.close()

    def rejected(self, graph, audit, cases, change, message='mismatch|coverage|ownership|closure'):
        bad = copy.deepcopy(audit)
        change(bad)
        with self.assertRaisesRegex(ValueError, message):
            self.check(graph, bad, cases)

    def readers(self, result, destination):
        (destination / 'audit').mkdir(parents=True)
        files, inventory = plain.render(destination, [result])
        summary = result['summary']
        report = dict(main_documents=files, inventory=inventory,
            runs=[{k: v for k, v in summary.items() if k != 'case_inventory'}],
            final_members=summary['final_members'], displayed_path_groups=summary['displayed_path_groups'],
            zero_display_members=summary['zero_display_members'], has_censored_H=bool(summary['censored_H']),
            main_bytes=sum(f['bytes'] for f in files.values()))
        qa.check_readers(destination, [result], report)
        return report

    def test_full_boundary_c2_isomers_different_counts_and_native_reader_tampering(self):
        symbols = {i: 'O' if i % 3 == 2 else 'C' for i in range(12)}
        symbols.update({12: 'C', 13: 'O', 14: 'O'})
        g = Graph(symbols)
        before, products = [], []
        for i in range(4):
            a, b, c = 3 * i, 3 * i + 1, 3 * i + 2
            chain, ether = ((a, b, 1), (b, c, 1)), ((a, c, 1), (c, b, 1))
            before.append(g.compound((a, b, c), chain if i < 3 else ether))
            products.append(((a, b, c), chain if i == 0 else ether))
        carbon, o1, o2 = [g.compound((i,)) for i in (12, 13, 14)]
        g.event(before + [carbon, o1, o2], products + [((12, 13, 14), ((12, 13, 1), (12, 14, 1)))])
        audit, cases, _ = self.fixture(g)
        result = self.check(g, audit, cases)
        record = next(iter(audit['reactions'].values()))
        c2_terms = [t for t in record['before'] if t['formula'] == 'C2O']
        self.assertEqual([t['coefficient'] for t in c2_terms], [2])
        rid = record['id']
        index = record['before'].index(c2_terms[0])
        self.rejected(g, audit, cases, lambda a: a['reactions'][rid]['before'][index].update(coefficient=1))
        self.rejected(g, audit, cases, lambda a: a['reactions'][rid]['before'][index].update(graph='COC'))
        destination = self.root / 'reader'
        report = self.readers(result, destination)
        p = destination / 'smiles/PAP-H2_CO2.md'
        original = p.read_text()
        for replacement in ('2 CCO', 'CCO', 'CCO + COC'):
            with self.subTest(replacement=replacement):
                self.assertIn('CCO + CCO', original)
                p.write_text(original.replace('CCO + CCO', replacement))
                with self.assertRaisesRegex(ValueError, 'plain paragraph'):
                    qa.check_readers(destination, [result], report)
        p.write_text(original)

    def test_external_cofactor_prep_full_raw_cids_masks_roots_and_h_fields(self):
        g = external()
        audit, cases, result = self.fixture(g)
        self.assertEqual(qa.packed(self.check(g, audit, cases)), qa.packed(result))
        prep = next(i for i, n in enumerate(audit['nets']) if not n['visible'])
        visible = next(i for i, n in enumerate(audit['nets']) if n['visible'])
        mutations = [
            lambda a: a['nets'].pop(prep),
            lambda a: a['nets'][prep].update(member_mask='0x0'),
            lambda a: a['nets'][visible].update(parents=[]),
            lambda a: a['nets'][visible]['before'].pop(),
            lambda a: a['nets'][visible]['raw_events'].pop(),
            lambda a: a['nets'][visible].update(product_mask=0),
            lambda a: a['roots'].pop(),
            lambda a: a['hydrogen'][0].update(donor=999),
            lambda a: a['hydrogen'][0].update(classification='CENSORED'),
            lambda a: a['hydrogen'].pop(),
        ]
        for change in mutations:
            with self.subTest(change=mutations.index(change)):
                self.rejected(g, audit, cases, change)

    def test_actual_full_reaction_terms_not_audit_self_assertion(self):
        g = external()
        audit, cases, _ = self.fixture(g)
        rid = next(iter(audit['reactions']))
        for field, value in [('formula', 'CO2'), ('coefficient', 2), ('graph', '[C][C][O]'), ('id', 'Sfake')]:
            with self.subTest(field=field):
                self.rejected(g, audit, cases,
                    lambda a: a['reactions'][rid]['before'][0].update({field: value}))
        self.rejected(g, audit, cases, lambda a: a['reactions'][rid].update(key=[]))

    def test_selected_order_is_global_topological_not_old_raw_serial(self):
        g = fifo_branches()
        audit, cases, _ = self.fixture(g)
        self.check(g, audit, cases)
        selected = audit['cases'][0]['selected_nets']
        self.assertEqual(selected, sorted(selected))
        self.assertEqual(audit['cases'][0]['selected_events'], [1, 2, 4])
        self.rejected(g, audit, cases, lambda a: a['cases'][0].update(selected_nets=list(reversed(selected))))
        self.rejected(g, audit, cases, lambda a: a['cases'][0]['selected_events'].reverse())
        self.rejected(g, audit, cases, lambda a: a['cases'][0]['displayed_nets'].reverse())

    def test_loop_erased_final_exit_selected_and_full_history_retained(self):
        g, cases = co2_paths([1, 3, 5])
        for c in cases:
            c['transitions'] = [dict(event=c['first_generation_event'])]
        audit, cases, _ = self.fixture(g, cases)
        result = self.check(g, audit, cases)
        self.assertEqual(len(result['paths']), 1)
        self.assertEqual(len(result['paths'][0]['members']), 3)
        self.assertEqual(len(result['paths'][0]['sequence']), 1)
        self.assertEqual(audit['cases'][-1]['selected_events'], [cases[-1]['final_birth']])
        self.rejected(g, audit, cases, lambda a: a['cases'][-1]['case']['witness'].pop())
        self.rejected(g, audit, cases, lambda a: a['cases'][-1]['selected_events'].append(cases[-1]['final_birth']))
        self.rejected(g, audit, cases, lambda a: a['cases'][-1]['case']['transitions'].append(
            dict(event=cases[-1]['final_birth'])))
        self.rejected(g, audit, cases, lambda a: a['paths'][0]['members'].pop())

    def test_approved_local_transitions_evidence_only_not_selection(self):
        g, cases = co2_paths([3])
        cases[0]['transitions'] = [dict(event=1)]
        audit, _, _ = self.fixture(g, cases)
        changed = copy.deepcopy(cases)
        changed[0]['transitions'].append(dict(event=3, before_state='NOT_A_FULL_MOLECULE'))
        new_audit, _, _ = self.fixture(g, changed)
        result = self.check(g, new_audit, changed)
        self.assertEqual(new_audit['cases'][0]['selected_events'], [3])
        self.assertEqual(qa.packed(result), qa.packed(self.check(g, audit, cases)))
        with self.assertRaisesRegex(ValueError, 'approved case'):
            self.check(g, audit, changed)

    def test_mandatory_first_generation_and_productive_nn_not_failed_attempt(self):
        g = Graph({0: 'N', 1: 'N', 2: 'O'})
        a, b, o = [g.compound((i,)) for i in range(3)]
        joined, = g.event([a, b, o], [((0, 1, 2), ((0, 1, 1), (1, 2, 1)))])
        a, b, o = g.event([joined], [((0,), ()), ((1,), ()), ((2,), ())])
        joined, = g.event([a, b, o], [((0, 1, 2), ((0, 1, 1), (1, 2, 1)))])
        g.event([joined], [((0, 1), ((0, 1, 1),)), ((2,), ())])
        cases = g.cases()
        cases[0].update(transitions=[], first_nn_event=1, productive_nn_event=3,
                        failed_nn_attempts=[dict(formation_event=1, break_event=2, witness_events=[1, 2])])
        audit, cases, _ = self.fixture(g, cases)
        self.check(g, audit, cases)
        self.assertEqual(audit['cases'][0]['selected_events'], [3, 4])
        for selection in ([4], [3], [1, 3, 4]):
            self.rejected(g, audit, cases, lambda a: a['cases'][0].update(selected_events=selection))

    def test_noninitial_exchange_never_zero_display_and_cannot_be_dropped(self):
        g = water_exchange()
        audit, cases, _ = self.fixture(g)
        result = self.check(g, audit, cases)
        self.assertEqual(result['summary']['zero_display_members'], 0)
        self.assertEqual(result['paths'][0]['sequence'][0][0], '2 H2O -> 2 H2O')
        self.rejected(g, audit, cases, lambda a: a['cases'].pop())
        self.rejected(g, audit, cases, lambda a: a['cases'][0].update(zero_display=True))
        self.rejected(g, audit, cases, lambda a: a['paths'][0]['members'].pop())

    def test_initial_product_root_and_censored_h_are_preserved(self):
        g = Graph({0: 'O', 1: 'H', 2: 'H'})
        g.compound((0, 1, 2), ((0, 1, 1), (0, 2, 1)))
        audit, cases, _ = self.fixture(g)
        self.check(g, audit, cases)
        self.assertEqual(audit['nets'], [])
        self.rejected(g, audit, cases, lambda a: a['roots'].clear())
        g = external(censored=True)
        audit, cases, _ = self.fixture(g)
        self.check(g, audit, cases)
        self.rejected(g, audit, cases, lambda a: a['nets'][0].update(h_state='CLOSED_COMPOUND_NET'))

    def test_nonrepeating_full_carriers_without_step_limit_and_same_h_net_once(self):
        g = long_carrier_path(61)
        audit, cases, _ = self.fixture(g)
        result = self.check(g, audit, cases)
        self.assertEqual(len(result['paths'][0]['sequence']), 61)
        self.assertEqual(len(audit['reactions']), 61)
        destination = self.root / 'long-reader'
        report = self.readers(result, destination)
        path = destination / 'formula/PAP-H2_CO2.md'
        self.assertEqual(path.read_text().count(' -> '), 61)
        self.assertTrue(all(not a or not b for a, b in zip(path.read_text().splitlines(),
                                                         path.read_text().splitlines()[1:])))
        path.write_text('\n'.join(path.read_text().splitlines()[:92]) + '\n')
        with self.assertRaisesRegex(ValueError, 'plain paragraph'):
            qa.check_readers(destination, [result], report)
        g = crossing_h_nets()
        audit, cases, _ = self.fixture(g)
        result = self.check(g, audit, cases)
        self.assertEqual(len(result['paths'][0]['sequence']), 3)
        self.assertEqual(len(audit['cases'][0]['selected_events']), 5)

    def test_transient_target_inside_h_macro_is_not_final_reader_endpoint(self):
        g, cases = transient_co2_h_macro()
        audit, cases, _ = self.fixture(g, cases)
        result = self.check(g, audit, cases)
        member = audit['cases'][0]
        self.assertEqual(member['selected_events'], [1, 2, 3, 4, 5])
        self.assertEqual([n['raw_events'] for n in audit['nets']], [[1, 2], [3, 4], [5]])
        self.assertEqual(len(result['paths'][0]['sequence']), 3)
        self.assertIn('CHO2', result['paths'][0]['sequence'][0][0].split(' -> ')[1])
        target = qa.species(g.components[cases[0]['component']][1], 'CO2')
        self.assertIn(target['graph'], result['paths'][0]['sequence'][-1][1].split(' -> ')[1].split(' + '))
        self.assertEqual(member['final_carrier_state']['components'], [cases[0]['component']])
        self.rejected(g, audit, cases, lambda a: a['cases'][0].update(selected_nets=[0],
            selected_events=[1, 2], displayed_nets=[0]))
        self.rejected(g, audit, cases, lambda a: a['paths'][0]['sequence'].pop())

    def test_final_h_color_keeps_exchange_after_first_water(self):
        g = Graph({0: 'O', 1: 'H', 2: 'H', 3: 'O', 4: 'H', 5: 'H', 6: 'Cl'})
        precursor = g.compound((0, 1, 2, 6), ((0, 1, 1), (0, 2, 1), (0, 6, 1)))
        other = g.compound((3, 4, 5), ((3, 4, 1), (3, 5, 1)))
        first, _ = g.event([precursor], [((0, 1, 2), ((0, 1, 1), (0, 2, 1))), ((6,), ())])
        g.event([first, other], [((0, 1, 4), ((0, 1, 1), (0, 4, 1))),
                                ((3, 2, 5), ((3, 2, 1), (3, 5, 1)))])
        audit, cases, _ = self.fixture(g)
        self.check(g, audit, cases)
        member = audit['cases'][0]
        self.assertEqual(member['selected_events'], [1, 2])
        self.assertNotEqual(member['physical_steps'][0]['after_state']['signature'],
                            member['final_carrier_state']['signature'])
        self.assertEqual(member['display_steps'][-1]['mode'], 'endpoint_exchange_uncancelled')
        for change in (
            lambda a: a['cases'][0]['final_carrier_state'].update(
                signature=a['cases'][0]['physical_steps'][0]['after_state']['signature']),
            lambda a: a['cases'][0]['physical_steps'][0]['after_state'].update(final_atoms_in_carriers=[0, 1, 4]),
            lambda a: a['cases'][0]['display_steps'][-1].update(mode='normalized_native_counter'),
            lambda a: a['cases'][0]['display_steps'][-1].update(h_refs=[999]),
            lambda a: a['cases'][0]['display_steps'][-1].update(same_h_proof='invented'),
        ):
            with self.subTest(change=change):
                self.rejected(g, audit, cases, change)

    def test_interior_null_and_nonnull_endpoint_fallbacks_use_actual_full_boundary(self):
        g = water_exchange()
        g.event([g.cases()[0]['component']], [((0, 1, 4), ((0, 1, 1), (1, 4, 1)))])
        audit, cases, _ = self.fixture(g)
        self.check(g, audit, cases)
        member = next(c for c in audit['cases'] if len(c['selected_nets']) == 2)
        self.assertEqual([s['mode'] for s in member['display_steps']],
                         ['marked_state_change_uncancelled', 'normalized_native_counter'])
        rid = member['display_steps'][0]['reaction']
        self.assertEqual(qa.pair(audit['reactions'][rid])[0], '2 H2O -> 2 H2O')
        self.rejected(g, audit, cases, lambda a: a['reactions'][rid]['after'][0].update(coefficient=1))

        g = Graph({0: 'O', 1: 'H', 2: 'H', 3: 'O', 4: 'H', 5: 'H', 6: 'N', 7: 'Cl'})
        water = g.compound((0, 1, 2), ((0, 1, 1), (0, 2, 1)))
        other = g.compound((3, 4, 5), ((3, 4, 1), (3, 5, 1)))
        cofactor = g.compound((6, 7), ((6, 7, 1),))
        g.event([water, other, cofactor], [((0, 1, 4), ((0, 1, 1), (0, 4, 1))),
            ((3, 2, 5), ((3, 2, 1), (3, 5, 1))), ((6,), ()), ((7,), ())])
        audit, cases, _ = self.fixture(g)
        self.check(g, audit, cases)
        native = audit['nets'][0]['reaction']
        self.assertEqual(audit['nets'][0]['null_classification'], 'NON_NULL')
        self.assertFalse(any(t['formula'] == 'H2O' for t in audit['reactions'][native]['after']))
        for member in audit['cases']:
            step = member['display_steps'][0]
            self.assertEqual(step['mode'], 'endpoint_exchange_uncancelled')
            self.assertTrue(any(t['formula'] == 'H2O' and t['coefficient'] == 2
                                for t in audit['reactions'][step['reaction']]['after']))
        self.rejected(g, audit, cases, lambda a: a['cases'][0]['display_steps'][0].update(
            reaction=native, mode='normalized_native_counter'))

    def test_full_state_isomer_loop_and_occurrence_alias_audits_not_physical_returns(self):
        g = Graph({0: 'C', 1: 'O', 2: 'O', 3: 'Cl'})
        initial = g.compound((0, 1, 2, 3), ((0, 1, 1), (0, 2, 1), (0, 3, 1)))
        isomer, = g.event([initial], [((0, 1, 2, 3), ((0, 1, 1), (1, 2, 1), (2, 3, 1)))])
        target_bonds = ((0, 1, 1), (0, 2, 1))
        target, cl = g.event([isomer], [((0, 1, 2), target_bonds), ((3,), ())])
        excursion, = g.event([target, cl], [((0, 1, 2, 3), ((0, 1, 1), (0, 2, 1), (1, 3, 1)))])
        final, _ = g.event([excursion], [((0, 1, 2), target_bonds), ((3,), ())])
        audit, cases, _ = self.fixture(g)
        self.check(g, audit, cases)
        member = audit['cases'][0]
        self.assertEqual(member['selected_events'], [1, 2])
        self.assertNotEqual(member['initial_carrier_state']['signature'],
                            member['physical_steps'][0]['after_state']['signature'])
        self.assertEqual(member['retained_endpoint_state']['components'], [target])
        self.assertEqual(member['final_carrier_state']['components'], [final])
        self.assertFalse(member['endpoint_occurrence_alias']['same_occurrence'])
        self.assertEqual(member['physical_steps'][-1]['removed_nets'], [2])
        mutations = [
            lambda a: a['cases'][0]['endpoint_occurrence_alias'].update(same_occurrence=True),
            lambda a: a['cases'][0]['endpoint_occurrence_alias'].update(physical_return_proved=True),
            lambda a: a['cases'][0]['return_aliases'][0].update(physical_return_proved=True),
            lambda a: a['cases'][0]['return_aliases'][0].update(same_occurrence=True),
            lambda a: a['cases'][0]['physical_steps'][-1].update(removed_nets=[]),
            lambda a: a['cases'][0]['physical_steps'][-1]['before_state'].update(components=[target]),
            lambda a: a['cases'][0].update(retained_endpoint_state=a['cases'][0]['final_carrier_state']),
            lambda a: a['cases'][0]['physical_steps'].pop(),
            lambda a: a['cases'][0]['return_aliases'].clear(),
        ]
        for change in mutations:
            with self.subTest(mutation=mutations.index(change)):
                self.rejected(g, audit, cases, change)

    def test_initial_class_return_noninitial_and_class_unchanged_still_print_endpoint(self):
        graphs = [co2_paths([2])[0]]
        g = Graph({0: 'C', 1: 'O', 2: 'O'})
        atoms, bonds = (0, 1, 2), ((0, 1, 1), (0, 2, 1))
        first = g.compound(atoms, bonds)
        g.event([first], [(atoms, bonds)])
        graphs.append(g)
        for g in graphs:
            with self.subTest(events=len(g.events)):
                audit, cases, _ = self.fixture(g)
                result = self.check(g, audit, cases)
                member = audit['cases'][0]
                self.assertTrue(member['endpoint_initial_class_return'])
                self.assertFalse(member['zero_display'])
                self.assertEqual(member['selected_events'], [len(g.events)])
                self.assertEqual(len(result['paths'][0]['sequence']), 1)
                self.assertFalse(member['return_aliases'][-1]['same_occurrence'])
                self.rejected(g, audit, cases, lambda a: a['cases'][0].update(endpoint_initial_class_return=False))
                self.rejected(g, audit, cases, lambda a: a['cases'][0].update(selected_nets=[],
                    selected_events=[], displayed_nets=[], display_steps=[], zero_display=True))
        self.assertEqual(member['physical_steps'][0]['action'], 'carrier_class_unchanged')
        self.assertEqual(member['display_steps'][0]['mode'], 'endpoint_exchange_uncancelled')

    def test_all_source_nets_outside_ancestry_preserved_with_zero_masks(self):
        g = external()
        g.symbols.update({7: 'C', 8: 'N'})
        extra = g.compound((7, 8), ((7, 8, 1),))
        g.event([extra], [((7,), ()), ((8,), ())])
        audit, cases, _ = self.fixture(g)
        self.check(g, audit, cases)
        other = next(n for n in audit['nets'] if n['member_mask'] == '0x0')
        self.assertEqual(other['product_mask'], 0)
        self.assertFalse(other['visible'])
        self.assertEqual(other['null_classification'], 'NOT_EVALUATED_SEALED_SOURCE')
        self.assertEqual(len(audit['nets']), 3)
        self.rejected(g, audit, cases, lambda a: a['nets'].remove(other))
        self.rejected(g, audit, cases, lambda a: a['nets'][other['net']].update(member_mask='0x1'))

    def test_two_anchor_full_graph_fields_and_source_typing_tampering(self):
        g = crossing_h_nets()
        audit, cases, _ = self.fixture(g)
        self.check(g, audit, cases)
        member = audit['cases'][0]
        self.assertEqual(len(member['initial_carrier_state']['anchor_components']), 2)
        self.assertEqual(len(member['initial_carrier_state']['components']), 2)
        self.assertEqual(len(member['final_carrier_state']['components']), 1)
        self.rejected(g, audit, cases, lambda a: a['cases'][0]['initial_carrier_state']['anchor_components'].pop())
        self.rejected(g, audit, cases, lambda a: a['atom_elements'].pop(next(iter(a['atom_elements']))))

    def test_strict_readers_accept_literal_smiles_branch_after_bracket(self):
        # K requires brackets even in canonical unsanitized full-species SMILES.
        g = Graph({0: 'O', 1: 'H', 2: 'H', 3: 'K', 4: 'C', 5: 'N'})
        precursor = g.compound((0, 1, 2, 3, 4, 5),
            ((0, 1, 1), (0, 2, 1), (0, 3, 1), (3, 4, 1), (3, 5, 1)))
        g.event([precursor], [((0, 1, 2), ((0, 1, 1), (0, 2, 1))),
                             ((3, 4, 5), ((3, 4, 1), (3, 5, 1)))])
        audit, cases, _ = self.fixture(g)
        result = self.check(g, audit, cases)
        destination = self.root / 'bracket-reader'
        report = self.readers(result, destination)
        text = (destination / 'smiles/PAP-H2_H2O.md').read_text()
        self.assertIn('](', text)
        qa.check_readers(destination, [result], report)


class SealedDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.source = self.base / 'source'
        self.source.mkdir()
        self.root = self.base / 'reader'

    def build(self, runs=('DAP-2_1',), wal=False, nested=False):
        for run in runs:
            _, writer = sealed_fixture(self.source, run=run, wal=wal)
            if writer is not None:
                self.addCleanup(writer.close)
        current_h_location(self.source)
        (self.source / 'README.md').unlink()
        (self.source / 'export.audit.json').unlink()
        plain.run_plain(output_root=self.source, destination_root=self.root)
        if nested:
            destination = self.source / 'reader'
            self.root.rename(destination)
            self.root = destination

    def validate(self, **kwargs):
        return qa.validate_delivery(delivery_root=self.root, source_root=self.source, **kwargs)

    def resign(self):
        """Refresh delivery checksums: semantic tampering must still fail."""
        manifest = self.root / 'audit/manifest.json'
        report = qa.load(manifest)
        for field in ('main_documents', 'audit_files'):
            for relative in report[field]:
                p = self.root / relative
                report[field][relative] = dict(bytes=p.stat().st_size, sha256=digest(p))
        report['main_bytes'] = sum(r['bytes'] for r in report['main_documents'].values())
        write_json(manifest, report)

    def test_wal_current_h_nested_source_codehash_superset_and_read_only(self):
        self.build(wal=True, nested=True)
        report_path = self.root / 'audit/manifest.json'
        report = qa.load(report_path)
        extra = str(Path(__file__).resolve())
        report['code_files_sha256'][extra] = digest(extra)
        write_json(report_path, report)
        run_path = self.root / 'audit/DAP-2_1.json'
        audit = qa.load(run_path)
        audit['bindings']['code_files_sha256'] = report['code_files_sha256']
        write_json(run_path, audit)
        self.resign()
        inputs = qa.snapshot(report['input_files_sha256'])
        before = {str(p) for p in self.source.rglob('*') if p.is_file() and not p.name.endswith('-shm')}
        # A patched/broken production renderer or planner cannot compute QA expectations.
        with (
            patch.object(qa, 'check_seals', wraps=qa.check_seals) as physical,
            patch.object(qa, 'typing', wraps=qa.typing) as atom_types,
            patch.object(plain, 'normalize_reaction', side_effect=AssertionError('renderer called')),
            patch.object(plain.eq, 'plan_equations', side_effect=AssertionError('planner called')),
            patch.object(plain, 'carrier_state', side_effect=AssertionError('builder carrier state called')),
            patch.object(plain, 'carrier_traces', side_effect=AssertionError('builder carrier path called')),
            patch.object(plain, 'full_boundary_reaction', side_effect=AssertionError('builder boundary called')),
            patch.object(plain, 'audit_run', side_effect=AssertionError('builder audit called')),
        ):
            result = self.validate()
        self.assertEqual(physical.call_count, 1)
        self.assertEqual(atom_types.call_count, 1)
        self.assertEqual(atom_types.call_args.args[0]['trajectory'], str(self.source / 'DAP-2_1.dump.lammpstrj'))
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(len(result['output_files_sha256']), 27)
        self.assertTrue(any(p.endswith('-wal') for p in result['input_files_sha256']))
        self.assertTrue(any('/hydrogen_flow/' in p for p in result['input_files_sha256']))
        self.assertEqual(qa.snapshot(inputs), inputs)
        after = {str(p) for p in self.source.rglob('*') if p.is_file() and not p.name.endswith('-shm')}
        self.assertEqual(after - before, {str(self.root / 'audit/validation.json')})
        for view in ('formula', 'smiles'):
            self.assertEqual((self.root / view / 'DAP-2_N2.md').read_bytes(), b'')
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.validate()

    def test_workers_nine_capped_at_three_and_all_runs_pass(self):
        self.build(runs=('DAP-2_1', 'PAP-2_1', 'PAP-H2_1', 'PAP-H2_2'))
        result = self.validate(workers=9, output=self.root / 'audit/custom-check.json')
        self.assertEqual(result['workers'], 3)
        self.assertEqual(len(result['runs']), 4)
        self.assertEqual(result['final_members'], 4)

    def test_rehashed_formula_smiles_html_h1_link_sid_and_paragraph_tampering(self):
        self.build()
        paths = {view: self.root / view / 'DAP-2_H2O.md' for view in ('formula', 'smiles')}
        originals = {view: path.read_text() for view, path in paths.items()}
        mutations = [
            ('formula', lambda t: t.replace('H2O', '2 H2O')),
            ('smiles', lambda t: t.replace(' -> ', ' + [H] -> ')),
            ('smiles', lambda t: t.replace('\n\n', '\n\n2 ', 1)),
            ('formula', lambda t: t.replace('## 路径 1', '# 路径 1')),
            ('formula', lambda t: t.replace('## 路径 1', '## 路径 2')),
            ('formula', lambda t: '<a id="x"></a>\n' + t),
            ('smiles', lambda t: '`' + t + '`'),
            ('formula', lambda t: t + '[audit](../audit/DAP-2_1.json)\n'),
            ('smiles', lambda t: t + 'S123\n'),
            ('formula', lambda t: t.replace('\n\n', '\n')),
            ('smiles', lambda t: t + '\n'),
        ]
        for view, change in mutations:
            with self.subTest(view=view, mutation=mutations.index((view, change))):
                changed = change(originals[view])
                self.assertNotEqual(changed, originals[view])
                paths[view].write_text(changed)
                self.resign()
                with self.assertRaisesRegex(ValueError, 'plain paragraph'):
                    self.validate()
                self.assertFalse((self.root / 'audit/validation.json').exists())
                paths[view].write_text(originals[view])
        self.resign()

    def test_rehashed_audit_case_bindings_resolver_hflow_and_group_forgery(self):
        self.build()
        path = self.root / 'audit/DAP-2_1.json'
        original = qa.load(path)
        mutations = [
            lambda a: a['cases'][0]['case'].update(mainline='invented'),
            lambda a: a['bindings'].update(source='fake.sqlite'),
            lambda a: a['resolver'].update(database='fake.sqlite'),
            lambda a: a['hydrogen'][0].update(donor_bonds=[]),
            lambda a: a['nets'][0].update(member_mask='0x0'),
            lambda a: a['cases'][0].update(selected_events=[]),
            lambda a: a['paths'][0]['members'].clear(),
            lambda a: a['cases'][0]['physical_steps'][0]['after_state'].update(signature='0' * 64),
            lambda a: a['cases'][0]['endpoint_occurrence_alias'].update(physical_return_proved=True),
            lambda a: a['cases'][0]['display_steps'][0].update(mode='endpoint_exchange_uncancelled'),
        ]
        for change in mutations:
            with self.subTest(mutation=mutations.index(change)):
                bad = copy.deepcopy(original)
                change(bad)
                write_json(path, bad)
                self.resign()
                with self.assertRaises(ValueError):
                    self.validate()
                self.assertFalse((self.root / 'audit/validation.json').exists())
        write_json(path, original)
        aggregate = self.root / 'audit/paths.json'
        bad = qa.load(aggregate)
        bad['paths'][0]['members'].clear()
        write_json(aggregate, bad)
        self.resign()
        with self.assertRaisesRegex(ValueError, 'aggregate path'):
            self.validate()

    def test_rehashed_atom_type_map_checked_against_actual_dump_not_audit_claim(self):
        self.build()
        path = self.root / 'audit/DAP-2_1.json'
        original = qa.load(path)
        for change in (
            lambda a: a['atom_elements'].update({'0': 'N'}),
            lambda a: a['atom_elements'].pop('0'),
            lambda a: a['atom_elements'].update({'999': 'H'}),
        ):
            with self.subTest(change=change):
                audit = copy.deepcopy(original)
                change(audit)
                write_json(path, audit)
                self.resign()
                with self.assertRaisesRegex(ValueError, 'actual source dump atom typing'):
                    self.validate()
                self.assertFalse((self.root / 'audit/validation.json').exists())

    def test_rehashed_wrong_projection_in_run_and_aggregate_is_not_accepted(self):
        self.build()
        run_path = self.root / 'audit/DAP-2_1.json'
        audit = qa.load(run_path)
        # A internally consistent empty reader/catalog cannot erase a noninitial
        # target. Keep all sealed original sources/H/generation bytes untouched.
        audit['cases'][0].update(selected_nets=[], selected_events=[], displayed_nets=[],
                                 display_steps=[], zero_display=True)
        audit['paths'][0]['sequence'] = []
        audit['summary'].update(displayed_path_groups=0, zero_display_members=1)
        write_json(run_path, audit)
        paths_path = self.root / 'audit/paths.json'
        paths = qa.load(paths_path)
        paths['paths'][0].update(sequence=[], heading=None)
        for item in paths['inventory']:
            if item['material'] == 'DAP-2' and item['product'] == 'H2O':
                item.update(displayed_path_groups=0, zero_display_members=1, status='PRESENT_NO_DISPLAY')
        write_json(paths_path, paths)
        for view in ('formula', 'smiles'):
            (self.root / view / 'DAP-2_H2O.md').write_bytes(b'')
        report_path = self.root / 'audit/manifest.json'
        report = qa.load(report_path)
        report.update(inventory=paths['inventory'], displayed_path_groups=0, zero_display_members=1)
        report['runs'][0].update(displayed_path_groups=0, zero_display_members=1)
        write_json(report_path, report)
        self.resign()
        with self.assertRaisesRegex(ValueError, 'approved case/selection'):
            self.validate()
        self.assertFalse((self.root / 'audit/validation.json').exists())

    def test_v1_projection_and_schema_rejected_even_when_resigned(self):
        self.build()
        path = self.root / 'audit/manifest.json'
        original = qa.load(path)
        for field, value in (('schema', 'plain-generation-backbone-v1'),
                             ('projection', dict(original['projection'], selected_events='case.transitions'))):
            with self.subTest(field=field):
                report = copy.deepcopy(original)
                report[field] = value
                write_json(path, report)
                with self.assertRaisesRegex(ValueError, 'manifest ' + field):
                    self.validate()

    def test_strict_24_names_zero_dap_n2_and_no_non_json_audit(self):
        self.build()
        empty = self.root / 'formula/DAP-2_N2.md'
        empty.write_text('## 路径 1\n\nN2 -> N2\n')
        self.resign()
        with self.assertRaisesRegex(ValueError, 'plain paragraph'):
            self.validate()
        empty.write_bytes(b'')
        self.resign()
        extra = self.root / 'audit/old-catalog.sqlite'
        extra.write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'only plain readers'):
            self.validate()
        extra.unlink()
        wrong = empty.with_name('DAP_2_N2.md')
        empty.rename(wrong)
        with self.assertRaisesRegex(ValueError, 'only plain readers'):
            self.validate()

    def test_generation_hash_and_physical_source_hash_not_delivery_claims(self):
        self.build()
        generation = self.source / 'runtime/chemical/DAP-2_1.generation.sqlite'
        with sqlite3.connect(generation) as bank:
            bank.execute("UPDATE cases SET mainline='forged'")
        with self.assertRaisesRegex(ValueError, 'generation hash'):
            self.validate()
        self.assertFalse((self.root / 'audit/validation.json').exists())

    def test_original_source_sha_physically_rechecked(self):
        self.build()
        original = self.source / 'DAP-2_1.original.sqlite'
        with original.open('ab') as stream:
            stream.write(b'changed original')
        with self.assertRaisesRegex(ValueError, 'physical input seals|source hash'):
            self.validate()

    def test_final_guard_rejects_input_mutation_without_pass_receipt(self):
        self.build()
        original = qa.check_readers
        def mutate(*args):
            original(*args)
            trajectory = self.source / 'DAP-2_1.dump.lammpstrj'
            with trajectory.open('a') as stream:
                stream.write('\n')
        with patch.object(qa, 'check_readers', side_effect=mutate):
            with self.assertRaisesRegex(ValueError, 'inputs changed'):
                self.validate()
        self.assertFalse((self.root / 'audit/validation.json').exists())

    def test_final_guard_rejects_added_catalog_without_pass_receipt(self):
        self.build()
        original = qa.check_readers
        def mutate(*args):
            original(*args)
            (self.root / 'audit/late-catalog.sqlite').write_bytes(b'')
        with patch.object(qa, 'check_readers', side_effect=mutate):
            with self.assertRaisesRegex(ValueError, 'layout changed'):
                self.validate()
        self.assertFalse((self.root / 'audit/validation.json').exists())

    def test_positive_workers_and_fresh_json_only_output(self):
        for workers in (0, -1, True, 1.5):
            with self.subTest(workers=workers), self.assertRaisesRegex(ValueError, 'positive integer'):
                self.validate(workers=workers)
        self.build()
        for output in (self.root / 'audit/manifest.json', self.source / 'new.json', self.root / 'audit/result.md'):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, 'fresh|already exists'):
                self.validate(output=output)
        with self.assertRaises(SystemExit) as context:
            qa.main(['--delivery-root', str(self.root), '--source-root', str(self.source), '--workers', '0'])
        self.assertEqual(context.exception.code, 1)


if __name__ == '__main__':
    unittest.main()