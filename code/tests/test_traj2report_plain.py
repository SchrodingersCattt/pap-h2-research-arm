"""Pure-reader contract tests using actual sealed synthetic source/H/generation banks."""
import ast
import json
import sqlite3
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts._lib.traj2report import plain
from scripts._lib.traj2report.core import digest, graph_signature
from test_traj2report_equations import Graph, external, sealed_fixture
from test_traj2report_reaction_report import co2_paths, crossing_h_nets, fifo_branches, water_exchange


def project(g, path, cases=None, run='PAP-H2_1', material='PAP-H2'):
    return plain.audit_run(path, run=run, material=material, events=g.events, components=g.components,
        sources=g.sources, symbols=g.symbols, cases=g.cases() if cases is None else cases, hrows=g.hrows(),
        frames=max(20, len(g.events) + 1),
        bindings=dict(source='sealed-synthetic-source.sqlite'))


def current_h_location(root):
    """Approved H bank may live in hydrogen_flow/, never assume the old flat path."""
    audit_path = root / 'chemical/hydrogen_flow.audit.json'
    audit = json.loads(audit_path.read_text())
    target = root / 'runtime/chemical/hydrogen_flow'
    target.mkdir()
    for row in audit['runs']:
        old = Path(row['output'])
        new = target / old.name
        old.rename(new)
        row['output'] = str(new)
    audit_path.write_text(json.dumps(audit))
    validation_path = root / 'chemical/hydrogen_flow.validation.json'
    validation = json.loads(validation_path.read_text())
    validation['audit_sha256'] = digest(audit_path)
    for row in validation['runs']:
        row['output'] = str(target / Path(row['output']).name)
    validation_path.write_text(json.dumps(validation))
    generation_path = root / 'chemical/validation.json'
    generation = json.loads(generation_path.read_text())
    for row in generation['runs']:
        binding = plain.validated_hflow(root, row['run'])
        with sqlite3.connect(row['output']) as db:
            for key, value in [('hflow', binding['path']), ('hflow_binding', json.dumps(binding))]:
                db.execute('UPDATE metadata SET value=? WHERE key=?', (value, key))
        row['output_sha256'] = digest(row['output'])
    generation_path.write_text(json.dumps(generation))


def transient_co2_h_macro():
    """First CO2 lies INSIDE a same-H NET whose actual product is CHO2."""
    g = Graph({0: 'C', 1: 'O', 2: 'O', 3: 'Cl', 4: 'N', 5: 'H', 6: 'H'})
    precursor = g.compound((0, 1, 2, 3), ((0, 1, 1), (0, 2, 1), (0, 3, 1)))
    donor = g.compound((4, 5, 6), ((4, 5, 1), (4, 6, 1)))
    co2, _, nh, h = g.event([precursor, donor], [((0, 1, 2), ((0, 1, 1), (0, 2, 1))),
        ((3,), ()), ((4, 6), ((4, 6, 1),)), ((5,), ())])
    cho2, = g.event([co2, h], [((0, 1, 2, 5), ((0, 1, 1), (0, 2, 1), (1, 5, 1)))])
    _, h = g.event([nh], [((4,), ()), ((6,), ())])
    ch2o2, = g.event([cho2, h], [((0, 1, 2, 5, 6), ((0, 1, 1), (0, 2, 1), (1, 5, 1), (2, 6, 1)))])
    g.event([ch2o2], [((0, 1, 2), ((0, 1, 1), (0, 2, 1))), ((5, 6), ((5, 6, 1),))])
    cases = g.cases()
    cases[0].update(first_generation_event=1, first_generation_component=co2, transitions=[dict(event=1)])
    return g, cases


def long_carrier_path(length):
    g = Graph({0: 'C', 1: 'O', 2: 'O', **{a: 'Cl' for a in range(3, length + 3)}})
    atoms = tuple(g.symbols)
    bonds = ((0, 1, 1), (0, 2, 1), (0, 3, 1)) + tuple((a, a + 1, 1) for a in range(3, length + 2))
    current = g.compound(atoms, bonds)
    for a in reversed(range(3, length + 3)):
        atoms = tuple(x for x in atoms if x != a)
        bonds = tuple(b for b in bonds if a not in b[:2])
        current, _ = g.event([current], [(atoms, bonds), ((a,), ())])
    return g


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def audit(self, g, cases=None):
        path = self.root / 'run.json'
        result = project(g, path, cases)
        return result, json.loads(path.read_text())

    def test_actual_current_h_pair_imports_external_recipient_and_full_ancestry(self):
        g = external()
        result, audit = self.audit(g)
        nets = {n['net']: n for n in audit['nets']}
        visible = next(n for n in nets.values() if n['visible'])
        self.assertEqual(visible['raw_events'], [1, 3])
        self.assertEqual([nets[i]['raw_events'] for i in visible['parents']], [[2]])
        self.assertTrue(all(n['member_mask'] == '0x1' for n in nets.values()))
        self.assertTrue(all(n['h_state'] == 'CLOSED_COMPOUND_NET' for n in nets.values()))
        self.assertTrue(visible['h_refs'])
        self.assertEqual(len(audit['hydrogen']), 1)
        self.assertTrue(audit['roots'])
        text = result['paths'][0]['sequence'][0][0]
        self.assertIn('N', text)
        self.assertIn('H2O', text)
        self.assertNotIn(' + H + ', text)
        self.assertEqual(audit['resolver']['database'], 'sealed-synthetic-source.sqlite')
        self.assertIn('components.id -> graph,formula', audit['resolver']['components'])

    def test_overlapping_cofactor_h_pairs_closed_together(self):
        g = external(overlap=True)
        _, audit = self.audit(g)
        self.assertEqual(audit['nets'][0]['raw_events'], [1, 2, 3])
        self.assertEqual(audit['nets'][0]['isolated_H'], [])
        self.assertIn('COUPLED_TRANSFER', audit['summary']['h_classes'])

    def test_projection_not_raw_witness_prefix_or_late_history_or_local_state(self):
        g, cases = co2_paths([5])
        case = cases[0]
        case['transitions'] = [dict(event=1, before_state='INVALID_LOCAL_SMILES')]
        case['key'] = {'smiles': 'NEVER_CONVERT_THIS_LOCAL_MOTIF'}
        result, audit = self.audit(g, cases)
        self.assertEqual(len(result['paths'][0]['sequence']), 1)
        member = audit['cases'][0]
        self.assertEqual(member['selected_events'], [5])
        self.assertEqual(len(member['case']['witness']), 5)
        self.assertEqual(member['case'], case)
        self.assertEqual(len(audit['nets']), 5)
        self.assertEqual(sum(n['visible'] for n in audit['nets']), 1)
        self.assertIn('never truncate', audit['projection']['omitted_from_md'])
        self.assertEqual(audit['schema'], 'plain-final-product-backbone-v2')
        self.assertTrue(member['endpoint_occurrence_alias']['same_occurrence'])
        self.assertEqual(member['final_carrier_state']['components'], [case['component']])
        self.assertEqual(len(member['physical_steps']), 5)

    def test_actual_final_backbone_without_transition(self):
        g = external()
        cases = g.cases()
        cases[0]['transitions'] = []
        _, audit = self.audit(g, cases)
        self.assertEqual(audit['cases'][0]['selected_events'], [1, 3])
        self.assertEqual(len(audit['cases'][0]['displayed_nets']), 1)

    def test_productive_nn_milestone_not_failed_attempts(self):
        g = Graph({0: 'N', 1: 'N', 2: 'O'})
        a, b, oxygen = [g.compound((i,)) for i in range(3)]
        joined, = g.event([a, b, oxygen], [((0, 1, 2), ((0, 1, 1), (1, 2, 1)))])
        a, b, oxygen = g.event([joined], [((0,), ()), ((1,), ()), ((2,), ())])
        joined, = g.event([a, b, oxygen], [((0, 1, 2), ((0, 1, 1), (1, 2, 1)))])
        g.event([joined], [((0, 1), ((0, 1, 1),)), ((2,), ())])
        cases = g.cases()
        cases[0].update(transitions=[], productive_nn_event=3, first_nn_event=1,
                        failed_nn_attempts=[dict(formation_event=1, break_event=2, witness_events=[1, 2])])
        _, audit = self.audit(g, cases)
        self.assertEqual(audit['cases'][0]['selected_events'], [3, 4])
        self.assertEqual(len(audit['cases'][0]['displayed_nets']), 2)
        self.assertEqual(len(audit['cases'][0]['case']['witness']), 4)

    def test_all_carrier_changes_not_old_local_generation_selection(self):
        g = fifo_branches()
        cases = g.cases()
        cases[0]['transitions'] = [dict(event=2)]
        result, audit = self.audit(g, cases)
        self.assertEqual(audit['cases'][0]['selected_events'], [1, 2, 4])
        self.assertEqual(len(result['paths'][0]['sequence']), 3)
        self.assertEqual(len(audit['nets']), 4)
        self.assertEqual(len(audit['cases'][0]['case']['witness']), 4)

    def test_no_45_step_limit_or_pagination(self):
        g = long_carrier_path(61)
        result, audit = self.audit(g)
        self.assertEqual(len(result['paths'][0]['sequence']), 61)
        self.assertEqual(len(audit['cases'][0]['displayed_nets']), 61)
        (self.root / 'audit').mkdir()
        files, _ = plain.render(self.root, [result])
        text = (self.root / 'smiles/PAP-H2_CO2.md').read_text()
        self.assertEqual(text.count(' -> '), 61)
        self.assertEqual(text.count('## 路径'), 1)
        self.assertEqual(len(files), 24)

    def test_global_topological_order_excludes_anchor_free_preparation(self):
        g = fifo_branches()
        _, audit = self.audit(g)
        nets = {n['net']: n for n in audit['nets']}
        selected = audit['cases'][0]['selected_nets']
        self.assertEqual([nets[i]['raw_events'][0] for i in selected], [1, 2, 4])
        self.assertEqual(selected, sorted(selected))

    def test_full_species_class_return_fold_keeps_physical_witness(self):
        g, _ = co2_paths([3])
        result, audit = self.audit(g)
        seq = result['paths'][0]['sequence']
        self.assertEqual(len(seq), 1)
        self.assertEqual(len(audit['reactions']), 1)
        self.assertEqual(len(audit['cases'][0]['displayed_nets']), 1)
        self.assertEqual(len(audit['cases'][0]['physical_steps']), 3)
        self.assertEqual(len(audit['cases'][0]['witness_net_refs']), 3)

    def test_same_h_net_selected_twice_only_one_line(self):
        g = crossing_h_nets()
        result, audit = self.audit(g)
        self.assertEqual(len(audit['cases'][0]['selected_events']), 5)
        self.assertEqual(len(result['paths'][0]['sequence']), 3)

    def test_same_generation_different_post_history_all_preparation_variants_one_group(self):
        g, cases = co2_paths([1, 3, 5])
        for c in cases:
            c['transitions'] = [dict(event=c['first_generation_event'])]
        result, audit = self.audit(g, cases)
        self.assertEqual(len(result['paths']), 1)
        self.assertEqual(len(result['paths'][0]['members']), 3)
        self.assertEqual([len(c['case']['witness']) for c in audit['cases']], [1, 3, 5])
        self.assertEqual(len({c['case']['preparation_route'] for c in audit['cases']}), 3)

    def test_target_cancellation_prints_actual_exchange_boundary(self):
        result, audit = self.audit(water_exchange())
        self.assertEqual(audit['nets'][0]['null_classification'], 'NULL_CHEMISTRY')
        self.assertTrue(all(not c['zero_display'] for c in audit['cases']))
        self.assertEqual(len(result['paths'][0]['members']), 2)
        self.assertEqual(result['paths'][0]['sequence'][0][0], '2 H2O -> 2 H2O')
        for c in audit['cases']:
            self.assertEqual(c['display_steps'][0]['mode'], 'endpoint_exchange_uncancelled')
            self.assertNotEqual(c['initial_carrier_state']['signature'], c['final_carrier_state']['signature'])
        (self.root / 'audit').mkdir()
        files, inventory = plain.render(self.root, [result])
        self.assertIn('2 H2O -> 2 H2O', (self.root / 'formula/PAP-H2_H2O.md').read_text())
        item = next(i for i in inventory if (i['material'], i['product']) == ('PAP-H2', 'H2O'))
        self.assertEqual(item['status'], 'PRESENT')
        self.assertEqual(item['final_members'], 2)
        self.assertEqual(len(files), 24)

    def test_initial_product_has_zero_path_but_keeps_root(self):
        g = Graph({0: 'O', 1: 'H', 2: 'H'})
        cid = g.compound((0, 1, 2), ((0, 1, 1), (0, 2, 1)))
        _, audit = self.audit(g)
        self.assertEqual(audit['nets'], [])
        self.assertEqual(audit['roots'], [dict(component=cid, member_mask='0x1')])
        self.assertTrue(audit['cases'][0]['zero_display'])

    def test_censored_h_is_audited_not_claimed_closed_or_fabricated(self):
        result, audit = self.audit(external(censored=True))
        self.assertEqual(audit['nets'][0]['h_state'], 'OPEN_CENSORED')
        self.assertEqual(audit['summary']['censored_H'], 1)
        self.assertTrue(audit['nets'][0]['isolated_H'])
        self.assertEqual(audit['hydrogen'][0]['classification'], 'CENSORED')
        self.assertIn('[H]', result['paths'][0]['sequence'][0][1])

    def test_postgeneration_transitions_are_evidence_not_selection_and_inventory_required(self):
        g, cases = co2_paths([3])
        result, audit = self.audit(g, cases)
        self.assertEqual(len(result['paths'][0]['sequence']), 1)
        self.assertEqual(audit['cases'][0]['case'], cases[0])
        with self.assertRaisesRegex(ValueError, 'coverage'):
            project(g, self.root / 'bad.json', [])

    def test_transient_co2_consumed_inside_h_macro_reaches_actual_final_co2(self):
        g, cases = transient_co2_h_macro()
        result, audit = self.audit(g, cases)
        member = audit['cases'][0]
        self.assertEqual(member['selected_events'], [1, 2, 3, 4, 5])
        self.assertEqual(len(result['paths'][0]['sequence']), 3)
        first, last = result['paths'][0]['sequence'][0], result['paths'][0]['sequence'][-1]
        self.assertIn('CHO2', first[0].split(' -> ')[1].split(' + '))
        self.assertIn('CO2', last[0].split(' -> ')[1].split(' + '))
        target = graph_signature(g.components[cases[0]['component']][1])[1]
        self.assertIn(target, last[1].split(' -> ')[1].split(' + '))
        self.assertEqual(member['final_carrier_state']['components'], [cases[0]['component']])
        self.assertEqual(audit['atom_elements'], {str(a): s for a, s in g.symbols.items()})
        self.assertTrue(all(n['h_state'] == 'CLOSED_COMPOUND_NET' for n in audit['nets']))

    def test_final_water_h_roles_do_not_alias_transient_wrong_h_water(self):
        g = Graph({0: 'O', 1: 'H', 2: 'H', 3: 'O', 4: 'H', 5: 'H', 6: 'Cl'})
        precursor = g.compound((0, 1, 2, 6), ((0, 1, 1), (0, 2, 1), (0, 6, 1)))
        other = g.compound((3, 4, 5), ((3, 4, 1), (3, 5, 1)))
        water, _ = g.event([precursor], [((0, 1, 2), ((0, 1, 1), (0, 2, 1))), ((6,), ())])
        g.event([water, other], [((0, 1, 4), ((0, 1, 1), (0, 4, 1))),
                               ((3, 2, 5), ((3, 2, 1), (3, 5, 1)))])
        _, audit = self.audit(g)
        member = audit['cases'][0]
        self.assertEqual(member['selected_events'], [1, 2])
        self.assertNotEqual(member['physical_steps'][0]['after_state']['signature'],
                            member['final_carrier_state']['signature'])
        self.assertEqual(member['display_steps'][-1]['mode'], 'endpoint_exchange_uncancelled')

    def test_full_structure_isomers_and_a_b_a_product_fold(self):
        g = Graph({0: 'C', 1: 'O', 2: 'O', 3: 'Cl'})
        atoms = (0, 1, 2, 3)
        a = ((0, 1, 1), (0, 2, 1), (2, 3, 1))
        b = ((0, 1, 1), (1, 2, 1), (2, 3, 1))
        initial = g.compound(atoms, a)
        current, = g.event([initial], [(atoms, b)])
        current, = g.event([current], [(atoms, a)])
        g.event([current], [((0, 1, 2), ((0, 1, 1), (0, 2, 1))), ((3,), ())])
        _, audit = self.audit(g)
        member = audit['cases'][0]
        self.assertNotEqual(member['physical_steps'][0]['before_state']['signature'],
                            member['physical_steps'][0]['after_state']['signature'])
        self.assertEqual(member['selected_events'], [3])
        self.assertEqual(member['physical_steps'][1]['removed_nets'], [0])
        self.assertEqual(member['witness_net_refs'], [0, 1, 2])
        self.assertEqual(len(audit['nets']), 3)

    def test_n2_two_initial_carriers_merge_with_full_molecules(self):
        _, audit = self.audit(crossing_h_nets())
        member = audit['cases'][0]
        self.assertEqual(len(member['initial_carrier_state']['components']), 2)
        self.assertEqual(len(member['final_carrier_state']['components']), 1)
        self.assertEqual(len(member['selected_nets']), 3)
        self.assertEqual(member['selected_nets'], sorted(member['selected_nets']))
        self.assertEqual([n['raw_events'] for n in audit['nets']], [[1, 3], [2, 4], [5]])

    def test_return_to_produced_target_class_keeps_alias_not_physical_birth_claim(self):
        g = Graph({0: 'C', 1: 'O', 2: 'O', 3: 'Cl'})
        precursor = g.compound((0, 1, 2, 3), ((0, 1, 1), (0, 2, 1), (0, 3, 1)))
        target_bonds = ((0, 1, 1), (0, 2, 1))
        first, = g.event([precursor], [((0, 1, 2, 3), ((0, 1, 1), (1, 2, 1), (2, 3, 1)))])
        target, chlorine = g.event([first], [((0, 1, 2), target_bonds), ((3,), ())])
        excursion, = g.event([target, chlorine], [((0, 1, 2, 3), ((0, 1, 1), (0, 2, 1), (1, 3, 1)))])
        final, _ = g.event([excursion], [((0, 1, 2), target_bonds), ((3,), ())])
        _, audit = self.audit(g)
        member = audit['cases'][0]
        self.assertEqual(member['selected_events'], [1, 2])
        self.assertEqual(member['retained_endpoint_state']['components'], [target])
        self.assertEqual(member['final_carrier_state']['components'], [final])
        self.assertEqual(member['endpoint_occurrence_alias'], dict(retained_components=[target],
            final_component=final, same_occurrence=False, physical_return_proved=False))
        self.assertEqual(member['physical_steps'][-1]['removed_nets'], [2])

    def test_interior_null_marked_exchange_prints_full_actual_boundary(self):
        g = water_exchange()
        first = g.cases()[0]['component']
        # Deliberately unsanitized source topology; no valence/bond inference allowed.
        g.event([first], [((0, 1, 4), ((0, 1, 1), (1, 4, 1)))])
        _, audit = self.audit(g)
        member = next(c for c in audit['cases'] if len(c['selected_nets']) == 2)
        self.assertEqual([s['mode'] for s in member['display_steps']],
                         ['marked_state_change_uncancelled', 'normalized_native_counter'])
        step = member['display_steps'][0]
        self.assertEqual(plain.paired_reaction(audit['reactions'][step['reaction']])[0], '2 H2O -> 2 H2O')

    def test_nonnull_endpoint_cancels_target_but_full_boundary_keeps_it(self):
        g = Graph({0: 'O', 1: 'H', 2: 'H', 3: 'O', 4: 'H', 5: 'H', 6: 'N', 7: 'Cl'})
        water = g.compound((0, 1, 2), ((0, 1, 1), (0, 2, 1)))
        other = g.compound((3, 4, 5), ((3, 4, 1), (3, 5, 1)))
        cofactor = g.compound((6, 7), ((6, 7, 1),))
        g.event([water, other, cofactor], [((0, 1, 4), ((0, 1, 1), (0, 4, 1))),
            ((3, 2, 5), ((3, 2, 1), (3, 5, 1))), ((6,), ()), ((7,), ())])
        _, audit = self.audit(g)
        net = audit['nets'][0]
        self.assertEqual(net['null_classification'], 'NON_NULL')
        native = audit['reactions'][net['reaction']]
        self.assertFalse(any(t['formula'] == 'H2O' for t in native['after']))
        for member in audit['cases']:
            step = member['display_steps'][0]
            self.assertEqual(step['mode'], 'endpoint_exchange_uncancelled')
            actual = audit['reactions'][step['reaction']]
            self.assertTrue(any(t['formula'] == 'H2O' and t['coefficient'] == 2 for t in actual['after']))

    def test_noninitial_return_to_initial_target_has_real_endpoint_not_empty(self):
        g, cases = co2_paths([2])
        result, audit = self.audit(g, cases)
        member = audit['cases'][0]
        self.assertTrue(member['endpoint_initial_class_return'])
        self.assertFalse(member['zero_display'])
        self.assertEqual(member['selected_events'], [2])
        target = graph_signature(g.components[cases[0]['component']][1])[1]
        self.assertEqual(result['paths'][0]['sequence'][-1][1].split(' -> ')[1], target)

    def test_bond_order_and_remote_full_molecule_changes_are_not_local_aliases(self):
        g = long_carrier_path(4)
        first = plain.component(g.components[1])
        anchors, final_atoms = {0}, {0, 1, 2}
        base = plain.carrier_state({0: 1}, anchors, final_atoms, lambda _: first, g.symbols)
        changed = dict(first, bonds=tuple((a, b, 2 if a == 5 else order) for a, b, order in first['bonds']))
        other = plain.carrier_state({0: 1}, anchors, final_atoms, lambda _: changed, g.symbols)
        self.assertNotEqual(base['signature'], other['signature'])

    def test_global_pass_and_physical_continuity_fail_closed(self):
        g = fifo_branches()
        original = plain.net_block
        with patch.object(plain, 'net_block', wraps=original) as boundary:
            traces = plain.carrier_traces(g.plan(), g.events, g.cases(), g.sources,
                                         lambda c: plain.component(g.components[c]), g.symbols)
        self.assertEqual(boundary.call_count, len(g.plan()['groups']))
        self.assertEqual(len(traces), len(g.cases()))
        plan = g.plan()
        plan['groups'] = [[2], [1], [3], [4]]
        with self.assertRaisesRegex(ValueError, 'current physical carrier'):
            plain.carrier_traces(plan, g.events, g.cases(), g.sources,
                                 lambda c: plain.component(g.components[c]), g.symbols)

    def test_final_oxygen_role_and_full_graph_identity_not_atom_number(self):
        symbols = {0: 'C', 1: 'O', 2: 'O', 3: 'O'}
        g = Graph(symbols)
        wrong = g.compound((0, 1, 3), ((0, 1, 1), (0, 3, 1)))
        right = g.compound((0, 1, 2), ((0, 1, 1), (0, 2, 1)))
        comp = lambda c: plain.component(g.components[c])
        before = plain.carrier_state({0: wrong}, {0}, {0, 1, 2}, comp, symbols)
        after = plain.carrier_state({0: right}, {0}, {0, 1, 2}, comp, symbols)
        self.assertNotEqual(before['signature'], after['signature'])
        # A physical renumbering with the same complete role-colored graph aliases.
        renamed = dict(comp(right), atoms=(13, 7, 11), bonds=((7, 11, 1), (7, 13, 1)))
        equivalent = plain.carrier_state({7: right}, {7}, {7, 11, 13}, lambda _: renamed,
                                          {7: 'C', 11: 'O', 13: 'O'})
        self.assertEqual(after['signature'], equivalent['signature'])

    def test_all_source_nets_outside_target_ancestry_remain_in_json(self):
        g = external()
        g.symbols.update({7: 'C', 8: 'N'})
        extra = g.compound((7, 8), ((7, 8, 1),))
        g.event([extra], [((7,), ()), ((8,), ())])
        _, audit = self.audit(g)
        self.assertEqual(audit['summary']['source_nets'], 3)
        outside = next(n for n in audit['nets'] if n['member_mask'] == '0x0')
        self.assertEqual(outside['raw_events'], [4])
        self.assertFalse(outside['visible'])
        self.assertEqual(outside['null_classification'], 'NOT_EVALUATED_SEALED_SOURCE')


class FormattingTests(unittest.TestCase):
    def test_cn_formula_isomers_keep_distinct_full_smiles_and_coefficients(self):
        a = dict(graph='[C][C][N]', formula='C2N')
        b = dict(graph='[C][N][C]', formula='C2N')
        r = plain.normalize_reaction([a, a], [b, b])
        formula, smiles = plain.paired_reaction(r)
        self.assertEqual(formula, '2 C2N -> 2 C2N')
        self.assertNotEqual(*smiles.split(' -> '))
        self.assertTrue(all(not side.startswith('2 ') for side in smiles.split(' -> ')))
        self.assertTrue(all(len(side.split(' + ')) == 2 for side in smiles.split(' -> ')))
        r = plain.normalize_reaction([a, b], [dict(graph='[C][C][N][C][C][N]', formula='C4N2')])
        self.assertEqual(plain.paired_reaction(r)[0], 'C2N + C2N -> C4N2')
        self.assertEqual(len(r['before']), 2)

    def test_cancellation_is_actual_native_reacnet_counter_not_formula(self):
        path = Path(__file__).resolve().parents[1] / 'algorithm/reacnetgenerator/reacnetgenerator/_reaction.py'
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ReactionsFinder')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_filterreactionpair')
        namespace = dict(Counter=Counter, np=np)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
        a, b = dict(graph='[C][C][N]', formula='C2N'), dict(graph='[C][N][C]', formula='C2N')
        for before, after in [([a, a, b], [b, b, b]), ([a, b], [b, a]), ([a], [b])]:
            graphs = [graph_signature(c['graph'])[1] for c in before + after]
            pair = (list(range(1, len(before) + 1)), list(range(len(before) + 1, len(graphs) + 1)))
            actual = namespace['_filterreactionpair'](SimpleNamespace(mname=np.array(graphs)), pair)
            normalized = plain.normalize_reaction(before, after)
            if actual:
                expected = tuple(tuple(sorted(Counter(side.split('+')).items())) for side in actual)
                self.assertEqual(normalized['key'], expected)
            else:
                self.assertIsNone(normalized)

    def test_exact_grammar_paired_lines_frequency_order_ties_and_all_24_names(self):
        seqs = [(('C2N -> C2N', '[C][C][N] -> [C][N][C]'),),
                (('O + O -> O2', '2 [O] -> [O][O]'),),
                (('C + O -> CO', '[C] + [O] -> [C][O]'),)]
        paths = [dict(product='CO2', sequence=seq, members=[['PAP-H2_1', i * 10 + j, i * 10 + j]
                 for j in range(n)]) for i, (seq, n) in enumerate(zip(seqs, [1, 3, 1]))]
        result = dict(summary=dict(material='PAP-H2', final_members=5), paths=paths)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'audit').mkdir()
            plain.render(root, [result])
            expected = {f'{v}/{m}_{p}.md' for v in ('formula', 'smiles') for m in plain.eq.MATERIALS for p in plain.TARGETS}
            self.assertEqual({str(p.relative_to(root)) for p in root.rglob('*.md')}, expected)
            for material in plain.eq.MATERIALS:
                for product in plain.TARGETS:
                    views = [(root / v / f'{material}_{product}.md').read_text().splitlines() for v in ('formula', 'smiles')]
                    self.assertEqual(len(views[0]), len(views[1]))
                    for left, right in zip(*views):
                        if not left or left.startswith('## '):
                            self.assertEqual(left, right)
                            if left:
                                self.assertRegex(left, r'^## 路径 [1-9][0-9]*$')
                        else:
                            for line in (left, right):
                                self.assertRegex(line, r'^\S.* -> \S.*$')
                                self.assertEqual(line.count(' -> '), 1)
                                self.assertNotRegex(line, r'`|<|https?:|NET|CENSORED|NULL|count|成员|统计|\]\(')
            text = (root / 'formula/PAP-H2_CO2.md').read_text()
            self.assertEqual(text, '## 路径 1\n\nO + O -> O2\n\n## 路径 2\n\nC + O -> CO\n\n## 路径 3\n\nC2N -> C2N\n')
            self.assertEqual((root / 'formula/DAP-2_N2.md').read_bytes(), b'')


class SealedDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.source = self.base / 'source'
        self.source.mkdir()

    def test_read_only_wal_dynamic_h_bindings_no_old_report_and_workers_identical(self):
        _, writer = sealed_fixture(self.source, wal=True)
        self.addCleanup(writer.close)
        sealed_fixture(self.source, run='PAP-H2_2')
        current_h_location(self.source)
        # Deleted old reports are neither read nor restored, and are not dependencies.
        (self.source / 'README.md').unlink()
        (self.source / 'export.audit.json').unlink()
        before_paths = {str(p) for p in self.source.rglob('*') if p.is_file()}
        # SQLite read locks update SHM bookkeeping, not sealed DB/WAL bytes.
        physical_inputs = {p for p in before_paths if not p.endswith('-shm')}
        before = plain.eq.snapshot(physical_inputs)
        for workers in (1, 2):
            result = plain.run_plain(output_root=self.source, destination_root=self.base / f'reader{workers}', workers=workers)
            self.assertEqual(result['final_members'], 2)
            self.assertEqual(result['displayed_path_groups'], 2)
            self.assertEqual(len(result['main_documents']), 24)
            self.assertFalse(result['closed_chemistry_claim'])
            self.assertTrue(result['inputs_unchanged'])
            self.assertTrue(any('/hydrogen_flow/' in p for p in result['input_files_sha256']))
            self.assertTrue(any(p.endswith('.dump.lammpstrj') for p in result['input_files_sha256']))
            self.assertTrue(any(p.endswith('-wal') for p in result['input_files_sha256']))
            self.assertFalse(any('/report/' in p for p in result['input_files_sha256']))
            root = self.base / f'reader{workers}'
            self.assertEqual({p.name for p in root.iterdir()}, {'formula', 'smiles', 'audit'})
            self.assertEqual(len(list(root.rglob('*.json'))), 4)
            self.assertFalse(list(root.rglob('*.sqlite')))
            self.assertEqual((root / 'formula/DAP-2_N2.md').read_bytes(), b'')
            self.assertEqual((root / 'smiles/DAP-2_N2.md').read_bytes(), b'')
            for relative, info in {**result['main_documents'], **result['audit_files']}.items():
                self.assertEqual(digest(root / relative), info['sha256'])
        a, b = self.base / 'reader1', self.base / 'reader2'
        for p in a.rglob('*'):
            if p.is_file():
                self.assertEqual(p.read_bytes(), (b / p.relative_to(a)).read_bytes(), p)
        self.assertEqual(plain.eq.snapshot(physical_inputs), before)
        self.assertEqual({str(p) for p in self.source.rglob('*') if p.is_file()}, before_paths)

    def test_existing_overlapping_and_symlink_destination_refused(self):
        sealed_fixture(self.source)
        existing = self.base / 'existing'
        existing.mkdir()
        marker = existing / 'keep'
        marker.write_text('untouched')
        alias = self.base / 'alias'
        alias.symlink_to(self.source, target_is_directory=True)
        for path in (existing, self.source / 'report', self.base, alias / 'new'):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'exists|overlap'):
                plain.run_plain(output_root=self.source, destination_root=path)
        self.assertEqual(marker.read_text(), 'untouched')
        self.assertFalse((self.source / 'report').exists())

    def test_mutated_generation_fails_before_output_creation(self):
        sealed_fixture(self.source)
        with sqlite3.connect(self.source / 'runtime/chemical/DAP-2_1.generation.sqlite') as db:
            db.execute("UPDATE cases SET mainline='forged'")
        with self.assertRaisesRegex(ValueError, 'unvalidated generation'):
            plain.run_plain(output_root=self.source, destination_root=self.base / 'reader')
        self.assertFalse((self.base / 'reader').exists())

    def test_guard_source_mutation_during_reader_and_no_success_manifest(self):
        sealed_fixture(self.source)
        original = plain.audit_run
        def mutate(*args, **kwargs):
            result = original(*args, **kwargs)
            trajectory = next(self.source.glob('*.dump.lammpstrj'))
            trajectory.write_text(trajectory.read_text() + '\n')
            return result
        with patch.object(plain, 'audit_run', side_effect=mutate):
            with self.assertRaisesRegex(ValueError, 'physical bytes changed'):
                plain.run_plain(output_root=self.source, destination_root=self.base / 'reader')
        self.assertFalse((self.base / 'reader/audit/manifest.json').exists())

    def test_returned_inventory_mismatch_is_rejected(self):
        sealed_fixture(self.source)
        worker = plain._worker
        def forged(*args):
            result = worker(*args)
            result['summary']['case_inventory'][0][0] += 100
            return result
        with patch.object(plain, '_worker', side_effect=forged):
            with self.assertRaisesRegex(ValueError, 'case_inventory'):
                plain.run_plain(output_root=self.source, destination_root=self.base / 'reader')
        self.assertFalse((self.base / 'reader/audit/manifest.json').exists())

    def test_positive_workers_required(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'positive integer'):
                plain.run_plain(output_root=self.source, destination_root=self.base / 'reader', workers=value)


if __name__ == '__main__':
    unittest.main()