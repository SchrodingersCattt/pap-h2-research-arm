"""Small assembly negative controls; no production data or output writes."""
import copy
import unittest

from assemble_delivery_4products import render_document
from validate_delivery_4products import (parse_document, check_rendering,
                                         check_elements, check_roots)


def fixture():
    return dict(route_id='synthetic', product='CO2', target=dict(source_relation='same'),
        publication_status='PASS',publication=dict(hydrogen_display_status='NO_BARE_H',limits=[]),
        branches=[dict(id='B001', header='Preparation'), dict(id='B002', header='Reagent')],
        steps=[dict(STEP=i, branch_id=b, depends_on=d, formula_silent=True,
                    netformula='H2O -> H2O', original_graphReactionSMILES='[H][O][H]>>[H][O][H]')
               for i, b, d in [(1, 'B001', []), (2, 'B002', []), (3, 'B001', [1, 2])]])


class AssemblyTests(unittest.TestCase):
    def parsed(self, fmt='formula'):
        route = fixture()
        text = render_document('PAP-2', 'CO2', fmt, [route])
        return route, parse_document(text, fmt, 'PAP-2', 'CO2')

    def test_interleaved_branch_continuation_keeps_order_both_formats(self):
        for fmt in ('formula', 'smiles'):
            route, parsed = self.parsed(fmt)
            check_rendering(parsed, [route], fmt)
            self.assertEqual([s['STEP'] for s in parsed[0]['steps']], [1, 2, 3])
            self.assertTrue(parsed[0]['branches'][-1][1].endswith('（续）'))

    def test_missing_preparation_and_formula_silent_step_rejected(self):
        for fmt in ('formula', 'smiles'):
            route, parsed = self.parsed(fmt)
            parsed[0]['steps'].pop(0)
            with self.assertRaises(AssertionError):
                check_rendering(parsed, [route], fmt)

    def test_whole_branch_grouping_rejected(self):
        route, parsed = self.parsed()
        steps = parsed[0]['steps']
        parsed[0]['steps'] = [steps[0], steps[2], steps[1]]
        with self.assertRaises(AssertionError):
            check_rendering(parsed, [route], 'formula')

    def test_duplicated_preparation_rejected(self):
        route, parsed = self.parsed()
        parsed[0]['steps'].insert(1, copy.deepcopy(parsed[0]['steps'][0]))
        with self.assertRaises(AssertionError):
            check_rendering(parsed, [route], 'formula')

    def test_changed_formula_and_changed_literal_smiles_rejected(self):
        for fmt in ('formula', 'smiles'):
            route, parsed = self.parsed(fmt)
            parsed[0]['steps'][0]['expression'] += 'changed'
            with self.assertRaises(AssertionError):
                check_rendering(parsed, [route], fmt)

    def test_removed_or_falsified_publication_warning_rejected(self):
        route,parsed=self.parsed()
        parsed[0]['notices']=[]
        with self.assertRaises(AssertionError):
            check_rendering(parsed,[route],'formula')
        route,parsed=self.parsed()
        route['publication_status']='NOT_READY'
        with self.assertRaises(AssertionError):
            check_rendering(parsed,[route],'formula')

    def test_root_only_global_shortcut_rejected(self):
        route, parsed = self.parsed()
        parsed[0]['steps'] = parsed[0]['steps'][-1:]
        with self.assertRaises(AssertionError):
            check_rendering(parsed, [route], 'formula')

    def test_smiles_must_be_literal_fenced_expression(self):
        route = fixture()
        text = render_document('PAP-2', 'CO2', 'smiles', [route]).replace('```text', '')
        with self.assertRaises(AssertionError):
            parse_document(text, 'smiles', 'PAP-2', 'CO2')

    def test_absence_has_no_path_or_equation(self):
        for fmt in ('formula', 'smiles'):
            text = render_document('DAP-2', 'N2', fmt, [])
            self.assertEqual(parse_document(text, fmt, 'DAP-2', 'N2'), [])
            with self.assertRaises(AssertionError):
                parse_document(text + '\n## 路径 1\n', fmt, 'DAP-2', 'N2')

    def test_independent_element_and_molecule_counts(self):
        check_elements('2 H2O -> 2 H2O', '[H][O][H].[H][O][H]>>[H][O][H].[H][O][H]')
        for formula, smiles in [('H2O -> HO', '[H][O][H]>>[H][O]'),
                                ('H2O -> H2O', '[H][O]>>[H][O]')]:
            with self.assertRaises(AssertionError):
                check_elements(formula, smiles)

    def test_forbidden_or_noninitial_root_rejected(self):
        route = dict(material='PAP-2', initial_components=[1], displayed_initial_components=[1],
            exact_return_only_roots=[], components={'1': dict(formula='C4H12N2', producer=0,
                born_frame=0, atoms=[0])},
            atom_sources={'0': dict(source='A', source_unit='A:001', initial_component=1)})
        check_roots(route)
        for key, value in [('formula', 'K'), ('producer', 2), ('born_frame', 1)]:
            bad = copy.deepcopy(route)
            bad['components']['1'][key] = value
            with self.assertRaises(AssertionError):
                check_roots(bad)
        route['atom_sources']['0']['source'] = 'K'
        with self.assertRaises(AssertionError):
            check_roots(route)


if __name__ == '__main__':
    unittest.main()