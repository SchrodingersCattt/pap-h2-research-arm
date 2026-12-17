"""Synthetic identity-reduction tests; real-data validation is a separate job."""
import ast
from pathlib import Path
import unittest
from co2_n2_close_core import inventory_replay, local_returns


class Fixture:
    def __init__(self):
        self.components, self.events = {}, []

    def add(self, cid, graph, atoms, bonds, producer=0):
        self.components[cid] = dict(id=cid, graph=graph, atoms=atoms, bonds=bonds,
                                    producer=producer)

    def comp(self, cid):
        return self.components[cid]

    def identity(self, cid):
        c = self.comp(cid)
        return c['graph'], tuple(c['atoms']), tuple(c['bonds'])

    def event(self, eid, before, after):
        self.events.append(dict(id=eid, frame=eid, before=before, after=after))


class IdentityTests(unittest.TestCase):
    def test_pipeline_scripts_parse(self):
        here = Path(__file__).resolve().parent
        for name in ('co2_n2_close_core.py', 'build_co2_n2_closed_routes.py',
                     'archive/scan_co2_n2_source_closures.py', 'validate_co2_n2_closed_routes.py'):
            ast.parse((here / name).read_text(), filename=name)

    def test_exact_return_with_unrelated_interleaving(self):
        f = Fixture()
        f.add(1, '[H][C]', [0, 1], ['0-1-1'])
        f.add(2, '[H][O]', [2, 3], ['2-3-1'])
        f.add(3, '[C]', [1], [], 1)
        f.add(4, '[H]', [0], [], 1)
        f.add(5, '[H]', [2], [], 2)
        f.add(6, '[O]', [3], [], 2)
        f.add(7, '[H][C]', [0, 1], ['0-1-1'], 3)
        f.event(1, [1], [3, 4])
        f.event(2, [2], [5, 6])
        f.event(3, [3, 4], [7])
        kept, cycles, details = local_returns(f, f.events, [1, 2])
        self.assertEqual([e['id'] for e in kept], [2])
        self.assertEqual(cycles[0]['event_ids'], [1, 3])
        self.assertEqual(details['aliases'][7], 1)

    def test_hydrogen_exchange_is_not_an_exact_return(self):
        f = Fixture()
        f.add(1, '[H][C]', [0, 1], ['0-1-1'])
        f.add(2, '[H]', [2], [])
        f.add(3, '[C]', [1], [], 1)
        f.add(4, '[H]', [0], [], 1)
        f.add(5, '[H][C]', [1, 2], ['1-2-1'], 2)
        f.event(1, [1], [3, 4])
        f.event(2, [2, 3], [5])
        kept, cycles, _ = local_returns(f, f.events, [1, 2])
        self.assertEqual(len(kept), 2)
        self.assertEqual(cycles, [])

    def test_same_graph_same_atoms_different_bonds_remains(self):
        f = Fixture()
        f.add(1, '[H][O][O]', [0, 1, 2], ['0-1-1', '1-2-1'])
        f.add(2, '[H][O][O]', [0, 1, 2], ['0-2-1', '1-2-1'], 1)
        f.event(1, [1], [2])
        kept, cycles, _ = local_returns(f, f.events, [1])
        self.assertEqual(len(kept), 1)
        self.assertFalse(cycles)

    def test_return_alias_supplies_later_consumer(self):
        f = Fixture()
        f.add(1, '[H][C]', [0, 1], ['0-1-1'])
        f.add(2, '[O]', [2], [])
        f.add(3, '[C]', [1], [], 1)
        f.add(4, '[H]', [0], [], 1)
        f.add(5, '[H][C]', [0, 1], ['0-1-1'], 2)
        f.add(6, '[C]', [1], [], 3)
        f.add(7, '[H][O]', [0, 2], ['0-2-1'], 3)
        f.event(1, [1], [3, 4])
        f.event(2, [3, 4], [5])
        f.event(3, [2, 5], [6, 7])
        kept, _, _ = local_returns(f, f.events, [1, 2])
        final = inventory_replay(f, kept, [1, 2], identity=True)
        self.assertEqual(final[f.identity(7)], 1)
        self.assertEqual([e['id'] for e in kept], [3])

    def test_missing_preparation_is_rejected(self):
        f = Fixture()
        f.add(1, '[H][C]', [0, 1], ['0-1-1'])
        f.add(2, '[C]', [1], [], 1)
        f.add(3, '[H]', [0], [], 1)
        f.event(1, [1], [2, 3])
        with self.assertRaises(AssertionError):
            inventory_replay(f, f.events, [])


if __name__ == '__main__':
    unittest.main()