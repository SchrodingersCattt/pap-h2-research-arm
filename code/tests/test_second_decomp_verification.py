"""Occurrence, identity, denominator and no-skipping regressions for verification."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _lib.second_decomp import apply_edits, graph_smiles
from _lib.second_decomp_verification import Component, ReadOnlyDAG, StateClassifier, gated_class, next_event_set, transition, union_state
from products.verify_second_decomp import pool_seed_values


def component(graph, cid=1, born=0, death=101, producer=0, consumer=0):
    return Component(cid, born, death, producer, consumer, frozenset(graph),
                     frozenset(tuple(sorted(e)) for e in graph.edges), graph_smiles(graph))


class VerificationSemanticsTests(unittest.TestCase):
    def setUp(self):
        self.parent = nx.Graph()
        self.elements = {0: "C", 1: "N", 2: "H", 3: "H", 4: "H", 5: "H", 6: "O", 7: "C"}
        self.parent.add_nodes_from((n, {"element": self.elements[n]}) for n in range(5))
        self.parent.add_edges_from([(0, 1), (1, 2), (0, 3), (0, 4)])
        self.candidates = []
        for name, edits in (("forward", [(1, 2), (0, 3)]), ("reverse", [(0, 3), (1, 2)]),
                            ("split", [(1, 2), (0, 1)])):
            product = apply_edits(self.parent, edits)
            text = graph_smiles(product)
            self.candidates.append({"id": name, "product_graph_smiles": text,
                                    "final_graph_id": hashlib.sha256(text.encode()).hexdigest()[:12],
                                    "retained_atom_indices": list(product), "component_count": nx.number_connected_components(product)})
        self.data = {"atoms": [{"index": n, "element": self.elements[n]} for n in self.parent],
                     "bonds": list(self.parent.edges), "candidates": self.candidates,
                     "parent_reference_smiles": graph_smiles(self.parent)}
        self.classifier = StateClassifier(self.data, self.elements, {0: 1, 1: 1, 7: 9})

    def test_reverse_orders_share_one_final_state(self):
        self.assertEqual(len(self.classifier.states), 2)
        product = apply_edits(self.parent, [(1, 2), (0, 3)])
        state = self.classifier.classify(1, [component(product)])
        self.assertEqual(state["state_class"], "two_edit_like")
        self.assertEqual(state["state_family"], "two_H_losses")
        self.assertEqual(self.classifier.states[graph_smiles(product)]["candidate_ids"], ["forward", "reverse"])

    def test_disconnected_products_form_one_site_state(self):
        product = apply_edits(self.parent, [(1, 2), (0, 1)])
        parts = [component(product.subgraph(nodes), cid=i + 1) for i, nodes in enumerate(nx.connected_components(product))]
        result = self.classifier.classify(1, parts)
        self.assertEqual(result["state_class"], "two_edit_like")
        self.assertEqual(result["component_count"], 2)
        self.assertEqual(result["state_family"], "H_loss_plus_opening")

    def test_external_atoms_are_not_induced_away(self):
        product = apply_edits(self.parent, [(1, 2), (0, 3)])
        product.add_node(6, element="O"); product.add_edge(0, 6)
        self.assertEqual(self.classifier.classify(1, [component(product)])["state_class"], "oxygenated_carriers")
        product.add_node(7, element="C"); product.add_edge(6, 7)
        self.assertEqual(self.classifier.classify(1, [component(product)])["state_class"], "mixed_A_carriers")

    def test_parent_recovery_allows_h_exchange_but_not_exact_identity(self):
        product = self.parent.copy(); product.remove_node(2); product.add_node(5, element="H"); product.add_edge(1, 5)
        state = self.classifier.classify(1, [component(product)])
        self.assertEqual(state["state_class"], "parent_connectivity")
        self.assertNotEqual(union_state([component(product)]), union_state([component(self.parent)]))

    def test_raw_parent_string_difference_remains_explicit(self):
        original = component(self.parent)
        changed = Component(original.cid, 0, 101, 0, 0, original.atoms, original.bonds, "different raw graph")
        self.assertEqual(self.classifier.classify(1, [changed])["state_class"], "parent_like_graph")

    def test_no_overlapping_carrier_inventories(self):
        with self.assertRaisesRegex(ValueError, "share atoms"):
            union_state([component(self.parent), component(self.parent, cid=2)])

    def test_earliest_event_wins_and_all_ties_are_kept(self):
        a = component(self.parent, cid=1, death=10, consumer=3)
        b = component(self.parent, cid=2, death=20, consumer=4)
        terminal = component(self.parent, cid=3)
        self.assertEqual(next_event_set([a, b, terminal], 100), (10, (3,)))
        tied = component(self.parent, cid=4, death=10, consumer=5)
        self.assertEqual(next_event_set([a, tied, b], 100), (10, (3, 5)))
        duplicate_consumer = component(self.parent, cid=5, death=10, consumer=3)
        self.assertEqual(next_event_set([a, duplicate_consumer], 100), (10, (3,)))
        self.assertEqual(next_event_set([terminal], 100), (None, ()))

    def test_recovery_and_addition_are_outcomes_not_censoring(self):
        middle = apply_edits(self.parent, [(1, 2)])
        recovered = self.classifier.classify(1, [component(self.parent)])
        result = transition([component(middle)], [component(self.parent)], {0, 1}, self.elements, recovered)
        self.assertEqual(result["change_class"], "parent_connectivity_recovery")
        added = middle.copy(); added.add_node(6, element="O"); added.add_edge(0, 6)
        state = self.classifier.classify(1, [component(added)])
        self.assertEqual(transition([component(middle)], [component(added)], {0, 1}, self.elements, state)["change_class"], "non_H_adduct_or_inventory_change")

    def test_gate_uses_onset_not_onset_plus_window(self):
        state = {"state_class": "two_edit_like", "state_id": "test", "state_family": "two_H_losses"}
        self.assertEqual(gated_class(state, 49, 50, False)[0], "unexited_A")
        self.assertEqual(gated_class(state, 50, 50, False)[0], "two_edit_like")
        self.assertEqual(gated_class(state, 100, 50, True)[0], "unexited_A")
        self.assertEqual(gated_class({"state_class": "parent_connectivity"}, 60, 50, False)[0], "recovered_parent")

    def test_replication_is_seed_level(self):
        data = pd.DataFrame({"material": ["M"] * 3, "seed": [1, 2, 3], "value": [10., 0., 0.]})
        result = pool_seed_values(data, ["material"], "value").iloc[0]
        self.assertEqual(result.n_seeds, 3)
        self.assertAlmostEqual(result["mean"], 10 / 3)
        self.assertAlmostEqual(result["sd"], 5.773502691896258)


class ReadOnlyIntervalTests(unittest.TestCase):
    def test_interval_boundaries_detached_h_and_terminal_sample(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "dag.sqlite"
            db = sqlite3.connect(path)
            db.executescript("CREATE TABLE metadata(key TEXT,value TEXT); CREATE TABLE sources(atom INTEGER,initial_component INTEGER,source TEXT,source_unit TEXT); CREATE TABLE components(id INTEGER PRIMARY KEY,graph TEXT,atoms TEXT,bonds TEXT,formula TEXT,producer INTEGER,born_frame INTEGER); CREATE TABLE events(id INTEGER PRIMARY KEY,frame INTEGER,before_ids TEXT,after_ids TEXT);")
            rows = [(1, 0, 0, [0, 1, 2], [(0, 1), (0, 2)]), (2, 0, 0, [3], []),
                    (3, 2, 1, [0, 2], [(0, 2)]), (4, 2, 1, [1], []),
                    (5, 3, 2, [1, 3], [(1, 3)]), (6, 4, 3, [0], []), (7, 4, 3, [2], []),
                    (8, 5, 4, [0, 2], [(0, 2)])]
            for cid, born, producer, atoms, bonds in rows:
                db.execute("INSERT INTO components VALUES(?,?,?,?,?,?,?)", (cid, "raw", json.dumps(atoms), json.dumps([f"{a}-{b}-1" for a, b in bonds]), "", producer, born))
            for eid, frame, before, after in [(1, 2, [1], [3, 4]), (2, 3, [4, 2], [5]), (3, 4, [3], [6, 7]), (4, 5, [6, 7], [8])]:
                db.execute("INSERT INTO events VALUES(?,?,?,?)", (eid, frame, json.dumps(before), json.dumps(after)))
            db.executemany("INSERT INTO sources VALUES(?,?,?,?)", [(a, 1, "A", "not-a-numeric-site") for a in (0, 1, 2)] + [(3, 2, "X", "X-unit")])
            db.commit(); db.close()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            reader = ReadOnlyDAG(path, {0: "C", 1: "H", 2: "H", 3: "O"}, 6)
            try:
                frames = [0, 2, 3, 4, 5, 6]
                carriers, all_components = reader.snapshots({f: {1} for f in frames}, frames)
                self.assertEqual(carriers[1, 0], [1])
                self.assertEqual(carriers[1, 2], [3])
                self.assertEqual(carriers[1, 4], [6])
                self.assertEqual(carriers[1, 6], [8])
                self.assertEqual(reader.comp(3).death, 4)
                self.assertEqual(reader.comp(8).death, 7)
                # The detached-H event at frame 3 is not the A-skeleton successor.
                self.assertEqual(next_event_set([reader.comp(c) for c in carriers[1, 2]], 6), (4, (3,)))
                self.assertEqual(next_event_set([reader.comp(8)], 6), (None, ()))
                for cids in all_components.values():
                    atoms, _ = union_state([reader.comp(c) for c in cids])
                    self.assertEqual(atoms, {0, 1, 2, 3})
                self.assertAlmostEqual(sum(reader.weights[a] for a in (0, 1, 2)), 1)
            finally:
                reader.close()
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()