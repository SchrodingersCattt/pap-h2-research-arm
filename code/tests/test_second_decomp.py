"""Two-step candidate completeness and exact ordered-evidence checks."""
from collections import Counter
import json
from pathlib import Path
import sqlite3
import sys
import unittest

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _lib.second_decomp import (CLASSES, apply_edits, edge, edges, enumerate_candidates,
                               isomorphic, smiles_graph, classify_parent_edges)

CATALOG = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/second_decomp/second_decomp_catalog.json"


@unittest.skipUnless(CATALOG.is_file(), "local second-step evidence catalog is required")
class SecondDecompTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads(CATALOG.read_text())
        cls.parents, cls.lookups = {}, {}
        for material, data in cls.catalog["materials"].items():
            g = nx.Graph()
            g.add_nodes_from((a["index"], {k: v for k, v in a.items() if k != "index"}) for a in data["atoms"])
            g.add_edges_from(data["bonds"])
            cls.parents[material] = g
            _, cls.lookups[material], _ = enumerate_candidates(g, material)

    def test_complete_ordered_site_pair_space(self):
        expected = {"DAP-2": (35, 506, 16), "PAP-2": (36, 306, 16), "PAP-H2": (96, 420, 63)}
        for m, d in self.catalog["materials"].items():
            values = (len(d["candidates"]), sum(c["equivalent_ordered_atom_edits"] for c in d["candidates"]),
                      len({(c["first_class"], c["second_class"]) for c in d["candidates"]}))
            self.assertEqual(values, expected[m])
            count = self.parents[m].number_of_edges()
            self.assertEqual(values[1], count * (count - 1))

    def test_parent_and_all_products_roundtrip_explicit_graph_smiles(self):
        for material, d in self.catalog["materials"].items():
            parent = self.parents[material]
            self.assertTrue(isomorphic(parent, smiles_graph(d["parent_reference_smiles"])))
            for c in d["candidates"]:
                final = apply_edits(parent, c["edits"])
                self.assertTrue(isomorphic(final, smiles_graph(c["product_graph_smiles"])), c["id"])
                self.assertTrue(isomorphic(final, smiles_graph(c["mapped_product_graph_smiles"])), c["id"])
                self.assertEqual(sorted(final), c["retained_atom_indices"])
                self.assertEqual(sorted(edges(final)), [tuple(e) for e in c["retained_bonds"]])

    def test_non_h_atoms_and_all_disconnected_components_are_preserved(self):
        found_split = False
        for material, d in self.catalog["materials"].items():
            parent = self.parents[material]
            heavy = {i for i in parent if parent.nodes[i]["element"] != "H"}
            for c in d["candidates"]:
                product = apply_edits(parent, c["edits"])
                self.assertEqual({i for i in product if product.nodes[i]["element"] != "H"}, heavy)
                self.assertEqual(nx.number_connected_components(product), c["component_count"])
                for i in product:
                    self.assertEqual(product.nodes[i]["xyz"], parent.nodes[i]["xyz"])
                found_split |= c["component_count"] > 1
        self.assertTrue(found_split)

    def test_deleting_same_bond_twice_is_not_a_candidate(self):
        for parent in self.parents.values():
            e = next(iter(parent.edges))
            with self.assertRaisesRegex(ValueError, "same H or bond"):
                apply_edits(parent, [e, e])

    def test_only_short_cc_twice_has_no_available_second_bond(self):
        for material, d in self.catalog["materials"].items():
            found = {(c["first_class"], c["second_class"]) for c in d["candidates"]}
            missing = {(a, b) for a in CLASSES[material] for b in CLASSES[material]} - found
            self.assertEqual(missing, {("C2-CC", "C2-CC")} if material == "PAP-H2" else set())

    def test_reverse_order_is_not_inferred_from_final_structure(self):
        for d in self.catalog["materials"].values():
            nh_ch = {c["final_graph_id"] for c in d["candidates"] if c["first_class"] == "N-H" and "H" in c["second_class"] and c["second_class"] != "N-H"}
            ch_nh = {c["final_graph_id"] for c in d["candidates"] if c["second_class"] == "N-H" and "H" in c["first_class"] and c["first_class"] != "N-H"}
            self.assertTrue(nh_ch & ch_nh)

    def test_corrected_paph2_alpha_beta_taxonomy(self):
        parent = self.parents["PAP-H2"]
        by_label = {d["label"]: i for i, d in parent.nodes(data=True)}
        labels = classify_parent_edges(parent, "PAP-H2")
        self.assertEqual(labels[edge(by_label["C5"], by_label["H5A"])], "C3a-H")
        self.assertEqual(labels[edge(by_label["C4"], by_label["H4A"])], "C3b-H")

    def test_all_databases_and_absent_candidates_have_explicit_status(self):
        not_detected = []
        for d in self.catalog["materials"].values():
            self.assertEqual(len(d["database_receipts"]), 3)
            total = Counter()
            for r in d["database_receipts"]:
                self.assertEqual(r["A_sites_checked"], 192)
                self.assertEqual(r["metadata"]["frames"], 10001)
                total.update(r["candidate_counts"])
            for c in d["candidates"]:
                self.assertEqual(c["raw_ordered_occurrences"], total[c["id"]])
                self.assertLessEqual(c["first_step_accepted_exit_occurrences"], c["raw_ordered_occurrences"])
                self.assertEqual(c["status"], "detected" if total[c["id"]] else "not detected")
                if c["status"] == "not detected":
                    self.assertFalse(c["examples"])
                    not_detected.append(c["id"])
        self.assertEqual(len(not_detected), 12)

    def test_every_retained_example_has_exact_producer_consumer_order(self):
        if any(not Path(r["input"]["path"]).is_file() for d in self.catalog["materials"].values() for r in d["database_receipts"]):
            self.skipTest("local readonly lineage databases required for example replay")
        for material, data in self.catalog["materials"].items():
            sources = {r["seed"]: r["input"]["path"] for r in data["database_receipts"]}
            dbs = {seed: sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) for seed, path in sources.items()}
            def component(db, cid):
                atoms, bonds = db.execute("SELECT atoms,bonds FROM components WHERE id=?", (cid,)).fetchone()
                return set(json.loads(atoms)), {edge(*map(int, b.split("-")[:2])) for b in json.loads(bonds)}
            try:
                for c in data["candidates"]:
                    for e in c["examples"]:
                        db = dbs[e["seed"]]
                        f1, b1, a1 = db.execute("SELECT frame,before_ids,after_ids FROM events WHERE id=?", (e["first_event"],)).fetchone()
                        f2, b2, a2 = db.execute("SELECT frame,before_ids,after_ids FROM events WHERE id=?", (e["second_event"],)).fetchone()
                        self.assertLess(f1, f2)
                        self.assertIn(e["intermediate_component"], json.loads(a1))
                        self.assertIn(e["intermediate_component"], json.loads(b2))
                        root_atoms, root_bonds = component(db, e["initial_component"])
                        self.assertTrue(any(component(db, cid) == (root_atoms, root_bonds) for cid in json.loads(b1)))
                        _, middle_bonds = component(db, e["intermediate_component"])
                        self.assertEqual(root_bonds - middle_bonds, {tuple(e["first_broken_bond_global"])})
                        final_bonds = set().union(*(component(db, cid)[1] for cid in e["A_product_components"]))
                        self.assertEqual(root_bonds - final_bonds, {tuple(e["first_broken_bond_global"]), tuple(e["second_broken_bond_global"])})
                        self.assertFalse(final_bonds - root_bonds)
                        mapping = {int(k): v for k, v in e["global_to_parent_atom_map"].items()}
                        pair = tuple(edge(mapping[a], mapping[b]) for a, b in (e["first_broken_bond_global"], e["second_broken_bond_global"]))
                        self.assertEqual(self.lookups[material][pair]["id"], c["id"])
            finally:
                for db in dbs.values():
                    db.close()


if __name__ == "__main__":
    unittest.main()