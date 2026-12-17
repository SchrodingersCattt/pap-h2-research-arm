"""Grey-ribbon identity, weighting and composition regressions."""
from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _lib.second_decomp_verification import Component
from products.audit_source_residence_other import RESIDUAL, atom_links, describe_component, grey_links, pool


def comp(atoms, bonds, cid=1):
    return Component(cid, 0, 100, 0, 0, frozenset(atoms), frozenset(tuple(sorted(e)) for e in bonds), "raw")


class GreyFlowTests(unittest.TestCase):
    def frame(self):
        rows = []
        for label, names in (("1 ps", ["NH-product", "NH-product", "CH-product"]),
                              ("5 ps", ["hidden", RESIDUAL, "water"])):
            for atom, name in enumerate(names):
                rows.append({"material": "M", "seed": 26083101, "source": "A", "atom_id_zero_based": atom,
                             "source_unit_id": "A:arbitrary", "parent_branch": "C-C opening",
                             "node": name, "ungated_node": name, "source_weight": .5, "stage_label": label})
        return pd.DataFrame(rows)

    def test_source_state_not_first_exit_branch_selects_flow(self):
        links = atom_links(self.frame(), ["1 ps", "5 ps"])
        selected = grey_links(links, {"NH-product": "N-H", "CH-product": "C-H"}, {"hidden"}, ["N-H", "C-H"])
        self.assertEqual(len(selected), 2)
        self.assertEqual(set(selected.source_role), {"N-H"})
        self.assertEqual(set(selected.main_branch), {"C-C opening"})
        self.assertEqual(set(selected.residual_origin), {"inherited_residual", "hidden_named_species"})
        self.assertEqual(selected.weight.sum(), 1.)
        self.assertTrue(selected.to_stage.eq("5 ps").all())

    def test_missing_checkpoint_or_changing_weight_fails(self):
        frame = self.frame()
        with self.assertRaisesRegex(ValueError, "missing atom"):
            atom_links(frame.iloc[:-1], ["1 ps", "5 ps"])
        frame.loc[frame.index[-1], "source_weight"] = 1
        with self.assertRaisesRegex(ValueError, "weight changed"):
            atom_links(frame, ["1 ps", "5 ps"])

    def test_duplicate_atom_checkpoint_fails(self):
        frame = self.frame()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            atom_links(pd.concat([frame, frame.iloc[:1]]), ["1 ps", "5 ps"])

    def test_source_unit_and_seed_identity_are_fixed(self):
        frame = self.frame()
        frame.loc[frame.index[-1], "source_unit_id"] = "different"
        with self.assertRaisesRegex(ValueError, "source unit changed"):
            atom_links(frame, ["1 ps", "5 ps"])
        with self.assertRaisesRegex(ValueError, "unexpected seed"):
            pool(pd.DataFrame({"group": ["a"], "seed": [123], "weight": [1.]}), ["group"])

    def test_group_then_zero_fill_three_seeds(self):
        data = pd.DataFrame({"group": ["a", "a"], "seed": [26083101, 26083101], "weight": [1., 2.]})
        row = pool(data, ["group"]).iloc[0]
        self.assertAlmostEqual(row.mean_weight, 1.)
        self.assertAlmostEqual(row.sd_weight, 3 ** .5)
        self.assertEqual(row.seed_min, 0)
        self.assertEqual(row.seed_max, 3)

    def test_composition_separates_dehydrogenation_oxygenation_fragments_and_mixed_A(self):
        elements = {0: "C", 1: "N", 2: "H", 3: "H", 4: "H", 5: "O", 7: "C", 8: "H"}
        roots = {1: comp([0, 1, 2, 3, 4], [(0, 1), (0, 2), (1, 3), (0, 4)]),
                 2: comp([7, 8], [(7, 8)], cid=2)}
        owners = {0: 1, 1: 1, 7: 2}
        pure = comp([0, 1, 2, 3], [(0, 1), (0, 2), (1, 3)])
        state = describe_component(pure, elements, owners, roots)
        self.assertEqual(state["target_category"], "intact_A_H_depleted")
        self.assertEqual(state["net_H_deficit"], 1)
        oxygenated = comp([0, 1, 2, 3, 5], [(0, 1), (0, 2), (1, 3), (0, 5)])
        self.assertEqual(describe_component(oxygenated, elements, owners, roots)["target_category"], "single_A_oxygenated_intact_skeleton")
        opened = comp([0, 1, 2, 3, 5], [(0, 2), (1, 3), (0, 5), (5, 1)])
        self.assertEqual(describe_component(opened, elements, owners, roots)["target_category"], "single_A_oxygenated_opened_or_rearranged")
        fragment = comp([0, 2, 5], [(0, 2), (0, 5)])
        self.assertEqual(describe_component(fragment, elements, owners, roots)["target_category"], "single_A_oxygenated_fragment")
        mixed = comp([0, 1, 7, 5], [(0, 1), (0, 5), (5, 7)])
        self.assertEqual(describe_component(mixed, elements, owners, roots)["target_category"], "mixed_A_oxygenated_carrier")
        self.assertEqual(describe_component(comp([2], []), elements, owners, roots)["target_category"], "H_only_component")


if __name__ == "__main__":
    unittest.main()