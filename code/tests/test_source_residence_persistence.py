import runpy
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


MODULE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/products/build_source_residence_display.py"))


class FirstExitGateTests(unittest.TestCase):
    def test_onset_censoring_recovery_membership_and_conservation(self):
        rows = []
        for time in (0, 1, 2, 3):
            for atom in (10, 11, 20, 21, 99):
                source = "X" if atom == 99 else "A"
                node = "parent" if time in (0, 3) else "CN connectivity state"
                rows.append(dict(material="DAP-2", seed=1, source=source,
                                 atom_id_zero_based=atom, source_unit_id="deliberately-not-site",
                                 stage_value=time, stage_label=f"{time} ps", node=node,
                                 source_weight=576 if source == "X" else 0.5))
        raw = pd.DataFrame(rows)
        exits = pd.DataFrame([
            dict(material="DAP-2", seed=1, temperature_K=1666, persistence_fs=500,
                 site=700, parent_atom_ids_zero_based="10;11", exit_time_fs=2000, censored=False),
            dict(material="DAP-2", seed=1, temperature_K=1666, persistence_fs=500,
                 site=900, parent_atom_ids_zero_based="20;21", exit_time_fs=np.nan, censored=True),
        ])
        gated, audit = MODULE["gate_first_exit"](raw, exits)
        def state(atom, time):
            return gated.loc[gated.atom_id_zero_based.eq(atom) & gated.stage_value.eq(time), "node"].item()
        self.assertEqual(state(10, 1), "parent")
        self.assertEqual(state(11, 1), "parent")
        self.assertEqual(state(10, 2), "CN connectivity state")
        self.assertEqual(state(10, 3), "recovered parent: parent")
        self.assertEqual(state(20, 2), "parent")
        self.assertEqual(state(21, 3), "parent")
        pd.testing.assert_frame_equal(raw[raw.source.eq("X")].reset_index(drop=True),
                                      gated[gated.source.eq("X")].reset_index(drop=True))
        self.assertTrue(np.allclose(raw.groupby("stage_label").source_weight.sum(),
                                    gated.groupby("stage_label").source_weight.sum()))
        self.assertTrue(np.allclose(audit.main_evo_unexited, audit.gated_unexited_weight))
        self.assertEqual(raw.loc[raw.atom_id_zero_based.eq(10) & raw.stage_value.eq(1), "node"].item(), "CN connectivity state")

    def test_recovered_parent_has_distinct_style(self):
        renderer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/_lib/source_residence_figure.py"))
        style = renderer["residence_style"]([dict(names=("piperazine-1,4-diium",), display_code="p", display_names="piperazine-1,4-diium")])
        self.assertNotEqual(style["by_name"]["piperazine-1,4-diium"]["color"],
                    style["by_name"]["recovered parent: piperazine-1,4-diium"]["color"])


if __name__ == "__main__":
    unittest.main()