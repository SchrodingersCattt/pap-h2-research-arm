"""Narrow graph-identity and conservation checks for source-residence recovery."""
import json
import runpy
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PLOTS = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/plots"
sys.path.insert(0, str(ROOT / "scripts/products"))
MODULE = runpy.run_path(str(ROOT / "scripts/products/recover_source_residence_openings.py"),
                        run_name="source_residence_opening_test")


class OpeningRecoveryTests(unittest.TestCase):
    def test_representatives_match_exactly_the_ten_pure_graphs(self):
        exits = pd.read_csv(PLOTS.parent / "audit/persistent_exits.csv")
        audit = pd.read_csv(PLOTS / "source_residence_opening_graph_audit.csv")
        self.assertEqual(len(audit), 10)
        self.assertFalse(audit.duplicated(["material", "raw_graph"]).any())
        for row in audit.itertuples():
            events = exits[(exits.material == row.material) & (exits.temperature_K == 1666) &
                           (exits.operation == row.operation) & (~exits.censored)]
            self.assertEqual(set(events.descendant), {row.raw_graph})
            self.assertNotIn(";", row.operation)
            self.assertTrue(MODULE["same_connectivity"](row.raw_graph, ROOT / row.representative))
        self.assertTrue(audit.operation.str.fullmatch(
            r"(?:break:C-[NC]_[a-z_]+|H-:C_[a-z_]+)"
        ).all())
        self.assertNotIn("break:C-C_short_arc", set(audit.operation))
        hpz = audit[audit.material.eq("PAP-H2")].set_index("operation")
        self.assertFalse(MODULE["same_connectivity"](
            hpz.loc["break:C-N_short_arc", "raw_graph"],
            ROOT / hpz.loc["break:C-N_long_arc", "representative"],
        ))
        for operation in ("H-:C_short_alpha", "H-:C_long_alpha", "H-:C_long_beta"):
            self.assertEqual(hpz.loc[operation, "role"], "C-H")
        self.assertNotEqual(hpz.loc["H-:C_long_alpha", "raw_graph"],
                            hpz.loc["H-:C_long_beta", "raw_graph"])

    def test_only_exact_graph_at_matching_atom_time_is_recovered(self):
        manifest = json.loads((PLOTS.parent / "source_residence_opening_recovery_manifest.json").read_text())
        raw_path = Path(manifest["inputs"]["raw_checkpoints"]["path"])
        if not raw_path.is_absolute():
            raw_path = ROOT / raw_path
        if not raw_path.is_file():
            self.skipTest("explicit unthresholded raw-checkpoint input is not present in this checkout")
        checkpoints = pd.read_csv(raw_path,
                                  usecols=["material", "seed", "source", "source_unit_id",
                                           "atom_id_zero_based", "time_ps", "raw_graph"])
        audit = pd.read_csv(PLOTS / "source_residence_opening_graph_audit.csv")
        stages = pd.read_csv(PLOTS / "source_residence_atom_stages.csv.gz")
        recovered = stages[stages.node.isin(audit.display_name)]
        self.assertTrue(recovered.stage_kind.eq("time").all())
        keys = ["material", "seed", "source", "source_unit_id", "atom_id_zero_based", "time_ps"]
        recovered = recovered.assign(time_ps=recovered.stage_value).merge(
            checkpoints, on=keys, validate="one_to_one")
        joined = recovered.merge(audit[["material", "display_name", "raw_graph"]],
                                 left_on=["material", "node"], right_on=["material", "display_name"],
                                 validate="many_to_one", suffixes=("_checkpoint", "_audit"))
        self.assertTrue(joined.raw_graph_checkpoint.eq(joined.raw_graph_audit).all())

    def test_source_totals_and_branch_provenance_are_unchanged(self):
        stages = pd.read_csv(PLOTS / "source_residence_atom_stages.csv.gz")
        self.assertEqual(set(stages.material), {"DAP-2", "PAP-2", "PAP-H2"})
        totals = stages[stages.stage_kind.eq("time")].groupby(
            ["material", "seed", "source", "stage_label"]).source_weight.sum().reset_index()
        self.assertTrue(np.allclose(totals.source_weight,
                                    totals.source.map({"A": 192.0, "X": 576.0})))
        self.assertTrue(stages.source_weight.gt(0).all())
        manifest = json.loads((PLOTS.parent / "source_residence_opening_recovery_manifest.json").read_text())
        self.assertTrue(manifest["checks"]["source_totals_conserved"])


if __name__ == "__main__":
    unittest.main()