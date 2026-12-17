"""Fixed upstream selection and mass-conserving display aggregation regressions."""
import json
from pathlib import Path
import runpy
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RENDER = runpy.run_path(str(ROOT / "scripts/_lib/source_residence_figure.py"))
SELECT = runpy.run_path(str(ROOT / "scripts/_lib/source_residence_selection.py"))
BUILD = runpy.run_path(str(ROOT / "scripts/products/build_source_residence_selection.py"))
PLOT = runpy.run_path(str(ROOT / "scripts/plot_heating.py"))


class DisplaySelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/plots"
        cls.selection = SELECT["read_selection"](p / "source_residence_selection_manifest.json",
                                                 p / "source_residence_display_nodes.csv")
        cls.raw_nodes = pd.read_csv(p / "source_residence_display_nodes.csv")
        cls.nodes, cls.links = RENDER["unified_product_tables"](
            cls.raw_nodes, pd.read_csv(p / "source_residence_display_links.csv"))
        _, key = RENDER["read_species_key"](p / "source_residence_display_species_key.csv",
                                            pd.read_csv(p / "source_residence_species_catalog.csv"))
        cls.style = RENDER["residence_style"](key)

    def test_selection_is_reproducible_and_not_a_per_material_filter(self):
        result, audit = BUILD["select_inventory"](self.raw_nodes, self.style, 1.5)
        self.assertEqual(result["hidden_species"], self.selection["hidden_species"])
        self.assertEqual(result["groups"], self.selection["groups"])
        self.assertEqual(audit.groupby("display_group").retain.nunique().max(), 1)

    def test_carbamate_group_is_kept_and_reported_examples_are_audited(self):
        groups = {g["group"]: g for g in self.selection["groups"]}
        self.assertTrue(groups["carbamic acid"]["retain"])
        self.assertAlmostEqual(groups["carbamic acid"]["peak_mean_percent"], 2.69968, places=3)
        self.assertFalse(groups["chlorocarbonate"]["retain"])
        self.assertFalse(groups["nitrous acid"]["retain"])
        self.assertTrue(groups["molecular nitrogen"]["protected"])
        self.assertTrue(groups["oxidanyl"]["protected"])

    def test_cutoff_is_inclusive_and_groups_are_summed_before_selection(self):
        names = ["carbamic acid", "carbamate", "nitrous acid", "molecular nitrogen"]
        nodes = pd.DataFrame({"material": ["M"] * 4, "stage_rank": [0] * 4,
                              "stage_label": ["0 ps"] * 4, "node": names,
                              "mean_weight": [5.76, 5.76, 0.1, 0.1]})
        style = {"by_name": {n: {"role": "species:" + n} for n in names}}
        result, _ = BUILD["select_inventory"](nodes, style, 1.5)
        self.assertNotIn("carbamate", result["hidden_species"])
        self.assertNotIn("molecular nitrogen", result["hidden_species"])
        self.assertIn("nitrous acid", result["hidden_species"])

    def test_aggregation_is_immutable_and_conserves_each_node_and_source(self):
        nodes, links = self.nodes.copy(deep=True), self.links.copy(deep=True)
        before_style = json.dumps(self.style, sort_keys=True)
        n, e, style, checks = SELECT["apply_selection"](self.nodes, self.links, self.style, self.selection)
        pd.testing.assert_frame_equal(self.nodes, nodes)
        pd.testing.assert_frame_equal(self.links, links)
        self.assertEqual(before_style, json.dumps(self.style, sort_keys=True))
        self.assertTrue(all(checks.values()), checks)
        hidden = set(self.selection["hidden_species"])
        self.assertFalse(set(n.node) & hidden)
        self.assertFalse((set(e.source_node) | set(e.target_node)) & hidden)
        expected = nodes[nodes.node.isin(hidden | {"below-threshold products"})].groupby(["material", "source", "stage_rank"]).mean_weight.sum()
        actual = n[n.node.eq("below-threshold products")].groupby(["material", "source", "stage_rank"]).mean_weight.sum()
        self.assertTrue(np.allclose(expected, actual.reindex(expected.index)))
        self.assertEqual(style["by_name"]["below-threshold products"]["label"], "other products")
        self.assertNotIn("sd_weight", n)  # Do not manufacture grouped uncertainty by adding SDs.

    def test_protected_roles_cannot_be_hidden_by_an_altered_mapping(self):
        altered = {**self.selection, "hidden_species": ["piperazine-1,4-diium"]}
        with self.assertRaisesRegex(ValueError, "protected"):
            SELECT["apply_selection"](self.nodes, self.links, self.style, altered)

    def test_complete_chlorine_pairs_are_protected_even_at_low_abundance(self):
        hidden = set(self.selection["hidden_species"])
        for pair in SELECT["PROTECTED_CHLORINE_PAIRS"]:
            self.assertFalse(set(pair) & hidden)
            for name in pair:
                altered = {**self.selection, "hidden_species": [name]}
                with self.assertRaisesRegex(ValueError, "protected"):
                    SELECT["apply_selection"](self.nodes, self.links, self.style, altered)

    def test_salience_audit_matches_rendered_link_statistics(self):
        p = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/plots"
        actual = BUILD["ribbon_salience"](self.raw_nodes, pd.read_csv(p / "source_residence_display_links.csv"),
                                           self.style, self.selection)
        self.assertEqual(actual, self.selection["ribbon_salience"])
        nco = next(r for r in actual if r["group"] == "isocyanic acid / isocyanate")
        self.assertTrue(nco["bright_color_priority"])
        self.assertLess(nco["median_ribbon_percent_of_768"], .25)

    def test_thin_ribbon_layering_preserves_paths_alpha_and_colors(self):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        try:
            weighted = []
            for weight in (1.0, 100.0, 0.1):
                RENDER["ribbon"](ax, 0, 0, weight / 100, 1, .1, .1 + weight / 100, "#008E68", .8)
                weighted.append((weight, ax.patches[-1]))
            snapshots = [(patch.get_path().vertices.copy(), patch.get_facecolor(), patch.get_alpha())
                         for _, patch in weighted]
            self.assertTrue(RENDER["prioritize_thin_ribbons"](weighted))
            self.assertEqual([w for w, p in sorted(weighted, key=lambda x: x[1].get_zorder())], [100., 1., .1])
            for (_, patch), (vertices, color, alpha) in zip(weighted, snapshots):
                np.testing.assert_array_equal(patch.get_path().vertices, vertices)
                self.assertEqual(patch.get_facecolor(), color)
                self.assertEqual(patch.get_alpha(), alpha)
                self.assertLess(patch.get_zorder(), 2)
        finally:
            plt.close(fig)

    def test_subset_render_preserves_other_receipts_and_custom_metadata(self):
        previous = {"data_dir": str(ROOT), "products": ["other", "source_residence"],
                    "files": [{"path": "other.png", "sha256": "keep"}, {"path": "source.png", "sha256": "old"}],
                    "input_files": [{"path": "other.csv"}], "analysis_manifest": {"sha256": "keep-analysis"},
                    "user_note": "preserve"}
        current = {"data_dir": str(ROOT), "products": ["source_residence"],
                   "files": [{"path": "source.png", "sha256": "new"}], "input_files": [{"path": "source.csv"}],
                   "plotter": "plot.py", "plotter_sha256": "new-code", "source_residence_selection": {"path": "selection.json"}}
        merged = PLOT["merge_source_residence_manifest"](previous, current)
        self.assertEqual(merged["user_note"], "preserve")
        self.assertEqual(merged["analysis_manifest"], previous["analysis_manifest"])
        self.assertEqual(merged["products"], previous["products"])
        self.assertEqual(merged["files"], [previous["files"][0], current["files"][0]])
        self.assertEqual(previous["files"][1]["sha256"], "old")


if __name__ == "__main__":
    unittest.main()