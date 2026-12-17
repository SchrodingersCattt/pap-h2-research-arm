"""Regression tests for color separation without species removal or regrouping."""
import runpy
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(ROOT / "scripts/_lib/source_residence_figure.py"))


class SourceResidenceColorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plots = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs/plots"
        _, key = MODULE["read_species_key"](
            plots / "source_residence_display_species_key.csv",
            pd.read_csv(plots / "source_residence_species_catalog.csv"),
        )
        cls.style = MODULE["residence_style"](key)
        helper = runpy.run_path(str(ROOT / "scripts/_lib/source_residence_selection.py"))
        selection = helper["read_selection"](plots / "source_residence_selection_manifest.json",
                                               plots / "source_residence_display_nodes.csv")
        nodes, links = MODULE["unified_product_tables"](
            pd.read_csv(plots / "source_residence_display_nodes.csv"),
            pd.read_csv(plots / "source_residence_display_links.csv"))
        _, _, cls.style, _ = helper["apply_selection"](nodes, links, cls.style, selection)

    def test_priority_pairs_pass_at_actual_ribbon_opacity(self):
        report = MODULE["color_discrimination_qa"](self.style)
        self.assertTrue(report["passed"], report["pairs"])
        self.assertGreater(len(report["pairs"]), 6)
        self.assertTrue(report["water_oh_same_hue_distinct_shades"])
        self.assertTrue(report["chlorine_oxybase_lighter"])
        self.assertTrue(all(r["passed"] for r in report["thin_species_visibility"]))
        self.assertEqual(report["ribbon_alpha"], MODULE["RIBBON_ALPHA"])

    def test_user_reported_conflicts_have_explicit_guards(self):
        pairs = {(r["left"], r["right"]): r for r in MODULE["color_discrimination_qa"](self.style)["pairs"]}
        for left, right, target in (
            ("carbon dioxide", "molecular nitrogen", 32),
            ("oxidane", "oxidanyl", 20),
            ("role:C-N", "isocyanic acid / isocyanate", 20),
            ("perchlorate", "perchloric acid", 20),
            ("chlorine trioxide", "chloric acid", 20),
            ("chlorine dioxide", "HClO2 connectivity state", 20),
            ("oxidane", "chloric acid", 17),
        ):
            self.assertGreaterEqual(pairs[left, right]["distance"], target)

    def test_reported_conflicts_improve_over_previous_palette(self):
        colors = {name: row["color"] for name, row in self.style["by_name"].items()}
        colors.update(self.style["role_colors"])
        for left, right, old_left, old_right in (
            ("carbon dioxide", "molecular nitrogen", "#4A1B40", "#5F3D1D"),
            ("oxidane", "oxidanyl", "#06464B", "#06464B"),
        ):
            old_distance = MODULE["ribbon_color_distance"](old_left, old_right, 0.55)
            new_distance = MODULE["ribbon_color_distance"](colors[left], colors[right])
            self.assertGreater(new_distance, old_distance, (left, right))

    def test_slash_groups_still_share_one_color(self):
        for group in (
            ("oxidane", "oxidanium"),
            ("azane", "azanium"),
            ("dinitrogen monoxide", "nitrogen monoxide", "nitrogen dioxide"),
            ("CN connectivity state", "HCN connectivity state"),
            ("carbamic acid", "carbamate"),
            ("carbonic acid", "hydrogencarbonate", "carbonate"),
        ):
            self.assertEqual(len({self.style["by_name"][name]["color"] for name in group}), 1)

    def test_chemical_pairs_follow_requested_lightness_direction(self):
        from colorsys import rgb_to_hsv
        from matplotlib.colors import to_rgb
        for base, acid in (
            ("perchlorate", "perchloric acid"),
            ("chlorine trioxide", "chloric acid"),
            ("chlorine dioxide", "HClO2 connectivity state"),
            ("chlorine monoxide", "hypochlorous acid"),
            ("chlorine atom", "hydrogen chloride"),
            ("nitrate", "nitric acid"),
            ("carbon dioxide", "carbon monoxide"),
            ("oxidane", "oxidanyl"),
        ):
            if {base, acid} & set(self.style["hidden_species"]):
                continue
            dark = self.style["by_name"][base]["color"]
            light = self.style["by_name"][acid]["color"]
            dark_hue, _, dark_value = rgb_to_hsv(*to_rgb(dark))
            light_hue, _, light_value = rgb_to_hsv(*to_rgb(light))
            hue_difference = abs(dark_hue - light_hue)
            hue_difference = min(hue_difference, 1 - hue_difference) * 360
            self.assertLess(hue_difference, 20, (base, acid))
            if base in {"perchlorate", "chlorine trioxide", "chlorine dioxide", "chlorine monoxide"}:
                self.assertGreater(dark_value - light_value, 0.25, (base, acid))
            else:
                self.assertGreater(light_value - dark_value, 0.25, (base, acid))
            self.assertGreater(MODULE["ribbon_color_distance"](dark, light), 20, (base, acid))

    def test_every_effective_state_color_has_a_visible_swatch(self):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        try:
            registry = []
            legend = MODULE["draw_shared_legend"](ax, self.style, registry, bottom_anchor=0.05)
            expected = {row["color"] for row in self.style["by_name"].values()}
            self.assertTrue(expected.issubset(legend["swatch_colors"]), expected - set(legend["swatch_colors"]))
            self.assertNotIn(MODULE["formula_mathtext"]("HNO2"), [item["text"] for item in registry])
            self.assertIn("other products", [item["text"] for item in registry])
            labels = [item["text"] for item in registry]
            self.assertIn("water / hydronium", labels)
            self.assertIn(MODULE["formula_mathtext"]("OH"), labels)
            for acid in ("HClO4", "HClO3", "HClO2", "HClO"):
                self.assertIn(MODULE["formula_mathtext"](acid), labels)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()