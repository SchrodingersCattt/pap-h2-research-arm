"""Optional palette optimization checks; not part of the manuscript-only gate."""
import colorsys
import importlib.util
import runpy
import unittest
from pathlib import Path


COLORS = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/_lib/heating_colors.py"))


def hsv(hex_color):
    return colorsys.rgb_to_hsv(*(int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)))


class PaletteOptimizationTests(unittest.TestCase):
    def test_reactions_are_slightly_darker_without_hue_shift(self):
        original = ("#56B4E9", "#009E73", "#009E73", "#7fa31c",
                    "#0f7555", "#D55E00", "#E69F00", "#CC79A7")
        for old, new in zip(original, COLORS["REACTION_COLORS"].values()):
            old_h, _, old_v = hsv(old)
            new_h, _, new_v = hsv(new)
            self.assertLess(min(abs(old_h - new_h), 1 - abs(old_h - new_h)) * 360, 2)
            self.assertAlmostEqual(new_v / old_v, .90, delta=.015)

    def test_roles_follow_reaction_anchors_and_ch_merges(self):
        reactions = COLORS["REACTION_COLORS"]
        roles = COLORS["SOURCE_RESIDENCE_ROLE_COLORS"]
        self.assertEqual(roles["N-H"], reactions["HT-NH-ClO4"])
        self.assertEqual(roles["C-H"], reactions["HT-CH-ClO4"])
        self.assertEqual(roles["C-N"], reactions["RO-CN"])
        self.assertEqual(roles["C-C"], COLORS["SPECIES_COLORS"]["C-C-open"])
        self.assertEqual(reactions["HT-C2-ClO4"], reactions["HT-CH-ClO4"])
        self.assertEqual(len({roles[name] for name in ("N-H", "C-H", "C-N")}), 3)

    @unittest.skipUnless(importlib.util.find_spec("colorspacious"), "optional CVD simulator not installed")
    def test_seeded_global_optimization_reproduces_installed_palette(self):
        palette, report = COLORS["optimize_source_residence_palette"]()
        self.assertEqual(palette, COLORS["SOURCE_RESIDENCE_PALETTE"])
        self.assertEqual((report["seed"], report["iterations"]), (20260925, 24000))
        self.assertTrue(report["priority_constraints_passed"])
        self.assertTrue(report["salience_constraints_passed"])
        self.assertEqual(report["after"], COLORS["palette_report"]())
        self.assertEqual(report["after"]["ribbon_alpha"], .80)
        self.assertEqual(report["after"]["swatch_count"], 25)
        self.assertIn("OKLab", report["after"]["metric"])
        for vision, minimum in (("normal", 6), ("deutan", 2.5),
                ("protan", 3.5), ("tritan", 3)):
            self.assertGreater(report["before_uniform_lightness_shift"][vision]["minimum"], minimum)
            self.assertGreater(report["after"][vision]["minimum"], report["before"][vision]["minimum"])

    def test_user_assigned_bright_colors_have_chroma_and_background_contrast(self):
        for name in COLORS["SOURCE_RESIDENCE_BRIGHT_NAMES"]:
            report = COLORS["swatch_visibility"](COLORS["SOURCE_RESIDENCE_PALETTE"][name][1])
            self.assertTrue(report["passed"], (name, report))

    def test_requested_swaps_are_exact_and_every_other_color_is_unchanged(self):
        before, current = COLORS["_PRE_SWAP_PALETTE"], COLORS["_PRE_LIGHTNESS_PALETTE"]
        expected = dict(before)
        for left, right in COLORS["SOURCE_RESIDENCE_USER_COLOR_SWAPS"]:
            expected[left] = (before[left][0], before[right][1])
            expected[right] = (before[right][0], before[left][1])
        expected["chlorate"] = (before["chlorate"][0], expected["chlorine trioxide"][1])
        self.assertEqual(current, expected)

    def test_uniform_chlorine_hsl_lift_preserves_hue_saturation_and_gaps(self):
        before, current = COLORS["_PRE_LIGHTNESS_PALETTE"], COLORS["_PRE_WATER_ADJUSTMENT_PALETTE"]
        changed = {n for pair in COLORS["SOURCE_RESIDENCE_USER_COLOR_SWAPS"][1:] for n in pair}
        def hls(color):
            return colorsys.rgb_to_hls(*(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)))
        for name in changed:
            h0, l0, s0 = hls(before[name][1])
            h1, l1, s1 = hls(current[name][1])
            self.assertAlmostEqual(l1 - l0, .04, delta=1 / 255)
            self.assertLess(min(abs(h1 - h0), 1 - abs(h1 - h0)), .005)
            self.assertAlmostEqual(s1, s0, delta=.01)
            self.assertGreater(l1, l0)
        for base, acid in COLORS["SOURCE_RESIDENCE_USER_COLOR_SWAPS"][1:]:
            old_gap = hls(before[base][1])[1] - hls(before[acid][1])[1]
            new_gap = hls(current[base][1])[1] - hls(current[acid][1])[1]
            self.assertAlmostEqual(old_gap, new_gap, delta=2 / 255)
            self.assertGreater(new_gap, 0)
        for name in set(current) - changed - {"chlorate"}:
            self.assertEqual(current[name], before[name])
        self.assertEqual(current["chlorate"][1], current["chlorine trioxide"][1])
        with self.assertRaisesRegex(ValueError, "clip"):
            COLORS["brighten_chlorine_series"](before, increment=1)

    def test_water_adjustment_changes_only_shared_water_hydronium_color(self):
        before, current = COLORS["_PRE_WATER_ADJUSTMENT_PALETTE"], COLORS["_PRE_CARBAMATE_ADJUSTMENT_PALETTE"]
        self.assertEqual(set(current), set(before))
        for name in current:
            if name in {"oxidane", "oxidanium"}:
                self.assertEqual(current[name], (before[name][0], "#006C5D"))
            else:
                self.assertEqual(current[name], before[name])

    def test_carbamate_family_matches_requested_hex_without_other_color_changes(self):
        before, current = COLORS["_PRE_CARBAMATE_ADJUSTMENT_PALETTE"], COLORS["SOURCE_RESIDENCE_PALETTE"]
        self.assertEqual(set(current), set(before))
        for name in current:
            if name in {"carbamic acid", "carbamate"}:
                self.assertEqual(current[name], (before[name][0], "#AFA40F"))
            else:
                self.assertEqual(current[name], before[name])
        hue, saturation, _ = hsv(current["carbamic acid"][1])
        self.assertAlmostEqual(hue * 360, 55.875)
        self.assertGreater(saturation, .8)
        self.assertTrue(COLORS["swatch_visibility"](current["carbamic acid"][1])["passed"])

    @unittest.skipUnless(importlib.util.find_spec("colorspacious"), "optional CVD simulator not installed")
    def test_reported_conflicts_pass_normal_and_simulated_vision_targets(self):
        names, distances = COLORS["palette_distances"]()
        for a, b, target in COLORS["SOURCE_RESIDENCE_COLOR_PRIORITIES"]:
            self.assertGreaterEqual(distances["normal"][names.index(a), names.index(b)], target, (a, b))
        for a, b, target in COLORS["SOURCE_RESIDENCE_CVD_PRIORITIES"]:
            for vision in ("deutan", "protan", "tritan"):
                self.assertGreaterEqual(distances[vision][names.index(a), names.index(b)], target, (vision, a, b))
        a, b, target = COLORS["SOURCE_RESIDENCE_WATER_ACID_PRIORITY"]
        self.assertGreaterEqual(distances["normal"][names.index(a), names.index(b)], target)
        for vision in ("deutan", "protan", "tritan"):
            self.assertGreaterEqual(distances[vision][names.index(a), names.index(b)],
                                    COLORS["SOURCE_RESIDENCE_WATER_ACID_CVD_MINIMUM"])

    def test_species_membership_and_family_assignments_are_unchanged(self):
        current, previous = COLORS["SOURCE_RESIDENCE_PALETTE"], COLORS["_PREVIOUS_PALETTE"]
        self.assertEqual(set(current), set(previous))
        self.assertEqual({n: v[0] for n, v in current.items()}, {n: v[0] for n, v in previous.items()})
        self.assertEqual(current["oxidane"][1], current["oxidanium"][1])
        self.assertNotEqual(current["oxidane"][1], current["oxidanyl"][1])

    def test_chemical_constraints_and_shared_swatches(self):
        palette = COLORS["SOURCE_RESIDENCE_PALETTE"]
        for base, acid in [*COLORS["_ACID_PAIRS"], COLORS["_WATER_PAIR"]]:
            if {base, acid} & set(COLORS["SOURCE_RESIDENCE_HIDDEN_SPECIES"]):
                continue
            h0, _, v0 = hsv(palette[base][1])
            h1, _, v1 = hsv(palette[acid][1])
            self.assertLess(min(abs(h0 - h1), 1 - abs(h0 - h1)) * 360, 20)
            if (base, acid) in COLORS["SOURCE_RESIDENCE_USER_COLOR_SWAPS"][1:]:
                self.assertGreater(v0 - v1, .25)
            else:
                self.assertGreater(v1 - v0, .25)
        bases = [n for n in COLORS["_CHLORINE_OXYGEN_BASES"] if n not in COLORS["SOURCE_RESIDENCE_HIDDEN_SPECIES"]]
        oxygen_hues = [hsv(palette[name][1])[0] * 360 for name in bases]
        self.assertEqual(oxygen_hues, sorted(oxygen_hues))
        for i, base in enumerate(bases):
            for other in bases[i + 1:]:
                h0, h1 = hsv(palette[base][1])[0], hsv(palette[other][1])[0]
                self.assertGreater(min(abs(h0 - h1), 1 - abs(h0 - h1)) * 360, 28)
        for group in COLORS["_SHARED_SWATCHES"]:
            present = [name for name in group if name in palette]
            self.assertEqual(len({palette[name][1] for name in present}), 1)


if __name__ == "__main__":
    unittest.main()
