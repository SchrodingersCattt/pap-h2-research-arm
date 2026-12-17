"""Persistent first-exit channel rates (Fig. 4), SI window table and H destinations."""

from __future__ import annotations

import colorsys
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "heating" / "ft_iter7" / "reacnet-si01-10fs"
sys.path.insert(0, str(ROOT / "scripts"))
from _lib import channel_rates as cr  # noqa: E402

# 500 fs persistent first-exit fits, ln(mean seed k) vs 1000/T over five
# temperatures and three seeds: (Ea, SE) in kJ/mol and ln A with A in s^-1.
# The values reproduce an independent review computation to 1e-12 kJ/mol.
EXPECTED_500FS = {
    ("DAP-2", "PX-NH"): (79.307, 0.943, 29.744),
    ("DAP-2", "PX-CH"): (113.607, 2.656, 31.734),
    ("DAP-2", "PX-CN"): (144.287, 2.491, 32.823),
    ("DAP-2", "PX-TOTAL"): (118.121, 3.822, 33.284),
    ("PAP-2", "PX-NH"): (80.047, 2.269, 30.700),
    ("PAP-2", "PX-CH"): (102.095, 8.452, 31.177),
    ("PAP-2", "PX-CN"): (142.669, 8.146, 32.654),
    ("PAP-2", "PX-TOTAL"): (100.759, 2.273, 32.694),
    ("PAP-H2", "PX-NH"): (80.606, 5.023, 30.438),
    ("PAP-H2", "PX-CH"): (113.097, 4.514, 31.966),
    ("PAP-H2", "PX-C2a"): (108.816, 0.401, 30.732),
    ("PAP-H2", "PX-C3a"): (118.073, 10.770, 31.304),
    ("PAP-H2", "PX-C3b"): (110.513, 7.553, 30.368),
    ("PAP-H2", "PX-CN"): (132.218, 5.356, 32.396),
    ("PAP-H2", "PX-CN2"): (126.772, 16.547, 31.386),
    ("PAP-H2", "PX-CN3"): (136.264, 6.711, 31.907),
    ("PAP-H2", "PX-TOTAL"): (111.326, 2.623, 33.313),
}

SETTINGS = {
    "frame_count": 100, "frame_fs": 10.0, "survival_lower_fraction": 0.15,
    "survival_upper_fraction": 0.90, "survival_minimum_points": 5,
}


def rate(rows, method, window, channel_id):
    (row,) = [r for r in rows if r["method"] == method and r["window_frames"] == window
              and r["channel_id"] == channel_id]
    return row["rate_s^-1"]


class ChannelRateUnitTests(unittest.TestCase):
    def test_species_at_uses_last_change_at_or_before_frame(self):
        changes = [(0, "A"), (5, "B"), (9, "C")]
        self.assertEqual([cr.species_at(changes, f) for f in (0, 4, 5, 8, 9, 500)],
                         ["A", "A", "B", "B", "C", "C"])

    def test_h_destination_categories(self):
        own = {"[H][C]([H])[N]"}
        cases = {
            "[H][O][Cl]([O])([O])[O]": "HClO4 (intact ClO4)",
            "[H][O][Cl]([O])[O]": "ClOx",
            "[H][Cl]": "ClOx",
            "[H][O][H]": "water/OH",
            "[H][O]": "water/OH",
            "[H]": "H/H2",
            "[H][H]": "H/H2",
            "[H][C]([H])[H]": "other organic",
            "[H][C]([H])[N]": "own site",
            "[K][H]": "other",
        }
        for smiles, expected in cases.items():
            self.assertEqual(cr.h_destination(smiles, own), expected, smiles)

    def assertRate(self, actual, expected):
        self.assertTrue(math.isclose(actual, expected, rel_tol=1e-12), (actual, expected))

    def test_window_rates_follow_first_exit_and_lifetime_filter(self):
        result = {
            "material": "X", "temperature_K": 1000, "seed": 1,
            "sites": [("P", [(10, 3, "n_h"), (20, 60, "c_n_bridge")]), ("P", [])],
        }
        rows = cr.seed_rates(result, [1, 5], SETTINGS)
        s = 10.0e-15
        # 1-frame window: the 30 fs N-H flicker is the first exit.
        self.assertRate(rate(rows, "persistent_first_exit", 1, "PX-NH"), 1 / (110 * s))
        self.assertEqual(rate(rows, "persistent_first_exit", 1, "PX-CN"), 0.0)
        self.assertRate(
            rate(rows, "graph_count_lifetime_filter", 1, "PX-NH"), 1 / ((200 - 63) * s)
        )
        self.assertRate(
            rate(rows, "graph_count_lifetime_filter", 1, "PX-CN"), 1 / ((200 - 63) * s)
        )
        # 50 fs window: the flicker is discarded and C-N opening is the exit.
        self.assertEqual(rate(rows, "persistent_first_exit", 5, "PX-NH"), 0.0)
        self.assertRate(rate(rows, "persistent_first_exit", 5, "PX-CN"), 1 / (120 * s))
        self.assertRate(rate(rows, "persistent_first_exit", 5, "PX-TOTAL"), 1 / (120 * s))
        self.assertEqual(rate(rows, "graph_count_lifetime_filter", 5, "PX-NH"), 0.0)
        # Two sites cannot support a survival-window fit.
        self.assertTrue(math.isnan(rate(rows, "first_order_decay", 5, "PX-TOTAL")))

    def test_first_order_decay_recovers_exponential_rate(self):
        k_ps = 0.02
        sites = 4000
        frames = np.arange(1000)
        survivors = np.round(sites * np.exp(-k_ps * frames * 0.01)).astype(int)
        exits = np.repeat(frames[1:], -np.diff(survivors))
        fitted = cr.survival_decay_rate(exits, sites, 1000, 10.0, 0.15, 0.90, 5)
        self.assertAlmostEqual(fitted / 1e12, k_ps, delta=2e-4)

    def test_arrhenius_fit_recovers_barrier_and_drops_absent_channels(self):
        rows = []
        for temperature in (1000, 1250, 1500, 2000):
            k = 1e13 * math.exp(-100.0 / (cr.R_KJ * temperature / 1000.0))
            for seed in (1, 2):
                for channel_id, value, events in (("PX-NH", k, 7), ("PX-C2a", 0.0, 0)):
                    rows.append({
                        "method": "persistent_first_exit", "window_frames": 50,
                        "window_fs": 500.0, "material": "X", "channel_id": channel_id,
                        "temperature_K": temperature, "seed": seed, "events": events,
                        "rate_s^-1": value,
                    })
        fits = cr.arrhenius_fits(pd.DataFrame(rows), 3)
        self.assertEqual(fits["channel_id"].tolist(), ["PX-NH"])
        fit = fits.iloc[0]
        self.assertAlmostEqual(fit["ea_kJ_mol"], 100.0, places=6)
        self.assertAlmostEqual(fit["ln_A"], math.log(1e13), places=6)
        self.assertEqual((fit["temperatures"], fit["seeds_per_temperature"]), (4, 2))

    def test_settings_require_primary_window_in_sensitivity_windows(self):
        variant = {"persistent": {"persistence_frames": 50}, "channel_rates": {
            "windows_frames": [1, 10, 100], "primary_window_frames": 50}}
        with self.assertRaises(ValueError):
            cr.channel_rate_settings(variant)


class PersistentFigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import plot_heating
        cls.plot = plot_heating

    def test_fig4_layout_uses_persistent_channels_and_green_c_h(self):
        module = self.plot
        rows = [
            {"material": material, "channel_id": channel_id, "reaction_occurrence_total": 1,
             "fit_ea_kJ_mol": 100.0, "fit_ea_se_kJ_mol": 1.0, "fit_intercept": 30.0,
             "fit_ln_A_se": 0.1, "rate_unit": "s^-1"}
            for _, entries in module.PERSISTENT_MAIN_BAR_GROUPS
            for material, channel_id in entries
        ]
        specs = module.asite_main_bar_specs(
            pd.DataFrame(rows), module.PERSISTENT_MAIN_BAR_GROUPS,
            module.PERSISTENT_CHANNEL_COLOR_IDS,
        )
        self.assertEqual([spec["family_index"] for spec in specs], [0] * 3 + [1] * 5 + [2] * 4)
        c_h = [spec["color"] for spec in specs if spec["family_index"] == 1]
        self.assertEqual(len(set(c_h)), 4)  # DAP-2/PAP-2 share the equivalent C-H color
        for color in c_h:
            red, green, blue = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
            hue = colorsys.rgb_to_hsv(red, green, blue)[0] * 360
            self.assertTrue(70 <= hue <= 170, f"C-H color {color} is not green (hue {hue:.0f})")


@unittest.skipUnless(
    (DATA / "tables" / "persistent_channel_arrhenius.csv").is_file(),
    "channel_rates outputs not generated",
)
class ChannelRateRegressionTests(unittest.TestCase):
    def test_500fs_first_exit_arrhenius_matches_review_values(self):
        table = pd.read_csv(DATA / "tables" / "persistent_channel_arrhenius.csv")
        self.assertTrue((table["window_fs"] == 500).all())
        self.assertTrue((table["method"] == "persistent_first_exit").all())
        indexed = table.set_index(["material", "channel_id"])
        for key, (ea, ea_se, ln_a) in EXPECTED_500FS.items():
            row = indexed.loc[key]
            self.assertAlmostEqual(row["ea_kJ_mol"], ea, delta=2e-3, msg=str(key))
            self.assertAlmostEqual(row["ea_se_kJ_mol"], ea_se, delta=2e-3, msg=str(key))
            self.assertAlmostEqual(row["ln_A"], ln_a, delta=2e-3, msg=str(key))
            self.assertEqual((row["temperatures"], row["seeds_per_temperature"]), (5, 3))

    def test_sensitivity_table_contains_primary_window_and_plot_table_is_consistent(self):
        sensitivity = pd.read_csv(DATA / "tables" / "si_ea_window_sensitivity.csv")
        self.assertEqual(set(sensitivity["method"]), set(cr.METHODS))
        primary = sensitivity[(sensitivity["method"] == "persistent_first_exit")
                              & (sensitivity["window_frames"] == 50)]
        plot = pd.read_csv(DATA / "plots" / "persistent_channel_arrhenius.csv")
        merged = plot.drop_duplicates(["material", "channel_id"]).merge(
            primary, on=["material", "channel_id"]
        )
        self.assertEqual(len(merged), len(primary))
        np.testing.assert_allclose(merged["fit_ea_kJ_mol"], merged["ea_kJ_mol"])
        decay = sensitivity[(sensitivity["method"] == "first_order_decay")
                            & (sensitivity["window_frames"] == 50)].set_index("material")
        # The persistent item's total survival fit uses the same estimator.
        survival = pd.read_csv(DATA / "plots" / "arrhenius.csv").drop_duplicates("material")
        for row in survival.itertuples(index=False):
            self.assertAlmostEqual(
                decay.loc[row.material, "ea_kJ_mol"], -row.fit_slope * cr.R_KJ, delta=0.5
            )

    def test_h_destination_fractions_sum_to_one(self):
        table = pd.read_csv(DATA / "tables" / "h_destination.csv")
        sums = table.groupby(
            ["material", "channel_id", "temperature_K", "time_after_exit_fs"]
        )["fraction"].sum()
        np.testing.assert_allclose(sums.to_numpy(), 1.0)


if __name__ == "__main__":
    unittest.main()
