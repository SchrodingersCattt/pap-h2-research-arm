"""Event-ordering (chemistry-before-collapse) definitions and regression values."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from _lib import event_ordering  # noqa: E402
from _lib import kcl6_geometry  # noqa: E402

DATA = ROOT / "data/heating/ft_iter7/reacnet-si01-10fs"
TABLES = DATA / "tables"
GEOMETRY = DATA / "kcl6_geometry"
EXITS = DATA / "audit/persistent_exits_all_windows.csv"


def reference_onsets(complete: np.ndarray, frames: np.ndarray, samples: int) -> np.ndarray:
    """Straightforward run search used to cross-check the vectorized onset."""
    out = np.full(complete.shape[1], np.inf)
    for site in range(complete.shape[1]):
        run = np.convolve((~complete[:, site]).astype(int), np.ones(samples, dtype=int), mode="valid")
        hits = np.flatnonzero(run == samples)
        if len(hits):
            out[site] = frames[hits[0]]
    return out


class SupportLossTests(unittest.TestCase):
    def test_window_needs_both_endpoints(self):
        self.assertEqual(kcl6_geometry.persistence_samples(100, 100), 2)
        self.assertEqual(kcl6_geometry.persistence_samples(500, 100), 6)
        self.assertEqual(kcl6_geometry.persistence_samples(1000, 100), 11)
        with self.assertRaises(ValueError):
            kcl6_geometry.persistence_samples(250, 100)

    def test_six_sample_rule_and_censoring(self):
        frames = np.arange(0, 200, 10)
        complete = np.ones((20, 3), dtype=bool)
        complete[2:7, 0] = False      # five failed samples: not persistent
        complete[10:16, 0] = False    # six failed samples: onset at frame 100
        complete[4:20, 1] = False     # long loss from frame 40
        onsets = kcl6_geometry.persistent_loss_onsets(complete, frames, 6)
        np.testing.assert_array_equal(onsets, [100.0, 40.0, np.inf])

    def test_vectorized_onset_matches_reference(self):
        rng = np.random.default_rng(7)
        complete = rng.random((400, 50)) > 0.35
        frames = np.arange(0, 4000, 10)
        for samples in (2, 6, 11):
            np.testing.assert_array_equal(
                kcl6_geometry.persistent_loss_onsets(complete, frames, samples),
                reference_onsets(complete, frames, samples),
            )

    def test_neighborhood_join_uses_shared_cl_atoms(self):
        tracked = np.array([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12], [1, 13, 14, 15, 16, 17]])
        anchors = np.array([[1, 99], [7, 13]])
        np.testing.assert_array_equal(
            kcl6_geometry.neighborhood_k_rows(anchors, tracked), [[0, 2], [1, 2]]
        )
        with self.assertRaises(ValueError):
            kcl6_geometry.neighborhood_k_rows(np.array([[1, 99], [97, 98]]), tracked[:2])


class OrderingTests(unittest.TestCase):
    def test_median_endpoint_is_censoring_aware(self):
        onsets = np.array([1.0, 2.0, 3.0, 4.0, np.inf, np.inf, np.inf, np.inf, 9.0])
        neighbors = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 8, 8, 8, 4]])
        np.testing.assert_array_equal(
            event_ordering.neighborhood_endpoint(onsets, neighbors), [np.inf, 6.5]
        )
        np.testing.assert_array_equal(
            event_ordering.neighborhood_endpoint(onsets, neighbors, "min"), [1.0, 1.0]
        )

    def test_ties_are_not_chemistry_first(self):
        self.assertAlmostEqual(
            event_ordering.chemistry_first(np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 2.0, np.inf, 1.0])),
            0.5,
        )

    def test_nulls_are_deterministic_and_respect_neighborhoods(self):
        sites = 24
        neighbors = np.array([[(site + offset) % sites for offset in range(4)] for site in range(sites)])
        onsets = np.full(sites, 100.0)
        t_chem = np.full(sites, 50.0)
        draws = [
            event_ordering.random_pairing_nulls(onsets, neighbors, t_chem, np.random.default_rng(3), 5)
            for _ in range(2)
        ]
        for name in event_ordering.NULL_KINDS:
            np.testing.assert_array_equal(draws[0][name], draws[1][name])
            np.testing.assert_array_equal(draws[0][name], 1.0)
        # Own neighbors fail early, all others late: only the non-neighbor null is
        # all chemistry-first, so it can never draw an own-neighborhood K row.
        onsets = np.arange(sites, dtype=float)
        neighbors = np.tile(np.arange(4), (sites, 1))
        result = event_ordering.random_pairing_nulls(
            np.where(np.arange(sites) < 4, 0.0, 100.0), neighbors, t_chem, np.random.default_rng(1), 10
        )
        np.testing.assert_array_equal(result["non_neighbor"], 1.0)
        np.testing.assert_array_equal(result["other_site"], 0.0)
        with self.assertRaises(ValueError):
            event_ordering.random_pairing_nulls(onsets, neighbors, np.full(sites, np.nan), np.random.default_rng(1), 1)


@unittest.skipUnless((TABLES / "si_event_ordering_temperature.csv").is_file(), "SI tables not built")
class RegressionTests(unittest.TestCase):
    """Published values of the 500 fs / 500 fs (six-sample) primary analysis."""

    @classmethod
    def setUpClass(cls):
        cls.temperature = pd.read_csv(TABLES / "si_event_ordering_temperature.csv").set_index(
            ["temperature_K", "material"]
        )
        cls.grid = pd.read_csv(TABLES / "si_event_ordering_window_grid.csv").set_index(
            ["temperature_K", "chemistry_window_fs", "framework_window_fs"]
        )

    def test_1666k_headline_and_materials(self):
        overall = self.temperature.loc[(1666, "all")]
        self.assertEqual(overall["framework_samples"], 6)
        self.assertEqual(overall["trajectories"], 9)
        self.assertAlmostEqual(overall["chemistry_first_pct"], 81.9, places=6)
        self.assertAlmostEqual(overall["chemistry_first_se_pct"], 1.0, places=6)
        for material, value in (("DAP-2", 81.9), ("PAP-2", 79.7), ("PAP-H2", 84.0)):
            self.assertAlmostEqual(self.temperature.loc[(1666, material), "chemistry_first_pct"], value, places=6)

    def test_temperature_series(self):
        for temperature, value in ((1818, 85.1), (2000, 83.7), (2222, 80.9), (2500, 77.7)):
            self.assertAlmostEqual(self.temperature.loc[(temperature, "all"), "chemistry_first_pct"], value, places=6)

    def test_framework_window_grid(self):
        for window, value in ((100, 61.0), (500, 81.9), (1000, 85.0)):
            self.assertAlmostEqual(self.grid.loc[(1666, 500, window), "all_pct"], value, places=6)


@unittest.skipUnless(EXITS.is_file() and (GEOMETRY / "T1666/manifest.json").is_file(),
                     "persistent exits or K-Cl6 ledgers unavailable")
class LedgerRecomputationTests(unittest.TestCase):
    def test_1666k_from_tracked_ledgers(self):
        exits = pd.read_csv(EXITS, usecols=[
            "material", "temperature_K", "seed", "site", "persistence_frames", "exit_frame", "censored",
        ])
        exits = exits[(exits.temperature_K == 1666) & (exits.persistence_frames == 50)]
        fractions = []
        for path in sorted((GEOMETRY / "T1666").glob("*.npz")):
            material, seed = path.stem.rsplit("_", 1)
            material = material.replace("_", "-")
            rows, _ = event_ordering.trajectory_ordering(
                exits[(exits.material == material) & (exits.seed == int(seed))],
                kcl6_geometry.load_ledger(path), {500: 50}, [500], 100.0, 10.0,
            )
            fractions.append(rows[0]["chemistry_first_fraction"])
        self.assertEqual(len(fractions), 9)
        self.assertAlmostEqual(100.0 * np.mean(fractions), 81.88657, places=4)


if __name__ == "__main__":
    unittest.main()
