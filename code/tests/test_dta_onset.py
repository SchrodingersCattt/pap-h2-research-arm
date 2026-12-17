import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np


MODULE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/analyze_dta_onset.py"))
estimate = MODULE["estimate_onset"]


class DtaOnsetTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(250.0, 410.0, 0.05)
        self.peak, self.sigma = 370.0, 4.0
        self.y = 0.012 * self.x - 5 + 80 * np.exp(-0.5 * ((self.x - self.peak) / self.sigma) ** 2)

    def test_gaussian_has_known_extrapolated_onset(self):
        row, _ = estimate(self.x, self.y)
        # Gaussian maximum upstroke is at peak-sigma; its baseline intercept is peak-2*sigma.
        self.assertAlmostEqual(row["onset_degC"], self.peak - 2 * self.sigma, delta=0.06)
        self.assertAlmostEqual(row["baseline_slope"], 0.012, places=8)

    def test_vertical_scaling_and_linear_baseline_do_not_change_onset(self):
        reference, _ = estimate(self.x, self.y)
        transformed, _ = estimate(self.x, 3 * self.y + 0.3 * self.x + 15)
        self.assertAlmostEqual(reference["onset_degC"], transformed["onset_degC"], places=7)

    def test_irregular_and_coarse_temperature_spacing(self):
        reference, _ = estimate(self.x, self.y)
        x = np.arange(250.0, 410.0, 0.32)
        x += 0.03 * np.sin(np.arange(len(x)))
        y = 0.012 * x - 5 + 80 * np.exp(-0.5 * ((x - self.peak) / self.sigma) ** 2)
        coarse, _ = estimate(x, y)
        self.assertAlmostEqual(reference["onset_degC"], coarse["onset_degC"], delta=0.12)

    def test_nonmonotone_nonfinite_and_flat_traces_rejected(self):
        for x, y in ((self.x[::-1], self.y[::-1]),
                     (self.x, self.y * np.nan), (self.x, self.x * 0 + 1)):
            with self.assertRaises(ValueError):
                estimate(x, y)

    def test_baseline_must_be_covered(self):
        with self.assertRaises(ValueError):
            estimate(self.x, self.y, baseline=(200, 220))

    def test_csv_outputs_use_lf_line_endings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.csv"
            MODULE["write_csv"](path, [{"sample": "A", "value": 1}])
            self.assertEqual(path.read_bytes(), b"sample,value\nA,1\n")

    def test_all_declared_sensitivity_settings(self):
        for baseline in MODULE["BASELINES"]:
            for width in MODULE["WIDTHS"]:
                with self.subTest(baseline=baseline, width=width):
                    row, _ = estimate(self.x, self.y, baseline, width)
                    self.assertAlmostEqual(row["onset_degC"], 362.0, delta=0.08)


if __name__ == "__main__":
    unittest.main()