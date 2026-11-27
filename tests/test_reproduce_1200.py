"""Check the independent 1200 K join, censoring, branch census and rate fit."""

import csv
import importlib.util
import math
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("arm_reproduce_1200", ROOT / "scripts" / "reproduce_1200.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class Reproduce1200Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        for source in (ROOT / "task" / "data" / "1200").glob("*.csv"):
            shutil.copyfile(source, self.inputs / source.name)

    def test_recomputed_events_rates_and_censoring(self):
        result = module.reproduce(self.inputs, self.root / "output")
        with (self.root / "output" / "site_events_1200.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 576)
        self.assertEqual(Counter(row["ordering"] for row in rows),
                         {"chemistry_first": 304, "support_first": 22, "unresolved": 250})
        self.assertEqual(Counter(row["branch"] for row in rows),
                         {"N-H": 208, "C-H": 65, "C-N": 8, "other": 31, "censored": 264})
        self.assertEqual(sum(row["ordering"] == "chemistry_first" and row["branch"] in ("C-H", "C-N")
                             for row in rows), 69)
        self.assertEqual(sum(row["support_censored"] == "True" and row["ordering"] == "chemistry_first"
                             for row in rows), 174)
        self.assertEqual(sum(bool(row["lag_ps"]) for row in rows), 138)
        self.assertTrue(all(row["support_onset_ps"] == "" and row["lag_ps"] == ""
                            for row in rows if row["support_censored"] == "True"))
        self.assertTrue(math.isclose(result["n_h_rate_s_inverse"], 2.3348363e9, rel_tol=1e-6))
        self.assertTrue(math.isclose(result["fit_extrapolated_n_h_rate_s_inverse"], 5.132586963e9, rel_tol=1e-8))
        self.assertTrue(math.isclose(result["extrapolated_over_observed"], 2.19826416, rel_tol=1e-6))

    def test_missing_k_site_is_rejected(self):
        path = self.inputs / "k_sites.csv"
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join([lines[0], *lines[2:]]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "incomplete site coverage"):
            module.reproduce(self.inputs, self.root / "output")

    def test_corrupt_neighborhood_is_rejected(self):
        path = self.inputs / "neighborhoods.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields, rows = reader.fieldnames, list(reader)
        rows[0]["anchor_cl_ids"] = ";".join(["999999"] * 12)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader(); writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "invalid fixed A-K neighborhood"):
            module.reproduce(self.inputs, self.root / "output")


if __name__ == "__main__":
    unittest.main()
