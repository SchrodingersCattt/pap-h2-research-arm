"""Tests for the band-file entry point of scripts/run_dp_neb.py."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_dp_neb  # noqa: E402


class TestTrackedPairs(unittest.TestCase):
    def test_reads_the_three_site_distances(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "site.json"
            path.write_text(
                json.dumps(
                    {
                        "site": {
                            "donor_nitrogen": 156,
                            "transferred_hydrogen": 172,
                            "acceptor_oxygen": 96,
                            "chlorine": 16,
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                run_dp_neb.tracked_pairs(path),
                [(156, 172), (96, 172), (16, 96)],
            )

    def test_missing_site_gives_no_pairs(self):
        self.assertEqual(run_dp_neb.tracked_pairs(None), [])

    def test_partial_site_keeps_only_the_complete_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "site.json"
            path.write_text(
                json.dumps(
                    {"site": {"donor_nitrogen": 1, "transferred_hydrogen": 2}}
                ),
                encoding="utf-8",
            )
            self.assertEqual(run_dp_neb.tracked_pairs(path), [(1, 2)])


class TestLoadCases(unittest.TestCase):
    def test_band_entry_point_makes_one_case_named_after_the_file(self):
        cases = run_dp_neb.band_cases(Path("band/path/slerp-idpp.extxyz"), None, None)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["case_id"], "slerp-idpp")
        self.assertEqual(cases[0]["bond_changes"], [])
        self.assertEqual(cases[0]["tracked_pairs"], [])

    def test_case_id_overrides_the_file_stem(self):
        cases = run_dp_neb.band_cases(Path("x.extxyz"), "protonated-pe", None)
        self.assertEqual(cases[0]["case_id"], "protonated-pe")

    def test_manifest_entry_point_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "paths_manifest.json"
            manifest.write_text(
                json.dumps({"cases": [{"case_id": "c1", "images_path": "images/c1.extxyz"}]}),
                encoding="utf-8",
            )
            args = argparse.Namespace(band=None, manifest=manifest, case_id=None, site=None)
            cases, base = run_dp_neb.load_cases(args)
            self.assertEqual(cases[0]["case_id"], "c1")
            self.assertEqual(base, Path(tmp))

    def test_no_input_is_refused(self):
        args = argparse.Namespace(band=None, manifest=None, case_id=None, site=None)
        with self.assertRaises(SystemExit):
            run_dp_neb.load_cases(args)


class TestRelativeBandResolution(unittest.TestCase):
    def test_a_relative_images_path_is_joined_onto_the_manifest_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "images"
            nested.mkdir()
            (nested / "c1.extxyz").touch()
            manifest = Path(tmp) / "paths_manifest.json"
            manifest.write_text(
                json.dumps({"cases": [{"case_id": "c1", "images_path": "images/c1.extxyz"}]}),
                encoding="utf-8",
            )
            args = argparse.Namespace(band=None, manifest=manifest, case_id=None, site=None)
            cases, base = run_dp_neb.load_cases(args)
            resolved = Path(cases[0]["images_path"])
            if not resolved.is_absolute():
                resolved = base / resolved
            self.assertTrue(resolved.is_file())


class TestManifestPayloadInputs(unittest.TestCase):
    """The manifest must name whichever band inputs were actually used.

    A band-file run has no paths manifest, and a stale reference to one raised
    NameError only after a 600-step optimisation had already finished.
    """

    def test_no_unbound_manifest_path_reference_remains(self):
        source = (ROOT / "scripts" / "run_dp_neb.py").read_text(encoding="utf-8")
        self.assertNotIn('str(manifest_path)', source)
        self.assertNotIn('sha256(manifest_path)', source)

    def test_inputs_block_is_built_from_args(self):
        source = (ROOT / "scripts" / "run_dp_neb.py").read_text(encoding="utf-8")
        for expected in (
            '"band": str(args.band) if args.band else None',
            '"paths_manifest": str(args.manifest) if args.manifest else None',
        ):
            self.assertIn(expected, source)


if __name__ == "__main__":
    unittest.main()
