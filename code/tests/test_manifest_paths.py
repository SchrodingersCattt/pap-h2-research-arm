"""Manifest paths must resolve on a machine that is not the one that wrote them.

A figure manifest records a sha256 per output and per input. If it records
``figures\\heating\\...`` then a reader on Linux cannot open the file, and the
manifest fails its own contract check there -- which is how this was found, on a
remote checkout verifying figures written locally.
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from products.common import repo_path  # noqa: E402

WRITERS = (
    "scripts/products/render_protonated_endpoint.py",
)


class TestRepoPath(unittest.TestCase):
    def test_a_repository_file_becomes_a_relative_posix_path(self):
        result = repo_path(ROOT / "scripts" / "products" / "common.py")
        self.assertEqual(result, "scripts/products/common.py")
        self.assertNotIn("\\", result)
        self.assertFalse(Path(result).is_absolute())

    def test_an_outside_file_stays_absolute_and_posix(self):
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / "somewhere" / "x.csv"
            outside.parent.mkdir(parents=True)
            outside.touch()
            result = repo_path(outside)
            self.assertTrue(Path(result).is_absolute())
            self.assertNotIn("\\", result)


class TestWritersUseRepoPath(unittest.TestCase):
    def test_no_writer_puts_a_raw_path_into_a_manifest(self):
        for relative in WRITERS:
            source = (ROOT / relative).read_text(encoding="utf-8")
            tree = ast.parse(source)
            offenders = []
            for node in ast.walk(tree):
                if not isinstance(node, ast.Dict):
                    continue
                for key, value in zip(node.keys, node.values):
                    if not isinstance(key, ast.Constant) or key.value != "path":
                        continue
                    if isinstance(value, ast.Call) and getattr(value.func, "id", "") == "repo_path":
                        continue
                    # str(path) / str(args.x) / str(manifest_path)
                    if isinstance(value, ast.Call) and getattr(value.func, "id", "") == "str":
                        offenders.append(node.lineno)
            with self.subTest(file=relative):
                self.assertEqual(
                    offenders,
                    [],
                    f"{relative} writes str(...) into a manifest 'path' at lines {offenders}; "
                    f"use repo_path(...) so it resolves off-Windows",
                )


class TestCommittedManifestsArePortable(unittest.TestCase):
    """Scoped to the figures this pipeline owns.

    Older figure manifests in this repository carry Windows separators from before
    this helper existed. Re-writing them would change hashes that other documents
    already quote, so the rule is enforced on the figures produced here and the rest
    are left to a deliberate migration.
    """

    OWNED_STEMS = ("si_dft_vs_dp", "protonated_endpoint")

    def test_owned_figure_manifests_use_forward_slashes(self):
        checked = 0
        for stem in self.OWNED_STEMS:
            for manifest_path in (ROOT / "figures").rglob(f"{stem}/figure_manifest.json"):
                checked += 1
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                entries = list(payload.get("inputs", [])) + list(payload.get("outputs", []))
                for entry in entries:
                    value = entry.get("path") if isinstance(entry, dict) else None
                    if not isinstance(value, str):
                        continue
                    with self.subTest(manifest=str(manifest_path.relative_to(ROOT)), path=value):
                        self.assertNotIn("\\", value)
        self.assertEqual(checked, len(self.OWNED_STEMS))


if __name__ == "__main__":
    unittest.main()
