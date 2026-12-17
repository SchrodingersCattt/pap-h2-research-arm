import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class GenerationPathArtifactTests(unittest.TestCase):
    def test_generation_path_manifest(self):
        root = ROOT / "data" / "traj2report" / "generation_paths"
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["members"], 11877)
        self.assertEqual(summary["paths"], 9318)
        self.assertIn("PAP-2:N2", summary["by_material_product"])
        self.assertGreater(summary["by_material_product"]["PAP-2:N2"]["median"], 0)


if __name__ == "__main__":
    unittest.main()