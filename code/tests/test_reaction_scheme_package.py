import csv,json,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class ReactionSchemePackageTests(unittest.TestCase):
 def test_package_manifest_counts(self):
  p=ROOT/"data/traj2report/reactionabcd_package/reactionabcd_manifest.json"
  d=json.loads(p.read_text())
  self.assertEqual(d["summary"]["reactionabcd_rows"],1209206)
  self.assertEqual(d["summary"]["normalized_reactions"],1086073)
  self.assertEqual(d["summary"]["materials"],["DAP-2","PAP-2","PAP-H2"])
 def test_downstream_products_present(self):
  p=ROOT/"data/traj2report/reactionabcd_package/downstream_product_edges.csv"
  
  with p.open() as f:
   rows=list(csv.DictReader(f))
  products={r["product_family"] for r in rows}
  self.assertIn("COx",products); self.assertIn("H2O/OH",products); self.assertIn("HCl",products)
if __name__=="__main__": unittest.main()