"""The manuscript revision compares against verified JPCL snapshots."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "qa"))
from jpcl_revision_baseline_gate import verify


class JpclBaselineTests(unittest.TestCase):
    def test_detects_mutated_or_missing_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            records=[]
            for role in ('main','si','cover'):
                path=root/(role+'.docx'); path.write_bytes(role.encode())
                records.append({'role':role,'path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            manifest=root/'manifest.json'; manifest.write_text(json.dumps({'files':records}))
            verify(manifest,root)
            (root/'main.docx').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                verify(manifest,root)
            (root/'main.docx').unlink()
            with self.assertRaises(FileNotFoundError):
                verify(manifest,root)

    def test_requires_each_role_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); manifest=root/'manifest.json'
            manifest.write_text(json.dumps({'files':[{'role':'main'}]}))
            with self.assertRaisesRegex(ValueError,'exactly once'):
                verify(manifest,root)


if __name__=='__main__':
    unittest.main()
