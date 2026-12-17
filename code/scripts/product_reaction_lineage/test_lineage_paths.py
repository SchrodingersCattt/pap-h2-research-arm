"""Migration-only checks; no trajectory reads, DB opens, or scientific reruns."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import lineage_paths as paths


class LineageMigrationTests(unittest.TestCase):
    def manifest(self):
        return json.loads((paths.ANALYSIS_DIR / 'migration_manifest.json').read_text())

    def test_aliases_and_current_metadata(self):
        suffix = 'full_dag_DAP-2_26083101.sqlite'
        for root in paths.HISTORICAL_ROOTS:
            self.assertEqual(paths.resolve_historical_data_path(root / suffix), paths.ANALYSIS_DIR / suffix)
            self.assertEqual(paths.resolve_historical_data_path(root / 'addendum/example.json'),
                             paths.ANALYSIS_DIR / 'addendum/example.json')
            self.assertEqual(paths.resolve_historical_data_path(root / 'delivery_4products/assembly.audit.json'),
                             paths.AUDIT_DIR / 'assembly.audit.json')
            self.assertEqual(paths.resolve_historical_data_path(root / 'delivery_4products/INDEX.md'),
                             paths.DELIVERY_DIR / 'INDEX.md')
            self.assertEqual(paths.resolve_historical_data_path(root / 'archive/evidence/example.json'),
                             paths.DATA_DIR / 'example.json')
        for name in ('co2_n2_census.audit.json', 'hcl_census/census.audit.json'):
            audit = json.loads((paths.ANALYSIS_DIR / name).read_text())
            for record in audit['provenance']:
                mapped = paths.resolve_historical_data_path(record['database'])
                self.assertTrue(mapped.is_relative_to(paths.ANALYSIS_DIR))
                self.assertTrue(mapped.is_file())  # stat only, never open a DB

    def test_escapes_rejected_and_unrelated_paths_unchanged(self):
        for root in paths.HISTORICAL_ROOTS:
            for suffix in ('../outside.sqlite', 'nested/../../outside.sqlite'):
                with self.assertRaises(ValueError):
                    paths.resolve_historical_data_path(root / suffix)
        for value in ('/aisi-nas/researcher/personal/pap-h2/runtime/trajectory.lammpstrj',
                      '/aisi-vepfs/researcher/personal/pap-h2/_tmp/product_reaction_lineage_other/db.sqlite',
                      'full_dag_DAP-2_26083101.sqlite'):
            self.assertEqual(paths.resolve_historical_data_path(value), Path(value))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'data'
            data.mkdir()
            (data / 'outside').symlink_to(root, target_is_directory=True)
            with patch.object(paths, 'ANALYSIS_DIR', data):
                with self.assertRaises(ValueError):
                    paths.resolve_historical_data_path(paths.HISTORICAL_ROOTS[0] / 'outside/file')

    def test_all_scripts_parse_and_data_roots_are_separate(self):
        manifest = self.manifest()
        self.assertEqual(len(manifest['scripts']), 48)
        self.assertEqual(sum(not r['previously_tracked'] for r in manifest['scripts']), 16)
        self.assertEqual(paths.PROJECT_ROOT, paths.CODE_DIR.parents[1])
        self.assertEqual(paths.ANALYSIS_DIR, paths.PROJECT_ROOT / 'data/product_reaction_lineage/archive/evidence')
        self.assertEqual(paths.DATA_DIR, paths.ANALYSIS_DIR)
        self.assertFalse((paths.PROJECT_ROOT / 'analysis').exists())
        self.assertNotEqual(paths.CODE_DIR, paths.ANALYSIS_DIR)
        self.assertFalse(list(paths.ANALYSIS_DIR.glob('*.py')))
        roots = []
        for script in paths.CODE_DIR.rglob('*.py'):
            tree = ast.parse(script.read_text(), filename=str(script))
            for node in tree.body:
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id == 'ANALYSIS_DIR':
                    roots.extend((script.name, t.id) for t in node.targets if isinstance(t, ast.Name))
        self.assertEqual(len(roots), 21)
        self.assertTrue(all(name in ('HERE', 'OUT', 'ROOT') for _, name in roots))

    def test_historical_source_proof_uses_original_bytes(self):
        row = next(r for r in self.manifest()['scripts'] if r['name'] == 'co2_n2_close_core.py')
        current = hashlib.sha256((paths.CODE_DIR / row['name']).read_bytes()).hexdigest()
        self.assertNotEqual(current, row['before_sha256'])
        self.assertTrue(paths.protected_input_matches(row['name'], current))
        self.assertTrue(paths.protected_input_matches(row['name'], row['before_sha256']))
        self.assertFalse(paths.protected_input_matches(row['name'], '0' * 64))
        audit = json.loads((paths.ANALYSIS_DIR / 'h2o_hcl_closed_routes.audit.json').read_text())
        self.assertFalse(any(name.endswith('.py') for name in audit['protected_input_hashes']))
        self.assertTrue(all(paths.protected_input_matches(name, value)
                            for name, value in audit['protected_input_hashes'].items()))

    def test_old_assembly_hash_is_still_resolvable(self):
        manifest = self.manifest()
        for row in manifest['preserved_assembly_records']:
            digest = hashlib.sha256((paths.ANALYSIS_DIR / row['preserved_path']).read_bytes()).hexdigest()
            self.assertEqual(digest, row['sha256'])
        correction = json.loads((paths.ANALYSIS_DIR / 'orphan_h_correction.audit.json').read_text())
        archived = next(r for r in manifest['preserved_assembly_records']
                        if r['historical_path'].endswith('/assembly.validation.json'))
        self.assertEqual(correction['hashes']['delivery_4products/assembly.validation.json'], archived['sha256'])

    def test_exact_allowlist_and_hard_exclusions(self):
        manifest = json.loads((paths.AUDIT_DIR / 'cleanup_manifest.json').read_text())
        allowed = {'data/product_reaction_lineage/' + name for name in manifest['exact_data_allowlist']}
        rules = (paths.PROJECT_ROOT / 'data/.gitignore').read_text().splitlines()
        exact = {'data' + line[1:] for line in rules if line.startswith('!/product_reaction_lineage/')
                 and not line.endswith('/')}
        self.assertEqual(exact, allowed)
        self.assertIn('data/product_reaction_lineage/archive/evidence/donor_acceptor_validation.json', allowed)
        allowed |= {str(p.relative_to(paths.PROJECT_ROOT)) for p in paths.CODE_DIR.rglob('*.py')}
        result = subprocess.run(['git', 'check-ignore', '--no-index', '--stdin'], cwd=paths.PROJECT_ROOT,
            input='\n'.join(sorted(allowed)) + '\n', text=True, capture_output=True)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        denied = ['timeline/new.json', 'paths/new.md', 'new.sqlite-wal', 'new.jsonl.gz',
                  'new.lammpstrj.gz', 'new.work.json', 'new.AX_water_paths.md',
                  'new.first_water_spines.md', 'new.json', 'nested/new.csv', 'nested/new.md',
                  'archive/evidence/new.json', 'archive/evidence/new.sqlite',
                  'archive/evidence/timeline/new.md', 'audit/new.json']
        result = subprocess.run(['git', 'check-ignore', '--no-index', '--stdin'], cwd=paths.PROJECT_ROOT,
            input='\n'.join('data/product_reaction_lineage/' + p for p in denied) + '\n',
            text=True, capture_output=True)
        self.assertEqual(len(result.stdout.splitlines()), len(denied))
        result = subprocess.run(['git', 'check-ignore', '--no-index', 'data/unrelated/new.json'],
                    cwd=paths.PROJECT_ROOT, capture_output=True)
        self.assertEqual(result.returncode, 1)

    def test_current_report_code_links(self):
        report = paths.PRODUCT_DIR / 'README.md'
        links = re.findall(r'\]\(([^)]+)\)', report.read_text())
        self.assertEqual(links, ['../traj2report/README.md'])
        self.assertTrue(all((report.parent / link).is_file() for link in links))
        self.assertFalse((paths.DELIVERY_DIR / 'INDEX.md').exists())

    def test_actual_import_from_unrelated_working_directory(self):
        env = dict(os.environ, PYTHONPATH=str(paths.CODE_DIR), PYTHONDONTWRITEBYTECODE='1')
        command = [sys.executable, '-c',
                   'import json,lineage_paths as p; print(json.dumps([str(p.CODE_DIR),str(p.ANALYSIS_DIR)]))']
        with tempfile.TemporaryDirectory() as temporary:
            for cwd in (paths.PROJECT_ROOT, temporary):
                actual = json.loads(subprocess.check_output(command, cwd=cwd, env=env, text=True))
                self.assertEqual(actual, [str(paths.CODE_DIR), str(paths.ANALYSIS_DIR)])

    def test_exact_candidates_reject_extra_files(self):
        from archive.migration_audit import check_expected_paths, expected_versioned_paths
        expected = expected_versioned_paths(self.manifest())
        check_expected_paths(expected, expected)
        self.assertEqual(len(expected), 175)
        for extra in ('data/product_reaction_lineage/migration_evidence/unexpected.sqlite',
                  'data/product_reaction_lineage/large.csv'):
            with self.assertRaises(AssertionError):
                check_expected_paths(expected | {extra}, expected)
        with self.assertRaises(AssertionError):
            check_expected_paths(expected - {'data/.gitignore'}, expected)

    def test_stale_assembly_renderer_is_rejected(self):
        import cleanup_layout
        original = cleanup_layout.sha

        def changed(path):
            return '0' * 64 if path == paths.CODE_DIR / 'assemble_delivery_4products.py' else original(path)

        with patch.object(cleanup_layout, 'sha', side_effect=changed):
            with self.assertRaisesRegex(AssertionError, 'stale renderer'):
                cleanup_layout.check_current_assembly()


if __name__ == '__main__':
    unittest.main()