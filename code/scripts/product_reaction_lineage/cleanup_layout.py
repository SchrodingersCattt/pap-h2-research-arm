"""One-time layout cleanup and read-only preservation check; no chemistry rebuild."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / 'data/product_reaction_lineage'
CODE = PROJECT / 'scripts/product_reaction_lineage'
AUDIT = ROOT / 'audit'
RECORDS = ('assembly.audit.json', 'assembly.validation.json',
           'assembly.validation.sha256', 'regression-tests.log')
HISTORICAL = ('audit_orphan_h_example.py', 'build_h2o_findings.py',
    'finalize_ax_water_paths.py', 'orphan_coproduct_followup.py',
    'render_full_water_paths.py', 'render_readable_chains.py',
    'run_batch.py', 'run_orphan_h_correction.py',
    'scan_co2_n2_source_closures.py', 'select_co2_n2_geometry_example.py',
    'split_ax_docs.py', 'summarize_co2_n2.py', 'migration_audit.py')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=PROJECT).decode()


def destination(name):
    if name.startswith('delivery_4products/'):
        if Path(name).name in (*RECORDS, 'INDEX.md'):
            return 'archive/evidence/cleanup_before/' + Path(name).name
        return name
    return 'archive/evidence/' + name


def prepare():
    assert not AUDIT.exists() and not (ROOT / 'archive').exists(), 'already prepared'
    # Capture every local file, including ignored and untracked evidence, before moving.
    rows = []
    for path in sorted(ROOT.rglob('*')):
        if path.is_symlink():
            target = os.readlink(path)
            assert Path(target).is_absolute(), f'Inspect relative symlink: {path}'
            st = path.lstat()
            name = path.relative_to(ROOT).as_posix()
            rows.append(dict(old=name, new=destination(name), bytes=st.st_size,
                             target=target, inode=st.st_ino, device=st.st_dev))
            continue
        if path.is_file():
            st = path.stat()
            name = path.relative_to(ROOT).as_posix()
            rows.append(dict(old=name, new=destination(name), bytes=st.st_size,
                             sha256=sha(path), inode=st.st_ino, device=st.st_dev))
    original_rules = (PROJECT / 'data/.gitignore').read_text()
    original_code = {p.name: sha(p) for p in CODE.glob('*.py') if p.name != Path(__file__).name}
    children = list(ROOT.iterdir())
    AUDIT.mkdir()
    evidence = ROOT / 'archive/evidence'
    evidence.mkdir(parents=True)
    before = evidence / 'cleanup_before'
    before.mkdir()
    for name in (*RECORDS, 'INDEX.md'):
        shutil.copy2(ROOT / 'delivery_4products' / name, before / name)
    with tarfile.open(before / 'scripts.tar.gz', 'w:gz') as bundle:
        for name in original_code:
            bundle.add(CODE / name, arcname=name, recursive=False)
    for path in children:
        if path.name != 'delivery_4products':
            path.rename(evidence / path.name)
    for name in RECORDS:
        (ROOT / 'delivery_4products' / name).rename(AUDIT / name)
    (CODE / 'archive').mkdir(exist_ok=True)
    for name in HISTORICAL:
        (CODE / name).rename(CODE / 'archive' / name)
    with gzip.open(AUDIT / 'cleanup_inventory.json.gz', 'wt') as stream:
        json.dump(rows, stream, ensure_ascii=False, separators=(',', ':'))
    # Exact old allowlist, mapped to the new physical layout. No raw wildcard allows.
    allowed = set()
    prefix = '!/product_reaction_lineage/'
    for line in original_rules.splitlines():
        if line.startswith(prefix) and not line.endswith('/'):
            name = line[len(prefix):]
            allowed.add(destination(name))
            if name.startswith('delivery_4products/'):
                allowed.add('audit/' + Path(name).name if Path(name).name in RECORDS else name)
    allowed.update(('README.md', 'audit/README.md', 'archive/README.md',
        'audit/cleanup_inventory.json.gz', 'audit/cleanup_manifest.json',
        'audit/cleanup_validation.json', 'archive/evidence/cleanup_before/scripts.tar.gz'))
    rules = ['# Exact lineage-only allowlist; all other data trees are unaffected.',
             '/product_reaction_lineage/**', '!/product_reaction_lineage/**/']
    rules += [prefix + name for name in sorted(allowed)]
    rules += ['# Hard exclusions for local bulk evidence.',
              '/product_reaction_lineage/**/timeline/', '/product_reaction_lineage/**/paths/']
    rules += ['/product_reaction_lineage/**/*' + suffix for suffix in
              ('.sqlite*', '.jsonl*', '.lammpstrj*', '.work.json', '.AX_water_paths.md', '.first_water_spines.md')]
    (PROJECT / 'data/.gitignore').write_text('\n'.join(rules) + '\n')
    manifest = dict(schema='lineage-cleanup-v1', baseline_head=git('rev-parse', 'HEAD').strip(),
        original_files=len(rows), original_bytes=sum(r['bytes'] for r in rows),
        inventory_sha256=sha(AUDIT / 'cleanup_inventory.json.gz'),
        original_code=original_code, archived_scripts=list(HISTORICAL),
        exact_data_allowlist=sorted(allowed),
        note='Old migration validations are immutable historical baselines, not validation of this layout.')
    (AUDIT / 'cleanup_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Preserved {len(rows)} files; archived {len(HISTORICAL)} scripts')


def check_current_assembly():
    from assemble_delivery_4products import source_indices
    delivery = ROOT / 'delivery_4products'
    assembly = json.loads((AUDIT / 'assembly.audit.json').read_text())
    validation = json.loads((AUDIT / 'assembly.validation.json').read_text())
    assert sha(CODE / 'assemble_delivery_4products.py') == assembly['renderer_sha256'], 'stale renderer'
    assert sha(AUDIT / 'assembly.audit.json') == validation['assembly_audit_sha256']
    assert sha(AUDIT / 'assembly.validation.json') == (AUDIT / 'assembly.validation.sha256').read_text().split()[0]
    for name, value in validation['helper_sha256'].items():
        assert sha(CODE / name) == value, name
    assert sha(AUDIT / 'regression-tests.log') == validation['regression']['sha256']
    assert sha(delivery / 'INDEX.md') == validation['index_sha256'] == assembly['index']['sha256']
    for row in assembly['documents']:
        assert sha(delivery / row['path']) == row['sha256']
    assert source_indices()[1] == assembly['source_evidence'] == validation['source_evidence']
    assert validation['structural_validation_status'] == 'PASS'
    assert validation['publication_ready_routes'] == 11 and validation['routes'] == 13
    return validation


def verify():
    manifest = json.loads((AUDIT / 'cleanup_manifest.json').read_text())
    assert sha(AUDIT / 'cleanup_inventory.json.gz') == manifest['inventory_sha256']
    with gzip.open(AUDIT / 'cleanup_inventory.json.gz', 'rt') as stream:
        rows = json.load(stream)
    for row in rows:
        path = ROOT / row['new']
        if 'target' in row:
            assert path.is_symlink() and os.readlink(path) == row['target']
            assert (path.lstat().st_ino, path.lstat().st_dev) == (row['inode'], row['device'])
            continue
        assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256'], row['old']
        if not row['new'].startswith('archive/evidence/cleanup_before/'):
            assert (path.stat().st_ino, path.stat().st_dev) == (row['inode'], row['device']), row['old']
    with tarfile.open(ROOT / 'archive/evidence/cleanup_before/scripts.tar.gz') as bundle:
        for name, digest in manifest['original_code'].items():
            assert hashlib.sha256(bundle.extractfile(name).read()).hexdigest() == digest
            if name in HISTORICAL:
                assert sha(CODE / 'archive' / name) == digest
    assert not git('ls-files', '_tmp', 'analysis').strip()
    assert not (PROJECT / 'analysis').exists()
    allowed = ['data/product_reaction_lineage/' + n for n in manifest['exact_data_allowlist']]
    result = subprocess.run(['git', 'check-ignore', '--no-index', '--stdin'], cwd=PROJECT,
        input='\n'.join(allowed) + '\n', text=True, capture_output=True)
    assert result.returncode == 1, result.stdout
    assert all((PROJECT / n).is_file() for n in allowed
               if n != 'data/product_reaction_lineage/audit/cleanup_validation.json')
    bulk = ['data/product_reaction_lineage/' + r['new'] for r in rows
            if r['new'] not in manifest['exact_data_allowlist']]
    result = subprocess.run(['git', 'check-ignore', '--no-index', '--stdin'], cwd=PROJECT,
        input='\n'.join(bulk) + '\n', text=True, capture_output=True)
    assert set(result.stdout.splitlines()) == set(bulk), 'raw files exposed'
    assert {p.name for p in ROOT.iterdir()} == {'README.md', 'delivery_4products', 'audit', 'archive'}
    validation = check_current_assembly()
    report = dict(schema='lineage-cleanup-validation-v1', status='PASS',
        preserved_files=sum('target' not in r for r in rows),
        preserved_symlinks=sum('target' in r for r in rows),
        preserved_bytes=sum(r['bytes'] for r in rows if 'target' not in r),
        manifest_sha256=sha(AUDIT / 'cleanup_manifest.json'),
        checker_sha256=sha(Path(__file__)),
        method='All original file SHA256 and size; same inode/device for renames; old editable records archived.',
        documents_byte_identical=sum(r['old'].startswith(('delivery_4products/formula/', 'delivery_4products/smiles/')) for r in rows),
        archived_scripts=len(HISTORICAL), raw_ignored_files=len(bulk),
        structural_validation=validation['structural_validation_status'],
        publication_ready_routes=11, publication_not_ready_routes=2,
        regression_tests=validation['regression']['tests'])
    (AUDIT / 'cleanup_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'verify'))
    args = parser.parse_args()
    prepare() if args.action == 'prepare' else verify()