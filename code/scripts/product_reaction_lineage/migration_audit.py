"""One-time relocation evidence; verify without opening scientific databases."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

from lineage_paths import DATA_DIR, resolve_historical_data_path

PROJECT = Path(__file__).resolve().parents[2]
OLD = PROJECT / '_tmp/product_reaction_lineage'
DATA = DATA_DIR
CODE = PROJECT / 'scripts/product_reaction_lineage'
EVIDENCE = DATA / 'migration_evidence'
MANIFEST = DATA / 'migration_manifest.json'
RECORDS = ('assembly.audit.json', 'assembly.validation.json',
           'assembly.validation.sha256', 'regression-tests.log')
EDITABLE_DATA = {'PATHS.md', 'STATUS.txt', 'REPORT_H2O_N2_CO2.md'} | {
    'delivery_4products/' + name for name in RECORDS}
MIGRATION_ADDITIONS = {
    'migration_manifest.json', 'migration_validation.json',
    'migration_evidence/pre_migration_scripts.tar.gz',
    'migration_evidence/before_inventory.json.gz',
    'migration_evidence/assembly.audit.json',
    'migration_evidence/assembly.validation.json',
    'migration_evidence/assembly.validation.sha256',
    'migration_evidence/regression-tests.log',
    'migration_evidence/migration-tests.log',
}
RELOCATION_ADDITIONS = {'relocation_manifest.json', 'relocation_validation.json'} | {
    'migration_evidence/pre_data/' + name for name in RECORDS}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=PROJECT)


def index_sha():
    return hashlib.sha256(git('ls-files', '--stage', '-z')).hexdigest()


def inventory(root):
    rows = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in sorted(dirs + files):
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if path.parent == root and path.suffix == '.py':
                continue
            info = path.lstat()
            row = dict(path=relative, kind='symlink' if path.is_symlink() else
                       'directory' if path.is_dir() else 'file')
            if row['kind'] != 'directory':
                row.update(bytes=info.st_size, inode=info.st_ino, device=info.st_dev)
            if row['kind'] == 'symlink':
                row['target'] = os.readlink(path)
            rows.append(row)
    return sorted(rows, key=lambda row: row['path'])


def fingerprint(rows):
    shape = [{k: v for k, v in row.items() if k not in ('inode', 'device')}
             for row in rows]
    return hashlib.sha256(json.dumps(shape, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def relocate():
    """Capture before state, same-filesystem rename, then preserve original bytes."""
    assert OLD.is_dir() and not DATA.exists()
    requested_head = 'c18f8615cdbaf3141ee286cca85bafe5a297f4dd'
    assert not git('diff', requested_head, 'HEAD', '--', '_tmp'), 'lineage baseline changed'
    tracked = git('ls-files', '_tmp/product_reaction_lineage').decode().splitlines()
    scripts = sorted(OLD.glob('*.py'))
    artifacts = [p for p in tracked if not p.endswith('.py')]
    others = git('ls-files', '_tmp/direct_h_transfer_ax_motion_1666').decode().splitlines()
    assert len(tracked) == 139 and len(artifacts) == 107 and len(scripts) == 48
    assert len(others) == 39
    rows = inventory(OLD)
    mappings = [dict(old_path=p, new_path=str((CODE if p.endswith('.py') else DATA)
                    .relative_to(PROJECT) / Path(p).relative_to(OLD.relative_to(PROJECT))),
                    before_sha256=sha(PROJECT / p), bytes=(PROJECT / p).stat().st_size)
                for p in tracked]
    script_records = [dict(name=p.name, before_sha256=sha(p), bytes=p.stat().st_size,
                          previously_tracked=str(p.relative_to(PROJECT)) in tracked)
                      for p in scripts]
    # Hash compact files and all previously tracked artifacts, not the bulk libraries/DBs.
    small = {str(p.relative_to(OLD)): sha(p) for p in OLD.rglob('*')
             if p.is_file() and not p.is_symlink() and p.stat().st_size <= 1024 * 1024
             and not {'paths', 'timeline', '__pycache__'} & set(p.relative_to(OLD).parts)
             and p.suffix != '.py'}
    small.update({str(Path(p).relative_to(OLD.relative_to(PROJECT))): sha(PROJECT / p)
                  for p in artifacts})
    for prefix in ('h2o_hcl_closed_routes', 'co2_n2_closed_routes'):
        for suffix in ('audit.json', 'index.json', 'validation.json', 'findings.md'):
            name = prefix + '.' + suffix
            small[name] = sha(OLD / name)
    manifest = dict(schema='product-lineage-relocation-v1', requested_head=requested_head,
        head_note='HEAD advanced during inspection for an unrelated DTA commit; _tmp tree unchanged from requested HEAD.',
        before_head=git('rev-parse', 'HEAD').decode().strip(), before_index_sha256=index_sha(),
        before_tracked_paths=tracked, tracked_mapping=mappings, scripts=script_records,
        before_tmp_tracked_count=len(git('ls-files', '_tmp').decode().splitlines()),
        untouched_tracked_files=[dict(path=p, sha256=sha(PROJECT / p)) for p in others],
        old_root=str(OLD), analysis_root=str(DATA), code_root=str(CODE),
        noncode_inventory=dict(path='migration_evidence/before_inventory.json.gz',
            entries=len(rows), fingerprint_sha256=fingerprint(rows),
            method='sorted path/kind/bytes/symlink-target JSON; no large-file content hashing'),
        before_small_file_sha256=small,
        small_hash_policy='<=1 MiB excluding paths/timeline/__pycache__, plus all tracked artifacts and 8 delivery source inputs',
        artifact_allowlist=[str(Path(p).relative_to(OLD.relative_to(PROJECT))) for p in artifacts])
    DATA.parent.mkdir(parents=True, exist_ok=True)
    assert OLD.stat().st_dev == DATA.parent.stat().st_dev
    old_inode = OLD.stat().st_ino
    # rename (not shutil.move fallback) must fail rather than copy across filesystems.
    OLD.rename(DATA)
    assert DATA.stat().st_ino == old_inode
    for script in scripts:
        assert not (CODE / script.name).exists()
        (DATA / script.name).rename(CODE / script.name)
    assert inventory(DATA) == rows, 'rename changed non-code inventory'
    EVIDENCE.mkdir()
    archive = EVIDENCE / 'pre_migration_scripts.tar.gz'
    with tarfile.open(archive, 'w:gz') as bundle:
        for script in scripts:
            bundle.add(CODE / script.name, arcname=script.name, recursive=False)
    manifest['original_scripts_archive'] = dict(path=str(archive.relative_to(DATA)), sha256=sha(archive),
        members=[dict(historical_path='_tmp/product_reaction_lineage/' + r['name'],
                      sha256=r['before_sha256'], member=r['name']) for r in script_records])
    manifest['preserved_assembly_records'] = []
    for name in RECORDS:
        source = DATA / 'delivery_4products' / name
        destination = EVIDENCE / name
        shutil.copy2(source, destination)
        assert sha(source) == sha(destination)
        manifest['preserved_assembly_records'].append(dict(
            historical_path='_tmp/product_reaction_lineage/delivery_4products/' + name,
            preserved_path=str(destination.relative_to(DATA)), sha256=sha(source)))
    with gzip.open(EVIDENCE / 'before_inventory.json.gz', 'wt') as stream:
        json.dump(rows, stream, sort_keys=True, separators=(',', ':'))
    manifest['noncode_inventory']['archive_sha256'] = sha(EVIDENCE / 'before_inventory.json.gz')
    save(MANIFEST, manifest)
    print(json.dumps(dict(moved_scripts=len(scripts), tracked=len(tracked), artifacts=len(artifacts),
                         inventory_entries=len(rows), untracked_scripts=sum(not r['previously_tracked'] for r in script_records))))


def expected_versioned_paths(manifest):
    data = {'data/product_reaction_lineage/' + name
            for name in set(manifest['artifact_allowlist']) | MIGRATION_ADDITIONS | RELOCATION_ADDITIONS}
    code = {'scripts/product_reaction_lineage/' + name for name in
            {r['name'] for r in manifest['scripts']} |
            {'lineage_paths.py', 'migration_audit.py', 'test_lineage_paths.py', 'README.md'}}
    return data | code | {'data/.gitignore'}


def check_expected_paths(actual, expected):
    assert actual == expected, {'missing': sorted(expected - actual),
                                'unexpected': sorted(actual - expected)}


def check_current_assembly():
    """Check present code/log/source hashes, without scientific recomputation."""
    from assemble_delivery_4products import source_indices
    directory = DATA / 'delivery_4products'
    assembly = json.loads((directory / 'assembly.audit.json').read_text())
    validation = json.loads((directory / 'assembly.validation.json').read_text())
    assert sha(CODE / 'assemble_delivery_4products.py') == assembly['renderer_sha256'], 'stale renderer'
    assert sha(directory / 'assembly.audit.json') == validation['assembly_audit_sha256']
    assert (directory / 'assembly.validation.sha256').read_text().split()[0] == sha(directory / 'assembly.validation.json')
    for name, expected in validation['helper_sha256'].items():
        assert sha(CODE / name) == expected, f'stale helper: {name}'
    assert sha(directory / 'regression-tests.log') == validation['regression']['sha256']
    assert sha(directory / 'INDEX.md') == validation['index_sha256'] == assembly['index']['sha256']
    for row in assembly['documents']:
        path = directory / row['path']
        assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256']
    assert source_indices()[1] == assembly['source_evidence'] == validation['source_evidence']
    return validation


def verify(final=False):
    manifest = json.loads(MANIFEST.read_text())
    relocation = json.loads((DATA / 'relocation_manifest.json').read_text())
    assert not (PROJECT / 'analysis').exists()
    changed_relocation_hashes = [name for name, value in relocation['before_tracked_sha256'].items()
                                 if sha(DATA / name) != value]
    assert set(changed_relocation_hashes) <= EDITABLE_DATA, changed_relocation_hashes
    for row in relocation['preserved_assembly_records']:
        assert sha(DATA / row['path']) == row['sha256']
    temporary = set(git('ls-files', '_tmp').decode().splitlines())
    assert not temporary, 'Temporary files remain tracked'
    if final:
        assert not git('ls-files', 'analysis').strip(), 'Former analysis paths remain tracked'
    assert not OLD.exists() and not OLD.is_symlink()
    with gzip.open(DATA / manifest['noncode_inventory']['path'], 'rt') as stream:
        before = json.load(stream)
    assert fingerprint(before) == manifest['noncode_inventory']['fingerprint_sha256']
    assert sha(DATA / manifest['noncode_inventory']['path']) == manifest['noncode_inventory']['archive_sha256']
    after = {row['path']: row for row in inventory(DATA)}
    changes = [r['path'] for r in before if after.get(r['path']) != r]
    assert set(changes) <= EDITABLE_DATA, changes
    additions = sorted(set(after) - {r['path'] for r in before})
    assert set(additions) <= MIGRATION_ADDITIONS | RELOCATION_ADDITIONS | {
        'migration_evidence', 'migration_evidence/pre_data'}, additions
    changed_hashes = [name for name, value in manifest['before_small_file_sha256'].items()
                      if sha(DATA / name) != value]
    assert set(changed_hashes) <= EDITABLE_DATA, changed_hashes
    for row in manifest['untouched_tracked_files']:
        assert sha(PROJECT / row['path']) == row['sha256']
    for row in manifest['tracked_mapping']:
        mapped = resolve_historical_data_path(row['new_path'])
        assert (mapped if mapped.is_absolute() else PROJECT / mapped).is_file(), row
    for row in manifest['preserved_assembly_records']:
        assert sha(DATA / row['preserved_path']) == row['sha256']
    archive = manifest['original_scripts_archive']
    assert sha(DATA / archive['path']) == archive['sha256']
    with tarfile.open(DATA / archive['path'], 'r:gz') as bundle:
        assert sorted(bundle.getnames()) == sorted(r['name'] for r in manifest['scripts'])
        for row in manifest['scripts']:
            assert hashlib.sha256(bundle.extractfile(row['name']).read()).hexdigest() == row['before_sha256']
            assert (CODE / row['name']).is_file()
    validation = check_current_assembly()
    assert validation['structural_validation_status'] == 'PASS'
    assert validation['publication_ready_routes'] == 11 and validation['routes'] == 13
    assert validation['publication_status'] == 'NOT_READY'
    scopes = ('data/.gitignore', str(DATA.relative_to(PROJECT)), str(CODE.relative_to(PROJECT)))
    tracked = set(git('ls-files', '--', *scopes).decode().splitlines())
    untracked = set(git('ls-files', '--others', '--exclude-standard', '--', *scopes).decode().splitlines())
    expected = expected_versioned_paths(manifest)
    candidates_expected = expected.copy()
    if not final and not (DATA / 'relocation_validation.json').exists():
        candidates_expected.remove('data/product_reaction_lineage/relocation_validation.json')
    check_expected_paths(tracked | untracked, candidates_expected)
    staged_sizes = {}
    if final:
        check_expected_paths(tracked, expected)
        entries = git('ls-files', '--stage', '-z', '--', *scopes).decode().split('\0')
        objects = {}
        for entry in filter(None, entries):
            info, path = entry.split('\t', 1)
            mode, oid, stage = info.split()
            assert stage == '0' and mode in ('100644', '100755'), entry
            objects[path] = oid
        paths = sorted(expected - {'data/product_reaction_lineage/relocation_validation.json'})
        working = git('hash-object', '--', *paths).decode().splitlines()
        assert all(objects[path] == value for path, value in zip(paths, working)), 'staged files differ from worktree'
        sizes = subprocess.check_output(['git', 'cat-file', '--batch-check=%(objectsize)'],
            cwd=PROJECT, input='\n'.join(objects[path] for path in paths) + '\n', text=True).splitlines()
        staged_sizes = dict(zip(paths, map(int, sizes)))
    # The report rewrites itself; never account for its preceding byte size.
    candidates = sorted(expected - {'data/product_reaction_lineage/relocation_validation.json'})
    allowed = manifest['artifact_allowlist']
    ignored = subprocess.run(['git', 'check-ignore', '--no-index', '--stdin'], cwd=PROJECT,
        input='\n'.join('data/product_reaction_lineage/' + p for p in allowed) + '\n',
        text=True, capture_output=True)
    assert ignored.returncode == 1 and not ignored.stdout, ignored.stdout
    allowed_set = {'data/product_reaction_lineage/' + p for p in allowed}
    assert allowed_set <= set(candidates)
    assert all(not (DATA / p).is_symlink() for p in allowed)
    assert not list(DATA.glob('*.py'))
    assert all(p.suffix in ('.py', '.md') for p in CODE.iterdir()), 'data leaked into code directory'
    report = dict(schema='product-lineage-data-relocation-validation-v1', status='PASS',
        historical_manifest='migration_manifest.json', relocation_manifest='relocation_manifest.json',
        changed_since_analysis=changed_relocation_hashes,
        verification_phase='final' if final else 'pre-stage',
        index_unchanged=index_sha() == manifest['before_index_sha256'],
        tracked_tmp_files=len(temporary), expected_versioned_files=len(expected),
        current_assembly_hashes_verified=True, staged_blob_sizes=staged_sizes,
        candidate_byte_accounting_excludes_self_report=True,
        mapped_tracked_files=139, allowed_original_artifacts=107,
        original_scripts_preserved=48, formerly_untracked_scripts=16, untouched_other_tmp_files=39,
        noncode_entries_preserved=len(before), changed_inventory_entries=changes,
        changed_small_file_hashes=changed_hashes, additions=additions,
        original_inventory_fingerprint=manifest['noncode_inventory']['fingerprint_sha256'],
        preserved_inventory_fingerprint=fingerprint([r for r in before if r['path'] not in EDITABLE_DATA]),
        candidate_files=[dict(path=p, bytes=(PROJECT / p).stat().st_size) for p in candidates],
        candidate_bytes=sum((PROJECT / p).stat().st_size for p in candidates),
        publication_ready_routes=11, routes=13, publication_status='NOT_READY',
        limits=['No scientific/DAG replay rerun; large files verified by names, sizes, inode/device and symlink targets, not content hashes.'])
    save(DATA / 'relocation_validation.json', report)
    print(json.dumps({k:v for k,v in report.items() if k not in
                     ('candidate_files', 'additions', 'staged_blob_sizes')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('relocate', 'verify'))
    parser.add_argument('--final', action='store_true', help='Require zero tracked _tmp files and the exact staged destination set')
    args = parser.parse_args()
    relocate() if args.action == 'relocate' else verify(args.final)