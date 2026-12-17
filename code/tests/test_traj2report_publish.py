"""Small synthetic, byte-exact publication fixtures; no production data touched."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts._lib.traj2report import publish as pub


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob('*') if p.is_file()}


@pytest.fixture
def delivery(tmp_path):
    root, source = tmp_path / 'delivery', tmp_path / 'source'
    dest = source / 'report'
    root.mkdir()
    dest.mkdir(parents=True)
    (dest / 'README.md').write_bytes(b'old publication status\n')
    for name in ('inputs.json', 'chemical/approval.json', 'runtime/input.json', 'audit.json', 'README.md'):
        path = source / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b'original source/status\n')
    names = [*pub.MAIN, 'README.md', 'paths/DAP-2_H2O-000001.md', 'evidence/DAP-2_1.sqlite',
             *(f'catalog/{m}-reactions.jsonl' for m in pub.MATERIALS)]
    files = {}
    for name in names:
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(name.encode() + b'\x00\xff\r\n')
        files[name] = pub.fingerprint(path)
    report = dict(schema='species-reaction-report-v1', status='COMPLETE_OBSERVED_REACTION_REPORT',
                  files=files, main_documents=pub.MAIN, total_bytes=sum(f['bytes'] for f in files.values()),
                  runs=[{'run': 'DAP-2_1'}], selected_runs=['DAP-2_1'], inputs_unchanged=True,
                  input_files_sha256={str(source / 'chemical/approval.json'): 'preserved'})
    qa = dict(schema='species-reaction-report-semantic-qa-v1', status='PASS', passed=True,
              delivery_root=str(root), source_root=str(source), hashes_before=True, hashes_after=True,
              runs=[{'run': 'DAP-2_1'}])
    save(root, report, qa)
    return root, dest, report, qa


def save(root, report, qa):
    (root / 'report.json').write_text(json.dumps(report))
    qa['report_sha256'] = pub.fingerprint(root / 'report.json')['sha256']
    (root / 'semantic-validation.json').write_text(json.dumps(qa))


def blocked(item):
    root, dest, _, _ = item
    before = snapshot(dest)
    with patch.object(pub.shutil, 'copyfile', side_effect=AssertionError('write before validation')), \
         patch.object(Path, 'mkdir', side_effect=AssertionError('mkdir before validation')):
        with pytest.raises((ValueError, OSError)):
            pub.publish(delivery_root=root, destination_root=dest)
    assert snapshot(dest) == before


def test_pass_copies_exact_bytes_and_replaces_readme_last(delivery):
    root, dest, report, _ = delivery
    original, before = snapshot(root), snapshot(dest)
    replace = pub.os.replace
    def last(src, target):
        assert Path(target) == dest / 'README.md'
        assert (dest / 'README.md').read_bytes() == before['README.md']
        assert all((dest / p).exists() for p in pub.OUTPUTS)
        assert all((dest / p).read_bytes() == b for p, b in original.items() if p != 'README.md')
        replace(src, target)
    with patch.object(pub.os, 'replace', side_effect=last):
        receipt = pub.publish(delivery_root=root, destination_root=dest)
    assert snapshot(root) == original
    assert all((dest / p).read_bytes() == b for p, b in before.items() if p != 'README.md')
    assert all((dest / p).read_bytes() == b for p, b in original.items())
    assert receipt['artifact_bytes'] == report['total_bytes']
    assert receipt['source_bytes'] == sum(map(len, original.values()))
    assert receipt['published_files'] == len(original) and receipt['main_documents'] == 24
    assert json.loads((dest / 'publication.json').read_text()) == receipt
    assert (dest / 'evidence/DAP-2_1.sqlite').stat().st_ino != (root / 'evidence/DAP-2_1.sqlite').stat().st_ino


def test_fresh_nested_destination_preserves_source_and_stage(delivery):
    root, _, report, qa = delivery
    source = Path(qa['source_root'])
    dest = source / 'fresh' / 'report'
    before, original = snapshot(source), snapshot(root)
    pub.publish(delivery_root=root, destination_root=dest)
    assert snapshot(root) == original
    assert all((source / p).read_bytes() == b for p, b in before.items())
    for relative in (*report['files'], 'report.json', 'semantic-validation.json'):
        assert (dest / relative).read_bytes() == original[relative]
        assert (dest / relative).stat().st_ino != (root / relative).stat().st_ino


@pytest.mark.parametrize('relative', ['chemical', 'chemical/new/report', 'runtime', 'runtime/new/report',
                                      'inputs.json', 'chemical/approval.json', ''])
def test_destination_overlapping_protected_source_blocks(delivery, relative):
    root, _, report, qa = delivery
    source = Path(qa['source_root'])
    before = snapshot(source)
    blocked((root, source / relative, report, qa))
    assert snapshot(source) == before


@pytest.mark.parametrize('relative', ['new/report', 'new/report/private.json', 'new'])
def test_actual_input_overlap_blocks_nested_destination(delivery, relative):
    root, _, report, qa = delivery
    source = Path(qa['source_root'])
    report['input_files_sha256'][str(source / relative)] = 'protected'
    save(root, report, qa)
    blocked((root, source / 'new/report', report, qa))


@pytest.mark.parametrize('key,value', [('passed', False), ('passed', 1), ('status', 'FAIL'),
    ('hashes_before', False), ('hashes_after', False), ('schema', 'old'),
    ('report_sha256', 'tamper'), ('delivery_root', '/wrong'), ('runs', [])])
def test_qa_tamper_blocks_before_writes(delivery, key, value):
    root, _, _, qa = delivery
    qa[key] = value
    (root / 'semantic-validation.json').write_text(json.dumps(qa))
    blocked(delivery)


@pytest.mark.parametrize('change', ['hash', 'bytes', 'missing', 'main', 'catalog', 'paths', 'evidence',
                                  'schema', 'status', 'digest', 'total', 'protected'])
def test_report_or_artifact_tamper_blocks(delivery, change):
    root, dest, report, qa = delivery
    if change in ('hash', 'bytes', 'missing'):
        path = root / pub.MAIN[0]
        path.unlink() if change == 'missing' else path.write_bytes(b'x' * (path.stat().st_size + (change == 'bytes')))
    elif change in ('catalog', 'paths', 'evidence'):
        del report['files'][next(p for p in report['files'] if p.startswith(change + '/'))]
    elif change == 'main':
        del report['files'][pub.MAIN[0]]
    elif change == 'total':
        report['total_bytes'] += 1
    elif change == 'protected':
        report['input_files_sha256'][str(dest / 'formula/input.json')] = 'protected'
    else:
        report['schema' if change == 'digest' else change] = 'wrong'
    if change == 'digest':
        (root / 'report.json').write_bytes((root / 'report.json').read_bytes() + b' ')
    else:
        save(root, report, qa)
    blocked(delivery)


@pytest.mark.parametrize('name', ['inputs.json', 'chemical/approval.json', 'runtime/input.json',
    '../escape.md', '/absolute.md', 'formula/../../inputs.json', 'formula_extra/file.md'])
def test_forbidden_paths(delivery, name):
    root, _, report, qa = delivery
    report['files'][name] = dict(bytes=0, sha256=hashlib.sha256(b'').hexdigest())
    save(root, report, qa)
    blocked(delivery)


@pytest.mark.parametrize('name', pub.OUTPUTS)
def test_existing_output_collision(delivery, name):
    (delivery[1] / name).mkdir()
    blocked(delivery)


@pytest.mark.parametrize('where', ['artifact', 'parent', 'qa', 'readme', 'destination'])
def test_symlink_escape(delivery, where, tmp_path):
    root, dest, _, _ = delivery
    external = tmp_path / 'external'
    external.write_bytes(b'untouched')
    target = {'artifact': root / pub.MAIN[0], 'parent': root / 'formula',
              'qa': root / 'semantic-validation.json', 'readme': dest / 'README.md',
              'destination': dest / 'evidence'}[where]
    if target.is_dir():
        target.rename(tmp_path / 'saved-formula')
        target.symlink_to(tmp_path / 'saved-formula', target_is_directory=True)
    else:
        target.unlink(missing_ok=True)
        target.symlink_to(external)
    blocked(delivery)
    assert external.read_bytes() == b'untouched'


@pytest.mark.parametrize('point', ['copyfile', 'replace', 'corrupt'])
def test_failure_preserves_old_readme(delivery, point):
    root, dest, _, _ = delivery
    before, original = snapshot(dest), snapshot(root)
    effect = (lambda src, dst: Path(dst).write_bytes(b'bad copy')) if point == 'corrupt' else OSError('disk failure')
    owner, method = (pub.os, 'replace') if point == 'replace' else (pub.shutil, 'copyfile')
    with patch.object(owner, method, side_effect=effect):
        with pytest.raises((OSError, ValueError), match='disk failure|copied artifact mismatch'):
            pub.publish(delivery_root=root, destination_root=dest)
    assert all((dest / p).read_bytes() == b for p, b in before.items())
    assert snapshot(root) == original and not list(dest.glob('.publish-*'))