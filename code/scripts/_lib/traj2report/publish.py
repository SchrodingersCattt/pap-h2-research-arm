"""Publish an independently accepted delivery; never generate or rewrite chemistry.

All artifacts are independent byte copies (including SQLite), never hardlinks.
No concurrent writers/publishers are supported. README is the final ready marker;
a failed installation may leave new outputs, but never removes existing work.
Receipt counts include report/QA copies, exclude the receipt itself, and bind the
per-file hashes in the unchanged report. Source provenance paths stay unchanged.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

MATERIALS = ('DAP-2', 'PAP-2', 'PAP-H2')
PRODUCTS = ('H2O', 'CO2', 'N2', 'HCl')
MAIN = [f'{v}/{m}_{p}.md' for v in ('formula', 'smiles') for m in MATERIALS for p in PRODUCTS]
M, P = '(?:DAP-2|PAP-2|PAP-H2)', '(?:H2O|CO2|N2|HCl)'
ALLOWED = re.compile(rf'(?:README\.md|(?:formula|smiles)/{M}_{P}(?:-reactions-\d{{6}})?\.md|'
                     rf'catalog/{M}-(?:reactions\.jsonl|(?:species|reactions)-\d{{6}}\.md)|'
                     rf'paths/{M}_{P}-\d{{6}}\.md|evidence/{M}_\d+\.sqlite)')
OUTPUTS = ('formula', 'smiles', 'catalog', 'paths', 'evidence',
           'report.json', 'semantic-validation.json', 'publication.json')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe(path):
    path = Path(path).absolute()
    require('..' not in path.parts and not any(p.is_symlink() for p in (path, *path.parents)),
            f'unsafe path/symlink: {path}')
    return path


def overlap(a, b):
    return a == b or a in b.parents or b in a.parents


def fingerprint(path):
    sha, size = hashlib.sha256(), 0
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha.update(chunk)
            size += len(chunk)
    return dict(bytes=size, sha256=sha.hexdigest())


def publish(*, delivery_root, destination_root):
    root, dest = safe(delivery_root), safe(destination_root)
    require(not overlap(root, dest), 'destination overlaps delivery')
    metadata = {name: safe(root / name).read_bytes() for name in ('report.json', 'semantic-validation.json')}
    hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in metadata.items()}
    report, qa = (json.loads(blob) for blob in metadata.values())
    require(report.get('schema') == 'species-reaction-report-v1' and
            report.get('status') == 'COMPLETE_OBSERVED_REACTION_REPORT', 'incomplete/wrong report schema')
    require(qa.get('schema') == 'species-reaction-report-semantic-qa-v1' and
            qa.get('status') == 'PASS' and all(qa.get(k) is True for k in
            ('passed', 'hashes_before', 'hashes_after')), 'semantic validation must PASS with both hashes')
    require(qa.get('report_sha256') == hashes['report.json'], 'QA report digest mismatch')
    require(qa.get('delivery_root') == str(root), 'QA delivery root mismatch')
    source = safe(qa['source_root'])
    require(source.is_dir(), 'source root absent')
    runs = [r['run'] for r in report['runs']]
    require(runs and len(runs) == len(set(runs)) and sorted(runs) == sorted(report['selected_runs']) and
            sorted(runs) == sorted(r['run'] for r in qa['runs']), 'QA/report run mismatch')
    require(report.get('inputs_unchanged') is True, 'source inputs changed')
    files = report['files']
    require(isinstance(files, dict) and all(ALLOWED.fullmatch(p) for p in files), 'disallowed output path')
    require(report['main_documents'] == MAIN and set(MAIN) <= files.keys(), '24 main documents required')
    mandatory = {'README.md', *(f'catalog/{m}-reactions.jsonl' for m in MATERIALS)}
    require(mandatory <= files.keys() and any(p.startswith('paths/') for p in files), 'missing catalogs/paths')
    require({p for p in files if p.startswith('evidence/')} == {f'evidence/{r}.sqlite' for r in runs},
            'missing/unexpected evidence')
    protected = [safe(p) for p in report['input_files_sha256']]
    protected += [source / p for p in ('inputs.json', 'chemical', 'runtime')]
    targets = [safe(dest / p) for p in (*OUTPUTS, 'README.md')]
    require(not any(overlap(t, p) for t in (dest, *targets) for p in protected),
            'output overlaps protected input')
    require(all(not (dest / p).exists() for p in OUTPUTS), 'existing output collision')
    require(not (dest / 'README.md').exists() or (dest / 'README.md').is_file(), 'README is not a file')
    total = 0
    for relative, expected in files.items():
        path = safe(root / relative)
        require(path.is_file(), f'missing artifact: {relative}')
        actual = fingerprint(path)
        require(actual == expected, f'artifact hash/bytes mismatch: {relative}')
        total += actual['bytes']
    require(report['total_bytes'] == total, 'report total bytes mismatch')
    # No directory, temporary file, or other write is allowed before this point.
    require(all(safe(root / p).read_bytes() == blob for p, blob in metadata.items()), 'metadata changed')
    receipt = dict(schema='species-reaction-publication-v1', status='COMPLETE',
                   delivery_root=str(root), destination_root=str(dest), source_root=str(source),
                   main_documents=24, artifact_files=len(files), artifact_bytes=total,
                   published_files=len(files) + len(metadata), source_bytes=total + sum(map(len, metadata.values())),
                   paths=[*OUTPUTS, 'README.md'], metadata_sha256=hashes, copy_semantics='independent byte copies')
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.publish-', dir=dest) as temporary:
        stage = Path(temporary)
        for relative, expected in files.items():
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(safe(root / relative), target)
            require(fingerprint(target) == expected, f'copied artifact mismatch: {relative}')
        for name, blob in metadata.items():
            (stage / name).write_bytes(blob)
        (stage / 'publication.json').write_text(json.dumps(receipt, sort_keys=True, indent=2) + '\n')
        require(all(safe(root / p).read_bytes() == blob for p, blob in metadata.items()), 'metadata changed')
        for name in OUTPUTS:
            require(not safe(dest / name).exists(), 'existing output collision')
            if (stage / name).exists():
                os.rename(stage / name, dest / name)
        os.replace(stage / 'README.md', safe(dest / 'README.md'))
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--delivery-root', required=True)
    parser.add_argument('--destination-root', required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(publish(**vars(args)), sort_keys=True))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f'{exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())