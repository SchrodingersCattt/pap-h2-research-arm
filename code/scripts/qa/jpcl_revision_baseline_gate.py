"""Verify the immutable inputs for the current JPCL revision comparison."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def verify(manifest: Path, root: Path = ROOT) -> None:
    data = json.loads(manifest.read_text(encoding='utf-8'))
    records = data.get('files', [])
    if {item.get('role') for item in records} != {'main', 'si', 'cover'} or len(records) != 3:
        raise ValueError('JPCL baseline manifest must contain main, si, and cover exactly once')
    for item in records:
        path=(root/item['path']).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise FileNotFoundError(f"missing JPCL baseline {item['role']}: {path}")
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != item['sha256']:
            raise ValueError(f"JPCL baseline hash mismatch for {item['role']}: {path}")
        print(f"PASS JPCL baseline {item['role']}: {path.name} {actual}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    args=parser.parse_args()
    verify(args.manifest)


if __name__=='__main__':
    main()
