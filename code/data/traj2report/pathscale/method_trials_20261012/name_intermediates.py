#!/usr/bin/env python3
"""Name small molecules on the sealed SMILES paths with smiles_to_iupac."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from molcrys_kit.chemistry import smiles_to_iupac
from molcrys_kit.chemistry.naming import NamingIndeterminateError

SMILES_DIR = Path("/aisi-nas/researcher/personal/pap-h2/data/traj2report/report/smiles")
OUT = Path("/aisi-nas/researcher/personal/pap-h2/data/traj2report/pathscale/method_trials_20261012")

ATOM = re.compile(r"\[[^\]]+\]|Br|Cl|Si|[BCNOSPFIbcnosp]")
ARROW = " -> "


def heavy_count(smiles: str) -> int:
    n = 0
    for tok in ATOM.findall(smiles):
        if tok.startswith("["):
            inner = tok[1:-1]
            inner = re.sub(r"^(\d+)", "", inner)
            el = re.match(r"([A-Z][a-z]?)", inner.lstrip("H"))
            # [H] is hydrogen
            if inner.startswith("H") and not re.match(r"He|Hf|Hs|Ho", inner):
                continue
            n += 1
        elif tok in {"H", "h"}:
            continue
        else:
            n += 1
    return n


def name_of(smiles: str):
    for strict in (True, False):
        try:
            result = smiles_to_iupac(smiles, strict=strict)
        except (NamingIndeterminateError, Exception):
            continue
        name = getattr(result, "name", None)
        kind = getattr(getattr(result, "kind", None), "value", "")
        if name:
            return name, kind, strict
    return None


def parse_paths(text: str):
    paths = []
    current = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("## 路径"):
            if current:
                paths.append(current)
            current = []
            continue
        if ARROW in line:
            left, right = line.split(ARROW, 1)
            current.append(
                (
                    [p.strip() for p in left.split(" + ") if p.strip()],
                    [p.strip() for p in right.split(" + ") if p.strip()],
                )
            )
    if current:
        paths.append(current)
    return paths


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = {}
    inventory = {}
    for path in sorted(SMILES_DIR.glob("*.md")):
        if path.stat().st_size == 0:
            continue
        material, product = path.stem.split("_", 1)
        text = path.read_text(encoding="utf-8")
        paths = parse_paths(text)
        counts = Counter()
        named_paths = 0
        examples = defaultdict(list)
        for steps in paths:
            seen = set()
            for left, right in steps:
                for smi in left + right:
                    if heavy_count(smi) > 8 or heavy_count(smi) == 0:
                        continue
                    if smi not in cache:
                        cache[smi] = name_of(smi)
                    got = cache[smi]
                    if not got:
                        continue
                    name = got[0]
                    if name not in seen:
                        counts[name] += 1
                        seen.add(name)
                        if len(examples[name]) < 1:
                            examples[name].append(smi)
            if seen:
                named_paths += 1
        inventory[f"{material}/{product}"] = {
            "n_paths": len(paths),
            "paths_with_a_named_small_molecule": named_paths,
            "names": [
                {"name": name, "paths": n, "example_smiles": examples[name][0]}
                for name, n in counts.most_common(40)
            ],
        }
        print(f"{material} {product}: paths={len(paths)} named_cache={len(cache)} top={counts.most_common(8)}", flush=True)
    (OUT / "named_intermediates.json").write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("WROTE", OUT / "named_intermediates.json", flush=True)


if __name__ == "__main__":
    main()
