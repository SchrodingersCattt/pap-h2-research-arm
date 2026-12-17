#!/usr/bin/env python3
"""Carbon-fragment network and what each simplification keeps.

Connectivity only. No bond order, no names.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ATOM = re.compile(r"\[[^\]]+\]|Br|Cl|[BCNOSPFIbcnosp]")
SMILES = Path("/aisi-nas/researcher/personal/pap-h2/data/traj2report/report/smiles")
OUT = Path("/aisi-nas/researcher/personal/pap-h2/data/traj2report/pathscale/method_trials_20261012")


def heavy(smiles: str) -> int:
    n = 0
    for tok in ATOM.findall(smiles):
        if tok.startswith("["):
            inner = re.sub(r"^\d+", "", tok[1:-1])
            if inner.startswith("H") and not inner.startswith(("He", "Hf", "Ho", "Hs")):
                continue
            n += 1
        else:
            n += 1
    return n


def carbon(smiles: str) -> bool:
    return "C" in smiles.replace("Cl", "") and 2 <= heavy(smiles) <= 6


def spines_of(material: str, product: str):
    text = (SMILES / f"{material}_{product}.md").read_text(encoding="utf-8")
    blocks = text.split("## 路径 ")[1:]
    edges = Counter()
    spines = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if "->" in ln]
        spine = []
        for ln in lines:
            left, right = ln.split("->", 1)
            left_parts = [x.strip() for x in left.split("+")]
            right_parts = [x.strip() for x in right.split("+")]
            gone = [x for x in left_parts if carbon(x) and x not in right_parts]
            born = [x for x in right_parts if carbon(x) and x not in left_parts]
            for item in born:
                if item not in spine:
                    spine.append(item)
            if len(gone) == 1 and len(born) == 1:
                edges[(gone[0], born[0])] += 1
            elif len(gone) == 0 and len(born) == 1:
                edges[("*", born[0])] += 1
        spines.append(tuple(spine))
    return edges, spines


def edit(a, b) -> int:
    if a == b:
        return 0
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return max(n, m)
    prev = list(range(m + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def farthest(spines, k: int):
    counts = Counter(spines)
    ranked = sorted(counts, key=lambda s: (-counts[s], s))
    if not ranked:
        return []
    chosen = [ranked[0]]
    while len(chosen) < k and len(chosen) < len(ranked):
        best = None
        best_d = -1
        for spine in ranked:
            if spine in chosen:
                continue
            dist = min(edit(spine, c) for c in chosen)
            if dist > best_d:
                best_d = dist
                best = spine
        if best is None:
            break
        chosen.append(best)
    return chosen


def edge_set(spines):
    edges = Counter()
    for spine in spines:
        if not spine:
            edges[("*", "OCO")] += 0
            continue
        edges[("*", spine[0])] += 1
        for a, b in zip(spine, spine[1:]):
            edges[(a, b)] += 1
    return edges


def main():
    material, product = "PAP-H2", "CO2"
    edges, spines = spines_of(material, product)
    counts = Counter(spines)
    k = 8
    by_freq = [s for s, _ in counts.most_common(k)]
    # Farthest-first over spines that contain at least two carbon pieces,
    # so an empty or single-OCO spine does not define the picture alone.
    long_spines = [s for s in spines if len(s) >= 2]
    by_far = farthest(long_spines, k)
    payload = {
        "material": material,
        "product": product,
        "n_paths": len(spines),
        "n_spines": len(counts),
        "top_spine_count": counts.most_common(1)[0][1] if counts else 0,
        "repeated_edges": [
            {"src": a, "dst": b, "n": n}
            for (a, b), n in edges.most_common(40)
            if n >= 80
        ],
        "frequency_spines": [{"n": counts[s], "spine": list(s)} for s in by_freq],
        "farthest_spines": [{"n": counts[s], "spine": list(s)} for s in by_far],
    }
    out = OUT / "carbon_network.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("paths", payload["n_paths"], "spines", payload["n_spines"], "top", payload["top_spine_count"])
    print("repeated", len(payload["repeated_edges"]))
    print("freq lens", [len(s["spine"]) for s in payload["frequency_spines"]])
    print("far lens", [len(s["spine"]) for s in payload["farthest_spines"]])
    for row in payload["farthest_spines"]:
        print("FAR", row["n"], " | ".join(row["spine"][:8]))


if __name__ == "__main__":
    main()
