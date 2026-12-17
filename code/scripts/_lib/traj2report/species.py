"""Independent per-frame target inventory comparison against canonical species sidecars."""
import json
import re
from collections import Counter

from .core import TARGETS, digest, require


def compare(db, path, frames, steps_per_frame):
    # Sidecar SMILES have explicit hydrogens. Count element tokens, not formula aliases.
    cache = {}
    expected = []
    with open(path) as f:
        for frame, line in enumerate(f):
            prefix, body = line.split(':', 1)
            require(int(prefix.split()[1]) == frame * steps_per_frame, 'species time mismatch')
            tokens, count = body.split(), Counter()
            require(len(tokens) % 2 == 0, 'invalid species pairs')
            for graph, number in zip(tokens[::2], tokens[1::2]):
                if graph not in cache:
                    elements = Counter(re.findall(r'Cl|[HCNOK]', graph))
                    cache[graph] = next((formula for formula in TARGETS if elements ==
                        Counter({e: int(n or 1) for e, n in re.findall(r'([A-Z][a-z]*)(\d*)', formula)})), None)
                formula = cache[graph]
                if formula:
                    count[formula] += int(number)
            expected.append(tuple(count[f] for f in TARGETS))
    require(len(expected) == frames, 'species frame coverage')
    formula_by_id = dict(db.execute("select id,formula from components where formula in ('H2O','CO2','N2','HCl')"))
    count = Counter(r[0] for r in db.execute("select formula from components where producer=0 and formula in ('H2O','CO2','N2','HCl')"))
    current = 0
    for frame, before, after in db.execute('select frame,before_ids,after_ids from events order by id'):
        while current < frame:
            require(tuple(count[f] for f in TARGETS) == expected[current], f'species mismatch frame {current}')
            current += 1
        for cid in json.loads(before):
            if cid in formula_by_id:
                count[formula_by_id[cid]] -= 1
        for cid in json.loads(after):
            if cid in formula_by_id:
                count[formula_by_id[cid]] += 1
    while current < frames:
        require(tuple(count[f] for f in TARGETS) == expected[current], f'species mismatch frame {current}')
        current += 1
    return dict(frames_compared=frames, products=list(TARGETS), sha256=digest(path))