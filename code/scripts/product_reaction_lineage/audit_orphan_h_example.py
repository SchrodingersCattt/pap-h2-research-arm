"""Conservative diagnosis/reduction of DAP-2 path 17, not a global pathway filter."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sqlite3

from render_formula_only import atoms, latex
from verify_existing import side

from lineage_paths import ANALYSIS_DIR

ROOT = ANALYSIS_DIR
with gzip.open(ROOT / 'DAP-2.AX_water_path_index.jsonl.gz', 'rt') as handle:
    record = next(r for line in handle if (r := json.loads(line))['block'] == 17)
db = sqlite3.connect((ROOT / record['database']).resolve().as_uri() + '?mode=ro', uri=True)
components = {}
events = []
for eid in record['union_event_ids']:
    frame, before, after, eq = db.execute('SELECT frame,before_ids,after_ids,equation FROM events WHERE id=?', (eid,)).fetchone()
    before, after = json.loads(before), json.loads(after)
    for cid in before + after:
        if cid not in components:
            components[cid] = db.execute('SELECT graph,atoms,bonds,formula FROM components WHERE id=?', (cid,)).fetchone()
    events.append(dict(id=eid, frame=frame, before=before, after=after, equation=eq))

# Drop only complete excursions restoring every involved graph, atom and bond.
delta, stack, keys, seen, cycles = Counter(), [], [frozenset()], {frozenset(): 0}, []
for event in events:
    delta.update(components[c][:3] for c in event['after'])
    delta.subtract(components[c][:3] for c in event['before'])
    key = frozenset((identity, n) for identity, n in delta.items() if n)
    if key in seen:
        n = seen[key]
        cycles.append([e['id'] for e in stack[n:]] + [event['id']])
        stack = stack[:n]
        for old in keys[n + 1:]:
            seen.pop(old)
        keys = keys[:n + 1]
    else:
        stack.append(event)
        keys.append(key)
        seen[key] = len(stack)

# One remaining 10 fs H excursion coincides with C-C closure. Compose its two
# actual events; preserve the bond rearrangement in audit, never call it absent.
pair = [e for e in stack if e['id'] in (23098, 23170)]
assert len(pair) == 2 and pair[1]['frame'] - pair[0]['frame'] == 1
left = Counter(c for e in pair for c in e['before'])
right = Counter(c for e in pair for c in e['after'])
common = left & right
left -= common
right -= common
left_atoms = {a for c in left for a in json.loads(components[c][1])}
right_atoms = {a for c in right for a in json.loads(components[c][1])}
assert left_atoms == right_atoms
assert Counter(components[c][3] for c in left) == Counter(components[c][3] for c in right)
hydrogen = 32753
assert components[hydrogen][3] == 'H' and json.loads(components[hydrogen][1]) == [5627]
assert hydrogen in pair[0]['after'] and hydrogen in pair[1]['before']
assert 5627 not in record['target_atoms']
reduced = [e for e in stack if e not in pair and e['equation']]
assert len(reduced) == 3
rows = []
for e in reduced:
    a, b = e['equation'].split(' -> ')
    assert atoms(a) == atoms(b)
    rows.append(latex(a) + r' &\longrightarrow ' + latex(b))
(ROOT / 'DAP-2.path_00017.reduced_example.md').write_text(
    '$$\n\\begin{aligned}\n' + ' \\\\\n'.join(rows) + '\n\\end{aligned}\n$$\n')
audit = dict(source_block=17, seed=record['seed'], target_atoms=record['target_atoms'],
             original_display_equations=sum(bool(e['equation']) for e in events),
             exact_closed_cycles=cycles, retained=stack,
             composed_formula_silent_events=[e['id'] for e in pair],
             composed_before=list(left), composed_after=list(right),
             rendered_events=[e['id'] for e in reduced],
             limit='Example only: exact closed-cycle removal plus one inspected 10 fs non-target-H return with retained bond-rearrangement audit; no global lifetime threshold or radical assignment.')
(ROOT / 'DAP-2.path_00017.reduced_example.audit.json').write_text(json.dumps(audit, indent=2) + '\n')
print('Original equations:', audit['original_display_equations'], 'exact closed cycles:', len(cycles), 'reduced net-formula steps:', len(reduced))