"""Bounded candidate scan; no raw paths or Markdown expansion."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import time
from co2_n2_close_core import HERE, Database, census_rows, local_returns, write_json


def job(item):
    (material, seed), rows = item
    db = Database(material, seed)
    result = []
    for r in rows:
        start = time.monotonic()
        events, roots = db.expand([r['component']])
        kept, cycles, details = local_returns(db, events, roots)
        item = dict(target=r, raw_events=len(events), roots=len(roots),
                    root_sources=dict(Counter(db.sources[db.comp(c)['atoms'][0]]['source']
                                               for c in roots)),
                    retained_events=len(kept), cycles=len(cycles),
                    oversized_cones=details['oversized_candidate_cones'],
                    seconds=round(time.monotonic() - start, 2))
        result.append(item)
        write_json(f"co2_n2_closed_scan_{material}_{seed}_{r['component']}.json", item)
        print(material, seed, r['target'], r['component'], r['birth_ps'],
              'raw/kept/roots', len(events), len(kept), len(roots), flush=True)
    return result


if __name__ == '__main__':
    rows = census_rows()
    selected = {}
    for name in ['co2_n2_example_DAP-2_CO2.audit.json',
                 'co2_n2_example_PAP-2_CO2.audit.json',
                 'co2_n2_example_PAP-H2_CO2.audit.json',
                 'co2_n2_example_PAP-2_N2.audit.json',
                 'co2_n2_example_PAP-H2_N2.audit.json',
                 'co2_n2_addendum_N2.audit.json']:
        t = json.loads((HERE / name).read_text())['target']
        r = next(r for r in rows if (r['material'], r['seed'], r['component']) ==
                 (t['material'], t['seed'], t['component']))
        selected[(r['material'], r['seed'], r['component'])] = r
    for material in ('PAP-2', 'PAP-H2'):
        for seed in (26083101, 26083102, 26083103):
            candidates = sorted((r for r in rows if r['material'] == material and
                r['seed'] == seed and r['target'] == 'N2' and r['first_formation'] and
                r['residence_fs'] >= 500 and r['source_relation'] == 'different'),
                key=lambda r: (r['birth_frame'], r['component']))
            for r in candidates[:2]:
                selected[(material, seed, r['component'])] = r
    groups = defaultdict(list)
    for r in selected.values():
        groups[(r['material'], r['seed'])].append(r)
    with ProcessPoolExecutor(max_workers=4) as pool:
        result = [r for group in pool.map(job, groups.items()) for r in group]
    write_json('co2_n2_closed_candidate_scan.json', result, pretty=True)