"""Compact report inputs from audited census; no mechanistic extrapolation."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from lineage_paths import ANALYSIS_DIR

HERE = ANALYSIS_DIR


def dump(name, data):
    (HERE/name).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')


def side(c):
    return ' + '.join((str(n)+' ' if n != 1 else '')+s for s,n in sorted(c.items()))


def main():
    rows = list(csv.DictReader((HERE/'co2_n2_census.csv').open()))
    first = {}
    for r in rows:
        key = r['material'], r['seed'], r['target'], r['atoms']
        if key not in first or int(r['birth_frame']) < int(first[key]['birth_frame']):
            first[key] = r
    counts = Counter()
    origins = Counter()
    for r in rows:
        key = r['material'], r['seed'], r['target'], r['atoms']
        category = 'first_atom_set_entry' if first[key] is r else 'repeat_atom_set_entry'
        counts[r['material'], r['target'], category, r['direct_equation'], r['net_target_change']] += 1
        sources = [v.split(':', 2)[1:] for v in r['atom_sources'].split(';')]
        assert all(s[0] in ('A','X') for s in sources)
        if r['target'] == 'CO2':
            assert Counter(s[0] for s in sources) == {'A':1, 'X':2}
            origin = 'C:A; O:X+X; '+('same_X' if len({s[1] for s in sources if s[0]=='X'}) == 1 else 'different_X')
        else:
            assert all(s[0]=='A' for s in sources)
            origin = 'N:A+A; '+('same_A' if len({s[1] for s in sources}) == 1 else 'different_A')
        origins[r['material'],r['target'],category,origin] += 1
    dump('co2_n2_report_inputs.json', dict(
        first_vs_repeat=[dict(material=k[0],target=k[1],entry_kind=k[2],equation=k[3],net_target_change=int(k[4]),entry_count=v) for k,v in sorted(counts.items())],
        source_counts=[dict(material=k[0],target=k[1],entry_kind=k[2],origin=k[3],entry_count=v) for k,v in sorted(origins.items())],
        representative_count=5, source_traced_examples=5, geometry_diagnostic_examples=5,
        elementary_pathway_families_established=0,
        family_limit='Direct formula classes and atom-source categories are not mechanistic families; no exhaustive pathway-family claim.'))
    # One readable complete target-source route, composed from actual occurrence
    # events, including all raw events within each declared interval.
    ex = json.loads((HERE/'co2_n2_example_PAP-2_CO2.audit.json').read_text())
    cc = ex['components']
    stages = []
    for lo, hi in [(243,243), (300,303), (427,429), (433,446)]:
        evs = [e for e in ex['events'] if lo <= e['frame'] <= hi]
        l = Counter(c for e in evs for c in e['before'])
        r = Counter(c for e in evs for c in e['after'])
        common = l&r
        l -= common
        r -= common
        assert Counter(a for c,n in l.items() for a in cc[str(c)]['atoms'] for _ in range(n)) == Counter(a for c,n in r.items() for a in cc[str(c)]['atoms'] for _ in range(n))
        a, b = Counter(), Counter()
        for c,n in l.items():
            a[cc[str(c)]['formula']] += n
        for c,n in r.items():
            b[cc[str(c)]['formula']] += n
        same = a&b
        stages.append(dict(start_frame=lo,end_frame=hi,event_ids=[e['id'] for e in evs],before_occurrences=dict(l),after_occurrences=dict(r),cancelled_occurrences=dict(common),
            net_equation=side(a-same)+' -> '+side(b-same) if a!=b else '(formula-silent rearrangement; not deleted)',
            balanced=True, elementary=False))
    dump('co2_n2_PAP2_CO2_readable_stages.audit.json', dict(stages=stages,
        note='Selected source-to-target milestones; exact closed excursions and other formula-silent rearrangements remain in full example audit. 433–446 is a 130 fs measured event-block NET, not an elementary step or a 50 fs cluster.'))
    aggregate = defaultdict(Counter)
    for r in rows:
        aggregate[r['material'],r['target']]['entries'] += 1
        aggregate[r['material'],r['target']]['ge500'] += int(r['residence_fs'])>=500
        aggregate[r['material'],r['target']]['final_stock'] += r['censored']=='True'
    for (mat,target), c in aggregate.items():
        c['distinct_seed_atom_sets'] = sum(k[0]==mat and k[2]==target for k in first)
        print(mat,target,dict(c))
    print('SOURCE COUNTS',json.dumps([dict(key=k,n=v) for k,v in origins.items()],ensure_ascii=False))
    print('STAGES',json.dumps(stages,ensure_ascii=False))


if __name__ == '__main__':
    main()