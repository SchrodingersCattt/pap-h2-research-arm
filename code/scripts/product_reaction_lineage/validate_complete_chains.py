"""Independent source re-read and formula/inventory checks of released audits."""
import csv
import json
import re
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from lineage_paths import ANALYSIS_DIR

HERE = ANALYSIS_DIR


def composition(text):
    result = Counter()
    for term in text.split(' + '):
        match = re.fullmatch(r'(?:(\d+) )?([A-Za-z0-9]+)', term)
        assert match, term
        count, form = int(match[1] or 1), match[2]
        pieces = re.findall(r'([A-Z][a-z]?)(\d*)', form)
        assert ''.join(e+n for e,n in pieces) == form
        for element, number in pieces:
            result[element] += count * int(number or 1)
    return result


def balanced(eq):
    left, right = eq.split(' -> ')
    assert composition(left) == composition(right), eq


def identity(c):
    return c['graph'], tuple(c['atoms']), tuple(c['bonds'])


def main():
    report = Counter()
    for path in sorted(HERE.glob('complete_chains_*_2608310[123].json')):
        audit = json.loads(path.read_text())
        nodes = audit['components']
        expected = defaultdict(set)
        for c in audit['chains']:
            inventory = set(c['initial_components'])
            expected[0].update(inventory)
            previous_frame = 0
            for e in c['events']:
                assert e['frame'] >= previous_frame
                previous_frame = e['frame']
                assert e['time_ps'] == .01 * e['frame']
                expected[e['frame']-1].update(e['before'])
                expected[e['frame']].update(e['after'])
                left_atoms = [a for k in e['before'] for a in nodes[k]['atoms']]
                right_atoms = [a for k in e['after'] for a in nodes[k]['atoms']]
                assert len(left_atoms) == len(set(left_atoms))
                assert sorted(left_atoms) == sorted(right_atoms)
                if e['equation']:
                    balanced(e['equation'])
                    report['balanced_rendered_steps'] += 1
                assert set(e['before']) <= inventory
                inventory.difference_update(e['before'])
                inventory.update(e['after'])
                report['replayed_exact_transitions'] += 1
            assert any(nodes[k]['atoms'] == c['target_atoms'] and nodes[k]['formula'] == 'H2O' for k in inventory)
            # Formula-independent identification of the initial atom sources.
            for atom, parent in zip(c['target_atoms'], c['target_initial_components']):
                assert atom in nodes[parent]['atoms']
                assert parent in c['initial_components']
            report['complete_chain_replays'] += 1
        first_water = {}
        with (HERE / audit['timeline']).open() as handle:
            for ts, rows in groupby(csv.DictReader(handle), lambda r:int(r['Timestep'])):
                f = ts//100
                if f > audit['last_traced_frame']:
                    break
                observed = set()
                for row in rows:
                    atoms = tuple(sorted(map(int,row['AtomIDs'].split(';'))))
                    bonds = tuple(sorted(row['BondIDs'].split(';'))) if row['BondIDs'] else ()
                    observed.add((row['Species'], atoms, bonds))
                    if Counter(re.findall(r'\[([A-Z][a-z]?)',row['Species'])) == Counter(H=2,O=1):
                        for a in atoms:
                            first_water.setdefault(a,f)
                assert {identity(nodes[k]) for k in expected[f]} <= observed, (path,f)
                report['source_frames_reread'] += 1
                report['source_component_identities_checked'] += len(expected[f])
        for c in audit['chains']:
            prior = sorted(a for a in c['target_atoms'] if first_water[a] < c['frame'])
            assert prior == c['target_atoms_previously_in_water']
            assert (not prior) == (c['classification']=='first_use_AAX')
        report['trajectories_checked'] += 1
    with (HERE/'all_direct_water_types.csv').open() as handle:
        for r in csv.DictReader(handle):
            balanced(r['equation'])
            report['full_ledger_type_rows_balanced'] += 1
            report['full_ledger_entries_counted'] += int(r['ledger_entries'])
    for markdown in ('water_pathways.md', 'water_pathways_readable.md'):
        for line in (HERE/markdown).read_text().splitlines():
            if re.match(r'\d+\. ',line):
                balanced(line.split(' ps：',1)[1].replace(' → ',' -> '))
                report['markdown_equations_balanced'] += 1
    # Negative control proves the balance assertion is active.
    try:
        balanced('HClO4 -> H2O + ClO3')
    except AssertionError:
        report['deliberately_unbalanced_negative_control_rejected'] = 1
    else:
        raise AssertionError('negative control accepted')
    coverage = json.loads((HERE/'complete_chain_coverage.json').read_text())
    assert report['complete_chain_replays'] == coverage['complete_chains']
    assert report['full_ledger_entries_counted'] == coverage['total_ledger_entries']
    report['passed'] = True
    (HERE/'complete_chains_validation.json').write_text(json.dumps(dict(report),indent=2)+'\n')
    print(json.dumps(dict(report),indent=2))


if __name__ == '__main__':
    main()