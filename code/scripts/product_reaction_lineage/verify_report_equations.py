"""Lightweight delivery checks; no trajectory/SQLite access or analysis reruns."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from lineage_paths import ANALYSIS_DIR

ROOT = ANALYSIS_DIR
HASHES = {}


def load(name):
    raw = (ROOT / name).read_bytes()
    HASHES[name] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def rows(name):
    with (ROOT / name).open() as handle:
        yield from csv.DictReader(handle)


def sides(equation):
    result = []
    for side in equation.split('->'):
        terms = Counter()
        for term in side.split('+'):
            match = re.fullmatch(r'\s*(\d*)\s*([A-Z][A-Za-z0-9]*)\s*', term)
            assert match, term
            count, formula = match.groups()
            assert ''.join(e + n for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', formula)) == formula
            terms[formula] += int(count or 1)
        result.append(terms)
    assert len(result) == 2, equation
    return result


def elements(terms):
    total = Counter()
    for formula, count in terms.items():
        for element, number in re.findall(r'([A-Z][a-z]?)(\d*)', formula):
            assert element in {'C', 'H', 'N', 'O', 'Cl'}
            total[element] += count * int(number or 1)
    return total


def resolve(name, pointer):
    node = load(name)
    for key in pointer.split('/'):
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node


validation_files = ['h2o_validation.json', 'co2_n2_validation.json',
                    'co2_n2_addendum_validation.json',
                    'addendum/orphan_coproduct_followup.json', 'n2_coupling_findings.json']
for name in validation_files:
    assert load(name)['status'] == 'PASS'

coupling = load('n2_coupling_findings.json')
followup = load('addendum/orphan_coproduct_followup.json')
mapping = {}
for material, number, indices in [('DAP-2', 1, [0, 2, 4]), ('PAP-2', 2, [0, 1, 2]),
                                  ('PAP-H2', 3, [0, 1, 2])]:
    mapping[f'H2O_{material}.md'] = [(f'h2o_example_{number}.audit.json', f'report_stages/{i}/equation') for i in indices]
mapping['CO2_PAP-2_net.md'] = [
    ('addendum/orphan_coproduct_followup.json', 'CO2/full_initial_net/exact_net_equation'),
    ('n2_coupling_findings.json', 'CO2_cumulative_full_initial_NET/0/exact_net_equation'),
    ('co2_n2_PAP2_CO2_readable_stages.audit.json', 'stages/1/net_equation'),
    ('co2_n2_PAP2_CO2_readable_stages.audit.json', 'stages/3/net_equation')]
mapping['N2_PAP-2_association.md'] = [('n2_coupling_findings.json', f'N2/0/local_nets/{i}/exact_net_equation') for i in [0, 1]]
mapping['N2_PAP-2_release.md'] = [('n2_coupling_findings.json', 'N2/0/local_nets/2/exact_net_equation')]
mapping['N2_PAP-H2_release.md'] = [('n2_coupling_findings.json', 'N2/1/local_nets/5/events/2/equation')]
assert {p.name for p in (ROOT / 'report_equations').glob('*.md')} == set(mapping)
equations = []
for filename, references in mapping.items():
    text = (ROOT / 'report_equations' / filename).read_text()
    blocks = re.findall(r'\$\$(.*?)\$\$', text, re.S)
    assert not re.sub(r'\$\$.*?\$\$', '', text, flags=re.S).strip(), filename
    assert len(blocks) == len(references)
    for index, (block, (source, pointer)) in enumerate(zip(blocks, references), 1):
        plain = block.replace(r'\longrightarrow', '->').replace(r'\mathrm', '')
        plain = re.sub(r'[{}_]', '', plain).strip()
        before, after = sides(plain)
        assert elements(before) == elements(after), plain
        assert not ({'H', 'O', 'Cl'} & (set(before) | set(after))), plain
        assert [before, after] == sides(resolve(source, pointer)), (filename, index)
        equations.append({'file': filename, 'block': index, 'equation': plain,
                          'source': source + '#/' + pointer, 'element_balance': True,
                          'event_audit_formula_match': True})

materials = ['DAP-2', 'PAP-2', 'PAP-H2']
water_rows, gas_rows = list(rows('h2o_summary.csv')), list(rows('co2_n2_summary.csv'))
assert len(water_rows) == 9 and len(gas_rows) == 18
expected_runs = {(m, str(s)) for m in materials for s in [26083101, 26083102, 26083103]}
assert {(r['material'], r['seed']) for r in water_rows} == expected_runs
stock = {m: dict.fromkeys(['H2O', 'CO2', 'N2'], 0) for m in materials}
for row in water_rows:
    assert row['censored'] == row['end_stock']
    assert row['entries'] == row['AAX_entries']
    assert int(row['species_frames_verified']) == 10001
    stock[row['material']]['H2O'] += int(row['end_stock'])
for row in gas_rows:
    assert row['censored_entries'] == row['final_stock']
    assert int(row['species_frames_verified']) == 10001 and int(row['species_mismatches']) == 0
    assert (row['status'] == 'NOT OBSERVED') == (int(row['component_entries']) == 0)
    stock[row['material']][row['target']] += int(row['final_stock'])
assert stock == {'DAP-2': {'H2O': 1990, 'CO2': 1532, 'N2': 0},
                 'PAP-2': {'H2O': 2021, 'CO2': 1241, 'N2': 57},
                 'PAP-H2': {'H2O': 2199, 'CO2': 1446, 'N2': 2}}
absent = sorted((r['material'], r['seed']) for r in gas_rows if r['target'] == 'N2' and r['status'] == 'NOT OBSERVED')
assert absent == [('DAP-2', '26083101'), ('DAP-2', '26083102'), ('DAP-2', '26083103'), ('PAP-H2', '26083101')]

# Recount the small gas census, including every censor flag and distinct source pair.
counts, censored = Counter(), Counter()
distinct = defaultdict(set)
origins = defaultdict(Counter)
gas_targets = {}
for row in rows('co2_n2_census.csv'):
    key = (row['material'], row['seed'], row['target'])
    counts[key] += 1
    assert row['censored'] in {'True', 'False'}
    birth = int(row['birth_frame'])
    if row['censored'] == 'True':
        censored[key] += 1
        assert int(row['residence_fs']) == (10000 - birth) * 10
    else:
        assert int(row['residence_fs']) == (int(row['death_frame']) - birth) * 10
    atom_set = tuple(sorted(map(int, row['atoms'].split(';'))))
    source_atoms = [s.split(':', 2) for s in row['atom_sources'].split(';')]
    assert Counter(s[1] for s in source_atoms) == (Counter(A=1, X=2) if row['target'] == 'CO2' else Counter(A=2))
    if atom_set not in distinct[key]:
        role = 'X' if row['target'] == 'CO2' else 'A'
        units = {s[2] for s in source_atoms if s[1] == role}
        origins[(row['material'], row['target'])]['same' if len(units) == 1 else 'different'] += 1
        distinct[key].add(atom_set)
    gas_targets[(row['material'], int(row['seed']), int(row['component']))] = row
for row in gas_rows:
    key = (row['material'], row['seed'], row['target'])
    assert counts[key] == int(row['component_entries'])
    assert censored[key] == int(row['censored_entries'])
    assert len(distinct[key]) == int(row['distinct_atom_sets'])
for material, same, different in [('DAP-2', 171, 3491), ('PAP-2', 83, 5102), ('PAP-H2', 105, 3676)]:
    assert origins[(material, 'CO2')] == Counter(same=same, different=different)
assert origins[('PAP-2', 'N2')] == Counter(same=1, different=56)
assert origins[('PAP-H2', 'N2')] == Counter(different=2)

targets = [load(f'h2o_example_{i}.audit.json')['target'] for i in range(1, 4)]
targets += [load('co2_n2_addendum_CO2.audit.json')['target']]
targets += [n['target'] for n in coupling['N2']]
for target, expected in zip(targets, [(47, 164, 1170), (84, 201, 1170), (112, 231, 1190),
                                     (446, 3614, 31680), (3690, 3903, 2130), (2257, 3743, 14860)]):
    assert (target['birth_frame'], target['death_frame'], target['residence_fs']) == expected
    assert target['censored'] is False
    assert (target['death_frame'] - target['birth_frame']) * 10 == target['residence_fs']
    if target['target'] != 'H2O':
        row = gas_targets[(target['material'], target['seed'], target['component'])]
        assert row['censored'] == 'False' and int(row['residence_fs']) == target['residence_fs']
assert followup['CO2']['h_episode']['capture_product_residence_fs'] == 30
assert followup['database_unchanged'] is True
for n, frame in zip(coupling['N2'], [3670, 1326]):
    assert n['first_shared_frame'] == n['first_direct_NN_frame'] == frame
last_episode = coupling['N2'][1]['bonded_episodes_before_free_N2'][-1]
assert (last_episode['start_frame'], last_episode['end_frame_exclusive']) == (1903, 2257)
assert coupling['N2'][1]['local_nets'][0]['exact_net_equation'].startswith('0 -> 0')

report = (ROOT / 'REPORT_H2O_N2_CO2.md').read_text()
assert 150 <= len(report.splitlines()) <= 230
assert not re.search(r'\\(?:longrightarrow|rightarrow)|→|->', report), 'All displayed equations must be in checked appendices'
for m, values in stock.items():
    assert f"| {m} | {values['H2O']} | {values['CO2']} | {values['N2']} |" in report
for link in re.findall(r'\]\(([^)]+)\)', report):
    if link != 'report_equations.audit.json':
        assert (ROOT / link).is_file(), link
for name, digest in HASHES.items():
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest

result = {'status': 'PASS', 'scope': 'Delivery checks only; no database/trajectory access; previous validators not rerun.',
          'report_lines': len(report.splitlines()), 'equation_files': len(mapping), 'equations_checked': len(equations),
          'equations': equations, 'final_stock': stock, 'N2_not_observed_runs': absent,
          'CO2_N2_census_rows_checked': sum(counts.values()),
          'censor_checks': 'All gas census flags/durations; water summary censored=end_stock; six selected targets noncensored.',
          'water_AAX_check': 'All nine summary rows AAX_entries=entries; no water census reread.',
          'source_counts': {f'{m}/{t}': dict(v) for (m, t), v in origins.items()},
          'targets': [{k: t[k] for k in ['material', 'seed', 'target', 'component', 'birth_frame', 'death_frame', 'residence_fs', 'censored', 'atom_sources']} for t in targets],
          'prior_validation_status': {name: 'PASS' for name in validation_files},
          'input_json_sha256_unchanged_during_check': HASHES,
          'limits': 'Element/formula agreement is not new atom-identity replay or electronic/mechanism validation. Geometry and full-source replay rely on cited existing audits.'}
(ROOT / 'report_equations.audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({k: result[k] for k in ['status', 'report_lines', 'equation_files', 'equations_checked', 'final_stock', 'CO2_N2_census_rows_checked']}, ensure_ascii=False, indent=2))