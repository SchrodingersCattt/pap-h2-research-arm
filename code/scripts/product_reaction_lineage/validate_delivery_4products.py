"""Independent Markdown parsing, formula/element checks and source-root replay."""
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from rdkit import Chem

from assemble_delivery_4products import (HERE, OUT, PREFIXES, MATERIALS, PRODUCTS,
                                       FORMATS, ABSENT, read_json, sha256, source_indices)
from validate_co2_n2_closed_routes import displayed_replay
from lineage_paths import CODE_DIR, PRODUCT_DIR, AUDIT_DIR


def decode_formula(expression):
    """Invert the displayed KaTeX, not the renderer's source string."""
    sides = expression.split(r' \longrightarrow ')
    assert len(sides) == 2
    decoded = []
    for side in sides:
        terms = []
        for term in side.split(' + '):
            m = re.fullmatch(r'(?:(\d+)\\,)?\\mathrm\{((?:[A-Z][a-z]?(?:_\{\d+\})?)+)\}', term)
            assert m, ('invalid formula math', term)
            n, body = m.groups()
            body = re.sub(r'_\{(\d+)\}', r'\1', body)
            terms.append((n + ' ' if n else '') + body)
        decoded.append(' + '.join(terms))
    return ' -> '.join(decoded)


def parse_document(text, fmt, material, product):
    lines = [line for line in text.splitlines() if line]
    assert lines.pop(0) == f'# {product} — {material}'
    if (material, product) == ('DAP-2', 'N2'):
        assert lines == [ABSENT], 'absence must have no path header or equation'
        return []
    routes, position = [], 0
    while position < len(lines):
        line = lines[position]
        if line.startswith('## '):
            assert re.fullmatch(r'## 路径 \d+ · .+', line)
            tag = re.fullmatch(r'<!-- route: ([\w-]+) -->', lines[position + 1])
            assert tag
            routes.append(dict(route_id=tag[1], heading=line, branches=[], steps=[], notices=[]))
            position += 2
        elif line.startswith('> '):
            assert routes
            routes[-1]['notices'].append(line)
            position += 1
        elif line.startswith('### '):
            assert routes
            routes[-1]['branches'].append((len(routes[-1]['steps']), line))
            position += 1
        else:
            m = re.fullmatch(r'#### STEP (\d{4}) · depends_on: (-|\d{4}(?:,\d{4})*)( · 分子式不变)?', line)
            assert m and routes and routes[-1]['branches'], ('unexpected Markdown', line)
            opening, expression, closing = lines[position + 1:position + 4]
            assert (opening, closing) == (('$$', '$$') if fmt == 'formula' else ('```text', '```'))
            routes[-1]['steps'].append(dict(STEP=int(m[1]),
                depends_on=[] if m[2] == '-' else list(map(int, m[2].split(','))),
                formula_silent=bool(m[3]),
                expression=decode_formula(expression) if fmt == 'formula' else expression))
            position += 4
    assert routes
    return routes


def check_rendering(parsed, expected, fmt):
    assert [r['route_id'] for r in parsed] == [r['route_id'] for r in expected]
    for number, (actual, route) in enumerate(zip(parsed, expected), 1):
        assert actual['notices']==[
            f"> H display: {route['publication']['hydrogen_display_status']}; publication: {route['publication_status']}"] + [
            '> Limit: ' + limit for limit in route['publication']['limits']]
        assert actual['heading'].startswith(f'## 路径 {number} · ')
        label = actual['heading'].split(' · ', 1)[1]
        relation = route['target']['source_relation']
        if route['product'] in ('CO2', 'N2'):
            assert label == relation + ('-X' if route['product'] == 'CO2' else '-A')
        elif route['product'] == 'HCl':
            assert label == 'HCl 主例 · A-H / X-Cl'
        else:
            assert label == relation + (' · 短暂 80 fs 对照' if route['target']['residence_fs'] == 80 else ' · 长驻留主例')
        assert len(actual['steps']) == len(route['steps'])
        assert [s['STEP'] for s in actual['steps']] == list(range(1, len(route['steps']) + 1))
        headings = {b['id']: b['header'] for b in route['branches']}
        expected_branches, seen, previous = [], set(), None
        for i, (step, source) in enumerate(zip(actual['steps'], route['steps'])):
            assert all(step[k] == source[k] for k in ('STEP', 'depends_on', 'formula_silent'))
            assert all(d < step['STEP'] for d in step['depends_on'])
            field = 'netformula' if fmt == 'formula' else 'original_graphReactionSMILES'
            assert step['expression'] == source[field], (route['route_id'], step['STEP'], field)
            branch = source['branch_id']
            if branch != previous:
                suffix = '（续）' if branch in seen else ''
                expected_branches.append((i, f'### {branch} · {headings[branch]}{suffix}'))
                seen.add(branch)
                previous = branch
        assert actual['branches'] == expected_branches, 'branch grouping reordered or duplicated preparation'


@lru_cache(None)
def formula_elements(formula):
    tokens = re.findall(r'([A-Z][a-z]?)(\d*)', formula)
    assert ''.join(a + n for a, n in tokens) == formula and tokens
    counts = Counter()
    for atom, n in tokens:
        assert not n or int(n) > 0
        counts[atom] += int(n or 1)
    return tuple(sorted(counts.items()))


@lru_cache(None)
def graph_elements(graph):
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = False
    mol = Chem.MolFromSmiles(graph, params)
    assert mol is not None
    # Only count stored atom vertices; do not infer bond order, charge or spin.
    return tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms()).items()))


def formula_inventory(side):
    molecules, elements = Counter(), Counter()
    for term in side.split(' + '):
        match = re.fullmatch(r'(?:(\d+) )?((?:[A-Z][a-z]?\d*)+)', term)
        assert match
        n, formula = int(match[1] or 1), match[2]
        assert n > 0
        signature = formula_elements(formula)
        molecules[signature] += n
        elements.update({a: count * n for a, count in signature})
    return molecules, elements


def check_elements(formula, smiles):
    left, right = formula.split(' -> ')
    reactants, products = smiles.split('>>')
    before, after = formula_inventory(left), formula_inventory(right)
    assert before[1] == after[1], 'elemental imbalance'
    for expected, graph_side in ((before, reactants), (after, products)):
        assert Counter(graph_elements(g) for g in graph_side.split('.')) == expected[0], 'SMILES/formula mismatch'


class AuditInventory:
    """Read-only adapter for the already-tested occurrence/atom replay helper."""
    def __init__(self, route):
        self.components = route['components']

    def comp(self, cid):
        return self.components[str(cid)]


def check_roots(route):
    organic = {'DAP-2': 'C6H14N2', 'PAP-2': 'C4H12N2', 'PAP-H2': 'C5H14N2'}[route['material']]
    roots = route['initial_components']
    assert len(roots) == len(set(roots))
    for cid in roots:
        component = route['components'][str(cid)]
        assert component['producer'] == component['born_frame'] == 0
        assert component['formula'] in (organic, 'ClO4'), 'forbidden initial root'
        origin = 'X' if component['formula'] == 'ClO4' else 'A'
        sources = [route['atom_sources'][str(a)] for a in component['atoms']]
        assert all(s['source'] == origin and s['initial_component'] == cid for s in sources)
        assert len({s['source_unit'] for s in sources}) == 1
    display = route['displayed_initial_components']
    assert len(display) == len(set(display)) and set(display) <= set(roots)
    assert set(roots) - set(display) == set(route['exact_return_only_roots'])
    return display


def main():
    routes, evidence = source_indices()
    assembly = read_json(AUDIT_DIR / 'assembly.audit.json')
    assert assembly['source_evidence'] == evidence
    assert assembly['renderer_sha256'] == sha256(CODE_DIR / 'assemble_delivery_4products.py')
    expected_paths = {f'{fmt}/{m}_{p}.md' for fmt in FORMATS for m in MATERIALS for p in PRODUCTS}
    assert {str(p.relative_to(OUT)) for p in OUT.rglob('*.md')} == expected_paths | {'INDEX.md'}
    assert len(assembly['documents']) == len(expected_paths) == 24
    assert {d['path'] for d in assembly['documents']} == expected_paths
    expressions, document_checks = {}, []
    for doc in assembly['documents']:
        path = OUT / doc['path']
        assert path.stat().st_size == doc['bytes'] and sha256(path) == doc['sha256']
        fmt, material, product = doc['format'], doc['material'], doc['product']
        assert doc['path'] == f'{fmt}/{material}_{product}.md'
        expected = [r for r in routes if (r['material'], r['product']) == (material, product)]
        parsed = parse_document(path.read_text(), fmt, material, product)
        check_rendering(parsed, expected, fmt)
        assert doc['routes'] == [r['route_id'] for r in expected]
        assert doc['steps'] == sum(len(r['steps']) for r in expected)
        assert doc['formula_silent_steps'] == sum(s['formula_silent'] for r in expected for s in r['steps'])
        assert doc['status'] == ('OBSERVED' if expected else 'NOT_OBSERVED')
        for r in parsed:
            expressions[fmt, r['route_id']] = r['steps']
        document_checks.append(dict(path=doc['path'], status='PASS', steps=doc['steps'], sha256=doc['sha256']))
    checks = []
    for prefix in PREFIXES:
        audit = read_json(HERE / f'{prefix}.audit.json')
        for full in audit['routes']:
            route = next(r for r in routes if r['route_id'] == full['route_id'])
            assert route['target'] == full['target'] and route['stats'] == full['stats']
            assert route['branches'] == full['branches'] and len(route['steps']) == len(full['steps'])
            for entry, step in zip(route['steps'], full['steps']):
                assert all(step[k] == v for k, v in entry.items())
            display = check_roots(full)
            assert route['displayed_initial_components'] == display
            assert route['initial_formula_inventory'] == dict(Counter(full['components'][str(c)]['formula'] for c in display))
            live = displayed_replay(AuditInventory(full), full['steps'], display, full['target']['component'])
            assert live | set(full['exact_return_only_roots']) == set(full['final_components'])
            formula = expressions['formula', route['route_id']]
            smiles = expressions['smiles', route['route_id']]
            for f, s in zip(formula, smiles):
                assert f['STEP'] == s['STEP']
                check_elements(f['expression'], s['expression'])
            assert route['stats']['unfolded_short_H_links'] == 0
            checks.append(dict(route_id=route['route_id'], status='PASS', steps=len(formula),
                publication_status=route['publication_status'],publication=route['publication'],
                formula_silent_steps=sum(s['formula_silent'] for s in formula),
                initial_roots=len(full['initial_components']), displayed_roots=len(display),
                dependency_inventory_replay='PASS', independent_elements_and_formula_SMILES='PASS',
                original_graph_atom_bond_mapping='Reused from hash-matched independent source PASS'))
    absence = read_json(HERE / 'co2_n2_closed_routes.validation.json')['absent_N2_checks']
    dap = [c for c in absence if c['material'] == 'DAP-2']
    assert {c['seed'] for c in dap} == {26083101, 26083102, 26083103}
    assert all(c['status'] == 'NOT_OBSERVED' and c['checked_component_count'] == 0 for c in dap)
    index = assembly['index']
    assert index['path'] == 'INDEX.md' and sha256(OUT / index['path']) == index['sha256']
    assert (OUT / index['path']).stat().st_size == index['bytes']
    index_text = (OUT / 'INDEX.md').read_text()
    assert {link for link in re.findall(r'\]\(([^)]+)\)', index_text) if link.endswith('.md')} == expected_paths | {'../audit/README.md'}
    assert all((OUT / link).resolve().is_relative_to(PRODUCT_DIR.resolve()) and (OUT / link).exists()
               for link in re.findall(r'\]\(([^)]+)\)', index_text)
               if link not in ('assembly.validation.json', 'assembly.validation.sha256'))
    regression = AUDIT_DIR / 'regression-tests.log'
    log = regression.read_text()
    assert re.search(r'\nRan \d+ tests in ', log) and log.rstrip().endswith('OK')
    assert all(name + '.' in log for name in ('test_h2o_hcl_closed_routes',
        'test_co2_n2_closed_routes', 'test_delivery_4products', 'test_orphan_h_correction'))
    total = sum(c['steps'] for c in checks)
    assert total == assembly['steps_per_format'] == sum(len(r['steps']) for r in routes)
    assert assembly['rendered_equations'] == 2 * total
    assert assembly['route_count'] == len(checks) == 13
    assert assembly['document_count'] == 24
    ready=sum(r['publication_status']=='PASS' for r in routes)
    assert assembly['publication_ready_routes']==ready
    assert assembly['publication_status']==('PASS' if ready==len(routes) else 'NOT_READY')
    assert assembly['document_bytes'] == sum(d['bytes'] for d in assembly['documents'])
    assert [r['route_id'] for r in assembly['routes']] == [r['route_id'] for r in routes]
    for row, route in zip(assembly['routes'], routes):
        assert row['stats'] == route['stats'] and row['STEP_range'] == [1, len(route['steps'])]
        assert row['steps'] == len(route['steps']) and row['source_index'] == route['audit'].replace('.audit.', '.index.')
    # Recheck source hashes after all parsing/replay; no source file is rewritten.
    assert source_indices()[1] == evidence
    helpers = ('assemble_delivery_4products.py', 'validate_delivery_4products.py',
        'test_delivery_4products.py', 'test_h2o_hcl_closed_routes.py', 'test_co2_n2_closed_routes.py',
        'validate_h2o_hcl_closed_routes.py', 'validate_co2_n2_closed_routes.py', 'co2_n2_close_core.py',
        'orphan_h_publication.py','test_orphan_h_correction.py','lineage_paths.py',
        'verify_donor_acceptor.py', 'test_lineage_paths.py', 'cleanup_layout.py')
    result = dict(schema='four-product-delivery-validation-v1',
        status='PASS' if ready==len(routes) else 'VALIDATED_WITH_PUBLICATION_LIMITS',
        structural_validation_status='PASS',
        publication_status=assembly['publication_status'],
        publication_ready_routes=assembly['publication_ready_routes'],
        documents=24, positive_documents=22, absent_documents=2, routes=13,
        steps_per_format=total, rendered_equations=2 * total,
        formula_silent_steps_per_format=sum(c['formula_silent_steps'] for c in checks),
        document_bytes=assembly['document_bytes'], source_evidence=evidence,
        assembly_audit_sha256=sha256(AUDIT_DIR / 'assembly.audit.json'), index_sha256=index['sha256'],
        document_checks=document_checks, route_checks=checks, DAP2_N2_absence=dap,
        regression=dict(status='PASS', path='regression-tests.log', sha256=sha256(regression),
                        tests=int(re.search(r'\nRan (\d+) tests', log)[1])),
        helper_sha256={name: sha256(CODE_DIR / name) for name in helpers},
        limits=['N2 full source networks remain long; PAP-H2 has over-broad mandatory H groups. Publication NOT_READY.',
                '13 representative complete source networks, not all possible pathways.',
                'Connectivity SMILES do not assign electronic states or elementary mechanisms.'])
    path = AUDIT_DIR / 'assembly.validation.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    (AUDIT_DIR / 'assembly.validation.sha256').write_text(f'{sha256(path)}  {path.name}\n')
    print(f'STRUCTURAL PASS: 24 documents; 13 routes; {total} STEP/format; {2 * total} equations; '
          f"{result['formula_silent_steps_per_format']} formula-silent STEP/format")
    print(f"PUBLICATION: {result['publication_status']}; {ready}/{len(routes)} routes pass display gate")
    print('Validation SHA256:', sha256(path))


if __name__ == '__main__':
    main()