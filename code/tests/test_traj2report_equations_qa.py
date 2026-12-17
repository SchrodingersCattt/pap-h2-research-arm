"""Synthetic only: refreshed delivery hashes cannot conceal semantic tampering."""
import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts._lib.traj2report import equations as exporter
from scripts._lib.traj2report.core import digest
from scripts.qa import traj2report_equations as qa
from test_traj2report_equations import Graph, external, sealed_fixture


def deliver(tmp_path, graph=None, runs=('DAP-2_1',), page_size=1000):
    root = tmp_path / 'source'
    root.mkdir()
    for run in runs:
        if graph is None:
            sealed_fixture(root, run)
        else:
            with patch('test_traj2report_equations.external', return_value=graph):
                sealed_fixture(root, run)
    stage = tmp_path / 'stage-names-are-allowed'
    with patch.object(exporter, 'PAGE_SIZE', page_size):
        report = exporter.run_equations(output_root=root, staging_output_root=stage)
    return root, stage, report


@pytest.fixture
def delivery(tmp_path):
    return deliver(tmp_path)


def refresh(stage):
    path = stage / 'report.json'
    report = json.loads(path.read_text())
    for relative in list(report['files']):
        f = stage / relative
        if f.exists():
            report['files'][relative] = dict(bytes=f.stat().st_size, sha256=digest(f))
        else:
            del report['files'][relative]
    report['total_rendered_bytes'] = sum(x['bytes'] for x in report['files'].values())
    path.write_text(json.dumps(report))


def modify(stage, relative, change):
    path = stage / relative
    old = path.read_text()
    new = change(old)
    assert old != new, relative
    path.write_text(new)
    refresh(stage)


def record_change(stage, name, change):
    def transform(text):
        rows = [json.loads(line) for line in text.splitlines()]
        change(rows)
        return ''.join(qa.packed(r) + '\n' for r in rows)
    modify(stage, f'shared/DAP-2_1/{name}.jsonl', transform)


def check(delivery, **kwargs):
    root, stage, _ = delivery
    return qa.validate_delivery(delivery_root=stage, source_root=root, **kwargs)


def rejected(delivery, match):
    result = check(delivery)
    assert result['status'] == 'FAIL', result
    assert not result['passed']
    assert result['hashes_before'] and result['hashes_after'], result
    assert match in result.get('error', ''), result
    return result


def first_equation_replacement(text):
    lines = text.splitlines(keepends=True)
    index = next(i for i, line in enumerate(lines) if line.startswith('`'))
    lines[index] = '`H2O -> N2`\n'
    return ''.join(lines)


def test_complete_source_semantics_no_exporter_calls(delivery):
    root, stage, report = delivery
    before = {p: digest(p) for p in report['input_files_sha256']}
    with patch.object(exporter, 'boundary', side_effect=AssertionError('exporter must not be called')), \
         patch.object(exporter, 'plan_equations', side_effect=AssertionError('planner must not be called')):
        result = check(delivery)
    assert result['status'] == 'PASS', result
    assert result['main_documents'] == 24 and result['final_members'] == 1
    assert result['runs'][0]['events'] == 3 and result['runs'][0]['hydrogen'] == 2
    assert before == {p: digest(p) for p in before}
    assert json.loads((stage / 'semantic-validation.json').read_text()) == result


@pytest.mark.parametrize('relative', [
    'formula/DAP-2_H2O.md', 'smiles/DAP-2_H2O.md',
    'shared/DAP-2_1/formula/net-000001.md', 'shared/DAP-2_1/smiles/net-000001.md',
    'shared/DAP-2_1/formula/event-000001.md', 'shared/DAP-2_1/smiles/event-000001.md',
])
def test_all_equation_surfaces_checked_after_hash_refresh(delivery, relative):
    modify(delivery[1], relative, first_equation_replacement)
    rejected(delivery, 'equation')


def test_dropped_coproduct_even_when_both_views_and_json_agree(delivery):
    stage = delivery[1]
    path = stage / 'shared/DAP-2_1/boundaries.jsonl'
    obj = json.loads(path.read_text())
    dropped = obj['after'][-1]
    components = {r['id']: r for r in qa.jsonl(stage / 'shared/DAP-2_1/components.jsonl')}
    old_formula, old_smiles = obj['formula_equation'], obj['reaction_smiles']
    obj['after'].remove(dropped)
    after = [components[c] for c in obj['after']]
    obj['formula_equation'] = old_formula.split(' -> ')[0] + ' -> ' + ' + '.join(sorted(c['formula'] for c in after))
    obj['reaction_smiles'] = old_smiles.split('>>')[0] + '>>' + '.'.join(c['graph'] for c in after)
    path.write_text(qa.packed(obj) + '\n')
    for view, old, new in [('formula', old_formula, obj['formula_equation']), ('smiles', old_smiles, obj['reaction_smiles'])]:
        for p in (stage / view / 'DAP-2_H2O.md', stage / f'shared/DAP-2_1/{view}/net-000001.md'):
            p.write_text(p.read_text().replace(old, new))
    refresh(stage)
    rejected(delivery, 'source boundary')


@pytest.mark.parametrize('field,value', [('before', [2]), ('after', [1]),
    ('internal_occurrences', []), ('member_mask', '0x0'), ('product_mask', 8),
    ('prerequisites', ['DAP-2_1-net999']), ('raw_events', [1, 3])])
def test_boundary_identity_masks_prerequisites_and_event_membership(delivery, field, value):
    record_change(delivery[1], 'boundaries', lambda rows: rows[0].update({field: value}))
    rejected(delivery, 'source boundary')


def test_swapped_same_formula_cid_detected(delivery):
    # Both H occurrences have the same formula and graph, but different atoms.
    def change(rows):
        a = rows[0]['after']
        rows[0]['after'] = [8 if c == 5 else c for c in a]
    record_change(delivery[1], 'events', change)
    rejected(delivery, 'raw source witness')


def test_missing_member_even_with_matching_lower_report_total(delivery):
    stage = delivery[1]
    modify(stage, 'shared/DAP-2_1/members.jsonl', lambda text: '')
    report = json.loads((stage / 'report.json').read_text())
    report['final_members'] = 0
    report['runs'][0]['final_members'] = 0
    (stage / 'report.json').write_text(json.dumps(report))
    rejected(delivery, 'member record/page coverage')


def test_missing_main_member(delivery):
    modify(delivery[1], 'formula/DAP-2_H2O.md',
           lambda text: text[:text.index('### 最终成员 ')] + text[text.index('<!-- inventory -->'):])
    rejected(delivery, 'member/equation sequence')


def test_member_event_to_net_is_recomputed(delivery):
    record_change(delivery[1], 'members', lambda rows: rows[0]['event_to_net'].update({'1': 'DAP-2_1-net2'}))
    rejected(delivery, 'event_to_net mapping')


def test_member_case_checked_against_generation_bank(delivery):
    record_change(delivery[1], 'members', lambda rows: rows[0]['case'].update(final_birth=99))
    rejected(delivery, 'generation source')


def test_component_graph_and_atoms_checked_against_source(delivery):
    record_change(delivery[1], 'components', lambda rows: rows[0].update(graph='[Xe]', atoms=[999]))
    rejected(delivery, 'component graph/atoms/bonds')


def test_raw_source_row_not_just_equation(delivery):
    record_change(delivery[1], 'events', lambda rows: rows[0]['source_row'].__setitem__(4, '[999]'))
    rejected(delivery, 'raw source witness')


def test_missing_known_h_endpoint(delivery):
    record_change(delivery[1], 'hydrogen', lambda rows: rows[0].update(consumer=None, classification='CENSORED'))
    rejected(delivery, 'H source evidence')


def test_missing_h_page(delivery):
    (delivery[1] / 'shared/DAP-2_1/smiles/h-000001.md').unlink()
    refresh(delivery[1])
    rejected(delivery, 'missing h page')


def test_missing_dependency_link(delivery):
    modify(delivery[1], 'shared/DAP-2_1/formula/net-000001.md',
           lambda text: text.replace('全部原始子步骤：', '丢失依赖：'))
    rejected(delivery, 'dependencies')


def test_wrong_chinese_heading(delivery):
    modify(delivery[1], 'formula/DAP-2_H2O.md', lambda text: text.replace('# DAP-2 · H2O', '# DAP-2 · N2', 1))
    rejected(delivery, 'Chinese heading')


def test_inventory_counts_live_finals_not_transient_entries(delivery):
    modify(delivery[1], 'formula/DAP-2_H2O.md', lambda text: text.replace('最终库存：1', '最终库存：999'))
    rejected(delivery, 'final inventory')


def test_broken_crossfile_anchor(delivery):
    # Preamble links are checked even when they are not equation dependencies.
    stage = delivery[1]
    report = json.loads((stage / 'report.json').read_text())
    old = report['limitations']
    new = old + ' [审计](../shared/DAP-2_1/formula/net-000001.md#missing)'
    for relative in report['main_documents']:
        p = stage / relative
        p.write_text(p.read_text().replace(old, new))
    report['limitations'] = new
    (stage / 'report.json').write_text(json.dumps(report))
    refresh(stage)
    rejected(delivery, 'missing link anchor')


def test_hash_guard_without_refresh(delivery):
    path = delivery[1] / 'formula/DAP-2_H2O.md'
    path.write_text(path.read_text() + 'tamper')
    result = check(delivery)
    assert not result['passed'] and not result['hashes_before'] and not result['hashes_after']


def test_after_hash_guard_detects_concurrent_change(delivery):
    original = qa.check_main_inventory

    def mutate(*args):
        result = original(*args)
        with (delivery[1] / 'formula/DAP-2_H2O.md').open('a') as f:
            f.write('changed during check')
        return result

    with patch.object(qa, 'check_main_inventory', side_effect=mutate):
        result = check(delivery)
    assert result['hashes_before'] and not result['hashes_after'] and not result['passed']


def test_no_report_does_not_read_or_poll_source(tmp_path):
    stage = tmp_path / 'production-incomplete'
    stage.mkdir()
    with patch.object(qa, 'read_db', side_effect=AssertionError('must not load source')):
        with pytest.raises(ValueError, match='report.json absent'):
            qa.validate_delivery(delivery_root=stage, source_root=tmp_path / 'absent')
    assert list(stage.iterdir()) == []


def test_diagnostic_report_is_not_a_delivery(delivery):
    stage = delivery[1]
    p = stage / 'report.json'
    report = json.loads(p.read_text()); report['status'] = 'DIAGNOSTIC_NOT_DELIVERED'
    p.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='not a COMPLETE'):
        check(delivery)
    assert not (stage / 'semantic-validation.json').exists()


def test_output_exclusive_and_protected(delivery):
    with pytest.raises(ValueError, match='already exists'):
        check(delivery, output=delivery[1] / 'report.json')
    with pytest.raises(ValueError, match='source-root'):
        check(delivery, output=delivery[0] / 'new.json')
    assert check(delivery)['passed']
    with pytest.raises(ValueError, match='already exists'):
        check(delivery)
    assert check(delivery, output=delivery[1] / 'semantic-validation-second.json')['passed']


def test_explicit_new_output_and_cli(delivery, tmp_path):
    output = tmp_path / 'acceptance.json'
    assert qa.main(['--delivery-root', str(delivery[1]), '--source-root', str(delivery[0]),
                    '--output', str(output), '--workers', '1']) == 0
    assert json.loads(output.read_text())['passed']
    assert not (delivery[1] / 'semantic-validation.json').exists()


def test_explicit_generation_path_not_guessed(delivery):
    root, stage, report = delivery
    old = root / 'runtime/chemical/DAP-2_1.generation.sqlite'
    new = root / 'renamed-approved-bank.sqlite'
    old.rename(new)
    approval = root / 'chemical/validation.json'
    validation = json.loads(approval.read_text())
    validation['runs'][0]['output'] = str(new)
    approval.write_text(json.dumps(validation))
    report['input_files_sha256'][str(new)] = report['input_files_sha256'].pop(str(old))
    report['input_files_sha256'][str(approval)] = digest(approval)
    (stage / 'report.json').write_text(json.dumps(report))
    result = check(delivery)
    assert result['passed'], result


def test_explicit_source_path_must_be_report_bound(delivery):
    root, stage, report = delivery
    del report['input_files_sha256'][str(root / 'runtime/DAP-2_1.sqlite')]
    (stage / 'report.json').write_text(json.dumps(report))
    rejected(delivery, 'metadata path not in report')


def test_source_missing_dependency_independently_detected(delivery):
    root, stage, report = delivery
    source = root / 'runtime/DAP-2_1.sqlite'
    with sqlite3.connect(source) as db:
        db.execute("update events set parents='[]' where id=3")
    # Rebind physical hashes, leaving generation cases intact: source replay,
    # not a string/hash match, must detect the broken producer dependency.
    approval = root / 'chemical/validation.json'
    validation = json.loads(approval.read_text())
    validation['runs'][0]['source_files'][str(source)] = digest(source)
    approval.write_text(json.dumps(validation))
    report['input_files_sha256'][str(source)] = digest(source)
    report['input_files_sha256'][str(approval)] = digest(approval)
    (stage / 'report.json').write_text(json.dumps(report))
    rejected(delivery, 'source dependencies')


def test_external_prerequisite_and_censored_graphs(tmp_path):
    for censored in (False, True):
        path = tmp_path / str(censored); path.mkdir()
        item = deliver(path, external(censored=censored), page_size=1)
        result = check(item)
        assert result['passed'], result
        if censored:
            assert result['runs'][0]['nets'] == 1
        else:
            assert result['runs'][0]['nets'] == 2


def test_two_finals_exact_asymmetric_sequences_and_pagination(tmp_path):
    g = external(overlap=True)
    chlorine = json.loads(g.events[1][3])[1]
    amine = json.loads(g.events[3][3])[0]
    g.event([chlorine, amine], [((3, 4), ((3, 4, 1),)), ((5, 6), ((5, 6, 1),))])
    item = deliver(tmp_path, g, page_size=1)
    result = check(item)
    assert result['passed'] and result['final_members'] == 2, result
    assert result['runs'][0]['nets'] == 2


def test_same_formula_multiplicity_not_cancelled_and_initial_stock(tmp_path):
    g = Graph({0: 'O', 1: 'H', 2: 'H', 3: 'O', 4: 'H', 5: 'H', 6: 'Cl'})
    a = g.compound((0, 1, 2), ((0, 1, 1), (0, 2, 1)))
    b = g.compound((3, 4, 5), ((3, 4, 1), (3, 5, 1)))
    g.compound((6,))
    initial = tmp_path / 'initial'; initial.mkdir()
    result = check(deliver(initial, g))
    assert result['passed'] and result['final_members'] == 2, result
    g.event([a, b], [((0, 1, 4), ((0, 1, 1), (0, 4, 1))), ((3, 2, 5), ((3, 2, 1), (3, 5, 1)))])
    exchange = tmp_path / 'exchange'; exchange.mkdir()
    item = deliver(exchange, g)
    result = check(item)
    assert result['passed'], result
    text = (item[1] / 'formula/DAP-2_H2O.md').read_text()
    assert text.count('`2 H2O -> 2 H2O`') == 2


def test_nine_runs_spawn_and_all_24_documents(tmp_path):
    item = deliver(tmp_path, runs=tuple(f'{m}_{i}' for m in qa.MATERIALS for i in (1, 2, 3)), page_size=1)
    result = check(item, workers=3)
    assert result['passed'], result
    assert len(result['runs']) == 9 and result['main_documents'] == 24 and result['final_members'] == 9


def test_inline_smiles_is_not_a_link_and_long_scan_is_monotone():
    assert list(qa.links('`[C](O)](not-a-link)` [yes](page.md#anchor)')) == ['page.md#anchor']
    text = '`' + ('[H](N)](x)' * 100000) + '` [yes](page.md)'
    assert list(qa.links(text)) == ['page.md']
    with pytest.raises(ValueError, match='unterminated'):
        list(qa.links('](' * 100000))


def test_atom_and_element_balances_are_independent_of_display(tmp_path):
    g = external(overlap=True)
    with g.db() as db:
        s = qa.Source(db, 20)
        row = list(s.rows[3]); row[2] = '[0,1,99]'; row[3] = '[]'
        s.rows[3] = tuple(row)
        with pytest.raises(ValueError, match='atom inventory'):
            s.boundary([1])
    with g.db() as db:
        s = qa.Source(db, 20)
        row = list(s.rows[3]); row[4] = 'N2'; s.rows[3] = tuple(row)
        with pytest.raises(ValueError, match='element inventory'):
            s.boundary([1])


def test_co2_n2_hcl_member_reading_surfaces(tmp_path):
    g = Graph({0: 'C', 1: 'O', 2: 'O', 3: 'N', 4: 'N', 5: 'H', 6: 'Cl'})
    for atoms, bonds in [((0, 1, 2), ((0, 1, 2), (0, 2, 2))),
                         ((3, 4), ((3, 4, 3),)), ((5, 6), ((5, 6, 1),))]:
        before = g.compound(atoms, bonds)
        g.event([before], [(atoms, bonds)])
    item = deliver(tmp_path, g, page_size=1)
    result = check(item)
    assert result['passed'] and result['final_members'] == 3, result
    assert result['runs'][0]['counts'] == {'CO2': 1, 'N2': 1, 'HCl': 1}


def test_nonempty_source_wal_readonly_preserved(tmp_path):
    root = tmp_path / 'source'; root.mkdir()
    _, writer = sealed_fixture(root, wal=True)
    try:
        stage = tmp_path / 'stage'
        report = exporter.run_equations(output_root=root, staging_output_root=stage)
        wal = root / 'runtime/DAP-2_1.sqlite-wal'
        before = digest(wal)
        result = check((root, stage, report))
        assert result['passed'], result
        assert digest(wal) == before
    finally:
        writer.close()


def test_stale_extra_anchor_and_unlisted_page_rejected(delivery):
    stage = delivery[1]
    path = stage / 'shared/DAP-2_1/formula/net-000001.md'
    modify(stage, str(path.relative_to(stage)), lambda text: text + '<a id="stale-net999"></a>\n')
    rejected(delivery, 'extra section')


def test_main_equation_order_and_multiplicity_exact(tmp_path):
    item = deliver(tmp_path, external(), page_size=1)
    stage = item[1]
    # The unprojected fixture has one main generation NET; duplicating its
    # equation is wrong even though the equation itself remains source-valid.
    def duplicate(text):
        lines = text.splitlines(keepends=True)
        index = next(i for i, line in enumerate(lines) if line.startswith('`'))
        lines.insert(index, lines[index])
        return ''.join(lines)
    modify(stage, 'formula/DAP-2_H2O.md', duplicate)
    rejected(item, 'member/equation sequence')


def test_unknown_json_is_not_exempted_as_qa(delivery):
    (delivery[1] / 'unlisted.json').write_text('{}')
    rejected(delivery, 'physical delivery file coverage')