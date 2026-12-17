"""Synthetic source-bound tests; refreshed output hashes do not prove semantics."""
import json
import re
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts._lib.traj2report import equations as eq, publish as pub, reaction_report as rr
from scripts._lib.traj2report.core import digest
from scripts.qa import traj2report_equations as old_qa
from scripts.qa import traj2report_reactions as qa
from test_traj2report_equations import Graph, external, intervening, sealed_fixture
from test_traj2report_reaction_report import co2_paths, water_exchange


def deliver(tmp_path, graph=None, cases=None, runs=('DAP-2_1',)):
    root, stage = tmp_path / 'source', tmp_path / 'delivery'
    root.mkdir()
    if graph is not None:
        # The upstream fixture writes a seven-atom typing frame. Add inert stock
        # rather than mocking the validator's physical source/typing checks.
        while len(graph.symbols) < 7:
            atom = len(graph.symbols)
            graph.symbols[atom] = 'N'
            graph.compound((atom,))
        if cases is None:
            cases = graph.cases()
        for case in cases:
            if not case['source_dag_root']:
                case['witness'] = [dict(event=0, before=[], after=[case['component']], disposition='initial')]
    for run in runs:
        if graph is None:
            sealed_fixture(root, run)
        else:
            with patch('test_traj2report_equations.external', return_value=graph), patch.object(graph, 'cases', return_value=cases):
                sealed_fixture(root, run)
    # Old protected README/export audit are intentionally not part of this API.
    (root / 'README.md').unlink()
    (root / 'export.audit.json').unlink()
    report = rr.run_report(output_root=root, staging_output_root=stage)
    return root, stage, report


@pytest.fixture
def delivery(tmp_path):
    return deliver(tmp_path)


def refresh(stage):
    path = stage / 'report.json'
    report = json.loads(path.read_text())
    for relative in list(report['files']):
        p = stage / relative
        if p.exists():
            report['files'][relative] = dict(bytes=p.stat().st_size, sha256=digest(p))
        else:
            del report['files'][relative]
    report['total_bytes'] = sum(x['bytes'] for x in report['files'].values())
    path.write_text(json.dumps(report))


def modify(stage, relative, transform):
    path = stage / relative
    before = path.read_text()
    after = transform(before)
    assert before != after
    path.write_text(after)
    refresh(stage)


def sql_change(stage, sql, parameters=()):
    with sqlite3.connect(stage / 'evidence/DAP-2_1.sqlite') as db:
        db.execute(sql, parameters)
    refresh(stage)


def check(item, **kwargs):
    root, stage, _ = item
    return qa.validate_delivery(delivery_root=stage, source_root=root, **kwargs)


def rejected(item, match, hashes=True):
    result = check(item)
    assert not result['passed'] and result['status'] == 'FAIL', result
    assert match in result.get('error', ''), result
    if hashes:
        assert result['hashes_before'] and result['hashes_after'], result
    return result


def test_source_semantics_no_generator_or_old_reader_calls(delivery):
    before = {p: digest(p) for p in delivery[2]['input_files_sha256']}
    with patch.object(rr, 'normalize_reaction', side_effect=AssertionError('generator normalization')), \
         patch.object(rr, '_populate', side_effect=AssertionError('generator replay')), \
         patch.object(rr, 'validate_evidence', side_effect=AssertionError('generator validation')), \
         patch.object(rr, 'render', side_effect=AssertionError('generator renderer')), \
         patch.object(eq, 'plan_equations', side_effect=AssertionError('generator planner')), \
         patch.object(eq, 'boundary', side_effect=AssertionError('generator boundary')), \
         patch.object(old_qa, 'validate_delivery', side_effect=AssertionError('old MD validator')), \
         patch.object(old_qa.RunCheck, 'main_documents', side_effect=AssertionError('old reader')):
        result = check(delivery)
    assert result['passed'], result
    assert result['main_documents'] == 24 and result['final_members'] == 1
    assert result['runs'][0]['source_events'] == 3
    assert result['rendered_equations'] > 0
    assert before == {p: digest(p) for p in before}
    assert json.loads((delivery[1] / 'semantic-validation.json').read_text()) == result
    assert 'not a second replay' in result['evidence_level']


def test_independent_counter_cancellation_isomers_coefficients_and_direction():
    a, b = ('[C][C][O]', 'C2O'), ('[C][O][C]', 'C2O')
    forward = qa.normalize([a, a, b], [b, b, b])
    assert forward['before'][0]['coefficient'] == forward['after'][0]['coefficient'] == 2
    assert forward['before'][0]['id'] != forward['after'][0]['id']
    assert forward['id'] != qa.normalize([b, b, b], [a, a, b])['id']
    assert qa.normalize([a], [('[O][C][C]', 'C2O')]) is None
    assert qa.normalize([a, b], [b, a]) is None
    o, oo = ('[O]', 'O'), ('[O][O]', 'O2')
    assert qa.normalize([o, o, a], [oo, a])['before'][0]['coefficient'] == 2
    with pytest.raises(ValueError, match='graph/formula'):
        qa.normalize([('[O]', 'H2O')], [o])


def branched_nitrogen():
    """Two N anchors converge; raw 1,2,3,4 differs from quotient FIFO 1,3,2,4."""
    g = Graph({0: 'N', 1: 'N', 2: 'O', 3: 'N', 4: 'Cl'})
    left = g.compound((0, 1), ((0, 1, 1),))
    oxygen = g.compound((2,))
    right = g.compound((3, 4), ((3, 4, 1),))
    nitrogen, _ = g.event([left], [((0,), ()), ((1,), ())])
    intermediate, = g.event([nitrogen, oxygen], [((0, 2), ((0, 2, 1),))])
    other, _ = g.event([right], [((3,), ()), ((4,), ())])
    g.event([intermediate, other], [((0, 3), ((0, 3, 1),)), ((2,), ())])
    return g


def test_branch_path_uses_raw_first_appearance_not_net_id(tmp_path):
    g = branched_nitrogen()
    with g.db() as db:
        assert qa.Source(db, 20).groups() == [[1], [3], [2], [4]]
    assert not g.hrows()  # No H contraction can explain away the order difference.
    item = deliver(tmp_path, g)
    result = check(item)
    assert result['passed'], result
    with sqlite3.connect(item[1] / 'evidence/DAP-2_1.sqlite') as db:
        main, refs, mapping, case = db.execute(
            'SELECT mainsequence,generation_nets,witness_nets,case_json FROM members').fetchone()
    assert json.loads(refs) == json.loads(mapping) == [1, 3, 2, 4]
    assert [w['event'] for w in json.loads(case)['witness']] == [1, 2, 3, 4]
    # Concrete chemistry expectations do not call the builder's path/normalizer.
    expected = [
        qa.normalize([('[N][N]', 'N2')], [('[N]', 'N'), ('[N]', 'N')]),
        qa.normalize([('[N]', 'N'), ('[O]', 'O')], [('[N][O]', 'NO')]),
        qa.normalize([('[N][Cl]', 'ClN')], [('[N]', 'N'), ('[Cl]', 'Cl')]),
        qa.normalize([('[N][O]', 'NO'), ('[N]', 'N')], [('[N][N]', 'N2'), ('[O]', 'O')]),
    ]
    assert json.loads(main) == [r['id'] for r in expected]


def test_witness_first_appearance_unique_per_phase():
    # A repeated anchor event/NET is not a second reaction within a phase;
    # the same NET across first generation must still occur in both phases.
    assert qa.witness_refs([None, 1, 1, 3, 2, 4, 3, 2, 3, 4], 5) == [
        [1, 3, 2, 4], [3, 2, 4]]
    assert qa.witness_refs([None], 0) == [[], []]


def test_self_consistent_sorted_branch_projection_is_rejected(tmp_path):
    item = deliver(tmp_path, branched_nitrogen())
    with sqlite3.connect(item[1] / 'evidence/DAP-2_1.sqlite') as db:
        main = [r[0] for r in db.execute('SELECT reaction FROM netinstances ORDER BY id')]
        pid = qa.canonical_id('P', ['N2', main, []])
        db.execute('UPDATE members SET generation_nets=?,mainsequence=?,path_group=?',
                   ('[1,2,3,4]', qa.packed(main), pid))
        db.execute('UPDATE path_groups SET id=?,mainsequence=?', (pid, qa.packed(main)))
    # Even internally consistent groups/pages and refreshed hashes cannot turn
    # quotient FIFO order into the original source witness chronology.
    for relative in item[2]['files']:
        if not relative.startswith('evidence/'):
            (item[1] / relative).unlink()
    rr.render(item[1], item[2]['runs'])
    refresh(item[1])
    rejected(item, 'full member generation witness')


def test_source_witness_interval_oracle_with_duplicate_anchors_and_gaps():
    # Nonconsecutive event IDs and an initial marker expose event-ID/position
    # confusion. Repeated anchor observations count as separate witness entries.
    events = [0, 10, 10, 20, 30, 40, 50, 60, 70]
    owner = {10: 0, 20: 2, 30: 1, 40: 0, 50: 2, 60: 0, 70: 3}
    assert qa.witness_metadata(events, owner) == dict(
        display_order='first_raw_witness_appearance_per_phase',
        position_basis='zero_based_full_case_witness', linear_chemical_sequence=False,
        net_witness_intervals={
            '1': dict(min_position=1, max_position=7, witness_count=4,
                      noncontiguous=True, interleaving_gaps=[[3, 4], [6, 6]]),
            '3': dict(min_position=3, max_position=6, witness_count=2,
                      noncontiguous=True, interleaving_gaps=[[4, 5]]),
            '2': dict(min_position=4, max_position=4, witness_count=1,
                      noncontiguous=False, interleaving_gaps=[]),
            '4': dict(min_position=8, max_position=8, witness_count=1,
                      noncontiguous=False, interleaving_gaps=[]),
        })
    assert qa.witness_metadata([0], {})['net_witness_intervals'] == {}


def test_source_bound_interleaving_intervals(tmp_path):
    g = Graph({0: 'N', 1: 'H', 2: 'N', 3: 'Cl'})
    donor = g.compound((0, 1), ((0, 1, 1),))
    other = g.compound((2, 3), ((2, 3, 1),))
    n, h = g.event([donor], [((0,), ()), ((1,), ())])
    other, _ = g.event([other], [((2,), ()), ((3,), ())])
    restored, = g.event([n, h], [((0, 1), ((0, 1, 1),))])
    g.event([restored, other], [((0, 2), ((0, 2, 1),)), ((1,), ())])
    with g.db() as db:
        assert qa.Source(db, 20).groups() == [[1, 3], [2], [4]]
    item = deliver(tmp_path, g)
    result = check(item)
    assert result['passed'], result
    with sqlite3.connect(item[1] / 'evidence/DAP-2_1.sqlite') as db:
        marks = json.loads(db.execute('SELECT milestones FROM members').fetchone()[0])
    assert marks['net_witness_intervals']['1'] == dict(
        min_position=0, max_position=2, witness_count=2,
        noncontiguous=True, interleaving_gaps=[[1, 1]])


@pytest.mark.parametrize('key,value', [
    ('display_order', 'sorted_net_ids'), ('position_basis', 'event_id'),
    ('linear_chemical_sequence', True), ('linear_chemical_sequence', 0),
    ('net_witness_intervals', {}), ('net_witness_intervals', []),
])
def test_interval_metadata_values_checked_against_source(delivery, key, value):
    with sqlite3.connect(delivery[1] / 'evidence/DAP-2_1.sqlite') as db:
        marks = json.loads(db.execute('SELECT milestones FROM members').fetchone()[0])
    marks[key] = value
    sql_change(delivery[1], 'UPDATE members SET milestones=?', (qa.packed(marks),))
    rejected(delivery, 'full member generation witness')


@pytest.mark.parametrize('key,value', [
    ('min_position', 1), ('max_position', 7), ('witness_count', 2),
    ('noncontiguous', True), ('noncontiguous', 0), ('interleaving_gaps', [[1, 2]]),
    ('unapproved_nested_key', []),
])
def test_nested_interval_fields_failclosed(delivery, key, value):
    with sqlite3.connect(delivery[1] / 'evidence/DAP-2_1.sqlite') as db:
        marks = json.loads(db.execute('SELECT milestones FROM members').fetchone()[0])
    interval = next(iter(marks['net_witness_intervals'].values()))
    interval[key] = value
    sql_change(delivery[1], 'UPDATE members SET milestones=?', (qa.packed(marks),))
    rejected(delivery, 'full member generation witness')


def test_core_milestones_still_supported_without_optional_intervals(delivery):
    with sqlite3.connect(delivery[1] / 'evidence/DAP-2_1.sqlite') as db:
        marks = json.loads(db.execute('SELECT milestones FROM members').fetchone()[0])
    for key in ('display_order', 'position_basis', 'linear_chemical_sequence', 'net_witness_intervals'):
        marks.pop(key)
    sql_change(delivery[1], 'UPDATE members SET milestones=?', (qa.packed(marks),))
    result = check(delivery)
    assert result['passed'], result


def test_unknown_milestones_failclosed(delivery):
    with sqlite3.connect(delivery[1] / 'evidence/DAP-2_1.sqlite') as db:
        marks = json.loads(db.execute('SELECT milestones FROM members').fetchone()[0])
    marks['unapproved_interval_metadata'] = []
    sql_change(delivery[1], 'UPDATE members SET milestones=?', (qa.packed(marks),))
    rejected(delivery, 'full member generation witness')


def test_display_refresh_metadata_does_not_require_original_builder_hash(delivery):
    path = delivery[1] / 'report.json'
    report = json.loads(path.read_text())
    report['exporter_sha256'] = '0' * 64
    report['display_refresh'] = dict(schema=qa.SCHEMA, previous_exporter_sha256='1' * 64,
                                   refreshed_at='2000-01-01T00:00:00Z')
    path.write_text(json.dumps(report))
    result = check(delivery)
    assert result['passed'], result


@pytest.fixture
def refreshed_delivery(delivery, tmp_path):
    root, stage, report = delivery
    legacy = report['limitations'].replace(qa.PATH_LIMIT, qa.LEGACY_PATH_LIMIT)
    assert legacy != report['limitations']
    sql_change(stage, "UPDATE metadata SET value=? WHERE id='limitations'", (qa.packed(legacy),))
    path = stage / 'report.json'
    report = json.loads(path.read_text())
    report.update(limitations=legacy, exporter_sha256='0' * 64)
    path.write_text(json.dumps(report))
    fresh = tmp_path / 'refreshed'
    new = rr.refresh_display(refresh_input=stage, staging_output_root=fresh)
    return root, fresh, new


def test_fresh_display_keeps_original_metadata_but_checks_source(refreshed_delivery):
    root, stage, report = refreshed_delivery
    assert report['refresh']['exporter_file_hash_changed'] is True
    assert report['refresh']['initial_input_snapshot_rechecked'] is False
    with sqlite3.connect(stage / 'evidence/DAP-2_1.sqlite') as db:
        assert qa.LEGACY_PATH_LIMIT in qa.metadata(db)['limitations']
    result = check(refreshed_delivery)
    assert result['passed'], result


def test_refresh_provenance_does_not_approve_wrong_source_graph(refreshed_delivery):
    sql_change(refreshed_delivery[1], "UPDATE events SET parents='[]' WHERE id=3")
    rejected(refreshed_delivery, 'raw source boundary')


@pytest.mark.parametrize('key,value', [
    ('exporter_file_hash_changed', False), ('exporter_file_hash_changed', 1),
    ('initial_input_snapshot_rechecked', True), ('initial_input_snapshot_rechecked', 0),
    ('kind', 'scientifically_approved'), ('exporter_sha256', '1' * 64),
    ('source_worker_code_sha256', '0' * 64), ('display_revision', 'macro_execution_order'),
])
def test_refresh_provenance_flags_failclosed(refreshed_delivery, key, value):
    path = refreshed_delivery[1] / 'report.json'
    report = json.loads(path.read_text())
    report['refresh'][key] = value
    path.write_text(json.dumps(report))
    rejected(refreshed_delivery, 'refresh', hashes=False)


@pytest.mark.parametrize('value', [False, 'true', 1])
def test_input_provenance_flag_must_be_boolean_true(delivery, value):
    path = delivery[1] / 'report.json'
    report = json.loads(path.read_text())
    report['inputs_unchanged'] = value
    path.write_text(json.dumps(report))
    rejected(delivery, 'generator input mutation', hashes=False)


@pytest.mark.parametrize('sql', [
    'UPDATE reactions SET net_count=net_count+1',
    'UPDATE reactions SET raw_count=raw_count+1',
    'UPDATE reactions SET before_terms=after_terms,after_terms=before_terms',
    "UPDATE reactions SET before_terms='[]'",
    "UPDATE reactions SET id='Rforged' WHERE id=(SELECT id FROM reactions LIMIT 1)",
    "UPDATE events SET reaction=NULL WHERE id=1",
    "UPDATE events SET parents='[]' WHERE id=3",
    "UPDATE events SET before_ids='[2]' WHERE id=1",
    "UPDATE netinstances SET before_ids='[1]'",
    "UPDATE netinstances SET after_ids='[3]'",
    "UPDATE netinstances SET internal='[]'",
    "UPDATE netinstances SET membermask='0x0'",
    "UPDATE netinstances SET parents='[999]'",
    "UPDATE netinstances SET raw_events='[1,3]'",
    "UPDATE netinstances SET h_refs='[]'",
    "UPDATE netinstances SET flags='[\"MULTISITE_OBSERVED\"]'",
    'UPDATE reaction_products SET net_count=7',
    'UPDATE reaction_products SET raw_count=7',
    "UPDATE roots SET membermask='0x0'",
    "UPDATE members SET witness_nets='[]'",
    "UPDATE members SET generation_nets='[]'",
    "UPDATE members SET postgeneration_nets='[999]'",
    "UPDATE members SET milestones='{}'",
    "UPDATE members SET case_json='{}'",
    "UPDATE path_groups SET mainsequence='[]'",
    'DELETE FROM members',
    'DELETE FROM sources WHERE id=0',
    'DELETE FROM hydrogen_flow',
    "UPDATE species SET graph='[Xe]' WHERE id=(SELECT species FROM components WHERE id=1)",
    "UPDATE species SET formula='N2' WHERE id=(SELECT species FROM components WHERE id=1)",
    'UPDATE components SET species=(SELECT species FROM components WHERE id=2) WHERE id=1',
    "UPDATE components SET atoms='[999]' WHERE id=1",
])
def test_all_typed_tables_checked_against_source_after_hash_refresh(delivery, sql):
    sql_change(delivery[1], sql)
    rejected(delivery, '')


def test_reaction_coefficient_tamper(delivery):
    with sqlite3.connect(delivery[1] / 'evidence/DAP-2_1.sqlite') as db:
        rid, text = db.execute('SELECT id,before_terms FROM reactions LIMIT 1').fetchone()
    terms = json.loads(text)
    terms[0][1] += 1
    sql_change(delivery[1], 'UPDATE reactions SET before_terms=? WHERE id=?', (qa.packed(terms), rid))
    rejected(delivery, 'normalized reactions')


@pytest.mark.parametrize('relative', [
    'formula/DAP-2_H2O.md', 'smiles/DAP-2_H2O.md',
    'catalog/DAP-2-reactions-000001.md', 'paths/DAP-2_H2O-000001.md',
])
@pytest.mark.parametrize('kind', ['coefficient', 'direction', 'missing_cofactor', 'species_link', 'duplicate'])
def test_every_rendered_term_checked(delivery, relative, kind):
    def change(text):
        lines = text.splitlines(keepends=True)
        index = next(i for i, line in enumerate(lines) if ' → ' in line)
        line = lines[index]
        if kind == 'coefficient':
            line = line.replace('`', '2 `', 1)
        elif kind == 'direction':
            line = line.replace(' → ', ' ← ')
        elif kind == 'missing_cofactor':
            line = re.sub(r' \+ (?:\d+ )?`[^`]+` \[S[^]]+\]\([^)]*\)', '', line, count=1)
        elif kind == 'species_link':
            # A valid anchor of the wrong species is still invalid chemistry.
            ids = re.findall(r'\[S[0-9a-f]+\]\([^)]*\)', line)
            line = line.replace(ids[0], ids[-1], 1)
        else:
            line += line
        lines[index] = line
        return ''.join(lines)
    modify(delivery[1], relative, change)
    rejected(delivery, 'rendered equation')


def test_canonical_jsonl_checked(delivery):
    def change(text):
        rows = [json.loads(x) for x in text.splitlines()]
        rows[0]['before'][0]['coefficient'] += 1
        return ''.join(json.dumps(r) + '\n' for r in rows)
    modify(delivery[1], 'catalog/DAP-2-reactions.jsonl', change)
    rejected(delivery, 'canonical reactions JSONL')


@pytest.mark.parametrize('relative,old,new', [
    ('formula/DAP-2_H2O.md', '最终成员数：1', '最终成员数：8'),
    ('smiles/DAP-2_H2O.md', '整合 NET 频次：**1**', '整合 NET 频次：**3**'),
    ('formula/DAP-2_N2.md', '最终成员数：0', '最终成员数：未运行'),
    ('formula/PAP-2_N2.md', '最终成员数：未运行', '最终成员数：0'),
    ('catalog/DAP-2-reactions-000001.md', '全运行 raw 次数：1', '全运行 raw 次数：8'),
    ('paths/DAP-2_H2O-000001.md', 'members.id=0', 'members.id=1'),
    ('README.md', '| DAP-2 | H2O | 1 | 1 | 1 |', '| DAP-2 | H2O | 1 | 7 | 1 |'),
])
def test_counts_empty_inventory_and_member_links(delivery, relative, old, new):
    modify(delivery[1], relative, lambda text: text.replace(old, new, 1))
    rejected(delivery, 'rendered equation')


def test_missing_member_link(delivery):
    modify(delivery[1], 'paths/DAP-2_H2O-000001.md',
           lambda text: re.sub(r'^- \[DAP-2_1/C.*\n', '', text, flags=re.M))
    rejected(delivery, 'rendered equation')


def test_missing_path_page(delivery):
    (delivery[1] / 'paths/DAP-2_H2O-000001.md').unlink()
    refresh(delivery[1])
    rejected(delivery, 'missing page')


def test_wrong_species_catalog_label(delivery):
    modify(delivery[1], 'catalog/DAP-2-species-000001.md', lambda t: t.replace('`', '`Xe', 1))
    rejected(delivery, 'rendered equation')


def test_broken_arbitrary_link(delivery):
    modify(delivery[1], 'README.md', lambda t: t + '\n[bad](catalog/DAP-2-species-000001.md#missing)\n')
    rejected(delivery, 'missing link anchor')


def test_post_generation_equation_not_just_labels(tmp_path):
    g, cases = co2_paths([5])
    item = deliver(tmp_path, g, cases)
    relative = 'paths/DAP-2_CO2-000001.md'
    def change(text):
        start, post = text.split('<details>', 1)
        lines = post.splitlines(keepends=True)
        index = next(i for i, line in enumerate(lines) if line.startswith('4. '))
        lines[index] = lines[index].replace(' → ', ' ← ')
        return start + '<details>' + ''.join(lines)
    modify(item[1], relative, change)
    rejected(item, 'rendered equation')


def test_post_sequence_full_witness_not_loop_erased(tmp_path):
    g, cases = co2_paths([5])
    cases[0]['transitions'] = [dict(event=5)]
    item = deliver(tmp_path, g, cases)
    result = check(item)
    assert result['passed'], result
    with sqlite3.connect(item[1] / 'evidence/DAP-2_1.sqlite') as db:
        main, post = db.execute('SELECT mainsequence,postsequence FROM members').fetchone()
    assert len(json.loads(main)) == 1 and len(json.loads(post)) == 4


def test_formula_isomer_null_forgery(tmp_path):
    g, cases = co2_paths([1])
    item = deliver(tmp_path, g, cases)
    sql_change(item[1], 'UPDATE netinstances SET reaction=NULL')
    rejected(item, 'NET source boundary')


def test_null_exchange_preserved_and_null_counts_checked(tmp_path):
    item = deliver(tmp_path, water_exchange())
    result = check(item)
    assert result['passed'] and result['runs'][0]['null_nets'] == 1, result
    assert result['final_members'] == 2


def test_null_counts_semantically_fail_after_refresh(tmp_path):
    item = deliver(tmp_path, water_exchange())
    sql_change(item[1], 'UPDATE reaction_products SET net_count=2 WHERE reaction IS NULL')
    rejected(item, 'product closure counts')


def test_no_member_expansion_and_all_variants(tmp_path):
    g = Graph({0: 'H', 1: 'Cl', 2: 'H', 3: 'Cl'})
    a = g.compound((0, 1, 2, 3), ((0, 1, 1), (1, 3, 1), (3, 2, 1)))
    g.event([a], [((0, 1), ((0, 1, 1),)), ((2, 3), ((2, 3, 1),))])
    item = deliver(tmp_path, g)
    result = check(item)
    assert result['passed'] and result['final_members'] == 2, result
    text = (item[1] / 'paths/DAP-2_HCl-000001.md').read_text()
    assert text.count('members.id=') == 2
    assert '整合 NET 频次：**1**' in (item[1] / 'formula/DAP-2_HCl.md').read_text()


def test_equal_path_chemistry_retains_distinct_source_variants(tmp_path):
    g = Graph({0: 'H', 1: 'Cl', 2: 'Cl', 3: 'H', 4: 'Cl', 5: 'Cl'})
    for a, b, c in ((0, 1, 2), (3, 4, 5)):
        stock = g.compound((a, b, c), ((a, b, 1), (b, c, 1)))
        g.event([stock], [((a, b), ((a, b, 1),)), ((c,), ())])
    item = deliver(tmp_path, g)
    result = check(item)
    assert result['passed'] and result['final_members'] == 2, result
    with sqlite3.connect(item[1] / 'evidence/DAP-2_1.sqlite') as db:
        rows = db.execute('SELECT path_group,generation_nets,case_json FROM members ORDER BY id').fetchall()
    assert rows[0][0] == rows[1][0] and rows[0][1] != rows[1][1]
    assert json.loads(rows[0][2])['final_origins'] != json.loads(rows[1][2])['final_origins']


def test_multicenter_is_not_coupled_transfer(tmp_path):
    g = external()
    row = list(g.components[1])
    bonds = json.loads(row[3]) + ['0-3-1']
    atoms = json.loads(row[2])
    row[3] = json.dumps(bonds)
    row[1] = rr.typed_signature(tuple(g.symbols[a] for a in atoms),
        tuple((atoms.index(a), atoms.index(b), o) for a, b, o in
              (map(int, bond.split('-')) for bond in bonds)))
    g.components[1] = tuple(row)
    item = deliver(tmp_path, g)
    result = check(item)
    assert result['passed'], result
    text = (item[1] / 'formula/DAP-2_H2O.md').read_text()
    assert '"MULTISITE_OBSERVED":1' in text and '"COUPLED_TRANSFER":1' not in text


@pytest.mark.parametrize('field,value,message', [
    (2, '[0,1,99]', 'atom inventory'), (4, 'N2', 'element inventory'),
])
def test_source_physical_balance_precedes_cancellation(field, value, message):
    g = external(overlap=True)
    with g.db() as db:
        source = qa.Source(db, 20)
        row = list(source.rows[3])
        row[field] = value
        if field == 2:
            row[3] = '[]'
        source.rows[3] = tuple(row)
        with pytest.raises(ValueError, match=message):
            source.boundary([1])


@pytest.mark.parametrize('factory', [external, lambda: external(censored=True), intervening,
                                   lambda: co2_paths([3])[0], water_exchange])
def test_synthetic_physical_topologies(tmp_path, factory):
    item = deliver(tmp_path, factory())
    result = check(item)
    assert result['passed'], result


def test_initial_targets_with_no_invented_chemistry(tmp_path):
    g = Graph({0: 'H', 1: 'Cl'})
    g.compound((0, 1), ((0, 1, 1),))
    result = check(deliver(tmp_path, g))
    assert result['passed'] and result['runs'][0]['integrated_nets'] == 0, result


def test_all_path_pages_no_step_limit_or_representatives(tmp_path):
    # Large reader fixture: source checking is covered separately above. No
    # production files, fake approval, or source-validator bypass in this test.
    g, cases = co2_paths(list(range(1, 40, 2)) + [49, 49])
    stage = tmp_path / 'stage'
    (stage / 'evidence').mkdir(parents=True)
    summary = rr.write_evidence(stage / 'evidence/DAP-2_1.sqlite', run='DAP-2_1', material='DAP-2',
        events=g.events, components=g.components, sources=g.sources, symbols=g.symbols,
        cases=cases, hrows=g.hrows(), frames=len(g.events) + 1)
    files = rr.render(stage, [summary])
    files['evidence/DAP-2_1.sqlite'] = {}
    report = dict(runs=[summary], files=files)
    result = qa.check_reader(stage, report)
    assert result['rendered_equations'] > 900
    page = stage / 'paths/DAP-2_CO2-000002.md'
    text = page.read_text()
    page.write_text(text.replace('members.id=', 'members.id=99', 1))
    with pytest.raises(ValueError, match='rendered equation'):
        qa.check_reader(stage, report)


def test_main_and_catalog_overflow(tmp_path):
    item = deliver(tmp_path, external())
    stage = item[1]
    # Rerender synthetic outputs with small page sizes. Production schema uses
    # 1000/20; the checker constants are patched only to exercise overflow here.
    for relative in item[2]['files']:
        if not relative.startswith('evidence/'):
            (stage / relative).unlink()
    with patch.object(rr, 'PAGE_SIZE', 1), patch.object(qa, 'PAGE_SIZE', 1):
        files = rr.render(stage, item[2]['runs'])
        files['evidence/DAP-2_1.sqlite'] = item[2]['files']['evidence/DAP-2_1.sqlite']
        report = item[2]
        report['files'] = files
        report['total_bytes'] = sum(f['bytes'] for f in files.values())
        (stage / 'report.json').write_text(json.dumps(report))
        result = check(item)
    assert result['passed'], result
    assert (stage / 'formula/DAP-2_H2O-reactions-000002.md').exists()


def test_source_hash_alteration_even_if_delivery_hashes_refreshed(delivery):
    source = delivery[0] / 'runtime/DAP-2_1.sqlite'
    with sqlite3.connect(source) as db:
        db.execute("UPDATE events SET parents='[]' WHERE id=3")
    report_path = delivery[1] / 'report.json'
    report = json.loads(report_path.read_text())
    report['input_files_sha256'][str(source)] = digest(source)
    report_path.write_text(json.dumps(report))
    rejected(delivery, 'approved source hash', hashes=False)


def test_rebound_physical_hashes_still_check_table_seals(delivery):
    root, stage, _ = delivery
    source = root / 'runtime/DAP-2_1.sqlite'
    with sqlite3.connect(source) as db:
        db.execute("UPDATE events SET parents='[]' WHERE id=3")
    approval = root / 'chemical/validation.json'
    obj = json.loads(approval.read_text())
    obj['runs'][0]['source_files'][str(source)] = digest(source)
    approval.write_text(json.dumps(obj))
    p = stage / 'report.json'
    report = json.loads(p.read_text())
    for path in (source, approval):
        report['input_files_sha256'][str(path)] = digest(path)
    p.write_text(json.dumps(report))
    rejected(delivery, 'source tables changed')


def test_omitted_approved_bank_failclosed(delivery):
    p = delivery[0] / 'chemical/validation.json'
    obj = json.loads(p.read_text())
    obj['runs'].append(dict(obj['runs'][0], run='DAP-2_2'))
    p.write_text(json.dumps(obj))
    report_path = delivery[1] / 'report.json'
    report = json.loads(report_path.read_text())
    report['input_files_sha256'][str(p)] = digest(p)
    report_path.write_text(json.dumps(report))
    rejected(delivery, 'all approved source banks', hashes=False)


def test_before_after_hash_guards(delivery):
    original = qa.check_reader
    def mutate(*args):
        result = original(*args)
        with (delivery[1] / 'formula/DAP-2_H2O.md').open('a') as f:
            f.write('changed after semantic scan')
        return result
    with patch.object(qa, 'check_reader', side_effect=mutate):
        result = check(delivery)
    assert result['hashes_before'] and not result['hashes_after'] and not result['passed']


def test_unrefreshed_delivery_hash_fails(delivery):
    p = delivery[1] / 'formula/DAP-2_H2O.md'
    p.write_text(p.read_text() + '\ntamper\n')
    result = check(delivery)
    assert not result['passed'] and not result['hashes_before'] and not result['hashes_after']


@pytest.mark.parametrize('suffix', ['generation', 'hflow'])
def test_report_cannot_self_approve_derived_bank_wal(delivery, suffix):
    wal = delivery[0] / f'runtime/chemical/DAP-2_1.{suffix}.sqlite-wal'
    wal.write_bytes(b'not part of the upstream database approval')
    p = delivery[1] / 'report.json'
    report = json.loads(p.read_text())
    report['input_files_sha256'][str(wal)] = digest(wal)
    p.write_text(json.dumps(report))
    rejected(delivery, 'nonempty WAL on sealed derived bank', hashes=False)


def test_nine_source_banks_spawn_and_24_documents(tmp_path):
    item = deliver(tmp_path, runs=tuple(f'{m}_{i}' for m in qa.MATERIALS for i in (1, 2, 3)))
    result = check(item, workers=3)
    assert result['passed'] and len(result['runs']) == 9 and result['main_documents'] == 24, result
    assert result['final_members'] == 9


def test_link_target_pages_are_never_reopened_per_link(delivery):
    calls = []
    original = Path.open
    def observed(path, *args, **kwargs):
        if path.suffix == '.md':
            calls.append(path)
        return original(path, *args, **kwargs)
    with patch.object(Path, 'open', observed):
        result = qa.check_reader(delivery[1], delivery[2])
    assert result['links'] > result['anchor_pages']
    assert all(calls.count(p) == 2 for p in set(calls))


def test_missing_report_never_reads_or_polls_source(tmp_path):
    with patch.object(qa, 'read_db', side_effect=AssertionError('must not read source')):
        with pytest.raises(ValueError, match='report.json absent'):
            qa.validate_delivery(delivery_root=tmp_path, source_root=tmp_path / 'missing')


def test_output_freshness_and_cli(delivery, tmp_path):
    with pytest.raises(ValueError, match='already exists'):
        check(delivery, output=delivery[1] / 'report.json')
    with pytest.raises(ValueError, match='source-root'):
        check(delivery, output=delivery[0] / 'new.json')
    output = tmp_path / 'qa.json'
    assert qa.main(['--delivery-root', str(delivery[1]), '--source-root', str(delivery[0]),
                    '--workers', '1', '--output', str(output)]) == 0
    assert json.loads(output.read_text())['passed']
    with pytest.raises(ValueError, match='already exists'):
        check(delivery, output=output)
    assert check(delivery)['passed']
    assert check(delivery, output=delivery[1] / 'second.json')['passed']


@pytest.mark.parametrize('workers', [0, -1, 1.5, True])
def test_invalid_workers(tmp_path, workers):
    with pytest.raises(ValueError, match='positive integer'):
        qa.validate_delivery(delivery_root=tmp_path, source_root=tmp_path, workers=workers)


def test_unlisted_file_rejected(delivery):
    (delivery[1] / 'unlisted.md').write_text('stale chemical page')
    rejected(delivery, 'physical delivery file coverage', hashes=False)


@pytest.fixture
def published_delivery(delivery):
    root, stage, report = delivery
    # The source-root status README is not a scientific input to the builder.
    (root / 'README.md').write_text('source banks remain here\n')
    assert str(root / 'README.md') not in report['input_files_sha256']
    staged = check(delivery)
    assert staged['passed'], staged
    dest = root / 'report'
    pub.publish(delivery_root=stage, destination_root=dest)
    return root, dest, report


def test_nested_publication_independent_qa_passes_without_changing_stage(published_delivery):
    root, dest, report = published_delivery
    receipt = json.loads((dest / 'publication.json').read_text())
    stage = Path(receipt['delivery_root'])
    original = {p.relative_to(stage): p.read_bytes() for p in stage.rglob('*') if p.is_file()}
    source_hashes = {p: digest(p) for p in report['input_files_sha256']}
    assert json.loads(original[Path('semantic-validation.json')])['delivery_root'] == str(stage)
    assert all((dest / p).read_bytes() == blob for p, blob in original.items())
    assert all((dest / p).stat().st_ino != (stage / p).stat().st_ino for p in original)
    # Publication does not depend on retired source-root README bytes.
    (root / 'README.md').write_text('source status updated independently\n')
    output = dest / 'semantic-validation-published.json'
    with patch.object(rr, 'normalize_reaction', side_effect=AssertionError('generator normalization')), \
         patch.object(rr, '_populate', side_effect=AssertionError('generator replay')), \
         patch.object(rr, 'render', side_effect=AssertionError('generator renderer')):
        assert qa.main(['--delivery-root', str(dest), '--source-root', str(root),
                        '--output', str(output)]) == 0
    result = json.loads(output.read_text())
    assert result['passed'] and result['hashes_before'] and result['hashes_after'], result
    assert result['delivery_root'] == str(dest) and result['main_documents'] == 24
    assert all((dest / p).read_bytes() == blob for p, blob in original.items())
    assert original == {p.relative_to(stage): p.read_bytes() for p in stage.rglob('*') if p.is_file()}
    assert source_hashes == {p: digest(p) for p in source_hashes}
    assert check(published_delivery, output=dest / 'semantic-validation-rechecked.json')['passed']


@pytest.mark.parametrize('key,value', [
    ('schema', 'wrong'), ('schema', qa.QA_SCHEMA), ('status', 'FAIL'),
    ('destination_root', '/wrong'), ('delivery_root', '/wrong'), ('source_root', '/wrong'),
    ('metadata_sha256', {}), ('main_documents', 23), ('artifact_files', 0),
    ('artifact_bytes', 0), ('published_files', 0), ('source_bytes', 0),
    ('paths', []), ('copy_semantics', 'hardlinks'),
])
def test_publication_receipt_tamper_rejected(published_delivery, key, value):
    dest = published_delivery[1]
    path = dest / 'publication.json'
    receipt = json.loads(path.read_text())
    receipt[key] = value
    path.write_text(json.dumps(receipt))
    result = check(published_delivery, output=dest / 'semantic-validation-published.json')
    assert not result['passed'] and 'publication' in result['error'], result


@pytest.mark.parametrize('name', ['report.json', 'semantic-validation.json'])
def test_publication_metadata_exact_bytes_bound(published_delivery, name):
    dest = published_delivery[1]
    path = dest / name
    path.write_bytes(path.read_bytes() + b'\n')
    result = check(published_delivery, output=dest / 'semantic-validation-published.json')
    assert not result['passed'] and 'publication metadata hashes' in result['error'], result


@pytest.mark.parametrize('key,value', [
    ('schema', 'wrong'), ('status', 'FAIL'), ('passed', False), ('passed', 1),
    ('hashes_before', False), ('hashes_after', False), ('report_sha256', 'wrong'),
    ('source_root', '/wrong'), ('delivery_root', 'relative'), ('runs', []),
])
def test_rebound_invalid_staged_qa_rejected(published_delivery, key, value):
    dest = published_delivery[1]
    path = dest / 'semantic-validation.json'
    prior = json.loads(path.read_text())
    prior[key] = value
    path.write_text(json.dumps(prior))
    receipt_path = dest / 'publication.json'
    receipt = json.loads(receipt_path.read_text())
    receipt['metadata_sha256']['semantic-validation.json'] = digest(path)
    receipt['source_bytes'] = receipt['artifact_bytes'] + (dest / 'report.json').stat().st_size + path.stat().st_size
    receipt_path.write_text(json.dumps(receipt))
    result = check(published_delivery, output=dest / 'semantic-validation-published.json')
    assert not result['passed'] and 'publication staged QA' in result['error'], result


@pytest.mark.parametrize('name', ['publication.json', 'semantic-validation.json'])
def test_publication_metadata_after_hash_guard(published_delivery, name):
    dest = published_delivery[1]
    original = qa.check_reader
    def mutate(*args):
        result = original(*args)
        path = dest / name
        path.write_bytes(path.read_bytes() + b'\n')
        return result
    with patch.object(qa, 'check_reader', side_effect=mutate):
        result = check(published_delivery, output=dest / 'semantic-validation-published.json')
    assert result['hashes_before'] and not result['hashes_after'] and not result['passed'], result
    assert name in result['hash_error']


@pytest.mark.parametrize('kind', ['unlisted-json', 'invalid-receipt', 'missing-receipt'])
def test_publication_metadata_exceptions_fail_closed(published_delivery, kind):
    dest = published_delivery[1]
    if kind == 'unlisted-json':
        (dest / 'arbitrary.json').write_text('{}')
    elif kind == 'invalid-receipt':
        (dest / 'publication.json').write_text('{')
    else:
        (dest / 'publication.json').unlink()
    result = check(published_delivery, output=dest / 'semantic-validation-published.json')
    assert not result['passed'], result
    assert 'JSONDecodeError' in result['error'] if kind == 'invalid-receipt' else \
        'physical delivery file coverage' in result['error']