"""Regression cases for compound identity, not an elementary-mechanism waiver."""
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from _lib.traj2report.core import digest, initialize, replay
from _lib.traj2report.hydrogen_flow import FlowView, build_all, build_run, describe_transfer, validate_run
from _lib.traj2report.net import net_block
from test_traj2report import configuration, fixture, seal


def model(mode='simple', duration=10):
    db = sqlite3.connect(':memory:')
    db.executescript('''CREATE TABLE metadata(key TEXT,value TEXT);
        CREATE TABLE components(id INTEGER PRIMARY KEY,graph TEXT,atoms TEXT,bonds TEXT,
            formula TEXT,producer INTEGER,born_frame INTEGER);
        CREATE TABLE events(id INTEGER PRIMARY KEY,frame INTEGER,before_ids TEXT,
            after_ids TEXT,parents TEXT,equation TEXT);''')
    db.execute('insert into metadata values(?,?)', ('frames', str(duration + 20)))

    def c(cid, atoms, bonds, formula, producer=0, frame=0):
        db.execute('insert into components values(?,?,?,?,?,?,?)',
                   (cid, formula, json.dumps(atoms), json.dumps(bonds), formula, producer, frame))

    def e(eid, frame, before, after):
        parents = sorted({db.execute('select producer from components where id=?', (cid,)).fetchone()[0]
                          for cid in before} - {0})
        db.execute('insert into events values(?,?,?,?,?,?)',
                   (eid, frame, json.dumps(before), json.dumps(after), json.dumps(parents), None))

    # H1-C2-C3 donor; separate O4 acceptor and O5 oxygenating reagent.
    c(1, [1, 2, 3], ['1-2-1', '2-3-1'], 'C2H')
    c(2, [4], [], 'O')
    c(3, [5], [], 'O')
    c(4, [1], [], 'H', 1, 1)
    if mode == 'fragment':
        c(5, [2], [], 'C', 1, 1)
        c(6, [3], [], 'C', 1, 1)
        e(1, 1, [1], [4, 5, 6])
    else:
        c(5, [2, 3], ['2-3-1'], 'C2', 1, 1)
        e(1, 1, [1], [4, 5])
    end = 1 + duration
    if mode == 'censored':
        return db
    if mode == 'oxygenation':
        c(7, [1, 4, 5], ['1-4-1', '4-5-1'], 'HO2', 2, end)
        e(2, end, [4, 2, 3], [7])
    elif mode == 'multi':
        c(7, [1, 4, 5], ['1-4-1', '1-5-1'], 'HO2', 2, end)
        e(2, end, [4, 2, 3], [7])
    elif mode in ('return', 'false_return'):
        bonds = ['1-2-1', '2-3-1'] if mode == 'return' else ['1-3-1', '2-3-1']
        c(7, [1, 2, 3], bonds, 'C2H', 2, end)
        e(2, end, [4, 5], [7])
    elif mode in ('prepared_return', 'prepared_nonreturn'):
        # A donor residual branch changes between p and q; p/q alone are not convex.
        c(6, [2, 3, 5], ['2-3-1', '3-5-1'], 'C2O', 2, 2)
        e(2, 2, [5, 3], [6])
        c(7, [1, 2, 3], ['1-2-1', '2-3-1'], 'C2H', 3, end)
        if mode == 'prepared_return':
            c(8, [5], [], 'O', 3, end)
            e(3, end, [4, 6], [7, 8])
        else:
            c(8, [4, 5], ['4-5-1'], 'O2', 3, end)
            e(3, end, [4, 6, 2], [7, 8])
    else:
        c(7, [1, 4], ['1-4-1'], 'HO', 2, end)
        e(2, end, [4, 2], [7])
    return db


def test_h_loss_coupled_cc_break_keeps_residuals_and_coproducts():
    db = model('fragment')
    r = describe_transfer(FlowView(db), 4)
    assert r['classification'] == 'COUPLED_TRANSFER'
    assert r['compound_flow_proved'] and r['elementary_mechanism'] == 'NOT_PROVED'
    assert r['donor_residual_pieces'] == [dict(component=5, atoms=[2]), dict(component=6, atoms=[3])]
    assert r['provider_event']['after'] == (4, 5, 6)
    events = {row[0]: row for row in db.execute('select * from events')}
    components = {row[0]: row for row in db.execute('select * from components')}
    net = net_block([1, 2], events, None, components)
    assert net['after'] == [5, 6, 7]
    assert net['formula_equation'] == 'C2H + O -> 2 C + HO'


def test_h_acceptance_coupled_oxygenation_tracks_extra_source():
    r = describe_transfer(FlowView(model('oxygenation')), 4)
    assert r['classification'] == 'COUPLED_TRANSFER'
    assert r['acceptors'] == [2] and r['acceptor_neighbors'] == [4]
    assert r['product_source_pieces'] == [dict(component=2, atoms=[4]), dict(component=3, atoms=[5])]
    assert r['consumer_event']['before'] == (4, 2, 3)


@pytest.mark.parametrize('duration', [10, 120, 2000])
def test_duration_never_changes_classification(duration):
    r = describe_transfer(FlowView(model(duration=duration)), 4)
    assert r['classification'] == 'SIMPLE_TRANSFER'
    assert r['consumed_frame'] - r['born_frame'] == duration


def test_same_h_misassignment_rejected_even_same_formula():
    db = model()
    db.execute("update components set atoms='[8,4]',bonds='[\"8-4-1\"]' where id=7")
    r = describe_transfer(FlowView(db), 4)
    assert r['classification'] == 'UNRESOLVED' and not r['compound_flow_proved']


@pytest.mark.parametrize('sql', [
    'delete from components where id=1',
    'delete from components where id=7',
    'delete from events where id=1',
    "update events set after_ids='[]' where id=2",
])
def test_missing_source_or_destination_is_not_known(sql):
    db = model()
    db.execute(sql)
    assert describe_transfer(FlowView(db), 4)['classification'] == 'UNRESOLVED'


def test_observed_h2_donor_is_allowed():
    db = model()
    db.execute("update components set atoms='[1,2]',bonds='[\"1-2-1\"]',formula='H2' where id=1")
    db.execute("update components set atoms='[2]',bonds='[]',formula='H' where id=5")
    r = describe_transfer(FlowView(db), 4)
    assert r['classification'] == 'SIMPLE_TRANSFER'
    assert r['donor'] == 1 and r['donor_neighbors'] == [2]


def test_multibond_recipient_precisely_scoped():
    r = describe_transfer(FlowView(model('multi')), 4)
    assert r['classification'] == 'MULTICENTER' and r['compound_flow_proved']
    assert r['unique_donor_atom'] and not r['unique_acceptor_atom']
    assert r['acceptors'] == [2, 3] and r['acceptor_neighbors'] == [4, 5]


def test_multibond_donor_is_known_not_unknown():
    db = model()
    db.execute("update components set bonds='[\"1-2-1\",\"1-3-1\",\"2-3-1\"]' where id=1")
    r = describe_transfer(FlowView(db), 4)
    assert r['classification'] == 'MULTICENTER' and r['compound_flow_proved']
    assert not r['unique_donor_atom'] and r['unique_acceptor_atom']


def test_full_exact_return_not_formula_return():
    r = describe_transfer(FlowView(model('return')), 4)
    assert r['classification'] == 'EXACT_RETURN'
    assert r['exact_return']['aliases'] == {7: 1}
    r = describe_transfer(FlowView(model('false_return')), 4)
    assert r['classification'] == 'SIMPLE_TRANSFER' and r['exact_return'] is None


def test_return_includes_intervening_branch_and_external_preparation_refs():
    r = describe_transfer(FlowView(model('prepared_return')), 4)
    assert r['classification'] == 'EXACT_RETURN'
    assert r['exact_return']['events'] == (1, 2, 3)
    assert r['exact_return']['before'] == [1, 3]
    assert r['exact_return']['after'] == [7, 8]
    assert r['preparation_events'] == [2]
    assert r['exact_return']['aliases'] == {7: 1, 8: 3}


def test_restored_donor_does_not_erase_changed_partner():
    r = describe_transfer(FlowView(model('prepared_nonreturn')), 4)
    assert r['classification'] == 'COUPLED_TRANSFER'
    assert r['exact_return'] is None and r['consumer_event']['after'] == (7, 8)


def test_end_censor_and_later_product_disappearance_are_preserved():
    r = describe_transfer(FlowView(model('censored')), 4)
    assert r['classification'] == 'CENSORED' and r['consumer'] is None
    assert r['donor'] == 1 and not r['compound_flow_proved']
    db = model()
    db.execute('insert into components values(?,?,?,?,?,?,?)',
               (8, 'O', '[4]', '[]', 'O', 3, 12))
    db.execute('insert into components values(?,?,?,?,?,?,?)',
               (9, 'H', '[1]', '[]', 'H', 3, 12))
    db.execute('insert into events values(?,?,?,?,?,?)', (3, 12, '[7]', '[8,9]', '[2]', None))
    view = FlowView(db)
    assert describe_transfer(view, 4)['classification'] == 'SIMPLE_TRANSFER'
    assert describe_transfer(view, 9)['classification'] == 'CENSORED'


def test_direct_bound_shift_remains_raw_event_not_isolated_h():
    db = model('false_return')
    # Directly connect two bound states; no isolated node belongs to this event.
    db.execute('delete from events')
    db.execute('delete from components where id in (4,5)')
    db.execute('update components set producer=1,born_frame=1 where id=7')
    db.execute('insert into events values(?,?,?,?,?,?)', (1, 1, '[1]', '[7]', '[]', None))
    view = FlowView(db)
    assert len(view.events) == 1
    assert not any(c[4] == 'H' for c in view.rows.values())


def sealed_fixture(tmp_path):
    src = tmp_path / 'source.sqlite'
    db, types = fixture(src, 'different')
    bank = tmp_path / 'sealed.sqlite'
    out = initialize(src, bank)
    report = replay(db, 5, 10, out, types)
    record, cfg = configuration(tmp_path, types)
    seal(out, record, cfg, report)
    out.close()
    db.close()
    return bank


def test_complete_build_checks_every_row_and_preserves_sealed_source(tmp_path):
    bank = sealed_fixture(tmp_path)
    before = digest(bank)
    report = build_run(bank, tmp_path / 'flow.sqlite')
    assert digest(bank) == before
    assert report['occurrences'] == report['coverage_checked'] == 1
    assert report['classifications'] == {'SIMPLE_TRANSFER': 1}
    assert report['old_to_new'] == [dict(old='READY', new='SIMPLE_TRANSFER', count=1)]
    checked = validate_run(tmp_path / 'flow.sqlite')
    assert checked['occurrences_recomputed'] == 1 and checked['all_persisted_fields_match']
    with sqlite3.connect(tmp_path / 'flow.sqlite') as db:
        assert db.execute("select value from completion where key='state'").fetchone() == ('complete',)
    with pytest.raises(ValueError, match='exists'):
        build_run(bank, tmp_path / 'flow.sqlite')


def test_tampered_old_row_fails_seal_before_classification(tmp_path):
    bank = sealed_fixture(tmp_path)
    with sqlite3.connect(bank) as db:
        db.execute("update hydrogen set atom=999")
    db.close()
    with pytest.raises(ValueError, match='seal mismatch'):
        build_run(bank, tmp_path / 'flow.sqlite')


def test_persisted_evidence_tampering_fails_full_recomputation(tmp_path):
    bank = sealed_fixture(tmp_path)
    build_run(bank, tmp_path / 'flow.sqlite')
    with sqlite3.connect(tmp_path / 'flow.sqlite') as db:
        db.execute("update hydrogen_flow set classification='EXACT_RETURN'")
    db.close()
    with pytest.raises(ValueError, match='differs from source recomputation'):
        validate_run(tmp_path / 'flow.sqlite')


def test_existing_sealed_wal_is_hashed_without_checkpoint(tmp_path):
    bank = sealed_fixture(tmp_path)
    writer = sqlite3.connect(bank)
    try:
        writer.execute('create index old_h_provider on hydrogen(provider)')
        writer.commit()
        wal = Path(str(bank) + '-wal')
        before = (digest(bank), digest(wal))
        report = build_run(bank, tmp_path / 'flow.sqlite')
        assert (digest(bank), digest(wal)) == before
        assert report['source_files_sha256'][str(wal)] == before[1]
    finally:
        writer.close()


def test_batch_preserves_protected_audits_and_targets(tmp_path):
    bank = sealed_fixture(tmp_path)
    audit = tmp_path / 'old.audit.json'
    audit.write_bytes(b'{"historical": true}\n')
    before = audit.read_bytes()
    report = build_all([bank], tmp_path / 'runtime', tmp_path / 'chemical' / 'summary.json',
                       protected_paths=[audit], workers=1)
    assert audit.read_bytes() == before
    assert report['protected_files_byte_exact'] and report['all_old_rows_checked']
    assert not report['terminal_routes_recomputed'] and report['old_NOT_READY_not_overwritten']