import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from _lib.traj2report.chemical import (CenterView, actual_operators, center_state,
    loop_erased, signature, nn_intervals, local_h_status)
from _lib.traj2report.chemical_report import aggregate, summary_rows
from _lib.traj2report.chemical_report import closed_pair_net
from _lib.traj2report.chemical_report import chemical_export, validate_chemical_export
from _lib.traj2report.core import digest, typed_signature
from types import SimpleNamespace
from _lib.traj2report.core import component
from _lib.traj2report.hydrogen_flow import FlowView, describe_transfer, validated_hflow
from test_traj2report_hydrogen_flow import model


def comp(atoms, bonds, cid=1):
    return dict(id=cid, atoms=tuple(atoms), bonds=tuple(tuple(b) for b in bonds),
                formula='test', producer=0, frame=0, graph='')


def test_ids_and_order_not_in_center_state():
    sy = {1: 'C', 2: 'N', 3: 'O', 4: 'H'}
    a = comp(sy, [(1, 2, 1), (1, 3, 1), (2, 4, 1)])
    new = {k: 37 - 3 * k for k in sy}
    b = comp(reversed(list(new.values())), [(new[x], new[y], o) for x, y, o in reversed(a['bonds'])])
    assert center_state([a], sy, (1,)) == center_state([b], {new[k]: v for k, v in sy.items()}, (new[1],))


def test_remote_sidegroup_is_variant_not_center_isomer():
    sy = {1: 'C', 2: 'C', 3: 'C', 4: 'N', 5: 'O', 6: 'H'}
    a = comp(sy, [(1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1), (5, 6, 1)])
    b = comp(sy, [(1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1), (4, 6, 1)])
    assert center_state([a], sy, (1,)) == center_state([b], sy, (1,))
    assert a['bonds'] != b['bonds']


def test_near_center_isomers_separate():
    sy = {1: 'C', 2: 'N', 3: 'O', 4: 'H'}
    a = comp(sy, [(1, 2, 1), (1, 3, 1), (2, 4, 1)])
    b = comp(sy, [(1, 2, 1), (1, 3, 1), (3, 4, 1)])
    assert center_state([a], sy, (1,)) != center_state([b], sy, (1,))


def test_bond_moving_into_radius_is_not_new_bond():
    sy = {1: 'C', 2: 'C', 3: 'O', 4: 'H'}
    before = [comp([1, 2], [(1, 2, 1)]), comp([3, 4], [(3, 4, 1)], 2)]
    after = [comp(sy, [(1, 2, 1), (2, 3, 1), (3, 4, 1)])]
    op = actual_operators(before, after, sy, (1,))
    assert [c[:2] for c in op['changes']] == [('form', 'C-O')]
    assert not op['hflows']  # O-H existed before the local graph grew


@pytest.mark.parametrize('element,pair', [('N', 'C-N'), ('C', 'C-C')])
def test_true_ring_opening_bond_farther_than_two_bonds(element, pair):
    sy = {i: 'C' for i in range(7)}
    sy[4] = element
    edges = [(i, (i + 1) % 7, 1) for i in range(7)]
    a = comp(sy, edges)
    b = comp(sy, [e for e in edges if e[0] != 3])
    op = actual_operators([a], [b], sy, (0,))
    assert ('break', pair, 1, False, True) in op['changes']
    assert center_state([a], sy, (0,)) != center_state([b], sy, (0,))


def test_loop_erasure_keeps_real_arrival_and_omitted_evidence_addressable():
    states = ['A', 'B', 'C', 'B', 'D']
    assert loop_erased(states) == [0, 1, 4]
    assert loop_erased(['A', 'Q', 'A', 'B']) == [0, 3]


def test_nn_productive_connection_not_failed_encounter_is_protected():
    first, productive, failed = nn_intervals([False, True, False, True, True])
    assert (first, productive, failed) == (1, 3, [(1, 2)])
    assert loop_erased(['N.N', 'NN-failed', 'N.N', 'NN', 'NN-free'], (productive,)) == [0, 3, 4]
    # The productive arrival itself must survive even if its local after-state
    # repeats a failed encounter; its true before-state records changed prep.
    assert loop_erased(['N.N', 'NN', 'N.N-prepared', 'NN', 'NN-free'], (productive,)) == [0, 1, 2, 3, 4]


def test_actual_paph2_failed_pair_is_full_identity_return_not_primary_milestone():
    from collections import Counter
    fixture = json.loads((Path(__file__).parent / 'fixtures/traj2report_n2_failed_pair.json').read_text())
    events = {e[0]: e for e in fixture['events']}
    comps = {c[0]: component(c) for c in fixture['components']}
    anchors = set(fixture['anchors'])
    def connected(ids):
        return any({a, b} == anchors for cid in ids for a, b, _ in comps[cid]['bonds'])
    for eid, expected in [(94575, (False, True)), (94650, (True, False)),
                          (141403, (False, True)), (175843, (True, True))]:
        assert tuple(connected(json.loads(events[eid][side])) for side in (2, 3)) == expected
    def identities(ids):
        return Counter((tuple(sorted(comps[c]['atoms'])), tuple(sorted(comps[c]['bonds']))) for c in ids)
    assert identities(json.loads(events[94575][2])) == identities(json.loads(events[94650][3]))
    assert (events[94650][1] - events[94575][1]) * 10 == 10
    obs = fixture['bond_observations']
    first, productive, failed = nn_intervals([o['connected'] for o in obs])
    assert obs[first]['event'] == 94575
    assert obs[productive]['event'] == 141403
    assert obs[-1]['event'] == 175843 and fixture['first_independent_component'] == 270302
    assert [(obs[a]['event'], obs[b]['event']) for a, b in failed][0] == (94575, 94650)
    assert all(o['connected'] for o in obs[productive:])
    # Real event boundaries remain available even though the failed local cycle
    # is no longer protected as the primary classification milestone.
    assert {94575, 94650, 141403, 175843} == set(events)


@pytest.mark.parametrize('issues,expected', [
    ([], (True, True, True)),
    ([('CENSORED', 1)], (True, False, False)),
    ([('UNRESOLVED', 1)], (False, False, False)),
    ([('MULTICENTER', 1)], (True, True, False)),
    ([('MULTICENTER_DIRECT', 1)], (True, True, False)),
])
def test_local_h_status_not_source_proof_or_complete_fates(issues, expected):
    status = local_h_status(issues)
    assert tuple(status[k] for k in ('hflow_available', 'recipient_known', 'unique_H_site')) == expected
    assert 'source_trace_verified' not in status


def test_oxygenation_opening_order_separates():
    a, oxygenated, opened, final = 'ring', 'O-ring', 'open', 'CO2'
    x = [a, oxygenated, opened, final]
    y = [a, opened, oxygenated, final]
    assert signature([x[i] for i in loop_erased(x)]) != signature([y[i] for i in loop_erased(y)])


@pytest.mark.parametrize('donor', ['C', 'N'])
def test_actual_bound_donor_type_retained(donor):
    sy = {1: donor, 2: 'H', 3: 'O'}
    before = [comp([1, 2], [(1, 2, 1)]), comp([3], [], 2)]
    after = [comp([1], []), comp([2, 3], [(2, 3, 1)], 2)]
    op = actual_operators(before, after, sy, (3,))
    assert op['issues'] == []
    assert donor + ':1' in op['hflows'][0][2][0]


def hview(mode='simple', duration=10):
    db = model(mode, duration)
    db.executescript('CREATE TABLE sources(atom INTEGER, initial_component INTEGER, source TEXT, source_unit TEXT);')
    for atom, cid in [(1, 1), (2, 1), (3, 1), (4, 2), (5, 3)]:
        db.execute('insert into sources values(?,?,?,?)', (atom, cid, 'A' if cid == 1 else 'X', str(cid)))
    hb = sqlite3.connect(':memory:')
    hb.execute('create table hydrogen_flow(component INTEGER PRIMARY KEY, evidence TEXT)')
    evidence = describe_transfer(FlowView(db), 4)
    hb.execute('insert into hydrogen_flow values(?,?)', (4, json.dumps(evidence)))
    sy = {1: 'H', 2: 'C', 3: 'C', 4: 'O', 5: 'O'}
    return CenterView(db, sy, [7], hb), hb


@pytest.mark.parametrize('duration', [10, 120, 2000])
def test_h_lifetime_never_changes_center_operator(duration):
    view, _ = hview(duration=duration)
    event = view.flow.events[2]
    before, after = [[view.flow.comp(c) for c in event[side]] for side in ('before', 'after')]
    op = actual_operators(before, after, view.symbols, (4,), view.hresolver)
    baseline, _ = hview(duration=10)
    event = baseline.flow.events[2]
    bb, aa = [[baseline.flow.comp(c) for c in event[side]] for side in ('before', 'after')]
    assert op == actual_operators(bb, aa, baseline.symbols, (4,), baseline.hresolver)


def test_coupled_h_is_known_not_unknown_and_remote_fragment_not_key():
    simple, _ = hview()
    coupled, _ = hview('fragment')
    ops = []
    for view in (simple, coupled):
        event = view.flow.events[2]
        before, after = [[view.flow.comp(c) for c in event[side]] for side in ('before', 'after')]
        ops.append(actual_operators(before, after, view.symbols, (4,), view.hresolver))
    assert ops[0] == ops[1]
    assert not ops[1]['issues']
    assert coupled.hydrogen(4)['classification'] == 'COUPLED_TRANSFER'


def test_fake_h_donor_is_rejected():
    view, hb = hview()
    evidence = json.loads(hb.execute('select evidence from hydrogen_flow').fetchone()[0])
    evidence['donor'] = 2
    hb.execute('update hydrogen_flow set evidence=?', (json.dumps(evidence),))
    with pytest.raises(ValueError, match='fake H donor'):
        view.hydrogen(4)


def water_fixture(remote_loop=False, renumber=False):
    """Two actual bound H shifts; remote loop changes only the required prep."""
    db = sqlite3.connect(':memory:')
    db.executescript('CREATE TABLE metadata(key TEXT,value TEXT); '
        'CREATE TABLE components(id INTEGER PRIMARY KEY,graph TEXT,atoms TEXT,bonds TEXT,formula TEXT,producer INTEGER,born_frame INTEGER); '
        'CREATE TABLE events(id INTEGER PRIMARY KEY,frame INTEGER,before_ids TEXT,after_ids TEXT,parents TEXT,equation TEXT); '
        'CREATE TABLE sources(atom INTEGER,initial_component INTEGER,source TEXT,source_unit TEXT);')
    db.execute('insert into metadata values(?,?)', ('frames', '10000'))
    at = (lambda a: 100 + 11*a) if renumber else (lambda a: a)
    def c(cid, atoms, bonds, formula, producer=0):
        db.execute('insert into components values(?,?,?,?,?,?,?)', (cid, '', json.dumps([at(a) for a in atoms]),
            json.dumps([f'{at(a)}-{at(b)}-1' for a, b in bonds]), formula, producer, producer * (37 if renumber else 1)))
    def e(eid, before, after):
        parents = sorted({db.execute('select producer from components where id=?', (c,)).fetchone()[0] for c in before} - {0})
        db.execute('insert into events values(?,?,?,?,?,?)', (eid, eid*(37 if renumber else 1), json.dumps(before), json.dumps(after), json.dumps(parents), None))
    c(1, [0], [], 'O')
    c(2, [1, 2], [(1, 2)], 'CH')
    c(3, [3, 4], [(3, 4)], 'NH')
    # Optional bound H relocation, outside the O center and undone before delivery.
    if remote_loop:
        c(10, [1, 2], [(1, 2)], 'CH', 1)
        e(1, [2], [10])
    c(4, [0, 1], [(0, 1)], 'HO', 2)
    c(5, [2], [], 'C', 2)
    e(2, [1, 10 if remote_loop else 2], [4, 5])
    c(6, [0, 1, 3], [(0, 1), (0, 3)], 'H2O', 3)
    c(7, [4], [], 'N', 3)
    e(3, [4, 3], [6, 7])
    for a, r in [(0, 1), (1, 2), (2, 2), (3, 3), (4, 3)]:
        db.execute('insert into sources values(?,?,?,?)', (at(a), r, 'X' if r == 1 else 'A', ('seed2:' if renumber else '') + str(r)))
    hb = sqlite3.connect(':memory:')
    hb.execute('create table hydrogen_flow(component INTEGER PRIMARY KEY,evidence TEXT)')
    sy = {at(k): s for k, s in {0:'O', 1:'H', 2:'C', 3:'H', 4:'N'}.items()}
    old = dict(material='PAP-2', route='R2' if remote_loop else 'R1', state_component=6, block=3)
    return CenterView(db, sy, [6], hb), old


def test_all_cases_assigned_variant_conservation_and_remote_preparation_preserved():
    v1, m1 = water_fixture()
    v2, m2 = water_fixture(remote_loop=True, renumber=True)
    c1, c2 = v1.case(6, m1), v2.case(6, m2)
    assert c1['mainline'] == c2['mainline']
    assert c1['preparation_route'] != c2['preparation_route']
    assert c1['final_origins'] != c2['final_origins']
    assert c1['source_partition'] == c2['source_partition']
    assert all(c['initial_component'] in (1, 2, 3) for c in c2['final_origins'])
    assert {x[0] for h in c2['final_h_sources'] for x in h['chain']} == {1, 2, 3}
    groups, cells = aggregate([dict(run='a', material='PAP-2', cases=[c1]), dict(run='b', material='PAP-2', cases=[c2])])
    row = next(r for r in summary_rows(groups, cells) if r['material'] == 'PAP-2' and r['product'] == 'H2O')
    assert (row['mainlines'], row['full_preparation_variants'], row['final_molecules']) == (1, 2, 2)


def test_wrong_final_case_rejected():
    view, old = water_fixture()
    # Attempt to label an earlier O state as the final molecule.
    view.flow.rows[4] = (*view.flow.rows[4][:4], 'H2O', *view.flow.rows[4][5:])
    view.flow.comp.cache_clear()
    with pytest.raises(ValueError, match='wrong final case'):
        view.case(4, old)


def test_dropped_required_h_preparation_rejected():
    view, old = water_fixture()
    view.flow.events[3]['before'] = (4,)
    with pytest.raises(ValueError, match='missing final-H preparation'):
        view.case(6, old)


def test_cofactor_oxygenation_is_not_cl_skeleton_generation():
    sy = {0: 'Cl', 1: 'O', 2: 'C'}
    before = [comp([0, 1], [(0, 1, 1)]), comp([2], [], 2)]
    after = [comp(sy, [(0, 1, 1), (1, 2, 1)])]
    broad = actual_operators(before, after, sy, (0,))
    core = actual_operators(before, after, sy, (0,), center_only=True)
    assert broad['changes'] and not core['changes']
    # Full ligand context is retained as preparation evidence, not called identical.
    assert center_state(before, sy, (0,)) != center_state(after, sy, (0,))


def test_core_h_transfer_preserves_donor_type_without_unrelated_h_steps():
    sy = {0: 'Cl', 1: 'H', 2: 'N', 3: 'O', 4: 'C', 5: 'H'}
    before = [comp([0, 3], [(0, 3, 1)]), comp([1, 2], [(1, 2, 1)], 2), comp([4, 5], [(4, 5, 1)], 3)]
    after = [comp([0, 1, 3, 5], [(0, 3, 1), (0, 1, 1), (3, 5, 1)]), comp([2], [], 2), comp([4], [], 3)]
    op = actual_operators(before, after, sy, (0,), center_only=True)
    assert len(op['changes']) == len(op['hflows']) == 1
    assert op['changes'][0][:2] == ('form', 'Cl-H')
    assert 'N:1' in op['hflows'][0][2][0]


def test_before_state_is_actual_not_previous_retained_after():
    view, old = water_fixture()
    case = view.case(6, old)
    assert case['key']['before_states'] == [t['before_state'] for t in case['transitions']]
    assert all('full_before_context' in t and 'full_after_context' in t for t in case['transitions'])


def test_co2_release_by_ligand_bond_break_is_mandatory():
    view, old = water_fixture()
    view.symbols.update({0: 'C', 1: 'O', 2: 'Cl', 3: 'O', 4: 'Cl'})
    view.flow.rows[6] = (6, '', '[0,1,3,4]', '["0-1-1","0-3-1","3-4-1"]', 'CClO2', 3, 3)
    view.flow.rows[8] = (8, '', '[0,1,3]', '["0-1-1","0-3-1"]', 'CO2', 4, 4)
    view.flow.rows[9] = (9, '', '[4]', '[]', 'Cl', 4, 4)
    view.flow.events[3]['after'] = (6,)
    view.flow.events[4] = dict(id=4, frame=4, before=(6,), after=(8, 9), parents=(3,))
    view.histories[0].append((4, 8))
    view.flow.comp.cache_clear()
    case = view.case(8, dict(old, state_component=8, block=4))
    assert case['first_generation_event'] == 4
    assert case['transitions'][-1]['event'] == 4
    assert any(x[:2] == ('break', 'Cl-O') for x in case['key']['operators'][-1]['changes'])


def test_direct_multicenter_h_is_explicit_not_radical_or_unknown():
    sy = {0: 'O', 1: 'H', 2: 'N', 3: 'C'}
    before = [comp([0, 1, 2], [(0, 1, 1), (1, 2, 1)]), comp([3], [], 2)]
    after = [comp([0], []), comp([1, 2, 3], [(1, 2, 1), (1, 3, 1)], 2)]
    result = actual_operators(before, after, sy, (0,), center_only=True)
    assert result['issues'] == [('MULTICENTER_DIRECT', 1)]
    assert len(result['hflows'][0][2]) == len(result['hflows'][0][3]) == 2


@pytest.mark.parametrize('mode,after_count', [('simple', 2), ('fragment', 3), ('oxygenation', 2)])
def test_closed_handoff_net_keeps_all_actual_coproducts(mode, after_count):
    db = model(mode)
    evidence = describe_transfer(FlowView(db), 4)
    events = {r[0]: r for r in db.execute('select * from events')}
    components = {r[0]: r for r in db.execute('select * from components')}
    net, reason = closed_pair_net(events, components, evidence)
    assert reason is None and len(net['after']) == after_count
    assert all(components[c][4] != 'H' for c in net['before'] + net['after'])
    assert 1 in net['before'] and 7 in net['after']


def test_pair_net_never_drops_intervening_cofactor_preparation():
    db = model('prepared_nonreturn')
    evidence = describe_transfer(FlowView(db), 4)
    events = {r[0]: r for r in db.execute('select * from events')}
    components = {r[0]: r for r in db.execute('select * from components')}
    net, reason = closed_pair_net(events, components, evidence)
    assert net is None and reason == 'intervening_cofactor_preparation_requires_full_cluster_net'


def test_pair_net_never_invents_end_censored_recipient():
    db = model('censored')
    evidence = describe_transfer(FlowView(db), 4)
    net, reason = closed_pair_net({r[0]: r for r in db.execute('select * from events')},
                                 {r[0]: r for r in db.execute('select * from components')}, evidence)
    assert net is None and reason == 'consumer_end_censored'


def export_fixture(tmp_path, isolated=False):
    view, old = water_fixture()
    case = view.case(6, old)
    root = tmp_path
    (root / 'runtime/chemical').mkdir(parents=True)
    (root / 'chemical').mkdir()
    source = root / 'source.sqlite'
    with sqlite3.connect(source) as db:
        db.executescript('CREATE TABLE components(id INTEGER PRIMARY KEY,graph TEXT,atoms TEXT,bonds TEXT,formula TEXT,producer INTEGER,born_frame INTEGER); '
            'CREATE TABLE events(id INTEGER PRIMARY KEY,frame INTEGER,before_ids TEXT,after_ids TEXT,parents TEXT,equation TEXT); '
            'CREATE TABLE sources(atom INTEGER,initial_component INTEGER,source TEXT,source_unit TEXT); '
            'CREATE TABLE metadata(key TEXT,value TEXT); INSERT INTO metadata VALUES("frames","10000");')
        for row in view.flow.rows.values():
            c = component(row)
            index = {a: i for i, a in enumerate(c['atoms'])}
            graph = typed_signature(tuple(view.symbols[a] for a in c['atoms']),
                tuple((index[a], index[b], order) for a, b, order in c['bonds']))
            db.execute('insert into components values(?,?,?,?,?,?,?)', (row[0], graph, *row[2:]))
        for eid, e in view.flow.events.items():
            db.execute('insert into events values(?,?,?,?,?,?)', (eid, e['frame'], json.dumps(e['before']),
                json.dumps(e['after']), json.dumps(e['parents']), None))
        db.executemany('insert into sources values(?,?,?,?)', [(a, *s) for a, s in view.sources.items()])
        if isolated:
            db.execute('insert into components values(?,?,?,?,?,?,?)', (8, '[H]', '[1]', '[]', 'H', 1, 1))
            db.execute('update components set producer=1,born_frame=1 where id=5')
            db.execute('insert into events values(?,?,?,?,?,?)', (1, 1, '[2]', '[5,8]', '[]', None))
            db.execute('update events set before_ids="[1,8]",after_ids="[4]",parents="[1]" where id=2')
    hpath = root / 'hflow.sqlite'
    with sqlite3.connect(hpath) as db:
        db.execute('create table hydrogen_flow(component INTEGER,evidence TEXT)')
        with sqlite3.connect(source) as sd:
            if isolated:
                evidence = describe_transfer(FlowView(sd), 8)
                db.execute('insert into hydrogen_flow values(?,?)', (8, json.dumps(evidence)))
            case = CenterView(sd, view.symbols, [6], db).case(6, old)
    ha = root / 'chemical/hydrogen_flow.audit.json'
    ha.write_text(json.dumps(dict(runs=[dict(source=str(root / 'unit.sqlite'), output=str(hpath), output_sha256=digest(hpath))])))
    (root / 'chemical/hydrogen_flow.validation.json').write_text(json.dumps(dict(
        audit_sha256=digest(ha), every_persisted_field_recomputed=True, status='PASS', runs=[dict(
            output=str(hpath), output_sha256=digest(hpath), all_persisted_fields_match=True)])))
    bank = root / 'runtime/chemical/unit.generation.sqlite'
    with sqlite3.connect(bank) as db:
        db.executescript('create table metadata(key TEXT,value TEXT); create table cases(component INTEGER,evidence TEXT);')
        db.executemany('insert into metadata values(?,?)', [('source', str(source)), ('hflow', str(hpath)),
            ('hflow_binding', json.dumps(validated_hflow(root, 'unit')))])
        db.execute('insert into cases values(?,?)', (6, json.dumps(case)))
    (root / 'chemical/validation.json').write_text(json.dumps(dict(passed=True, runs=[dict(
        run='unit', output_sha256=digest(bank), source_files={str(source): digest(source)})])))
    args = SimpleNamespace(output_root=str(root), run='unit', component=6, format='formula', output=str(root / 'export.md'))
    return args


def test_full_export_and_independent_sql_closure(tmp_path):
    args = export_fixture(tmp_path)
    chemical_export(args)
    checked = validate_chemical_export(tmp_path, args.output)
    assert checked['passed'] and checked['events_independently_verified'] == 2
    assert checked['initial_roots_verified'] == 3
    assert checked['orphan_H_formula_equations'] == 0


def test_export_validator_rejects_dropped_branch(tmp_path):
    args = export_fixture(tmp_path)
    chemical_export(args)
    output = Path(args.output)
    output.write_text(output.read_text().replace('### E2 · frame 2', 'omitted event'))
    audit_path = output.with_suffix('.md.audit.json')
    audit = json.loads(audit_path.read_text())
    audit['output_sha256'] = digest(output)
    audit_path.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match='dropped required'):
        validate_chemical_export(tmp_path, args.output)


def test_export_rejects_wrong_final_case(tmp_path):
    args = export_fixture(tmp_path)
    args.component = 999
    with pytest.raises(ValueError, match='not a mapped final case'):
        chemical_export(args)


def test_export_rejects_changed_source(tmp_path):
    args = export_fixture(tmp_path)
    with sqlite3.connect(tmp_path / 'source.sqlite') as db:
        db.execute('update components set formula="fake" where id=2')
    with pytest.raises(ValueError, match='source bytes changed'):
        chemical_export(args)


def test_export_rejects_changed_hflow_bank(tmp_path):
    args = export_fixture(tmp_path, isolated=True)
    with sqlite3.connect(tmp_path / 'hflow.sqlite') as db:
        db.execute('update hydrogen_flow set evidence="{}"')
    with pytest.raises(ValueError, match='H flow bank changed'):
        chemical_export(args)


def test_export_rejects_nonempty_hflow_wal(tmp_path):
    args = export_fixture(tmp_path)
    (tmp_path / 'hflow.sqlite-wal').write_bytes(b'not a sealed snapshot')
    with pytest.raises(ValueError, match='nonempty H flow WAL'):
        chemical_export(args)


@pytest.mark.parametrize('format', ['formula', 'smiles'])
def test_export_all_text_and_same_h_net_semantics(tmp_path, format):
    args = export_fixture(tmp_path, isolated=True)
    args.format = format
    chemical_export(args)
    checked = validate_chemical_export(tmp_path, args.output)
    assert checked['paired_H_evidence_verified'] == 1
    assert checked['closed_compound_nets_verified'] == 1
    assert checked['ordinary_equations_verified'] == 1


@pytest.mark.parametrize('mutation', ['formula', 'smiles', 'recipient', 'ordinary', 'prep', 'netprep', 'netclosure'])
def test_semantic_mutation_rejected_even_with_updated_output_hash(tmp_path, mutation):
    args = export_fixture(tmp_path, isolated=True)
    args.format = 'smiles' if mutation == 'smiles' else 'formula'
    chemical_export(args)
    output = Path(args.output)
    text = output.read_text()
    if mutation in ('formula', 'smiles'):
        # Only change the displayed species, not its actual component reference.
        import re
        text, count = re.subn(r'`[^`]+` \[C3\]', '`FAKE` [C3]', text, count=1)
        assert count == 1
    elif mutation == 'recipient':
        text = text.replace('真实受体 B：`O` [C1]', '真实受体 B：`NH` [C3]')
    elif mutation == 'ordinary':
        text = text.replace('`HO` [C4] + `NH` [C3] →', '`HO` [C4] + `C` [C5] →')
    elif mutation == 'prep':
        text = text.replace('前置：[E1](#e1--frame-1)', '前置：初始组分')
    elif mutation == 'netprep':
        text = text.replace('完整外部制备：`[]`', '完整外部制备：`[1]`')
    else:
        text = text.replace('原始事件：`[1,2]`', '原始事件：`[2]`')
    assert text != output.read_text()
    output.write_text(text)
    audit_path = output.with_suffix('.md.audit.json')
    audit = json.loads(audit_path.read_text())
    audit['output_sha256'] = digest(output)
    audit_path.write_text(json.dumps(audit))
    with pytest.raises(ValueError):
        validate_chemical_export(tmp_path, output)