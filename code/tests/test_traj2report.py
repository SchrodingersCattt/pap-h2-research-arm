import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from _lib.traj2report.core import replay, initialize, counterpart, equation, component, typed_signature, digest, table_hash, derived_hash
from _lib.traj2report.cli import main, check_index, input_identity, validate_one
from _lib.traj2report.export import export
from _lib.traj2report.net import convex_groups, net_block
from _lib.traj2report.closure import collect


def fixture(path, mode='products'):
    db = sqlite3.connect(path)
    db.executescript('''create table metadata(key text primary key,value text);
        create table components(id integer primary key,graph text,atoms text,bonds text,formula text,producer integer,born_frame integer);
        create table events(id integer primary key,frame integer,before_ids text,after_ids text,parents text,equation text);
        create table sources(atom integer primary key,initial_component integer,source text,source_unit text);''')
    db.executemany('insert into metadata values(?,?)', [('frames','5'),('last_traced_frame','4'),('step_fs','10'),('material','"test"'),('seed','1')])
    def c(cid, atoms, formula, producer=0, frame=0, bonds=None, graph=None):
        if bonds is None:
            bonds = [f'{a}-{b}-1' for a,b in zip(atoms, atoms[1:])]
        if graph is None:
            positions = {a:i for i,a in enumerate(atoms)}
            graph = typed_signature(tuple(types[a] for a in atoms), tuple((positions[a],positions[b],o) for a,b,o in (map(int,b.split('-')) for b in bonds)))
        db.execute('insert into components values(?,?,?,?,?,?,?)',
                   (cid,graph,json.dumps(atoms),json.dumps(bonds),formula,producer,frame))
    def e(eid, frame, before, after, parents=()):
        sides = [[component(db.execute('select * from components where id=?',(i,)).fetchone()) for i in side] for side in (before,after)]
        db.execute('insert into events values(?,?,?,?,?,?)',
                   (eid,frame,json.dumps(before),json.dumps(after),json.dumps(parents),equation(*sides)))
    if mode == 'products':
        types = ['C','N','N','H','H','O','O','O','Cl','H']
        c(1,list(range(10)),'CH3ClN2O3')
        c(2,[3,4,5],'H2O',1,1,['3-5-1','4-5-1'],'[H]O[H]')
        c(3,[0,6,7],'CO2',1,1,['0-6-2','0-7-2'],'O=C=O')
        c(4,[1,2],'N2',1,1,['1-2-3'],'N#N')
        c(5,[8,9],'HCl',1,1,['8-9-1'],'[H]Cl')
        e(1,1,[1],[2,3,4,5])
        c(6,list(range(10)),'CH3ClN2O3',2,2)
        e(2,2,[2,3,4,5],[6],[1])
        c(7,[3,4,5],'H2O',3,3,['3-5-1','4-5-1'],'[H]O[H]')
        c(8,[0,6,7],'CO2',3,3,['0-6-2','0-7-2'],'O=C=O')
        c(9,[1,2],'N2',3,3,['1-2-3'],'N#N')
        c(10,[8,9],'HCl',3,3,['8-9-1'],'[H]Cl')
        e(3,3,[6],[7,8,9,10],[2])
        # Same formula and atom graph but a new occurrence: non-net-positive entry.
        c(11,[3,4,5],'H2O',4,4,['3-5-1','4-5-1'],'[H]O[H]')
        e(4,4,[7],[11],[3])
    else:
        types = ['C','N','H','C','N']
        c(1,[0,1,2],'CHN',bonds=['0-1-1','0-2-1'])
        c(2,[3,4],'CN',bonds=['3-4-1'])
        c(3,[0,1],'CN',1,1,['0-1-1'])
        c(4,[2],'H',1,1,graph='[H]')
        e(1,1,[1],[3,4])
        if mode != 'censored':
            acceptor = 3 if mode == 'same' else 2
            atoms, bonds = ([0,1,2],['0-1-1','0-2-1']) if mode == 'same' else ([2,3,4],['3-4-1','2-3-1'])
            if mode == 'multi':
                bonds.append('2-4-1')
            c(5,atoms,'CHN',2,2,bonds)
            e(2,2,[4,acceptor],[5],[1])
    for atom in range(len(types)):
        root = 1 if mode == 'products' or atom < 3 else 2
        db.execute('insert into sources values(?,?,?,?)',(atom,root,'A',f'A:{root}'))
    db.commit()
    return db, dict(enumerate(types))


def configuration(tmp_path, types):
    symbols=['H','C','N','O','Cl','K']
    dump=tmp_path/'dump'
    dump.write_text(f'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n{len(types)}\nITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\nITEM: ATOMS id type\n'+
                    ''.join(f'{a+1} {symbols.index(e)+1}\n' for a,e in types.items()))
    record=dict(id='test_1',material='test',seed=1,path=str(tmp_path/'source.sqlite'),trajectory=str(dump))
    cfg=dict(adapter='cached-component-dag-v1',base='.',frames=5,step_fs=10,model='fixture',variant='fixture',elements_by_lammps_type=symbols,inputs=[record])
    return record,cfg


def seal(out, record, cfg, report):
    identity,_=input_identity(record,cfg,out)
    out.executemany('insert or replace into completion values(?,?)', [
        ('state','complete'),('integrity_version','2'),('source_sha256',digest(record['path'])),
        ('table_sha256',table_hash(out)),('input_identity_sha256',identity),
        ('derived_sha256',derived_hash(out)),
        ('input_record',json.dumps(record)),('input_config',json.dumps(cfg)),('summary',json.dumps(report))])
    out.commit()


def test_census_reentries_nonnet_and_complete_export(tmp_path):
    src = tmp_path/'source.sqlite'
    db, types = fixture(src)
    out = initialize(src,tmp_path/'out.sqlite')
    report = replay(db,5,10,out,types)
    assert report['entries'] == dict(H2O=3,CO2=2,N2=2,HCl=2)
    check_index(out,report)
    record,cfg=configuration(tmp_path,types)
    seal(out,record,cfg,report)
    export(tmp_path/'out.sqlite',11,tmp_path/'path.jsonl')
    rows = [json.loads(x) for x in (tmp_path/'path.jsonl').read_text().splitlines()]
    assert rows[0]['value']['events'] == 4
    assert rows[0]['value']['initial_roots'] == [1]
    assert len([r for r in rows if r['kind']=='initial_source']) == 10
    assert any(r['kind']=='event' and r['value']['target_birth'] for r in rows)
    assert all('reaction_smiles' in r['value'] and 'formula_equation' in r['value'] for r in rows if r['kind']=='net_block')


@pytest.mark.parametrize('mode,expected', [('same','READY'),('different','READY'),('multi','NOT_READY_ambiguous_counterpart'),('censored','NOT_READY_censored')])
def test_same_h_source_sink_no_lifetime_filter(tmp_path,mode,expected):
    db,types = fixture(tmp_path/'source',mode)
    report = replay(db,5,10,atom_types=types)
    assert report['entries']['N2'] == 0
    assert report['hydrogen'] == {expected:1}


@pytest.mark.parametrize('sql,match', [
    ("update events set before_ids='[999]' where id=2",'precursor'),
    ("update events set parents='[4]' where id=2",'parents'),
    ("update components set born_frame=1 where id=1",'source born'),
    ("update components set atoms='[0,6,8]' where id=3",'bond outside|type-map'),
    ("update sources set source='X' where atom=0",'source role|source_unit'),
    ("update components set producer=99 where id=11",'producer'),
])
def test_invalid_graph_rejected(tmp_path,sql,match):
    db,types = fixture(tmp_path/'source')
    db.execute(sql)
    with pytest.raises(ValueError,match=match):
        replay(db,5,10,atom_types=types)


def test_wrong_type_map(tmp_path):
    db,types = fixture(tmp_path/'source')
    types[3]='C'
    with pytest.raises(ValueError,match='type-map'):
        replay(db,5,10,atom_types=types)


def test_no_formula_cancellation_or_wrong_h_counterpart():
    a = dict(id=1,atoms=[0,1],bonds=[(0,1,1)],formula='CH')
    b = dict(id=2,atoms=[2],bonds=[],formula='C')
    assert counterpart(a,1,[b]) == []
    events = {1:(1,1,'[1]','[2]','[]','C -> C')}
    block = net_block([1],events,1)
    assert block['before']==[1] and block['after']==[2]
    assert block['raw_target_birth']==1


def test_convex_handoff_includes_parallel_precursor_branch():
    events = {1:(1,1,'[1]','[2,3]','[]',''),2:(2,2,'[2,9]','[4]','[1]',''),
              3:(3,3,'[3,4]','[5]','[1,2]','')}
    assert convex_groups(events,[(1,3)]) == [[1,2,3]]
    block=net_block([1,2,3],events,3)
    assert block['before']==[1,9] and block['after']==[5]


def test_incomplete_output_rejected(tmp_path):
    src=tmp_path/'source'
    fixture(src)
    out=initialize(src,tmp_path/'out')
    out.close()
    with pytest.raises(ValueError,match='incomplete'):
        export(tmp_path/'out',2,tmp_path/'export')


@pytest.mark.parametrize('mode,extended', [('same',False),('different',True)])
def test_future_h_consumer_complete_sources_and_target_preservation(tmp_path,mode,extended):
    src=tmp_path/'source'
    source,types=fixture(src,mode)
    db=initialize(src,tmp_path/'out')
    replay(source,5,10,db,types)
    db.execute('create index hydrogen_provider on hydrogen(provider)')
    events,components,roots,original,hydrogen,handoffs=collect(db,3)
    assert original=={1}
    assert (2 in events)==extended
    assert (2 in roots)==extended  # acceptor's full initial source branch, not free H
    if extended:
        assert handoffs==[(1,2)]
        assert hydrogen[0]['target_relative_status']=='READY'
        assert len(components)==5
    else:
        assert not handoffs
        assert 'selected_target_consumption' in hydrogen[0]['target_relative_status']


def test_balanced_element_but_wrong_atom_identity(tmp_path):
    db,types=fixture(tmp_path/'source')
    # H substitution preserves formula and element counts, but double-uses H9 and loses H4.
    db.execute("update components set atoms='[3,9,5]',bonds='[\"3-5-1\",\"9-5-1\"]' where id=2")
    with pytest.raises(ValueError,match='wrong atom counterpart'):
        replay(db,5,10,atom_types=types)


def test_same_h_index_records_exact_counterpart_and_lifetime(tmp_path):
    src=tmp_path/'source'
    source,types=fixture(src,'different')
    db=initialize(src,tmp_path/'out')
    replay(source,5,10,db,types)
    h=db.execute('select * from hydrogen').fetchone()
    assert h[1]==2 and h[5]==1 and json.loads(h[8])==[2]
    assert h[4]==10  # no 500-fs acceptance gate


def test_initial_stock_is_not_formation(tmp_path):
    db,types=fixture(tmp_path/'source')
    db.execute("insert into components values(0,'[H]O[H]','[10,11,12]','[\"10-12-1\",\"11-12-1\"]','H2O',0,0)")
    for atom,element in ((10,'H'),(11,'H'),(12,'O')):
        types[atom]=element
        db.execute('insert into sources values(?,?,?,?)',(atom,0,'initial_stock','initial_stock:0'))
    report=replay(db,5,10,atom_types=types)
    assert report['initial_stock']['H2O']==1
    assert report['entries']['H2O']==3


def test_free_h_initial_root_rejected(tmp_path):
    db,types=fixture(tmp_path/'source')
    db.execute("insert into components values(0,'[H]','[10]','[]','H',0,0)")
    db.execute("insert into sources values(10,0,'A','A:0')")
    types[10]='H'
    with pytest.raises(ValueError,match='free-H'):
        replay(db,5,10,atom_types=types)


@pytest.mark.parametrize('command', ['build', 'validate'])
@pytest.mark.parametrize('workers', ['0', '-1', '1.5', 'abc'])
def test_cli_invalid_workers(tmp_path, monkeypatch, capsys, command, workers):
    root = tmp_path/'report'
    monkeypatch.setattr(sys, 'argv', ['traj2report', command, '--input-manifest',
                                    str(tmp_path/'missing.json'), '--output-root', str(root),
                                    '--workers', workers])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert 'positive integer' in capsys.readouterr().err
    assert not root.exists()


def test_cli_sequential_progress(tmp_path, monkeypatch):
    from _lib.traj2report import cli
    source, types = fixture(tmp_path/'source.sqlite')
    source.close()
    _, cfg = configuration(tmp_path, types)
    m = tmp_path/'inputs.json'
    m.write_text(json.dumps(cfg))
    updates = []

    class Progress:
        def __init__(self, **kwargs):
            assert kwargs == dict(total=1, desc='build', unit='trajectory')
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def update(self, n):
            updates.append(n)

    def no_pool(*args, **kwargs):
        pytest.fail('default sequential mode must not start a process pool')

    monkeypatch.setattr(cli, 'tqdm', Progress)
    monkeypatch.setattr(cli, 'ProcessPoolExecutor', no_pool)
    monkeypatch.setattr(sys, 'argv', ['traj2report', 'build', '--input-manifest', str(m),
                                    '--output-root', str(tmp_path/'report')])
    main()
    assert updates == [1]


@pytest.mark.parametrize('corrupt', [False, True])
def test_cli_parallel_checkpoints_and_partial_audit(tmp_path, monkeypatch, corrupt):
    source, types = fixture(tmp_path/'source.sqlite')
    source.close()
    record, cfg = configuration(tmp_path, types)
    second = tmp_path/'second.sqlite'
    other, _ = fixture(second)
    other.execute("update metadata set value='2' where key='seed'")
    other.commit()
    other.close()
    cfg['inputs'].append(dict(record, id='test_2', seed=2, path=str(second)))
    m = tmp_path/'inputs.json'
    m.write_text(json.dumps(cfg))
    root = tmp_path/'report'

    def invoke(command):
        monkeypatch.setattr(sys, 'argv', ['traj2report', command, '--input-manifest', str(m),
                                        '--output-root', str(root), '--workers', '2'])
        main()

    invoke('build')
    checkpoints = {p.name: p.read_bytes() for p in (root/'runtime').glob('*.sqlite')}
    assert set(checkpoints) == {'test_1.sqlite', 'test_2.sqlite'}
    if corrupt:
        with sqlite3.connect(second) as db:
            db.execute("update metadata set value='3' where key='seed'")
        with pytest.raises(ValueError, match='source changed'):
            invoke('validate')
    else:
        invoke('validate')
    audit = json.loads((root/'audit.json').read_text())
    expected = {'test_1'} if corrupt else {'test_1', 'test_2'}
    assert audit['state'] == ('failed' if corrupt else 'complete')
    assert set(audit['inputs']) == set(audit['completions']) == set(audit['source_sha256']) == expected
    assert audit['history'][-1]['state'] == audit['state']
    if corrupt:
        assert 'checks' not in audit and 'integrity_version' not in audit
    else:
        assert sum(audit['total_entries'].values()) == 18
    assert checkpoints == {p.name: p.read_bytes() for p in (root/'runtime').glob('*.sqlite')}


def test_cli_duplicate_ids_rejected_before_workers(tmp_path, monkeypatch):
    from _lib.traj2report import cli
    source, types = fixture(tmp_path/'source.sqlite')
    source.close()
    record, cfg = configuration(tmp_path, types)
    cfg['inputs'].append(dict(record))
    m = tmp_path/'inputs.json'
    m.write_text(json.dumps(cfg))
    root = tmp_path/'report'
    monkeypatch.setattr(cli, 'ProcessPoolExecutor', lambda **kw: pytest.fail('duplicate IDs reached pool'))
    monkeypatch.setattr(sys, 'argv', ['traj2report', 'build', '--input-manifest', str(m),
                                    '--output-root', str(root), '--workers', '2'])
    with pytest.raises(ValueError, match='duplicate input IDs'):
        main()
    assert json.loads((root/'audit.json').read_text())['state'] == 'failed'
    assert not (root/'runtime').exists()


def test_manifest_cli_end_to_end(tmp_path,monkeypatch):
    src=tmp_path/'source.sqlite'
    _,types=fixture(src)
    symbols=['H','C','N','O','Cl','K']
    dump=tmp_path/'dump'
    dump.write_text('ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n10\nITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\nITEM: ATOMS id type\n'+
                    ''.join(f'{a+1} {symbols.index(e)+1}\n' for a,e in types.items()))
    _,cfg=configuration(tmp_path,types)
    m=tmp_path/'inputs.json'
    m.write_text(json.dumps(cfg))
    runs = []
    for command in ('build','validate'):
        monkeypatch.setattr(sys,'argv',['traj2report',command,'--input-manifest',str(m),'--output-root',str(tmp_path/'report')])
        main()
        runs.append(json.loads((tmp_path/'report/audit.json').read_text()))
    audit = runs[-1]
    assert audit['state'] == 'complete' and audit['integrity_version'] == 2
    assert audit['checks'] == dict(typed_topology=True, equation=True, source_copy=True)
    with sqlite3.connect(tmp_path/'report/runtime/test_1.sqlite') as db:
        done = dict(db.execute('select key,value from completion'))
    assert audit['completions']['test_1'] == {k: done[k] for k in (
        'integrity_version', 'source_sha256', 'table_sha256', 'derived_sha256', 'input_identity_sha256')}
    assert [r['command'] for r in audit['history']] == ['build', 'validate']
    assert audit['history'][0]['elapsed_seconds'] == runs[0]['elapsed_seconds']
    assert audit['history'][1]['elapsed_seconds'] == audit['elapsed_seconds']
    assert all(r['completed_inputs'] == ['test_1'] and r['audit_reference'] == 'audit.json'
               for r in audit['history'])
    assert sum(audit['total_entries'].values()) == 9


@pytest.mark.parametrize('sql,match', [
    ("update components set graph='not a smiles' where id=2", 'SMILES'),
    ("update components set bonds='[]' where id=2", 'disconnected|topology'),
    ("update components set bonds='[\"3-5-2\",\"4-5-1\"]' where id=2", 'topology'),
    ("update components set graph='[H][H][O]' where id=2", 'topology'),
    ("update events set equation='H2O -> N2' where id=1", 'stoichiometry'),
    ("update events set equation=NULL where id=1", 'missing nonzero'),
    ("update sources set source_unit='A:other' where atom=0", 'inconsistent source_unit'),
])
def test_chemical_identity_and_equation_corruption_rejected(tmp_path, sql, match):
    db, types = fixture(tmp_path/'source.sqlite')
    db.execute(sql)
    with pytest.raises(ValueError, match=match):
        replay(db, 5, 10, atom_types=types)


def test_extra_raw_atom_rejected(tmp_path):
    db, types = fixture(tmp_path/'source.sqlite')
    types[99] = 'O'
    with pytest.raises(ValueError, match='raw atom set'):
        replay(db, 5, 10, atom_types=types)


def test_net_equation_allows_cancelled_spectator_but_not_wrong_stoichiometry():
    before = [dict(formula=x) for x in ('H2O', 'H', 'HO')]
    after = [dict(formula='H2O'), dict(formula='H2O')]
    assert equation(before, after, 'H + HO -> H2O') == 'H + H2O + HO -> 2 H2O'
    equation(before, before, None)
    with pytest.raises(ValueError, match='stoichiometry'):
        equation(before, after, '2 H + O -> H2O')


@pytest.mark.parametrize('sql', [
    "update events set equation='H2O -> N2' where id=1",
    "update components set graph='[H][H][O]' where id=2",
    "update sources set source_unit='changed' where atom=0",
])
def test_modified_output_copy_rejected(tmp_path, sql):
    src = tmp_path/'source.sqlite'
    source, types = fixture(src)
    output = tmp_path/'out.sqlite'
    out = initialize(src, output)
    report = replay(out, 5, 10, out, types)
    record, cfg = configuration(tmp_path, types)
    seal(out, record, cfg, report)
    out.execute(sql)
    out.commit()
    with pytest.raises(ValueError, match='copied table'):
        validate_one(record, cfg, output)


@pytest.mark.parametrize('key,value', [('material','wrong'), ('seed',9), ('step_fs',20)])
def test_input_identity_drift_rejected(tmp_path, key, value):
    source, types = fixture(tmp_path/'source.sqlite')
    record, cfg = configuration(tmp_path, types)
    if key == 'step_fs':
        cfg[key] = value
    else:
        record[key] = value
        record['id'] = f'{record["material"]}_{record["seed"]}'
    with pytest.raises(ValueError, match='metadata|step_fs'):
        input_identity(record, cfg, source)


@pytest.mark.parametrize('mode,sql', [
    ('different', "update hydrogen set status='NOT_READY_censored'"),
    ('different', 'update hydrogen set provider=2'),
    ('different', 'update hydrogen set consumer=1'),
    ('products', "update targets set formula='N2' where component=2"),
    ('products', 'update targets set event=4 where component=2'),
    ('products', "insert into targets values(1,'H2O',0,'initial')"),
])
@pytest.mark.parametrize('legacy', [False, True])
def test_derived_tampering_rejected(tmp_path, mode, sql, legacy):
    src = tmp_path/'source.sqlite'
    _, types = fixture(src, mode)
    output = tmp_path/'out.sqlite'
    out = initialize(src, output)
    report = replay(out, 5, 10, out, types)
    record, cfg = configuration(tmp_path, types)
    seal(out, record, cfg, report)
    source_hash, copied_hash = digest(src), table_hash(out)
    if legacy:
        out.execute("delete from completion where key='derived_sha256'")
    out.execute(sql)
    out.commit()
    assert digest(src) == source_hash and table_hash(out) == copied_hash
    with pytest.raises(ValueError, match='derived'):
        export(output, 2, tmp_path/'export.jsonl')
    assert not (tmp_path/'export.jsonl').exists()
    with pytest.raises(ValueError, match='derived|same-H|target index'):
        validate_one(record, cfg, output)
    if legacy:
        assert out.execute("select value from completion where key='derived_sha256'").fetchone() is None


def test_v2_seal_requires_full_replay(tmp_path, monkeypatch):
    from _lib.traj2report import cli
    src = tmp_path/'source.sqlite'
    _, types = fixture(src)
    output = tmp_path/'out.sqlite'
    out = initialize(src, output)
    report = replay(out, 5, 10, out, types)
    record, cfg = configuration(tmp_path, types)
    seal(out, record, cfg, report)
    out.execute("delete from completion where key='derived_sha256'")
    out.commit()
    before = dict(out.execute('select key,value from completion'))
    hashes = digest(src), table_hash(out), derived_hash(out)
    with pytest.raises(ValueError, match='unsealed'):
        export(output, 2, tmp_path/'export.jsonl')
    def fail(*args, **kwargs):
        raise ValueError('replay failed')
    with monkeypatch.context() as m:
        m.setattr(cli, 'replay', fail)
        with pytest.raises(ValueError, match='replay failed'):
            validate_one(record, cfg, output)
    assert dict(out.execute('select key,value from completion')) == before
    calls = []
    def checked(*args, **kwargs):
        calls.append(True)
        return replay(*args, **kwargs)
    monkeypatch.setattr(cli, 'replay', checked)
    assert validate_one(record, cfg, output) == report
    assert calls == [True]
    assert dict(out.execute('select key,value from completion')) == {**before, 'derived_sha256': hashes[2]}
    assert (digest(src), table_hash(out), derived_hash(out)) == hashes
    export(output, 2, tmp_path/'export.jsonl')


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('sql', [
    'update hydrogen set consumer=1',
    "update completion set value='changed' where key='summary'",
])
def test_validation_seal_rejects_raced_changes(tmp_path, monkeypatch, legacy, sql):
    from _lib.traj2report import cli
    src = tmp_path/'source.sqlite'
    _, types = fixture(src, 'different')
    output = tmp_path/'out.sqlite'
    out = initialize(src, output)
    report = replay(out, 5, 10, out, types)
    record, cfg = configuration(tmp_path, types)
    seal(out, record, cfg, report)
    if legacy:
        out.execute("delete from completion where key='derived_sha256'")
        out.commit()
    def raced(*args, **kwargs):
        result = replay(*args, **kwargs)
        out.execute(sql)
        out.commit()
        return result
    monkeypatch.setattr(cli, 'replay', raced)
    with pytest.raises(ValueError, match='changed during validation'):
        validate_one(record, cfg, output)
    if legacy:
        assert out.execute("select value from completion where key='derived_sha256'").fetchone() is None


def test_export_temporary_file_cannot_overwrite_database(tmp_path):
    database = tmp_path/'report.jsonl.partial'
    database.write_bytes(b'untouched input')
    with pytest.raises(ValueError, match='overwrite'):
        export(database, 1, tmp_path/'report.jsonl')
    assert database.read_bytes() == b'untouched input'


def test_export_hardlink_alias_rejected(tmp_path):
    database = tmp_path/'source.sqlite'
    database.write_bytes(b'untouched input')
    output = tmp_path/'report.jsonl'
    output.hardlink_to(database)
    with pytest.raises(ValueError, match='overwrite'):
        export(database, 1, output)
    assert database.read_bytes() == b'untouched input'


@pytest.mark.parametrize('destination', ['source', 'trajectory', 'source_alias', 'temporary_alias'])
def test_export_cannot_overwrite_recorded_sources(tmp_path, destination):
    src = tmp_path/'source.sqlite'
    source, types = fixture(src)
    output_db = tmp_path/'out.sqlite'
    out = initialize(src, output_db)
    report = replay(out, 5, 10, out, types)
    record, cfg = configuration(tmp_path, types)
    seal(out, record, cfg, report)
    out.close()
    source.close()
    before = {p: p.read_bytes() for p in (src, Path(record['trajectory']))}
    output = src if destination == 'source' else Path(record['trajectory'])
    if destination in ('source_alias', 'temporary_alias'):
        output = tmp_path/'export.jsonl'
        alias = output if destination == 'source_alias' else output.with_suffix('.jsonl.partial')
        alias.hardlink_to(src)
    with pytest.raises(ValueError, match='overwrite input'):
        export(output_db, 11, output)
    assert all(p.read_bytes() == content for p, content in before.items())


def test_first_input_failure_replaces_stale_audit(tmp_path, monkeypatch):
    from _lib.traj2report import cli
    _, types = fixture(tmp_path/'source.sqlite')
    _, cfg = configuration(tmp_path, types)
    m = tmp_path/'inputs.json'
    m.write_text(json.dumps(cfg))
    root = tmp_path/'report'
    root.mkdir()
    (root/'audit.json').write_text(json.dumps(dict(state='complete', command='build',
                                                  elapsed_seconds=123, inputs={'old': {}})))
    checkpoint = root/'runtime/test_1.sqlite'
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b'prior checkpoint')
    def fail(*args, **kwargs):
        current = json.loads((root/'audit.json').read_text())
        assert current['state'] == 'in_progress' and current['inputs'] == {}
        raise ValueError('first input invalid')
    monkeypatch.setattr(cli, 'validate_one', fail)
    monkeypatch.setattr(sys, 'argv', ['traj2report', 'validate', '--input-manifest', str(m), '--output-root', str(root)])
    with pytest.raises(ValueError, match='first input invalid'):
        main()
    audit = json.loads((root/'audit.json').read_text())
    assert audit['state'] == 'failed' and audit['inputs'] == {}
    assert audit['error'] == 'ValueError: first input invalid'
    assert 'validation' not in audit and 'checks' not in audit
    assert audit['history'][0]['elapsed_seconds'] == 123
    assert checkpoint.read_bytes() == b'prior checkpoint'


def test_pure_report_all_materials_and_scope():
    from _lib.traj2report.report import render_report
    materials = ('DAP-2', 'PAP-2', 'PAP-H2')
    cfg = {'inputs': [dict(id=f'{m}_{s}', material=m) for m in materials for s in (1, 2, 3)]}
    audit = dict(state='complete', command='validate', elapsed_seconds=12,
                 inputs={r['id']: {'entries': dict(H2O=3, CO2=2, N2=2, HCl=2)} for r in cfg['inputs']},
                 total_entries=dict(H2O=27, CO2=18, N2=18, HCl=18), history=[])
    before = json.dumps([cfg, audit], sort_keys=True)
    text = render_report(cfg, audit)
    for value in (*materials, 'H2O', 'CO2', 'N2', 'HCl', '81', '9', 'NOT_COMPUTED',
                  'cached-component-dag-v1', 'reaction_smiles', 'formula_equation',
                  'audit.json', 'A/X', 'K', 'shared DAG'):
        assert value in text
    assert '未批量' in text and '不筛选' in text
    assert json.dumps([cfg, audit], sort_keys=True) == before


@pytest.mark.parametrize('adapter', ['raw-dump', 'timed-component-csv'])
def test_unsupported_manifest_records_failed_attempt(tmp_path, monkeypatch, adapter):
    m = tmp_path/'inputs.json'
    m.write_text(json.dumps({'adapter': adapter}))
    root = tmp_path/'report'
    monkeypatch.setattr(sys, 'argv', ['traj2report', 'build', '--input-manifest', str(m), '--output-root', str(root)])
    with pytest.raises(ValueError, match='only cached'):
        main()
    assert json.loads((root/'audit.json').read_text())['state'] == 'failed'


def test_canonical_manifest_identity_rejected(tmp_path):
    from _lib.traj2report.cli import manifest
    _, types = fixture(tmp_path/'source.sqlite')
    _, cfg = configuration(tmp_path, types)
    cfg['run_manifest'] = 'canonical.json'
    (tmp_path/'canonical.json').write_text(json.dumps(dict(model='different', variant='fixture')))
    m = tmp_path/'inputs.json'
    m.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='canonical model mismatch'):
        manifest(m)


def test_final_success_requires_v2_completion(tmp_path, monkeypatch):
    from _lib.traj2report import cli
    _, types = fixture(tmp_path/'source.sqlite')
    _, cfg = configuration(tmp_path, types)
    m = tmp_path/'inputs.json'
    m.write_text(json.dumps(cfg))
    root = tmp_path/'report'
    monkeypatch.setattr(sys, 'argv', ['traj2report', 'build', '--input-manifest', str(m), '--output-root', str(root)])
    main()
    output = root/'runtime/test_1.sqlite'
    with sqlite3.connect(output) as db:
        db.execute("update completion set value='1' where key='integrity_version'")
    prior = output.read_bytes()
    monkeypatch.setattr(cli, 'validate_one', lambda *a, **kw: {'entries': dict(H2O=3, CO2=2, N2=2, HCl=2)})
    monkeypatch.setattr(sys, 'argv', ['traj2report', 'validate', '--input-manifest', str(m), '--output-root', str(root)])
    with pytest.raises(ValueError, match='legacy'):
        main()
    audit = json.loads((root/'audit.json').read_text())
    assert audit['state'] == 'failed' and audit['completions'] == {}
    assert 'checks' not in audit and 'integrity_version' not in audit
    assert output.read_bytes() == prior