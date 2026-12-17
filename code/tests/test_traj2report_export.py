"""Independent, read-only JSONL verifier; CLI also writes the compact final audit.

No production closure, NET, equation, replay or completion validator is reused.
Large records remain only in the ignored runtime export, not in this audit.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time

import pytest


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)


@lru_cache(maxsize=100000)
def formula(text):
    parts = re.findall(r'([A-Z][a-z]*)(\d*)', text)
    check(parts and ''.join(a+b for a, b in parts) == text, 'invalid formula')
    result = Counter()
    for symbol, count in parts:
        check(not count or int(count) > 0, 'invalid formula coefficient')
        result[symbol] += int(count or 1)
    return result


@lru_cache(maxsize=100000)
def graph(text):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(text, sanitize=False)
    check(mol is not None, 'invalid SMILES')
    check(all(a.GetNumExplicitHs() == 0 for a in mol.GetAtoms()), 'hidden SMILES H')
    return Counter(a.GetSymbol() for a in mol.GetAtoms()), Chem.MolToSmiles(mol)


@lru_cache(maxsize=100000)
def topology(symbols, bonds):
    from rdkit import Chem
    mol = Chem.RWMol()
    for symbol in symbols:
        atom = Chem.Atom(symbol)
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    orders = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for a, b, order in bonds:
        mol.AddBond(a, b, orders[order])
    check(len(Chem.GetMolFrags(mol)) == 1, 'disconnected topology')
    return Chem.MolToSmiles(mol)


def verify_export(path, database):
    """Verify exact source rows, least H-extended closure and both inventory views."""
    started = time.monotonic()
    with closing(readonly(database)) as db:
        db.execute('begin')
        done = dict(db.execute('select * from completion'))
        record = json.loads(done['input_record'])
        config = json.loads(done['input_config'])
        db.execute('attach database ? as original', (Path(record['path']).resolve().as_uri()+'?mode=ro',))
        # Independent first-frame typing, not the production typing helper.
        with open(record['trajectory']) as dump:
            check(dump.readline().strip() == 'ITEM: TIMESTEP', 'dump header')
            check(int(dump.readline()) == 0, 'dump time')
            check(dump.readline().strip() == 'ITEM: NUMBER OF ATOMS', 'dump atoms')
            n = int(dump.readline())
            for _ in range(4):
                dump.readline()
            columns = dump.readline().split()[2:]
            types = {}
            for _ in range(n):
                row = dump.readline().split()
                types[int(row[columns.index('id')])-1] = config['elements_by_lammps_type'][int(row[columns.index('type')])-1]
        # Tuple storage avoids millions of repeated JSON dictionary keys.
        components = {r[0]: (r[1], json.loads(r[2]), json.loads(r[3]), r[4], r[5], r[6])
                      for r in db.execute('select * from original.components')}
        events = {r[0]: (r[1], json.loads(r[2]), json.loads(r[3]), json.loads(r[4]), r[5])
                  for r in db.execute('select * from original.events')}
        hydrogen = {r[0]: list(r) for r in db.execute('select * from hydrogen')}
        sources = {r[0]: list(r) for r in db.execute('select * from original.sources')}
        targets = dict((r[0], list(r)) for r in db.execute('select * from targets'))

    def ancestors(seeds, already=()):
        found, todo = set(), list(seeds)
        while todo:
            eid = todo.pop()
            if eid and eid not in found and eid not in already:
                check(eid in events, 'missing source event')
                found.add(eid)
                todo.extend(events[eid][3])
        return found

    def equation(ids):
        counts = Counter(components[c][3] for c in ids)
        return ' + '.join((str(n)+' ' if n != 1 else '')+f for f, n in sorted(counts.items()))

    def balanced(before, after):
        atoms = [Counter(a for c in side for a in components[c][1]) for side in (before, after)]
        check(atoms[0] == atoms[1] and all(n == 1 for n in atoms[0].values()), 'atom inventory')
        elements = [sum((formula(components[c][3]) for c in side), Counter()) for side in (before, after)]
        check(elements[0] == elements[1], 'element inventory')

    def stripped(cid, h):
        c = components[cid]
        return (frozenset(a for a in c[1] if a != h), frozenset(
            (min(a, b), max(a, b), order) for a, b, order in
            (map(int, bond.split('-')) for bond in c[2]) if h not in (a, b)))

    def neighbors(cid, h):
        return [b if a == h else a for a, b, _ in
                (map(int, bond.split('-')) for bond in components[cid][2]) if h in (a, b)]

    def verify_h(row):
        cid, h, p, q, lifetime, donor, residuals, product, acceptors, ns, status = row
        check(components[cid][1] == [h] and components[cid][3] == 'H', 'same-H identity')
        check(components[cid][4] == p and cid in events[p][2], 'same-H provider')
        donors = [c for c in events[p][1] if h in components[c][1]]
        check(donors == [donor], 'same-H donor')
        residual = [c for c in events[p][2] if stripped(donor, h) == stripped(c, -1)]
        check(json.loads(residuals) == residual, 'same-H residual IDs')
        pn = neighbors(donor, h)
        if q:
            check(cid in events[q][1], 'same-H consumer')
            check([c for c in events[q][2] if h in components[c][1]] == [product], 'same-H product')
            accepted = [c for c in events[q][1] if stripped(product, h) == stripped(c, -1)]
            qn = neighbors(product, h)
            check(json.loads(acceptors) == accepted and json.loads(ns) == [pn, qn], 'same-H acceptor/neighbors')
            check(lifetime == (events[q][0]-events[p][0])*config['step_fs'], 'same-H time')
            expected = 'READY' if len(pn) == len(qn) == len(residual) == len(accepted) == 1 else 'NOT_READY_ambiguous_counterpart'
            check(status == expected, 'same-H status')
        else:
            check(status == 'NOT_READY_censored', 'same-H censored status')

    counts, statuses = Counter(), Counter()
    seen_components, seen_events, seen_h, seen_sources = set(), set(), set(), set()
    membership = {}
    previous_component = previous_event = -1
    phase = -1
    raw_births = net_births = 0
    stages = {k: i for i, k in enumerate(('coverage', 'component', 'event', 'hydrogen', 'net_block', 'initial_source'))}
    with Path(path).open() as stream:
        for line in stream:
            item = json.loads(line)
            kind, v = item['kind'], item['value']
            check(kind in stages and stages[kind] >= phase, 'record order')
            phase = stages[kind]
            counts[kind] += 1
            if kind == 'coverage':
                check(counts[kind] == 1, 'duplicate coverage')
                coverage = v
                target, _, birth, _ = v['target']
                check(targets.get(target) == v['target'] and v['raw_birth_event'] == birth, 'target marker')
                original = ancestors([birth])
                # Forward unsafe propagation and a worklist fixed point are independent
                # of collect(): never call the production closure or NET implementation.
                unsafe = set()
                for eid in sorted(events):
                    e = events[eid]
                    if target in e[1] or any(p in unsafe for p in e[3]):
                        unsafe.add(eid)
                by_provider = defaultdict(list)
                for h in hydrogen.values():
                    by_provider[h[2]].append(h)
                expected_events = set(original)
                todo = list(original)
                expected_h = {}
                while todo:
                    eid = todo.pop()
                    for h in by_provider[eid]:
                        status = ('NOT_READY_future_consumer_requires_selected_target_consumption'
                                  if h[3] in unsafe else h[-1])
                        expected_h[h[0]] = status
                        if status == 'READY':
                            additions = ancestors([h[3]], expected_events)
                            expected_events.update(additions)
                            todo.extend(additions)
                check(not expected_events & unsafe, 'target consumed in context')
                expected_components = {target}
                for eid in expected_events:
                    expected_components.update(events[eid][1])
                    expected_components.update(events[eid][2])
                roots = {c for c in expected_components if components[c][4] == 0}
                check(v['initial_roots'] == sorted(roots), 'complete initial roots')
                stock, net_stock = set(roots), set(roots)
                check(v['events'] == len(expected_events) and v['components'] == len(expected_components), 'coverage counts')
                check(v['raw_target_prerequisite_events'] == len(original), 'raw closure count')
                check(v['hydrogen_complete'] == all(s == 'READY' for s in expected_h.values()), 'H complete flag')
                check(v['all_H_normalized_linearizations'] == 'NOT_COMPUTED', 'linearization claim')
            elif kind == 'component':
                cid = v['id']
                check(cid > previous_component and cid in expected_components, 'component order/scope')
                previous_component = cid
                c = components[cid]
                check((v['smiles'], v['atoms'], v['bonds'], v['formula'], v['producer'], v['born_frame']) == c, 'source component mismatch')
                inventory = Counter(types[a] for a in c[1])
                check(len(set(c[1])) == len(c[1]) and inventory == formula(c[3]), 'typed formula')
                gi, gs = graph(c[0])
                positions = {a: i for i, a in enumerate(c[1])}
                bonds = tuple((positions[a], positions[b], o) for a, b, o in (map(int, b.split('-')) for b in c[2]))
                check(gi == inventory and gs == topology(tuple(types[a] for a in c[1]), bonds), 'typed topology')
                seen_components.add(cid)
            elif kind == 'event':
                eid = v['id']
                check(eid > previous_event and eid in expected_events, 'event order/scope')
                previous_event = eid
                frame, before, after, parents, raw = events[eid]
                check((v['frame'], v['before'], v['after'], v['parents'], v['raw_equation']) == events[eid], 'source event/parents mismatch')
                check(set(parents) == {components[c][4] for c in before if components[c][4]}, 'parent producers')
                check(set(parents) <= seen_events, 'missing parents')
                check(set(before) <= stock and not set(after) & stock, 'raw inventory replay')
                check(all(components[c][4:] == (eid, frame) for c in after), 'after producer/time')
                check(set(before+after) <= seen_components, 'missing components')
                balanced(before, after)
                check(v['equation'] == equation(before)+' -> '+equation(after), 'event formula equation')
                check(v['target_birth'] == (eid == birth), 'hidden raw birth')
                check(v['in_raw_target_prerequisites'] == (eid in original), 'raw/context membership')
                raw_births += v['target_birth']
                stock.difference_update(before)
                stock.update(after)
                seen_events.add(eid)
            elif kind == 'hydrogen':
                h = v['record']
                check(h[0] not in seen_h and hydrogen.get(h[0]) == h, 'source same-H row')
                check(v['target_relative_status'] == expected_h.get(h[0]), 'target-relative same-H')
                verify_h(h)
                statuses[v['target_relative_status']] += 1
                seen_h.add(h[0])
            elif kind == 'net_block':
                ids = v['raw_events']
                check(ids and len(ids) == len(set(ids)) and set(ids) <= seen_events, 'NET event scope')
                check(not set(ids) & membership.keys(), 'NET duplicate partition')
                group = set(ids)
                check(all(p in group or p in membership for e in ids for p in events[e][3]), 'NET dependency order')
                before = set(c for e in ids for c in events[e][1])
                after = set(c for e in ids for c in events[e][2])
                internal = before & after
                b, a = sorted(before-internal), sorted(after-internal)
                check((v['before'], v['after'], v['internal_occurrences']) == (b, a, sorted(internal)), 'NET occurrence boundaries')
                check(v['raw_target_birth'] == (birth if birth in group else None), 'hidden NET birth')
                net_births += v['raw_target_birth'] is not None
                check(set(b) <= net_stock and not set(a) & net_stock, 'NET inventory replay')
                balanced(b, a)
                check(v['formula_equation'] == equation(b)+' -> '+equation(a), 'wrong NET formula')
                check(v['reaction_smiles'] == '>>'.join('.'.join(components[c][0] for c in side) for side in (b, a)), 'wrong NET SMILES boundary')
                net_stock.difference_update(b)
                net_stock.update(a)
                membership.update((e, counts[kind]) for e in ids)
            else:
                check(v[0] not in seen_sources and sources.get(v[0]) == v and v[1] in roots, 'source root record')
                seen_sources.add(v[0])
    check(counts['coverage'] == 1, 'missing coverage')
    check(seen_components == expected_components and seen_events == expected_events, 'excluded or missing events/components')
    check(seen_h == expected_h.keys(), 'missing same-H records')
    check(seen_sources == {a for a, r in sources.items() if r[1] in roots} == {a for c in roots for a in components[c][1]}, 'missing initial sources')
    check(membership.keys() == seen_events, 'incomplete NET partition')
    check(stock == net_stock and target in stock, 'final target inventory')
    check(raw_births == net_births == int(birth != 0), 'birth markers')
    for cid, status in expected_h.items():
        if status == 'READY':
            h = hydrogen[cid]
            check(membership[h[2]] == membership[h[3]], 'same-H p/q NET split')
    return dict(passed=True, target=coverage['target'], records=dict(counts),
                raw_target_prerequisite_events=len(original), context_events=len(seen_events-original),
                root_components=len(roots), final_live_components=len(stock), hydrogen_status=dict(statuses),
                raw_birth_markers=raw_births, net_birth_markers=net_births,
                bytes=Path(path).stat().st_size, sha256=sha256(path), elapsed_seconds=time.monotonic()-started,
                checks=['exact source rows and least unrestricted target-preserving H closure',
                        'all component typed topology and formula/SMILES inventories',
                        'every event parent/producer and chronological live inventory replay',
                        'identical-H atom, donor/residual/acceptor IDs, p/q and lifetime',
                        'complete initial roots and atom-level source records',
                        'raw and NET target birth markers exactly once',
                        'complete NET partition, dependency order and READY p/q contraction',
                        'every NET occurrence boundary, formula and reaction SMILES stoichiometry',
                        'raw/NET final inventories identical; target retained; no excluded events'])


@pytest.fixture
def exported(tmp_path):
    from test_traj2report import fixture, configuration, seal
    from _lib.traj2report.core import initialize, replay
    from _lib.traj2report.export import export
    source = tmp_path/'source.sqlite'
    db, types = fixture(source)
    out = tmp_path/'out.sqlite'
    with closing(initialize(source, out)) as target:
        report = replay(db, 5, 10, target, types)
        record, cfg = configuration(tmp_path, types)
        seal(target, record, cfg, report)
    db.close()
    path = tmp_path/'export.jsonl'
    export(out, 11, path)
    return path, out


def test_verify_export_positive(exported):
    result = verify_export(*exported)
    assert result['passed'] and result['records']['event'] == 4


@pytest.mark.parametrize('damage,match', [
    ('parents', 'parents'), ('formula', 'NET formula'), ('birth', 'hidden raw birth'),
    ('net_birth', 'hidden NET birth'), ('smiles', 'NET SMILES'),
    ('source', 'missing initial sources'), ('event', 'NET event scope|missing parents'),
])
def test_verify_export_rejects(exported, damage, match):
    path, database = exported
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if damage == 'parents':
        next(r['value'] for r in rows if r['kind'] == 'event' and r['value']['parents'])['parents'] = []
    elif damage in ('formula', 'smiles', 'net_birth'):
        blocks = [r['value'] for r in rows if r['kind'] == 'net_block']
        if damage == 'net_birth':
            next(b for b in blocks if b['raw_target_birth'])['raw_target_birth'] = None
        else:
            blocks[0]['formula_equation' if damage == 'formula' else 'reaction_smiles'] = 'H2 -> H2'
    elif damage == 'birth':
        next(r['value'] for r in rows if r['kind'] == 'event' and r['value']['target_birth'])['target_birth'] = False
    else:
        index = next(i for i, r in enumerate(rows) if r['kind'] == ('initial_source' if damage == 'source' else 'event'))
        del rows[index]
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError, match=match):
        verify_export(path, database)


@pytest.mark.parametrize('mode', ['same', 'different', 'multi', 'censored'])
def test_verify_export_h_context(tmp_path, mode):
    from test_traj2report import fixture, configuration, seal
    from _lib.traj2report.core import initialize, replay
    from _lib.traj2report.export import export
    source = tmp_path/'source.sqlite'
    db, types = fixture(source, mode)
    out = tmp_path/'out.sqlite'
    with closing(initialize(source, out)) as target:
        report = replay(db, 5, 10, target, types)
        # The fixture's non-target CN is explicitly indexed only for this unit test.
        target.execute("insert into targets values(3,'CN',1,'entry')")
        record, cfg = configuration(tmp_path, types)
        seal(target, record, cfg, report)
    db.close()
    path = tmp_path/'export.jsonl'
    export(out, 3, path)
    assert verify_export(path, out)['passed']


def inspect_final_validation(audit_path):
    """Metadata/seal cross-check and original-source census, NOT another full replay."""
    audit_path = Path(audit_path)
    audit = json.loads(audit_path.read_text())
    check(audit['state'] == 'complete' and audit['command'] == 'validate', 'final validation state')
    check(audit['integrity_version'] == 2 and all(audit['checks'][k] is True
          for k in ('typed_topology', 'equation', 'source_copy')), 'final validation checks')
    ids = set(audit['requested_inputs'])
    check(ids == audit['inputs'].keys() == audit['completions'].keys(), 'incomplete final inputs')
    check(sha256(audit['input_manifest']) == audit['manifest_sha256'], 'manifest changed')
    entries, totals, inspected = Counter(), Counter(), {}
    for name in sorted(ids):
        with closing(readonly(audit_path.parent/'runtime'/f'{name}.sqlite')) as db:
            done = dict(db.execute('select * from completion'))
        check(done['state'] == 'complete' and done['integrity_version'] == '2', 'completion v2')
        for key, value in audit['completions'][name].items():
            check(done[key] == value, 'audit/completion seal mismatch')
        for key in ('source_sha256', 'table_sha256', 'derived_sha256', 'input_identity_sha256'):
            check(re.fullmatch('[0-9a-f]{64}', done[key]), 'missing completion seal')
        check(json.loads(done['summary']) == audit['inputs'][name], 'completion summary mismatch')
        record = json.loads(done['input_record'])
        source = Path(record['path'])
        wal = Path(str(source.resolve())+'-wal')
        check(not wal.exists() or wal.stat().st_size == 0, 'source WAL')
        check(sha256(source) == done['source_sha256'] == audit['source_sha256'][name], 'original source hash')
        with closing(readonly(source)) as db:
            # No hard-coded species filter: census ALL formulas, then compare audit keys.
            census = dict(db.execute('select formula,count(*) from components where producer != 0 group by formula'))
            ncomponents = db.execute('select count(*) from components').fetchone()[0]
            nevents = db.execute('select count(*) from events').fetchone()[0]
        actual = {f: census.get(f, 0) for f in audit['total_entries']}
        check(actual == audit['inputs'][name]['entries'], 'original-source census mismatch')
        check((ncomponents, nevents) == (audit['inputs'][name]['components'], audit['inputs'][name]['events']), 'original global counts')
        check(sha256(source) == done['source_sha256'], 'source changed during census')
        entries.update(actual)
        totals.update(components=ncomponents, events=nevents)
        inspected[name] = dict(state=done['state'], **audit['completions'][name])
    check(dict(entries) == audit['total_entries'], 'global entries mismatch')
    return dict(reference=str(audit_path), sha256=sha256(audit_path), state=audit['state'],
                command=audit['command'], checks=audit['checks'], inputs_complete=len(ids),
                completion_seals=inspected, source_counts=dict(totals), entries=dict(entries),
                total_entries=sum(entries.values()), source_hashes_recomputed=True,
                scope='Completion metadata compared with final audit; original source hashes and all-formula census recomputed. No nine-input replay or copied/derived resealing.',
                elapsed_seconds=audit['elapsed_seconds'])


def export_appendix(audit):
    """Pure reproducible appendix; leave the production report renderer unchanged."""
    result = audit['export_verification']
    return ('\n## 最终导出实现压力测试\n'
            '\n当前证据：[export.audit.json](export.audit.json)，替代旧版 22-test/v1 审计。'
            '仅检验导出实现，不是代表路径目录，不限制任意目标查询。\n\n'
            f'- 输入：`{audit["database"]}`；目标 component：`{result["target"][0]}`。\n'
            f'- 输出：`{audit["output"]}`；原始前置事件 {result["raw_target_prerequisite_events"]:,}，'
            f'含 H 后续上下文事件 {result["records"]["event"]:,}，NET 块 {result["records"]["net_block"]:,}。\n'
            '- 独立逐记录核对原始源库、typed topology、库存重放、全部父事件、same-H p/q、初始来源、'
            '原始出生标记和 NET 分区/顺序/公式/SMILES；非仅核对总数。\n'
            f'- 当前回归测试：{audit["unit_tests"]["passed"]} passed；命令：`{audit["unit_tests"]["command"]}`。\n'
            '- 九输入完整验证状态与封印另见 `audit.json`；本次只独立复核其元数据及原始源库哈希/全公式 census，不重跑完整验证。\n'
            '- shared DAG 穷尽已观测目标实例，不等于语义机理家族；家族去重与全部目标 H-normalized 导出仍为 '
            '`NOT_COMPUTED`，歧义 H 保留 `NOT_READY`。\n\n'
            '复现（仓库根目录；先运行上面的 export 命令生成该 JSONL）：\n'
            f'`{audit["reproduce"]}`\n')


def main():
    import subprocess
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', required=True, type=Path)
    parser.add_argument('--export', dest='export_path', required=True, type=Path)
    parser.add_argument('--final-audit', required=True, type=Path)
    parser.add_argument('--write-audit', required=True, type=Path)
    parser.add_argument('--readme', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    # This CLI deliberately allows only the two compact output artifacts.
    check(args.write_audit.resolve() == args.final_audit.parent.resolve()/'export.audit.json', 'audit output path')
    check(args.readme.resolve() == args.final_audit.parent.resolve()/'README.md', 'README output path')
    core = [root/'scripts/traj2report.py', *sorted((root/'scripts/_lib/traj2report').glob('*.py')), Path(__file__).resolve()]
    hashes = {str(p.relative_to(root)): sha256(p) for p in core}
    database_hash = sha256(args.database)
    print('Inspecting final metadata and original-source census (no full validation)', flush=True)
    full = inspect_final_validation(args.final_audit)
    print('Verifying every exported record and independent closure', flush=True)
    result = verify_export(args.export_path, args.database)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    test_args = ['-m', 'pytest', '-q', 'tests/test_traj2report.py', 'tests/test_traj2report_export.py']
    tests = subprocess.run([sys.executable, *test_args], cwd=root, text=True, capture_output=True, check=True)
    print(tests.stdout, flush=True)
    match = re.search(r'(\d+) passed', tests.stdout)
    check(match is not None, 'missing successful test count')
    check(sha256(args.database) == database_hash, 'export database changed')
    check(all(sha256(root/p) == h for p, h in hashes.items()), 'code changed during verification')
    check(sha256(args.final_audit) == full['sha256'], 'final audit changed')
    command = 'python tests/test_traj2report_export.py ' + ' '.join(
        f'{flag} {value}' for flag, value in [('--database', args.database), ('--export', args.export_path),
        ('--final-audit', args.final_audit), ('--write-audit', args.write_audit), ('--readme', args.readme)])
    audit = dict(schema='traj2report-export-audit-v2', passed=True,
                 purpose='Unrestricted export implementation stress test only; NOT representative catalog scope',
                 database=str(args.database.relative_to(args.final_audit.parent)),
                 database_sha256=database_hash, output=str(args.export_path.relative_to(args.final_audit.parent)),
                 code_sha256=hashes, export_verification=result, global_full_validation=full,
                 unit_tests=dict(passed=int(match[1]), command='python '+' '.join(test_args)),
                 semantic_mechanism_families='NOT_COMPUTED', all_target_normalized_exports='NOT_COMPUTED',
                 all_readable_exports_rendered=False, ambiguous_H='NOT_READY', reproduce=command)
    sys.path.insert(0, str(root/'scripts'))
    from _lib.traj2report.report import render_report
    # Reuse the pure production renderer; no build/validate and no core changes.
    with closing(readonly(args.database)) as db:
        config = json.loads(dict(db.execute('select * from completion'))['input_config'])
    readme = render_report(config, json.loads(args.final_audit.read_text())) + export_appendix(audit)
    args.write_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False)+'\n')
    args.readme.write_text(readme)
    print('FINAL_EXPORT_AUDIT_PASS', args.write_audit, flush=True)


if __name__ == '__main__':
    main()