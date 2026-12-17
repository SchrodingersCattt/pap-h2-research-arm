"""Synthetic full-graph acceptance tests; no production totals or coarse classes."""
import json
import re
import sqlite3
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from scripts._lib.traj2report import equations as eq
from scripts._lib.traj2report.chemical import SCHEMA as GENERATION_SCHEMA
from scripts._lib.traj2report.cli import input_identity
from scripts._lib.traj2report.core import derived_hash, digest, table_hash, typed_signature
from scripts._lib.traj2report.hydrogen_flow import FlowView, describe_transfer, validated_hflow


class Graph:
    def __init__(self, symbols):
        self.symbols, self.components, self.events, self.sources = symbols, {}, {}, {}

    def compound(self, atoms, bonds=(), producer=0):
        cid = len(self.components) + 1
        atoms = tuple(atoms)
        counts = {}
        for a in atoms:
            counts[self.symbols[a]] = counts.get(self.symbols[a], 0) + 1
        # Formula canonical spelling used by the source bank (HCl, not ClH).
        order = sorted(counts)
        if 'C' in counts:
            order = ['C'] + (['H'] if 'H' in counts else []) + sorted(set(counts) - {'C', 'H'})
        if set(counts) == {'Cl', 'H'}:
            order = ['H', 'Cl']
        formula = ''.join(s + (str(counts[s]) if counts[s] > 1 else '') for s in order)
        idx = {a: i for i, a in enumerate(atoms)}
        graph = typed_signature(tuple(self.symbols[a] for a in atoms),
                                tuple((idx[a], idx[b], n) for a, b, n in bonds))
        self.components[cid] = (cid, graph, json.dumps(atoms),
                                json.dumps([f'{a}-{b}-{n}' for a, b, n in bonds]), formula,
                                producer, producer)
        if not producer:
            role = 'A' if 'C' in counts else 'X'
            for a in atoms:
                self.sources[a] = (cid, role, f'{role}{cid}')
        return cid

    def event(self, before, products):
        eid = len(self.events) + 1
        after = [self.compound(atoms, bonds, eid) for atoms, bonds in products]
        parents = sorted({self.components[c][5] for c in before} - {0})
        self.events[eid] = (eid, eid, json.dumps(before), json.dumps(after), json.dumps(parents), None)
        return after

    def db(self, path=':memory:'):
        db = sqlite3.connect(path)
        db.executescript('''CREATE TABLE components(id INTEGER PRIMARY KEY,graph TEXT,atoms TEXT,
            bonds TEXT,formula TEXT,producer INTEGER,frame INTEGER);
            CREATE TABLE events(id INTEGER PRIMARY KEY,frame INTEGER,before_ids TEXT,
            after_ids TEXT,parents TEXT,equation TEXT);
            CREATE TABLE sources(atom INTEGER PRIMARY KEY,component INTEGER,role TEXT,unit TEXT);
            CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);''')
        db.executemany('insert into components values(?,?,?,?,?,?,?)', self.components.values())
        db.executemany('insert into events values(?,?,?,?,?,?)', self.events.values())
        db.executemany('insert into sources values(?,?,?,?)', ((a, *r) for a, r in self.sources.items()))
        db.executemany('insert into metadata values(?,?)', [('frames', '20'), ('step_fs', '1')])
        db.commit()
        return db

    def hrows(self):
        with self.db() as db:
            view = FlowView(db)
            return [(c, json.dumps(describe_transfer(view, c))) for c, r in self.components.items() if r[4] == 'H']

    def cases(self):
        consumed = {c for e in self.events.values() for c in json.loads(e[2])}
        result = []
        for cid, row in self.components.items():
            if cid in consumed or row[4] not in eq.TARGETS:
                continue
            eid = row[5]
            pending, ancestors = [eid], set()
            while pending:
                e = pending.pop()
                if e and e not in ancestors:
                    ancestors.add(e)
                    pending.extend(json.loads(self.events[e][4]))
            result.append(dict(component=cid, formula=row[4], source_dag_root=eid, final_birth=eid,
                mainline='historical-label', preparation_route=f'variant-{cid}',
                first_generation_event=eid, first_generation_component=cid,
                first_nn_event=None, productive_nn_event=None, failed_nn_attempts=[],
                transitions=[dict(event=e) for e in sorted(ancestors)],
                witness=[dict(event=e, before=json.loads(self.events[e][2]), after=json.loads(self.events[e][3]),
                              disposition='generation_step') for e in sorted(ancestors)],
                final_origins=[dict(atom=a, element=self.symbols[a], initial_component=self.sources[a][0],
                                    role=self.sources[a][1], unit=self.sources[a][2]) for a in json.loads(row[2])]))
        return result

    def plan(self, cases=None, hrows=None):
        return eq.plan_equations(self.events, self.components, self.cases() if cases is None else cases,
                                 self.hrows() if hrows is None else hrows, 20)


def intervening():
    g = Graph({0: 'C', 1: 'H', 2: 'Cl'})
    donor = g.compound((0, 1), ((0, 1, 1),))
    chlorine = g.compound((2,))
    carbon, h = g.event([donor], [((0,), ()), ((1,), ())])
    cofactor, = g.event([carbon, chlorine], [((0, 2), ((0, 2, 1),))])
    carbon, chlorine = g.event([cofactor], [((0,), ()), ((2,), ())])
    g.event([h, chlorine], [((1, 2), ((1, 2, 1),))])
    return g


def external(overlap=False, censored=False):
    # Water is born at p, but p's co-product H goes to an external N recipient.
    symbols = {0: 'O', 1: 'H', 2: 'H', 3: 'H', 4: 'Cl', 5: 'N', 6: 'H' if overlap else 'C'}
    g = Graph(symbols)
    donor = g.compound((0, 1, 2, 3, 4), ((0, 1, 1), (0, 2, 1), (0, 4, 1), (4, 3, 1)))
    recipient_source = g.compound((5, 6), ((5, 6, 1),))
    water, chlorine, h = g.event([donor], [((0, 1, 2), ((0, 1, 1), (0, 2, 1))), ((4,), ()), ((3,), ())])
    if not censored:
        n, other = g.event([recipient_source], [((5,), ()), ((6,), ())])
        if overlap:
            g.event([n, h, other], [((3, 5, 6), ((3, 5, 1), (5, 6, 1)))])
        else:
            g.event([n, h], [((3, 5), ((3, 5, 1),))])
    return g


def sealed_fixture(root, run='DAP-2_1', wal=False):
    """Actual sqlite/hash/seal integration, including independent audit bindings."""
    g = external(overlap=True)
    runtime = root / 'runtime'
    (runtime / 'chemical').mkdir(parents=True, exist_ok=True)
    (root / 'chemical').mkdir(exist_ok=True)
    original, source = root / f'{run}.original.sqlite', runtime / f'{run}.sqlite'
    g.db(original).close()
    db = g.db(source)
    dump = root / f'{run}.dump.lammpstrj'
    names = ['H', 'C', 'N', 'O', 'Cl', 'K']
    dump.write_text('ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n7\nITEM: BOX BOUNDS pp pp pp\n'
                    '0 10\n0 10\n0 10\nITEM: ATOMS id type\n' +
                    ''.join(f'{a + 1} {names.index(s) + 1}\n' for a, s in g.symbols.items()))
    record = dict(id=run, material=run.split('_')[0], seed=int(run.split('_')[1]), path=str(original), trajectory=str(dump))
    cfg = dict(model='test', variant='test', frames=20, step_fs=1, elements_by_lammps_type=names)
    db.executescript('CREATE TABLE completion(key TEXT PRIMARY KEY,value TEXT);'
                     'CREATE TABLE targets(component INTEGER PRIMARY KEY);'
                     'CREATE TABLE hydrogen(component INTEGER PRIMARY KEY);')
    identity, _ = input_identity(record, cfg, db)
    seals = dict(integrity_version='2', table_sha256=table_hash(db), derived_sha256=derived_hash(db),
                 source_sha256=digest(original), input_identity_sha256=identity)
    db.executemany('insert into completion values(?,?)', dict(seals, state='complete',
                   input_record=json.dumps(record), input_config=json.dumps(cfg)).items())
    db.commit()
    if wal:
        db.execute('pragma journal_mode=wal')
        db.execute('pragma wal_autocheckpoint=0')
        db.execute("insert into completion values('wal_fixture','preserve these original bytes')")
        db.commit()
        # The write connection deliberately remains open to preserve nonempty WAL.
    else:
        db.close()
    hpath = runtime / 'chemical' / f'{run}.hflow.sqlite'
    with sqlite3.connect(hpath) as hb:
        hb.executescript('CREATE TABLE hydrogen_flow(component INTEGER PRIMARY KEY,evidence TEXT);'
                         'CREATE TABLE completion(key TEXT PRIMARY KEY,value TEXT);')
        hb.executemany('insert into hydrogen_flow values(?,?)', g.hrows())
        hb.executemany('insert into completion values(?,?)', [('state', 'complete'),
            ('summary', json.dumps(dict(source=str(source), source_completion_seals=seals)))])
    ap = root / 'chemical/hydrogen_flow.audit.json'
    audit = json.loads(ap.read_text()) if ap.exists() else dict(runs=[])
    audit['runs'].append(dict(source=str(source), output=str(hpath), output_sha256=digest(hpath)))
    ap.write_text(json.dumps(audit))
    (root / 'chemical/hydrogen_flow.validation.json').write_text(json.dumps(dict(
        status='PASS', audit_sha256=digest(ap), every_persisted_field_recomputed=True,
        runs=[dict(output=r['output'], output_sha256=r['output_sha256'], all_persisted_fields_match=True)
              for r in audit['runs']])))
    binding = validated_hflow(root, run)
    bank = runtime / 'chemical' / f'{run}.generation.sqlite'
    with sqlite3.connect(bank) as c:
        c.executescript('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);'
                        'CREATE TABLE cases(component INTEGER PRIMARY KEY,mainline TEXT,preparation_route TEXT,evidence TEXT);')
        c.executemany('insert into metadata values(?,?)', dict(state='complete', schema=GENERATION_SCHEMA,
            source=str(source), hflow=str(hpath), hflow_binding=json.dumps(binding),
            source_seals=json.dumps(seals), record=json.dumps(record), config=json.dumps(cfg)).items())
        c.executemany('insert into cases values(?,?,?,?)',
                      [(x['component'], x['mainline'], x['preparation_route'], json.dumps(x)) for x in g.cases()])
    vp = root / 'chemical/validation.json'
    validation = json.loads(vp.read_text()) if vp.exists() else dict(passed=True, all_case_mappings_recomputed=True, runs=[])
    validation['runs'].append(dict(run=run, output=str(bank), source_files=eq.snapshot((source, original))))
    for item in validation['runs']:
        with sqlite3.connect(item['output']) as c:
            c.execute('update metadata set value=? where key="hflow_binding"',
                      (json.dumps(validated_hflow(root, item['run'])),))
        item['output_sha256'] = digest(item['output'])
    vp.write_text(json.dumps(validation))
    (root / 'README.md').write_text('Preserve original report.\n')
    (root / 'export.audit.json').write_text('{"original":true}\n')
    return g, db if wal else None


class EquationPlanningTests(unittest.TestCase):
    def test_retired_local_index_cli_fails_before_any_rebuild(self):
        from unittest.mock import patch
        from scripts._lib.traj2report.cli import main
        with patch('sys.argv', ['traj2report.py', 'chemical-report', '--input-manifest',
                               'nonexistent.json', '--output-root', 'unused']):
            with self.assertRaisesRegex(ValueError, 'retired'):
                main()

    def test_retired_index_writer_cannot_recreate_deleted_documents(self):
        from scripts._lib.traj2report.chemical_report import write_reports
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'retired'):
                write_reports(root, [])
            self.assertEqual(list(root.iterdir()), [])

    def test_withdrawn_coarse_cli_does_not_emit_chemical_claims(self):
        from unittest.mock import patch
        from scripts._lib.traj2report.cli import main
        with patch('sys.argv', ['traj2report.py', 'coarse-report', '--output-root', 'unused']):
            with self.assertRaisesRegex(ValueError, 'withdrawn'):
                main()

    def test_old_index_writer_cannot_replace_published_equations(self):
        from scripts._lib.traj2report.chemical_report import write_reports
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'chemical').mkdir()
            (root / 'chemical/equations.audit.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'do not overwrite'):
                write_reports(root, [])

    def test_larger_dependency_convex_handoff(self):
        g = intervening()
        plan = g.plan()
        self.assertEqual(plan['groups'], [[1, 2, 3, 4]])
        obj = eq.boundary(plan['groups'][0], g.events, g.components)
        self.assertEqual(obj['formula_equation'], 'CH + Cl -> C + HCl')
        self.assertEqual(obj['isolated_H'], [])

    def test_external_recipient_and_its_full_preparation_imported(self):
        g = external()
        p = g.plan()
        self.assertEqual(p['ancestry_events_by_product']['H2O'], 1)
        self.assertTrue(all(p['masks'][p['event_group'][e]] == 1 for e in (1, 2, 3)))
        self.assertEqual(p['groups'][p['event_group'][1]], [1, 3])
        self.assertNotEqual(p['event_group'][1], p['event_group'][2])

    def test_overlapping_h_no_ready_only_filter(self):
        g = external(overlap=True)
        self.assertIn('COUPLED_TRANSFER', {json.loads(t)['classification'] for _, t in g.hrows()})
        p = g.plan()
        self.assertEqual(p['groups'], [[1, 2, 3]])
        self.assertEqual(eq.boundary(p['groups'][0], g.events, g.components)['isolated_H'], [])

    def test_multicenter_known_recipient_is_included(self):
        g = Graph({0: 'C', 1: 'H', 2: 'Cl', 3: 'O', 4: 'H', 5: 'H'})
        donor = g.compound((0, 1), ((0, 1, 1),))
        recipient = g.compound((2, 3, 4, 5), ((2, 3, 1), (3, 4, 1), (3, 5, 1)))
        carbon, h = g.event([donor], [((0,), ()), ((1,), ())])
        bridge, = g.event([recipient, h], [((1, 2, 3, 4, 5), ((1, 2, 1), (1, 3, 1), (3, 4, 1), (3, 5, 1)))])
        g.event([bridge], [((1, 2), ((1, 2, 1),)), ((3, 4, 5), ((3, 4, 1), (3, 5, 1)))])
        self.assertEqual(json.loads(g.hrows()[0][1])['classification'], 'MULTICENTER')
        p = g.plan()
        self.assertEqual(p['event_group'][1], p['event_group'][2])

    def test_censored_is_open_not_invented(self):
        g = external(censored=True)
        p = g.plan()
        obj = eq.boundary([1], g.events, g.components)
        self.assertEqual(set(obj['isolated_H']), set(p['censored']))
        rows = g.hrows()
        e = json.loads(rows[0][1]); e['classification'] = 'UNRESOLVED'
        with self.assertRaisesRegex(ValueError, 'censored'):
            g.plan(hrows=[(rows[0][0], json.dumps(e))])

    def test_missing_or_false_h_endpoints_fail(self):
        g = external()
        with self.assertRaisesRegex(ValueError, 'missing H evidence'):
            g.plan(hrows=[])
        rows = g.hrows(); e = json.loads(rows[0][1]); e['consumer'] = None
        with self.assertRaisesRegex(ValueError, 'provider/consumer'):
            g.plan(hrows=[(rows[0][0], json.dumps(e))])
        e = json.loads(rows[0][1]); e['donor_neighbors'] = [999]
        with self.assertRaisesRegex(ValueError, 'donor bonds'):
            g.plan(hrows=[(rows[0][0], json.dumps(e))])

    def test_missing_dependency_fails(self):
        g = intervening()
        row = list(g.events[2]); row[4] = '[]'; g.events[2] = tuple(row)
        with self.assertRaisesRegex(ValueError, 'dependencies'):
            g.plan()

    def test_member_coverage_identity_not_just_counts(self):
        g = intervening()
        with self.assertRaisesRegex(ValueError, 'member coverage'):
            g.plan(cases=[])
        cases = g.cases(); cases[0]['component'] = 1
        with self.assertRaisesRegex(ValueError, 'member coverage'):
            g.plan(cases=cases)

    def test_full_multiplicity_and_same_formula_not_cancelled(self):
        g = Graph({0: 'O', 1: 'H', 2: 'H', 3: 'O', 4: 'H', 5: 'H'})
        a = g.compound((0, 1, 2), ((0, 1, 1), (0, 2, 1)))
        b = g.compound((3, 4, 5), ((3, 4, 1), (3, 5, 1)))
        g.event([a, b], [((0, 1, 4), ((0, 1, 1), (0, 4, 1))), ((3, 2, 5), ((3, 2, 1), (3, 5, 1)))])
        obj = eq.boundary([1], g.events, g.components)
        self.assertEqual(obj['formula_equation'], '2 H2O -> 2 H2O')
        self.assertEqual(len(obj['before']), 2)
        self.assertEqual(len(obj['after']), 2)
        self.assertEqual(obj['reaction_smiles'].count('.'), 2)
        self.assertEqual(g.plan()['masks'], [3])
        # Balanced aggregate formula must not conceal an altered atom identity.
        row = list(g.components[3]); row[2] = '[0,1,99]'; row[3] = '["0-1-1","0-99-1"]'
        g.components[3] = tuple(row)
        with self.assertRaisesRegex(ValueError, 'atom imbalance'):
            eq.boundary([1], g.events, g.components)

    def test_run_ids_do_not_collide(self):
        self.assertNotEqual(eq.identifier('run-a', 'event', 1), eq.identifier('run-b', 'event', 1))
        with self.assertRaises(ValueError):
            eq.identifier('../unsafe', 'event', 1)

    def test_initial_h_fails_closed_even_with_fabricated_censored_row(self):
        g = Graph({0: 'H', 1: 'Cl'})
        h, cl = g.compound((0,)), g.compound((1,))
        g.event([h, cl], [((0, 1), ((0, 1, 1),))])
        with self.assertRaisesRegex(ValueError, 'initial isolated H'):
            g.plan(hrows=[(h, json.dumps(dict(component=h, atom=0, provider=0, classification='CENSORED')))])

    def test_asymmetric_member_masks_import_external_preparation_not_other_member(self):
        g = external()
        g.symbols.update({7: 'H', 8: 'Cl'})
        stock = g.compound((7, 8), ((7, 8, 1),))
        g.event([stock], [((7, 8), ((7, 8, 1),))])
        plan = g.plan()
        self.assertEqual([plan['masks'][plan['event_group'][e]] for e in (1, 2, 3, 4)], [1, 1, 1, 2])


def appendix(root, run, view, kind):
    return ''.join(p.read_text() for p in sorted((root / 'shared' / run / view).glob(f'{kind}-*.md')))


def assert_links(test, stage):
    for md in stage.rglob('*.md'):
        text = md.read_text()
        anchors = re.findall(r'<a id="([^"]+)"', text)
        test.assertEqual(len(anchors), len(set(anchors)), md)
        # Observed SMILES can contain ]( within inline code; those are not links.
        for link in re.findall(r'\]\(([^)]+)\)', re.sub(r'`[^`]*`', '', text)):
            dest, _, anchor = link.partition('#')
            target = (md.parent / dest).resolve() if dest else md
            test.assertTrue(target.is_file(), (md, link))
            if anchor:
                test.assertIn(f'id="{anchor}"', target.read_text(), (md, link))


class DeliveryTests(unittest.TestCase):
    def test_chunk_boundary_helpers_all_kinds(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); output = eq.Output(root, False)
            values = list(range(1, 1002))
            pages = eq.Pages(output, 'run', {k: values for k in ('net', 'event', 'h', 'root', 'member')})
            for kind in pages.ids:
                self.assertEqual(pages.link('formula', kind, 1000), f'{kind}-000001.md#run-{kind}1000')
                self.assertEqual(pages.link('formula', kind, 1001), f'{kind}-000002.md#run-{kind}1001')
                for number, writers in pages.entries(kind):
                    for view, write in writers.items():
                        write(f'[边界记录]({pages.link(view, kind, 1001)})\n')
                for view in ('formula', 'smiles'):
                    paths = sorted((root / 'shared/run' / view).glob(f'{kind}-*.md'))
                    self.assertEqual([p.read_text().count('<a id=') for p in paths], [1000, 1])
            with self.assertRaisesRegex(ValueError, 'outside selected'):
                pages.link('formula', 'net', 1002)
            assert_links(self, root)

    def test_compact_members_asymmetric_equations_full_witnesses_and_chunk_links(self):
        g = external()
        g.symbols.update({7: 'O', 8: 'H', 9: 'H'})
        stock = g.compound((7, 8, 9), ((7, 8, 1), (7, 9, 1)))
        g.event([stock], [((7, 8, 9), ((7, 8, 1), (7, 9, 1)))])
        cases = g.cases()
        cases[0]['witness'] *= 2000
        plan = g.plan(cases=cases)
        with tempfile.TemporaryDirectory() as temp, patch.object(eq, 'PAGE_SIZE', 1):
            root = Path(temp); output = eq.Output(root, False)
            with ExitStack() as stack:
                docs = {(v, 'DAP-2', 'H2O'): stack.enter_context(output.open(f'{v}/DAP-2_H2O.md'))
                        for v in ('formula', 'smiles')}
                eq.render_run(output, 'run', 'DAP-2', g.events, g.components, cases, plan, g.hrows(), g.sources, docs)
            records = [json.loads(x) for x in (root / 'shared/run/members.jsonl').read_text().splitlines()]
            self.assertEqual([r['case'] for r in records], cases)
            for view in ('formula', 'smiles'):
                text = (root / view / 'DAP-2_H2O.md').read_text()
                self.assertLess(len(text), 8000)
                sections = text.split('### 最终成员 ')[1:]
                self.assertEqual(len(sections), 2)
                for case, section in zip(cases, sections):
                    groups = sorted({plan['event_group'][e] for e in eq.generation_events(case)})
                    obj = eq.boundary(plan['groups'][groups[0]], g.events, g.components)
                    self.assertTrue(section.split('\n\n', 1)[1].startswith(eq._equation_text(obj, view)))
                    self.assertEqual(section.count('完整制备、原始子步骤'), len(groups))
                self.assertNotIn('#run-net4', sections[0])
                self.assertNotIn('#run-net1', sections[1])
                self.assertIn('真实受体：', appendix(root, 'run', view, 'h'))
                for md in (root / 'shared/run' / view).glob('*.md'):
                    self.assertEqual(md.read_text().count('<a id='), 1)
            for md in root.rglob('*.md'):
                self.assertNotRegex(md.read_text(), r'member.mask|product.mask|\bbit\b|0x[0-9a-f]+')
            events = [json.loads(x) for x in (root / 'shared/run/events.jsonl').read_text().splitlines()]
            self.assertEqual([e['source_row'] for e in events], [list(r) for r in g.events.values()])
            self.assertEqual([json.loads(x) for x in (root / 'shared/run/hydrogen.jsonl').read_text().splitlines()],
                             [json.loads(x) for _, x in g.hrows()])
            evidence = appendix(root, 'run', 'formula', 'member')
            bulk = (root / 'shared/run/members.jsonl').read_bytes()
            for record, (start, end) in zip(records, re.findall(r'UTF-8 字节 (\d+)–(\d+)', evidence)):
                self.assertEqual(json.loads(bulk[int(start):int(end) + 1]), record)
            assert_links(self, root)

    def test_censored_visible_in_main_and_actual_raw_h_substep(self):
        g = external(censored=True)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); output = eq.Output(root, False)
            with ExitStack() as stack:
                docs = {(v, 'DAP-2', 'H2O'): stack.enter_context(output.open(f'{v}/DAP-2_H2O.md'))
                        for v in ('formula', 'smiles')}
                eq.render_run(output, 'run', 'DAP-2', g.events, g.components, g.cases(), g.plan(), g.hrows(), g.sources, docs)
            for view in ('formula', 'smiles'):
                self.assertIn('OPEN_CENSORED', (root / view / 'DAP-2_H2O.md').read_text())
                self.assertIn('OPEN_CENSORED', appendix(root, 'run', view, 'h'))
                self.assertIn(eq._equation_text(eq.boundary([1], g.events, g.components), view),
                              appendix(root, 'run', view, 'event'))
            assert_links(self, root)

    def test_spawn_nine_runs_only_assigned_materials_merged_deterministically(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runs = [f'{m}_{i}' for m in eq.MATERIALS for i in (1, 2, 3)]
            for run in reversed(runs):
                sealed_fixture(root, run)
            parallel = eq.run_equations(output_root=root, staging_output_root=root / 'parallel', workers=3)
            serial = eq.run_equations(output_root=root, staging_output_root=root / 'serial')
            self.assertEqual(parallel['files'], serial['files'])
            self.assertEqual(parallel['selected_runs'], sorted(runs))
            self.assertEqual(parallel['final_members'], 9)
            self.assertEqual(len(parallel['runs']), 9)
            self.assertEqual(len(parallel['main_documents']), 24)
            self.assertEqual(set(parallel['shared_preparation_directories']), set(runs))
            stage = root / 'parallel'
            self.assertFalse((stage / '_runs').exists())
            self.assertEqual(set(parallel['files']), {str(p.relative_to(stage)) for p in stage.rglob('*')
                                                    if p.is_file() and p.name != 'report.json'})
            for relative, info in parallel['files'].items():
                self.assertEqual(digest(stage / relative), info['sha256'])
                self.assertEqual((stage / relative).stat().st_size, info['bytes'])
            for view in ('formula', 'smiles'):
                for material in eq.MATERIALS:
                    for formula in eq.TARGETS:
                        text = (stage / view / f'{material}_{formula}.md').read_text()
                        self.assertEqual(re.findall(r'## 轨迹 (.+)', text), [f'{material}_{i}' for i in (1, 2, 3)])
                        self.assertEqual(text.count('<!-- inventory -->'), 1)
                        self.assertNotIn('NOT_RUN', text)
            assert_links(self, stage)
            with self.assertRaisesRegex(ValueError, 'already exists'):
                eq.run_equations(output_root=root, staging_output_root=stage, workers=3)

    def test_spawn_failure_never_publishes_complete_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sealed_fixture(root, 'DAP-2_1'); sealed_fixture(root, 'PAP-2_1')
            bank = root / 'runtime/chemical/PAP-2_1.generation.sqlite'
            with sqlite3.connect(bank) as db:
                cid, text = db.execute('select component,evidence from cases').fetchone()
                case = json.loads(text); case['final_birth'] = 999
                db.execute('update cases set evidence=? where component=?', (json.dumps(case), cid))
            vp = root / 'chemical/validation.json'; validation = json.loads(vp.read_text())
            next(r for r in validation['runs'] if r['run'] == 'PAP-2_1')['output_sha256'] = digest(bank)
            vp.write_text(json.dumps(validation))
            with self.assertRaisesRegex(ValueError, 'target/birth'):
                eq.run_equations(output_root=root, staging_output_root=root / 'failed', workers=2)
            self.assertFalse((root / 'failed/report.json').exists())

    def test_workers_validation_and_output_no_overwrite(self):
        for workers in (0, -1, 1.5, True):
            with self.subTest(workers=workers), self.assertRaisesRegex(ValueError, 'positive integer'):
                eq.run_equations(output_root='/nonexistent', workers=workers)
        with self.assertRaisesRegex(ValueError, 'production-only'):
            eq.run_equations(output_root='/nonexistent', workers=2, diagnostic_only=True)
        with tempfile.TemporaryDirectory() as temp:
            output = eq.Output(temp, False)
            with output.open('one.md') as write:
                write('保留')
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                with output.open('one.md'):
                    pass
            self.assertEqual((Path(temp) / 'one.md').read_text(), '保留')

    def test_two_runs_keep_all_variants_and_distinct_html_event_ids(self):
        g = intervening()
        cases = g.cases()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = eq.Output(root, False)
            with ExitStack() as stack:
                documents = {(v, 'DAP-2', f): stack.enter_context(output.open(f'{v}/DAP-2_{f}.md'))
                             for v in ('formula', 'smiles') for f in eq.TARGETS}
                for run in ('DAP-2_1', 'DAP-2_2'):
                    eq.render_run(output, run, 'DAP-2', g.events, g.components, cases,
                                  g.plan(), g.hrows(), g.sources, documents)
            for view in ('formula', 'smiles'):
                text = (root / view / 'DAP-2_HCl.md').read_text()
                anchors = re.findall(r'<a id="([^"]+)"', text)
                self.assertEqual(len(anchors), len(set(anchors)))
                for run in ('DAP-2_1', 'DAP-2_2'):
                    self.assertIn(f'#{run}-net1', text)
                    witnesses = appendix(root, run, view, 'event')
                    for event in g.events:
                        self.assertIn(f'id="{run}-event{event}"', witnesses)
                    self.assertIn(cases[0]['preparation_route'], text)
                    assert_links(self, root)

    def test_productive_nn_and_failed_encounter_remain_inside_net_witnesses(self):
        g = Graph({0: 'N', 1: 'N', 2: 'H', 3: 'C'})
        donor = g.compound((0, 2), ((0, 2, 1),))
        n1, carbon = g.compound((1,)), g.compound((3,))
        n0, h = g.event([donor], [((0,), ()), ((2,), ())])
        failed, = g.event([n0, n1], [((0, 1), ((0, 1, 1),))])
        n0, n1 = g.event([failed], [((0,), ()), ((1,), ())])
        intermediate, = g.event([n0, n1, h], [((0, 1, 2), ((0, 1, 1), (0, 2, 1)))])
        final, h = g.event([intermediate], [((0, 1), ((0, 1, 1),)), ((2,), ())])
        g.event([carbon, h], [((2, 3), ((2, 3, 1),))])
        cases = g.cases()
        self.assertEqual(len(cases), 1)
        cases[0].update(first_nn_event=2, productive_nn_event=4,
                        failed_nn_attempts=[dict(formation_event=2, break_event=3, witness_events=[2, 3])])
        # Historical projection may omit a failed NN attempt, but evidence may not.
        cases[0]['transitions'] = [dict(event=4), dict(event=5)]
        cases[0]['witness'][1]['disposition'] = 'projected_excursion_or_side_variation'
        plan = g.plan(cases=cases)
        self.assertEqual(plan['groups'], [[1, 2, 3, 4], [5, 6]])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); output = eq.Output(root, False)
            with ExitStack() as stack:
                docs = {(v, 'DAP-2', 'N2'): stack.enter_context(output.open(f'{v}/DAP-2_N2.md'))
                        for v in ('formula', 'smiles')}
                eq.render_run(output, 'DAP-2_1', 'DAP-2', g.events, g.components, cases,
                              plan, g.hrows(), g.sources, docs)
            members = json.loads((root / 'shared/DAP-2_1/members.jsonl').read_text())
            self.assertEqual(members['event_to_net']['2'], members['event_to_net']['4'])
            for view in ('formula', 'smiles'):
                text = (root / view / 'DAP-2_N2.md').read_text()
                self.assertIn('生产性连接 E4', text)
                self.assertIn('失败接触不计为生产性连接', text)
                self.assertNotIn('projected_excursion_or_side_variation', text)
                self.assertIn('projected_excursion_or_side_variation', json.dumps(members))
                witnesses = appendix(root, 'DAP-2_1', view, 'event')
                enclosing = sorted({plan['event_group'][e] for e in eq.generation_events(cases[0])})
                expected = [eq._equation_text(eq.boundary(plan['groups'][i], g.events, g.components), view)
                            for i in enclosing]
                after_heading = text.split('### 最终成员 ', 1)[1].split('\n\n', 1)[1]
                self.assertTrue(after_heading.startswith(expected[0]), after_heading)
                self.assertEqual([text.count(x) for x in expected], [1] * len(expected))
                self.assertLess(text.index(expected[0]), text.index(expected[1]))
                for event in (2, 3, 4):
                    obj = eq.boundary([event], g.events, g.components)
                    self.assertIn(eq._equation_text(obj, view), witnesses)
                    self.assertIn(f'id="DAP-2_1-event{event}"', witnesses)
                    assert_links(self, root)

    def test_real_batch_seals_pair_text_member_maps_and_links(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            g, _ = sealed_fixture(root)
            old = eq.snapshot([root / 'README.md', root / 'export.audit.json'])
            result = eq.run_equations(output_root=root, staging_output_root=root / 'delivery')
            self.assertTrue(result['inputs_unchanged'])
            self.assertEqual(result['final_members'], len(g.cases()))
            self.assertEqual(eq.snapshot(old), old)
            stage = root / 'delivery'
            self.assertEqual(len(list((stage / 'formula').glob('*.md'))), 12)
            self.assertEqual(len(list((stage / 'smiles').glob('*.md'))), 12)
            blocks = [json.loads(line) for line in (stage / 'shared/DAP-2_1/boundaries.jsonl').read_text().splitlines()]
            formula = (stage / 'formula/DAP-2_H2O.md').read_text()
            smiles = (stage / 'smiles/DAP-2_H2O.md').read_text()
            for block in blocks:
                self.assertIn(f'#{block["id"]}', formula)
                self.assertIn(f'#{block["id"]}', smiles)
                self.assertIn('`' + block['formula_equation'] + '`', formula)
                self.assertIn('`' + block['reaction_smiles'] + '`', smiles)
                self.assertEqual(block['raw_events'], [1, 2, 3])
            self.assertIn('最终库存：0', (stage / 'formula/DAP-2_N2.md').read_text())
            self.assertIn('NOT_RUN', (stage / 'formula/PAP-2_N2.md').read_text())
            members = [json.loads(x) for x in (stage / 'shared/DAP-2_1/members.jsonl').read_text().splitlines()]
            self.assertEqual([x['case'] for x in members], g.cases())
            self.assertEqual(set(members[0]['event_to_net']), {'1'})
            assert_links(self, stage)
            self.assertEqual(len(result['main_documents']), 24)
            self.assertEqual(result['shared_preparation_directories'], {'DAP-2_1': 'shared/DAP-2_1/'})
            for relative, info in result['files'].items():
                self.assertEqual(digest(stage / relative), info['sha256'])
                self.assertEqual((stage / relative).stat().st_size, info['bytes'])
            # Same exact renderer dry-run: content hashes and byte counts match.
            diagnostic = eq.run_equations(output_root=root, staging_output_root=root / 'diagnostic', diagnostic_only=True)
            self.assertEqual(result['files'], diagnostic['files'])
            self.assertEqual(list((root / 'diagnostic').iterdir()), [root / 'diagnostic/diagnostic.json'])
            self.assertEqual(diagnostic['status'], 'DIAGNOSTIC_NOT_DELIVERED')

    def test_nonempty_source_wal_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, writer = sealed_fixture(root, wal=True)
            try:
                wal = root / 'runtime/DAP-2_1.sqlite-wal'
                self.assertGreater(wal.stat().st_size, 0)
                before = digest(wal)
                result = eq.run_equations(output_root=root, staging_output_root=root / 'stage', diagnostic_only=True)
                self.assertEqual(digest(wal), before)
                self.assertTrue(result['inputs_unchanged'])
            finally:
                writer.close()

    def test_generation_and_h_tampering_rejected(self):
        for name in ('DAP-2_1.generation.sqlite', 'DAP-2_1.hflow.sqlite'):
            with self.subTest(bank=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp); sealed_fixture(root)
                path = root / 'runtime/chemical' / name
                with path.open('ab') as f:
                    f.write(b'tamper')
                with self.assertRaisesRegex(ValueError, 'hash|changed'):
                    eq.run_equations(output_root=root, staging_output_root=root / 'stage')
                self.assertFalse((root / 'stage').exists())

    def test_destination_disjoint_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); sealed_fixture(root)
            for stage in (root, root / 'chemical/new', root / 'runtime/chemical/new', root / 'README.md/new'):
                with self.subTest(stage=stage), self.assertRaises(ValueError):
                    eq.run_equations(output_root=root, staging_output_root=stage)
            alias = root / 'alias'; alias.symlink_to(root / 'chemical', target_is_directory=True)
            with self.assertRaises(ValueError):
                eq.run_equations(output_root=root, staging_output_root=alias / 'new')

    def test_explicit_input_required(self):
        with self.assertRaisesRegex(ValueError, 'explicit'):
            eq.run_equations()


if __name__ == '__main__':
    unittest.main()