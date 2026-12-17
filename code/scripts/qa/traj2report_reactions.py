"""Independent source-bound acceptance of species-reaction-report-v1.

No reaction_report or exporter planner/renderer is called. Source.groups is the
independent SAME-H convex quotient implementation, not the old Markdown checker.
Every occurrence/event is compared to the sealed source; all raw/NET physical
boundaries, canonical species counters, masks and full witness paths are rebuilt.
Typed bond-to-SMILES reconstruction and H classification are inherited from the
hash-bound, exhaustively approved source/generation/H banks (not replayed here).

Workers keep one source graph each. The reader streams pages, indexes each page's
anchors once, and caches lexical link destinations; it never rereads target pages
per link. Physical files are hashed once in each of two guard passes. check_seals
additionally performs its mandatory original-source and logical-table hashing.
Only a fresh compact QA result is written; no waiting for incomplete deliveries.
"""
import argparse
import hashlib
import json
import multiprocessing
import posixpath
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
from time import monotonic

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts._lib.traj2report.core import TARGETS, digest, formula_inventory, graph_signature, read_db, require
from scripts._lib.traj2report.terminal import check_seals
from scripts.qa.traj2report_equations import MATERIALS, Source, anchor, equal, links, milestones, packed

SCHEMA = 'species-reaction-report-v1'
QA_SCHEMA = 'species-reaction-report-semantic-qa-v1'
PAGE_SIZE, PATH_PAGE_SIZE = 1000, 20
VIEWS = ('formula', 'smiles')
TABLES = {'metadata', 'species', 'components', 'sources', 'reactions', 'events',
          'netinstances', 'reaction_products', 'roots', 'hydrogen_flow', 'path_groups', 'members'}
WITNESS_METADATA_KEYS = {'display_order', 'position_basis', 'linear_chemical_sequence',
                         'net_witness_intervals'}
LEGACY_PATH_LIMIT = '路径按完整时间见证的宏步骤顺序展示；重叠 NET 可跨越首次生成时点，不能视作基元时序。'
PATH_LIMIT = ('路径按各阶段 NET 在完整原始见证中的首次出现展示，不是宏步骤执行顺序。'
              'NET 区间可交错、重叠或跨越首次生成时点；编号列表不表示线性化学或基元反应序列。')
EVIDENCE_LEVEL = (
    'Full source-row equality and sealed original tables; independent physical raw/NET '
    'balance, SAME-H convex ownership, closure masks, canonical full-SMILES cancellation, '
    'counts and complete generation witnesses; every rendered equation and JSONL record. '
    'Per-occurrence typed bond-to-SMILES reconstruction, generation-case derivation and '
    'H classification rely on hash-bound exhaustive upstream approval, not a second replay.'
)


def progress(phase, run='delivery'):
    print(f'{run}: {phase}', flush=True)


def canonical_id(prefix, obj):
    return prefix + hashlib.sha256(packed(obj).encode()).hexdigest()[:20]


@lru_cache(maxsize=131072)
def canonical_species(graph, formula):
    inventory, canonical = graph_signature(graph)
    equal(inventory, formula_inventory(formula), 'species graph/formula')
    return canonical_id('S', canonical), canonical, formula


def normalize(before, after):
    """Independent directed Counter subtraction; formula is never a merge key."""
    inventory, sides = {}, []
    for occurrences in (before, after):
        side = Counter()
        for graph, formula in occurrences:
            sid, canonical, formula = canonical_species(graph, formula)
            entry = dict(id=sid, graph=canonical, formula=formula)
            equal(inventory.get(canonical, entry), entry, 'canonical species formula identity')
            inventory[canonical] = entry
            side[canonical] += 1
        sides.append(side)
    intersection = sides[0] & sides[1]
    remaining = [side - intersection for side in sides]
    if not any(remaining):
        return None
    require(all(remaining), 'one-sided normalized reaction')
    key = [sorted(side.items()) for side in remaining]
    return dict(id=canonical_id('R', key), **{
        name: [dict(inventory[g], coefficient=n) for g, n in side]
        for name, side in zip(('before', 'after'), key)})


def compare_rows(actual, expected, where):
    sentinel = object()
    for number, (a, b) in enumerate(zip_longest(actual, expected, fillvalue=sentinel), 1):
        equal(a, b, f'{where} row {number}')


def witness_refs(mapping, split):
    """Per-phase unique NETs in raw first-appearance order, not FIFO ID order."""
    return [list(dict.fromkeys(n for n in part if n is not None))
            for part in (mapping[:split + 1], mapping[split + 1:])]


def witness_metadata(events, owner):
    """Reconstruct intervals from source-case positions and independent ownership."""
    positions = defaultdict(list)
    for position, event in enumerate(events):
        if event:
            positions[owner[event] + 1].append(position)
    intervals = {}
    for net, indices in positions.items():
        gaps = [[left + 1, right - 1] for left, right in zip(indices, indices[1:])
                if right - left > 1]
        intervals[str(net)] = dict(min_position=indices[0], max_position=indices[-1],
            witness_count=len(indices), noncontiguous=bool(gaps), interleaving_gaps=gaps)
    return dict(display_order='first_raw_witness_appearance_per_phase',
                position_basis='zero_based_full_case_witness', linear_chemical_sequence=False,
                net_witness_intervals=intervals)


def compare_member_rows(actual, expected):
    """Keep the existing columns/core exact; validate only explicitly known additions."""
    sentinel = object()
    for number, (a, b) in enumerate(zip_longest(actual, expected, fillvalue=sentinel), 1):
        where = f'full member generation witness row {number}'
        require(a is not sentinel and b is not sentinel, where + ' count')
        equal(a[:9] + a[10:], b[:9] + b[10:], where)
        marks, wanted = json.loads(a[9]), json.loads(b[9])
        require(isinstance(marks, dict), where + ' milestones object')
        required = set(wanted) - WITNESS_METADATA_KEYS
        require(required <= set(marks) <= set(wanted), where + ' milestones keys')
        # Canonical JSON equality also rejects bool/int substitutions and any
        # unknown nested interval/milestone fields, not just incorrect endpoints.
        equal(packed(marks), packed({key: wanted[key] for key in marks}), where + ' milestones')


def metadata(db):
    return {k: json.loads(v) for k, v in db.execute('SELECT * FROM metadata')}


def check_display_metadata(report, jobs):
    """A refresh supersedes display wording, never source approval or semantics."""
    equal(report['semantic_validation'], 'NOT_PERFORMED', 'generator semantic provenance')
    refresh = report.get('refresh')
    if refresh is not None:
        require(isinstance(refresh, dict), 'refresh provenance object')
        equal(refresh['kind'], 'display_only', 'refresh provenance kind')
        require(refresh['initial_input_snapshot_rechecked'] is False, 'refresh source recheck claim')
        equal(refresh['exporter_sha256'], report['exporter_sha256'], 'refresh exporter binding')
        for key in ('exporter_sha256', 'source_exporter_sha256'):
            require(isinstance(refresh[key], str) and re.fullmatch('[0-9a-f]{64}', refresh[key]),
                    'refresh exporter hash format')
        require(refresh['exporter_file_hash_changed'] is
                (refresh['source_exporter_sha256'] != refresh['exporter_sha256']), 'refresh exporter change flag')
        require(refresh['source_worker_code_sha256'] is None, 'refresh worker code provenance')
        equal(refresh['display_revision'], 'first-raw-witness-appearance-v1', 'refresh display revision')
        checks = refresh['immutable_table_checks']
        require(isinstance(checks, dict), 'refresh evidence provenance object')
        equal(set(checks), {f'evidence/{job["summary"]["run"]}.sqlite' for job in jobs},
              'refresh evidence provenance coverage')
        for check in checks.values():
            require(check['unchanged'] is True, 'refresh immutable provenance flag')
            equal(check['before'], check['after'], 'refresh immutable provenance equality')
        # These are provenance assertions, not acceptance. check_run independently
        # compares the actual graph, cases, metadata and flags to approved sources.
    for job in jobs:
        original = job['metadata']['limitations']
        require(isinstance(original, str), 'limitations metadata type')
        if refresh is not None:
            original = original.replace(LEGACY_PATH_LIMIT, PATH_LIMIT)
        equal(original, report['limitations'], 'limitations binding')


def sealed_wal(path):
    # Approval hashes for derived banks certify the database file alone. A
    # delivery cannot extend that approval by declaring a new WAL hash itself.
    wal = Path(str(path) + '-wal')
    require(not wal.exists() or not wal.stat().st_size, 'nonempty WAL on sealed derived bank')


def local_file(root, relative):
    path = Path(relative)
    require(not path.is_absolute() and '..' not in path.parts and relative == path.as_posix(),
            'unsafe delivery path')
    actual = (root / path).resolve()
    require(root in actual.parents and actual == root / path, 'delivery symlink/escape')
    return actual


def source_bindings(root, report, source_root):
    """Resolve explicit evidence/generation bindings, not retired root README seals.

    Hash verification is batched by the caller, including every approved source
    file (WAL included). No hashing/SQL occurs inside member or link loops.
    """
    hashes = dict(report['input_files_sha256'])

    def bind(path, expected=None):
        p = Path(path)
        require(p.is_absolute(), 'source path must be absolute')
        p = str(p.resolve())
        if expected is not None:
            equal(hashes.get(p, expected), expected, 'approved source hash binding')
            hashes[p] = expected
        else:
            require(p in hashes, 'source path missing from report inputs')
        return p

    approval_path = source_root / 'chemical/validation.json'
    bind(approval_path)
    approval = json.loads(approval_path.read_text())
    require(approval.get('passed') and approval.get('all_case_mappings_recomputed'), 'generation not approved')
    approved = {r['run']: r for r in approval['runs']}
    equal(len(approved), len(approval['runs']), 'duplicate generation approval')
    runs = [r['run'] for r in report['runs']]
    require(runs and runs == sorted(set(runs)), 'run ordering/duplicates')
    equal(report['selected_runs'], runs, 'selected runs')
    require(type(report['all_approved_runs']) is bool, 'missing all-approved scope')
    if report['all_approved_runs']:
        equal(set(runs), set(approved), 'all approved source banks')
    else:
        require(set(runs) <= set(approved), 'unapproved selected run')
    ap, vp = (source_root / 'chemical' / name for name in
              ('hydrogen_flow.audit.json', 'hydrogen_flow.validation.json'))
    bind(ap); bind(vp)
    audit, validation = json.loads(ap.read_text()), json.loads(vp.read_text())
    require(validation.get('status') == 'PASS' and validation.get('every_persisted_field_recomputed'),
            'H exhaustive validation absent')
    equal(validation['audit_sha256'], hashes[str(ap)], 'H audit approval')
    jobs = []
    for summary in report['runs']:
        run = summary['run']
        require(re.fullmatch(r'[A-Za-z0-9_-]+', run) and summary['material'] in MATERIALS, 'unsafe run/material')
        sealed_wal(root / f'evidence/{run}.sqlite')
        with read_db(root / f'evidence/{run}.sqlite') as db:
            md = metadata(db)
        equal((md['schema'], md['run'], md['material']), (SCHEMA, run, summary['material']), 'evidence identity')
        b = md['bindings']
        a = approved[run]
        generation = bind(b['generation'], a['output_sha256'])
        sealed_wal(generation)
        equal(b['generation_sha256'], a['output_sha256'], 'generation evidence approval')
        if a.get('output'):
            equal(generation, str(Path(a['output']).resolve()), 'explicit generation approval path')
        with read_db(generation) as bank:
            gm = dict(bank.execute('SELECT * FROM metadata'))
        require(gm.get('state') == 'complete' and gm.get('schema') == 'chemical-center-generation-v4-heavy-rings',
                'generation schema/state')
        record, cfg = json.loads(gm['record']), json.loads(gm['config'])
        equal((record['id'], record['material']), (run, summary['material']), 'source run/material')
        equal((b['record'], b['config'], b['source_seals']),
              (record, cfg, json.loads(gm['source_seals'])), 'source metadata bindings')
        equal(md['frames'], cfg['frames'], 'frame binding')
        equal(bind(b['source']), bind(gm['source']), 'source path binding')
        bind(record['path'])
        for path, sha in a['source_files'].items():
            bind(path, sha)
        h = json.loads(gm['hflow_binding'])
        equal(b['hflow'], h, 'H evidence binding')
        equal(bind(gm['hflow']), bind(h['path'], h['sha256']), 'H path binding')
        sealed_wal(h['path'])
        equal((h['audit_sha256'], h['validation_sha256']), (hashes[str(ap)], hashes[str(vp)]), 'H approval hashes')
        ar = [x for x in audit['runs'] if Path(x['output']).resolve() == Path(h['path']).resolve()]
        vr = [x for x in validation['runs'] if Path(x['output']).resolve() == Path(h['path']).resolve()]
        require(len(ar) == len(vr) == 1 and vr[0]['all_persisted_fields_match'], 'H approval coverage')
        equal((str(Path(ar[0]['source']).resolve()), ar[0]['output_sha256'], vr[0]['output_sha256']),
              (str(Path(gm['source']).resolve()), h['sha256'], h['sha256']), 'H source approval')
        jobs.append(dict(summary=summary, metadata=md, generation_metadata=gm))
    return jobs, hashes


def publication_metadata(root, report, report_hash, source_root):
    """Approve only the receipt and its byte-bound original staged QA, not chemistry."""
    receipt_path = root / 'publication.json'
    if not receipt_path.exists():
        return {}
    blobs = {name: local_file(root, name).read_bytes()
             for name in ('publication.json', 'semantic-validation.json')}
    hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()}
    receipt, staged = (json.loads(blob) for blob in blobs.values())
    require(isinstance(receipt, dict) and isinstance(staged, dict), 'publication metadata objects')
    equal(receipt.get('schema'), 'species-reaction-publication-v1', 'publication receipt schema')
    equal(receipt.get('metadata_sha256'),
          {'report.json': report_hash, 'semantic-validation.json': hashes['semantic-validation.json']},
          'publication metadata hashes')
    require(staged.get('schema') == QA_SCHEMA and staged.get('status') == 'PASS' and
            all(staged.get(key) is True for key in ('passed', 'hashes_before', 'hashes_after')),
            'publication staged QA must PASS with both hashes')
    equal(staged.get('report_sha256'), report_hash, 'publication staged QA report hash')
    equal(staged.get('source_root'), str(source_root), 'publication staged QA source root')
    stage = staged.get('delivery_root')
    require(isinstance(stage, str) and Path(stage).is_absolute() and stage != str(root),
            'publication staged QA delivery root')
    equal(sorted(r['run'] for r in staged['runs']), sorted(r['run'] for r in report['runs']),
          'publication staged QA runs')
    expected = dict(schema='species-reaction-publication-v1', status='COMPLETE',
        delivery_root=stage, destination_root=str(root), source_root=str(source_root),
        main_documents=24, artifact_files=len(report['files']), artifact_bytes=report['total_bytes'],
        published_files=len(report['files']) + 2,
        source_bytes=report['total_bytes'] + (root / 'report.json').stat().st_size + len(blobs['semantic-validation.json']),
        paths=['formula', 'smiles', 'catalog', 'paths', 'evidence', 'report.json',
               'semantic-validation.json', 'publication.json', 'README.md'],
        metadata_sha256=receipt['metadata_sha256'], copy_semantics='independent byte copies')
    equal(packed(receipt), packed(expected), 'publication receipt binding')
    return {str(root / name): sha for name, sha in hashes.items()}


def hashes_unchanged(root, report, report_hash, inputs, metadata_hashes=None):
    # A physical path is read only once per pass, even when several banks bind it.
    expected = {str(root / 'report.json'): report_hash}
    expected.update(metadata_hashes or {})
    for relative, info in report['files'].items():
        path = local_file(root, relative)
        equal(path.stat().st_size, info['bytes'], relative + ' bytes')
        expected[str(path)] = info['sha256']
    for filename, sha in inputs.items():
        require(Path(filename).is_absolute(), 'nonabsolute input')
        key = str(Path(filename).resolve())
        equal(expected.get(key, sha), sha, 'conflicting file hash')
        expected[key] = sha
    for path, sha in expected.items():
        equal(digest(path), sha, 'file hash ' + path)
        if path.endswith('.sqlite'):
            wal = Path(path + '-wal')
            require(not wal.exists() or not wal.stat().st_size or str(wal) in expected, 'unbound nonempty WAL')


def check_run(root, job):
    """One independent source graph per spawned worker; SQL rows stream in order."""
    root = Path(root)
    summary, md, gm = job['summary'], job['metadata'], job['generation_metadata']
    run, binding = summary['run'], md['bindings']
    progress('sealed source tables and original input', run)
    with ExitStack() as stack:
        db, bank, hb, evidence = [stack.enter_context(read_db(path)) for path in
            (gm['source'], binding['generation'], gm['hflow'], root / f'evidence/{run}.sqlite')]
        for connection in (db, bank, hb, evidence):
            connection.execute('BEGIN')
        equal(metadata(evidence), md, 'evidence metadata changed')
        equal(dict(bank.execute('SELECT * FROM metadata')), gm, 'generation metadata changed')
        equal(check_seals(db, binding['record'], binding['config']), binding['source_seals'], 'source table seals')
        hd = dict(hb.execute('SELECT * FROM completion'))
        require(hd['state'] == 'complete', 'H incomplete')
        hs = json.loads(hd['summary'])
        equal(str(Path(hs['source']).resolve()), str(Path(gm['source']).resolve()), 'H completion source')
        equal({k: hs['source_completion_seals'][k] for k in binding['source_seals']},
              binding['source_seals'], 'H completion seals')
        equal(evidence.execute('PRAGMA integrity_check').fetchone()[0], 'ok', 'evidence integrity')
        require(not evidence.execute('PRAGMA foreign_key_check').fetchall(), 'evidence foreign keys')
        equal({r[0] for r in evidence.execute("SELECT name FROM sqlite_master WHERE type='table'")}, TABLES,
              'evidence tables')
        equal(md['mask'], 'hex integer; bit i = members.id i', 'mask definition')
        equal(md['scope'], 'global=all source events/NETs; product=full imported closure', 'count scope')
        progress('source rows, canonical species and physical event graph', run)
        source = Source(db, md['frames'])
        # Seals bind immutable bytes; also compare every original four-table row
        # directly, without repeating typed bond/SMILES reconstruction.
        original = stack.enter_context(read_db(binding['record']['path']))
        original.execute('BEGIN')
        for table, key, rows in (('components', 'id', source.rows.values()),
                                 ('events', 'id', source.events.values())):
            compare_rows(original.execute(f'SELECT * FROM {table} ORDER BY {key}'),
                         iter(rows), 'original source ' + table)
        for table, key in (('metadata', 'key'), ('sources', 'atom')):
            compare_rows(original.execute(f'SELECT * FROM {table} ORDER BY {key}'),
                         db.execute(f'SELECT * FROM {table} ORDER BY {key}'), 'original source ' + table)
        species = {}

        def component_rows():
            for cid, row in source.rows.items():
                sid, graph, formula = canonical_species(row[1], row[4])
                value = (sid, graph, formula)
                equal(species.get(sid, value), value, 'source species identity')
                species[sid] = value
                yield cid, sid, row[2], row[3], row[5], row[6]

        compare_rows(evidence.execute('SELECT * FROM components ORDER BY id'), component_rows(), 'source components')
        compare_rows(evidence.execute('SELECT * FROM species ORDER BY id'),
                     (species[s] for s in sorted(species)), 'source species')
        from scripts._lib.traj2report.cli import typing
        symbols = typing(binding['record'], binding['config']['elements_by_lammps_type'])
        equal(set(symbols), set(source.sources), 'atom typing coverage')
        compare_rows(evidence.execute('SELECT * FROM sources ORDER BY id'),
                     ((a, *source.sources[a], symbols[a]) for a in sorted(source.sources)), 'source atoms')
        for atom, (cid, _, _) in source.sources.items():
            require(not source.rows[cid][5] and atom in source.comp(cid)['atoms'], 'source root ownership')
        cases = []
        for cid, mainline, variant, text in bank.execute('SELECT * FROM cases ORDER BY component'):
            case = json.loads(text)
            equal((cid, mainline, variant), (case['component'], case['mainline'], case['preparation_route']),
                  'generation case row')
            cases.append(case)
        equal([c['component'] for c in cases], source.finals, 'all final members')
        progress('independent SAME-H dependency-convex groups and member closure', run)
        groups = source.groups()
        owner = {e: i for i, ids in enumerate(groups) for e in ids}
        parents = [sorted({owner[p] for e in ids for p in source.event(e)[2]} - {i})
                   for i, ids in enumerate(groups)]
        masks, product_bits = [0] * len(groups), dict.fromkeys(TARGETS, 0)
        for bit, case in enumerate(cases):
            cid = case['component']
            equal((case['formula'], case['final_birth'], case['source_dag_root']),
                  (source.rows[cid][4], source.rows[cid][5], source.rows[cid][5]), 'member birth')
            product_bits[case['formula']] |= 1 << bit
            if case['final_birth']:
                masks[owner[case['final_birth']]] |= 1 << bit
        for i in reversed(range(len(groups))):
            for p in parents[i]:
                require(p < i, 'NET topology')
                masks[p] |= masks[i]
        products = [[p for p, bits in product_bits.items() if mask & bits] for mask in masks]
        compare_rows(evidence.execute('SELECT * FROM hydrogen_flow ORDER BY id'),
                     hb.execute('SELECT component,evidence FROM hydrogen_flow ORDER BY component'), 'H bank rows')
        h_refs, h_flags, h_seen = defaultdict(list), defaultdict(set), set()
        for cid, text in hb.execute('SELECT component,evidence FROM hydrogen_flow ORDER BY component'):
            h = json.loads(text)
            h_seen.add(cid)
            c = source.comp(cid)
            equal((h['component'], h['provider'], h.get('consumer'), c['formula'], c['atoms'], c['bonds']),
                  (cid, c['producer'], source.consumers.get(cid), 'H', (h['atom'],), ()), 'H endpoint ownership')
            i = owner[h['provider']]
            if h.get('consumer') is not None:
                equal(owner[h['consumer']], i, 'SAME-H convex ownership')
                require(h['classification'] in ('EXACT_RETURN', 'SIMPLE_TRANSFER', 'COUPLED_TRANSFER', 'MULTICENTER'),
                        'unresolved H')
            else:
                equal(h['classification'], 'CENSORED', 'open H state')
            h_refs[i].append(cid)
            flag = {'CENSORED': 'OPEN_CENSORED', 'MULTICENTER': 'MULTISITE_OBSERVED',
                    'COUPLED_TRANSFER': 'COUPLED_TRANSFER'}.get(h['classification'])
            if flag:
                h_flags[i].add(flag)
        equal(h_seen, {c for c, r in source.rows.items() if r[4] == 'H'}, 'full H coverage')
        counts, product_counts, reactions = defaultdict(Counter), defaultdict(Counter), {}
        roots = defaultdict(int)

        def register(boundary, kind, index):
            record = normalize(*([(source.rows[c][1], source.rows[c][4]) for c in boundary[k]]
                                 for k in ('before', 'after')))
            rid = record['id'] if record else None
            if record:
                equal(reactions.get(rid, record), record, 'canonical reaction collision')
                reactions[rid] = record
            counts[rid][kind] += 1
            for product in products[index]:
                product_counts[product, rid][kind] += 1
            return rid

        progress('every raw/NET boundary, normalization and once-per-NET counts', run)

        def event_rows():
            for eid, row in source.events.items():
                index = owner[eid]
                boundary = source.boundary([eid])
                rid = register(boundary, 'raw', index)
                for c in boundary['before']:
                    if not source.rows[c][5]:
                        roots[c] |= masks[index]
                yield *row, rid, index + 1

        compare_rows(evidence.execute('SELECT * FROM events ORDER BY id'), event_rows(), 'raw source boundary/reaction')
        net_reactions = []

        def net_rows():
            for i, ids in enumerate(groups):
                b = source.boundary(ids)
                require(all(c not in source.consumers for c in b['isolated_H']), 'open known H endpoint')
                rid = register(b, 'net', i)
                net_reactions.append(rid)
                flags = h_flags[i] | ({'NULL_CHEMISTRY'} if rid is None else set())
                for product in products[i]:
                    product_counts[product, rid].update(flags)
                yield (i + 1, packed(ids), packed(b['before']), packed(b['after']),
                       packed(b['internal_occurrences']), packed([p + 1 for p in parents[i]]),
                       hex(masks[i]), rid, packed(sorted(flags)), packed(h_refs[i]))

        compare_rows(evidence.execute('SELECT * FROM netinstances ORDER BY id'), net_rows(), 'NET source boundary/mask/flags')

        def reaction_rows():
            for rid, record in sorted(reactions.items()):
                yield (rid, *(packed([[t['id'], t['coefficient']] for t in record[k]]) for k in ('before', 'after')),
                       counts[rid]['raw'], counts[rid]['net'])

        compare_rows(evidence.execute('SELECT * FROM reactions ORDER BY id'), reaction_rows(), 'normalized reactions/counts')
        expected_products = []
        for (product, rid), count in product_counts.items():
            expected_products.append((product + ':' + (rid or 'NULL'), product, rid, count['raw'], count['net'],
                packed({k: v for k, v in count.items() if k not in ('raw', 'net')})))
        compare_rows(evidence.execute('SELECT * FROM reaction_products ORDER BY id'),
                     sorted(expected_products), 'product closure counts/flags')
        progress('all full witnesses, variants, post-generation steps and roots', run)
        path_groups = {}

        @lru_cache(maxsize=256)
        def internal(n):
            # Milestones are sparse; do not retain every large NET boundary.
            return set(source.boundary(groups[n - 1])['internal_occurrences'])

        def member_rows():
            for bit, case in enumerate(cases):
                cid, first = case['first_generation_component'], case['first_generation_event']
                equal((source.rows[cid][4], source.rows[cid][5]), (case['formula'], first), 'first generation identity')
                witness = case['witness']
                positions = [i for i, w in enumerate(witness) if w['event'] == first and cid in w['after']]
                require(positions, 'first generation absent from full witness')
                split = case.get('first_generation_trace_index', positions[0])
                require(split in positions, 'generation split')
                events = [w['event'] for w in witness]
                equal(events, sorted(events), 'full witness chronology')
                require(case['component'] in witness[-1]['after'], 'final witness endpoint')
                for w in witness:
                    for side in ('before', 'after'):
                        require(all(c in source.rows for c in w[side]), 'unknown witness occurrence')
                require(all(e in owner and masks[owner[e]] & (1 << bit) for e in milestones(case)),
                        'full witness/failed contact missing from member closure')
                mapping = [owner[e] + 1 if e else None for e in events]
                # NET IDs follow quotient FIFO topology, not observed chronology.
                # Deduplicate each phase independently in raw-witness order.
                refs = witness_refs(mapping, split)
                sequences = [[net_reactions[n - 1] for n in seq if net_reactions[n - 1]] for seq in refs]
                marks = {}
                for name in ('first_generation_event', 'first_nn_event', 'productive_nn_event', 'final_birth'):
                    e = case.get(name)
                    if e:
                        n = owner[e] + 1
                        target = cid if name == 'first_generation_event' else case['component'] if name == 'final_birth' else None
                        compound = len(groups[n - 1]) > 1
                        marks[name] = dict(event=e, net=n, compound=compound,
                            target_internal=target in internal(n) if target is not None else None,
                            raw_only=compound or target in internal(n))
                marks['generation_post_overlap'] = sorted(set(refs[0]) & set(refs[1]))
                marks.update(witness_metadata(events, owner))
                pid = canonical_id('P', [case['formula'], *sequences])
                group = (pid, case['formula'], *map(packed, sequences))
                equal(path_groups.get(pid, group), group, 'path group identity')
                path_groups[pid] = group
                origins = case['final_origins']
                equal(Counter(o['atom'] for o in origins), Counter(source.comp(case['component'])['atoms']), 'final atom origins')
                for o in origins:
                    equal((*source.sources[o['atom']], symbols[o['atom']]),
                          (o['initial_component'], o['role'], o['unit'], o['element']), 'member source variant')
                if not case['source_dag_root']:
                    roots[case['component']] |= 1 << bit
                yield (bit, case['component'], case['formula'], pid, *map(packed, sequences), *map(packed, refs),
                       packed(mapping), packed(marks), packed(case))

        compare_member_rows(evidence.execute('SELECT * FROM members ORDER BY id'), member_rows())
        compare_rows(evidence.execute('SELECT * FROM path_groups ORDER BY id'),
                     (path_groups[p] for p in sorted(path_groups)), 'path groups')
        compare_rows(evidence.execute('SELECT * FROM roots ORDER BY id'),
                     ((c, hex(roots[c])) for c, r in source.rows.items() if not r[5]), 'physical root masks')
        tables = {t: evidence.execute(f'SELECT count(*) FROM {t}').fetchone()[0] for t in sorted(TABLES)}
        equal(set(md), {'schema', 'run', 'material', 'frames', 'bindings', 'mask', 'scope', 'limitations'}, 'metadata keys')
        expected = dict(run=run, material=md['material'], members=len(cases), source_events=len(source.events),
            integrated_nets=len(groups), distinct_reactions=len(reactions), null_raw=counts[None]['raw'],
            null_nets=counts[None]['net'], product_members=dict(Counter(c['formula'] for c in cases)),
            tables={t: n for t, n in tables.items() if n})
        equal(summary, expected, 'run summary')
        progress('source semantics complete', run)
        return expected


class Reader:
    """One anchor scan per page, one semantic/link scan; no target-page reads."""
    def __init__(self, root, files):
        self.root, self.files, self.used = root, files, set()
        self.anchors, self.link_count, self.equations = {}, 0, 0
        for relative in files:
            if relative.endswith('.md'):
                found = set()
                with (root / relative).open(encoding='utf-8') as stream:
                    for line in stream:
                        a = anchor(line.rstrip('\n'))
                        if a is not None:
                            require(a not in found, 'duplicate page anchor')
                            found.add(a)
                self.anchors[relative] = found
        self.target = lru_cache(maxsize=131072)(self._target)

    def _target(self, directory, dest):
        require(not dest.startswith('/') and ':' not in dest and '\\' not in dest, 'unsafe link')
        key = posixpath.normpath(posixpath.join(directory, dest))
        require(key in self.files, 'missing/unlisted link target')
        return key

    def check_links(self, relative, line):
        for link in links(line):
            dest, _, fragment = link.partition('#')
            key = self.target(posixpath.dirname(relative), dest) if dest else relative
            if fragment:
                require(fragment in self.anchors.get(key, set()), 'missing link anchor')
            self.link_count += 1

    @staticmethod
    def semantic(line):
        # Include every chemical/code-bearing line, not just reaction headings.
        # Exclude only the renderer's known explanatory paragraphs containing SQL
        # column names; they cannot contain any equation arrow or species link.
        if '→' in line or '>>' in line or ' -> ' in line or re.search(r'\[S[0-9a-f]{20}\]', line):
            return True
        if line.startswith(('每个成员在 SQLite', '初始分子通过', '实际来源角色', '按物种列出',
                            '每个运行一份 SQLite')):
            return False
        return bool(line and (line.startswith(('#', '<', '- ', '| ', '`', '全运行 raw', '整合 NET',
            '观测边界标签', '最终成员数', '净物种不变', '本次库存无', '本次无已索引', '无非空净'))
            or re.match(r'^\d+\. ', line) or '→' in line or '>>' in line))

    def page(self, relative, expected):
        require(relative in self.files, 'missing page ' + relative)
        self.used.add(relative)

        def actual():
            with (self.root / relative).open(encoding='utf-8') as stream:
                for raw in stream:
                    line = raw.rstrip('\n')
                    self.check_links(relative, line)
                    if self.semantic(line):
                        self.equations += ' → ' in line
                        yield line

        compare_rows(actual(), iter(expected), relative + ' rendered equation/sequence/inventory')


def catalog(root, summaries):
    """Aggregate checked typed records, without renderer helpers or member expansion."""
    species, reactions, counts, products = {}, {}, defaultdict(Counter), defaultdict(Counter)
    paths, roots = defaultdict(dict), defaultdict(Counter)
    for summary in summaries:
        run = summary['run']
        with read_db(root / f'evidence/{run}.sqlite') as db:
            for sid, graph, formula in db.execute('SELECT * FROM species'):
                value = dict(id=sid, graph=graph, formula=formula)
                equal(species.get(sid, value), value, 'cross-run species')
                species[sid] = value
            for rid, left, right, raw, net in db.execute('SELECT * FROM reactions'):
                value = dict(id=rid, **{k: [dict(species[s], coefficient=n) for s, n in json.loads(text)]
                                      for k, text in (('before', left), ('after', right))})
                equal(reactions.get(rid, value), value, 'cross-run reaction')
                reactions[rid] = value
                counts[rid].update(raw=raw, net=net)
            for _, product, rid, raw, net, flags in db.execute('SELECT * FROM reaction_products'):
                products[product, rid].update(raw=raw, net=net)
                products[product, rid].update(json.loads(flags))
            for pid, product, main, post in db.execute('SELECT * FROM path_groups'):
                seq = [json.loads(main), json.loads(post)]
                group = paths[product].setdefault(pid, dict(seq=seq, members=[]))
                equal(group['seq'], seq, 'cross-run path sequence')
            bits = defaultdict(int)
            for bit, cid, product, pid in db.execute('SELECT id,component,product,path_group FROM members ORDER BY id'):
                paths[product][pid]['members'].append((run, cid, bit))
                bits[product] |= 1 << bit
            for cid, mask, sid in db.execute('SELECT r.id,r.membermask,c.species FROM roots r JOIN components c ON c.id=r.id'):
                for p, b in bits.items():
                    if int(mask, 16) & b:
                        roots[p][sid] += 1
    return species, reactions, counts, products, paths, roots


def equation(record, view, species_links):
    sides = []
    for key in ('before', 'after'):
        terms = []
        for t in record[key]:
            label = t['formula' if view == 'formula' else 'graph']
            coefficient = '' if t['coefficient'] == 1 else str(t['coefficient']) + ' '
            terms.append(f'{coefficient}`{label}` [{t["id"]}]({species_links[t["id"]]})')
        sides.append(' + '.join(terms))
    return ' → '.join(sides)


def chunks(values, size):
    for start in range(0, len(values), size):
        yield start // size + 1, values[start:start + size]


def check_reader(root, report):
    progress('index page anchors once')
    reader = Reader(root, report['files'])
    inventory, all_species = [], {}
    for material in MATERIALS:
        progress('all catalogs, paired main pages and full path pages', material)
        selected = [s for s in report['runs'] if s['material'] == material]
        species, reactions, counts, products, paths, roots = catalog(root, selected)
        for sid, s in species.items():
            equal(all_species.get(sid, s), s, 'cross-material species')
            all_species[sid] = s
        sids, rids = sorted(species), sorted(reactions)
        slinks = {s: f'../catalog/{material}-species-{i // PAGE_SIZE + 1:06d}.md#{s}' for i, s in enumerate(sids)}
        rlinks = {r: f'../catalog/{material}-reactions-{i // PAGE_SIZE + 1:06d}.md#{r}' for i, r in enumerate(rids)}
        relative = f'catalog/{material}-reactions.jsonl'
        require(relative in report['files'], 'missing canonical JSONL')
        reader.used.add(relative)
        with (root / relative).open(encoding='utf-8') as stream:
            compare_rows((packed(json.loads(line)) for line in stream),
                (packed(dict(reactions[r], raw_count=counts[r]['raw'], net_count=counts[r]['net'])) for r in rids),
                'canonical reactions JSONL')
        for page, ids in chunks(sids, PAGE_SIZE):
            lines = [f'# {material}：完整观测物种']
            for sid in ids:
                s = species[sid]
                lines += [f'<a id="{sid}"></a>', f'## {sid}', f'`{s["formula"]}` · `{s["graph"]}`']
            reader.page(f'catalog/{material}-species-{page:06d}.md', lines)
        for page, ids in chunks(rids, PAGE_SIZE):
            lines = [f'# {material}：规范反应目录']
            for rid in ids:
                lines += [f'<a id="{rid}"></a>', f'## {rid}']
                lines += [equation(reactions[rid], v, slinks) for v in VIEWS]
                lines += [f'全运行 raw 次数：{counts[rid]["raw"]}；全运行 NET 次数：{counts[rid]["net"]}。']
            reader.page(f'catalog/{material}-reactions-{page:06d}.md', lines)
        for product in TARGETS:
            group_ids = sorted(paths[product])
            path_pages = []
            for page, ids in chunks(group_ids, PATH_PAGE_SIZE):
                relative = f'paths/{material}_{product}-{page:06d}.md'
                path_pages.append(relative)

                def path_lines():
                    yield f'# {material} / {product}：精确序列组（全部成员）'
                    for pid in ids:
                        yield f'<a id="{pid}"></a>'
                        yield f'## {pid}'
                        group = paths[product][pid]
                        for index, sequence in enumerate(group['seq']):
                            if index:
                                yield '<details>'
                                yield '<summary>生成后完整步骤</summary>'
                            else:
                                yield '### 至首次生成'
                            for view, label in (('formula', '分子式序列'), ('smiles', 'SMILES 序列')):
                                yield f'#### {label}'
                                for step, rid in enumerate(sequence, 1):
                                    yield f'{step}. {equation(reactions[rid], view, slinks)} （[规范记录]({rlinks[rid]})）'
                                if not sequence:
                                    yield '无非空净物种反应式；见初始分子或净物种不变的实例证据。'
                            if index:
                                yield '</details>'
                        yield '### 全部成员与来源证据'
                        for run, cid, bit in group['members']:
                            yield f'- [{run}/C{cid}](../evidence/{run}.sqlite), members.id={bit}'

                reader.page(relative, path_lines())
            n = sum(s['product_members'].get(product, 0) for s in selected)
            required = sorted(r for (p, r), c in products.items() if p == product and r and c['net'])
            pages = list(chunks(required, PAGE_SIZE)) or [(1, [])]
            for view in VIEWS:
                main = f'{view}/{material}_{product}.md'
                extras = [f'{view}/{material}_{product}-reactions-{i:06d}.md' for i, _ in pages[1:]]
                for (page, ids), relative in zip(pages, [main] + extras):
                    label = '分子式' if view == 'formula' else 'SMILES'
                    lines = [f'# {material} / {product}：{label}反应式',
                             f'最终成员数：{n if selected else "未运行"}；精确序列组数：{len(group_ids)}。']
                    if page == 1:
                        lines += ['## 初始完整分子库存']
                        for sid, count in sorted(roots[product].items()):
                            s = species[sid]
                            lines += [f'- `{s["formula"]}` · `{s["graph"]}` [{sid}]({slinks[sid]})，{count} 个初始实例。']
                        if not roots[product]:
                            lines += ['本次无已索引初始分子。']
                    lines += ['## 观测反应式：全部前驱闭包']
                    for rid in ids:
                        lines += [f'### {rid}', equation(reactions[rid], view, slinks),
                                  f'整合 NET 频次：**{products[product, rid]["net"]}**。[规范记录]({rlinks[rid]})。']
                        flags = {k: v for k, v in products[product, rid].items() if k not in ('raw', 'net')}
                        if flags:
                            lines += ['观测边界标签（NET 次数）：' + packed(flags) + '。']
                    if not required:
                        lines += ['本次库存无非空整合反应式；不表示机理数为零。']
                    if page == 1:
                        lines += ['## 全部路径与证据']
                        lines += [f'- [完整序列：{Path(p).name}](../{p})' for p in path_pages]
                        lines += [f'- [后续反应式：{Path(p).name}]({Path(p).name})' for p in extras]
                        lines += [f'净物种不变的 NET 另存次数：{products[product, None]["net"]}。'
                                  '`netinstances.flags` 区分 OPEN_CENSORED（未闭合）、'
                                  'COUPLED_TRANSFER（耦合转移）与 MULTISITE_OBSERVED（仅多中心），'
                                  '包括净物种不变的实例；内部原始时点见 `members.milestones`，不虚构边界中间体。']
                        flags = {k: v for k, v in products[product, None].items() if k not in ('raw', 'net')}
                        if flags:
                            lines += ['净物种不变的边界标签：' + packed(flags) + '。']
                        lines += [f'- [完整实例证据：{s["run"]}](../evidence/{s["run"]}.sqlite)' for s in selected]
                    reader.page(relative, lines)
            inventory.append((material, product, n if selected else '未运行', len(required), len(group_ids)))
    lines = ['# 观测反应报告', '| 材料 | 产品 | 成员数 | 不同反应式数 | 路径组数 | 分子式 | SMILES |',
             '| --- | --- | ---: | ---: | ---: | --- | --- |']
    for m, p, n, r, g in inventory:
        lines += [f'| {m} | {p} | {n} | {r} | {g} | [分子式](formula/{m}_{p}.md) | [SMILES](smiles/{m}_{p}.md) |']
    lines += ['## 计数与证据边界', '## 完整材料目录']
    lines += [f'- [{Path(p).name}]({p})' for p in sorted(reader.used) if p.startswith('catalog/')]
    reader.page('README.md', lines)
    equal(reader.used | {f'evidence/{s["run"]}.sqlite' for s in report['runs']}, set(report['files']),
          'complete reader file coverage')
    return dict(links=reader.link_count, rendered_equations=reader.equations,
                anchor_pages=len(reader.anchors), main_documents=24)


def validate_delivery(*, delivery_root, source_root, workers=1, output=None):
    started = monotonic()
    root, source_root = Path(delivery_root).resolve(), Path(source_root).resolve()
    require(type(workers) is int and workers > 0, 'workers must be a positive integer')
    report_path = root / 'report.json'
    require(report_path.is_file(), 'report.json absent: incomplete delivery; no waiting or polling')
    report_hash, report = digest(report_path), json.loads(report_path.read_text())
    require(report.get('schema') == SCHEMA and report.get('status') == 'COMPLETE_OBSERVED_REACTION_REPORT',
            'not a COMPLETE species reaction report')
    destination = Path(output).resolve() if output else root / 'semantic-validation.json'
    require(not destination.exists(), 'validation output already exists; choose a new file')
    require(source_root not in destination.parents or root in destination.parents, 'output must not modify source-root')
    protected = [report_path, *(local_file(root, p) for p in report['files']),
                 *(Path(p).resolve() for p in report['input_files_sha256'])]
    require(all(destination != p and p not in destination.parents and destination not in p.parents for p in protected),
            'output overlaps protected input')
    result = dict(schema=QA_SCHEMA, status='FAIL', passed=False, delivery_root=str(root), source_root=str(source_root),
                  report_sha256=report_hash, workers=workers, evidence_level=EVIDENCE_LEVEL,
                  hashes_before=False, hashes_after=False, runs=[])
    inputs = report['input_files_sha256']
    metadata_hashes = {}
    try:
        metadata_hashes = publication_metadata(root, report, report_hash, source_root)
        progress('bind approved source/generation/H banks')
        jobs, inputs = source_bindings(root, report, source_root)
        require(all(destination != Path(p).resolve() for p in inputs), 'output overlaps approved source')
        require(report['inputs_unchanged'] is True, 'generator input mutation')
        main = [f'{v}/{m}_{p}.md' for v in VIEWS for m in MATERIALS for p in TARGETS]
        equal(report['main_documents'], main, '24 paired main documents')
        require(not Reader.semantic(report['limitations']), 'chemical text in limitations')
        check_display_metadata(report, jobs)
        actual = set()
        for p in root.rglob('*'):
            if p == destination or not p.is_file():
                continue
            relative = p.relative_to(root).as_posix()
            if str(p) in metadata_hashes:
                require(relative not in report['files'], 'publication metadata listed as chemical file')
                continue
            if relative not in report['files'] and p.suffix == '.json' and p != report_path and p.stat().st_size < 1048576:
                prior = json.loads(p.read_text())
                if (isinstance(prior, dict) and prior.get('schema') == QA_SCHEMA and
                        prior.get('report_sha256') == report_hash and prior.get('delivery_root') == str(root)):
                    continue
            actual.add(relative)
        equal(actual, set(report['files']) | {'report.json'}, 'physical delivery file coverage')
        equal(report['total_bytes'], sum(x['bytes'] for x in report['files'].values()), 'total bytes')
        progress('physical hashes before')
        hashes_unchanged(root, report, report_hash, inputs, metadata_hashes)
        result['hashes_before'] = True
        if workers == 1:
            results = [check_run(root, job) for job in jobs]
        else:
            results = []
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = [pool.submit(check_run, root, job) for job in jobs]
                for future in as_completed(futures):
                    results.append(future.result())
        result['runs'] = sorted(results, key=lambda r: r['run'])
        result.update(check_reader(root, report))
        result['final_members'] = sum(r['members'] for r in results)
        result['passed'] = True
    except (ValueError, KeyError, TypeError, OSError, IndexError, sqlite3.Error, RuntimeError) as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        progress('physical hashes after')
        try:
            hashes_unchanged(root, report, report_hash, inputs, metadata_hashes)
            result['hashes_after'] = True
        except (ValueError, KeyError, TypeError, OSError) as exc:
            result['passed'] = False
            result['hash_error'] = f'{type(exc).__name__}: {exc}'
    result['status'] = 'PASS' if result['passed'] else 'FAIL'
    result['seconds'] = round(monotonic() - started, 3)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + '\n')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--delivery-root', required=True)
    parser.add_argument('--source-root', required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', help='fresh result file; default DELIVERY/semantic-validation.json')
    try:
        result = validate_delivery(**vars(parser.parse_args(argv)))
    except (ValueError, OSError, KeyError, TypeError, sqlite3.Error) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())