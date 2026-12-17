"""Species-cancelled observed reactions over authoritative occurrence/H evidence.

Run with python -m scripts._lib.traj2report.reaction_report --output-root SOURCE
--staging-output-root FRESH --workers N. This is a preprocessing extension, NOT
native reactionabcd events or elementary-mechanism classification. No old reports,
motifs, route labels, or representative members enter chemical/path equivalence.
Display-only refresh: --refresh-input COMPLETE_STAGE --staging-output-root FRESH.
Copies evidence, never mutates the input stage or rereads upstream source banks.
"""
import argparse
import hashlib
import json
import multiprocessing
import shutil
import sqlite3
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from . import equations as eq
from .core import (TARGETS, component, digest, formula_inventory, graph_signature,
                   read_db, require, typed_signature)
from .hydrogen_flow import validated_hflow
from .terminal import check_seals, packed

SCHEMA = 'species-reaction-report-v1'
PAGE_SIZE = 1000
PATH_PAGE_SIZE = 20
LIMITS = ('仅用含显式 H 的完整观测连接图；不推断电荷、键级、自旋或 IUPAC 命名。'
          '按 ReacNet 完整 SMILES 多重集消去相同物种，不按分子式消去异构体。'
          'raw 是相邻帧原始事件；NET 是同一 H 整合后的依赖凸闭合宏步骤，不是基元反应。'
          '产品频次覆盖全部前驱闭包，每个运行内每个 NET 只计一次，不按最终成员重复计数。'
          '成员数、不同反应式数和路径组数均不是机理数；不预设组数，不截断步骤。'
          '路径按各阶段 NET 在完整原始见证中的首次出现展示，不是宏步骤执行顺序。'
          'NET 区间可交错、重叠或跨越首次生成时点；编号列表不表示线性化学或基元反应序列。'
          '共享制备保留各实例的真实父依赖，不能自由拼接。净物种不变的原子交换仍保留证据；'
          'OPEN_CENSORED 表示未闭合 H 边界，不虚构受体。')


def _id(prefix, value):
    return prefix + hashlib.sha256(packed(value).encode()).hexdigest()[:20]


def species_record(c):
    inventory, graph = graph_signature(c['graph'])
    require(inventory == formula_inventory(c['formula']), 'graph/formula mismatch')
    return dict(id=_id('S', graph), graph=graph, formula=c['formula'])


def normalize_reaction(before, after):
    """ReacNet full-SMILES multiset subtraction; call AFTER occurrence balance.

    Formula is bound to the graph, never a cancellation or coalescing key. Both
    display forms consume these same typed terms. None means null chemistry only.
    """
    species, sides = {}, []
    for side in (before, after):
        counts = Counter()
        for c in side:
            s = species_record(c)
            require(s['graph'] not in species or species[s['graph']] == s,
                    'multiple formulas for canonical graph')
            species[s['graph']] = s
            counts[s['graph']] += 1
        sides.append(counts)
    common = sides[0] & sides[1]
    net = [s - common for s in sides]
    if not any(net):
        return None
    require(all(net), 'one-sided chemical boundary')
    key = tuple(tuple(sorted(s.items())) for s in net)
    terms = [[dict(species[g], coefficient=n) for g, n in side] for side in key]
    return dict(id=_id('R', key), key=key, before=terms[0], after=terms[1])


def reactionabcd_counts(reactions):
    """Small comparison API: iterable of (full component dicts left, right).

    Keys are directed pairs of sorted (canonical full SMILES, multiplicity).
    Caller supplies adjacent-frame observations, NOT member-expanded histories.
    """
    counts = Counter()
    for before, after in reactions:
        record = normalize_reaction(before, after)
        if record:
            counts[record['key']] += 1
    return counts


DDL = '''
CREATE TABLE metadata(id TEXT PRIMARY KEY,value TEXT);
CREATE TABLE species(id TEXT PRIMARY KEY,graph TEXT UNIQUE,formula TEXT);
CREATE TABLE components(id INTEGER PRIMARY KEY,species TEXT REFERENCES species(id),
 atoms TEXT,bonds TEXT,producer INTEGER,frame INTEGER);
CREATE TABLE sources(id INTEGER PRIMARY KEY,component INTEGER REFERENCES components(id),
 role TEXT,unit TEXT,element TEXT);
CREATE TABLE reactions(id TEXT PRIMARY KEY,before_terms TEXT,after_terms TEXT,
 raw_count INTEGER,net_count INTEGER);
CREATE TABLE events(id INTEGER PRIMARY KEY,frame INTEGER,before_ids TEXT,after_ids TEXT,
 parents TEXT,source_equation TEXT,reaction TEXT REFERENCES reactions(id),net INTEGER);
CREATE TABLE netinstances(id INTEGER PRIMARY KEY,raw_events TEXT,before_ids TEXT,
 after_ids TEXT,internal TEXT,parents TEXT,membermask TEXT,
 reaction TEXT REFERENCES reactions(id),flags TEXT,h_refs TEXT);
CREATE TABLE reaction_products(id TEXT PRIMARY KEY,product TEXT,reaction TEXT REFERENCES reactions(id),
 raw_count INTEGER,net_count INTEGER,flags TEXT);
CREATE TABLE roots(id INTEGER PRIMARY KEY REFERENCES components(id),membermask TEXT);
CREATE TABLE hydrogen_flow(id INTEGER PRIMARY KEY REFERENCES components(id),evidence TEXT);
CREATE TABLE path_groups(id TEXT PRIMARY KEY,product TEXT,mainsequence TEXT,postsequence TEXT);
CREATE TABLE members(id INTEGER PRIMARY KEY,component INTEGER UNIQUE REFERENCES components(id),
 product TEXT,path_group TEXT REFERENCES path_groups(id),mainsequence TEXT,postsequence TEXT,
 generation_nets TEXT,postgeneration_nets TEXT,witness_nets TEXT,milestones TEXT,case_json TEXT);
'''


def member_path(case, plan, net_reactions, get_boundary, components):
    """Never use loop-erased transitions to choose the generation path."""
    witness = case['witness']
    first, cid = case['first_generation_event'], case['first_generation_component']
    require(cid in components and components[cid][4] == case['formula'] and
            components[cid][5] == first, 'missing/wrong first generation target')
    positions = [i for i, w in enumerate(witness) if w['event'] == first and cid in w['after']]
    require(positions, 'first generation absent from full witness')
    split = case.get('first_generation_trace_index', positions[0])
    require(split in positions, 'wrong generation witness endpoint')
    event_ids = [w['event'] for w in witness]
    require(event_ids == sorted(event_ids), 'nonchronological anchor witness')
    require(case['component'] in witness[-1]['after'], 'missing final target in witness')
    require(all(c in components for w in witness for k in ('before', 'after') for c in w[k]),
            'missing witness component')
    owner = plan['event_group']
    mapping = [owner[e] + 1 if e else None for e in event_ids]
    refs = [list(dict.fromkeys(n for n in part if n is not None))
            for part in (mapping[:split + 1], mapping[split + 1:])]
    seq = [[net_reactions[n - 1] for n in part if net_reactions[n - 1]] for part in refs]
    intervals = {}
    for position, n in enumerate(mapping):
        if n is None:
            continue
        interval = intervals.setdefault(str(n), dict(min_position=position, max_position=position,
            witness_count=0, noncontiguous=False, interleaving_gaps=[]))
        if interval['witness_count'] and position > interval['max_position'] + 1:
            # Inclusive gaps index witness_nets/case_json.witness, retaining the
            # intervening NET identities there without a quadratic pair listing.
            interval['interleaving_gaps'].append([interval['max_position'] + 1, position - 1])
            interval['noncontiguous'] = True
        interval['max_position'] = position
        interval['witness_count'] += 1
    milestones = dict(display_order='first_raw_witness_appearance_per_phase',
        position_basis='zero_based_full_case_witness', linear_chemical_sequence=False,
        net_witness_intervals=intervals)
    for name in ('first_generation_event', 'first_nn_event', 'productive_nn_event', 'final_birth'):
        e = case.get(name)
        if e:
            n = owner[e] + 1
            b = get_boundary(n)
            target = cid if name == 'first_generation_event' else case['component'] if name == 'final_birth' else None
            milestones[name] = dict(event=e, net=n, compound=len(b['raw_events']) > 1,
                target_internal=target in b['internal'] if target is not None else None,
                raw_only=len(b['raw_events']) > 1 or target in b['internal'])
    milestones['generation_post_overlap'] = sorted(set(refs[0]) & set(refs[1]))
    return seq, refs, mapping, milestones


def _populate(db, run, material, events, components, sources, symbols, cases, hrows, frames,
              bindings, verify=False, limitations=LIMITS):
    """One plan and one pass per row class; verify replays the persisted evidence.

    All source rows (including outside the selected products) are kept once. Thus
    global counts and final inventory can be independently recomputed; product
    counts use masks, without expanding the precursor DAG for every member.
    """
    plan = eq.plan_equations(events, components, cases, hrows, frames)
    rows, species, reactions = Counter(), {}, {}
    counts, product_counts = defaultdict(Counter), defaultdict(Counter)
    comp = lru_cache(maxsize=32768)(lambda c: component(components[c]))

    def put(table, row):
        if verify:
            require(db.execute(f'SELECT * FROM {table} WHERE id=?', (row[0],)).fetchone() == tuple(row),
                    f'evidence mismatch: {table}/{row[0]}')
        else:
            db.execute(f'INSERT INTO {table} VALUES ({",".join("?" for _ in row)})', row)
        rows[table] += 1

    for key, value in dict(schema=SCHEMA, run=run, material=material, frames=frames,
                           bindings=bindings, mask='hex integer; bit i = members.id i',
                           scope='global=all source events/NETs; product=full imported closure',
                           limitations=limitations).items():
        put('metadata', (key, packed(value)))
    require(set(symbols) == set(sources), 'missing atom/source typing')
    for cid in components:
        c = comp(cid)
        s = species_record(c)
        require(all(a in symbols for a in c['atoms']), 'unknown atom identity')
        require(Counter(symbols[a] for a in c['atoms']) == formula_inventory(c['formula']),
            'graph atom inventory mismatch')
        index = {a: i for i, a in enumerate(c['atoms'])}
        require(typed_signature(tuple(symbols[a] for a in c['atoms']),
                tuple((index[a], index[b], o) for a, b, o in c['bonds'])) == s['graph'],
                'observed graph differs from typed occurrence bonds')
        if s['id'] not in species:
            species[s['id']] = s
            put('species', (s['id'], s['graph'], s['formula']))
        require(species[s['id']] == s, 'multiple formulas for canonical graph or ID collision')
        put('components', (cid, s['id'], components[cid][2], components[cid][3], c['producer'], c['frame']))
    for atom, (root, role, unit) in sorted(sources.items()):
        require(root in components and not comp(root)['producer'] and atom in comp(root)['atoms'],
                'missing source root')
        put('sources', (atom, root, role, unit, symbols[atom]))

    def register(boundary, kind, productmask):
        record = normalize_reaction(*( [comp(c) for c in boundary[k]] for k in ('before', 'after')))
        rid = record['id'] if record else None
        if record:
            require(rid not in reactions or reactions[rid] == record, 'reaction ID collision')
            reactions[rid] = record
        counts[rid][kind] += 1
        for bit, product in enumerate(TARGETS):
            if productmask & (1 << bit):
                product_counts[product, rid][kind] += 1
        return rid

    roots = defaultdict(int)
    for eid, row in events.items():
        index = plan['event_group'][eid]
        b = eq.boundary([eid], events, components, comp)
        rid = register(b, 'raw', plan['product_masks'][index])
        put('events', (*row, rid, index + 1))
        for cid in b['before']:
            if not comp(cid)['producer']:
                roots[cid] |= plan['masks'][index]
    h_by_net = defaultdict(list)
    hflags = defaultdict(set)
    for cid, text in hrows:
        h = json.loads(text)
        n = plan['event_group'][h['provider']]
        h_by_net[n].append(cid)
        if h['classification'] == 'CENSORED':
            hflags[n].add('OPEN_CENSORED')
        if h['classification'] == 'MULTICENTER':
            hflags[n].add('MULTISITE_OBSERVED')
        if h['classification'] == 'COUPLED_TRANSFER':
            hflags[n].add('COUPLED_TRANSFER')
        put('hydrogen_flow', (cid, text))
    net_reactions = []
    for index, ids in enumerate(plan['groups']):
        b = eq.boundary(ids, events, components, comp)
        rid = register(b, 'net', plan['product_masks'][index])
        net_reactions.append(rid)
        parents = sorted({plan['event_group'][p] + 1 for e in ids
                          for p in json.loads(events[e][4])} - {index + 1})
        require(all(p <= index for p in parents), 'non-topological NET parents')
        flags = hflags[index] | ({'NULL_CHEMISTRY'} if rid is None else set())
        for bit, product in enumerate(TARGETS):
            if plan['product_masks'][index] & (1 << bit):
                product_counts[product, rid].update(flags)
        put('netinstances', (index + 1, packed(ids), packed(b['before']), packed(b['after']),
            packed(b['internal_occurrences']), packed(parents), hex(plan['masks'][index]), rid,
            packed(sorted(flags)), packed(h_by_net[index])))
    for rid, record in sorted(reactions.items()):
        terms = [packed([(t['id'], t['coefficient']) for t in record[k]]) for k in ('before', 'after')]
        put('reactions', (rid, *terms, counts[rid]['raw'], counts[rid]['net']))
    for (product, rid), count in sorted(product_counts.items(), key=lambda x: (x[0][0], x[0][1] or '')):
        flags = {k: v for k, v in count.items() if k not in ('raw', 'net')}
        put('reaction_products', (product + ':' + (rid or 'NULL'), product, rid, count['raw'], count['net'], packed(flags)))

    def get_boundary(n):
        row = db.execute('SELECT raw_events,internal FROM netinstances WHERE id=?', (n,)).fetchone()
        return dict(raw_events=json.loads(row[0]), internal=json.loads(row[1]))

    groups = {}
    for bit, case in enumerate(cases):
        seq, refs, mapping, milestones = member_path(case, plan, net_reactions, get_boundary, components)
        key = (case['formula'], *seq)
        pid = _id('P', key)
        require(pid not in groups or groups[pid] == key, 'path ID collision')
        if pid not in groups:
            groups[pid] = key
            put('path_groups', (pid, case['formula'], *map(packed, seq)))
        put('members', (bit, case['component'], case['formula'], pid, *map(packed, seq),
                        *map(packed, refs), packed(mapping), packed(milestones), packed(case)))
        if not case['source_dag_root']:
            roots[case['component']] |= 1 << bit
        for origin in case['final_origins']:
            a = origin['atom']
            require((origin['initial_component'], origin['role'], origin['unit']) == tuple(sources[a])
                    and origin['element'] == symbols[a], 'member source origin mismatch')
    for cid, c in components.items():
        if not c[5]:
            put('roots', (cid, hex(roots[cid])))
    if verify:
        for table in (r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")):
            require(db.execute(f'SELECT count(*) FROM {table}').fetchone()[0] == rows[table],
                    f'extra/missing evidence rows: {table}')
    require(not db.execute('PRAGMA foreign_key_check').fetchall(), 'broken evidence references')
    return dict(run=run, material=material, members=len(cases), source_events=len(events),
                integrated_nets=len(plan['groups']), distinct_reactions=len(reactions),
                null_raw=counts[None]['raw'], null_nets=counts[None]['net'],
                product_members=dict(Counter(c['formula'] for c in cases)), tables=dict(rows))


def write_evidence(path, *, run, material, events, components, sources, symbols, cases,
                   hrows, frames, bindings=None):
    """Synthetic/worker API; a new per-run SQLite, never an existing source path."""
    path = Path(path)
    with path.open('xb'):
        pass
    with sqlite3.connect(path) as db:
        db.executescript(DDL)
        result = _populate(db, run, material, events, components, sources, symbols,
                           cases, list(hrows), frames, bindings or {})
    return result


def validate_evidence(path):
    """Read-only replay from self-contained SQLite, without original source files.

    Rechecks full source inventory, typed graphs, H contraction, occurrence balance,
    species counts, masks and complete member/path mappings, including null NETs.
    Original approvals remain bound by metadata; replay cannot certify forged banks.
    """
    with read_db(path) as db:
        require(db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok', 'SQLite integrity failure')
        md = {k: json.loads(v) for k, v in db.execute('SELECT * FROM metadata')}
        require(md['schema'] == SCHEMA, 'unsupported reaction report schema')
        components = {r[0]: r for r in db.execute('SELECT c.id,s.graph,c.atoms,c.bonds,s.formula,c.producer,c.frame '
                      'FROM components c JOIN species s ON s.id=c.species ORDER BY c.id')}
        events = {r[0]: r for r in db.execute('SELECT id,frame,before_ids,after_ids,parents,source_equation FROM events ORDER BY id')}
        sources, symbols = {}, {}
        for atom, root, role, unit, element in db.execute('SELECT * FROM sources ORDER BY id'):
            sources[atom], symbols[atom] = (root, role, unit), element
        cases = [json.loads(r[0]) for r in db.execute('SELECT case_json FROM members ORDER BY component')]
        hrows = list(db.execute('SELECT * FROM hydrogen_flow ORDER BY id'))
        return _populate(db, md['run'], md['material'], events, components, sources, symbols,
                         cases, hrows, md['frames'], md['bindings'], verify=True,
                         limitations=md['limitations'])


def _worker(item, destination):
    from .cli import typing
    md, run = item['metadata'], item['run']
    require(digest(item['path']) == item['approved']['output_sha256'], 'generation changed before read')
    record, cfg = json.loads(md['record']), json.loads(md['config'])
    with read_db(md['source']) as db, read_db(item['path']) as bank, read_db(md['hflow']) as hb:
        for connection in (db, bank, hb):
            connection.execute('BEGIN')
        require(dict(bank.execute('SELECT * FROM metadata')) == md, 'generation metadata changed')
        seals = check_seals(db, record, cfg)
        require(seals == json.loads(md['source_seals']), 'source seal binding mismatch')
        hcompletion = dict(hb.execute('SELECT * FROM completion'))
        summary = json.loads(hcompletion['summary'])
        require(hcompletion['state'] == 'complete' and Path(summary['source']).resolve() == Path(md['source']).resolve()
                and all(summary['source_completion_seals'][k] == v for k, v in seals.items()), 'H/source binding mismatch')
        events = {r[0]: r for r in db.execute('SELECT * FROM events ORDER BY id')}
        components = {r[0]: r for r in db.execute('SELECT * FROM components ORDER BY id')}
        sources = {r[0]: r[1:] for r in db.execute('SELECT * FROM sources ORDER BY atom')}
        cases = []
        for cid, mid, variant, text in bank.execute('SELECT * FROM cases ORDER BY component'):
            case = json.loads(text)
            require((cid, mid, variant) == (case['component'], case['mainline'], case['preparation_route']),
                    'generation case row mismatch')
            cases.append(case)
        bindings = dict(source_seals=seals, source=md['source'], record=record, config=cfg,
                        generation=str(item['path']), generation_sha256=item['approved']['output_sha256'],
                        hflow=item['binding'])
        return write_evidence(destination, run=run, material=record['material'], events=events,
            components=components, sources=sources, symbols=typing(record, cfg['elements_by_lammps_type']),
            cases=cases, hrows=hb.execute('SELECT component,evidence FROM hydrogen_flow ORDER BY component'),
            frames=cfg['frames'], bindings=bindings)


def _load_catalog(paths):
    species, reactions, counts, products, paths_by_product, roots = {}, {}, defaultdict(Counter), defaultdict(Counter), {}, {}
    for path in paths:
        with read_db(path) as db:
            md = {k: json.loads(v) for k, v in db.execute('SELECT * FROM metadata')}
            run = md['run']
            for sid, graph, formula in db.execute('SELECT * FROM species'):
                value = dict(id=sid, graph=graph, formula=formula)
                require(sid not in species or species[sid] == value, 'cross-run graph/formula mismatch')
                species[sid] = value
            for rid, left, right, raw, net in db.execute('SELECT * FROM reactions'):
                terms = [[dict(species[s], coefficient=n) for s, n in json.loads(side)] for side in (left, right)]
                value = dict(id=rid, before=terms[0], after=terms[1])
                require(rid not in reactions or reactions[rid] == value, 'cross-run reaction mismatch')
                reactions[rid] = value
                counts[rid].update(raw=raw, net=net)
            for _, product, rid, raw, net, flags in db.execute('SELECT * FROM reaction_products'):
                products[product, rid].update(raw=raw, net=net)
                products[product, rid].update(json.loads(flags))
            product_bits = defaultdict(int)
            for bit, cid, product, pid in db.execute('SELECT id,component,product,path_group FROM members ORDER BY id'):
                product_bits[product] |= 1 << bit
                paths_by_product.setdefault(product, {}).setdefault(pid, dict(members=[]))['members'].append((run, cid, bit))
            for pid, product, main, post in db.execute('SELECT * FROM path_groups'):
                group = paths_by_product[product][pid]
                seq = [json.loads(main), json.loads(post)]
                require('seq' not in group or group['seq'] == seq, 'cross-run path collision')
                group['seq'] = seq
            for cid, mask, sid in db.execute('SELECT r.id,r.membermask,c.species FROM roots r JOIN components c ON c.id=r.id'):
                for product, bits in product_bits.items():
                    if int(mask, 16) & bits:
                        roots.setdefault(product, Counter())[sid] += 1
    return species, reactions, counts, products, paths_by_product, roots


def _term_text(record, view, links):
    def term(t):
        label = t['formula'] if view == 'formula' else t['graph']
        # Do not coalesce formula-identical isomers. Each term has its own species link.
        return (f"{t['coefficient']} " if t['coefficient'] > 1 else '') + f"`{label}` [{t['id']}]({links[t['id']]})"
    return ' → '.join(' + '.join(map(term, record[k])) for k in ('before', 'after'))


def _chunks(values):
    for start in range(0, len(values), PAGE_SIZE):
        yield start // PAGE_SIZE + 1, values[start:start + PAGE_SIZE]


def render(stage, summaries):
    """24 equation-first documents; all overflow catalogs/path groups are linked."""
    out = eq.Output(stage, False)
    inventory = []
    all_species = {}
    for material in eq.MATERIALS:
        selected = [s for s in summaries if s['material'] == material]
        banks = [stage / 'evidence' / (s['run'] + '.sqlite') for s in selected]
        species, reactions, counts, products, paths, roots = _load_catalog(banks)
        for sid, record in species.items():
            require(sid not in all_species or all_species[sid] == record, 'cross-material graph/formula mismatch')
            all_species[sid] = record
        sids, rids = sorted(species), sorted(reactions)
        slinks = {s: f'../catalog/{material}-species-{i // PAGE_SIZE + 1:06d}.md#{s}' for i, s in enumerate(sids)}
        rlinks = {r: f'../catalog/{material}-reactions-{i // PAGE_SIZE + 1:06d}.md#{r}' for i, r in enumerate(rids)}
        with out.open(f'catalog/{material}-reactions.jsonl') as write:
            for rid in rids:
                write(packed(dict(reactions[rid], raw_count=counts[rid]['raw'],
                                  net_count=counts[rid]['net'])) + '\n')
        for page, ids in _chunks(sids):
            with out.open(f'catalog/{material}-species-{page:06d}.md') as write:
                write(f'# {material}：完整观测物种\n\n')
                for sid in ids:
                    s = species[sid]
                    write(f'<a id="{sid}"></a>\n## {sid}\n\n`{s["formula"]}` · `{s["graph"]}`\n\n')
        for page, ids in _chunks(rids):
            with out.open(f'catalog/{material}-reactions-{page:06d}.md') as write:
                write(f'# {material}：规范反应目录\n\n{LIMITS}\n\n')
                for rid in ids:
                    write(f'<a id="{rid}"></a>\n## {rid}\n\n')
                    for view in ('formula', 'smiles'):
                        write(_term_text(reactions[rid], view, slinks) + '\n\n')
                    write(f'全运行 raw 次数：{counts[rid]["raw"]}；'
                          f'全运行 NET 次数：{counts[rid]["net"]}。\n\n')
        for product in TARGETS:
            group_ids = sorted(paths.get(product, {}))
            path_pages = []
            for start in range(0, len(group_ids), PATH_PAGE_SIZE):
                page = start // PATH_PAGE_SIZE + 1
                ids = group_ids[start:start + PATH_PAGE_SIZE]
                relative = f'paths/{material}_{product}-{page:06d}.md'
                path_pages.append(relative)
                with out.open(relative) as write:
                    write(f'# {material} / {product}：精确序列组（全部成员）\n\n{LIMITS}\n\n')
                    for pid in ids:
                        group = paths[product][pid]
                        write(f'<a id="{pid}"></a>\n## {pid}\n\n')
                        for index, sequence in enumerate(group['seq']):
                            if index:
                                write('<details>\n<summary>生成后完整步骤</summary>\n\n')
                            else:
                                write('### 至首次生成\n\n')
                            for view, label in (('formula', '分子式序列'), ('smiles', 'SMILES 序列')):
                                write(f'#### {label}\n\n')
                                for step, rid in enumerate(sequence, 1):
                                    write(f'{step}. {_term_text(reactions[rid], view, slinks)} '
                                          f'（[规范记录]({rlinks[rid]})）\n\n')
                                if not sequence:
                                    write('无非空净物种反应式；见初始分子或净物种不变的实例证据。\n\n')
                            if index:
                                write('</details>\n\n')
                        write('### 全部成员与来源证据\n\n'
                              '每个成员在 SQLite 中保留自身完整供体/受体制备 DAG；序列分组不合并来源变体。'
                              '`members.id` 指定成员掩码位；'
                              '`generation_nets`, `postgeneration_nets`, `witness_nets`, `case_json` '
                              '及 `netinstances.parents` 保留全部分支、晚期变化和失败接触。'
                              '`milestones.net_witness_intervals` 给出各 NET 在完整原始见证中的零基位置范围；'
                              '`interleaving_gaps` 是闭区间，指向 `witness_nets` 中的交错证据，非执行顺序。'
                              '初始分子通过 `sources`、`roots.membermask`、`components.producer` '
                              '及 NET 边界连接到实际成员，不拼成虚构起始反应式。\n\n')
                        for run, cid, bit in group['members']:
                            write(f'- [{run}/C{cid}](../evidence/{run}.sqlite), members.id={bit}\n')
                        write('\n')
            n = sum(s['product_members'].get(product, 0) for s in selected)
            required = sorted(r for (p, r), c in products.items() if p == product and r and c['net'])
            pages = list(_chunks(required)) or [(1, [])]
            for view in ('formula', 'smiles'):
                main = f'{view}/{material}_{product}.md'
                extras = [f'{view}/{material}_{product}-reactions-{i:06d}.md' for i, _ in pages[1:]]
                for (page, ids), relative in zip(pages, [main] + extras):
                    with out.open(relative) as write:
                        label = '分子式' if view == 'formula' else 'SMILES'
                        write(f'# {material} / {product}：{label}反应式\n\n{LIMITS}\n\n')
                        write(f'最终成员数：{n if selected else "未运行"}；精确序列组数：{len(group_ids)}。\n\n')
                        if page == 1:
                            write('## 初始完整分子库存\n\n'
                                  '按物种列出本产品闭包中的全部初始分子；不是起始反应式。'
                                  '实际来源角色/单元见 `sources`，实例及成员连接见 `roots.membermask` '
                                  '和 `netinstances.before_ids`（下方运行证据）。\n\n')
                            for sid, count in sorted(roots.get(product, {}).items()):
                                s = species[sid]
                                write(f'- `{s["formula"]}` · `{s["graph"]}` [{sid}]({slinks[sid]})，{count} 个初始实例。\n')
                            if not roots.get(product):
                                write('本次无已索引初始分子。\n')
                            write('\n')
                        write('## 观测反应式：全部前驱闭包\n\n')
                        for rid in ids:
                            write(f'### {rid}\n\n{_term_text(reactions[rid], view, slinks)}\n\n'
                                  f'整合 NET 频次：**{products[product, rid]["net"]}**。'
                                  f'[规范记录]({rlinks[rid]})。\n\n')
                            flags = {k: v for k, v in products[product, rid].items() if k not in ('raw', 'net')}
                            if flags:
                                write('观测边界标签（NET 次数）：' + packed(flags) + '。\n\n')
                        if not required:
                            write('本次库存无非空整合反应式；不表示机理数为零。\n\n')
                        if page == 1:
                            write('## 全部路径与证据\n\n')
                            for path in path_pages:
                                write(f'- [完整序列：{Path(path).name}](../{path})\n')
                            for extra in extras:
                                write(f'- [后续反应式：{Path(extra).name}]({Path(extra).name})\n')
                            null = products[product, None]['net']
                            write(f'\n净物种不变的 NET 另存次数：{null}。'
                                  '`netinstances.flags` 区分 OPEN_CENSORED（未闭合）、'
                                  'COUPLED_TRANSFER（耦合转移）与 MULTISITE_OBSERVED（仅多中心），'
                                  '包括净物种不变的实例；内部原始时点见 `members.milestones`，不虚构边界中间体。\n\n')
                            null_flags = {k: v for k, v in products[product, None].items() if k not in ('raw', 'net')}
                            if null_flags:
                                write('净物种不变的边界标签：' + packed(null_flags) + '。\n\n')
                            for s in selected:
                                write(f'- [完整实例证据：{s["run"]}](../evidence/{s["run"]}.sqlite)\n')
            inventory.append((material, product, n if selected else '未运行', len(required), len(group_ids)))
    with out.open('README.md') as write:
        write('# 观测反应报告\n\n'
              '24 份主文档共用规范反应记录；全部成员均保留，不选代表。'
              '下表统计最终成员、不同非空 NET 反应式和精确序列组，均不是机理数；未运行不等于零观测。\n\n'
              '| 材料 | 产品 | 成员数 | 不同反应式数 | 路径组数 | 分子式 | SMILES |\n'
              '| --- | --- | ---: | ---: | ---: | --- | --- |\n')
        for material, product, n, r, p in inventory:
            stem = f'{material}_{product}.md'
            write(f'| {material} | {product} | {n} | {r} | {p} | '
                  f'[分子式](formula/{stem}) | [SMILES](smiles/{stem}) |\n')
        write('\n## 计数与证据边界\n\n' + LIMITS + '\n\n'
              '同一反应式不论由初始分子直接发生或由非初始中间体发生，都按实际观测累计；'
              '来源不同不拆分反应式，也不丢弃各自实例。产品频次只计该产品完整闭包，'
              '材料目录统计所选运行的全部源事件/NET（包括闭包外事件），两者范围不同；'
              '不同产品闭包可能重叠，不可将其频次相加当作材料总数。\n\n'
              '每个运行一份 SQLite：`members.id=i` 对应掩码第 i 位，'
              '`case_json` 保留完整时间见证、晚期变化和失败 N–N 接触；'
              '真实父依赖见 `netinstances.parents`，不得自由组合目录反应式。'
              '材料 JSONL 按反应 ID 排序，逐项提供完整分子式/SMILES、系数及 raw/NET 全运行次数；'
              '产品频次、空净反应及路径成员映射以 SQLite 为准。\n\n')
        write('## 完整材料目录\n\n')
        for path in sorted(out.files):
            if path.startswith('catalog/'):
                write(f'- [{Path(path).name}]({path})\n')
    return out.files


def run_report(*, output_root, staging_output_root, workers=1, runs=None):
    require(type(workers) is int and workers > 0, 'workers must be a positive integer')
    root = Path(output_root).resolve()
    started = time.monotonic()
    inputs = eq._inputs(root, None, runs)
    files = {root / 'chemical' / name for name in ('validation.json', 'hydrogen_flow.audit.json', 'hydrogen_flow.validation.json')}
    for item in inputs:
        md = item['metadata']
        record = json.loads(md['record'])
        files.update((item['path'], Path(md['source']), Path(md['hflow']), Path(record['path'])))
    stage = eq.protect_destination(staging_output_root, files, (root / 'chemical', root / 'runtime/chemical'))
    before = eq.snapshot(files)
    (stage / 'evidence').mkdir(parents=True)
    jobs = [(item, stage / 'evidence' / (item['run'] + '.sqlite')) for item in inputs]
    if workers == 1:
        summaries = [_worker(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(_worker, *job) for job in jobs]
            summaries = [future.result() for future in futures]
    for item in inputs:
        require(validated_hflow(root, item['run'], item['binding']) == item['binding'], 'H binding changed')
        require(digest(item['path']) == item['approved']['output_sha256'], 'generation changed after read')
    require(eq.snapshot(files) == before, 'consumed inputs changed')
    outputs = render(stage, summaries)
    for _, path in jobs:
        outputs[str(path.relative_to(stage))] = dict(bytes=path.stat().st_size, sha256=digest(path))
    report = dict(schema=SCHEMA, status='COMPLETE_OBSERVED_REACTION_REPORT', runs=summaries,
        semantic_validation='NOT_PERFORMED',
        selected_runs=[i['run'] for i in inputs], all_approved_runs=runs is None,
        inputs_unchanged=True, input_files_sha256=before, files=outputs,
        main_documents=[f'{v}/{m}_{p}.md' for v in ('formula', 'smiles') for m in eq.MATERIALS for p in TARGETS],
        limitations=LIMITS, exporter_sha256=digest(__file__), workers=workers,
        total_bytes=sum(v['bytes'] for v in outputs.values()), seconds=time.monotonic() - started)
    with (stage / 'report.json').open('x') as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    return report


def _display_fingerprints(db):
    """Ordered logical hashes of every immutable table and protected member field."""
    result = {}
    tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    for table in tables:
        if table == 'path_groups':
            continue
        columns = 'id,component,product,case_json' if table == 'members' else '*'
        sha, count = hashlib.sha256(), 0
        for row in db.execute(f'SELECT {columns} FROM "{table}" ORDER BY id'):
            sha.update((packed(row) + '\n').encode())
            count += 1
        result[table] = dict(rows=count, sha256=sha.hexdigest(), columns=columns)
    return result


def _refresh_evidence(path):
    """Only derived member columns/path_groups change; no replanning/canonicalization."""
    with sqlite3.connect(path) as db:
        before = _display_fingerprints(db)

        @lru_cache(maxsize=32768)
        def event_owner(e):
            row = db.execute('SELECT net FROM events WHERE id=?', (e,)).fetchone()
            require(row is not None, 'missing stored witness event')
            return row[0] - 1

        @lru_cache(maxsize=32768)
        def net(n):
            row = db.execute('SELECT raw_events,internal,reaction FROM netinstances WHERE id=?', (n,)).fetchone()
            require(row is not None, 'missing stored NET')
            return dict(raw_events=json.loads(row[0]), internal=json.loads(row[1]), reaction=row[2])

        @lru_cache(maxsize=32768)
        def comp(c):
            row = db.execute('SELECT s.formula,c.producer FROM components c JOIN species s '
                             'ON s.id=c.species WHERE c.id=?', (c,)).fetchone()
            require(row is not None, 'missing stored witness component')
            return (c, None, None, None, *row)

        groups = {}
        db.execute('DELETE FROM path_groups')
        for mid, text in db.execute('SELECT id,case_json FROM members ORDER BY id'):
            case = json.loads(text)
            required = eq.required_events(case)
            owner = {e: event_owner(e) for e in required}
            reactions = {n: net(n + 1)['reaction'] for n in set(owner.values())}
            cids = {c for w in case['witness'] for k in ('before', 'after') for c in w[k]}
            cids.add(case['first_generation_component'])
            seq, refs, mapping, milestones = member_path(case, dict(event_group=owner), reactions,
                                                        net, {c: comp(c) for c in cids})
            key = (case['formula'], *seq)
            pid = _id('P', key)
            require(pid not in groups or groups[pid] == key, 'path ID collision')
            if pid not in groups:
                groups[pid] = key
                db.execute('INSERT INTO path_groups VALUES (?,?,?,?)', (pid, case['formula'], *map(packed, seq)))
            db.execute('UPDATE members SET path_group=?,mainsequence=?,postsequence=?,generation_nets=?, '
                       'postgeneration_nets=?,witness_nets=?,milestones=? WHERE id=?',
                       (pid, *map(packed, seq), *map(packed, refs), packed(mapping), packed(milestones), mid))
        after = _display_fingerprints(db)
        require(before == after, 'display refresh changed scientific evidence')
        require(not db.execute('PRAGMA foreign_key_check').fetchall(), 'broken refreshed references')
    return dict(before=before, after=after, unchanged=True), len(groups)


def refresh_display(*, refresh_input, staging_output_root):
    """Refresh a COMPLETE stage into a fresh, self-contained destination.

    All manifest paths/sizes and all evidence hashes are checked before updates.
    Old Markdown is not consumed/copied/hashed; every reading surface is rebuilt.
    Original input snapshots/bindings are retained, not revalidated or certified.
    """
    started = time.monotonic()
    root = Path(refresh_input).resolve()
    report_path = root / 'report.json'
    require(report_path.is_file() and not report_path.is_symlink(), 'refresh requires a COMPLETE report.json')
    original = report_path.read_bytes()
    original_sha = hashlib.sha256(original).hexdigest()
    report = json.loads(original)
    require(report.get('schema') == SCHEMA and report.get('status') == 'COMPLETE_OBSERVED_REACTION_REPORT',
            'refresh requires a COMPLETE compatible report')
    runs = [s['run'] for s in report['runs']]
    require(runs == report['selected_runs'] and len(runs) == len(set(runs)), 'refresh run inventory mismatch')
    for run in runs:
        eq.identifier(run, 'NET', 1)  # Reuse the public run-ID safety check.
    banks = {f'evidence/{run}.sqlite' for run in runs}
    require(banks == {p for p in report['files'] if p.startswith('evidence/')}, 'refresh evidence inventory mismatch')
    for relative, info in report['files'].items():
        p = Path(relative)
        require(not p.is_absolute() and '..' not in p.parts and str(p) == relative and
                (relative == 'README.md' or p.parts[0] in ('evidence', 'catalog', 'formula', 'smiles', 'paths')),
                'unsafe refresh manifest path')
        path = root / p
        require(path.resolve() == path and path.is_file() and path.stat().st_size == info['bytes'],
                f'missing/changed refresh manifest file: {relative}')
    stage = eq.protect_destination(staging_output_root, report['input_files_sha256'], (root,))
    exporter_sha = digest(__file__)
    (stage / 'evidence').mkdir(parents=True)
    verified = {'report.json': original_sha}
    # Validate ALL copied banks before modifying ANY: never hardlink mutable DBs.
    for relative in sorted(banks):
        source = root / relative
        require(not any(Path(str(source) + suffix).exists() for suffix in ('-wal', '-shm', '-journal')),
                'refresh requires closed standalone evidence SQLite')
        shutil.copyfile(source, stage / relative)
        sha = digest(stage / relative)
        require(sha == report['files'][relative]['sha256'], f'changed scientific evidence hash: {relative}')
        verified[relative] = sha
    checks = {}
    for summary in report['runs']:
        relative = f'evidence/{summary["run"]}.sqlite'
        with read_db(stage / relative) as db:
            md = {k: json.loads(v) for k, v in db.execute('SELECT * FROM metadata')}
            require((md['schema'], md['run'], md['material']) == (SCHEMA, summary['run'], summary['material']),
                    'refresh evidence metadata mismatch')
        checks[relative], groups = _refresh_evidence(stage / relative)
        summary['tables']['path_groups'] = groups
    outputs = render(stage, report['runs'])
    for relative in sorted(banks):
        path = stage / relative
        outputs[relative] = dict(bytes=path.stat().st_size, sha256=digest(path))
    require(digest(report_path) == original_sha, 'source report changed during refresh')
    require(digest(__file__) == exporter_sha, 'exporter changed during refresh')
    refresh = dict(kind='display_only', source_stage=str(root), source_report_sha256=original_sha,
        original_report_sha256=report.get('refresh', {}).get('original_report_sha256', original_sha),
        source_exporter_sha256=report['exporter_sha256'], exporter_sha256=exporter_sha,
        exporter_file_hash_changed=report['exporter_sha256'] != exporter_sha,
        exporter_changed=report['exporter_sha256'] != exporter_sha,  # Compatibility alias: file hashes only.
        source_worker_code_sha256=None,
        source_exporter_hash_scope='Original end-of-run on-disk hash, not proof of imported worker code; '
                                   'old workers may have run pre-edit code even when file hashes match.',
        display_revision='first-raw-witness-appearance-v1',
        verified_input_files_sha256=verified, immutable_table_checks=checks,
        old_document_checks='manifest paths and sizes only; old document content not consumed',
        omitted_source_output_paths=sorted(set(report['files']) - set(outputs)),
        initial_input_snapshot_rechecked=False,
        correction='Per-phase first raw witness appearance, not NET execution order; '
                   'crossing intervals do not define a linear chemical/elementary sequence. '
                   'Immutable metadata retains original export limitations; this report supersedes that display wording.',
        validation_scope='Completion and evidence hashes plus immutable-table equality only; '
                         'no independent scientific semantic validation or PASS claim.')
    report.update(files=outputs, limitations=LIMITS, exporter_sha256=exporter_sha, refresh=refresh,
        semantic_validation='NOT_PERFORMED', total_bytes=sum(v['bytes'] for v in outputs.values()),
        seconds=time.monotonic() - started)
    with (stage / 'report.json').open('x') as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--output-root')
    source.add_argument('--refresh-input')
    parser.add_argument('--staging-output-root', required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--run', action='append', dest='runs')
    args = vars(parser.parse_args())
    refresh_input = args.pop('refresh_input')
    if refresh_input is not None:
        require(args['workers'] == 1 and args['runs'] is None, 'refresh uses all staged runs, without workers/run filtering')
        result = refresh_display(refresh_input=refresh_input, staging_output_root=args['staging_output_root'])
    else:
        result = run_report(**args)
    print(json.dumps({k: result[k] for k in ('status', 'selected_runs', 'total_bytes', 'seconds')}, indent=2))


if __name__ == '__main__':
    main()