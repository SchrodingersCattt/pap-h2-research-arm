"""Exhaustive whole-occurrence equations from validated generation/source/H banks.

No coarse chemistry, READY filter, formula cancellation, electronic inference,
representative selection, or depth limit. Endpoint contraction + quotient SCCs
gives dependency-convex NETs. Reverse quotient propagation is the fixed point
of importing same-H endpoints AND every co-reactant preparation. Integer masks
retain exact final-member membership without expanding an ancestor tree per case.

The 24 reading surfaces contain each required generation NET and every member's
mapping. Shared, HTML-anchored appendices contain ALL preparation NETs, roots,
original event witnesses and same-H evidence. A NET is a macro, not an elementary
step; even very large NETs never delete protected/mainline event witnesses.
"""
import argparse
import hashlib
import json
import multiprocessing
import re
import shutil
import time
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path

from .core import TARGETS, component, digest, equation, formula_inventory, neighbors, read_db, require
from .hydrogen_flow import _physical_hashes, validated_hflow
from .net import convex_groups, net_block
from .terminal import check_seals, final_inventory, packed

SCHEMA = 'whole-occurrence-equations-v2'
MATERIALS = ('DAP-2', 'PAP-2', 'PAP-H2')
PAGE_SIZE = 1000
LIMITS = ('仅报告观测到的完整分子连接图；不推断 IUPAC 命名、校正价态、电荷、自旋或质子/自由基性质。'
          'NET 是依赖凸闭合的复合宏步骤，不是基元反应；拓扑排序不意味着独立分支组成单一顺序路径。'
          '失败的 N–N 接触、交换及键振荡等全部原始事件均保留为证据。'
          '历史主线/制备分支编号仅为成员标签，成员数、分支数和 NET 数均不是机理数。'
          '未观测到受体的 H 边界明确标为 CENSORED，不虚构受体。')


def identifier(run, kind, number):
    require(re.fullmatch(r'[A-Za-z0-9_-]+', run) is not None, 'unsafe run ID')
    return f'{run}-{kind}{number}'


def protect_destination(stage, files, directories=()):
    """Refuse existing destinations, aliases, and either direction of overlap."""
    stage = Path(stage).resolve()
    require(not stage.exists(), 'staging output already exists; choose a fresh path')
    for item in files:
        source = Path(item).resolve()
        require(stage != source and stage not in source.parents and source not in stage.parents,
                f'output overlaps input: {source}')
    for item in directories:
        source = Path(item).resolve()
        require(stage != source and stage not in source.parents and source not in stage.parents,
                f'output overlaps protected directory: {source}')
    return stage


def snapshot(paths):
    result = {}
    for path in sorted(set(map(str, paths))):
        result.update(_physical_hashes(path))
    return result


def _ancestors(events, cases):
    masks = dict.fromkeys(events, 0)
    for bit, case in enumerate(cases):
        eid = case['source_dag_root']
        require(not eid or eid in events, 'missing final dependency')
        if eid:
            masks[eid] |= 1 << bit
    for eid in reversed(events):
        for parent in json.loads(events[eid][4]):
            require(parent in events and parent < eid, 'missing/non-topological dependency')
            masks[parent] |= masks[eid]
    return masks


def required_events(case):
    """Keep every witness, not just projected retained transitions or successful NN."""
    result = {t['event'] for t in case['transitions']}
    result.update(w['event'] for w in case['witness'])
    for key in ('first_generation_event', 'first_nn_event', 'productive_nn_event', 'final_birth'):
        if case.get(key):
            result.add(case[key])
    for attempt in case.get('failed_nn_attempts', []):
        result.update(attempt['witness_events'])
        result.update((attempt['formation_event'], attempt['break_event']))
    return result - {0}


def generation_events(case):
    result = {t['event'] for t in case['transitions']}
    result.update(case.get(k) for k in ('first_generation_event', 'productive_nn_event'))
    return result - {None, 0}


def plan_equations(events, components, cases, hrows, frames):
    """Pure planning API; hrows is a sequential (component, evidence JSON) iterable.

    Checks full final membership and actual same-atom endpoints. UNRESOLVED/missing
    records fail closed; only genuinely unconsumed isolated H is CENSORED. No old
    status or simple-pair readiness participates in contraction.
    """
    require(list(events) == sorted(events), 'events must be in topological ID order')
    finals, consumers, _ = final_inventory(components, events, frames)
    require([c['component'] for c in cases] == finals, 'final member coverage/ordering mismatch')
    comp = lru_cache(maxsize=32768)(lambda cid: component(components[cid]))
    for case in cases:
        target = comp(case['component'])
        require(target['formula'] == case['formula'] and
                target['producer'] == case['source_dag_root'] == case['final_birth'],
                'wrong member target/birth')
    ancestry = _ancestors(events, cases)
    for bit, case in enumerate(cases):
        require(all(ancestry.get(e, 0) & (1 << bit) for e in required_events(case)),
                'witness/milestone outside final ancestry')
    pairs, seen_h, censored, classes = [], set(), {}, Counter()
    for cid, text in hrows:
        require(cid not in seen_h, 'duplicate H row')
        seen_h.add(cid)
        evidence = json.loads(text)
        require(cid in components, 'H row outside source')
        h = comp(cid)
        require(h['producer'] != 0, 'initial isolated H has no proved donor')
        atom, p, q = evidence.get('atom'), evidence.get('provider'), evidence.get('consumer')
        require(evidence['component'] == cid and h['formula'] == 'H' and
                h['atoms'] == (atom,) and not h['bonds'], 'wrong SAME-H identity')
        require(p == h['producer'] and p in events and consumers.get(cid) == q,
                'wrong SAME-H provider/consumer')
        before, after = (json.loads(events[p][i]) for i in (2, 3))
        donor = comp(evidence['donor'])
        require(cid in after and donor['id'] in before and atom in donor['atoms'] and
                sorted(neighbors(donor, atom)) == evidence['donor_neighbors'] and
                evidence['donor_neighbors'], 'wrong SAME-H donor bonds')
        bonds = lambda c: sorted([min(a, b), max(a, b), o] for a, b, o in c['bonds'] if atom in (a, b))
        require(bonds(donor) == evidence['donor_bonds'], 'wrong donor bond evidence')
        if q is None:
            require(evidence['classification'] == 'CENSORED' and not evidence.get('product') and
                    not evidence.get('compound_flow_proved'), 'missing endpoint is not proved censored')
            censored[cid] = p
        else:
            require(q in events and events[p][1] < events[q][1], 'missing/invalid H recipient event')
            before, after = (json.loads(events[q][i]) for i in (2, 3))
            product = comp(evidence['product'])
            require(cid in before and product['id'] in after and atom in product['atoms'] and
                    sorted(neighbors(product, atom)) == evidence['acceptor_neighbors'] and
                    evidence['acceptor_neighbors'], 'wrong SAME-H product bonds')
            actual_acceptors = sorted(c for c in before if
                set(comp(c)['atoms']).intersection(evidence['acceptor_neighbors']))
            require(actual_acceptors == evidence['acceptors'] and
                    bonds(product) == evidence['product_bonds'] and evidence['compound_flow_proved'],
                    'wrong SAME-H acceptor evidence')
            require(evidence['classification'] in
                    ('EXACT_RETURN', 'SIMPLE_TRANSFER', 'COUPLED_TRANSFER', 'MULTICENTER'),
                    'unresolved H endpoints')
            pairs.append((p, q))
        classes[evidence['classification']] += 1
    require(seen_h == {c for c, row in components.items() if row[4] == 'H'}, 'missing H evidence')
    del seen_h, consumers
    groups = convex_groups(events, pairs)
    del pairs
    event_group = {e: index for index, group in enumerate(groups) for e in group}
    masks = [0] * len(groups)
    for e, mask in ancestry.items():
        masks[event_group[e]] |= mask
    product_bits = {f: sum(1 << i for i, c in enumerate(cases) if c['formula'] == f) for f in TARGETS}
    ancestry_counts = {f: sum(bool(mask & bits) for mask in ancestry.values())
                       for f, bits in product_bits.items()}
    del ancestry
    # Each merged group imports every member event; backward quotient traversal
    # imports every parent's entire group, including external recipient preparation.
    for index in reversed(range(len(groups))):
        mask = masks[index]
        if mask:
            for e in groups[index]:
                for p in json.loads(events[e][4]):
                    other = event_group[p]
                    require(other <= index, 'non-topological convex quotient')
                    masks[other] |= mask
    product_masks = [sum(1 << i for i, f in enumerate(TARGETS) if mask & product_bits[f]) for mask in masks]
    for e, row in events.items():
        for p in json.loads(row[4]):
            require(masks[event_group[e]] & ~masks[event_group[p]] == 0, 'incomplete preparation fixed point')
    for bit, case in enumerate(cases):
        require(all(masks[event_group[e]] & (1 << bit) for e in required_events(case)), 'lost member witness')
    comp.cache_clear()
    return dict(groups=groups, event_group=event_group, masks=masks, product_masks=product_masks,
                product_bits=product_bits, censored=censored, h_classes=dict(classes),
                ancestry_events_by_product=ancestry_counts)


def boundary(ids, events, components, comp=None):
    """One exact object feeds both views; balance full occurrences, never motifs."""
    comp = comp or (lambda cid: component(components[cid]))
    result = net_block(ids, events, None)
    sides = [[comp(cid) for cid in result[k]] for k in ('before', 'after')]
    atoms = [Counter(a for c in side for a in c['atoms']) for side in sides]
    elements = [sum((formula_inventory(c['formula']) for c in side), Counter()) for side in sides]
    require(atoms[0] == atoms[1] and all(n == 1 for n in atoms[0].values()), 'boundary atom imbalance/overlap')
    require(elements[0] == elements[1], 'boundary element imbalance')
    result.update(formula_equation=equation(*sides),
                  reaction_smiles='>>'.join('.'.join(c['graph'] for c in side) for side in sides),
                  isolated_H=sorted(c['id'] for side in sides for c in side if c['formula'] == 'H'))
    return result


class Output:
    """Same streaming renderer in real and diagnostic mode; hash/count actual UTF-8."""
    def __init__(self, root, diagnostic):
        self.root, self.diagnostic, self.files = Path(root), diagnostic, {}

    @contextmanager
    def open(self, relative):
        path = self.root / relative
        require(str(relative) not in self.files and not path.exists(), 'output overwrite refused')
        stream = None
        if not self.diagnostic:
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = path.open('xb', buffering=8 * 1024 * 1024)
        sha, size = hashlib.sha256(), 0
        def write(text):
            nonlocal size
            data = text.encode('utf-8')
            sha.update(data)
            size += len(data)
            if stream:
                stream.write(data)
        try:
            yield write
        finally:
            if stream:
                stream.close()
        self.files[str(relative)] = dict(bytes=size, sha256=sha.hexdigest())


def _equation_text(obj, view):
    return '`' + obj['formula_equation' if view == 'formula' else 'reaction_smiles'] + '`\n\n'


def _occurrences(obj):
    return '完整分子实例：' + ' → '.join(', '.join(f'C{c}' for c in obj[k])
                                  for k in ('before', 'after')) + '。\n\n'


class Pages:
    """Sorted-ID pagination shared by every link and writer; bounded open files."""
    def __init__(self, output, run, ids):
        self.output, self.run = output, run
        self.ids = {kind: sorted(values) for kind, values in ids.items()}

    def link(self, view, kind, number, main=False):
        values = self.ids[kind]
        index = bisect_left(values, number)
        require(index < len(values) and values[index] == number, 'link outside selected evidence')
        prefix = f'../shared/{self.run}/{view}/' if main else ''
        return f'{prefix}{kind}-{index // PAGE_SIZE + 1:06d}.md#{identifier(self.run, kind, number)}'

    def entries(self, kind):
        values = self.ids[kind]
        titles = dict(net='完整制备 NET', event='原始事件子步骤', h='同一 H 的真实供受体',
                      root='初始完整分子', member='最终成员证据')
        for start in range(0, len(values), PAGE_SIZE):
            page = start // PAGE_SIZE + 1
            with ExitStack() as stack:
                writers = {v: stack.enter_context(self.output.open(
                    f'shared/{self.run}/{v}/{kind}-{page:06d}.md')) for v in ('formula', 'smiles')}
                for write in writers.values():
                    write(f'# {self.run} · {titles[kind]} · 第 {page} 页\n\n')
                    navigation = []
                    if start:
                        navigation.append(f'[上一页]({kind}-{page - 1:06d}.md)')
                    if start + PAGE_SIZE < len(values):
                        navigation.append(f'[下一页]({kind}-{page + 1:06d}.md)')
                    write(' · '.join(navigation) + '\n\n' if navigation else '')
                for number in values[start:start + PAGE_SIZE]:
                    for write in writers.values():
                        write(f'<a id="{identifier(self.run, kind, number)}"></a>\n')
                    yield number, writers


def _header(view, material, formula):
    label = '分子式' if view == 'formula' else '完整连接图 SMILES'
    return (f'# {material} · {formula} · {label}方程\n\n{LIMITS}\n\n'
            '范围：所选轨迹最终帧存活的全部目标成员，不选代表实例。每个成员先列出全部生成事件所属的'
            '完整 NET 方程（按依赖拓扑排序、成员内去重），每步链接至完整制备及原始证据。\n\n')


def render_run(output, run, material, events, components, cases, plan, hrows, sources, documents):
    """Stream paired views together. Main docs contain equations, not DB pointers."""
    groups, owner, masks = (plan[k] for k in ('groups', 'event_group', 'masks'))
    comp = lru_cache(maxsize=32768)(lambda cid: component(components[cid]))
    selected = [i for i, mask in enumerate(masks) if mask]
    event_ids = [e for e in events if masks[owner[e]]]
    touched = {c for e in event_ids for k in (2, 3) for c in json.loads(events[e][k])}
    roots = {c for c in touched if not components[c][5]}
    roots.update(c['component'] for c in cases if not c['source_dag_root'])
    touched.update(roots)
    for c in cases:
        require({o['initial_component'] for o in c['final_origins']} <= roots, 'missing initial origin')
        require({o['atom'] for o in c['final_origins']} == set(comp(c['component'])['atoms']),
            'incomplete final atomic origins')
        for origin in c['final_origins']:
            require(tuple(sources[origin['atom']]) ==
                (origin['initial_component'], origin['role'], origin['unit']), 'wrong initial origin identity')
    pages = Pages(output, run, dict(net=[groups[i][0] for i in selected], event=event_ids,
        root=roots, h=[c for c in touched if components[c][4] == 'H'], member=[c['component'] for c in cases]))
    def links(view, kind, numbers, main=False):
        return ', '.join(f'[{identifier(run, kind, n)}]({pages.link(view, kind, n, main)})' for n in numbers)
    @lru_cache(maxsize=4096)
    def net(i):
        obj = boundary(groups[i], events, components, comp)
        require(all(h in plan['censored'] for h in obj['isolated_H']), 'known H left open in NET')
        parents = sorted({owner[p] for e in groups[i] for p in json.loads(events[e][4])} - {i})
        obj.update(id=identifier(run, 'net', groups[i][0]), run=run, member_mask=hex(masks[i]),
                   product_mask=plan['product_masks'][i], prerequisites=[groups[p][0] for p in parents],
                   initial_components=[c for c in obj['before'] if c in roots],
                   state='OPEN_CENSORED' if obj['isolated_H'] else 'CLOSED_COMPOUND_NET')
        return obj
    counters = Counter()
    largest = []
    with ExitStack() as stack:
        blocks_out = stack.enter_context(output.open(f'shared/{run}/boundaries.jsonl'))
        member_out = stack.enter_context(output.open(f'shared/{run}/members.jsonl'))
        event_out = stack.enter_context(output.open(f'shared/{run}/events.jsonl'))
        h_out = stack.enter_context(output.open(f'shared/{run}/hydrogen.jsonl'))
        member_pages = pages.entries('member')
        offset = 0
        for bit, case in enumerate(cases):
            formula, cid = case['formula'], case['component']
            mapped = {str(e): identifier(run, 'net', groups[owner[e]][0]) for e in sorted(required_events(case))}
            record = packed(dict(run=run, bit=bit, case=case, event_to_net=mapped)) + '\n'
            member_out(record)
            member_id, writers = next(member_pages)
            require(member_id == cid, 'member page ordering mismatch')
            enclosing = sorted({owner[e] for e in generation_events(case)})
            for view, write in writers.items():
                write(f'### 最终成员 C{cid} · {formula}\n\n'
                      f'主线 `{case["mainline"]}`；制备分支 `{case["preparation_route"]}`。\n\n'
                      f'[完整成员证据：JSONL 第 {bit + 1} 行，UTF-8 字节 {offset}–{offset + len(record.encode("utf-8")) - 1}]'
                      '(../members.jsonl)。所有历史见证、失败接触和事件至 NET 映射完整保留。\n\n'
                      '生成步骤及完整制备：' + (links(view, 'net', [groups[i][0] for i in enclosing]) or '初始库存') + '。\n\n')
            offset += len(record.encode('utf-8'))
            for view in ('formula', 'smiles'):
                write = documents[view, material, formula]
                write(f'### 最终成员 {identifier(run, "member", cid)}\n\n')
                for i in enclosing:
                    obj = net(i)
                    write(_equation_text(obj, view))
                    write(f'{obj["state"]} · [完整制备、原始子步骤与同 H 证据]'
                          f'({pages.link(view, "net", groups[i][0], True)})。\n\n')
                    write(_occurrences(obj))
                if not enclosing:
                    require(not case['source_dag_root'], 'noninitial member without generation equation')
                    value = comp(cid)['formula' if view == 'formula' else 'graph']
                    write(f'`{value}`（初始库存，无生成事件，不虚构反应）。\n\n')
                write(f'主线 `{case["mainline"]}`；制备分支 `{case["preparation_route"]}`；'
                      f'[本成员完整证据 / JSONL 定位]({pages.link(view, "member", cid, True)})。\n\n'
                      f'首次独立产物 C{case["first_generation_component"]} / E{case["first_generation_event"]}；'
                      f'最终端点 C{cid} / E{case["final_birth"]}。\n\n')
                write('最终全部原子来源：' + '; '.join(
                    f'{o["element"]}@{o["atom"]} ← [{o["role"]}/{o["unit"]} C{o["initial_component"]}]'
                    f'({pages.link(view, "root", o["initial_component"], True)})' for o in case['final_origins']) + '。\n\n')
                if formula == 'N2':
                    write(f'首次 N–N 接触 E{case.get("first_nn_event")}；生产性连接 E{case.get("productive_nn_event")}；'
                          '失败接触不计为生产性连接，完整见证保留于本成员证据。\n\n')
        # Exhaust the generator so the last page is closed and hashed, including an empty inventory.
        require(next(member_pages, None) is None, 'extra member page')
        for cid, writers in pages.entries('root'):
            c = comp(cid)
            roles = sorted({tuple(sources[a][1:]) for a in c['atoms']})
            for view, write in writers.items():
                write(f'### 初始分子 C{cid}\n\n`{c["formula" if view == "formula" else "graph"]}`\n\n'
                      f'来源角色/单元 `{packed(roles)}`；全部原子 `{packed(c["atoms"])}`。\n\n')
        for first, writers in pages.entries('net'):
            i = owner[first]
            ids = groups[i]
            obj = net(i)
            blocks_out(packed(dict(obj, prerequisites=[identifier(run, 'net', p) for p in obj['prerequisites']])) + '\n')
            counters[obj['state']] += 1
            counters['events'] += len(ids)
            largest.append((len(ids), obj['id'], masks[i].bit_count()))
            for view, write in writers.items():
                write(f'### {obj["id"]} · {obj["state"]}\n\n')
                write(_equation_text(obj, view))
                write(_occurrences(obj))
                write('全部前置制备：' + (links(view, 'net', obj['prerequisites']) or '初始库存') + '。\n\n'
                      '初始输入：' + (links(view, 'root', obj['initial_components']) or '由前置制备提供') + '。\n\n'
                      '全部原始子步骤：' + links(view, 'event', ids) + '。\n\n')
        for e, writers in pages.entries('event'):
            row = events[e]
            i = owner[e]
            obj = boundary([e], events, components, comp)
            event_out(packed(dict(obj, id=identifier(run, 'event', e), source_row=row)) + '\n')
            for view, write in writers.items():
                write(f'### E{e} · 帧 {row[1]} · 原始观测子步骤\n\n')
                write(_equation_text(obj, view))
                write(_occurrences(obj))
                write('所属 NET：' + links(view, 'net', [groups[i][0]]) + '。此处孤立 H 为原始观测，'
                      '不将该子步骤宣称为独立基元反应。\n\n'
                      '同一 H 证据：' + (links(view, 'h', obj['isolated_H']) or '无孤立 H') + '。\n\n')
        h_pages = pages.entries('h')
        for cid, text in hrows:
            if cid not in touched:
                continue
            evidence = json.loads(text)
            p, q = evidence['provider'], evidence.get('consumer')
            require(masks[owner[p]] and (q is None or owner[p] == owner[q]), 'H not enclosed')
            counters['H_evidence'] += 1
            h_out(packed(evidence) + '\n')
            h_id, writers = next(h_pages)
            require(h_id == cid, 'H page ordering mismatch')
            for view, write in writers.items():
                write(f'### C{cid}：同一 H@{evidence["atom"]} · {evidence["classification"]}\n\n')
                donor = comp(evidence['donor'])
                value = donor['formula'] if view == 'formula' else donor['graph']
                write(f'真实供体 C{donor["id"]}：`{value}`；供给事件 ' + links(view, 'event', [p]) + '。\n\n')
                if q is not None:
                    write('真实受体：' + '; '.join(f'C{a} `{comp(a)["formula" if view == "formula" else "graph"]}`'
                          for a in evidence['acceptors']) + '。\n\n')
                    product = comp(evidence['product'])
                    value = product['formula'] if view == 'formula' else product['graph']
                    write(f'同 H 真实产物 C{product["id"]}：`{value}`；接收事件 ' + links(view, 'event', [q]) + '。\n\n')
                else:
                    write('**OPEN_CENSORED：观测范围内无接收事件；不虚构受体。**\n\n')
                write('全部端点原子、邻居、键及残余片段证据：`' + packed(evidence) + '`\n\n')
        require(next(h_pages, None) is None, 'missing rendered H evidence')
        with output.open(f'shared/{run}/components.jsonl') as write:
            for cid in sorted(touched):
                write(packed(dict(run=run, **comp(cid))) + '\n')
    comp.cache_clear()
    net.cache_clear()
    return dict(run=run, material=material, final_members=len(cases), roots=len(roots),
                counts=dict(Counter(c['formula'] for c in cases)), **dict(counters),
                selected_blocks=len(selected), global_blocks=len(groups), source_events=len(events),
                largest_blocks=[dict(events=n, id=name, members=m) for n, name, m in sorted(largest, reverse=True)[:10]],
                ancestry_events_by_product=plan['ancestry_events_by_product'],
                closure_events_by_product={f: sum(len(groups[i]) for i in selected if masks[i] & bits)
                                           for f, bits in plan['product_bits'].items()},
                readable_elementary_paths=False, all_original_witnesses_retained=True)


def _inputs(root, input_manifest, run_ids):
    """Resolve authoritative approved banks; a manifest may select runs, not rewrite seals."""
    from .cli import manifest
    from .chemical import SCHEMA as GENERATION_SCHEMA
    validation_path = root / 'chemical/validation.json'
    validation = json.loads(validation_path.read_text())
    require(validation.get('passed') and validation.get('all_case_mappings_recomputed'),
            'independent generation replay required')
    cfg = manifest(input_manifest) if input_manifest else None
    wanted = {r['id'] for r in cfg['inputs']} if cfg else {r['run'] for r in validation['runs']}
    if run_ids:
        require(set(run_ids) <= wanted, 'unknown selected run')
        wanted = set(run_ids)
    approved = [r for r in validation['runs'] if r['run'] in wanted]
    require(len(approved) == len(wanted) and wanted, 'missing/duplicate approved run')
    result = []
    for record in sorted(approved, key=lambda r: r['run']):
        run = record['run']
        identifier(run, 'run', 0)
        path = root / 'runtime/chemical' / (run + '.generation.sqlite')
        require(digest(path) == record['output_sha256'], 'unvalidated generation bank hash')
        require(not Path(str(path) + '-wal').exists() or Path(str(path) + '-wal').stat().st_size == 0,
                'generation bank has pending WAL')
        with read_db(path) as db:
            metadata = dict(db.execute('select * from metadata'))
        require(metadata['state'] == 'complete' and metadata['schema'] == GENERATION_SCHEMA,
                'unsupported/incomplete generation schema')
        source_record, source_cfg = json.loads(metadata['record']), json.loads(metadata['config'])
        require(source_record['id'] == run and source_record['material'] in MATERIALS, 'run/material mismatch')
        if cfg:
            require(cfg == source_cfg and next(r for r in cfg['inputs'] if r['id'] == run) == source_record,
                    'manifest differs from generation binding')
        binding = validated_hflow(root, run, json.loads(metadata['hflow_binding']))
        require(Path(metadata['hflow']).resolve() == Path(binding['path']).resolve(), 'H path not bound')
        require(all(digest(p) == h for p, h in record['source_files'].items()), 'approved source bytes changed')
        result.append(dict(run=run, path=path, metadata=metadata, binding=binding, approved=record))
    return result


def _inventory(summaries, material, formula):
    selected = [s for s in summaries if s['material'] == material]
    count = sum(s['counts'].get(formula, 0) for s in selected)
    return (f'<!-- inventory -->\n## 最终库存：{count if selected else "NOT_RUN"}\n\n' +
            ('所选轨迹无该最终存活产物，不虚构路径。\n' if selected and not count else
             '本次未选择该材料，不能据此声称库存为零。\n' if not selected else
             '全部最终成员及其制备分支均已映射；这些数量不是机理数。\n'))


def _finish(output, summaries, before, files, started, all_requested, workers=None):
    require(snapshot(files) == before, 'input buffers changed during equation delivery')
    report = dict(schema=SCHEMA, status='DIAGNOSTIC_NOT_DELIVERED' if output.diagnostic else 'COMPLETE_OBSERVATION_EXPORT',
                  limitations=LIMITS, diagnostic_only=output.diagnostic, runs=summaries,
                  final_members=sum(s['final_members'] for s in summaries), workers=workers,
                  all_requested_runs=all_requested, selected_runs=[s['run'] for s in summaries],
                  closed_chemistry_delivery=False, input_files_sha256=before, inputs_unchanged=True,
                  exporter_sha256=digest(__file__), files=dict(sorted(output.files.items())),
                  main_documents=sorted(p for p in output.files if p.startswith(('formula/', 'smiles/'))),
                  shared_preparation_directories={s['run']: f'shared/{s["run"]}/' for s in summaries},
                  evidence_layout=dict(records_per_page=PAGE_SIZE, member_mask='bit i = members.jsonl row i+1',
                                       product_mask=list(TARGETS), shared_preparations_mandatory=True),
                  total_rendered_bytes=sum(f['bytes'] for f in output.files.values()),
                  seconds=time.monotonic() - started)
    path = output.root / ('diagnostic.json' if output.diagnostic else 'report.json')
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + '\n')
    return report


def _parallel(root, stage, inputs, input_manifest, before, files, started, all_requested, workers):
    """Fresh isolated spawn children; publish only after every child and hash passes."""
    reports = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(run_equations, output_root=str(root), input_manifest=input_manifest,
                    staging_output_root=str(stage / '_runs' / item['run']), runs=[item['run']]) for item in inputs]
        try:
            for item, future in zip(inputs, futures):
                report = future.result()
                run = item['run']
                material = json.loads(item['metadata']['record'])['material']
                require(report['status'] == 'COMPLETE_OBSERVATION_EXPORT' and report['inputs_unchanged'] and
                        report['selected_runs'] == [run] and len(report['runs']) == 1 and
                        report['runs'][0]['material'] == material, 'invalid child completion')
                require(report['exporter_sha256'] == digest(__file__) and
                        all(before.get(p) == h for p, h in report['input_files_sha256'].items()), 'child input mismatch')
                child = stage / '_runs' / run
                for relative, info in report['files'].items():
                    path = child / relative
                    require(path.stat().st_size == info['bytes'] and digest(path) == info['sha256'], 'child output hash mismatch')
                reports.append(report)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    summaries = [r['runs'][0] for r in reports]
    output = Output(stage, False)
    for view in ('formula', 'smiles'):
        for material in MATERIALS:
            for formula in TARGETS:
                relative = f'{view}/{material}_{formula}.md'
                with output.open(relative) as write:
                    header = _header(view, material, formula)
                    write(header)
                    for summary in summaries:
                        if summary['material'] != material:
                            continue
                        with (stage / '_runs' / summary['run'] / relative).open(encoding='utf-8') as stream:
                            require(stream.read(len(header)) == header, 'child header mismatch')
                            for line in stream:
                                if line == '<!-- inventory -->\n':
                                    break
                                write(line)
                    write(_inventory(summaries, material, formula))
    (stage / 'shared').mkdir()
    for report in reports:
        run = report['selected_runs'][0]
        (stage / '_runs' / run / 'shared' / run).rename(stage / 'shared' / run)
        output.files.update({p: info for p, info in report['files'].items() if p.startswith(f'shared/{run}/')})
    # Delete only our fresh worker scratch after successful assembly; never touch inputs.
    shutil.rmtree(stage / '_runs')
    return _finish(output, summaries, before, files, started, all_requested, workers)


def run_equations(*, output_root=None, input_manifest=None, staging_output_root=None,
                  runs=None, diagnostic_only=False, workers=None):
    """Batch API. Explicit existing output_root OR input_manifest is mandatory.

    With only input_manifest, its parent is the existing bank root. Default stage
    is <root>/runtime/equation-delivery; an existing stage is never overwritten.
    Diagnostic uses the identical renderer but only writes diagnostic.json, with
    exact predicted byte counts/hashes; it is explicitly NOT a delivery.
    """
    require(output_root or input_manifest, 'explicit output-root or input-manifest required')
    require(workers is None or (type(workers) is int and workers > 0), 'workers must be a positive integer')
    require(workers is None or not diagnostic_only, 'workers is production-only; diagnostic remains serial')
    root = Path(output_root).resolve() if output_root else Path(input_manifest).resolve().parent
    started = time.monotonic()
    inputs = _inputs(root, input_manifest, runs)
    files = {root / 'chemical/validation.json', root / 'chemical/hydrogen_flow.audit.json',
             root / 'chemical/hydrogen_flow.validation.json'}
    if input_manifest:
        files.add(Path(input_manifest).resolve())
    # Preserve existing reports/audits as well as all consumed banks. Never use
    # immutable mode on source DBs: their pre-existing WAL is part of the input.
    files.update(p for p in root.glob('*.json'))
    files.update(p for p in root.glob('*.md'))
    for item in inputs:
        md = item['metadata']
        record = json.loads(md['record'])
        files.update((item['path'], Path(md['source']), Path(md['hflow']), Path(record['path'])))
        files.update(Path(p) for p in item['approved']['source_files'])
    stage = protect_destination(staging_output_root or root / 'runtime/equation-delivery', files,
                                (root / 'chemical', root / 'runtime/chemical'))
    before = snapshot(files)
    stage.mkdir(parents=True)
    if workers is not None:
        return _parallel(root, stage, inputs, input_manifest, before, files, started, not runs, workers)
    output = Output(stage, diagnostic_only)
    summaries = []
    with ExitStack() as stack:
        documents = {}
        for view in ('formula', 'smiles'):
            for material in MATERIALS:
                for formula in TARGETS:
                    write = stack.enter_context(output.open(f'{view}/{material}_{formula}.md'))
                    write(_header(view, material, formula))
                    documents[view, material, formula] = write
        for item in inputs:
            run, md = item['run'], item['metadata']
            record, cfg = json.loads(md['record']), json.loads(md['config'])
            begin = time.monotonic()
            print(f'{run}: verify seals, load source graph once, scan current H endpoints', flush=True)
            require(digest(item['path']) == item['approved']['output_sha256'], 'generation changed before read')
            with read_db(md['source']) as db, read_db(item['path']) as bank, read_db(md['hflow']) as hb:
                for connection in (db, bank, hb):
                    connection.execute('BEGIN')
                require(dict(bank.execute('select * from metadata')) == md, 'generation metadata changed')
                require(check_seals(db, record, cfg) == json.loads(md['source_seals']), 'source seal binding mismatch')
                hcompletion = dict(hb.execute('select * from completion'))
                require(hcompletion.get('state') == 'complete', 'H bank incomplete')
                hsummary = json.loads(hcompletion['summary'])
                require(Path(hsummary['source']).resolve() == Path(md['source']).resolve() and
                        all(hsummary['source_completion_seals'][k] == v
                            for k, v in json.loads(md['source_seals']).items()), 'H/source seals mismatch')
                events = {r[0]: r for r in db.execute('select * from events order by id')}
                components = {r[0]: r for r in db.execute('select * from components order by id')}
                sources = {r[0]: r[1:] for r in db.execute('select * from sources')}
                cases = []
                for cid, mid, variant, text in bank.execute('select * from cases order by component'):
                    case = json.loads(text)
                    require((cid, mid, variant) == (case['component'], case['mainline'], case['preparation_route']),
                            'member row/evidence mismatch')
                    cases.append(case)
                query = 'select component,evidence from hydrogen_flow order by component'
                plan = plan_equations(events, components, cases, hb.execute(query), cfg['frames'])
                print(f'{run}: {len(events):,} events → {len(plan["groups"]):,} global NETs; '
                      f'largest {max(map(len, plan["groups"]), default=0):,}; stream/measure full equations', flush=True)
                for view in ('formula', 'smiles'):
                    for formula in TARGETS:
                        documents[view, record['material'], formula](f'## 轨迹 {run}\n\n')
                summary = render_run(output, run, record['material'], events, components, cases, plan,
                                     hb.execute(query), sources, documents)
                require(check_seals(db, record, cfg) == json.loads(md['source_seals']), 'source seals changed')
                require(dict(hb.execute('select * from completion')) == hcompletion, 'H seals changed')
            require(validated_hflow(root, run, item['binding']) == item['binding'], 'H binding changed')
            require(digest(item['path']) == item['approved']['output_sha256'], 'generation changed after read')
            summary.update(seconds=time.monotonic() - begin, source_seals=json.loads(md['source_seals']),
                           hflow_binding=item['binding'], generation_sha256=digest(item['path']))
            summaries.append(summary)
            print(f'{run}: checked {summary["final_members"]} members, {summary.get("events", 0):,} witnesses', flush=True)
            del components, events, cases, plan, sources
        for view, material, formula in documents:
            documents[view, material, formula](_inventory(summaries, material, formula))
    return _finish(output, summaries, before, files, started, not runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', help='existing traj2report bank root (not destination)')
    parser.add_argument('--input-manifest', help='explicit canonical input manifest; defaults bank root to its parent')
    parser.add_argument('--staging-output-root', help='fresh disjoint destination; default <root>/runtime/equation-delivery')
    parser.add_argument('--run', action='append', dest='runs', help='select whole runs, never sample members')
    parser.add_argument('--workers', type=int, help='production only: positive spawn worker count, isolated per-run staging')
    parser.add_argument('--diagnostic-only', action='store_true', help='validate and measure identical rendering, write only diagnostic.json')
    args = parser.parse_args()
    result = run_equations(**vars(args))
    print(json.dumps({k: result[k] for k in ('status', 'final_members', 'total_rendered_bytes', 'seconds')}, indent=2))


if __name__ == '__main__':
    main()