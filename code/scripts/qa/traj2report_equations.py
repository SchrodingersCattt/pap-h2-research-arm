"""Independent, read-only semantic acceptance of a COMPLETE equation delivery.

No exporter/planner/boundary imports. Source occurrence replay, SAME-H endpoint
contraction, quotient SCCs and backward member-bit propagation are recomputed.
Only the compact validation result is written, exclusively to a new file.

Per worker: one source load, O(C + E + dependencies) graph storage, bounded
component/equation/page caches, and one JSONL/Markdown record at a time. Work is
linear in source incidences and delivered bytes apart from sorting, integer-mask
width, and bounded-cache rereads. No per-member ancestor-tree expansion.
"""
import argparse
import json
import multiprocessing
import sqlite3
import sys
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
from time import monotonic

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts._lib.traj2report.core import TARGETS, component, digest, formula_inventory, read_db, require

MATERIALS = ('DAP-2', 'PAP-2', 'PAP-H2')
VIEWS = ('formula', 'smiles')
TITLES = dict(net='完整制备 NET', event='原始事件子步骤', h='同一 H 的真实供受体',
              root='初始完整分子', member='最终成员证据')


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def equal(actual, expected, where):
    # Do not print enormous equations or whole member evidence on failure.
    require(actual == expected, f'{where}: mismatch')


def jsonl(path):
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            require(line.strip(), f'{path.name}:{number}: blank JSONL record')
            yield json.loads(line)


def relative_file(root, relative):
    p = Path(relative)
    require(not p.is_absolute() and '..' not in p.parts, 'unsafe delivery path')
    resolved = (root / p).resolve()
    require(root in resolved.parents, 'delivery path escapes root')
    return resolved


def links(line):
    """Single-backtick code is opaque; monotone scans, no unbounded regex."""
    for text in line.split('`')[::2]:
        pos = 0
        while True:
            start = text.find('](', pos)
            if start < 0:
                break
            end = text.find(')', start + 2)
            require(end >= 0, 'unterminated Markdown link')
            yield text[start + 2:end]
            pos = end + 1


def anchor(line):
    if not line.startswith('<a id="'):
        return None
    require(line.endswith('"></a>'), 'malformed HTML anchor')
    return line[len('<a id="'):-len('"></a>')]


class Pages:
    """One page's anchor set in each bounded cache entry; never all references."""
    def __init__(self, root, files):
        self.root, self.files = root, files
        self.anchors = lru_cache(maxsize=64)(self._anchors)

    def _anchors(self, relative):
        found = set()
        with relative_file(self.root, relative).open(encoding='utf-8') as stream:
            for line in stream:
                name = anchor(line.rstrip('\n'))
                if name is not None:
                    require(name not in found, f'{relative}: duplicate anchor')
                    found.add(name)
        return found

    def check(self, relative):
        path = relative_file(self.root, relative)
        self.anchors(relative)
        count = 0
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                for link in links(line):
                    dest, _, fragment = link.partition('#')
                    target = (path.parent / dest).resolve() if dest else path
                    require(self.root in target.parents, f'{relative}: link escapes delivery')
                    key = target.relative_to(self.root).as_posix()
                    require(key in self.files, f'{relative}: missing/unlisted link target')
                    if fragment:
                        require(fragment in self.anchors(key), f'{relative}: missing link anchor')
                    count += 1
        return count


class Source:
    def __init__(self, db, frames):
        self.rows = {r[0]: r for r in db.execute('select * from components order by id')}
        self.events = {r[0]: r for r in db.execute('select * from events order by id')}
        self.sources = {r[0]: r[1:] for r in db.execute('select * from sources')}
        self.comp = lru_cache(maxsize=32768)(lambda cid: component(self.rows[cid]))
        self.event = lru_cache(maxsize=32768)(lambda eid: tuple(json.loads(x) for x in self.events[eid][2:5]))
        self.elements = lru_cache(maxsize=4096)(formula_inventory)
        self.consumers = {}
        live = {cid for cid, row in self.rows.items() if not row[5]}
        born = set(live)
        last_frame = 0
        for eid, row in self.events.items():
            before, after, parents = self.event(eid)
            require(last_frame <= row[1] < frames, 'source frame/order')
            require(before and after and len(set(before)) == len(before) and set(before) <= live,
                    'source missing/multiple consumer')
            equal(sorted(parents), sorted({self.rows[c][5] for c in before} - {0}), 'source dependencies')
            require(all(p in self.events and p < eid for p in parents), 'source missing dependency')
            require(len(set(after)) == len(after) and not born.intersection(after), 'source duplicate birth')
            for cid in after:
                equal(self.rows[cid][5:7], (eid, row[1]), 'source producer/frame')
            self.consumers.update((c, eid) for c in before)
            live.difference_update(before)
            live.update(after)
            born.update(after)
            last_frame = row[1]
        equal(born, set(self.rows), 'source unlinked components')
        self.finals = sorted(c for c in live if self.rows[c][4] in TARGETS)

    def balance(self, before, after, where):
        atoms, elements = [], []
        for side in (before, after):
            aa, ee = Counter(), Counter()
            for cid in side:
                c = self.comp(cid)
                aa.update(c['atoms'])
                ee.update(self.elements(c['formula']))
            atoms.append(aa)
            elements.append(ee)
        equal(atoms[0], atoms[1], where + ' atom inventory')
        require(all(n == 1 for n in atoms[0].values()), where + ' atom overlap')
        equal(elements[0], elements[1], where + ' element inventory')

    def boundary(self, ids):
        """Count occurrence IDs, cancel only identical IDs, preserve species counts."""
        consumed, produced = Counter(), Counter()
        for eid in ids:
            before, after, _ = self.event(eid)
            consumed.update(before)
            produced.update(after)
        require(all(n == 1 for n in consumed.values()) and all(n == 1 for n in produced.values()),
                'NET duplicate occurrence incidence')
        common = consumed & produced
        sides = [sorted((side - common).elements()) for side in (consumed, produced)]
        self.balance(*sides, 'boundary')
        formula = []
        for side in sides:
            counts = Counter(self.rows[c][4] for c in side)
            formula.append(' + '.join((str(n) + ' ' if n != 1 else '') + f for f, n in sorted(counts.items())))
        return dict(raw_events=list(ids), before=sides[0], after=sides[1],
                    internal_occurrences=sorted(common), raw_target_birth=None,
                    cancellation='identical component occurrence IDs only; no formula cancellation',
                    formula_equation=' -> '.join(formula),
                    reaction_smiles='>>'.join('.'.join(self.rows[c][1] for c in side) for side in sides),
                    isolated_H=sorted(c for side in sides for c in side if self.rows[c][4] == 'H'))

    def groups(self):
        """Independently derive the minimal SAME-H dependency-convex partition."""
        parent = {e: e for e in self.events}

        def find(e):
            while parent[e] != e:
                parent[e] = parent[parent[e]]
                e = parent[e]
            return e

        def join(a, b):
            a, b = find(a), find(b)
            parent[max(a, b)] = min(a, b)

        for cid, row in self.rows.items():
            if row[4] != 'H':
                continue
            require(row[5] in self.events, 'source H missing donor event')
            if cid in self.consumers:
                join(row[5], self.consumers[cid])
        forward, reverse = defaultdict(set), defaultdict(set)
        for eid in self.events:
            a = find(eid)
            forward[a]
            for p in self.event(eid)[2]:
                b = find(p)
                if a != b:
                    forward[b].add(a)
                    reverse[a].add(b)
        # Iterative DFS finishing order, then transpose reachability (no recursion).
        seen, finished = set(), []
        for start in forward:
            if start in seen:
                continue
            seen.add(start)
            stack = [(start, iter(forward[start]))]
            while stack:
                node, children = stack[-1]
                child = next(children, None)
                if child is None:
                    finished.append(node)
                    stack.pop()
                elif child not in seen:
                    seen.add(child)
                    stack.append((child, iter(forward[child])))
        seen.clear()
        for start in reversed(finished):
            if start in seen:
                continue
            seen.add(start)
            todo = [start]
            while todo:
                node = todo.pop()
                join(start, node)
                for other in reverse[node]:
                    if other not in seen:
                        seen.add(other)
                        todo.append(other)
        grouped = defaultdict(list)
        for eid in self.events:
            grouped[find(eid)].append(eid)
        del forward, reverse, finished, seen
        children, indegree = defaultdict(set), dict.fromkeys(grouped, 0)
        for eid in self.events:
            child = find(eid)
            for p in self.event(eid)[2]:
                predecessor = find(p)
                if predecessor != child and child not in children[predecessor]:
                    children[predecessor].add(child)
                    indegree[child] += 1
        todo = deque(g for g in grouped if not indegree[g])
        groups = []
        while todo:
            node = todo.popleft()
            groups.append(grouped[node])
            for child in sorted(children[node]):
                indegree[child] -= 1
                if not indegree[child]:
                    todo.append(child)
        equal(len(groups), len(grouped), 'NET quotient acyclicity')
        return groups


def milestones(case, generation=False):
    ids = {t['event'] for t in case['transitions']}
    ids.update(case.get(k) for k in ('first_generation_event', 'productive_nn_event'))
    if not generation:
        ids.update(w['event'] for w in case['witness'])
        ids.update(case.get(k) for k in ('first_nn_event', 'final_birth'))
        for attempt in case.get('failed_nn_attempts', []):
            ids.update(attempt['witness_events'])
            ids.update((attempt['formation_event'], attempt['break_event']))
    return ids - {0, None}


def occurrence(obj):
    return '完整分子实例：' + ' → '.join(', '.join(f'C{c}' for c in obj[k]) for k in ('before', 'after')) + '。'


def equation_line(obj, view):
    return '`' + obj['formula_equation' if view == 'formula' else 'reaction_smiles'] + '`'


class RunCheck:
    def __init__(self, root, report, summary, source, cases):
        self.root, self.report, self.summary, self.s, self.cases = root, report, summary, source, cases
        self.run = summary['run']
        self.material = summary['material']
        self.groups = source.groups()
        self.owner = {e: i for i, group in enumerate(self.groups) for e in group}
        self.parents = []
        for i, group in enumerate(self.groups):
            pp = sorted({self.owner[p] for e in group for p in source.event(e)[2]} - {i})
            require(all(p < i for p in pp), 'NET prerequisite topology')
            self.parents.append(pp)
        equal([c['component'] for c in cases], source.finals, 'final member coverage')
        masks = [0] * len(self.groups)
        product_bits = dict.fromkeys(TARGETS, 0)
        ancestry = dict.fromkeys(source.events, 0)
        for bit, case in enumerate(cases):
            c = source.comp(case['component'])
            equal((case['formula'], case['source_dag_root'], case['final_birth']),
                  (c['formula'], c['producer'], c['producer']), 'member source target/birth')
            product_bits[c['formula']] |= 1 << bit
            if c['producer']:
                masks[self.owner[c['producer']]] |= 1 << bit
                ancestry[c['producer']] |= 1 << TARGETS.index(c['formula'])
            else:
                require(not milestones(case), 'initial member has events')
        for i in reversed(range(len(masks))):
            for p in self.parents[i]:
                masks[p] |= masks[i]
        self.masks, self.product_bits = masks, product_bits
        for e in reversed(source.events):
            for p in source.event(e)[2]:
                ancestry[p] |= ancestry[e]
        self.ancestry_counts = {f: sum(bool(m & (1 << i)) for m in ancestry.values())
                                for i, f in enumerate(TARGETS)}
        self.selected = [i for i, mask in enumerate(masks) if mask]
        self.event_ids = [e for e in source.events if masks[self.owner[e]]]
        touched = {c for e in self.event_ids for side in source.event(e)[:2] for c in side}
        roots = {c for c in touched if not source.rows[c][5]}
        roots.update(c['component'] for c in cases if not c['source_dag_root'])
        touched.update(roots)
        self.touched, self.roots = touched, roots
        self.ids = dict(net=sorted(self.groups[i][0] for i in self.selected), event=self.event_ids,
                        root=sorted(roots), h=sorted(c for c in touched if source.rows[c][4] == 'H'),
                        member=source.finals)
        self.locations = {kind: {n: i // report['evidence_layout']['records_per_page'] + 1
                                for i, n in enumerate(ids)} for kind, ids in self.ids.items()}
        self.net = lru_cache(maxsize=4096)(self._net)
        self.used_files = set()
        self.states = Counter()

    def name(self, kind, n):
        return f'{self.run}-{kind}{n}'

    def ref(self, view, kind, n, main=False):
        prefix = f'../shared/{self.run}/{view}/' if main else ''
        return f'{prefix}{kind}-{self.locations[kind][n]:06d}.md#{self.name(kind, n)}'

    def refs(self, view, kind, ids, main=False):
        return ', '.join(f'[{self.name(kind, n)}]({self.ref(view, kind, n, main)})' for n in ids)

    def records(self, name):
        rel = f'shared/{self.run}/{name}.jsonl'
        self.used_files.add(rel)
        require(rel in self.report['files'], f'missing {name} JSONL')
        return jsonl(self.root / rel)

    def sections(self, view, kind):
        """Yield one anchored section; page boundaries and per-page counts exact."""
        size = self.report['evidence_layout']['records_per_page']
        for start in range(0, len(self.ids[kind]), size):
            page = start // size + 1
            rel = f'shared/{self.run}/{view}/{kind}-{page:06d}.md'
            self.used_files.add(rel)
            require(rel in self.report['files'], f'missing {kind} page')
            expected = iter(self.ids[kind][start:start + size])
            current, body = None, []
            with (self.root / rel).open(encoding='utf-8') as stream:
                equal(next(stream, '').rstrip('\n'), f'# {self.run} · {TITLES[kind]} · 第 {page} 页', rel + ' heading')
                for raw in stream:
                    line = raw.rstrip('\n')
                    name = anchor(line)
                    if name is not None:
                        if current is not None:
                            yield current, body
                        number = next(expected, None)
                        require(number is not None, rel + ': extra section')
                        equal(name, self.name(kind, number), rel + ' anchor ordering')
                        current, body = number, []
                    elif line and current is not None:
                        body.append(line)
                    elif line:
                        require(line.startswith('[上一页](') or line.startswith('[下一页]('), rel + ': unexpected preamble')
                if current is not None:
                    yield current, body
                require(next(expected, None) is None, rel + ': missing section')

    def paired(self, kind):
        for left, right in zip_longest(self.sections('formula', kind), self.sections('smiles', kind)):
            require(left is not None and right is not None, f'{kind}: mismatched two formats')
            equal(left[0], right[0], f'{kind} counterpart identity')
            yield left[0], {'formula': left[1], 'smiles': right[1]}

    def _net(self, i):
        obj = self.s.boundary(self.groups[i])
        require(all(h not in self.s.consumers for h in obj['isolated_H']), 'known H endpoint left open')
        obj.update(id=self.name('net', self.groups[i][0]), run=self.run, member_mask=hex(self.masks[i]),
                   product_mask=sum(1 << j for j, f in enumerate(TARGETS) if self.masks[i] & self.product_bits[f]),
                   prerequisites=[self.name('net', self.groups[p][0]) for p in self.parents[i]],
                   initial_components=[c for c in obj['before'] if c in self.roots],
                   state='OPEN_CENSORED' if obj['isolated_H'] else 'CLOSED_COMPOUND_NET')
        return obj

    def boundaries(self):
        for row, page in zip_longest(self.records('boundaries'), self.paired('net')):
            require(row is not None and page is not None, 'NET record/page coverage')
            first, bodies = page
            i = self.owner[first]
            obj = self.net(i)
            equal(row, obj, f'{self.run} NET {first} source boundary/masks/prerequisites')
            self.states[obj['state']] += 1
            for view, body in bodies.items():
                expected = [f'### {obj["id"]} · {obj["state"]}', equation_line(obj, view), occurrence(obj),
                    '全部前置制备：' + (self.refs(view, 'net', [self.groups[p][0] for p in self.parents[i]]) or '初始库存') + '。',
                    '初始输入：' + (self.refs(view, 'root', obj['initial_components']) or '由前置制备提供') + '。',
                    '全部原始子步骤：' + self.refs(view, 'event', self.groups[i]) + '。']
                equal(body, expected, f'{view} NET {first} displayed equation/occurrences/dependencies')

    def events(self):
        for row, page in zip_longest(self.records('events'), self.paired('event')):
            require(row is not None and page is not None, 'event record/page coverage')
            eid, bodies = page
            obj = self.s.boundary([eid])
            equal(row, dict(obj, id=self.name('event', eid), source_row=list(self.s.events[eid])),
                  f'event {eid} raw source witness')
            for view, body in bodies.items():
                expected = [f'### E{eid} · 帧 {self.s.events[eid][1]} · 原始观测子步骤',
                    equation_line(obj, view), occurrence(obj),
                    '所属 NET：' + self.refs(view, 'net', [self.groups[self.owner[eid]][0]]) +
                    '。此处孤立 H 为原始观测，不将该子步骤宣称为独立基元反应。',
                    '同一 H 证据：' + (self.refs(view, 'h', obj['isolated_H']) or '无孤立 H') + '。']
                equal(body, expected, f'{view} event {eid} displayed equation/occurrences')

    def components(self):
        for cid, row in zip_longest(sorted(self.touched), self.records('components')):
            require(cid is not None and row is not None, 'component coverage')
            equal(row, json.loads(packed(dict(run=self.run, **self.s.comp(cid)))), 'source component graph/atoms/bonds')
        for cid, bodies in self.paired('root'):
            c = self.s.comp(cid)
            roles = sorted({tuple(self.s.sources[a][1:]) for a in c['atoms']})
            for view, body in bodies.items():
                value = c['formula' if view == 'formula' else 'graph']
                equal(body, [f'### 初始分子 C{cid}', f'`{value}`',
                      f'来源角色/单元 `{packed(roles)}`；全部原子 `{packed(c["atoms"])}`。'], 'root displayed identity')

    def hydrogen(self, hb):
        # The source H bank is scanned once, never a random SQL lookup per H.
        wanted = set(self.ids['h'])
        original = (json.loads(text) for cid, text in hb.execute(
            'select component,evidence from hydrogen_flow order by component') if cid in wanted)
        for evidence, exported, page in zip_longest(original, self.records('hydrogen'), self.paired('h')):
            require(evidence is not None and exported is not None and page is not None, 'H endpoint evidence coverage')
            cid, bodies = page
            equal(exported, evidence, 'H source evidence')
            c = self.s.comp(cid)
            atom, p, q = evidence['atom'], c['producer'], self.s.consumers.get(cid)
            equal((evidence['component'], evidence['provider'], evidence.get('consumer'), c['atoms'], c['bonds']),
                  (cid, p, q, (atom,), ()), 'H endpoint identity')
            pb, pa, _ = self.s.event(p)
            donors = [x for x in pb if atom in self.s.comp(x)['atoms']]
            equal(donors, [evidence['donor']], 'H donor identity')
            donor = self.s.comp(donors[0])

            def bonds(comp):
                return sorted([min(a, b), max(a, b), o] for a, b, o in comp['bonds'] if atom in (a, b))

            def adjacent(comp):
                return sorted(b if a == atom else a for a, b, _ in comp['bonds'] if atom in (a, b))

            require(cid in pa and adjacent(donor), 'H donor endpoint missing')
            equal(evidence['donor_neighbors'], adjacent(donor), 'H donor neighbors')
            equal(evidence['donor_bonds'], bonds(donor), 'H donor bonds')
            if q is None:
                require(evidence['classification'] == 'CENSORED' and not evidence.get('compound_flow_proved') and
                        not evidence.get('product'), 'H false censored endpoint')
            else:
                equal(self.owner[p], self.owner[q], 'known H endpoints not enclosed')
                require(self.s.events[p][1] < self.s.events[q][1], 'H endpoint chronology')
                qb, qa, _ = self.s.event(q)
                products = [x for x in qa if atom in self.s.comp(x)['atoms']]
                equal(products, [evidence['product']], 'H product identity')
                product = self.s.comp(products[0])
                nn = adjacent(product)
                require(cid in qb and nn and evidence['compound_flow_proved'], 'H acceptor endpoint missing')
                equal(evidence['acceptor_neighbors'], nn, 'H acceptor neighbors')
                equal(evidence['product_bonds'], bonds(product), 'H product bonds')
                equal(evidence['acceptors'], sorted(x for x in qb if set(nn).intersection(self.s.comp(x)['atoms'])),
                      'H actual acceptors')
                require(evidence['classification'] in ('EXACT_RETURN', 'SIMPLE_TRANSFER', 'COUPLED_TRANSFER', 'MULTICENTER'),
                        'H unresolved endpoint')
            for view, body in bodies.items():
                field = 'formula' if view == 'formula' else 'graph'
                expected = [f'### C{cid}：同一 H@{atom} · {evidence["classification"]}',
                    f'真实供体 C{donor["id"]}：`{donor[field]}`；供给事件 ' + self.refs(view, 'event', [p]) + '。']
                if q is None:
                    expected.append('**OPEN_CENSORED：观测范围内无接收事件；不虚构受体。**')
                else:
                    expected.extend(['真实受体：' + '; '.join(f'C{a} `{self.s.comp(a)[field]}`' for a in evidence['acceptors']) + '。',
                        f'同 H 真实产物 C{product["id"]}：`{product[field]}`；接收事件 ' + self.refs(view, 'event', [q]) + '。'])
                expected.append('全部端点原子、邻居、键及残余片段证据：`' + packed(evidence) + '`')
                equal(body, expected, f'{view} H displayed endpoints')

    def members(self):
        offset = 0
        for bit, (case, row, page) in enumerate(zip_longest(self.cases, self.records('members'), self.paired('member'))):
            require(case is not None and row is not None and page is not None, 'member record/page coverage')
            cid, bodies = page
            equal(cid, case['component'], 'member ID')
            required = milestones(case)
            require(all(e in self.owner and self.masks[self.owner[e]] & (1 << bit) for e in required),
                    'member missing witness dependency')
            mapped = {str(e): self.name('net', self.groups[self.owner[e]][0]) for e in sorted(required)}
            expected_row = dict(run=self.run, bit=bit, case=case, event_to_net=mapped)
            equal(row, expected_row, 'member generation source / event_to_net mapping')
            origins = case['final_origins']
            equal(Counter(o['atom'] for o in origins), Counter(self.s.comp(cid)['atoms']), 'member full atom origins')
            for o in origins:
                equal(tuple(self.s.sources[o['atom']]), (o['initial_component'], o['role'], o['unit']), 'member source origin')
                require(o['initial_component'] in self.roots, 'member missing initial root')
            # Enforce byte locators against actual serialized rows, not a hash.
            length = len((packed(expected_row) + '\n').encode('utf-8'))
            groups = sorted({self.owner[e] for e in milestones(case, generation=True)})
            for view, body in bodies.items():
                expected = [f'### 最终成员 C{cid} · {case["formula"]}',
                    f'主线 `{case["mainline"]}`；制备分支 `{case["preparation_route"]}`。',
                    f'[完整成员证据：JSONL 第 {bit + 1} 行，UTF-8 字节 {offset}–{offset + length - 1}]'
                    '(../members.jsonl)。所有历史见证、失败接触和事件至 NET 映射完整保留。',
                    '生成步骤及完整制备：' + (self.refs(view, 'net', [self.groups[i][0] for i in groups]) or '初始库存') + '。']
                equal(body, expected, f'{view} member evidence locator/generation sequence')
            offset += length
        # Ensure the locators address canonical physical bytes, not just parsed JSON.
        with (self.root / f'shared/{self.run}/members.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                equal(line, packed(json.loads(line)) + '\n', 'member physical JSONL locator bytes')

    def main_lines(self, view, formula):
        """Source-derived stream for exactly this run in a main reading surface."""
        yield f'## 轨迹 {self.run}'
        for case in self.cases:
            if case['formula'] != formula:
                continue
            cid = case['component']
            yield f'### 最终成员 {self.name("member", cid)}'
            groups = sorted({self.owner[e] for e in milestones(case, generation=True)})
            for i in groups:
                obj = self.net(i)
                yield equation_line(obj, view)
                yield f'{obj["state"]} · [完整制备、原始子步骤与同 H 证据]({self.ref(view, "net", self.groups[i][0], True)})。'
                yield occurrence(obj)
            if not groups:
                require(not case['source_dag_root'], 'noninitial member missing generation equation')
                value = self.s.comp(cid)['formula' if view == 'formula' else 'graph']
                yield f'`{value}`（初始库存，无生成事件，不虚构反应）。'
            yield (f'主线 `{case["mainline"]}`；制备分支 `{case["preparation_route"]}`；'
                   f'[本成员完整证据 / JSONL 定位]({self.ref(view, "member", cid, True)})。')
            yield (f'首次独立产物 C{case["first_generation_component"]} / E{case["first_generation_event"]}；'
                   f'最终端点 C{cid} / E{case["final_birth"]}。')
            yield '最终全部原子来源：' + '; '.join(
                f'{o["element"]}@{o["atom"]} ← [{o["role"]}/{o["unit"]} C{o["initial_component"]}]'
                f'({self.ref(view, "root", o["initial_component"], True)})' for o in case['final_origins']) + '。'
            if formula == 'N2':
                yield (f'首次 N–N 接触 E{case.get("first_nn_event")}；生产性连接 E{case.get("productive_nn_event")}；'
                       '失败接触不计为生产性连接，完整见证保留于本成员证据。')

    def main_documents(self):
        for view in VIEWS:
            for formula in TARGETS:
                rel = f'{view}/{self.material}_{formula}.md'
                expected = iter(self.main_lines(view, formula))
                active, seen = False, False
                with (self.root / rel).open(encoding='utf-8') as stream:
                    for raw in stream:
                        line = raw.rstrip('\n')
                        if line.startswith('## 轨迹 ') or line == '<!-- inventory -->':
                            if active:
                                require(next(expected, None) is None, rel + ': missing member/equation sequence')
                                active = False
                            if line == f'## 轨迹 {self.run}':
                                require(not seen, rel + ': duplicate run')
                                active, seen = True, True
                        if active and line:
                            equal(line, next(expected, None), rel + ' member/equation sequence')
                require(seen and next(expected, None) is None, rel + ': missing run/member sequence')


def check_run(root, report, summary, binding):
    """Spawn-safe worker, no writes and no returned molecular text."""
    root = Path(root)
    with ExitStack() as stack:
        bank = stack.enter_context(read_db(binding['generation']))
        md = dict(bank.execute('select * from metadata'))
        equal(md, binding['metadata'], 'generation metadata changed')
        db = stack.enter_context(read_db(md['source']))
        hb = stack.enter_context(read_db(md['hflow']))
        for connection in (bank, db, hb):
            connection.execute('BEGIN')
        done = dict(db.execute('select * from completion'))
        require(done.get('state') == 'complete', 'source incomplete')
        seals = json.loads(md['source_seals'])
        equal({k: done.get(k) for k in seals}, seals, 'source completion binding')
        equal(summary['source_seals'], seals, 'report source seals')
        hdone = dict(hb.execute('select * from completion'))
        require(hdone.get('state') == 'complete', 'H source incomplete')
        hs = json.loads(hdone['summary'])
        equal(Path(hs['source']).resolve(), Path(md['source']).resolve(), 'H source path')
        equal({k: hs['source_completion_seals'].get(k) for k in seals}, seals, 'H source seals')
        cases = []
        for cid, mid, route, text in bank.execute('select * from cases order by component'):
            case = json.loads(text)
            equal((cid, mid, route), (case['component'], case['mainline'], case['preparation_route']), 'generation row')
            cases.append(case)
        s = Source(db, json.loads(md['config'])['frames'])
        check = RunCheck(root, report, summary, s, cases)
        check.boundaries()
        check.events()
        check.components()
        check.hydrogen(hb)
        check.members()
        check.main_documents()
        expected = dict(final_members=len(cases), counts=dict(Counter(c['formula'] for c in cases)),
            roots=len(check.roots), selected_blocks=len(check.selected), global_blocks=len(check.groups),
            source_events=len(s.events), ancestry_events_by_product=check.ancestry_counts,
            closure_events_by_product={f: sum(len(check.groups[i]) for i in check.selected
                                            if check.masks[i] & bits) for f, bits in check.product_bits.items()})
        for key, value in expected.items():
            equal(summary[key], value, 'report run ' + key)
        for key, value in dict(check.states, events=len(check.event_ids), H_evidence=len(check.ids['h'])).items():
            equal(summary.get(key, 0), value, 'report run ' + key)
        for key in ('OPEN_CENSORED', 'CLOSED_COMPOUND_NET'):
            equal(summary.get(key, 0), check.states[key], 'report NET states')
        largest = sorted((len(check.groups[i]), check.name('net', check.groups[i][0]), check.masks[i].bit_count())
                         for i in check.selected)[-10:][::-1]
        equal(summary['largest_blocks'], [dict(events=n, id=name, members=m) for n, name, m in largest], 'largest NET counts')
        expected_shared = {p for p in report['files'] if p.startswith(f'shared/{check.run}/')}
        equal(check.used_files, expected_shared, 'shared file coverage')
        pages = Pages(root, report['files'])
        link_count = sum(pages.check(p) for p in sorted(check.used_files) if p.endswith('.md'))
        return dict(run=check.run, material=check.material, final_members=len(cases), counts=expected['counts'],
                    nets=len(check.selected), events=len(check.event_ids), hydrogen=len(check.ids['h']), links=link_count)


def bindings(report, source_root):
    """Use explicit approved output paths, never infer a database from run names."""
    hashes = {str(Path(p).resolve()): h for p, h in report['input_files_sha256'].items()}
    validation_path = source_root / 'chemical/validation.json'
    require(str(validation_path) in hashes, 'source-root validation not bound by report')
    validation = json.loads(validation_path.read_text())
    require(validation.get('passed') and validation.get('all_case_mappings_recomputed'), 'generation not validated')
    approved = {r['run']: r for r in validation['runs']}
    require(len(approved) == len(validation['runs']), 'duplicate approved run')
    result = []
    for summary in report['runs']:
        run = summary['run']
        record = approved[run]
        # Current approval records explicitly name output. For older records,
        # select by the recorded generation hash from report input paths only.
        if record.get('output'):
            path = Path(record['output']).resolve()
        else:
            candidates = [Path(p) for p, h in hashes.items() if h == summary['generation_sha256'] and p.endswith('.sqlite')]
            require(len(candidates) == 1, 'ambiguous/missing explicit generation path')
            path = candidates[0]
        equal(hashes.get(str(path)), summary['generation_sha256'], 'generation path/report hash binding')
        equal(record['output_sha256'], summary['generation_sha256'], 'generation approval hash')
        with read_db(path) as db:
            md = dict(db.execute('select * from metadata'))
        require(md.get('state') == 'complete' and md.get('schema') == 'chemical-center-generation-v4-heavy-rings',
            'generation schema/state')
        info = json.loads(md['record'])
        equal((info['id'], info['material']), (run, summary['material']), 'run/material source binding')
        for key in ('source', 'hflow'):
            require(str(Path(md[key]).resolve()) in hashes, f'{key} metadata path not in report inputs')
        for p, h in record['source_files'].items():
            equal(hashes.get(str(Path(p).resolve())), h, 'approved source input hash')
        hbinding = json.loads(md['hflow_binding'])
        equal(summary['hflow_binding'], hbinding, 'H report binding')
        equal(Path(hbinding['path']).resolve(), Path(md['hflow']).resolve(), 'H metadata binding')
        equal(hashes[str(Path(md['hflow']).resolve())], hbinding['sha256'], 'H input hash binding')
        for key, filename in (('audit_sha256', 'hydrogen_flow.audit.json'),
                              ('validation_sha256', 'hydrogen_flow.validation.json')):
            equal(hashes.get(str(source_root / 'chemical' / filename)), hbinding[key], 'H audit binding')
        result.append(dict(generation=str(path), metadata=md))
    return result


def hashes_unchanged(root, report, report_hash):
    equal(digest(root / 'report.json'), report_hash, 'report hash changed')
    for relative, info in report['files'].items():
        path = relative_file(root, relative)
        equal(path.stat().st_size, info['bytes'], relative + ' byte count')
        equal(digest(path), info['sha256'], relative + ' hash')
    for filename, expected in report['input_files_sha256'].items():
        path = Path(filename)
        require(path.is_absolute(), 'input path must be explicit absolute path')
        equal(digest(path), expected, 'input hash ' + filename)
        if not filename.endswith('-wal'):
            wal = Path(filename + '-wal')
            require(not wal.exists() or not wal.stat().st_size or str(wal) in report['input_files_sha256'],
                    'unbound nonempty source WAL')


def check_main_inventory(root, report, results):
    pages = Pages(root, report['files'])
    link_count = 0
    for view in VIEWS:
        for material in MATERIALS:
            selected = [r for r in results if r['material'] == material]
            for formula in TARGETS:
                rel = f'{view}/{material}_{formula}.md'
                count = sum(r['counts'].get(formula, 0) for r in selected)
                label = '分子式' if view == 'formula' else '完整连接图 SMILES'
                runs, inventories, markers = [], [], 0
                preamble, footer = [], []
                has_run = False
                with (root / rel).open(encoding='utf-8') as stream:
                    equal(next(stream, '').rstrip('\n'), f'# {material} · {formula} · {label}方程', rel + ' Chinese heading')
                    for line in stream:
                        if line.startswith('## 轨迹 '):
                            require(not markers, rel + ': run after inventory')
                            runs.append(line.rstrip('\n')[len('## 轨迹 '):])
                            has_run = True
                        elif line.strip() and not has_run and not markers and line != '<!-- inventory -->\n':
                            preamble.append(line.rstrip('\n'))
                        if line.startswith('### 最终成员 ') or line.startswith('`') or line.startswith('完整分子实例：'):
                            require(has_run and not markers, rel + ': equation/member outside run')
                        if line == '<!-- inventory -->\n':
                            markers += 1
                        if markers and line.strip():
                            footer.append(line.rstrip('\n'))
                        if line.startswith('## 最终库存：'):
                            require(markers == 1, rel + ': inventory outside footer')
                            inventories.append(line.rstrip('\n'))
                equal(runs, [r['run'] for r in selected], rel + ' run coverage/order')
                equal(preamble, [report['limitations'],
                    '范围：所选轨迹最终帧存活的全部目标成员，不选代表实例。每个成员先列出全部生成事件所属的'
                    '完整 NET 方程（按依赖拓扑排序、成员内去重），每步链接至完整制备及原始证据。'], rel + ' main preamble')
                require('`' not in report['limitations'], 'unexpected equation in limitations')
                equal(markers, 1, rel + ' inventory marker')
                equal(inventories, [f'## 最终库存：{count if selected else "NOT_RUN"}'], rel + ' final inventory')
                message = ('所选轨迹无该最终存活产物，不虚构路径。' if selected and not count else
                           '本次未选择该材料，不能据此声称库存为零。' if not selected else
                           '全部最终成员及其制备分支均已映射；这些数量不是机理数。')
                equal(footer, ['<!-- inventory -->', *inventories, message], rel + ' inventory footer')
                link_count += pages.check(rel)
    return link_count


def validate_delivery(*, delivery_root, source_root, workers=1, output=None):
    """Return/write PASS or FAIL; reject incomplete deliveries without inspecting them."""
    started = monotonic()
    root, source_root = Path(delivery_root).resolve(), Path(source_root).resolve()
    report_path = root / 'report.json'
    require(report_path.is_file(), 'report.json absent: incomplete delivery; no waiting or polling')
    report_hash = digest(report_path)
    report = json.loads(report_path.read_text())
    require(report.get('status') == 'COMPLETE_OBSERVATION_EXPORT' and not report.get('diagnostic_only'),
            'report is not a COMPLETE delivery')
    require(type(workers) is int and workers > 0, 'workers must be a positive integer')
    destination = Path(output).resolve() if output else root / 'semantic-validation.json'
    require(not destination.exists(), 'validation output already exists; choose a new file')
    protected = [report_path, *(relative_file(root, p) for p in report['files']),
                 *(Path(p).resolve() for p in report['input_files_sha256'])]
    require(all(destination != p and p not in destination.parents and destination not in p.parents for p in protected),
            'validation output overlaps protected input')
    require(source_root not in destination.parents or root in destination.parents,
            'validation output must not modify source-root')
    result = dict(schema='whole-occurrence-equations-semantic-qa-v1', status='FAIL', passed=False,
                  delivery_root=str(root), source_root=str(source_root), report_sha256=report_hash,
                  workers=workers, runs=[], hashes_before=False, hashes_after=False)
    try:
        equal(report['schema'], 'whole-occurrence-equations-v2', 'delivery schema')
        require(report['inputs_unchanged'], 'exporter reported changed inputs')
        hashes_unchanged(root, report, report_hash)
        result['hashes_before'] = True
        expected_main = {f'{v}/{m}_{f}.md' for v in VIEWS for m in MATERIALS for f in TARGETS}
        equal(report['main_documents'], sorted(expected_main), '24 main documents')
        run_ids = [s['run'] for s in report['runs']]
        require(run_ids and run_ids == sorted(set(run_ids)), 'run ordering/duplicates')
        equal(report['selected_runs'], run_ids, 'selected run coverage')
        require(all(s['material'] in MATERIALS and s['run'] and
                    all(c.isascii() and (c.isalnum() or c in '_-') for c in s['run']) for s in report['runs']), 'unsafe run/material')
        equal(report['shared_preparation_directories'], {r: f'shared/{r}/' for r in run_ids}, 'shared directories')
        size = report['evidence_layout']['records_per_page']
        require(type(size) is int and size > 0, 'invalid page size')
        equal(report['evidence_layout']['product_mask'], list(TARGETS), 'product-mask bit order')
        equal(report['evidence_layout']['member_mask'], 'bit i = members.jsonl row i+1', 'member-mask bit order')
        require(report['evidence_layout']['shared_preparations_mandatory'], 'missing shared preparation requirement')
        equal(set(report['files']), expected_main | {p for p in report['files']
              if any(p.startswith(f'shared/{r}/') for r in run_ids)}, 'unexpected report file')
        actual = set()
        for path in root.rglob('*'):
            if not path.is_file() or path.resolve() == destination:
                continue
            relative = path.relative_to(root).as_posix()
            if relative not in report['files'] and relative != 'report.json' and path.suffix == '.json':
                # A repeat check may use a new --output without deleting an old
                # compact QA result. Never exempt Markdown or delivery evidence.
                require(path.stat().st_size < 1024 * 1024, 'unexpected large unlisted JSON')
                previous = json.loads(path.read_text())
                if (isinstance(previous, dict) and previous.get('schema') == result['schema'] and
                        previous.get('report_sha256') == report_hash and previous.get('delivery_root') == str(root)):
                    continue
            actual.add(relative)
        equal(actual, set(report['files']) | {'report.json'}, 'physical delivery file coverage')
        equal(report['total_rendered_bytes'], sum(f['bytes'] for f in report['files'].values()), 'total byte count')
        bound = bindings(report, source_root)
        if workers == 1:
            results = [check_run(root, report, s, b) for s, b in zip(report['runs'], bound)]
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = [pool.submit(check_run, root, report, s, b) for s, b in zip(report['runs'], bound)]
                results = [f.result() for f in futures]
        result['runs'] = results
        equal(report['final_members'], sum(r['final_members'] for r in results), 'total final member coverage')
        result['links'] = check_main_inventory(root, report, results) + sum(r['links'] for r in results)
        result['final_members'] = report['final_members']
        result['main_documents'] = len(expected_main)
        result['passed'] = True
    except (ValueError, KeyError, TypeError, OSError, IndexError, sqlite3.Error, RuntimeError) as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        try:
            hashes_unchanged(root, report, report_hash)
            result['hashes_after'] = True
        except (ValueError, KeyError, TypeError, OSError) as exc:
            result['passed'] = False
            result['hash_error'] = f'{type(exc).__name__}: {exc}'
    result['status'] = 'PASS' if result['passed'] else 'FAIL'
    result['seconds'] = round(monotonic() - started, 3)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, sort_keys=True, ensure_ascii=False, separators=(',', ':')) + '\n')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--delivery-root', required=True)
    parser.add_argument('--source-root', required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', help='new compact JSON file; default DELIVERY/semantic-validation.json')
    args = parser.parse_args(argv)
    try:
        result = validate_delivery(**vars(args))
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, separators=(',', ':')))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())