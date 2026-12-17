"""Exact occurrence-level source closure and local identity-return reduction.

All input databases are deserialized into query-only memory.  Output callers
must stay in the lineage analysis directory.  An identity includes graph, atom IDs AND bonds;
formula equality is never a deletion rule.
"""
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from lineage_paths import ANALYSIS_DIR

HERE = ANALYSIS_DIR


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(name, value, pretty=False):
    path = HERE / name
    assert path.parent.resolve() == HERE
    path.write_text(json.dumps(value, ensure_ascii=False,
                               indent=2 if pretty else None) + '\n')


def census_rows():
    with (HERE / 'co2_n2_census.csv').open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for key in ('seed', 'component', 'birth_frame', 'producer', 'death_frame',
                    'residence_fs', 'net_target_change'):
            r[key] = int(r[key]) if r[key] else None
        r['birth_ps'] = float(r['birth_ps'])
        r['censored'] = r['censored'] == 'True'
    seen = set()
    for r in sorted(rows, key=lambda x: (x['birth_frame'], x['component'])):
        key = (r['material'], r['seed'], r['target'], r['atoms'])
        r['first_formation'] = key not in seen
        seen.add(key)
        r['source_relation'] = ('same' if len({x.split(':', 1)[1]
            for x in r['atom_sources'].split(';')
            if (':X:' if r['target'] == 'CO2' else ':A:') in x}) == 1
            else 'different')
    return rows


class Database:
    def __init__(self, material, seed):
        self.material, self.seed = material, seed
        self.path = HERE / f'full_dag_{material}_{seed}.sqlite'
        data = self.path.read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        self.db = sqlite3.connect(':memory:')
        self.db.deserialize(data)
        del data
        self.db.execute('PRAGMA query_only=ON')
        self.sources = {a: dict(initial_component=c, source=s, source_unit=u)
                        for a, c, s, u in self.db.execute('SELECT * FROM sources')}
        self.comp = lru_cache(None)(self._comp)
        self.event = lru_cache(None)(self._event)
        self.identity = lru_cache(None)(self._identity)
        self.consumers = {}
        self.consumer_horizon = -1

    def _comp(self, cid):
        r = self.db.execute('SELECT * FROM components WHERE id=?', (cid,)).fetchone()
        assert r is not None, cid
        return dict(id=r[0], graph=r[1], atoms=json.loads(r[2]), bonds=json.loads(r[3]),
                    formula=r[4], producer=r[5], born_frame=r[6])

    def _event(self, eid):
        r = self.db.execute('SELECT id,frame,before_ids,after_ids FROM events WHERE id=?',
                            (eid,)).fetchone()
        assert r is not None, eid
        return dict(id=r[0], frame=r[1], before=json.loads(r[2]), after=json.loads(r[3]))

    def _identity(self, cid):
        c = self.comp(cid)
        return c['graph'], tuple(c['atoms']), tuple(c['bonds'])

    def load_consumers(self, horizon):
        for eid, frame, raw in self.db.execute(
                'SELECT id,frame,before_ids FROM events WHERE frame>? AND frame<=?',
                (self.consumer_horizon, horizon)):
            for cid in json.loads(raw):
                assert cid not in self.consumers
                self.consumers[cid] = eid
        self.consumer_horizon = max(self.consumer_horizon, horizon)

    def expand(self, targets, include_events=()):
        """Expand EVERY input, never only the atoms of the target molecule."""
        events, visited = {}, set()
        pending = list(targets)
        for eid in include_events:
            e = self.event(eid)
            events[eid] = e
            pending.extend(e['before'])
        while pending:
            cid = pending.pop()
            if cid in visited:
                continue
            visited.add(cid)
            eid = self.comp(cid)['producer']
            if eid and eid not in events:
                e = self.event(eid)
                events[eid] = e
                pending.extend(e['before'])
        roots = sorted(c for c in visited if not self.comp(c)['producer'])
        return sorted(events.values(), key=lambda e: (e['frame'], e['id'])), roots


def occurrence_boundary(events, resolve=lambda c: c):
    left = Counter(resolve(c) for e in events for c in e['before'])
    right = Counter(resolve(c) for e in events for c in e['after'])
    common = left & right
    return left - common, right - common, common


def inventory_replay(db, events, roots, identity=False):
    key = db.identity if identity else lambda c: c
    inventory = Counter(key(c) for c in roots)
    for e in events:
        before = Counter(key(c) for c in e['before'])
        after = Counter(key(c) for c in e['after'])
        assert not before - inventory, ('unsourced reactant', e['id'])
        for component, count in before.items():
            inventory[component] -= count
            if inventory[component] == 0:
                del inventory[component]
        inventory.update(after)
    return +inventory


def local_returns(db, events, roots, max_cone=512):
    """Remove only zero-delta causal cones, allowing unrelated interleaving.

    A repeated EXACT component proposes a cone beginning with consumption of
    its earlier occurrence.  All later producer dependencies of that cone are
    included.  The ENTIRE boundary must restore graph/atom/bond identities.
    Failed/oversized proposals are kept.  Every successful cone is independently
    checkable by summing the original event identity deltas.
    """
    aliases, active, live, death, last = {}, {}, set(roots), {}, {}
    cycles = []
    skipped = 0

    def resolve(cid):
        trail = []
        while cid in aliases:
            trail.append(cid)
            cid = aliases[cid]
        for old in trail:
            aliases[old] = cid
        return cid

    for cid in roots:
        last[db.identity(cid)] = cid
    for e in events:
        before = [resolve(c) for c in e['before']]
        assert set(before) <= live and len(set(before)) == len(before), e['id']
        live.difference_update(before)
        for cid in before:
            death[cid] = e['id']
        live.update(e['after'])
        active[e['id']] = e
        proposals = [(cid, last.get(db.identity(cid))) for cid in e['after']]
        for cid, old in proposals:
            if e['id'] not in active or old is None:
                continue
            old = resolve(old)
            start = death.get(old)
            if start is None or start not in active:
                continue
            pending, cone = [e['id']], set()
            while pending and len(cone) <= max_cone:
                eid = pending.pop()
                if eid in cone:
                    continue
                assert eid in active
                cone.add(eid)
                for b in active[eid]['before']:
                    b = resolve(b)
                    producer = db.comp(b)['producer']
                    if producer >= start and producer in active:
                        pending.append(producer)
            if pending or len(cone) > max_cone:
                skipped += 1
                continue
            if start not in cone:
                continue
            group = [active[eid] for eid in sorted(cone)]
            left, right, _ = occurrence_boundary(group, resolve)
            left_id = Counter({})
            right_id = Counter({})
            for c, n in left.items():
                left_id[db.identity(c)] += n
            for c, n in right.items():
                right_id[db.identity(c)] += n
            if left_id != right_id:
                continue
            assert all(n == 1 for n in left.values())
            assert all(n == 1 for n in right.values())
            by_identity = {db.identity(c): c for c in left}
            new_aliases = []
            for out in right:
                incoming = by_identity[db.identity(out)]
                if out == incoming:
                    continue
                aliases[out] = incoming
                new_aliases.append([out, incoming])
                if out in live:
                    live.remove(out)
                    live.add(incoming)
                following = death.get(out)
                if following is not None and following not in cone:
                    death[incoming] = following
                elif death.get(incoming) in cone:
                    death.pop(incoming, None)
            for node in group:
                del active[node['id']]
            cycles.append(dict(event_ids=sorted(cone), aliases=new_aliases))
        for cid in e['after']:
            last[db.identity(cid)] = resolve(cid)
    kept = sorted(active.values(), key=lambda e: (e['frame'], e['id']))
    replay = inventory_replay(db, kept, roots, identity=True)
    raw = inventory_replay(db, events, roots, identity=True)
    assert replay == raw
    return kept, cycles, dict(oversized_candidate_cones=skipped,
                              aliases={c: resolve(c) for c in aliases})


def render_side(db, counts, kind='formula'):
    species = Counter()
    for cid, n in counts.items():
        species[db.comp(cid)[kind]] += n
    return ' + '.join((str(n) + ' ' if n != 1 else '') + f
                      for f, n in sorted(species.items()) if n)


def graph_reaction(db, left, right):
    def one(side):
        return '.'.join(sorted(db.comp(c)['graph'] for c, n in side.items()
                               for _ in range(n)))
    return one(left) + '>>' + one(right)


def complete_hydrogen_handoffs(db, target, species=('H',)):
    """Close actual singleton consumers, without a lifetime acceptance gate.

    Look up fates over the whole observation, but add only needed events before
    the selected target's real disappearance. Every consumer's full ancestry
    is included. A blocked/censored exit is retained, never called a radical.
    """
    cid = target['component']
    db.load_consumers(10000)
    death_event = db.consumers.get(cid)
    horizon = db.event(death_event)['frame'] - 1 if death_event else 10000
    additions, selected = [], set()
    round_number = 0
    while True:
        events, roots = db.expand([cid], selected)
        event_ids = {e['id'] for e in events}
        assert not any(cid in e['before'] for e in events), 'Extension consumes selected target'
        _, boundary, _ = occurrence_boundary(events)
        new = set()
        for component in sorted(boundary):
            c = db.comp(component)
            if c['formula'] not in species:
                continue
            consumer = db.consumers.get(component)
            if consumer is None:
                continue
            event = db.event(consumer)
            lifetime = (event['frame'] - c['born_frame']) * 10
            if event['frame'] > horizon:
                continue
            assert consumer not in event_ids
            new.add(consumer)
            additions.append(dict(component=component, atom=c['atoms'][0], species=c['formula'],
                producer=c['producer'], consumer=consumer, residence_fs=lifetime,
                round=round_number + 1, target_presence_horizon=horizon))
        if not new:
            return events, roots, additions
        selected.update(new)
        round_number += 1


def normalized_replay(db, events, roots):
    """Supply each retained raw input from an exact live identity, with aliases."""
    live = {db.identity(c): c for c in roots}
    assert len(live) == len(roots)
    result, aliases = [], []
    for e in events:
        before = []
        for expected in e['before']:
            identity = db.identity(expected)
            assert identity in live, (e['id'], expected)
            supplied = live.pop(identity)
            before.append(supplied)
            if supplied != expected:
                aliases.append(dict(event=e['id'], expected=expected, supplied=supplied))
        for cid in e['after']:
            identity = db.identity(cid)
            assert identity not in live
            live[identity] = cid
        result.append(dict(id=e['id'], frame=e['frame'], before=before, after=e['after']))
    return result, aliases, sorted(live.values())


def stage_partition(db, events, max_boundary=12,
                    chain_span_frames=50):
    """Connected, dependency-convex groups; no global preparation-net shortcut.

    First fold ALL real H producer/consumer edges. Strongly connected
    quotient groups are closed so the displayed stage graph stays acyclic.
    Then merge only linear dependency edges, at most 12 events / 500 fs,
    while keeping <=12 boundary components.  Formula-silent changes remain.
    """
    import networkx as nx
    by_id = {e['id']: e for e in events}
    producer = {c: e['id'] for e in events for c in e['after']}
    graph = nx.DiGraph()
    graph.add_nodes_from(by_id)
    edges = []
    for e in events:
        for cid in e['before']:
            if cid not in producer:
                continue
            p = producer[cid]
            graph.add_edge(p, e['id'])
            if db.comp(cid)['formula'] == 'H':
                edges.append((p, e['id'], cid))
    assert nx.is_directed_acyclic_graph(graph)
    parent = {eid: eid for eid in by_id}
    members = {eid: {eid} for eid in by_id}

    def find(eid):
        while parent[eid] != eid:
            parent[eid] = parent[parent[eid]]
            eid = parent[eid]
        return eid

    def merge(ids):
        ids = {find(x) for x in ids}
        root = min(ids)
        for other in ids - {root}:
            parent[other] = root
            members[root].update(members.pop(other))
        return root

    def quotient():
        q = nx.DiGraph()
        q.add_nodes_from(members)
        q.add_edges_from((find(a), find(b)) for a, b in graph.edges if find(a) != find(b))
        return q

    for p, q, cid in sorted(edges, key=lambda x: (by_id[x[1]]['frame'], x[2])):
        a, b = find(p), find(q)
        if a == b:
            continue
        merge([a, b])
    q = quotient()
    for component in list(nx.strongly_connected_components(q)):
        if len(component) > 1:
            merge(component)
    q = quotient()
    assert nx.is_directed_acyclic_graph(q)
    # A contraction with one outgoing or one incoming edge has no alternate
    # dependency path and cannot introduce a quotient cycle.
    changed = True
    while changed:
        changed = False
        for a, b in sorted(q.edges):
            if a not in q or b not in q or not q.has_edge(a, b):
                continue
            if q.out_degree(a) != 1 and q.in_degree(b) != 1:
                continue
            group = members[a] | members[b]
            if len(group) > 12:
                continue
            frames = [by_id[eid]['frame'] for eid in group]
            if max(frames) - min(frames) > chain_span_frames:
                continue
            es = [by_id[eid] for eid in sorted(group)]
            left, right, _ = occurrence_boundary(es)
            if max(sum(left.values()), sum(right.values())) > max_boundary:
                continue
            # Do not replace many independently prepared initial ions by one
            # multi-A/multi-X initial mixture -> fragments equation.
            if sum(not db.comp(c)['producer'] for c in left) > 4:
                continue
            merge([a, b])
            q = quotient()
            changed = True
            break
    assert nx.is_directed_acyclic_graph(q)
    order = list(nx.lexicographical_topological_sort(q,
        key=lambda g: (min(by_id[eid]['frame'] for eid in members[g]), min(members[g]))))
    groups = [[by_id[eid] for eid in sorted(members[g])] for g in order]
    # Each stage is a connected exchange network of actual normalized
    # occurrences, not an arbitrary temporal bag of disconnected reactions.
    for group in groups:
        assert nx.is_weakly_connected(graph.subgraph([e['id'] for e in group]))
    stage_of = {e['id']: i + 1 for i, group in enumerate(groups) for e in group}
    hydrogen = []
    for p, q, cid in edges:
        hydrogen.append(dict(component=cid, atom=db.comp(cid)['atoms'][0],
            producer=p, consumer=q, span_fs=(by_id[q]['frame'] - by_id[p]['frame']) * 10,
            same_stage=stage_of[p] == stage_of[q]))
    short_h = [x for x in hydrogen if x['span_fs'] <= 50]
    return groups, dict(hydrogen_links=hydrogen,
        unmerged_H=[x for x in hydrogen if not x['same_stage']],
        short_hydrogen_links=short_h,
        unmerged_short_H=[x for x in short_h if not x['same_stage']],
        largest_group_events=max(map(len, groups), default=0),
        largest_boundary_components=max((max(sum(a.values()), sum(b.values()))
            for a, b, _ in (occurrence_boundary(g) for g in groups)), default=0))