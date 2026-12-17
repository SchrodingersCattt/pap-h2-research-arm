"""Memoized target closure and source-complete, target-preserving H-sink extension."""
import json
from collections import defaultdict

from .core import require


def collect(db, target):
    initial = db.execute('select * from components where id=?', (target,)).fetchone()
    require(initial is not None, 'missing target')
    if initial[5] == 0:
        return {}, {target: initial}, {target}, set(), [], []
    # Sequential scans avoid millions of NAS random reads during a large lazy export.
    # Storage stays shared on disk; only the chosen trajectory is loaded for this export.
    component_rows = {r[0]: r for r in db.execute('select * from components')}
    cache = {r[0]: r for r in db.execute('select * from events')}
    hydrogen_rows = defaultdict(list)
    for h in db.execute('select * from hydrogen'):
        hydrogen_rows[h[2]].append(h)
    events, components, roots, unsafe = {}, {}, set(), {}
    queue = []
    def event(eid):
        require(eid in cache, 'missing producer')
        return cache[eid]
    def add_component(cid):
        todo = [cid]
        while todo:
            cid = todo.pop()
            if cid in components:
                continue
            c = component_rows.get(cid)
            require(c is not None, 'missing precursor')
            components[cid] = c
            if not c[5]:
                roots.add(cid)
            elif c[5] not in events:
                e = event(c[5])
                events[e[0]] = e
                queue.append(e[0])
                todo.extend(json.loads(e[2]))
    def consumes_target(eid):
        # All parents have lower IDs; evaluate each queried ancestor exactly once.
        todo, newly = [eid], set()
        while todo:
            node = todo.pop()
            if node in unsafe or node in newly:
                continue
            newly.add(node)
            todo.extend(json.loads(event(node)[4]))
        for node in sorted(newly):
            e = event(node)
            unsafe[node] = target in json.loads(e[2]) or any(unsafe[p] for p in json.loads(e[4]))
        return unsafe[eid]
    add_component(target)
    original = set(events)
    hydrogens, handoffs = [], []
    # queue grows when a future consumer requires additional complete P/Q branches.
    cursor = 0
    while cursor < len(queue):
        eid = queue[cursor]
        cursor += 1
        for h in hydrogen_rows[eid]:
            status = h[-1]
            if h[3] and consumes_target(h[3]):
                status = 'NOT_READY_future_consumer_requires_selected_target_consumption'
            elif status == 'READY':
                consumer = event(h[3])
                for cid in json.loads(consumer[3]):
                    add_component(cid)
                handoffs.append((h[2], h[3]))
            hydrogens.append(dict(record=h, target_relative_status=status))
    # Coproduct presentations are not extra roots and must be added only after closure.
    for e in events.values():
        for cid in json.loads(e[3]):
            if cid not in components:
                components[cid] = component_rows[cid]
    require(all(not consumes_target(eid) for eid in events), 'extension consumed selected target')
    return events, components, roots, original, hydrogens, handoffs