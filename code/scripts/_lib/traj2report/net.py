"""Occurrence-ID NET contraction with dependency-convex groups, never formula merging."""
import json
from collections import defaultdict, deque

from .core import require


def exact_identity(row):
    """Canonical observed graph AND physical atoms/bonds, not formula equality."""
    from .core import graph_signature
    bonds = [tuple(map(int, b.split('-'))) for b in json.loads(row[3])]
    return (graph_signature(row[1])[1], tuple(sorted(json.loads(row[2]))),
            tuple(sorted((min(a, b), max(a, b), order) for a, b, order in bonds)))


def exact_return_aliases(components, before, after):
    """Only a whole-boundary bijection proves a full return; no partial erasure."""
    if len(before) != len(after):
        return None
    # Physical atom sets reject most changes cheaply before parsing bonds.
    supplied = {tuple(sorted(json.loads(components[c][2]))): c for c in before}
    if len(supplied) != len(before):
        return None
    aliases = {}
    for output in after:
        source = supplied.get(tuple(sorted(json.loads(components[output][2]))))
        if source is None or exact_identity(components[source]) != exact_identity(components[output]):
            return None
        aliases[output] = source
    return aliases if len(set(aliases.values())) == len(before) else None


def convex_groups(events, handoffs):
    """Endpoint contraction followed by quotient SCCs is the minimal convex closure."""
    parent = {e: e for e in events}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)
    for a, b in handoffs:
        require(a in events and b in events, 'handoff outside closure')
        union(a, b)
    graph, reverse = defaultdict(set), defaultdict(set)
    for eid, e in events.items():
        node = find(eid)
        graph[node]
        for p in json.loads(e[4]):
            require(p in events, 'missing NET precursor')
            src = find(p)
            if src != node:
                graph[src].add(node)
                reverse[node].add(src)
    seen, order = set(), []
    for node in list(graph):
        if node in seen:
            continue
        stack = [(node, False)]
        while stack:
            node, exiting = stack.pop()
            if exiting:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((n, False) for n in graph[node] if n not in seen)
    seen = set()
    for node in reversed(order):
        if node in seen:
            continue
        stack = [node]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            union(node, current)
            stack.extend(reverse[current] - seen)
    groups = defaultdict(list)
    for eid in sorted(events):
        groups[find(eid)].append(eid)
    # Explicitly verify acyclic quotient, equivalently dependency convexity.
    edges, indegree = defaultdict(set), dict.fromkeys(groups, 0)
    for eid, e in events.items():
        for p in json.loads(e[4]):
            a, b = find(p), find(eid)
            if a != b and b not in edges[a]:
                edges[a].add(b)
                indegree[b] += 1
    todo = deque(g for g in groups if indegree[g] == 0)
    ordered = []
    while todo:
        g = todo.popleft()
        ordered.append(groups[g])
        for child in sorted(edges[g]):
            indegree[child] -= 1
            if indegree[child] == 0:
                todo.append(child)
    require(len(ordered) == len(groups), 'nonconvex NET contraction')
    return ordered


def net_block(ids, events, target_event, components=None):
    before, after = set(), set()
    for eid in ids:
        before.update(json.loads(events[eid][2]))
        after.update(json.loads(events[eid][3]))
    internal = before & after
    result = dict(raw_events=ids, before=sorted(before-internal), after=sorted(after-internal),
                internal_occurrences=sorted(internal), raw_target_birth=target_event if target_event in ids else None,
                cancellation='identical component occurrence IDs only; no formula cancellation')
    if components is not None:
        from collections import Counter
        from .core import component, equation, formula_inventory
        sides = [[component(components[cid]) for cid in result[key]] for key in ('before','after')]
        atoms = [Counter(a for c in side for a in c['atoms']) for side in sides]
        elements = [sum((formula_inventory(c['formula']) for c in side), Counter()) for side in sides]
        require(atoms[0] == atoms[1] and elements[0] == elements[1], 'NET atom/element imbalance')
        result['formula_equation'] = equation(*sides)
        result['reaction_smiles'] = '>>'.join('.'.join(c['graph'] for c in side) for side in sides)
        result['smiles_meaning'] = 'observed boundary graphs; no inferred charges or electrons'
    return result