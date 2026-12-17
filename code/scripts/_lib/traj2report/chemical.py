"""Chemical-center classification, NOT complete preparation-graph equivalence.

All old banks are read-only. Atom histories are indexed once per run; full ancestor
forests are references, never expanded once per target. No persistence filtering.
"""
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from .core import TARGETS, component, digest, read_db, require
from .hydrogen_flow import FlowView, describe_transfer, validated_hflow
from .terminal import (check_seals, final_inventory, final_species, packed,
                       physical_hashes, signature, target_source_pattern)

SCHEMA = 'chemical-center-generation-v4-heavy-rings'
RULE = {
    'anchors': {'H2O': 'O', 'CO2': 'C', 'N2': 'both final N atoms', 'HCl': 'Cl'},
    'resolution': 'C/N: induced two-bond graph at skeleton-changing events (including H and orders); '
                  'O/Cl: one-bond anchor coordination; full two-bond ligand/carrier graphs are preparation variants. '
                  'Anchor ring sizes from the full heavy-atom bond graph (all non-H atoms, not truncated motifs); '
                  'H bridges remain in local motifs and H-flow issues/witnesses; actual H donor/recipient one-bond context retained',
    'generation_endpoint': 'first isolated product containing the selected skeleton anchors; '
                           'later destruction/reformation and H/O exchange are mandatory variants',
    'history': 'chronological loop erasure of identical projected chemical-center states, '
               'segmented at the last false-to-true N-N connection before first independent release, '
               'with no intervening N-N break; first encounters and failed attempts remain witnesses; '
               'no residence cutoff or irreversibility is asserted',
    'operators': 'actual before/after bond differences incident to skeleton anchors, plus '
                 'opening of anchor-containing heavy-atom rings and mandatory first product release (including ligand cleavage); '
                 'other ligand/cofactor changes are preparation variants. '
                 'Before-state C/N isomer snapshots are explicit, not inferred from the previous retained after-state',
    'equivalence': 'material/product, projected states and ordered operators only; '
                   'not time, atom IDs, seed, whole precursor graph or remote cofactor history',
    'sources': 'all final atoms independently retain initial component/role/unit; complete '
               'raw event prerequisite DAG and normalized preparation bank remain referenced',
    'limits': 'observed connectivity patterns, not elementary mechanisms, electron states, '
              'whole-molecule isomer equivalence or kinetically filtered reactions',
}


def bond_set(comps):
    return {(min(a, b), max(a, b), o) for c in comps for a, b, o in c['bonds']}


def adjacency(comps):
    result = {a: {} for c in comps for a in c['atoms']}
    for a, b, order in bond_set(comps):
        result[a][b] = order
        result[b][a] = order
    return result


def neighborhood(adj, anchors, radius):
    selected = set(anchors)
    for _ in range(radius):
        selected |= {b for a in selected for b in adj.get(a, {})}
    return selected


def rings(comps, symbols, anchors):
    """Full heavy-atom topology only; H bridges remain in all other evidence."""
    from rdkit import Chem
    found = []
    for c in comps:
        if not set(anchors).intersection(c['atoms']):
            continue
        atoms = [a for a in c['atoms'] if symbols[a] != 'H']
        index = {a: i for i, a in enumerate(atoms)}
        mol = Chem.RWMol()
        for a in atoms:
            mol.AddAtom(Chem.Atom(symbols[a]))  # topology only; valence is not inferred
        for a, b, _ in c['bonds']:
            if a in index and b in index:
                mol.AddBond(index[a], index[b], Chem.BondType.SINGLE)
        for ring in Chem.GetSymmSSSR(mol):
            cycle = tuple(atoms[i] for i in ring)
            if set(anchors).intersection(cycle):
                edges = {tuple(sorted((a, b))) for a, b in zip(cycle, cycle[1:] + cycle[:1])}
                found.append((cycle, edges))
    return found


def canonical_motif(adj, symbols, anchors, radius=2, ring_sizes=()):
    """Exact canonical induced local graph, NOT a hash/WL approximation."""
    from rdkit import Chem
    chosen = sorted(neighborhood(adj, anchors, radius))
    index = {a: i for i, a in enumerate(chosen)}
    mol = Chem.RWMol()
    for a in chosen:
        atom = Chem.Atom(symbols[a])
        atom.SetNoImplicit(True)
        if a in anchors:
            atom.SetAtomMapNum(1)  # both N anchors have identical colors
        mol.AddAtom(atom)
    orders = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for a in chosen:
        for b, order in adj.get(a, {}).items():
            if b in index and a < b:
                mol.AddBond(index[a], index[b], orders[order])
    return (Chem.MolToSmiles(mol, canonical=True), tuple(sorted(ring_sizes)))


def center_state(comps, symbols, anchors):
    adj = adjacency(comps)
    require(set(anchors) <= adj.keys(), 'missing skeleton anchor')
    rr = rings(comps, symbols, anchors)
    return canonical_motif(adj, symbols, anchors, ring_sizes=[len(r[0]) for r in rr])


def loop_erased(states, milestones=()):
    """Return kept state indexes; omitted edges remain in the occurrence witness.

    Milestones partition the erasure, so productive N-N connection cannot disappear in
    a later excursion. Equality here is projection equality, not physical return.
    """
    cuts = sorted({0, len(states) - 1, *milestones})
    keep = []
    for left, right in zip(cuts, cuts[1:]):
        stack, positions = [], {}
        # A protected ARRIVAL must retain its actual event, even when its after
        # state equals an earlier failed encounter. Erase only up to its before.
        protected_arrival = right in milestones
        for i in range(left, right + (not protected_arrival)):
            key = packed(states[i])
            if key in positions:
                pos = positions[key]
                for j in stack[pos + 1:]:
                    positions.pop(packed(states[j]))
                stack = stack[:pos + 1]
                # Keep the original arrival event; the next retained arrival
                # follows a (possibly later) equal-state departure. Its real
                # before/after bonds, not an invented shortcut, define the step.
            else:
                positions[key] = len(stack)
                stack.append(i)
        if protected_arrival:
            stack.append(right)
        keep.extend(stack if not keep else stack[1:])
    return keep or [len(states) - 1]


def nn_intervals(connected):
    """Occurrence intervals through first independent release, not residence filtering."""
    require(connected and connected[-1], 'first N2 release lacks selected N-N bond')
    starts = [i for i, present in enumerate(connected) if present and (i == 0 or not connected[i - 1])]
    failed = []
    for start in starts[:-1]:
        end = next(i for i in range(start + 1, len(connected)) if not connected[i])
        failed.append((start, end))
    return starts[0], starts[-1], failed


def local_h_status(issues):
    counts = Counter(kind for kind, _ in set(map(tuple, issues)))
    unknown, censored = counts['UNRESOLVED'], counts['CENSORED']
    multi = counts['MULTICENTER'] + counts['MULTICENTER_DIRECT']
    return dict(hflow_available=not unknown, recipient_known=not (unknown or censored),
                unique_H_site=not (unknown or censored or multi),
                local_censored=censored, local_unknown=unknown, local_multicenter=multi)


def actual_operators(before, after, symbols, anchors, hresolver=None, center_only=False):
    """Recompute differences from FULL actual bonds, never motif-node appearance."""
    require(Counter(a for c in before for a in c['atoms']) ==
            Counter(a for c in after for a in c['atoms']), 'missing final-H preparation or unbalanced event partners')
    ba, aa = adjacency(before), adjacency(after)
    bb, ab = bond_set(before), bond_set(after)
    near = neighborhood(ba, anchors, 1) | neighborhood(aa, anchors, 1)
    ring_edges = {edge for _, edges in rings(before, symbols, anchors) for edge in edges}
    changes, hflows, issues = [], [], []
    for action, bonds in (('break', bb - ab), ('form', ab - bb)):
        for a, b, order in sorted(bonds):
            ring_open = action == 'break' and (a, b) in ring_edges
            if center_only and not set((a, b)).intersection(anchors) and not ring_open:
                continue
            if not set((a, b)).intersection(near) and not ring_open:
                continue
            pair = '-'.join(sorted((symbols[a], symbols[b])))
            changes.append((action, pair, order, bool(set((a, b)).intersection(anchors)), ring_open))
            if 'H' not in (symbols[a], symbols[b]):
                continue
            h = a if symbols[a] == 'H' else b
            old, new = sorted(ba.get(h, {})), sorted(aa.get(h, {}))
            # A free-H boundary is resolved via its SAME-H occurrence evidence.
            evidence = hresolver(h, before, after) if hresolver and (not old or not new) else None
            if evidence:
                kind = evidence['classification']
                if kind in ('UNRESOLVED', 'CENSORED', 'MULTICENTER'):
                    issues.append((kind, evidence['component']))
                elif len(evidence.get('donor_neighbors', ())) != 1 or len(evidence.get('acceptor_neighbors', ())) != 1:
                    # Exact return proves compound identity, not a unique H site.
                    issues.append(('MULTICENTER', evidence['component']))
                donor_context = evidence.get('donor_context', ())
                recipient_context = evidence.get('recipient_context', ())
            else:
                kind = 'DIRECT_BOUND_TRANSFER' if old and new else 'UNRESOLVED'
                if kind == 'UNRESOLVED':
                    issues.append((kind, h))
                elif len(old) != 1 or len(new) != 1:
                    issues.append(('MULTICENTER_DIRECT', h))
                donor_context = tuple(sorted(canonical_motif(ba, symbols, (n,), 1)[0] for n in old))
                recipient_context = tuple(sorted(canonical_motif(aa, symbols, (n,), 1)[0] for n in new))
            # SIMPLE/COUPLED are provenance, not different chemical-center keys.
            hflows.append((action, pair, donor_context, recipient_context))
    return dict(changes=sorted(changes), hflows=sorted(set(hflows)), issues=sorted(set(issues)))


class CenterView:
    def __init__(self, db, symbols, finals, hbank):
        self.flow = FlowView(db)
        self.symbols, self.hbank = symbols, hbank
        self.sources = {r[0]: r[1:] for r in db.execute('select * from sources')}
        self.finals = finals
        selected = {a for cid in finals for a in self.flow.comp(cid)['atoms']
                    if symbols[a] != 'H'}
        self.histories = {a: [] for a in selected}
        # Parse each atom list just once, rather than one component scan per case.
        for cid, row in self.flow.rows.items():
            for a in selected.intersection(json.loads(row[2])):
                self.histories[a].append((row[5], cid))
        self.context = lru_cache(maxsize=131072)(self._context)
        self.hydrogen = lru_cache(maxsize=65536)(self._hydrogen)

    def _context(self, cids, anchors):
        return center_state([self.flow.comp(c) for c in cids], self.symbols, anchors)

    def generation_state(self, cids, anchors):
        full = self.context(cids, anchors)
        if self.symbols[anchors[0]] in ('C', 'N'):
            return full
        comps = [self.flow.comp(c) for c in cids]
        return canonical_motif(adjacency(comps), self.symbols, anchors, 1, full[1])

    def _hydrogen(self, cid):
        row = self.hbank.execute('select evidence from hydrogen_flow where component=?', (cid,)).fetchone()
        require(row is not None, 'missing same-H flow evidence')
        e = json.loads(row[0])
        # The bank has been exhaustively recomputed. Recheck relevant compound
        # endpoints against actual bonds here (full describe_transfer on validation).
        donor = self.flow.comp(e['donor'])
        require(e['atom'] in donor['atoms'], 'fake H donor')
        adj = adjacency([donor])
        require(sorted(adj[e['atom']]) == e['donor_neighbors'], 'fake donor H bonds')
        e['donor_context'] = tuple(sorted(canonical_motif(adj, self.symbols, (a,), 1)[0]
                                         for a in e['donor_neighbors']))
        e['recipient_context'] = ()
        if e.get('product'):
            product = self.flow.comp(e['product'])
            adj = adjacency([product])
            require(sorted(adj[e['atom']]) == e['acceptor_neighbors'], 'fake recipient H bonds')
            e['recipient_context'] = tuple(sorted(canonical_motif(adj, self.symbols, (a,), 1)[0]
                                                 for a in e['acceptor_neighbors']))
        return e

    def hresolver(self, atom, before, after):
        free = [c for c in before + after if c['atoms'] == (atom,) and c['formula'] == 'H']
        require(len(free) == 1, 'nonunique free-H boundary')
        return self.hydrogen(free[0]['id'])

    def trace(self, anchors):
        """Merge at most two indexed anchor paths; every touching event is a witness."""
        by_event = defaultdict(dict)
        for a in anchors:
            for eid, cid in self.histories[a]:
                by_event[eid][a] = cid
        current, trace = {}, []
        for eid, replacements in sorted(by_event.items()):
            previous = tuple(sorted(set(current.values())))
            current.update(replacements)
            require(set(current) == set(anchors), 'incomplete anchor state')
            after = tuple(sorted(set(current.values())))
            trace.append((eid, previous, after))
        return trace

    def case(self, cid, old_route):
        final = self.flow.comp(cid)
        formula = final['formula']
        element = {'H2O': 'O', 'CO2': 'C', 'HCl': 'Cl', 'N2': 'N'}[formula]
        anchors = tuple(sorted(a for a in final['atoms'] if self.symbols[a] == element))
        trace = self.trace(anchors)
        require(trace[-1][2] == (cid,), 'wrong final case/anchor history')
        first = next((i for i, (_, _, cs) in enumerate(trace)
                      if len(cs) == 1 and self.flow.comp(cs[0])['formula'] == formula), None)
        require(first is not None, 'missing first generation')
        full_states = [self.context(cs, anchors) for _, _, cs in trace[:first + 1]]
        eligible = [0]
        for i in range(1, first + 1):
            old = bond_set([self.flow.comp(c) for c in trace[i - 1][2]])
            new = bond_set([self.flow.comp(c) for c in trace[i][2]])
            if any(set((a, b)).intersection(anchors) for a, b, _ in old ^ new) or full_states[i - 1][1] != full_states[i][1]:
                eligible.append(i)
        # E.g. C already has two O neighbors, but breaking an O-Cl ligand
        # attachment is the event that actually releases CO2. Never drop it.
        if first not in eligible:
            eligible.append(first)
        states = [self.generation_state(trace[i][2], anchors) for i in eligible]
        nn_first = nn_productive = None
        failed_nn = []
        if formula == 'N2':
            connected = [any(set((a, b)) == set(anchors) for c in cs
                             for a, b, _ in self.flow.comp(c)['bonds'])
                         for _, _, cs in trace[:first + 1]]
            nn_first, nn_productive, failed_nn = nn_intervals(connected)
        milestone = (() if nn_productive is None or nn_productive == first
                     else (eligible.index(nn_productive),))
        keep_positions = (loop_erased(states[:-1], milestone) + [len(states) - 1]
                  if len(states) > 1 else [0])
        kept = [eligible[i] for i in keep_positions]
        transitions, used_h, local_issues = [], set(), []
        for prev, index in zip(kept, kept[1:]):
            # An erased excursion ends immediately before this actual event.
            eid, _, _ = trace[index]
            event = self.flow.events[eid]
            before = [self.flow.comp(c) for c in event['before']]
            after = [self.flow.comp(c) for c in event['after']]
            # Include the other N anchor's unchanged component, if separate.
            previous_cs = trace[index - 1][2]
            unchanged = [self.flow.comp(c) for c in previous_cs if c not in event['before']]
            operator = actual_operators(before + unchanged, after + unchanged, self.symbols, anchors,
                                        self.hresolver, center_only=index != first)
            transitions.append(dict(event=eid, state_index=index, previous_kept=prev, operator=operator,
                before_state=self.generation_state(trace[index - 1][2], anchors),
                full_before_context=full_states[index - 1], full_after_context=full_states[index]))
            local_issues.extend(operator['issues'])
            for c in before + after:
                if c['formula'] == 'H':
                    used_h.add(c['id'])
        key = dict(material=old_route['material'], product=formula,
                   states=[states[i] for i in keep_positions],
                   before_states=[t['before_state'] for t in transitions],
                   operators=[{k: t['operator'][k] for k in ('changes', 'hflows')} for t in transitions],
                   nn_milestone=None if nn_productive is None else self.generation_state(trace[nn_productive][2], anchors))
        origins = [dict(atom=a, element=self.symbols[a], initial_component=self.sources[a][0],
                        role=self.sources[a][1], unit=self.sources[a][2]) for a in final['atoms']]
        # Final H supplier witness: walk just this SAME atom backwards through
        # immediate component parents, not a target's million-event ancestor tree.
        final_h = []
        for a in final['atoms']:
            if self.symbols[a] != 'H':
                continue
            current, chain = final, []
            while current['producer']:
                eid = current['producer']
                before = [self.flow.comp(c) for c in self.flow.events[eid]['before']]
                donor = [c for c in before if a in c['atoms']]
                require(len(donor) == 1, 'missing final-H preparation branch')
                chain.append((eid, donor[0]['id'], current['id']))
                current = donor[0]
            require(current['id'] == self.sources[a][0], 'final-H source root mismatch')
            final_h.append(dict(atom=a, initial_component=current['id'], chain=chain))
        used = {t['state_index'] for t in transitions}
        witness = [dict(event=e, before=list(b), after=list(a), disposition=(
            'initial' if not e else 'generation_step' if i in used else
            'post_generation_exchange_or_reformation' if i > first else
            'ligand_or_cofactor_preparation' if i not in eligible else 'projected_excursion_or_side_variation'))
            for i, (e, b, a) in enumerate(trace)]
        post = trace[first + 1:]
        return dict(component=cid, formula=formula, anchors=anchors, mainline='M' + signature(key)[:20],
                    key=key, first_generation_component=trace[first][2][0], first_generation_event=trace[first][0],
                    first_nn_event=None if nn_first is None else trace[nn_first][0],
                    productive_nn_event=None if nn_productive is None else trace[nn_productive][0],
                    first_encounter=None if nn_first is None else dict(event=trace[nn_first][0],
                        state=self.generation_state(trace[nn_first][2], anchors), trace_index=nn_first),
                    failed_nn_attempts=[dict(formation_event=trace[a][0], break_event=trace[b][0],
                        start_trace_index=a, break_trace_index=b,
                        witness_events=[trace[i][0] for i in range(a, b + 1)]) for a, b in failed_nn],
                    final_birth=final['producer'], first_generation_trace_index=first,
                    kept_state_indexes=kept, transitions=transitions, witness=witness,
                    final_origins=origins, final_h_sources=final_h,
                    source_partition=target_source_pattern(self.flow.rows[cid], self.sources, self.symbols),
                    preparation_route=old_route['route'], preparation_component=cid,
                    normalized_state=old_route['state_component'], preparation_block=old_route['block'],
                    source_dag_root=final['producer'], required_branch_policy='ALL source events.parents recursively; no pruning',
                    local_h_occurrences=sorted(used_h), local_issues=sorted(set(map(tuple, local_issues))),
                    source_trace_verified=True, **local_h_status(local_issues),
                    post_generation_events=len(post),
                    post_generation_nonproduct_states=sum(len(cs) != 1 or self.flow.comp(cs[0])['formula'] != formula
                                                         for _, _, cs in post),
                    physical_events_deleted=0)


def route_members(directory):
    members = defaultdict(dict)
    with open(directory / 'routes.jsonl') as stream:
        for line in stream:
            route = json.loads(line)
            for m in route['members']:
                require(m['component'] not in members[m['run']], 'duplicate historical final member')
                members[m['run']][m['component']] = {k: m[k] for k in
                    ('route', 'material', 'formula', 'state_component', 'block')}
    return dict(members)


def run_one(record, cfg, root, members, validate=False, rebuild=False):
    from .cli import typing
    root = Path(root)
    database = root / 'runtime' / (record['id'] + '.sqlite')
    output = root / 'runtime/chemical' / (record['id'] + '.generation.sqlite')
    hbinding = validated_hflow(root, record['id'])
    hpath = Path(hbinding['path'])
    before_hash = physical_hashes(database, record['path'])
    require(validate or rebuild or not output.exists(), 'derived generation bank already exists')
    print(f'{record["id"]}: {"validate" if validate else "build"} chemical centers / sealed sources', flush=True)
    with read_db(database) as db, read_db(hpath) as hb:
        seals = check_seals(db, record, cfg)
        raw_components = {r[0]: r for r in db.execute('select * from components')}
        raw_events = {r[0]: r for r in db.execute('select * from events')}
        finals, _, _ = final_inventory(raw_components, raw_events, cfg['frames'])
        require(set(finals) == set(members), 'wrong final case set')
        counts = {f: sum(raw_components[c][4] == f for c in finals) for f in TARGETS}
        require(counts == final_species(record['species'], cfg['frames'], cfg['steps_per_frame']),
                'last species stock mismatch')
        del raw_components, raw_events
        view = CenterView(db, typing(record, cfg['elements_by_lammps_type']), finals, hb)
        parents = Counter((view.sources[json.loads(r[2])[0]][1], r[4], r[1])
                  for r in view.flow.rows.values() if not r[5])
        if not validate:
            # Only our incomplete derived output may be restarted; never sources.
            partial = output.with_suffix('.partial')
            if partial.exists():
                with read_db(partial) as interrupted:
                    require(dict(interrupted.execute('select * from metadata')).get('state') != 'complete',
                            'completed partial requires inspection')
                partial.unlink()
        out = (sqlite3.connect(output.resolve().as_uri() + '?mode=ro', uri=True) if validate
               else sqlite3.connect(output.with_suffix('.partial')))
        try:
            if not validate:
                out.executescript('CREATE TABLE cases(component INTEGER PRIMARY KEY, mainline TEXT, '
                                  'preparation_route TEXT, evidence TEXT); '
                                  'CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);')
            summaries, replayed_h = [], set()
            for number, cid in enumerate(finals, 1):
                result = view.case(cid, members[cid])
                encoded = packed(result)
                row = (cid, result['mainline'], result['preparation_route'], encoded)
                if validate:
                    require(out.execute('select * from cases where component=?', (cid,)).fetchone() == row,
                            f'actual mapping/center replay mismatch {cid}')
                    for h in set(result['local_h_occurrences']) - replayed_h:
                        actual = describe_transfer(view.flow, h)
                        saved = json.loads(hb.execute('select evidence from hydrogen_flow where component=?', (h,)).fetchone()[0])
                        saved.pop('lifetime_fs', None)
                        require(packed(actual) == packed(saved), 'local SAME-H flow recomputation mismatch')
                        replayed_h.add(h)
                else:
                    out.execute('insert into cases values(?,?,?,?)', row)
                summaries.append({k: result[k] for k in ('component', 'formula', 'mainline', 'preparation_route',
                    'key', 'source_partition', 'source_trace_verified', 'hflow_available', 'recipient_known',
                    'unique_H_site', 'local_censored', 'local_unknown', 'local_multicenter', 'local_issues',
                    'post_generation_events', 'post_generation_nonproduct_states')})
                if number % 250 == 0:
                    print(f'{record["id"]}: {number}/{len(finals)} centers {"replayed" if validate else "mapped"}', flush=True)
            if validate:
                require(out.execute('select count(*) from cases').fetchone()[0] == len(finals), 'extra final cases')
                metadata = dict(out.execute('select * from metadata'))
                require(metadata.get('schema') == SCHEMA and metadata.get('rule') == packed(RULE),
                        'generation ring definition changed; rebuild required')
                require(dict(out.execute('select * from metadata')).get('hflow_binding') == packed(hbinding),
                        'generation H flow binding changed')
            else:
                out.executemany('insert into metadata values(?,?)', [
                    ('schema', SCHEMA), ('rule', packed(RULE)), ('source', str(database)),
                    ('hflow', str(hpath)), ('hflow_binding', packed(hbinding)),
                    ('source_seals', packed(seals)), ('record', packed(record)),
                    ('config', packed(cfg)), ('state', 'complete')])
                out.commit()
            require(out.execute('pragma integrity_check').fetchone()[0] == 'ok', 'center bank integrity failure')
        finally:
            out.close()
    if not validate:
        # This is the new generation bank only, never a historical v2 source.
        require(rebuild or not output.exists(), 'refuse accidental overwrite')
        output.with_suffix('.partial').rename(output)
    require(physical_hashes(database, record['path']) == before_hash, 'source bytes changed')
    require(validated_hflow(root, record['id']) == hbinding, 'H flow bank changed during classification')
    return dict(run=record['id'], material=record['material'], counts=counts, cases=summaries,
                initial_parent_identities=[dict(role=role, formula=formula, smiles=graph, count=count)
                                           for (role, formula, graph), count in sorted(parents.items())],
                source_seals=seals, source_files=before_hash, final_species_match=True,
                local_h_independently_recomputed=len(replayed_h), output=str(output), output_sha256=digest(output))


def protected_files(root):
    """Snapshot CURRENT user files, not an assumed historical export.audit hash."""
    ha = json.loads((root / 'chemical/hydrogen_flow.audit.json').read_text())
    paths = {Path(p) for p in ha['protected_files_sha256'] if Path(p).exists()}
    paths.discard(root / 'README.md')
    # Paths may have the /aisi-nas alias. Never include the report to be replaced.
    paths = {p for p in paths if not p.samefile(root / 'README.md')}
    paths.update(root / name for name in ('export.audit.json', 'terminal.audit.json', 'terminal.validation.json'))
    paths.update(Path(r['output']) for r in ha['runs'])
    paths.update(root / 'chemical' / name for name in ('hydrogen_flow.audit.json', 'hydrogen_flow.validation.json'))
    return {str(p): digest(p) for p in sorted(paths)}


def run_chemical(args):
    from .cli import atomic_json, manifest
    from .chemical_report import write_reports
    root = Path(args.output_root).resolve()
    directory = root / 'chemical'
    directory.mkdir(exist_ok=True)
    (root / 'runtime/chemical').mkdir(exist_ok=True)
    validate = args.command == 'chemical-validate'
    cfg = manifest(args.input_manifest)
    snapshot = directory / 'protected-inputs.json'
    if snapshot.exists():
        protected = json.loads(snapshot.read_text())
        require(all(digest(p) == h for p, h in protected.items()), 'protected input changed')
    else:
        require(not validate, 'missing build snapshot')
        protected = protected_files(root)
        atomic_json(snapshot, protected)
    members = route_members(root / 'runtime/terminal')
    require(set(members) == {r['id'] for r in cfg['inputs']}, 'run coverage mismatch')
    jobs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in cfg['inputs']:
            output = root / 'runtime/chemical' / (record['id'] + '.generation.sqlite')
            rebuild = getattr(args, 'rebuild', False)
            require(validate or rebuild or not output.exists(), 'center output exists; validate or explicitly --rebuild derived banks')
            jobs.append(pool.submit(run_one, record, cfg, root, members[record['id']], validate, rebuild))
        results = [j.result() for j in jobs]
    require(all(digest(p) == h for p, h in protected.items()), 'protected historical/user bytes changed')
    result = write_reports(root, results, validate)
    result.update(schema=SCHEMA, rule=RULE, manifest_sha256=digest(args.input_manifest),
                  protected_files_byte_exact=True, protected_file_count=len(protected),
                  source_hashes_unchanged=True, all_final_members_assigned=True,
                  runs=[{k: v for k, v in r.items() if k != 'cases'} for r in results])
    result['code_sha256'] = {str(p): digest(p) for p in Path(__file__).parent.glob('chemical*.py')}
    atomic_json(directory / ('validation.json' if validate else 'summary.json'), result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('runs', 'rule', 'groups')}, ensure_ascii=False), flush=True)