"""Final inventory and chemically canonical NET preparation routes.

Digests are ONLY necessary-condition buckets. Multi-member classes are checked
by exact canonical colored directed graphs, including physical DAG sharing.
No per-terminal ancestor expansion is used in inventory/signature construction.
"""
import csv
import hashlib
import json
import os
import sqlite3
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from tqdm import tqdm

from .core import (TARGETS, component, counterpart, derived_hash, digest,
                   graph_signature, immutable_hash, neighbors, read_db, require,
                   table_hash)
from .net import convex_groups, net_block, exact_identity, exact_return_aliases

EQUIVALENCE = (
    'Exact colored directed-graph isomorphism of the COMPLETE NET preparation DAG. '
    'Each NET block is ONE step with all before/after canonical component graphs; '
    'distinct component vertices preserve stoichiometric multiplicity, coproducts, '
    'shared preparations and initial root supply. Initial vertices carry A/X/'
    'initial_stock/K role and canonical chemical graph. The selected final product '
    'vertex is marked. Its source partition is an additional invariant: an unordered '
    'multiset of (root role, element counts contributed to target) per distinct root, '
    'without unit labels or attachment to arbitrary physical roots. No other '
    'source-atom incidence is a route color. Atom IDs, time, seed, NET internal '
    'raw steps, H cycles, durations, trace order and H readiness are provenance ONLY. '
    'Before comparison, only whole NET boundaries with identical multisets of '
    'canonical graph, exact atom IDs and canonical bond endpoints/orders are '
    'removed, with outputs aliased to their supplied identical states. All other '
    'preparation NETs remain explicit; formula/graph equality alone never erases '
    'atom exchange or bond changes. Raw final occurrence/birth and exact-return '
    'proofs remain provenance, not the normalized state producer. NOT_READY flags '
    'are retained per member and conservatively aggregated per class. This is '
    'observed chemical NET-route equivalence, not elementary-mechanism equivalence.'
)


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def signature(value):
    return hashlib.sha256(packed(value).encode()).hexdigest()


def final_inventory(components, events, frames):
    """One consumer/live-inventory pass; no target-dependent SQL scans."""
    live = {cid for cid, c in components.items() if c[5] == 0}
    consumed = {}
    last_frame = 0
    for eid, frame, before, after, parents, _ in events.values():
        before, after, parents = map(json.loads, (before, after, parents))
        require(last_frame <= frame < frames, 'event frame/order mismatch')
        require(len(set(before)) == len(before) and set(before) <= live,
                'missing or multiply consumed component')
        require(set(parents) == {components[c][5] for c in before if components[c][5]},
                'wrong precursor dependencies')
        require(all(p < eid for p in parents), 'non-topological event IDs')
        for cid in after:
            require(cid not in live and components[cid][5:7] == (eid, frame),
                    'wrong component birth')
        require(len(set(after)) == len(after), 'duplicate birth')
        consumed.update((cid, eid) for cid in before)
        live.difference_update(before)
        live.update(after)
        last_frame = frame
    require(live | consumed.keys() == components.keys(), 'unlinked components')
    selected = sorted(cid for cid in live if components[cid][4] in TARGETS)
    require(set(selected) == {cid for cid, c in components.items()
                             if c[4] in TARGETS and cid not in consumed},
            'final target consumer/live disagreement')
    return selected, consumed, live


def final_species(path, frames, steps_per_frame):
    """Independently count the canonical FINAL species line, not entry totals."""
    from .core import formula_inventory
    last, count = None, 0
    with open(path) as stream:
        for count, last in enumerate(stream, 1):
            pass
    require(count == frames, 'canonical species frame count')
    prefix, body = last.split(':', 1)
    require(int(prefix.split()[1]) == (frames - 1) * steps_per_frame,
            'canonical final species timestep')
    tokens, counts = body.split(), Counter()
    require(len(tokens) % 2 == 0, 'canonical species pairs')
    wanted = {f: formula_inventory(f) for f in TARGETS}
    for graph, number in zip(tokens[::2], tokens[1::2]):
        inventory, _ = graph_signature(graph)
        for formula, elements in wanted.items():
            if inventory == elements:
                counts[formula] += int(number)
    return {f: counts[f] for f in TARGETS}


def verify_hydrogen(db, components, events, consumed, step_fs, frames):
    """Recheck every SAME-H donor, residual, recipient and status; no lifetime gate."""
    pairs, status, by_provider = [], Counter(), defaultdict(list)
    for row in db.execute('select * from hydrogen order by component'):
        cid, h, p, q, lifetime, donor, residuals, product, acceptors, ns, state = row
        c = component(components[cid])
        require(c['formula'] == 'H' and c['atoms'] == (h,) and not c['bonds'], 'not isolated H')
        require(c['producer'] == p and consumed.get(cid) == q, 'wrong H provider/consumer')
        before = [component(components[i]) for i in json.loads(events[p][2])]
        after = [component(components[i]) for i in json.loads(events[p][3])]
        donors = [x for x in before if h in x['atoms']]
        require(len(donors) == 1 and donors[0]['id'] == donor, 'wrong original HX donor')
        xs, dn = counterpart(donors[0], h, after), neighbors(donors[0], h)
        require(xs == json.loads(residuals), 'wrong donor residual')
        if q is None:
            expected, an = 'NOT_READY_censored', []
            require(product is None and json.loads(acceptors) == [], 'censored H recipient')
            end = frames - 1
        else:
            qb = [component(components[i]) for i in json.loads(events[q][2])]
            qa = [component(components[i]) for i in json.loads(events[q][3])]
            recipients = [x for x in qa if h in x['atoms']]
            require(len(recipients) == 1 and recipients[0]['id'] == product, 'wrong actual BH recipient')
            bs, an = counterpart(recipients[0], h, qb), neighbors(recipients[0], h)
            require(bs == json.loads(acceptors), 'wrong B acceptor')
            ready = len(xs) == len(bs) == len(dn) == len(an) == 1
            expected = 'READY' if ready else 'NOT_READY_ambiguous_counterpart'
            end = events[q][1]
            if ready:
                pairs.append((p, q))
        require(json.loads(ns) == [dn, an] and expected == state, 'H counterpart/status mismatch')
        require(lifetime == (end - events[p][1]) * step_fs, 'H lifetime provenance mismatch')
        status[state] += 1
        by_provider[p].append(state)
    require(sum(status.values()) == sum(c[4] == 'H' for c in components.values()), 'H index coverage')
    return pairs, status, by_provider


def physical_hashes(database, source):
    """Read-only files, including WAL; never checkpoint a historical runtime DB."""
    paths = [Path(database), Path(str(database) + '-wal'), Path(source)]
    # SQLite may create an empty WAL on opening a checkpointed WAL-mode DB ro.
    # Empty/nonexistent WALs both contain no input bytes; nonempty WALs are sealed.
    return {str(p): digest(p) for p in paths if p.exists() and (not p.name.endswith('-wal') or p.stat().st_size)}


def check_seals(db, record, cfg):
    from .cli import input_identity
    done = dict(db.execute('select key,value from completion'))
    require(done.get('state') == 'complete' and done.get('integrity_version') == '2',
            'terminal routes require already validated sealed v2 runtime DAGs')
    require(table_hash(db) == done['table_sha256'], 'copied source tables changed')
    require(derived_hash(db) == done['derived_sha256'], 'derived H/target evidence changed')
    require(immutable_hash(record['path']) == done['source_sha256'], 'original source changed')
    require(json.loads(done['input_record']) == record and json.loads(done['input_config']) == cfg,
            'manifest differs from sealed input identity')
    # Bind current raw typing/MD evidence once per preparation/resume or audit,
    # not per candidate; inputs remain read-only throughout the run.
    identity, _ = input_identity(record, cfg, db)
    require(identity == done['input_identity_sha256'], 'effective input identity changed')
    return {k: done[k] for k in ('integrity_version', 'table_sha256', 'derived_sha256',
                                'source_sha256', 'input_identity_sha256')}


def prepare_run(record, cfg, runtime, output):
    """One source/consumer pass, one H contraction, one topological signature DP."""
    from .cli import typing
    started = time.time()
    database = runtime / (record['id'] + '.sqlite')
    bank = output / (record['id'] + '.sqlite')
    partial = bank.with_suffix('.sqlite.partial')
    require(not bank.exists() and not partial.exists(), 'terminal bank already exists; use a new output directory')
    before_hashes = physical_hashes(database, record['path'])
    print(f'{record["id"]}: verify sealed tables', flush=True)
    with read_db(database) as db:
        db.execute('begin')
        seals = check_seals(db, record, cfg)
        components = {r[0]: r for r in db.execute('select * from components order by id')}
        events = {r[0]: r for r in db.execute('select * from events order by id')}
        sources = {r[0]: r[1:] for r in db.execute('select * from sources order by atom')}
        selected, consumed, live = final_inventory(components, events, cfg['frames'])
        counts = {f: sum(components[c][4] == f for c in selected) for f in TARGETS}
        require('species' in record, 'canonical final species sidecar required')
        species_hash = digest(record['species'])
        independent = final_species(record['species'], cfg['frames'], cfg['steps_per_frame'])
        require(counts == independent, 'terminal inventory differs from canonical FINAL frame')
        print(f'{record["id"]}: terminal {counts}; verify same-H', flush=True)
        handoffs, hstatus, h_by_provider = verify_hydrogen(
            db, components, events, consumed, cfg['step_fs'], cfg['frames'])
    del consumed, live
    groups = convex_groups(events, handoffs)
    require(sum(map(len, groups)) == len(events), 'NET partition coverage')
    symbols = typing(record, cfg['elements_by_lammps_type'])
    require(set(symbols) == set(sources), 'initial atom/source coverage')
    roots = sorted(cid for cid, c in components.items() if not c[5])
    root_bits = {cid: 1 << i for i, cid in enumerate(roots)}
    root_roles = {cid: sources[json.loads(components[cid][2])[0]][1] for cid in roots}
    labels = {}
    for cid, c in components.items():
        origin = defaultdict(Counter)
        for atom in json.loads(c[2]):
            origin[sources[atom][0]][symbols[atom]] += 1
        pattern = sorted((root_roles[r], sorted(elements.items())) for r, elements in origin.items())
        labels[cid] = (c[4], graph_signature(c[1])[1], pattern)
    raw_signatures = {0: ''}
    for eid, _, bids, aids, _, _ in events.values():
        raw_signatures[eid] = signature((
            sorted(packed((labels[c], raw_signatures[components[c][5]])) for c in json.loads(bids)),
            sorted(packed(labels[c]) for c in json.loads(aids)), sorted(h_by_provider[eid])))
    component_blocks = dict.fromkeys(roots, 0)
    block_signatures, closure_roots, unresolved = {0: ''}, {0: 0}, {0: False}
    cases = []
    print(f'{record["id"]}: write {len(groups)} shared NET recipes', flush=True)
    with sqlite3.connect(partial) as out:
        out.executescript('''
            CREATE TABLE blocks(id INTEGER PRIMARY KEY, raw_events TEXT, before_ids TEXT,
                after_ids TEXT, parents TEXT, preparations TEXT, formula TEXT, smiles TEXT,
                not_ready INTEGER, signature TEXT);
            CREATE TABLE roots(id INTEGER PRIMARY KEY, role TEXT, formula TEXT, smiles TEXT);
            CREATE TABLE cases(component INTEGER PRIMARY KEY, formula TEXT, birth INTEGER,
                born_frame INTEGER, kind TEXT, block INTEGER, signature TEXT, roots TEXT,
                not_ready INTEGER);
            CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT);
        ''')
        for cid in roots:
            c = components[cid]
            role = sources[json.loads(c[2])[0]][1]
            out.execute('insert into roots values(?,?,?,?)', (cid, role, c[4], c[1]))
        for bid, group in enumerate(groups, 1):
            block = net_block(group, events, None, components)
            preparations = [(c, component_blocks[c]) for c in block['before']]
            parents = sorted({p for _, p in preparations if p})
            root_mask = 0
            for cid, parent in preparations:
                root_mask |= closure_roots[parent] if parent else root_bits[cid]
            bad = any(s != 'READY' for e in group for s in h_by_provider[e]) or any(unresolved[p] for p in parents)
            key = signature((sorted(raw_signatures[e] for e in group),
                             sorted(packed((labels[c], block_signatures[p])) for c, p in preparations),
                             sorted(packed(labels[c]) for c in block['after'])))
            block_signatures[bid], closure_roots[bid], unresolved[bid] = key, root_mask, bad
            for cid in block['after']:
                component_blocks[cid] = bid
            out.execute('insert into blocks values(?,?,?,?,?,?,?,?,?,?)', (
                bid, packed(group), packed(block['before']), packed(block['after']),
                packed(parents), packed(preparations), block['formula_equation'],
                block['reaction_smiles'], bad, key))
        for cid in selected:
            c = components[cid]
            require(cid in component_blocks, 'H condensation erased final component')
            bid = component_blocks[cid]
            mask = closure_roots[bid] if bid else root_bits[cid]
            initial_roots = [r for r in roots if mask & root_bits[r]]
            require(all(sources[a][0] in initial_roots for a in json.loads(c[2])), 'target source closure')
            key = signature((labels[cid], block_signatures[bid], raw_signatures[c[5]]))
            case = dict(run=record['id'], material=record['material'], seed=record['seed'],
                        component=cid, formula=c[4], birth=c[5], born_frame=c[6],
                        kind='newly_formed' if c[5] else 'surviving_initial_stock',
                        block=bid, signature=key, roots=initial_roots, not_ready=bool(unresolved[bid]))
            cases.append(case)
            out.execute('insert into cases values(?,?,?,?,?,?,?,?,?)',
                        (cid, c[4], c[5], c[6], case['kind'], bid, key, packed(initial_roots), case['not_ready']))
        out.executemany('insert into metadata values(?,?)', [
            ('source_database', str(database)), ('record', packed(record)),
            ('seals', packed(seals)), ('equivalence', EQUIVALENCE)])
    require(physical_hashes(database, record['path']) == before_hashes, 'input bytes changed')
    require(digest(record['species']) == species_hash, 'canonical species changed')
    os.replace(partial, bank)
    return dict(run=record['id'], material=record['material'], counts=counts, cases=cases,
                final_frame=cfg['frames'] - 1, final_time_fs=(cfg['frames'] - 1) * cfg['step_fs'],
                species_final=independent, species_sha256=species_hash, seals=seals,
                input_file_sha256=before_hashes, input_bytes_unchanged=True,
                hydrogen=dict(hstatus), h_pairs_contracted=len(handoffs),
                raw_events=len(events), net_blocks=len(groups), largest_net_block=max(map(len, groups), default=0),
                source_closure_verified=True, terminal_preserved=True,
                elapsed_seconds=time.time() - started)


def ancestor_blocks(bank, root):
    """Used once per candidate comparison or explicitly requested route export."""
    parents = {r[0]: json.loads(r[1]) for r in bank.execute('select id,parents from blocks')}
    seen, todo = set(), [root] if root else []
    while todo:
        bid = todo.pop()
        if bid not in seen:
            seen.add(bid)
            todo.extend(parents[bid])
    return seen


def resume_run(record, cfg, runtime, directory, previous=None):
    """Reuse only a completed preparation bank, never a .partial or source write.

    Full independent bank replay still runs before the delivery is approved.
    A missing prior result (interrupted parent process) is reconstructed from
    sealed input metadata; it is not mistaken for a successful previous audit.
    """
    database = runtime / (record['id'] + '.sqlite')
    before_hashes = physical_hashes(database, record['path'])
    if previous:
        require(before_hashes == previous['input_file_sha256'], 'checkpoint source bytes changed')
    with read_db(database) as db:
        seals = check_seals(db, record, cfg)
        summary = json.loads(dict(db.execute('select * from completion'))['summary'])
    with read_db(directory / (record['id'] + '.sqlite')) as bank:
        md = dict(bank.execute('select * from metadata'))
        require(json.loads(md['record']) == record and json.loads(md['seals']) == seals,
                'checkpoint provenance differs from sealed input')
        require(Path(md['source_database']).resolve() == database.resolve(), 'wrong checkpoint database')
        cases = []
        for cid, formula, birth, frame, kind, block, key, roots, bad in bank.execute('select * from cases order by component'):
            cases.append(dict(run=record['id'], material=record['material'], seed=record['seed'], component=cid,
                              formula=formula, birth=birth, born_frame=frame, kind=kind, block=block,
                              signature=key, roots=json.loads(roots), not_ready=bool(bad)))
        nblocks, nevents, largest = bank.execute(
            'select count(*),sum(json_array_length(raw_events)),max(json_array_length(raw_events)) from blocks').fetchone()
    counts = {f: sum(c['formula'] == f for c in cases) for f in TARGETS}
    independent = final_species(record['species'], cfg['frames'], cfg['steps_per_frame'])
    require(counts == independent, 'checkpoint terminal counts differ from canonical last frame')
    require(nevents == summary['events'], 'checkpoint event coverage count')
    require(physical_hashes(database, record['path']) == before_hashes, 'source bytes changed during resume')
    return dict(run=record['id'], material=record['material'], counts=counts, cases=cases,
                final_frame=cfg['frames'] - 1, final_time_fs=(cfg['frames'] - 1) * cfg['step_fs'],
                species_final=independent, species_sha256=digest(record['species']), seals=seals,
                input_file_sha256=before_hashes, input_bytes_unchanged=True,
                hydrogen=summary['hydrogen'], h_pairs_contracted=summary['hydrogen'].get('READY', 0),
                raw_events=nevents, net_blocks=nblocks, largest_net_block=largest,
                preparation_checkpoint_reused=True, independent_bank_validation_required=True)


def target_source_pattern(row, sources, symbols):
    """Selected-target same/different A/X partition; no arbitrary source labels."""
    origins = defaultdict(Counter)
    for atom in json.loads(row[2]):
        root, role = sources[atom][:2]
        origins[root, role][symbols[atom]] += 1
    return sorted((role, sorted(elements.items())) for (_, role), elements in origins.items())


def bank_path(directory, run):
    normalized = directory / 'normalized' / (run + '.sqlite')
    return normalized if normalized.exists() else directory / (run + '.sqlite')


def state_component(case):
    return case.get('state_component', case['component'])


def normalized_cases(raw_cases, bank):
    """Recover both raw-final provenance and the independently replayed view state."""
    md = dict(bank.execute('select * from metadata'))
    aliases = {r[0]: r[1:] for r in bank.execute('select * from aliases')}
    rows = {r[0]: r for r in bank.execute('select * from cases')}
    cases = []
    with read_db(md['source_database']) as source:
        for old in raw_cases:
            cid = old['component']
            row = rows[cid]
            chain, cursor, seen = [], cid, set()
            while cursor in aliases:
                require(cursor not in seen, 'cyclic/reversed output alias')
                seen.add(cursor)
                supplied, _, bid = aliases[cursor]
                chain.append(bid)
                cursor = supplied
            state = aliases[cid][1] if cid in aliases else cid
            require(cursor == state, 'alias chain disagrees with state')
            birth, frame = source.execute('select producer,born_frame from components where id=?', (state,)).fetchone()
            cases.append(dict(old, block=row[5], roots=json.loads(row[7]), not_ready=bool(row[8]),
                raw_block=old['block'], state_component=state, state_birth=birth,
                state_born_frame=frame, exact_return_chain=chain))
    return cases


def normalize_run(result, directory):
    """Derived view of an immutable NET bank; source caches are never rewritten."""
    run = result['run']
    original = directory / (run + '.sqlite')
    output = directory / 'normalized' / (run + '.sqlite')
    output.parent.mkdir(exist_ok=True)
    if output.exists():
        with read_db(output) as bank:
            md = dict(bank.execute('select * from metadata'))
            require(md['raw_bank_sha256'] == digest(original) and md['equivalence'] == EQUIVALENCE,
                    'normalized checkpoint differs from raw bank/definition')
            return dict(result, cases=normalized_cases(result['cases'], bank),
                        normalization=json.loads(md['normalization']))
    partial = output.with_suffix('.sqlite.partial')
    require(not partial.exists(), 'incomplete normalized bank exists')
    original_hash = digest(original)
    print(f'{run}: exact-return normalization', flush=True)
    with read_db(original) as raw:
        metadata = dict(raw.execute('select * from metadata'))
        with read_db(metadata['source_database']) as source:
            components = {r[0]: r for r in source.execute('select * from components')}
            # The old bank flag includes ancestors. Derive LOCAL flags instead.
            bad_providers = {p for p, status in source.execute('select provider,status from hydrogen') if status != 'READY'}
        roots = {r[0]: r for r in raw.execute('select * from roots')}
        root_bits = {cid: 1 << i for i, cid in enumerate(sorted(roots))}
        live, producer = set(roots), dict.fromkeys(roots, 0)
        masks, bad = {0: 0}, {0: False}
        aliases, alias_blocks = {}, {}
        removed, retained, removed_events, removed_bad = 0, 0, 0, 0
        with sqlite3.connect(partial) as out:
            for sql, in raw.execute("select sql from sqlite_master where type='table'"):
                out.execute(sql)
            out.executescript('''
                CREATE TABLE aliases(output INTEGER PRIMARY KEY, supplied INTEGER, state INTEGER, block INTEGER);
                CREATE TABLE returns(id INTEGER PRIMARY KEY, raw_events TEXT, before_ids TEXT,
                    after_ids TEXT, exact_identity_multiset TEXT, local_not_ready INTEGER);
            ''')
            out.executemany('insert into roots values(?,?,?,?)', roots.values())
            for row in raw.execute('select * from blocks order by id'):
                bid, events, before, after, _, _, formula, smiles, _, key = row
                before, after, events_list = json.loads(before), json.loads(after), json.loads(events)
                incoming = [aliases.get(c, c) for c in before]
                require(len(set(incoming)) == len(incoming) and set(incoming) <= live,
                        'normalization alias supply is missing or multiply consumed')
                local_bad = any(e in bad_providers for e in events_list)
                returned = exact_return_aliases(components, before, after)
                if returned is not None:
                    for cid, supplied in returned.items():
                        state = aliases.get(supplied, supplied)
                        require(cid not in producer and state in live, 'reversed/nonlive normalization alias')
                        aliases[cid], alias_blocks[cid] = state, (supplied, bid)
                        out.execute('insert into aliases values(?,?,?,?)', (cid, supplied, state, bid))
                    out.execute('insert into returns values(?,?,?,?,?,?)', (bid, events, packed(before),
                        packed(after), packed(sorted(exact_identity(components[c]) for c in before)), local_bad))
                    removed += 1
                    removed_events += len(events_list)
                    removed_bad += local_bad
                    continue
                preps = [[c, producer[c]] for c in incoming]
                parents = sorted({p for _, p in preps if p})
                mask = 0
                for c, p in preps:
                    mask |= masks[p] if p else root_bits[c]
                masks[bid], bad[bid] = mask, local_bad or any(bad[p] for p in parents)
                require(not set(after) & live, 'normalized duplicate birth')
                live.difference_update(incoming)
                live.update(after)
                producer.update((c, bid) for c in after)
                # SMILES spelling/order can differ under a canonical identity alias.
                smiles = '>>'.join('.'.join(components[c][1] for c in side) for side in (incoming, after))
                out.execute('insert into blocks values(?,?,?,?,?,?,?,?,?,?)', (bid, events, packed(incoming),
                    packed(after), packed(parents), packed(preps), formula, smiles, bad[bid], key))
                retained += 1
            cases = []
            for original_case in result['cases']:
                case = dict(original_case)
                cid = case['component']
                state = aliases.get(cid, cid)
                require(state in live, 'normalized terminal target missing')
                block = producer[state]
                mask = masks[block] if block else root_bits[state]
                chain, cursor = [], cid
                while cursor in alias_blocks:
                    cursor, removed_block = alias_blocks[cursor]
                    chain.append(removed_block)
                case.update(raw_block=case['block'], state_component=state,
                            state_birth=components[state][5], state_born_frame=components[state][6],
                            exact_return_chain=chain, block=block, not_ready=bad[block],
                            roots=[r for r in sorted(roots) if mask & root_bits[r]])
                out.execute('insert into cases values(?,?,?,?,?,?,?,?,?)', (cid, case['formula'], case['birth'],
                    case['born_frame'], case['kind'], block, case['signature'], packed(case['roots']), case['not_ready']))
                cases.append(case)
            summary = dict(version=1, exact_return_blocks=removed, retained_net_blocks=retained,
                           removed_raw_events_audited=removed_events, output_aliases=len(aliases),
                           removed_locally_not_ready_blocks=removed_bad,
                           aliased_final_endpoints=sum(bool(c['exact_return_chain']) for c in cases),
                           ready_endpoints=sum(not c['not_ready'] for c in cases),
                           not_ready_endpoints=sum(c['not_ready'] for c in cases),
                           raw_bank_sha256=original_hash, local_zero_return_cones=False)
            metadata.update(raw_bank=str(original), raw_bank_sha256=original_hash,
                            normalization=packed(summary), equivalence=EQUIVALENCE)
            out.executemany('insert into metadata values(?,?)', metadata.items())
    require(digest(original) == original_hash, 'normalization modified raw NET bank')
    os.replace(partial, output)
    return dict(result, cases=cases, normalization=summary)


def net_equivalence_graph(components, blocks, roots, target, source_pattern):
    """Bipartite chemical NET/component graph, including every boundary coproduct.

    One component node per supplied occurrence, not per edge or unfolded path.
    The target partition is a disconnected invariant node, deliberately NOT a
    mapping from all intermediate atoms to physical roots. Raw data is absent.
    """
    import igraph as ig
    labels, edges, nodes = [], [], {}

    def node(key, label):
        if key not in nodes:
            nodes[key] = len(labels)
            labels.append(packed(label))
        return nodes[key]

    needed = {target}
    for before, after in blocks.values():
        needed.update(before)
        needed.update(after)
    for cid in sorted(needed):
        node(('c', cid), ('component', *components[cid], cid == target, roots.get(cid, '')))
    for bid, (before, after) in sorted(blocks.items()):
        bv = node(('net', bid), ('NET',))
        edges.extend((nodes['c', c], bv) for c in before)
        edges.extend((bv, nodes['c', c]) for c in after)
    node(('partition',), ('target_source_partition', source_pattern))
    palette = sorted(set(labels))
    colors = {label: i for i, label in enumerate(palette)}
    return ig.Graph(n=len(labels), edges=edges, directed=True), labels, [colors[x] for x in labels]


def equivalence_graph(components, events, sources, symbols, groups, target,
                      component_colors=None, source_colors=None, hydrogen_colors=None):
    """Raw-fixture adapter: discard internal histories at the NET boundary.

    Legacy optional decorations are intentionally ignored, never route colors.
    Production reads the already verified bank directly.
    """
    blocks = {}
    for i, group in enumerate(groups):
        block = net_block(group, events, None)
        blocks[i] = (block['before'], block['after'])
    chemicals = {c: (r[4], graph_signature(r[1])[1]) for c, r in components.items()}
    roots = {c: sources[json.loads(r[2])[0]][1] for c, r in components.items() if not r[5]}
    return net_equivalence_graph(chemicals, blocks, roots, target,
                                 target_source_pattern(components[target], sources, symbols))


def exact_form(graph, labels, colors):
    """Canonical adjacency is compared byte-for-byte, not by its SHA digest."""
    import numpy as np
    permutation = np.asarray(graph.canonical_permutation(color=colors), dtype=np.int64)
    require(np.array_equal(np.sort(permutation), np.arange(len(labels))), 'non-bijective graph witness')
    canonical_labels = [None] * len(labels)
    for old, new in enumerate(permutation):
        canonical_labels[new] = labels[old]
    edge_array = np.asarray(graph.get_edgelist(), dtype=np.int64).reshape(-1, 2)
    edge_array = permutation[edge_array]
    edge_array = edge_array[np.lexsort((edge_array[:, 1], edge_array[:, 0]))]
    return (tuple(canonical_labels), edge_array.tobytes()), permutation


def candidate_form(case, directory, write_witness=True):
    from .cli import typing
    with read_db(bank_path(directory, case['run'])) as bank:
        needed = ancestor_blocks(bank, case['block'])
        blocks = {bid: (json.loads(before), json.loads(after)) for bid, before, after in
                  bank.execute('select id,before_ids,after_ids from blocks order by id') if bid in needed}
        roots = {cid: role for cid, role in bank.execute('select id,role from roots')}
        md = dict(bank.execute('select * from metadata'))
    wanted = {state_component(case)}
    for before, after in blocks.values():
        wanted.update(before)
        wanted.update(after)
    with read_db(md['source_database']) as db:
        components = {c: (f, graph_signature(g)[1]) for c, g, f in
                      db.execute('select id,graph,formula from components') if c in wanted}
        target = db.execute('select * from components where id=?', (case['component'],)).fetchone()
        sources = {r[0]: r[1:] for r in db.execute('select * from sources')}
    symbols = typing(json.loads(md['record']), ['H', 'C', 'N', 'O', 'Cl', 'K'])
    graph, labels, colors = net_equivalence_graph(components, blocks, roots, state_component(case),
                                                 target_source_pattern(target, sources, symbols))
    form, witness = exact_form(graph, labels, colors)
    import numpy as np
    witness_path = directory / 'witnesses' / f'{case["run"]}.{case["component"]}.npz'
    if write_witness:
        witness_path.parent.mkdir(exist_ok=True)
        np.savez_compressed(witness_path, old_to_canonical=witness)
    elif write_witness is False:
        with np.load(witness_path) as saved:
            require(np.array_equal(saved['old_to_canonical'], witness), 'structural witness changed')
    return form, dict(vertices=graph.vcount(), edges=graph.ecount(),
                      witness=str(witness_path.relative_to(directory)),
                      check='complete NET DAG canonical labels and directed edge arrays compared exactly')


class TerminalTwins:
    """Exact symbolic automorphism, not a hash or a sampled ancestor network.

    In a fixed bank, equal unconsumed outputs of one NET have identical incoming
    edges and no outgoing edges. Swapping only these component vertices maps
    the target mark; every NET, root, coproduct and preparation vertex is fixed.
    A fresh instance independently rechecks the premises during validation.
    """

    def __init__(self, directory):
        self.directory, self.runs = directory, {}

    def load(self, run):
        if run in self.runs:
            return self.runs[run]
        from .cli import typing
        with read_db(bank_path(self.directory, run)) as bank:
            md = dict(bank.execute('select * from metadata'))
            cases = {r[0]: r for r in bank.execute('select * from cases')}
            aliases = dict(bank.execute('select output,state from aliases')) if 'normalization' in md else {}
            wanted = {aliases.get(c, c) for c in cases}
            block_ids = {r[5] for r in cases.values()}
            boundaries, consumed = {}, set()
            for bid, before, after in bank.execute('select id,before_ids,after_ids from blocks'):
                consumed.update(wanted.intersection(json.loads(before)))
                if bid in block_ids:
                    boundaries[bid] = set(json.loads(after))
            require(not consumed, 'twin proof: a terminal component has a NET consumer')
        symbols = typing(json.loads(md['record']), ['H', 'C', 'N', 'O', 'Cl', 'K'])
        labels = {}
        with read_db(md['source_database']) as db:
            sources = {r[0]: r[1:] for r in db.execute('select * from sources')}
            for cid, case in cases.items():
                row = db.execute('select * from components where id=?', (cid,)).fetchone()
                require(row[4:7] == case[1:4], 'twin proof: target provenance mismatch')
                state = aliases.get(cid, cid)
                require(not case[5] or state in boundaries[case[5]], 'twin proof: not an output of claimed NET')
                labels[cid] = (case[5], row[4], graph_signature(row[1])[1],
                               packed(target_source_pattern(row, sources, symbols)))
        self.runs[run] = labels
        return labels

    def proof(self, reference, case):
        if reference['run'] != case['run'] or reference['block'] != case['block']:
            return None
        if not case['block'] and state_component(reference) != state_component(case):
            return None
        labels = self.load(case['run'])
        if labels[reference['component']] != labels[case['component']]:
            return None
        return dict(check='terminal_twin_automorphism', run=case['run'], block=case['block'],
                    reference_component=reference['component'], component=case['component'],
                    permutation={'swap_components': [state_component(reference), state_component(case)],
                                 'all_other_NET_component_root_vertices': 'fixed'},
                    premises=['same immutable bank and NET', 'equal canonical product graph',
                              'equal target source partition', 'both normalized NET outputs (raw alias proofs retained)',
                              'no NET consumers; full raw final inventory independently validated'])


def group_cases(cases, directory, refined=False):
    buckets = defaultdict(list)
    for case in cases:
        # Without the accelerator use a deliberately broad bucket, NEVER the
        # obsolete strict raw-history signature retained in the source bank.
        key = tuple(case['candidate_key']) if refined else ()
        buckets[case['material'], case['formula'], *key].append(case)
    routes, comparisons, splits, twins_count, canonical_count = [], 0, 0, 0, 0
    twins = TerminalTwins(directory)
    for key, bucket in tqdm(sorted(buckets.items()), desc='exact route classes', unit='bucket'):
        classes = []
        if len(bucket) == 1:
            classes.append([None, bucket, []])
        else:
            for case in sorted(bucket, key=lambda c: (c['run'], c['component'])):
                comparisons += 1
                form, proof = None, None
                for entry in classes:
                    reference, members, proofs = entry
                    twin = next((p for old in members if (p := twins.proof(old, case)) is not None), None)
                    if twin is not None:
                        members.append(case)
                        proofs.append(twin)
                        twins_count += 1
                        break
                    if form is None:
                        form, proof = candidate_form(case, directory)
                        canonical_count += 1
                    if reference is None:
                        entry[0], proofs[0] = candidate_form(members[0], directory)
                        canonical_count += 1
                    if entry[0] == form:
                        members.append(case)
                        proofs.append(proof)
                        break
                else:
                    classes.append([form, [case], [proof or twins.proof(case, case)]])
            splits += len(classes) - 1
        for _, members, proofs in classes:
            rid = f'R{len(routes) + 1:05d}'
            for case in members:
                case['route'] = rid
            routes.append(dict(route=rid, material=key[0], formula=key[1], multiplicity=len(members),
                               canonical_member=members[0], members=members, structural_proofs=proofs,
                               not_ready_members=sum(c['not_ready'] for c in members),
                               status='NOT_READY_H_in_preparation' if any(c['not_ready'] for c in members) else 'READY_observed_NET'))
    require(sum(r['multiplicity'] for r in routes) == len(cases), 'route multiplicity coverage')
    return routes, dict(candidate_members_exactly_checked=comparisons, bucket_splits=splits,
                        singleton_classes=sum(r['multiplicity'] == 1 for r in routes),
                        nontrivial_classes=sum(r['multiplicity'] > 1 for r in routes),
                        merged_away_cases=len(cases) - len(routes),
                        terminal_twin_merges_proven=twins_count,
                        full_NET_canonical_forms_checked=canonical_count,
                        equivalence=EQUIVALENCE, hash_only_merges=0)


def write_collection(directory, routes, results):
    """Every class is indexed; common preparation steps are written once per run."""
    for fmt in ('formula', 'smiles'):
        (directory / fmt).mkdir(exist_ok=True)
    needed_by_run = defaultdict(set)
    for route in routes:
        c = route['canonical_member']
        if c['block']:
            needed_by_run[c['run']].add(c['block'])
    root_blocks = {}
    for result in results:
        run = result['run']
        with read_db(bank_path(directory, run)) as bank:
            # Union closure is expanded ONCE per run, never once per terminal case.
            parents = {i: json.loads(p) for i, p in bank.execute('select id,parents from blocks')}
            needed, todo = set(), list(needed_by_run[run])
            while todo:
                i = todo.pop()
                if i not in needed:
                    needed.add(i)
                    todo.extend(parents[i])
            files = {fmt: (directory / fmt / (run + '.bank.tsv')).open('w') for fmt in ('formula', 'smiles')}
            writers = {fmt: csv.writer(f, delimiter='\t') for fmt, f in files.items()}
            for writer in writers.values():
                writer.writerow(['recipe', 'expression', 'complete_preparation_refs', 'raw_birth_events', 'caption'])
            for cid, role, formula, smiles in bank.execute('select * from roots order by id'):
                for fmt, expression in (('formula', formula), ('smiles', smiles)):
                    writers[fmt].writerow([f'S{cid}', expression, '', '', f'original {role}; source-unit identity retained'])
            for row in bank.execute('select * from blocks order by id'):
                bid, raw, _, _, _, preps, formula, smiles, bad, _ = row
                if bid not in needed:
                    continue
                refs = ', '.join(f'c{c}:B{p}' if p else f'c{c}:S{c}' for c, p in json.loads(preps))
                caption = ('NOT_READY ambiguous H in full preparation; ' if bad else 'READY same-H checked; ') + 'observed convex NET, not elementary'
                if len(json.loads(raw)) > 2:
                    caption += '; broad block: internal raw steps retained'
                for fmt, expression in (('formula', formula), ('smiles', smiles)):
                    writers[fmt].writerow([f'B{bid}', expression, refs, raw, caption])
                if bid in needed_by_run[run]:
                    root_blocks[run, bid] = (formula, smiles, refs, caption)
            for f in files.values():
                f.close()
        result['terminal_union_net_blocks'] = len(needed)
    for material in sorted({r['material'] for r in results}):
        for formula in TARGETS:
            chosen = [r for r in routes if r['material'] == material and r['formula'] == formula]
            for fi, fmt in enumerate(('formula', 'smiles')):
                lines = [f'# {material} / {formula} — terminal routes ({fmt})', '',
                         f'Final molecules: {sum(r["multiplicity"] for r in chosen)}; distinct chemical NET routes: {len(chosen)}.', '',
                         'Each section is one whole equivalence class, not a selected example. '
                         'B references resolve to complete shared preparation recipes in the linked bank; '
                         'S references are original source units. Repeated dependency references denote shared DAG nodes, not extra steps.', '',
                         'For an expanded, dependency-ordered route use `traj2report.py route-export '
                         '--route-directory DIR --route-id Rxxxxx --format ' + fmt + ' --output FILE.md`. No step cap.', '']
                for route in chosen:
                    c = route['canonical_member']
                    if c['block']:
                        row = root_blocks[c['run'], c['block']]
                        expression, refs, caption = row[fi], row[2], row[3]
                    else:
                        expression, refs, caption = formula, f'S{state_component(c)}', 'normalized initial state; raw stock/birth retained separately'
                    lines.extend([f'## {route["route"]} — {route["multiplicity"]} final molecules', '',
                                  f'**Class status: {route["status"]}; NOT_READY members: '
                                  f'{route["not_ready_members"]}/{route["multiplicity"]}.**', '',
                                  f'Canonical-member evidence only: {caption}.', '', f'`{expression}`', '',
                                  f'Complete preparations: `{refs}`.', '',
                                  f'Shared bank: [{c["run"]}]({c["run"]}.bank.tsv); root `B{c["block"]}`; '
                                  f'canonical terminal `c{c["component"]}`; raw birth `{c["birth"]}`. '
                                  f'Normalized state `c{state_component(c)}`; exact-return blocks '
                                  f'`{c.get("exact_return_chain", [])}` (not an earlier raw last birth). '
                                  'Every member and source/birth provenance: [members.csv](../members.csv).', ''])
                (directory / fmt / f'{material}_{formula}.md').write_text('\n'.join(lines))
    with (directory / 'members.csv').open('w') as f:
        fields = ['route', 'run', 'material', 'seed', 'component', 'formula', 'birth', 'born_frame', 'kind', 'block', 'not_ready', 'roots',
              'raw_block', 'state_component', 'state_birth', 'state_born_frame', 'exact_return_chain']
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(sorted((c for r in routes for c in r['members']), key=lambda c: (c['route'], c['run'], c['component'])))
    with (directory / 'routes.jsonl').open('w') as f:
        for route in routes:
            f.write(packed(route) + '\n')


def route_export(directory, route_id, fmt, output):
    """Render a complete class recipe once, with source and shared-branch references."""
    directory, output = Path(directory).resolve(), Path(output).resolve()
    require(fmt in ('formula', 'smiles'), 'unknown expression format')
    require(not output.exists(), 'refuse to overwrite an existing export')
    route = next((r for line in (directory / 'routes.jsonl').open()
                  if (r := json.loads(line))['route'] == route_id), None)
    require(route is not None, 'unknown terminal route')
    case = route['canonical_member']
    require(route['multiplicity'] == 1 or len(route['structural_proofs']) == route['multiplicity'],
            'merged class lacks full-network equivalence proofs')
    with read_db(bank_path(directory, case['run'])) as bank:
        needed = ancestor_blocks(bank, case['block'])
        actual_roots = set()
        for bid, preps in bank.execute('select id,preparations from blocks order by id'):
            if bid in needed:
                for cid, parent in json.loads(preps):
                    require(not parent or parent in needed and parent < bid, 'missing/nonordered preparation')
                    if not parent:
                        actual_roots.add(cid)
        if not case['block']:
            actual_roots.add(state_component(case))
        require(actual_roots == set(case['roots']), 'export initial source closure differs')
        with output.open('w') as stream:
            stream.write(f'# {route_id}: {case["material"]} {case["formula"]}\n\n'
                         f'{route["multiplicity"]} final molecules; class status: {route["status"]}; '
                         f'NOT_READY members: {route["not_ready_members"]}/{route["multiplicity"]}.\n\n{EQUIVALENCE}\n\n'
                         f'Canonical member: {case["run"]}/c{case["component"]}; raw birth {case["birth"]}; '
                         f'normalized state c{state_component(case)}; state birth {case.get("state_birth", case["birth"])}; '
                         f'exact-return blocks {case.get("exact_return_chain", [])}. '
                         'State birth is NOT the raw final occurrence last birth. '
                         f'root B{case["block"]}. Complete NET steps: {len(needed)}.\n\n'
                         f'Target source partition: `{packed(case.get("target_source_pattern", []))}`. '
                         'Each shared branch appears once, in dependency order; no preparation shortcuts. '
                         'The canonical member is used only after complete-network equivalence proof, not sampling.\n\n'
                         f'All member identities, source closures and individual NOT_READY flags: '
                         f'`{directory / "members.csv"}`; proofs: `{directory / "routes.jsonl"}`. '
                         'Member raw atom maps, source history and H evidence remain in the immutable source '
                         'database named by each bank metadata.source_database; raw_events below are provenance only.\n\n'
                         'Exact-return identity multisets and raw events: normalized bank `returns`; '
                         'output-to-supplied-input and resolved-state mappings: `aliases`. '
                         'The immutable original NET bank is sealed in metadata.raw_bank_sha256.\n\n'
                         '## Initial inputs\n\n')
            for cid, role, formula, smiles in bank.execute('select * from roots order by id'):
                if cid in case['roots']:
                    stream.write(f'- S{cid}: original {role}: `{formula if fmt == "formula" else smiles}`\n')
            for row in bank.execute('select * from blocks order by id'):
                bid, raw, _, after, _, preps, formula, smiles, bad, _ = row
                if bid in needed:
                    refs = ', '.join(f'c{c}:B{p}' if p else f'c{c}:S{c}' for c, p in json.loads(preps))
                    stream.write(f'\n## B{bid}\n\n`{formula if fmt == "formula" else smiles}`\n\n'
                                 f'Complete preparations: {refs}. Outputs: {after}. Raw events: {raw}. '
                                 'Canonical-member evidence only: '
                                 f'{"NOT_READY H in full preparation" if bad else "READY"}; observed NET, not elementary.\n')
            if case.get('exact_return_chain'):
                stream.write('\n## Raw final occurrence exact-return proof\n\n')
                for bid in case['exact_return_chain']:
                    row = bank.execute('select * from returns where id=?', (bid,)).fetchone()
                    require(row is not None, 'target exact-return proof missing')
                    mappings = list(bank.execute('select output,supplied,state from aliases where block=?', (bid,)))
                    stream.write(f'- Removed B{bid}: raw events {row[1]}; before {row[2]}; after {row[3]}. '
                                 f'Identical whole-boundary graph/atom/bond multiset: `{row[4]}`. '
                                 f'Output → supplied input → normalized state: `{packed(mappings)}`. '
                                 f'Local raw H NOT_READY: {bool(row[5])}.\n')


def run_terminal(args):
    from .cli import atomic_json, manifest
    cfg = manifest(args.input_manifest)
    root = Path(args.output_root).resolve()
    directory = root / 'runtime' / 'terminal'
    resume = getattr(args, 'resume', False)
    require(not directory.exists() or resume, 'terminal output exists; use --resume for verified checkpoints')
    require(cfg['inputs'], 'empty manifest')
    previous_path = root / 'terminal.audit.json'
    previous = json.loads(previous_path.read_text()) if resume and previous_path.exists() else {}
    protected = {str(p): digest(p) for p in (root / 'audit.json', root / 'export.audit.json') if p.exists()}
    require(not resume or previous.get('manifest_sha256') == digest(args.input_manifest), 'resume manifest mismatch')
    # A user may replace the independent export audit between runs. Bind its
    # current bytes, never restore or overwrite them from an older checkpoint.
    directory.mkdir(parents=True, exist_ok=True)
    started = time.time()
    import shutil
    history = root / 'runtime' / 'historical' / time.strftime('%Y%m%d-%H%M%S')
    history.mkdir(parents=True, exist_ok=False)
    for name in ('terminal.audit.json', 'terminal.validation.json', 'README.md'):
        if (root / name).exists():
            shutil.copy2(root / name, history / name)
    if (directory / 'routes.jsonl').exists():
        shutil.copy2(directory / 'routes.jsonl', history / 'routes.jsonl')
    audit = dict(schema='traj2report-terminal-routes-v3', state='in_progress', equivalence=EQUIVALENCE,
                 historical_audits=protected, inputs={}, manifest_sha256=digest(args.input_manifest))
    audit_path = root / 'terminal.audit.json'
    atomic_json(audit_path, audit)
    try:
        results = []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn')) as pool:
            futures = [pool.submit(resume_run if resume and (directory / (r['id'] + '.sqlite')).exists() else prepare_run,
                                   r, cfg, root / 'runtime', directory,
                                   *([previous['inputs'].get(r['id'])] if resume and (directory / (r['id'] + '.sqlite')).exists() else []))
                       for r in cfg['inputs']]
            for future in tqdm(as_completed(futures), total=len(futures), desc='terminal inventories', unit='trajectory'):
                result = future.result()
                results.append(result)
                audit['inputs'][result['run']] = {k: v for k, v in result.items() if k != 'cases'}
                atomic_json(audit_path, audit)
        results.sort(key=lambda r: r['run'])
        # Compare the same chemical-NET equivalence before and after exact-return
        # normalization; raw-history uniqueness is not a chemical-route baseline.
        from .recipes import refine_candidates
        baseline_directory = history / 'before-normalization'
        baseline_directory.mkdir()
        for result in results:
            (baseline_directory / (result['run'] + '.sqlite')).symlink_to(directory / (result['run'] + '.sqlite'))
        baseline_cases = [dict(c) for result in results for c in result['cases']]
        baseline_cases, _ = refine_candidates(baseline_cases, baseline_directory, args.workers)
        baseline_routes, baseline_proof = group_cases(baseline_cases, baseline_directory, refined=True)
        baseline_proof['equivalence'] = 'Complete chemical NET DAG, raw internal history ignored; no exact-return deletion.'
        baseline = dict(distinct_routes=len(baseline_routes), final_molecules=len(baseline_cases),
                        counts=[dict(material=m, product=f,
                                     distinct_routes=sum(r['material'] == m and r['formula'] == f for r in baseline_routes))
                                for m in sorted({r['material'] for r in results}) for f in TARGETS],
                        rule='Complete chemical NET DAG equivalence before exact-return deletion; internal raw histories ignored',
                        grouping_proof=baseline_proof)
        with (baseline_directory / 'routes.jsonl').open('w') as stream:
            for route in baseline_routes:
                stream.write(packed(route) + '\n')
        atomic_json(baseline_directory / 'audit.json', baseline)
        audit['before_normalization'] = dict(baseline, audit_path=str(baseline_directory / 'audit.json'),
            routes_path=str(baseline_directory / 'routes.jsonl'),
            routes_sha256=digest(baseline_directory / 'routes.jsonl'))
        atomic_json(audit_path, audit)
        del baseline_cases, baseline_routes
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn')) as pool:
            futures = [pool.submit(normalize_run, result, directory) for result in results]
            results = []
            for future in tqdm(as_completed(futures), total=len(futures), desc='exact-return views', unit='trajectory'):
                result = future.result()
                results.append(result)
                audit['inputs'][result['run']] = {k: v for k, v in result.items() if k != 'cases'}
                atomic_json(audit_path, audit)
        results.sort(key=lambda r: r['run'])
        cases = [c for r in results for c in r['cases']]
        require(len({(c['run'], c['component']) for c in cases}) == len(cases), 'duplicate terminal molecule')
        from .recipes import refine_candidates
        cases, accelerator = refine_candidates(cases, directory, args.workers)
        routes, proof = group_cases(cases, directory, refined=True)
        proof['shared_recipe_accelerator'] = accelerator
        write_collection(directory, routes, results)
        counts = []
        for material in sorted({r['material'] for r in results}):
            for formula in TARGETS:
                selected = [c for c in cases if c['material'] == material and c['formula'] == formula]
                grouped = [r for r in routes if r['material'] == material and r['formula'] == formula]
                require(len(selected) == sum(r['multiplicity'] for r in grouped), 'material/product multiplicity mismatch')
                counts.append(dict(material=material, product=formula, final_molecules=len(selected),
                                   distinct_routes=len(grouped), route_multiplicity_sum=sum(r['multiplicity'] for r in grouped),
                                   surviving_initial_stock=sum(c['kind'] == 'surviving_initial_stock' for c in selected),
                                   not_ready_cases=sum(c['not_ready'] for c in selected),
                                   not_ready_routes=sum(r['status'].startswith('NOT_READY') for r in grouped)))
        require({p: digest(p) for p in protected} == protected, 'historical audit bytes changed')
        require(digest(args.input_manifest) == audit['manifest_sha256'], 'manifest changed during run')
        audit.update(state='complete', total_final_molecules=len(cases), distinct_routes=len(routes),
                     normalization={k: sum(r['normalization'][k] for r in results) for k in (
                         'exact_return_blocks', 'retained_net_blocks', 'removed_raw_events_audited', 'output_aliases',
                         'removed_locally_not_ready_blocks', 'aliased_final_endpoints', 'ready_endpoints', 'not_ready_endpoints')},
                     route_multiplicity_sum=sum(r['multiplicity'] for r in routes), counts=counts,
                     grouping_proof=proof, historical_audits_unchanged=True,
                     unresolved_cases_dropped=0, elapsed_seconds=time.time() - started,
                     code_sha256={str(p): digest(p) for p in Path(__file__).parent.glob('*.py')},
                     inputs={r['run']: {k: v for k, v in r.items() if k != 'cases'} for r in results},
                     outputs={str(p.relative_to(root)): digest(p) for p in directory.rglob('*') if p.is_file()})
        atomic_json(audit_path, audit)
        from .report import render_terminal_report
        (root / 'README.md').write_text(render_terminal_report(audit))
    except BaseException as exc:
        audit.update(state='failed', error=f'{type(exc).__name__}: {exc}', elapsed_seconds=time.time() - started)
        atomic_json(audit_path, audit)
        raise
    print(packed({k: audit[k] for k in ('state', 'total_final_molecules', 'distinct_routes', 'counts', 'grouping_proof')}), flush=True)


def validate_normalized_bank(directory, run, raw, components, h_by_provider, raw_live, expected):
    """Independent lockstep raw/view replay, checking proofs, supply and final identities."""
    path = bank_path(directory, run)
    with read_db(path) as bank:
        md = dict(bank.execute('select * from metadata'))
        require(md['raw_bank_sha256'] == digest(directory / (run + '.sqlite')), 'raw NET bank seal changed')
        raw_md = dict(raw.execute('select * from metadata'))
        require(all(md[k] == raw_md[k] for k in ('source_database', 'record', 'seals')),
            'normalized metadata/source identity changed')
        roots = {r[0] for r in raw.execute('select id from roots')}
        require(list(bank.execute('select * from roots order by id')) ==
                list(raw.execute('select * from roots order by id')), 'normalized roots changed')
        aliases = {r[0]: r[1:] for r in bank.execute('select * from aliases')}
        pending = iter(bank.execute('select * from blocks order by id'))
        returns = iter(bank.execute('select * from returns order by id'))
        kept, removed = next(pending, None), next(returns, None)
        live, produced, resolved = set(roots), dict.fromkeys(roots, 0), {}
        bits = {c: 1 << i for i, c in enumerate(sorted(roots))}
        masks, bads, parents_by_block = {}, {0: False}, {}
        checked_aliases, removed_count, removed_events, removed_bad, retained_count = set(), 0, 0, 0, 0
        for row in raw.execute('select * from blocks order by id'):
            bid, events, before, after, _, _, formula, _, _, key = row
            before, after = json.loads(before), json.loads(after)
            incoming = [resolved.get(c, c) for c in before]
            require(len(incoming) == len(set(incoming)) and set(incoming) <= live,
                    'normalized alias missing/reused supply')
            local_bad = any(s != 'READY' for e in json.loads(events) for s in h_by_provider[e])
            identities = [Counter(exact_identity(components[c]) for c in side) for side in (before, after)]
            if removed is not None and removed[0] == bid:
                require(identities[0] == identities[1], 'unproved exact-return removal')
                require(removed[1:4] == (events, packed(before), packed(after)), 'return raw event/boundary audit changed')
                require(removed[4] == packed(sorted(identities[0].elements())), 'return exact identity proof changed')
                require(bool(removed[5]) == local_bad, 'removed local H audit lost')
                supplied_ids = set()
                for c in after:
                    require(c in aliases, 'missing output alias')
                    supplied, state, proof_block = aliases[c]
                    require(proof_block == bid and supplied in before and supplied not in supplied_ids,
                            'reversed/invalid exact-return alias')
                    require(exact_identity(components[c]) == exact_identity(components[supplied]),
                            'alias changes graph/atoms/bonds')
                    require(state == resolved.get(supplied, supplied) and state in live and c not in produced,
                            'alias resolution is reversed or not supplied')
                    supplied_ids.add(supplied)
                    checked_aliases.add(c)
                    resolved[c] = state
                require(supplied_ids == set(before), 'alias lost return stoichiometry')
                removed_count += 1
                removed_events += len(json.loads(events))
                removed_bad += local_bad
                removed = next(returns, None)
                continue
            require(identities[0] != identities[1], 'proven whole return left in normalized view')
            require(kept is not None and kept[0] == bid, 'retained NET missing')
            require(kept[1] == events and json.loads(kept[2]) == incoming and json.loads(kept[3]) == after,
                    'normalized NET changed raw events/boundary')
            preps = [[c, produced[c]] for c in incoming]
            parents = sorted({p for _, p in preps if p})
            require(json.loads(kept[5]) == preps, 'normalized preparation references incomplete')
            require(json.loads(kept[4]) == parents, 'normalized shared parents changed')
            require(kept[6] == formula and kept[7] == '>>'.join(
                '.'.join(components[c][1] for c in side) for side in (incoming, after)),
                'normalized formula/SMILES boundary changed')
            expected_bad = local_bad or any(bads[p] for p in parents)
            require(bool(kept[8]) == expected_bad, 'normalized local/ancestral H readiness incorrect')
            mask = 0
            for c, p in preps:
                mask |= masks[p] if p else bits[c]
            masks[bid], bads[bid], parents_by_block[bid] = mask, expected_bad, parents
            require(not set(after) & live, 'normalized duplicate supplied output')
            live.difference_update(incoming)
            live.update(after)
            produced.update((c, bid) for c in after)
            retained_count += 1
            kept = next(pending, None)
        require(kept is None and removed is None and checked_aliases == set(aliases), 'extra normalized block/alias')
        require(Counter(exact_identity(components[c]) for c in live) ==
                Counter(exact_identity(components[c]) for c in raw_live), 'normalized full final exact identities differ')
        require({resolved.get(c, c) for c in raw_live} == live and len(raw_live) == len(live),
                'normalized final stock multiplicity/alias collision')
        actual_cases = {r[0]: r for r in bank.execute('select * from cases')}
        raw_cases = {r[0]: r for r in raw.execute('select * from cases')}
        require(set(actual_cases) == set(raw_cases), 'normalized final target count changed')
        for cid, case in actual_cases.items():
            require(case[:5] == raw_cases[cid][:5], 'raw final occurrence/birth/stock provenance changed')
            state = resolved.get(cid, cid)
            bid = produced[state]
            require(state in live and case[5] == bid, 'normalized terminal state/producer incorrect')
            mask = masks[bid] if bid else bits[state]
            require(json.loads(case[7]) == [r for r in sorted(roots) if mask & bits[r]],
                    'normalized complete source preparation lost')
            require(bool(case[8]) == bads[bid], 'normalized terminal H readiness incorrect')
        summary = json.loads(md['normalization'])
        require(summary == expected['normalization'], 'normalized summary mismatch')
        require((removed_count, retained_count, len(aliases), removed_events, removed_bad) ==
                tuple(summary[k] for k in ('exact_return_blocks', 'retained_net_blocks', 'output_aliases',
                                         'removed_raw_events_audited', 'removed_locally_not_ready_blocks')),
                'normalization audit totals mismatch')
        require(sum(bool(c[8]) for c in actual_cases.values()) == summary['not_ready_endpoints'],
                'normalized endpoint readiness total mismatch')
        return actual_cases, parents_by_block, dict(normalized_final_exact_identities=True,
            exact_return_blocks_checked=removed_count, aliases_checked=len(aliases),
            normalized_net_blocks_checked=retained_count,
            normalized_ready_endpoints=len(actual_cases) - summary['not_ready_endpoints'],
            normalized_not_ready_endpoints=summary['not_ready_endpoints'])


def validate_terminal_run(directory, run, expected):
    """Independent bank audit: exact partition/boundaries, H endpoints and net replay."""
    rendered_roots = set()
    for line in (directory / 'routes.jsonl').open():
        case = json.loads(line)['canonical_member']
        if case['run'] == run and case['block']:
            rendered_roots.add(case['block'])
    with read_db(directory / (run + '.sqlite')) as bank:
        metadata = dict(bank.execute('select * from metadata'))
        record = json.loads(metadata['record'])
        database = metadata['source_database']
        require(physical_hashes(database, record['path']) == expected['input_file_sha256'], 'input byte seal changed')
        with read_db(database) as db:
            done = dict(db.execute('select * from completion'))
            config = json.loads(done['input_config'])
            seals = check_seals(db, record, config)
            require(seals == expected['seals'] == json.loads(metadata['seals']), 'completion seal changed')
            components = {r[0]: r for r in db.execute('select * from components')}
            events = {r[0]: r for r in db.execute('select * from events order by id')}
            selected, consumers, _ = final_inventory(components, events, config['frames'])
            actual_cases = {r[0]: r for r in bank.execute('select * from cases')}
            require(set(selected) == set(actual_cases), 'terminal member set differs from final live inventory')
            for cid, row in actual_cases.items():
                c = components[cid]
                require(row[1:4] == (c[4], c[5], c[6]), 'terminal formula/birth provenance')
                require(row[4] == ('newly_formed' if c[5] else 'surviving_initial_stock'), 'initial stock misclassified')
            independent = final_species(record['species'], config['frames'], config['steps_per_frame'])
            require(independent == expected['counts'], 'canonical final species mismatch')
            require(digest(record['species']) == expected['species_sha256'], 'canonical species bytes changed')
            pairs, hstatus, h_by_provider = verify_hydrogen(db, components, events, consumers,
                                                          config['step_fs'], config['frames'])
            require(dict(hstatus) == expected['hydrogen'], 'H recheck totals differ')
            source_root = dict(db.execute('select atom,initial_component from sources'))
            source_roles = dict(db.execute('select initial_component,source from sources'))
        roots = {r[0] for r in bank.execute('select id from roots')}
        require(roots == {c for c, row in components.items() if row[5] == 0}, 'initial root coverage')
        for cid, role, formula, smiles in bank.execute('select * from roots'):
            require((role, formula, smiles) == (source_roles[cid], components[cid][4], components[cid][1]),
                    'initial source annotation differs from actual input')
        live = set(roots)
        produced = dict.fromkeys(roots, 0)
        event_block, root_masks, bad_by_block = {}, {}, {0: False}
        root_bits = {cid: 1 << i for i, cid in enumerate(sorted(roots))}
        checked, terminal_union = 0, set()
        bank_references = {}
        for row in bank.execute('select * from blocks order by id'):
            bid, raw, stored_before, stored_after, parents, preps, formula, smiles, bad, _ = row
            raw, stored_before, stored_after, parents, preps = map(json.loads, (raw, stored_before, stored_after, parents, preps))
            b, a = set(), set()
            for eid in raw:
                require(eid not in event_block, 'duplicated event in NET partition')
                event_block[eid] = bid
                b.update(json.loads(events[eid][2]))
                a.update(json.loads(events[eid][3]))
            before, after = sorted(b - a), sorted(a - b)
            require((before, after) == (stored_before, stored_after), 'wrong exact occurrence NET boundary')
            require(set(before) <= live and not set(after) & live, 'NET live order/convexity failure')
            require(preps == [[c, produced[c]] for c in before], 'incomplete preparation references')
            require(parents == sorted({produced[c] for c in before if produced[c]}), 'incorrect shared parents')
            sides = [[components[c] for c in side] for side in (before, after)]
            inventories = [Counter(atom for c in side for atom in json.loads(c[2])) for side in sides]
            require(inventories[0] == inventories[1], 'NET atom loss/substitution')
            expected_formula = ' -> '.join(' + '.join((f'{n} ' if n > 1 else '') + f
                for f, n in sorted(Counter(c[4] for c in side).items())) for side in sides)
            expected_smiles = '>>'.join('.'.join(c[1] for c in side) for side in sides)
            require(formula == expected_formula and smiles == expected_smiles, 'formula/SMILES do not share the same boundary')
            mask = 0
            for c in before:
                p = produced[c]
                mask |= root_masks[p] if p else root_bits[c]
            expected_bad = any(s != 'READY' for eid in raw for s in h_by_provider[eid]) or any(bad_by_block[p] for p in parents)
            require(bool(bad) == expected_bad, 'NOT_READY preparation status lost')
            bad_by_block[bid], root_masks[bid] = bool(bad), mask
            for cid in after:
                produced[cid] = bid
            live.difference_update(before)
            live.update(after)
            bank_references[bid] = parents
            checked += 1
        require(set(event_block) == set(events), 'raw event partition incomplete')
        require(all(event_block[p] == event_block[q] for p, q in pairs), 'READY H p/q not contracted')
        require({c for c in live if components[c][4] in TARGETS} == set(selected), 'NET changed terminal stock')
        for cid, row in actual_cases.items():
            bid, source_ids = row[5], json.loads(row[7])
            require(produced[cid] == bid, 'terminal NET birth block')
            mask = root_masks[bid] if bid else root_bits[cid]
            require(set(source_ids) == {r for r in roots if mask & root_bits[r]}, 'complete initial source closure lost')
            require(all(source_root[a] in source_ids for a in json.loads(components[cid][2])), 'terminal source identity lost')
            require(bool(row[8]) == bad_by_block[bid], 'terminal NOT_READY incorrect')
            if bid in rendered_roots:
                terminal_union.add(bid)
        normalized_checks = {}
        if 'normalization' in expected:
            normalized_cases, bank_references, normalized_checks = validate_normalized_bank(
                directory, run, bank, components, h_by_provider, live, expected)
            terminal_union = {row[5] for row in normalized_cases.values() if row[5] in rendered_roots}
        todo = list(terminal_union)
        while todo:
            for parent in bank_references[todo.pop()]:
                if parent not in terminal_union:
                    terminal_union.add(parent)
                    todo.append(parent)
        for fmt in ('formula', 'smiles'):
            with (directory / fmt / (run + '.bank.tsv')).open() as stream:
                rendered = {int(r['recipe'][1:]) for r in csv.DictReader(stream, delimiter='\t') if r['recipe'].startswith('B')}
            require(rendered == terminal_union, 'shared readable bank has omitted/extra terminal preparation steps')
    return dict(run=run, final_molecules=len(selected), net_blocks_checked=checked,
                terminal_union_blocks=len(terminal_union), h_records_checked=sum(hstatus.values()),
                source_closure=True, raw_NET_final_inventory_identical=True,
                exact_formula_SMILES_boundary=True, **normalized_checks)


def validate_terminal(root, workers=1):
    from .cli import atomic_json
    import igraph
    root = Path(root).resolve()
    directory = root / 'runtime' / 'terminal'
    audit = json.loads((root / 'terminal.audit.json').read_text())
    require(audit['state'] == 'complete', 'terminal generation not complete')
    started = time.time()
    validation_path = root / 'terminal.validation.json'
    validation = dict(state='in_progress', terminal_audit_sha256=digest(root / 'terminal.audit.json'))
    atomic_json(validation_path, validation)
    try:
        for p, h in audit['historical_audits'].items():
            require(digest(p) == h, 'historical audit changed')
        if 'before_normalization' in audit:
            before = audit['before_normalization']
            require(digest(before['routes_path']) == before['routes_sha256'], 'before-normalization classification changed')
        for p, h in audit.get('code_sha256', {}).items():
            require(digest(p) == h, 'route implementation changed since generation')
        for p, h in tqdm(audit['outputs'].items(), desc='bank byte seals', unit='file'):
            require(digest(root / p) == h, 'terminal output changed: ' + p)
        results = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
            futures = [pool.submit(validate_terminal_run, directory, run, expected)
                       for run, expected in audit['inputs'].items()]
            for future in tqdm(as_completed(futures), total=len(futures), desc='independent NET checks', unit='trajectory'):
                results.append(future.result())
        routes = [json.loads(line) for line in (directory / 'routes.jsonl').open()]
        members = [(c['run'], c['component']) for r in routes for c in r['members']]
        require(len(members) == len(set(members)) == audit['total_final_molecules'], 'duplicate/missing route membership')
        expected_members = set()
        bank_cases = {}
        for run in audit['inputs']:
            with read_db(directory / (run + '.sqlite')) as bank:
                record = json.loads(dict(bank.execute('select * from metadata'))['record'])
                raw_cases = []
                for c, formula, birth, frame, kind, block, sig, roots, bad in bank.execute('select * from cases'):
                    expected_members.add((run, c))
                    raw_cases.append(dict(run=run, component=c, material=record['material'], seed=record['seed'],
                        formula=formula, birth=birth, born_frame=frame, kind=kind, block=block, signature=sig,
                        roots=json.loads(roots), not_ready=bool(bad)))
            if 'normalization' in audit['inputs'][run]:
                with read_db(bank_path(directory, run)) as bank:
                    raw_cases = normalized_cases(raw_cases, bank)
            bank_cases.update(((run, c['component']), c) for c in raw_cases)
        require(set(members) == expected_members, 'route memberships differ from ALL final cases')
        if 'normalization' in audit:
            require(all(audit['normalization'][k] == sum(r['normalization'][k] for r in audit['inputs'].values())
                        for k in audit['normalization']), 'normalization aggregate totals differ')
        for route in routes:
            require(route['canonical_member'] in route['members'], 'canonical rendering is not a class member')
            for case in route['members']:
                require(all(case[k] == v for k, v in bank_cases[case['run'], case['component']].items()),
                        'route member provenance differs from actual terminal case')
                require((case['material'], case['formula'], case['route']) ==
                        (route['material'], route['formula'], route['route']), 'route member classified incorrectly')
        with (directory / 'members.csv').open() as stream:
            csv_members = [(r['route'], r['run'], int(r['component'])) for r in csv.DictReader(stream)]
        require(sorted(csv_members) == sorted((r['route'], c['run'], c['component']) for r in routes for c in r['members']), 'CSV membership differs')
        for row in audit['counts']:
            chosen = [r for r in routes if (r['material'], r['formula']) == (row['material'], row['product'])]
            require(len(chosen) == row['distinct_routes'] and sum(r['multiplicity'] for r in chosen) == row['final_molecules'], 'material/product group totals')
            for fmt in ('formula', 'smiles'):
                text = (directory / fmt / f'{row["material"]}_{row["product"]}.md').read_text()
                require([r['route'] for r in chosen] == [line.split()[1] for line in text.splitlines() if line.startswith('## R')], 'reader omitted route')
        verified, twin_verified, canonical_verified = 0, 0, 0
        twins = TerminalTwins(directory)
        for route in tqdm(routes, desc='actual merged-member isomorphisms', unit='class'):
            require(route['multiplicity'] == len(route['members']), 'route multiplicity mismatch')
            require(route['not_ready_members'] == sum(c['not_ready'] for c in route['members']), 'NOT_READY member flags lost')
            require(route['status'].startswith('NOT_READY') == any(c['not_ready'] for c in route['members']),
                    'NOT_READY class aggregation incorrect')
            if route['multiplicity'] > 1:
                require(len(route['structural_proofs']) == route['multiplicity'], 'missing member proofs')
                reference, checked_members = None, {}
                for case, proof in zip(route['members'], route['structural_proofs']):
                    if proof['check'] == 'terminal_twin_automorphism':
                        anchor = checked_members.get((proof['run'], proof['reference_component']))
                        if anchor is None:
                            require(case == route['members'][0] and proof['reference_component'] == case['component'],
                                    'unproved twin anchor')
                            anchor = case
                        require(twins.proof(anchor, case) == proof, 'invalid twin automorphism witness')
                        twin_verified += 1
                    else:
                        actual, _ = candidate_form(case, directory, write_witness=False)
                        if reference is None and checked_members:
                            reference, _ = candidate_form(route['members'][0], directory, write_witness=None)
                        require(reference is None or actual == reference, 'actual group members are not NET-equivalent')
                        reference = actual
                        canonical_verified += 1
                    checked_members[case['run'], case['component']] = case
                    verified += 1
        # Structural verification and all source reads must leave output bytes intact.
        for p, h in audit['outputs'].items():
            require(digest(root / p) == h, 'validation modified an output')
        require(digest(root / 'terminal.audit.json') == validation['terminal_audit_sha256'], 'generation audit changed')
        for p, h in audit['historical_audits'].items():
            require(digest(p) == h, 'historical audit changed during validation')
        validation.update(state='complete', passed=True, inputs=results, final_molecules=len(members),
                          distinct_routes=len(routes), route_multiplicity_sum=sum(r['multiplicity'] for r in routes),
                          actual_merged_members_rechecked=verified, all_24_route_indexes_complete=True,
                          terminal_twin_members_rechecked=twin_verified,
                          full_NET_canonical_members_rechecked=canonical_verified,
                          historical_audits_unchanged=True, igraph_version=igraph.__version__,
                          code_sha256={str(p): digest(p) for p in Path(__file__).parent.glob('*.py')},
                          elapsed_seconds=time.time() - started)
    except BaseException as exc:
        validation.update(state='failed', passed=False, error=f'{type(exc).__name__}: {exc}')
        atomic_json(validation_path, validation)
        raise
    atomic_json(validation_path, validation)
    print(packed(validation), flush=True)