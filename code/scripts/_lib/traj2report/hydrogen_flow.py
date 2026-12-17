"""Same-H compound flow, independent of the historical elementary-readiness gate.

Read-only source DAGs; no lifetime gate, inferred counterpart, or route rewrite.
Use ``view = FlowView(db)`` once per trajectory, then ``describe_transfer(view, cid)``.
Component/event references always address the sealed source bank, not new chemistry.
"""
import hashlib
import json
import sqlite3
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

from .core import (TARGETS, component, counterpart, derived_hash, digest,
                   immutable_hash, neighbors, read_db, require, table_hash, without_h)

SCHEMA = 'same-h-compound-flow-v1'
LIMITS = (
    'Observed same-atom compound flow is not an elementary mechanism, proton/radical '
    'assignment, or publication readiness. No lifetime filter. Direct bound-to-bound '
    'H shifts remain ordinary raw events and are outside this isolated-H inventory. '
    'All source event inputs, outputs and prerequisite DAG edges remain authoritative; '
    'a provider/consumer pair is not automatically an independently closed NET. '
    'EXACT_RETURN is a whole dependency-convex boundary identity proof, not permission '
    'to remove a target birth or discard its raw history.'
)


def packed(value):
    return json.dumps(value, separators=(',', ':'), sort_keys=True)


def _physical_hashes(path):
    """Include existing sealed WAL bytes; never checkpoint a historical bank."""
    path = Path(path).resolve()
    wal = Path(str(path) + '-wal')
    return {str(p): digest(p) for p in (path, wal)
            if p.exists() and (p == path or p.stat().st_size)}


def validated_hflow(root, run, binding=None):
    """Bind a completed immutable H bank to its exhaustive audit/replay, not a path alone.

    Historical source WALs are untouched. Derived H banks must have no pending WAL.
    Call before opening a read-only transaction and again after consuming it.
    """
    root = Path(root)
    audit_path = root / 'chemical/hydrogen_flow.audit.json'
    validation_path = root / 'chemical/hydrogen_flow.validation.json'
    audit = json.loads(audit_path.read_text())
    validation = json.loads(validation_path.read_text())
    require(validation['audit_sha256'] == digest(audit_path) and
            validation['every_persisted_field_recomputed'], 'H flow audit not independently validated')
    record = next(r for r in audit['runs'] if Path(r['source']).stem == run)
    path = Path(record['output']).resolve()
    approved = next(r for r in validation['runs'] if Path(r['output']).resolve() == path)
    require(validation['status'] == 'PASS' and approved['all_persisted_fields_match'] and
            approved['output_sha256'] == record['output_sha256'], 'H flow bank lacks matching validated hash')
    wal = Path(str(path) + '-wal')
    require(not wal.exists() or wal.stat().st_size == 0, 'nonempty H flow WAL: require sealed read-only snapshot')
    require(digest(path) == record['output_sha256'], 'H flow bank changed since exhaustive validation')
    actual = dict(path=str(path), sha256=record['output_sha256'], audit_sha256=digest(audit_path),
                  validation_sha256=digest(validation_path))
    if binding is not None:
        require(actual == binding, 'generation H flow binding mismatch')
    return actual


class FlowView:
    """One sequential event scan; bounded parsed-component cache, no per-H SQL."""

    def __init__(self, db):
        self.rows = {r[0]: r for r in db.execute('select * from components order by id')}
        self.events = {}
        self.consumers = {}
        self.frames = int(dict(db.execute('select * from metadata'))['frames'])
        for eid, frame, before, after, parents, _ in db.execute('select * from events order by id'):
            before, after, parents = (tuple(json.loads(x)) for x in (before, after, parents))
            require(all(p < eid for p in parents), 'non-topological event dependency')
            for cid in before:
                require(cid not in self.consumers, 'multiple actual consumers')
                self.consumers[cid] = eid
            self.events[eid] = dict(id=eid, frame=frame, before=before, after=after, parents=parents)
        self.comp = lru_cache(maxsize=65536)(self._comp)
        self.cluster = lru_cache(maxsize=4096)(self._cluster)

    def _comp(self, cid):
        require(cid in self.rows, f'missing component {cid}')
        return component(self.rows[cid])

    def _cluster(self, p, q):
        """All paths p -> q, not just the isolated-H edge; external parents stay refs."""
        pending, candidates = [q], set()
        while pending:
            node = pending.pop()
            if node < p or node in candidates:
                continue
            require(node in self.events, 'missing preparation event')
            candidates.add(node)
            if node != p:
                pending.extend(self.events[node]['parents'])
        reached = {p}
        for node in sorted(candidates):
            if node != p and any(parent in reached for parent in self.events[node]['parents']):
                reached.add(node)
        require(q in reached, 'consumer not descended from actual H provider')
        return tuple(sorted(reached))


def _containing(side, atom):
    found = [c for c in side if atom in c['atoms']]
    require(len(found) == 1, f'missing or nonunique SAME atom {atom}')
    return found[0]


def _bonds(c, atom):
    return sorted((min(a, b), max(a, b), order)
                  for a, b, order in c['bonds'] if atom in (a, b))


def _identity(c):
    # Atom IDs bind elements to the sealed sources; all bond orders are included.
    return without_h(c, -1)


def _unchanged(before, after):
    return Counter(_identity(c) for c in before) == Counter(_identity(c) for c in after)


def _pieces(atoms, side):
    """Actual atom contributions, even when a residual fragments or gains partners."""
    atoms = set(atoms)
    result = []
    for c in side:
        overlap = sorted(atoms.intersection(c['atoms']))
        if overlap:
            result.append(dict(component=c['id'], atoms=overlap))
    require(Counter(a for part in result for a in part['atoms']) == Counter(atoms),
            'missing or duplicated compound atom flow')
    return result


def _sides(view, eid):
    require(eid in view.events, 'missing producer/consumer event')
    e = view.events[eid]
    before = [view.comp(cid) for cid in e['before']]
    after = [view.comp(cid) for cid in e['after']]
    atoms = [Counter(a for c in side for a in c['atoms']) for side in (before, after)]
    require(atoms[0] == atoms[1] and all(n == 1 for n in atoms[0].values()),
            'event atom-flow imbalance or overlap')
    require(set(e['parents']) == {c['producer'] for c in before if c['producer']},
            'missing preparation references')
    require(all(c['producer'] == eid and c['frame'] == e['frame'] for c in after),
            'wrong produced occurrence identity')
    return before, after


def _return_proof(view, p, q):
    cluster = view.cluster(p, q)
    before, after = set(), set()
    for eid in cluster:
        before.update(view.events[eid]['before'])
        after.update(view.events[eid]['after'])
    internal = before & after
    before, after = sorted(before - internal), sorted(after - internal)
    supplied = {_identity(view.comp(cid)): cid for cid in before}
    if len(supplied) != len(before) or len(before) != len(after):
        return None
    aliases = {cid: supplied.get(_identity(view.comp(cid))) for cid in after}
    if None in aliases.values() or len(set(aliases.values())) != len(before):
        return None
    return dict(events=cluster, before=before, after=after, aliases=aliases,
                external_preparation_events=sorted({parent for eid in cluster
                    for parent in view.events[eid]['parents']} - set(cluster)))


def describe_transfer(view, cid):
    """Describe actual HX -> SAME H -> destination, preserving all event partners.

    Missing evidence yields an explicit UNRESOLVED record. An observed unconsumed
    isolated H is CENSORED, never a fabricated transfer. Preparation references are
    transitive through source ``events.parents``; they must be expanded for a NET.
    """
    result = dict(component=cid, classification='UNRESOLVED', compound_flow_proved=False,
                  elementary_mechanism='NOT_PROVED', exact_return=None)
    try:
        h = view.comp(cid)
        require(h['formula'] == 'H' and len(h['atoms']) == 1 and not h['bonds'], 'not isolated H')
        atom, p, q = h['atoms'][0], h['producer'], view.consumers.get(cid)
        result.update(atom=atom, provider=p, consumer=q)
        pb, pa = _sides(view, p)
        require(_containing(pa, atom)['id'] == cid, 'wrong produced SAME H occurrence')
        donor = _containing(pb, atom)
        dn = sorted(set(neighbors(donor, atom)))
        require(dn, 'missing donor H bonds')
        result.update(donor=donor['id'], donor_neighbors=dn, donor_bonds=_bonds(donor, atom),
                      donor_residual_pieces=_pieces(set(donor['atoms']) - {atom}, pa),
                      provider_event=view.events[p], born_frame=h['frame'])
        if q is None:
            result.update(classification='CENSORED', censor_frame=view.frames - 1,
                          reason='No actual consumer in the observed source bank; end-censored isolated H.')
            return result
        qb, qa = _sides(view, q)
        require(_containing(qb, atom)['id'] == cid, 'wrong consumed SAME H occurrence')
        require(view.events[p]['frame'] == h['frame'] < view.events[q]['frame'], 'wrong H chronology')
        product = _containing(qa, atom)
        an = sorted(set(neighbors(product, atom)))
        require(an, 'missing destination H bonds')
        acceptors = sorted({_containing(qb, neighbor)['id'] for neighbor in an})
        require(cid not in acceptors, 'H cannot be its own acceptor')
        result.update(product=product['id'], acceptors=acceptors, acceptor_neighbors=an,
                      product_bonds=_bonds(product, atom),
                      product_source_pieces=_pieces(set(product['atoms']) - {atom}, qb),
                      consumer_event=view.events[q], consumed_frame=view.events[q]['frame'],
                      preparation_events=sorted((set(view.events[p]['parents']) |
                                                set(view.events[q]['parents'])) - {p, q}),
                      net_scope='Source prerequisite DAG required; pair alone is not asserted closed.')
        xs, bs = counterpart(donor, atom, pa), counterpart(product, atom, qb)
        simple = (len(dn) == len(an) == len(xs) == len(bs) == 1 and bs == acceptors)
        if simple:
            simple = (_unchanged([c for c in pb if c['id'] != donor['id']],
                                 [c for c in pa if c['id'] not in (cid, xs[0])]) and
                      _unchanged([c for c in qb if c['id'] not in (cid, bs[0])],
                                 [c for c in qa if c['id'] != product['id']]))
        kind = ('MULTICENTER' if len(dn) != 1 or len(an) != 1 else
                'SIMPLE_TRANSFER' if simple else 'COUPLED_TRANSFER')
        result.update(classification=kind, topology_class=kind, compound_flow_proved=True,
                      unique_donor_atom=len(dn) == 1, unique_acceptor_atom=len(an) == 1,
                      scope=('Whole compounds and same H known; bonded atom site is nonunique.'
                             if kind == 'MULTICENTER' else 'Whole compounds and bonded H sites known.'))
        # A full return necessarily restores the donor containing this SAME H.
        # This cheap test avoids expanding long unrelated preparation branches.
        if _identity(donor) == _identity(product):
            proof = _return_proof(view, p, q)
            if proof is not None:
                result.update(classification='EXACT_RETURN', exact_return=proof)
    except (ValueError, KeyError) as exc:
        result.update(classification='UNRESOLVED', compound_flow_proved=False, reason=str(exc))
    return result


def _check_old(view, row, result, step_fs):
    """Reproduce EVERY historical row independently; never rewrite its status."""
    cid, atom, p, q, lifetime, donor, xs, product, bs, ns, state = row
    h = view.comp(cid)
    require(h['atoms'] == (atom,) and h['producer'] == p and view.consumers.get(cid) == q,
            'old H identity/provider/consumer mismatch')
    pb, pa = ([view.comp(i) for i in view.events[p][side]] for side in ('before', 'after'))
    actual = _containing(pb, atom)
    dn = neighbors(actual, atom)
    residuals = counterpart(actual, atom, pa)
    require(actual['id'] == donor and residuals == json.loads(xs), 'old donor/residual mismatch')
    if q is None:
        an, acceptors, end, expected = [], [], view.frames - 1, 'NOT_READY_censored'
        require(product is None, 'censored old product')
    else:
        qb, qa = ([view.comp(i) for i in view.events[q][side]] for side in ('before', 'after'))
        destination = _containing(qa, atom)
        require(destination['id'] == product, 'old SAME-H product mismatch')
        an, acceptors = neighbors(destination, atom), counterpart(destination, atom, qb)
        end = view.events[q]['frame']
        ready = len(dn) == len(an) == len(residuals) == len(acceptors) == 1
        expected = 'READY' if ready else 'NOT_READY_ambiguous_counterpart'
    require(json.loads(bs) == acceptors and json.loads(ns) == [dn, an] and state == expected,
            'old acceptor/neighbors/status mismatch')
    require(lifetime == (end - h['frame']) * step_fs, 'old lifetime mismatch')
    require(result.get('atom') == atom and result.get('donor') == donor and
            result.get('product') == product, 'new/old actual compound mapping mismatch')


def build_run(database, output):
    """Write a NEW per-occurrence bank, with full coverage and immutable source seals."""
    database, output = Path(database).resolve(), Path(output).resolve()
    require(not output.exists() and not output.with_suffix('.partial').exists(), 'output already exists')
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    source_files = _physical_hashes(database)
    source_hash = source_files[str(database)]
    print(f'{database.stem}: checking seals / loading source views', flush=True)
    with read_db(database) as db:
        seals = dict(db.execute('select * from completion'))
        require(seals.get('state') == 'complete' and seals.get('integrity_version') == '2',
                'requires complete v2 sealed source bank')
        require(table_hash(db) == seals['table_sha256'] and derived_hash(db) == seals['derived_sha256'],
                'source completion seal mismatch')
        original = Path(json.loads(seals['input_record'])['path'])
        original_hash = immutable_hash(original)
        require(original_hash == seals['source_sha256'], 'original source hash mismatch')
        step_fs = json.loads(seals['input_config'])['step_fs']
        view = FlowView(db)
        counts, cross, topology = Counter(), Counter(), Counter()
        coverage = hashlib.sha256()
        partial = output.with_suffix('.partial')
        out = sqlite3.connect(partial)
        try:
            out.executescript('''CREATE TABLE hydrogen_flow(component INTEGER PRIMARY KEY,
                atom INTEGER, provider INTEGER, consumer INTEGER, old_status TEXT,
                classification TEXT, compound_flow_proved INTEGER, evidence TEXT);
                CREATE TABLE completion(key TEXT PRIMARY KEY, value TEXT);''')
            batch = []
            for number, row in enumerate(db.execute('select * from hydrogen order by component'), 1):
                result = describe_transfer(view, row[0])
                _check_old(view, row, result, step_fs)
                result['lifetime_fs'] = row[4]  # provenance only; never a classifier input
                counts[result['classification']] += 1
                cross[(row[-1], result['classification'])] += 1
                topology[result.get('topology_class', result['classification'])] += 1
                coverage.update((packed(row) + '\n').encode())
                batch.append((row[0], row[1], row[2], row[3], row[-1], result['classification'],
                              int(result['compound_flow_proved']), packed(result)))
                if len(batch) == 2000:
                    out.executemany('insert into hydrogen_flow values(?,?,?,?,?,?,?,?)', batch)
                    batch.clear()
                if number % 100000 == 0:
                    out.commit()
                    print(f'{database.stem}: {number:,} H checked ({time.time()-started:.0f}s)', flush=True)
            out.executemany('insert into hydrogen_flow values(?,?,?,?,?,?,?,?)', batch)
            out.commit()
            isolated = sum(row[4] == 'H' for row in view.rows.values())
            require(sum(counts.values()) == isolated, 'isolated H / old H row coverage mismatch')
            # Full ordered comparison, not sampled output checks.
            output_counts, output_hash = Counter(), hashlib.sha256()
            checked = 0
            for old, new in zip(db.execute('select * from hydrogen order by component'),
                                out.execute('select * from hydrogen_flow order by component')):
                evidence = json.loads(new[7])
                require(new[:4] == (old[0], old[1], old[2], old[3]) and new[4] == old[-1],
                        'persisted old-row coverage mismatch')
                require(new[5] == evidence['classification'] and new[6] == evidence['compound_flow_proved'] and
                        evidence['component'] == old[0] and evidence['lifetime_fs'] == old[4],
                        'persisted evidence mismatch')
                output_counts[new[5]] += 1
                output_hash.update((packed(new) + '\n').encode())
                checked += 1
            require(checked == isolated == out.execute('select count(*) from hydrogen_flow').fetchone()[0]
                    and output_counts == counts, 'persisted full coverage/count mismatch')
            final = Counter(row[4] for cid, row in view.rows.items()
                            if cid not in view.consumers and row[4] in TARGETS)
            summary = dict(schema=SCHEMA, source=str(database), source_sha256=source_hash,
                           source_files_sha256=source_files,
                           original_source=str(original), original_source_sha256=original_hash,
                           source_completion_seals=seals, occurrences=isolated, classifications=dict(counts),
                           topology_classes=dict(topology), old_to_new=[dict(old=a, new=b, count=n)
                               for (a, b), n in sorted(cross.items())],
                           old_hydrogen_rows_sha256=coverage.hexdigest(),
                           output_rows_sha256=output_hash.hexdigest(), coverage_checked=checked,
                           final_targets={f: final[f] for f in TARGETS}, targets_unchanged=True,
                           source_unchanged=(_physical_hashes(database) == source_files and
                                             immutable_hash(original) == original_hash),
                           elapsed_seconds=round(time.time() - started, 2), limits=LIMITS)
            require(summary['source_unchanged'], 'source bank bytes changed')
            out.execute('insert into completion values(?,?)', ('summary', packed(summary)))
            out.execute('insert into completion values(?,?)', ('state', 'complete'))
            out.commit()
            require(out.execute('pragma integrity_check').fetchone()[0] == 'ok', 'output integrity failure')
        finally:
            out.close()
        output_hash = digest(partial)
        partial.rename(output)
        summary['output'] = str(output)
        summary['output_sha256'] = output_hash
        # Preserve the complete seal in the runtime bank; keep the reading surface compact.
        summary['source_completion_seals'] = {k: v for k, v in seals.items()
                                              if k not in ('input_config', 'input_record', 'summary')}
        print(f'{database.stem}: COMPLETE {dict(counts)}', flush=True)
        return summary


def validate_run(output):
    """Recompute every persisted occurrence from its sealed source, without sampling."""
    output = Path(output).resolve()
    with read_db(output) as out:
        completion = dict(out.execute('select * from completion'))
        require(completion.get('state') == 'complete', 'incomplete H-flow output')
        summary = json.loads(completion['summary'])
        source = summary['source']
        require(_physical_hashes(source) == summary['source_files_sha256'], 'source file bytes changed')
        require(immutable_hash(summary['original_source']) == summary['original_source_sha256'],
                'original source bytes changed')
        counts, coverage, output_hash = Counter(), hashlib.sha256(), hashlib.sha256()
        with read_db(source) as db:
            seals = dict(db.execute('select * from completion'))
            require(seals == summary['source_completion_seals'], 'source completion changed')
            require(table_hash(db) == seals['table_sha256'] and derived_hash(db) == seals['derived_sha256'],
                    'source table/derived seal mismatch')
            view = FlowView(db)
            step_fs = json.loads(seals['input_config'])['step_fs']
            number = 0
            for old, new in zip(db.execute('select * from hydrogen order by component'),
                                out.execute('select * from hydrogen_flow order by component')):
                result = describe_transfer(view, old[0])
                _check_old(view, old, result, step_fs)
                result['lifetime_fs'] = old[4]
                expected = (old[0], old[1], old[2], old[3], old[-1], result['classification'],
                            int(result['compound_flow_proved']), packed(result))
                require(new == expected, f'persisted H-flow differs from source recomputation: {old[0]}')
                counts[new[5]] += 1
                coverage.update((packed(old) + '\n').encode())
                output_hash.update((packed(new) + '\n').encode())
                number += 1
                if number % 200000 == 0:
                    print(f'{Path(source).stem}: revalidated {number:,} H', flush=True)
            isolated = sum(r[4] == 'H' for r in view.rows.values())
            require(number == isolated == summary['occurrences'] ==
                    db.execute('select count(*) from hydrogen').fetchone()[0] ==
                    out.execute('select count(*) from hydrogen_flow').fetchone()[0], 'full coverage mismatch')
            require(dict(counts) == summary['classifications'] and
                    coverage.hexdigest() == summary['old_hydrogen_rows_sha256'] and
                    output_hash.hexdigest() == summary['output_rows_sha256'], 'row hash/count mismatch')
            final = Counter(r[4] for cid, r in view.rows.items()
                            if cid not in view.consumers and r[4] in TARGETS)
            require({f: final[f] for f in TARGETS} == summary['final_targets'], 'final inventory changed')
        require(_physical_hashes(source) == summary['source_files_sha256'], 'source changed during validation')
        require(out.execute('pragma integrity_check').fetchone()[0] == 'ok', 'output integrity failure')
    return dict(output=str(output), output_sha256=digest(output), occurrences_recomputed=number,
                classifications=dict(counts), source_banks_byte_exact=True, source_seals_verified=True,
                final_targets_unchanged=True, all_persisted_fields_match=True)


def build_all(databases, runtime, summary_path, protected_paths=(), workers=3):
    """Library orchestration only; no changes to the public CLI or terminal routes."""
    summary_path, runtime = Path(summary_path), Path(runtime)
    require(not summary_path.exists(), 'summary already exists')
    databases = [Path(p).resolve() for p in databases]
    require(len(set(databases)) == len(databases), 'duplicate input bank')
    protected = {str(Path(p).resolve()): digest(p) for p in protected_paths}
    runtime.mkdir(parents=True, exist_ok=True)
    # Persist the pre-run byte snapshot even if computation is interrupted.
    snapshot = runtime / 'protected-inputs.before.json'
    if snapshot.exists():
        require(json.loads(snapshot.read_text()) == protected, 'protected snapshot changed since prior attempt')
    else:
        snapshot.write_text(json.dumps(protected, indent=2) + '\n')
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(build_run, p, runtime / (p.stem + '.hflow.sqlite')): p for p in databases}
        for job in as_completed(jobs):
            results.append(job.result())
    require(all(digest(p) == h for p, h in protected.items()), 'protected historical/user file changed')
    counts, cross, final = Counter(), Counter(), Counter()
    for run in results:
        counts.update(run['classifications'])
        final.update(run['final_targets'])
        for entry in run['old_to_new']:
            cross[(entry['old'], entry['new'])] += entry['count']
    summary = dict(schema=SCHEMA, runs=sorted(results, key=lambda r: r['source']), workers=workers,
                   occurrences=sum(counts.values()), classifications=dict(counts),
                   old_to_new=[dict(old=a, new=b, count=n) for (a, b), n in sorted(cross.items())],
                   final_targets=dict(final), final_target_count=sum(final.values()),
                   protected_files_sha256=protected, protected_files_byte_exact=True,
                   source_banks_byte_exact=True, all_old_rows_checked=True,
                   terminal_routes_recomputed=False, old_NOT_READY_not_overwritten=True,
                   limits=LIMITS)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    return summary