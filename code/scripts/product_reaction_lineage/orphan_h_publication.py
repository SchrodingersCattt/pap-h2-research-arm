"""Publication gate, separate from source/atom/graph correctness.

Read actual occurrences, including removed exact returns. Residence is a
measurement, never evidence for a radical or a reason to expose an H boundary.
This module does not construct, reduce, or partition the network.
"""
def describe_handoff(db, cid):
    """Prove a raw same-atom donor/acceptor exchange, not a mechanism assignment.

    All bonded neighbours are reported, including multi-neighbour graph changes.
    No lifetime cutoff or formula-based matching is used.
    """
    h = db.comp(cid)
    assert h['formula'] == 'H' and len(h['atoms']) == 1 and not h['bonds'], 'not isolated H'
    atom = h['atoms'][0]
    p, q = h['producer'], db.consumers.get(cid)
    assert p and q, 'missing donor/acceptor event'
    producer, consumer = db.event(p), db.event(q)
    assert cid in producer['after'] and cid in consumer['before'], 'wrong H occurrence'
    assert producer['frame'] == h['born_frame'] < consumer['frame'], 'wrong H chronology'

    def containing(ids, a):
        matches = [c for c in ids if a in db.comp(c)['atoms']]
        assert len(matches) == 1, 'missing or ambiguous H/neighbor identity'
        return matches[0]

    def bonded(c):
        bonds, neighbors = [], []
        for bond in db.comp(c)['bonds']:
            a, b = map(int, bond.split('-')[:2])
            if atom in (a, b):
                neighbor = b if a == atom else a
                assert neighbor != atom and neighbor in db.comp(c)['atoms'], 'invalid H bond'
                bonds.append(bond)
                neighbors.append(neighbor)
        assert neighbors, 'missing donor/acceptor H bonds'
        return bonds, sorted(set(neighbors))

    donor = containing(producer['before'], atom)
    product = containing(consumer['after'], atom)
    assert containing(producer['after'], atom) == cid, 'wrong produced H atom'
    assert containing(consumer['before'], atom) == cid, 'wrong captured H atom'
    donor_bonds, donor_neighbors = bonded(donor)
    product_bonds, acceptor_neighbors = bonded(product)
    acceptors = sorted({containing(consumer['before'], a) for a in acceptor_neighbors})
    assert cid not in acceptors, 'H cannot be its own acceptor'
    def component(c):
        return dict(component=c, formula=db.comp(c)['formula'])
    return dict(component=cid, atom=atom, producer=p, consumer=q,
        residence_fs=(consumer['frame']-producer['frame'])*10,
        donor=dict(**component(donor), neighbors=donor_neighbors, bonds=donor_bonds),
        acceptors=[dict(**component(c), neighbors=[a for a in acceptor_neighbors
            if a in db.comp(c)['atoms']]) for c in acceptors],
        product=dict(**component(product), neighbors=acceptor_neighbors, bonds=product_bonds))


def publication_check(db, route):
    db.load_consumers(10000)
    raw = {eid: db.event(eid) for eid in route['raw_event_ids']}
    virtual = {e['id']: e for e in route['retained_events']}
    stage_of = {eid: s['STEP'] for s in route['steps'] for eid in s['event_ids']}
    target = route['target']['component']
    death = db.consumers.get(target)
    horizon = db.event(death)['frame'] - 1 if death else 10000
    assert not any(target in e['before'] for e in raw.values())
    raw_h = sorted({c for e in raw.values() for c in e['before'] + e['after']
                    if db.comp(c)['formula'] == 'H'})
    prepared = set()

    def check_preparation(event_ids):
        pending = list(event_ids)
        while pending:
            eid = pending.pop()
            if eid in prepared:
                continue
            assert eid in raw, 'missing donor/acceptor preparation'
            prepared.add(eid)
            for incoming in raw[eid]['before']:
                source = db.comp(incoming)
                if source['producer']:
                    assert incoming in db.event(source['producer'])['after'], 'wrong preparation occurrence'
                    pending.append(source['producer'])
                else:
                    assert source['born_frame'] == 0 and source['formula'] != 'H', 'free H initial source'

    fates, omitted, unsourced = [], [], []
    for cid in raw_h:
        c = db.comp(cid)
        p, q = c['producer'], db.consumers.get(cid)
        if p and q:
            describe_handoff(db, cid)
        if p in raw and q in raw:
            check_preparation((p, q))
        end = db.event(q)['frame'] if q else None
        record = dict(component=cid, atom=c['atoms'][0], producer=p, consumer=q,
            born_frame=c['born_frame'], consumed_frame=end,
            residence_fs=((end if end is not None else 10000)-c['born_frame'])*10,
            censored=q is None, producer_in_route=p in raw, consumer_in_route=q in raw,
            producer_retained=p in virtual, consumer_retained=q in virtual,
            evidence='Recorded isolated connectivity occurrence only; no electronic-state assignment.')
        fates.append(record)
        if p not in raw:
            unsourced.append(cid)
        if q not in raw:
            record['scope_limit'] = ('No consumer in observed 0–100 ps; physical decision unresolved'
                if q is None else 'Consumer at/after selected-target disappearance'
                if end > horizon else 'Admissible known consumer omitted')
            omitted.append(record)
    # Validate normalized H handoffs against the ACTUAL raw input of the consumer.
    producers = {c: e['id'] for e in virtual.values() for c in e['after']}
    consumers = {c: e['id'] for e in virtual.values() for c in e['before']}
    links = []
    for cid in sorted(set(producers) | set(consumers)):
        if db.comp(cid)['formula'] != 'H':
            continue
        p, q = producers.get(cid), consumers.get(cid)
        if q is not None:
            pos = virtual[q]['before'].index(cid)
            actual = raw[q]['before'][pos]
            assert db.identity(actual) == db.identity(cid), 'wrong-atom H cancellation'
            assert db.consumers[actual] == q
        else:
            actual = None
        links.append(dict(component=cid, atom=db.comp(cid)['atoms'][0], producer=p,
            consumer=q, actual_consumer_input=actual,
            same_stage=p is not None and q is not None and stage_of[p] == stage_of[q]))
    boundaries = []
    broad = []
    for s in route['steps']:
        for side in ('before', 'after'):
            for key, n in s[side].items():
                cid = int(key)
                if db.comp(cid)['formula'] == 'H':
                    boundaries.append(dict(STEP=s['STEP'], side=side, component=cid,
                        atom=db.comp(cid)['atoms'][0], count=n,
                        decision='UNRESOLVED — consult raw H fate; no lifetime-only waiver'))
        inputs = [int(c) for c in s['before']]
        # Existing readability diagnostics, NOT chemical lifetime cutoffs.
        if (len(s['event_ids']) > 24 or
                max(sum(s['before'].values()), sum(s['after'].values())) > 12 or
                sum(db.comp(c)['producer'] == 0 for c in inputs) > 4):
            broad.append(dict(STEP=s['STEP'], events=len(s['event_ids']),
                initial_roots=sum(db.comp(c)['producer'] == 0 for c in inputs),
                boundary=max(sum(s['before'].values()), sum(s['after'].values()))))
    limits = []
    if unsourced:
        limits.append('Unsourced H reactants')
    if omitted:
        limits.append('Raw H exits lack an included actual consumer; inspect per-occurrence scope limits')
    if boundaries:
        limits.append('Bare H stage boundaries lack an affirmative physical/evidence decision')
    if broad:
        limits.append('Mandatory H dependency closure creates over-broad NETs; not a concise mechanism')
    if len(route['steps']) > 200:
        limits.append('Full source preparation remains a long network, not a concise mechanism')
    return dict(status='NOT_READY' if limits else 'PASS',
        hydrogen_display_status='NOT_READY' if unsourced or omitted or boundaries else 'NO_BARE_H',
        target_presence_horizon=horizon, target_preserved=True,
        raw_H_occurrences=len(fates), long_H_occurrences=sum(x['residence_fs'] > 50 for x in fates),
        raw_H_fates=fates, normalized_H_links=links, unsourced_H=unsourced,
        unresolved_raw_H_exits=omitted, bare_H_boundaries=boundaries,
        bare_H_steps=len({x['STEP'] for x in boundaries}), broad_NETs=broad,
        limits=limits, electronic_state_decisions=[],
        policy='No lifetime gate. Exact occurrence cancellation only. All raw H, including '
            'closed excursions and long-resident states, remain audited. A bare H or omitted '
            'known consumer is NOT READY, never waived by source balance or residence.')


def summary(check):
    return {k: v for k, v in check.items() if k not in
            ('raw_H_fates', 'normalized_H_links')}


def attach_publication(db, route):
    check = publication_check(db, route)
    route['publication'] = check
    route['publication_status'] = check['status']
    route['stats'].update(H_links=len(check['normalized_H_links']),
        raw_H_occurrences=check['raw_H_occurrences'],
        long_H_occurrences=check['long_H_occurrences'],
        bare_H_steps=check['bare_H_steps'], bare_H_boundaries=len(check['bare_H_boundaries']))
    route['limitations'].extend(check['limits'])


def verify_publication(db, route):
    check = publication_check(db, route)
    assert check == route['publication'], 'stale or falsified publication decision'
    assert route['publication_status'] == check['status']
    return summary(check)