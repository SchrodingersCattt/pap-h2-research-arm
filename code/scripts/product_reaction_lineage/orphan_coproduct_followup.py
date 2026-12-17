"""Narrow, read-only DAG follow-up; writes only adjacent temporary addenda."""
import json
from collections import Counter
from pathlib import Path
import analyze_co2_n2 as s
from build_co2_n2_addendum import compose

from lineage_paths import ANALYSIS_DIR, resolve_historical_data_path

HERE = ANALYSIS_DIR
OUT = HERE / 'addendum'


def run():
    audits = {k: json.loads((HERE / f'co2_n2_addendum_{k}.audit.json').read_text())
              for k in ('CO2', 'N2')}
    path = resolve_historical_data_path(audits['CO2']['provenance']['database'])
    checksum = s.digest(path)
    assert checksum == audits['CO2']['provenance']['database_sha256']
    assert checksum == audits['N2']['provenance']['database_sha256']
    db = s.connect(path)
    cs = {}

    def comp(cid):
        if cid not in cs:
            r = db.execute('SELECT * FROM components WHERE id=?', (cid,)).fetchone()
            cs[cid] = dict(id=r[0], graph=r[1], atoms=json.loads(r[2]),
                           bonds=json.loads(r[3]), formula=r[4], producer=r[5], born_frame=r[6])
        return cs[cid]

    def event(eid):
        r = db.execute('SELECT * FROM events WHERE id=?', (eid,)).fetchone()
        e = dict(id=r[0], frame=r[1], time_ps=r[1] / 100,
                 before=json.loads(r[2]), after=json.loads(r[3]))
        for cid in e['before'] + e['after']:
            comp(cid)
        return e

    def consumer(cid):
        # Search the full DAG, not just the selected target ancestry.
        rows = db.execute('SELECT e.id FROM events e, json_each(e.before_ids) j WHERE j.value=?', (cid,)).fetchall()
        assert len(rows) <= 1
        return event(rows[0][0]) if rows else None

    def episode(cid, expected_atom):
        c = comp(cid)
        assert c['atoms'] == [expected_atom] and c['formula'] == 'H'
        birth = event(c['producer']); death = consumer(cid)
        assert cid in birth['after'] and death is not None
        capture = [x for x in death['after'] if expected_atom in comp(x)['atoms']]
        assert len(capture) == 1
        product = comp(capture[0]); next_event = consumer(product['id'])
        return dict(atom=expected_atom, cid=cid, producer=birth, consumer=death,
                    birth_ps=c['born_frame'] / 100, death_ps=death['time_ps'],
                    singleton_residence_fs=(death['frame'] - c['born_frame']) * 10,
                    capture_product=product,
                    capture_product_next_consumer=next_event,
                    capture_product_residence_fs=(next_event['frame'] - product['born_frame']) * 10 if next_event else None,
                    source=db.execute('SELECT * FROM sources WHERE atom=?', (expected_atom,)).fetchone())

    def net(ids):
        es = sorted([event(i) for i in set(ids)], key=lambda e: (e['frame'], e['id']))
        result = compose(es, cs)
        atomcount = lambda side: Counter(a for c, n in side.items() for a in comp(c)['atoms'] for _ in range(n))
        # Independent raw-occurrence cancellation and chronological inventory replay.
        left = Counter(c for e in es for c in e['before'])
        right = Counter(c for e in es for c in e['after'])
        common = left & right
        left -= common; right -= common
        inv = left.copy()
        for e in es:
            before = Counter(e['before'])
            assert not before - inv, e
            assert atomcount(before) == atomcount(Counter(e['after']))
            inv -= before; inv.update(e['after'])
        assert inv == right and atomcount(left) == atomcount(right)
        assert all(n == 1 for n in atomcount(left).values()), 'overlapping boundary atoms'
        for ret in result['exact_identity_returns']:
            a, b = comp(ret['before']), comp(ret['after'])
            assert all(a[k] == b[k] for k in ('atoms', 'bonds', 'graph'))
        assert atomcount(result['net_before']) == atomcount(result['net_after'])
        result.update(atom_inventory_before=dict(sorted(atomcount(left).items())),
                      atom_inventory_after=dict(sorted(atomcount(right).items())),
                      distinct_atoms=sum(atomcount(left).values()),
                      boundary_singletons={side: [c for c in result[side] if len(comp(c)['atoms']) == 1]
                                           for side in ('net_before', 'net_after')},
                      validation='PASS: every event and composed net atom-balanced; chronological occurrence replay; exact atom/graph/bond returns only')
        return result

    hco2 = episode(17579, 6407)
    hn2 = episode(533704, 2338)
    assert hco2['singleton_residence_fs'] == 30 and hn2['singleton_residence_fs'] == 10
    co2ids = audits['CO2']['full_net']['event_ids']
    co2 = net(co2ids + [11666, 11726])
    local = net([11592, 11639, 11666, 11726])
    assert not any(co2['boundary_singletons'].values())
    assert all(comp(c)['producer'] == 0 for c in co2['before'])
    assert comp(17843)['atoms'] == [6305, 6407, 6517]
    assert 958 in co2['net_before'] and 13098 in co2['net_after']
    assert comp(958)['atoms'] != comp(13098)['atoms']  # donor not restored
    stages = audits['N2']['final_milestones']
    n2ids = stages[1]['event_ids']
    direct = net(n2ids + [331328])
    # Include only the actual Cl co-reactant producer, stopping at molecular inputs.
    bounded = net(n2ids + [329934, 331328])
    final = net(n2ids + stages[2]['event_ids'] + [329934, 331328])
    assert comp(531526)['atoms'] == [1376]
    assert comp(534023)['atoms'] == [2195]
    assert 531526 in direct['net_before'] and 534023 in direct['net_after']
    assert bounded['boundary_singletons']['net_after'] == [534023]
    assert final['boundary_singletons']['net_after'] == [534023]
    assert comp(531380)['formula'] == comp(534177)['formula'] == 'HCl'
    assert comp(531380)['atoms'] != comp(534177)['atoms']
    # Negative control: deleting H from the original net must break balance.
    old = net(co2ids)
    assert 6407 in old['atom_inventory_after']
    missing = Counter(old['atom_inventory_after']); missing[6407] -= 1
    assert +missing != Counter(old['atom_inventory_before'])
    used = {c for block in (co2, local, direct, bounded, final)
            for eid in block['event_ids'] for side in ('before', 'after') for c in event(eid)[side]}
    sources = {a: db.execute('SELECT * FROM sources WHERE atom=?', (a,)).fetchone()
               for c in used for a in comp(c)['atoms']}
    result = dict(status='PASS', provenance=dict(database=str(path), database_sha256=checksum,
                  input_audit_sha256={k:s.digest(HERE / f'co2_n2_addendum_{k}.audit.json') for k in audits}),
                  CO2=dict(h_episode=hco2, added_event_ids=[11666, 11726], local_net=local,
                           full_initial_net=co2, donor_restored=False, orphan_free=True),
                  N2=dict(h_episode=hn2, direct_consumer_net=direct, bounded_partner_ancestry_net=bounded,
                          through_N2_net=final, added_event_ids=[329934, 331328], orphan_free=False,
                          stop_reason='Cl2195 remains an explicit singleton. Incoming Cl1376 is a different atom; no formula cancellation. Stop at actual molecular co-reactants of event329934, not initial roots.'),
                  components={c:cs[c] for c in sorted(cs)}, atom_sources=sources,
                  negative_controls=['deleting_H6407_breaks_balance', 'Cl1376_cannot_cancel_Cl2195',
                                     'HCl1376_3692_cannot_cancel_HCl1376_2338', 'extra_C4H12N2_donor_not_restored'],
                  limits=['10 fs sampled graph occurrences; no radical, charge, elementary-transfer or artifact assignment.',
                          'Exact stoichiometric DAG subsystem, not a synchronous inventory at its final time: other coproduct consumers deliberately not followed.',
                          'CO2 roots reach frame0; N2 bounded partner ancestry stops at molecular occurrences at 36.74 ps.',
                          'No distance-based mechanism claim; no extra trajectory scan. No claim that broader N2 closure is impossible.'])
    db.close()
    assert s.digest(path) == checksum
    result['database_unchanged'] = True
    OUT.mkdir(exist_ok=True)
    (OUT / 'orphan_coproduct_followup.json').write_text(json.dumps(result, indent=2) + '\n')
    text = f'''# Narrow orphan-coproduct follow-up

Validated against the full PAP-2 seed26083101 DAG (10 fs sampling). Atom IDs are the DAG IDs, not relabelled formula identities. **No commit; prior reports/audits unchanged.**

## CO2: H is consumed, donor is not restored

- H6407 cid17579: event11592 at 2.42 ps (HO cid16647 → H cid17579 + O cid17624); singleton residence **30 fs**, immediate consumer event11726 at 2.45 ps.
- O6305 encounters A160 in event11639 at 2.43 ps: cid17398 + cid17624 → HO cid17634 + C4H11N2 cid17710. HO cid17634 contains O6305/H6517.
- Add its actual dissociation event11666 at 2.44 ps: cid17634 → O cid17794 + H cid17796. Add event11726 at 2.45 ps: cid17579 + cid17794 + cid17796 → **H2O cid17843, atoms [6305,6407,6517]**. H6517 singleton residence is 10 fs.
- Thus this is water formation in the sampled graph, not capture by/reconstitution of the extra initial donor. The extra donor cid958 (A source shown in JSON) remains represented by C4H11N2 cid13098; H6407 is in water. No electronic-state inference is made.

Local exact-occurrence NET (2.42–2.45 ps): **{local['exact_net_equation']}**.

Updated full-initial CO2 subsystem NET (selected events 0.13–4.46 ps, frame0 inputs):

**{co2['exact_net_equation']}**

Only events11666/11726 were added. No new initial co-reactants were needed. Exact returns of the two unchanged ClO4 atom/graph/bond identities are cancelled; the two A molecules are not interchangeable. All {co2['distinct_atoms']} distinct input atoms are conserved once each. No boundary singleton remains.

Water cid17843 next consumer: event{hco2['capture_product_next_consumer']['id']} at {hco2['capture_product_next_consumer']['time_ps']:.2f} ps; observed occurrence residence {hco2['capture_product_residence_fs']} fs. The NET is a selected reaction-subsystem balance, **not a claim that all listed coproduct occurrences survive to 4.46 ps**.

## DIFFERENT-A N2: H resolved, but no clean free-atom-free NET in this narrow closure

- H2338 cid533704 is born in event331298 at 36.84 ps, from N2H2Cl cid533135 → H + N2HCl cid533909. Residence **10 fs**.
- Immediate consumer event331328 at 36.85 ps: Cl1376 cid531526 + H2338 cid533704 → **HCl cid534177 [1376,2338]**.
- The cluster's outgoing Cl is **Cl2195 cid534023**, not Cl1376. Formula-only cancellation would conceal a real atom exchange and is prohibited.
- Actual incoming-Cl producer event329934 at 36.75 ps: HO cid531314 [1496,3301] + HCl cid531380 [1376,3692] → Cl1376 cid531526 + H2O cid531564 [1496,3301,3692]. These molecular inputs, born at event329787/36.74 ps, are the explicit bounded ancestry boundary; no gratuitous frame0 expansion.

H-consumer-only accounting (Cl identities differ): `{direct['exact_net_equation']}`.

Including that Cl producer (36.75–36.85 ps): `{bounded['exact_net_equation']}`.

Through N2 release event332166 at 36.90 ps: `{final['exact_net_equation']}`.

The HCl on opposite sides also has different H identities (3692 versus 2338) and **must not cancel**. These audited equations retain Cl2195 and are not suitable as orphan-free readable NETs. The HCl capture occurrence lasts {hn2['capture_product_residence_fs']} fs, with next consumer event{hn2['capture_product_next_consumer']['id']} at {hn2['capture_product_next_consumer']['time_ps']:.2f} ps. No simple free-atom-free net is obtained within this adjacent-event scope; this is not a proof about arbitrary larger network closures. The main report may omit the unresolved NET formulas rather than force a result.

## Validation and limits

PASS: full-DAG immediate-consumer lookup; residence; every event's atom balance; chronological cid inventory replay; disjoint boundary atom inventory; exact atom/graph/bond return cancellation; unchanged database SHA256; negative controls against omitted H and formula-only cancellation. JSON retains component identities, eventIDs, times, inventories and source units.

Graph-observed association only: no claim of radicals, charge, elementary transfer, or cutoff artifact, and no bond-distance assertion. The sampled residence is not a continuous-time lifetime. Product boundaries are asynchronous selected-subsystem exits; downstream unrelated chemistry is deliberately excluded. N2 ancestry is explicitly bounded, unlike the full-initial CO2 ancestry.
'''
    (OUT / 'orphan_coproduct_followup.md').write_text(text)
    loaded = json.loads((OUT / 'orphan_coproduct_followup.json').read_text())
    for block in (co2, local, direct, bounded, final):
        assert block['exact_net_equation'] in text
    assert loaded['status'] == 'PASS'
    print('PASS', co2['exact_net_equation'])
    print('N2 unresolved Cl2195:', final['exact_net_equation'])
    print('Output:', OUT)


if __name__ == '__main__':
    run()