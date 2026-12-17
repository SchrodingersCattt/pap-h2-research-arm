"""Narrow read-only exact-pair checks; outputs only in the lineage analysis directory."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import analyze_co2_n2 as s
from build_co2_n2_addendum import compose

from lineage_paths import ANALYSIS_DIR, resolve_historical_data_path

HERE = ANALYSIS_DIR


def check_net(es, cs):
    es = sorted(es, key=lambda e: (e['frame'], e['id']))
    out = compose(es, cs)
    atoms = lambda side: Counter(a for c, n in side.items() for a in cs[int(c)]['atoms'] for _ in range(n))
    inv = Counter(out['before'])
    for e in es:
        b, a = Counter(e['before']), Counter(e['after'])
        assert not b - inv
        assert atoms(b) == atoms(a)
        inv -= b
        inv.update(a)
    assert inv == Counter(out['after'])
    assert atoms(out['before']) == atoms(out['after'])
    assert all(n == 1 for n in atoms(out['before']).values())
    assert atoms(out['net_before']) == atoms(out['net_after'])
    for ret in out['exact_identity_returns']:
        assert all(cs[ret['before']][k] == cs[ret['after']][k] for k in ('atoms', 'bonds', 'graph'))
    if not out['net_before'] and not out['net_after']:
        out['exact_net_equation'] = '0 -> 0 (exact atom/bond/graph return; no net reaction)'
    # The local selections must be connected by actual component occurrences.
    reached = {es[0]['id']}
    while True:
        cids = {c for e in es if e['id'] in reached for side in ('before', 'after') for c in e[side]}
        new = {e['id'] for e in es if cids.intersection(e['before'] + e['after'])}
        if new <= reached:
            break
        reached |= new
    out['connected_event_group'] = len(reached) == len(es)
    out['boundary'] = {side: [dict(cid=c, count=n, formula=cs[c]['formula'], atoms=cs[c]['atoms'])
                              for c, n in out[side].items()] for side in ('net_before', 'net_after')}
    out['singleton_boundary'] = {side: [x for x in out['boundary'][side] if len(x['atoms']) == 1]
                                 for side in out['boundary']}
    out['validation'] = 'PASS: individual and net atom balance; chronological occurrence replay; disjoint boundary; exact atom/bond/graph cancellation only'
    return out


def geometry(rec, frames, pair, material):
    result = []
    types = s.STRUCTURES['materials'][material]['elements_by_lammps_type']
    with Path(rec['trajectory']['path']).open() as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            assert line.strip() == 'ITEM: TIMESTEP'
            frame = int(f.readline()) // 100
            if frame > max(frames):
                break
            if frame not in frames:
                assert f.readline().strip() == 'ITEM: NUMBER OF ATOMS'
                n = int(f.readline())
                for _ in range(n + 5):
                    f.readline()
                continue
            f.seek(pos)
            frame, cell, raw = s.frame_read(f)
            a, b = pair
            assert types[raw[a][0]-1] == types[raw[b][0]-1] == 'N'
            frac = (raw[b][1] - raw[a][1]) @ np.linalg.inv(cell)
            frac -= np.rint(frac)
            distance = min(np.linalg.norm((frac + np.array([i, j, k])) @ cell)
                           for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1))
            result.append(dict(frame=frame, time_ps=frame / 100, NN_distance_A=float(distance)))
    assert [r['frame'] for r in result] == sorted(frames)
    return result


def analyze(filename, expected_pair, groups, milestone_ids):
    path = HERE / filename
    d = json.loads(path.read_text())
    target = d['target']
    pair = sorted(map(int, target['atoms'].split(';')))
    assert pair == expected_pair
    cs = {int(k): v for k, v in d['components'].items()}
    es = d['events']
    byid = {e['id']: e for e in es}
    dbpath = HERE / f"full_dag_{target['material']}_{target['seed']}.sqlite"
    checksum = s.digest(dbpath)
    db = s.connect(dbpath)
    birth = target['birth_frame']
    owners = {}
    for p in d['atom_paths']:
        atom = p['atom']
        assert atom in pair
        src = db.execute('SELECT initial_component,source,source_unit FROM sources WHERE atom=?', (atom,)).fetchone()
        assert src[0] == p['component_path'][0] and src[2] == p['source_unit']
        arr = np.full(birth + 1, -1, dtype=int)
        for i, cid in enumerate(p['component_path']):
            c = cs[cid]
            r = db.execute('SELECT * FROM components WHERE id=?', (cid,)).fetchone()
            assert (r[0], r[1], json.loads(r[2]), json.loads(r[3]), r[4], r[5], r[6]) == (cid, c['graph'], c['atoms'], c['bonds'], c['formula'], c['producer'], c['born_frame'])
            assert atom in c['atoms']
            end = cs[p['component_path'][i+1]]['born_frame'] if i+1 < len(p['component_path']) else birth+1
            assert np.all(arr[c['born_frame']:end] == -1)
            arr[c['born_frame']:end] = cid
            if c['producer']:
                e = byid[c['producer']]
                assert cid in e['after'] and e['frame'] == c['born_frame']
                assert [x for x in e['before'] if atom in cs[x]['atoms']] == [p['component_path'][i-1]]
        assert np.all(arr >= 0) and arr[-1] == target['component']
        owners[atom] = arr
    # Validate all archived spine events against the database, not only selected milestones.
    for e in es:
        r = db.execute('SELECT frame,before_ids,after_ids FROM events WHERE id=?', (e['id'],)).fetchone()
        assert (r[0], json.loads(r[1]), json.loads(r[2])) == (e['frame'], e['before'], e['after'])
        assert Counter(a for c in e['before'] for a in cs[c]['atoms']) == Counter(a for c in e['after'] for a in cs[c]['atoms'])
    a, b = pair
    shared = owners[a] == owners[b]
    bond_cids = {c for c, v in cs.items() if any(set(map(int, edge.split('-')[:2])) == set(pair) for edge in v['bonds'])}
    bonded = shared & np.isin(owners[a], list(bond_cids))
    def transitions(state):
        out = []
        for f in np.flatnonzero(state[1:] != state[:-1]) + 1:
            cids = sorted({int(owners[x][f]) for x in pair})
            events = sorted({cs[c]['producer'] for c in cids if cs[c]['born_frame'] == f})
            out.append(dict(frame=int(f), time_ps=int(f)/100, present=bool(state[f]), event_ids=events,
                            before_cids=sorted({int(owners[x][f-1]) for x in pair}), after_cids=cids))
        return out
    ts = transitions(bonded)
    starts = [x['frame'] for x in ts if x['present']]
    stops = [x['frame'] for x in ts if not x['present']] + [birth]
    assert len(starts) == len(stops)
    episodes = [dict(start_frame=lo, end_frame_exclusive=hi, start_ps=lo/100, end_ps=hi/100,
                     bonded_duration_fs=(hi-lo)*10) for lo, hi in zip(starts, stops)]
    assert sum(x['bonded_duration_fs'] for x in episodes) == int(bonded[:birth].sum())*10
    nets = []
    for label, ids in groups:
        net = check_net([byid[i] for i in ids], cs)
        assert net['connected_event_group']
        net['label'] = label
        net['events'] = [{**byid[i], 'equation': check_net([byid[i]], cs)['equation']} for i in ids]
        nets.append(net)
    milestones = []
    for eid in milestone_ids:
        e = byid[eid]
        for cid in e['after']:
            if set(pair) <= set(cs[cid]['atoms']):
                milestones.append(dict(event=eid, frame=e['frame'], time_ps=e['frame']/100,
                                       cid=cid, formula=cs[cid]['formula'], direct_NN_bond=cid in bond_cids))
    first = starts[0]
    first_event = byid[cs[int(owners[a][first])]['producer']]
    edges = lambda side: {tuple(map(int, z.split('-')[:2])) for c in first_event[side] for z in cs[c]['bonds']}
    rec = next(r for r in s.MANIFEST['records'] if r['material'] == target['material'] and r['seed'] == target['seed'] and r['temperature_K'] == 1666)
    geom = geometry(rec, {first-1, first, first+1}, pair, target['material'])
    db.close()
    assert checksum == s.digest(dbpath)
    return dict(target=target, sources=[{k:p[k] for k in ('atom','source_unit','initial_component','initial_formula')} for p in d['atom_paths']],
                first_shared_frame=int(np.flatnonzero(shared)[0]), first_direct_NN_frame=first,
                shared_transitions=transitions(shared), direct_NN_transitions=ts,
                shared_without_direct_NN_frames=int((shared & ~bonded).sum()),
                bonded_episodes_before_free_N2=episodes, reentries=len(starts)-1,
                total_bonded_fs_before_free_N2=int(bonded[:birth].sum())*10,
                last_uninterrupted_bonded_fs_before_free_N2=(birth-starts[-1])*10,
                first_event_bond_changes=dict(added=sorted(edges('after')-edges('before')), removed=sorted(edges('before')-edges('after'))),
                first_event=check_net([first_event], cs), local_nets=nets, key_carriers=milestones, first_bond_geometry=geom,
                validation=dict(status='PASS', frames_checked=birth+1, source_to_target_paths_checked=2,
                                spine_events_checked=len(es), database_unchanged=True),
                provenance=dict(audit=filename, audit_sha256=s.digest(path), database=str(dbpath), database_sha256=checksum,
                                trajectory=rec['trajectory'], geometry_hash_status='Trajectory manifest hash, not rehashed; nearest sampled raw coordinates read directly.'))


def run():
    pap2 = analyze('co2_n2_addendum_N2.audit.json', [1545,1578], [
        ('First joining plus actual H recapture', [329227,329294]),
        ('Loss of carbon/oxygen carriers, including the actual reverse excursion', [329980,330437,330590,330865]),
        ('Free N2 release', [332166])],
        [329227,329294,329980,330437,330590,330865,331298,331476,332166])
    h2 = analyze('co2_n2_example_PAP-H2_N2.audit.json', [3109,3492], [
        ('First 10 fs joining and actual reversal', [94575,94650]),
        ('Second joining with the two actual H recaptures', [94924,95000,95058,95111]),
        ('Last re-entry with actual H recapture', [141403,141446,141544]),
        ('Late carrier fragmentation', [174832]),
        ('O uptake and explicit Cl release', [175299,175416]),
        ('Final carbon-containing coproduct losses and N2 release', [175511,175714,175843])],
        [94575,95000,95111,141403,141544,168947,171493,171713,172016,172938,173042,174832,175299,175416,175511,175714,175843])
    assert len(h2['local_nets'][0]['exact_identity_returns']) == 2
    assert not h2['local_nets'][0]['net_before'] and not h2['local_nets'][0]['net_after']
    assert pap2['first_shared_frame'] == pap2['first_direct_NN_frame'] == 3670
    assert h2['first_shared_frame'] == h2['first_direct_NN_frame'] == 1326
    # Optional CO2 milestones: cumulative prefixes of the already verified full-initial subsystem.
    follow = json.loads((HERE/'addendum/orphan_coproduct_followup.json').read_text())
    audit = json.loads((HERE/'co2_n2_addendum_CO2.audit.json').read_text())
    assert s.digest(resolve_historical_data_path(audit['provenance']['database'])) == follow['provenance']['database_sha256'] == pap2['provenance']['database_sha256']
    cs = {int(k):v for k,v in follow['components'].items()}
    cs.update({int(k):v for k,v in audit['components'].items()})
    db = s.connect(resolve_historical_data_path(audit['provenance']['database']))
    es = []
    for eid in follow['CO2']['full_initial_net']['event_ids']:
        r = db.execute('SELECT frame,before_ids,after_ids FROM events WHERE id=?', (eid,)).fetchone()
        es.append(dict(id=eid, frame=r[0], before=json.loads(r[1]), after=json.loads(r[2])))
    co2 = []
    for cut in (245,303,429,446):
        net = check_net([e for e in es if e['frame']<=cut], cs)
        assert all(cs[int(c)]['producer'] == 0 for c in net['before'])
        net['through_ps'] = cut/100
        co2.append(net)
    assert co2[-1]['exact_net_equation'] == follow['CO2']['full_initial_net']['exact_net_equation']
    db.close()
    result = dict(status='PASS', atom_numbering='Zero-based DAG atom IDs; raw LAMMPS id = DAG id + 1.',
                  sampling='10 fs; intervals are half-open, stopping just before the selected free-N2 birth. Free-N2 occurrence residence reported separately.',
                  N2=[pap2,h2], CO2_cumulative_full_initial_NET=co2,
                  CO2_provenance=dict(followup='addendum/orphan_coproduct_followup.json',
                                      followup_sha256=s.digest(HERE/'addendum/orphan_coproduct_followup.json'),
                                      audit_sha256=s.digest(HERE/'co2_n2_addendum_CO2.audit.json')),
                  limits=['Topology associations and balanced local NETs, not proven elementary coupling mechanisms, charge states or bond orders.',
                          'No H deleted: transient singletons cancel only by their consumed occurrence IDs; real boundary atoms retained.',
                          'Local nets have molecular occurrence inputs, not necessarily frame0 reactants; different formulas at successive milestones do not imply unlisted stoichiometric steps.',
                          'CO2 prefixes are selected-subsystem accounting, not a simultaneous inventory of surviving coproducts.'])
    s.write_json('n2_coupling_findings.json', result)
    lines = ['# Exact-target N–N coupling findings', '', '**PASS.** Zero-based DAG atom IDs; 10 fs sampled topology. No manuscript edits, commit or push.', '']
    for d in (pap2,h2):
        t=d['target']; lines += [f"## {t['material']} seed {t['seed']}: N{t['atoms'].replace(';', '/N')}",
            f"Sources: {t['atom_sources']}. Free N2: cid{t['component']}, event{t['producer']}, frame{t['birth_frame']} ({t['birth_ps']:.2f} ps); residence {t['residence_fs']/1000:.2f} ps.",
            f"First same component: frame{d['first_shared_frame']} ({d['first_shared_frame']/100:.2f} ps). First direct N–N bond: frame{d['first_direct_NN_frame']} ({d['first_direct_NN_frame']/100:.2f} ps). These coincide here, but were checked separately; shared-without-NN frames = {d['shared_without_direct_NN_frames']}.",
            f"Bonded before free N2: total **{d['total_bonded_fs_before_free_N2']/1000:.2f} ps**, **{d['reentries']} re-entries** after initial formation; last uninterrupted segment **{d['last_uninterrupted_bonded_fs_before_free_N2']/1000:.2f} ps**.", '', 'Bonded intervals before release (ps; right endpoint excluded): ' + '; '.join(f"[{x['start_ps']:.2f}, {x['end_ps']:.2f})" for x in d['bonded_episodes_before_free_N2']) + '.', '',
            'First-event raw NET: `' + d['first_event']['equation'] + '`; event IDs ' + str(d['first_event']['event_ids']) + '.',
            'First-event component occurrences: ' + str(d['first_event']['before']) + ' → ' + str(d['first_event']['after']) + ' (cid: multiplicity).',
            'First-event bond additions/removals (DAG atom pairs): ' + str(d['first_event_bond_changes']) + '.',
            'Raw nearest-frame N–N distances: ' + '; '.join(f"{g['time_ps']:.2f} ps: {g['NN_distance_A']:.4f} Å" for g in d['first_bond_geometry']) + '.', '', '### Actual connected local NETs', '']
        for net in d['local_nets']:
            lines += [f"- {net['label']}; events {net['event_ids']}, frames {net['frames']}: **{net['exact_net_equation']}**."]
            if any(net['singleton_boundary'].values()):
                lines += ['  Explicit singleton boundary retained: ' + str(net['singleton_boundary']) + '.']
        lines += ['', '### Selected pair-bearing carriers (not a complete mechanism)', '', '| ps | frame | event | cid | formula |', '|---:|---:|---:|---:|---|']
        lines += [f"| {x['time_ps']:.2f} | {x['frame']} | {x['event']} | {x['cid']} | {x['formula']} |" for x in d['key_carriers']]
        lines += ['']
    lines += ['## Interpretation boundaries', '',
              '- PAP-2: actual molecular association produces the N–N-bearing C2HN2O4Cl carrier at 36.70 ps; H recapture at 36.71 ps gives C2H2N2O4Cl. The two-event NET describes incorporation of both different-A nitrogen atoms, not merely final detachment. Subsequent loss of carbon/oxygen carriers leaves N2H2Cl. The 36.84–36.90 ps dehydrogenation/dechlorination region has the previously audited distinct Cl identities: do not silently cancel Cl or HCl. See `addendum/orphan_coproduct_followup.json` for that bounded balance.',
              '- PAP-H2: first N–N association is a 10 fs topology excursion, not irreversible coupling. The two-event group was verified to return both exact input atom/bond/graph identities (zero net reaction). The first association also loses H3502 from atom3501, not from either target N; it cannot be assigned as a simple elementary N–H coupling. The second-joining NET and final re-entry NET retain the actual molecular association after H recapture. Extensive later chemistry is not collapsed into an invented pathway. The reported geometry supports proximity, not electronic bonding or an elementary mechanism.',
              '- All local equations are balanced in atom identities, not just elements. Singleton H in the raw first events is real in the sampled topology and is explicitly followed to its actual consumer; no H is deleted. Remaining Cl is explicit.', '', '## Optional cumulative full-initial CO2 NET milestones', '']
    for net in co2:
        lines += [f"- Through {net['through_ps']:.2f} ps: **{net['exact_net_equation']}**. {len(net['event_ids'])} selected events; frames {net['frames']}."]
    lines += ['', 'CO2 uses the existing full-initial subsystem plus the audited water-completion events; cancellation is by cid, then identical atom/bond/graph returns only. Equal formulas at 3.03 and 4.29 ps do not establish identical topology or no intervening chemistry; boundary identities remain in JSON. These are cumulative subsystem NETs, not elementary pathways or final-time coproduct inventories.', '', '## Checks', '', 'PASS: both full atom paths from frame0 checked against read-only full DAG; every ancestry event checked and atom-balanced; pair owners reconstructed at every sampled frame; same-component and direct-bond predicates tested independently; intervals summed independently; connected local group checks; chronological cid replay and disjoint boundary balances; direct raw-coordinate element/ID checks; database hashes unchanged. Compact JSON retains transition event/cid/frame identities, local boundary atom inventories and provenance.']
    (HERE/'n2_coupling_findings.md').write_text('\n'.join(lines)+'\n')
    print('PASS', [(d['target']['material'],d['first_direct_NN_frame'],d['total_bonded_fs_before_free_N2'],d['reentries']) for d in (pap2,h2)])
    for d in (pap2,h2):
        print(d['target']['material'], d['first_bond_geometry'])
        for net in d['local_nets']:
            print(net['label'], net['exact_net_equation'])
    for net in co2:
        print('CO2',net['through_ps'],net['exact_net_equation'])


if __name__ == '__main__':
    run()