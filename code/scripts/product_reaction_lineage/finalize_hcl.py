"""Audited, source-complete HCl NET networks; no inferred chemistry."""
import json
from collections import Counter, defaultdict
from pathlib import Path
import networkx as nx
import numpy as np
from rdkit import Chem
from ase.data import covalent_radii, atomic_numbers
import analyze_hcl as h
from lineage_paths import resolve_historical_data_path


def identity(c):
    return c['graph'], tuple(sorted(c['atoms'])), tuple(sorted(c['bonds']))


def replay(es, cs, roots, elements):
    live = set(roots)
    initial_atoms = Counter(a for cid in live for a in cs[cid]['atoms'])
    assert all(n == 1 for n in initial_atoms.values())
    last = (-1, -1)
    for e in es:
        assert (e['frame'], e['id']) > last
        last = e['frame'], e['id']
        assert set(e['before']) <= live and not set(e['after']) & live
        aa = Counter(a for cid in e['before'] for a in cs[cid]['atoms'])
        bb = Counter(a for cid in e['after'] for a in cs[cid]['atoms'])
        assert aa == bb and all(n == 1 for n in aa.values())
        assert Counter(elements[a] for a in aa.elements()) == Counter(elements[a] for a in bb.elements())
        live.difference_update(e['before'])
        live.update(e['after'])
    assert Counter(a for cid in live for a in cs[cid]['atoms']) == initial_atoms
    return live


def canonical(c, elements):
    params = Chem.SmilesParserParams()
    params.sanitize = False
    params.removeHs = False
    mol = Chem.MolFromSmiles(c['graph'], params)
    assert mol is not None
    original = nx.Graph()
    original.add_nodes_from((a, {'element': elements[a]}) for a in c['atoms'])
    for b in c['bonds']:
        a, z, order = map(int, b.split('-'))
        original.add_edge(a, z, order=order)
    def graph(m):
        g = nx.Graph()
        g.add_nodes_from((a.GetIdx(), {'element': a.GetSymbol()}) for a in m.GetAtoms())
        g.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), {'order': int(b.GetBondTypeAsDouble())}) for b in m.GetBonds())
        return g
    match = dict(node_match=nx.algorithms.isomorphism.categorical_node_match('element', ''),
                 edge_match=nx.algorithms.isomorphism.categorical_edge_match('order', 0))
    assert nx.is_isomorphic(original, graph(mol), **match), c['id']
    text = Chem.MolToSmiles(mol, canonical=True, allHsExplicit=True)
    reread = Chem.MolFromSmiles(text, params)
    assert nx.is_isomorphic(original, graph(reread), **match)
    assert sum(a.GetNumExplicitHs() + a.GetNumImplicitHs() for a in reread.GetAtoms()) == 0
    return text


def compose(es, cs):
    left = Counter(cid for e in es for cid in e['before'])
    right = Counter(cid for e in es for cid in e['after'])
    common = left & right
    left -= common
    right -= common
    netleft, netright = left.copy(), right.copy()
    returns = []
    for a in left:
        for b in right:
            if identity(cs[a]) == identity(cs[b]):
                n = min(netleft[a], netright[b])
                if n:
                    netleft[a] -= n
                    netright[b] -= n
                    returns.append(dict(before=a, after=b, count=n,
                        rule='Exact graph + atom IDs + bond identities at the boundary; original events retained.'))
    netleft, netright = +netleft, +netright
    atoms = lambda side: Counter(a for cid, n in side.items() for a in cs[cid]['atoms'] for _ in range(n))
    assert atoms(left) == atoms(right) and atoms(netleft) == atoms(netright)
    formula = lambda side: h.s.side(Counter(cs[cid]['formula'] for cid in side.elements()))
    smiles = lambda side: '.'.join(sorted(cs[cid]['canonical_graph_smiles'] for cid in side.elements()))
    # A NET stage must be connected by actual occurrence exchange.
    graph = nx.Graph()
    for e in es:
        graph.add_node(('e', e['id']))
        graph.add_edges_from((('e', e['id']), ('c', cid)) for cid in e['before']+e['after'])
    connected = nx.is_connected(graph)
    payload = lambda side: [dict(count=n, **cs[cid]) for cid, n in sorted(side.items())]
    return dict(event_ids=[e['id'] for e in es], frames=[es[0]['frame'], es[-1]['frame']],
        before=dict(left), after=dict(right), before_payloads=payload(left), after_payloads=payload(right),
        cancelled_occurrences=dict(common), exact_identity_returns=returns,
        net_before=dict(netleft), net_after=dict(netright),
        net_before_payloads=payload(netleft), net_after_payloads=payload(netright),
        full_formula=formula(left)+' -> '+formula(right),
        netformula=formula(netleft)+' -> '+formula(netright),
        canonical_graphReactionSMILES=smiles(netleft)+'>>'+smiles(netright),
        atom_balance=True, connected_occurrence_network=connected,
        label='NET (occurrence-composed; not an elementary step)')


def geometry(ex, rec):
    r = ex['target']
    requests = {ex['first_pair_birth_frame'], r['birth_frame'], r['birth_frame']+50}
    result = []
    types = h.s.STRUCTURES['materials'][r['material']]['elements_by_lammps_type']
    cutoff = h.s.MANIFEST['parameters']['ase_cutoff_mult'] * sum(covalent_radii[atomic_numbers[e]] for e in ('H', 'Cl'))
    with Path(rec['trajectory']['path']).open() as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            assert line.strip() == 'ITEM: TIMESTEP'
            frame = int(f.readline())//100
            if frame > max(requests):
                break
            if frame not in requests:
                assert f.readline().strip() == 'ITEM: NUMBER OF ATOMS'
                n = int(f.readline())
                for _ in range(n+5):
                    f.readline()
                continue
            f.seek(pos)
            frame, cell, raw = h.s.frame_read(f)
            a, b = r['hydrogen'], r['chlorine']
            assert types[raw[a][0]-1] == 'H' and types[raw[b][0]-1] == 'Cl'
            frac = (raw[b][1]-raw[a][1]) @ np.linalg.inv(cell)
            frac -= np.rint(frac)
            distance = min(np.linalg.norm((frac+np.array([i,j,k]))@cell)
                           for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1))
            assert distance < cutoff
            result.append(dict(frame=frame, time_ps=frame*.01, HCl_distance_A=float(distance),
                cutoff_A=float(cutoff), within_recorded_ASE_cutoff=True,
                atoms_zero_based=[a,b], raw_atom_ids=[a+1,b+1],
                positions_A=[raw[a][1].tolist(), raw[b][1].tolist()], cell_A=cell.tolist()))
    assert {g['frame'] for g in result} == requests
    ex['geometry'] = result
    ex['trajectory'] = rec['trajectory']
    ex['trajectory_hash_status'] = 'Manifest SHA256 recorded, not rehashed; coordinates read directly.'


def finalize():
    routes = []
    names = {'DAP-2': 'CHO2-to-Cl hydrogen transfer after complete precursor preparation',
             'PAP-2': 'HClO3-to-Cl hydrogen transfer after complete precursor preparation',
             'PAP-H2': 'C5H11N2O-to-Cl hydrogen transfer after complete precursor preparation'}
    for mat in ('DAP-2', 'PAP-2', 'PAP-H2'):
        ex = json.loads((h.OUT/f'route_{mat}.work.json').read_text())
        cs = {int(k): v for k, v in ex['components'].items()}
        es = ex['events']
        r = ex['target']
        rec = next(rec for rec in h.records() if rec['material'] == mat and rec['seed'] == r['seed'])
        with Path(rec['trajectory']['path']).open() as f:
            _, _, raw = h.s.frame_read(f)
        types = h.s.STRUCTURES['materials'][mat]['elements_by_lammps_type']
        elements = {a: types[t-1] for a, (t, xyz) in raw.items()}
        for c in cs.values():
            c['canonical_graph_smiles'] = canonical(c, elements)
        roots = sorted(cid for cid, c in cs.items() if not c['producer'])
        for cid in roots:
            assert cs[cid]['born_frame'] == 0
            for a in cs[cid]['atoms']:
                src = ex['sources'][str(a)]
                assert src['initial_component'] == cid and src['source'] in ('A', 'X')
        live = replay(es, cs, roots, elements)
        assert r['component'] in live
        assert not any(cs[cid]['formula'] in ('H', 'Cl') for cid in live)
        assert not ex['recapture_blocked']
        pair = {r['hydrogen'], r['chlorine']}
        first = min(e['frame'] for e in es if any(cs[cid]['formula']=='HCl' and set(cs[cid]['atoms'])==pair for cid in e['after']))
        # Latest chronological boundary before FIRST pair birth without orphan H.
        inventory, cuts = set(roots), []
        for i, e in enumerate(es):
            inventory.difference_update(e['before'])
            inventory.update(e['after'])
            if (e['frame'] < first and (i+1 == len(es) or es[i+1]['frame'] > e['frame'])
                    and not any(cs[cid]['formula'] == 'H' for cid in inventory)):
                cuts.append(i+1)
        cut = cuts[-1]
        stages = [compose(es[:cut], cs), compose(es[cut:], cs)]
        assert all(st['connected_occurrence_network'] for st in stages)
        assert all(not any(p['formula']=='H' for p in st['before_payloads']+st['after_payloads']) for st in stages)
        for i, st in enumerate(stages):
            st['STEP'] = i+1
            st['heading'] = 'Complete A/X precursor preparation' if i == 0 else 'First HCl formation through persistent representative and coproduct recapture (including recrossings)'
        initial = [dict(**cs[cid], source_units=sorted({ex['sources'][str(a)]['source_unit'] for a in cs[cid]['atoms']}),
                        source=ex['sources'][str(cs[cid]['atoms'][0])]['source']) for cid in roots]
        usedatoms = {a for cid in roots for a in cs[cid]['atoms']}
        ex.update(components=cs, initialcomponents=initial, complete_initial_components=roots,
            sources={str(a): ex['sources'][str(a)] for a in sorted(usedatoms)},
            first_pair_birth_frame=first, first_pair_birth_ps=first*.01,
            STEP=stages, full_net=compose(es, cs), pathname=names[mat],
            header=f'{mat} — {names[mat]}',
            status='VERIFIED_COMPLETE_SOURCE_NET; NOT_A_COMPACT_ELEMENTARY_MECHANISM',
            selection='Minimum raw full-ancestor event count among the earliest 12 >500-fs HCl entries per seed; ties by birth then seed. Re-entries allowed but all prior formation history retained. Not an exhaustive mechanism search.',
            reductions='Actual occurrence cancellation within connected NET stages, then only exact graph/atom/bond boundary returns. No original event removed. No species-only or formula-only cancellation.',
            smiles_policy='Canonicalized original explicit-H graph without sanitization; isomorphism checked against stored atoms/bonds. No inferred bond orders, charges, radicals or spin states. Unmapped graphReactionSMILES; occurrence payloads carry atom identities.',
            validation=dict(chronological_full_inventory=True, all_reactants_prepared=True,
                initial_A_X_only=True, atom_and_element_conservation=True,
                graph_smiles_isomorphism=True, free_H_at_stage_boundaries=0,
                events=len(es), roots=len(roots), connected_NET_steps=len(stages)))
        geometry(ex, rec)
        assert h.s.digest(resolve_historical_data_path(ex['database'])) == ex['database_sha256']
        print(mat, 'validated', ex['validation'], flush=True)
        for st in stages:
            print('STEP', st['STEP'], st['netformula'], flush=True)
        routes.append(ex)
    h.s.write_json('hcl_routes.audit.json', dict(schema='hcl-full-source-net-v1', routes=routes,
        scope='Three verified examples, not every possible route; complex preparation networks are NET accounting, not elementary mechanisms.'))
    h.s.write_json('hcl_routes.index.json', [dict(material=e['target']['material'], header=e['header'],
        route_index=i, audit='hcl_routes.audit.json', target=e['target'], first_pair_birth_ps=e['first_pair_birth_ps'],
        status=e['status'], validation=e['validation'], steps=[dict(STEP=st['STEP'], heading=st['heading'],
        netformula=st['netformula'], canonical_graphReactionSMILES=st['canonical_graphReactionSMILES']) for st in e['STEP']]) for i,e in enumerate(routes)])
    audit = json.loads((h.OUT/'census.audit.json').read_text())
    lines = ['# HCl source-path findings', '',
        'Scope: all nine 1666 K runs, 0–100 ps at 10 fs resolution. Exact connected H–Cl components; 500 fs is a residence diagnostic, never a census filter. Counts are occurrences, not yields. Distinct pairs are summed per run; final stocks are at 100 ps.', '',
        '| Material | Entries | Distinct pairs | End stock | ≥500 fs entries |',
        '|---|---:|---:|---:|---:|']
    for mat in ('DAP-2','PAP-2','PAP-H2'):
        rr = [r for r in audit['summary'] if r['material']==mat]
        lines.append('| '+mat+' | '+' | '.join(str(sum(r[k] for r in rr)) for k in ('entries','distinct_pairs','end_stock','entries_ge_500fs'))+' |')
    lines += ['', 'Every occurrence has H from initial organic A and Cl from initial X, with independent initial components. All 90,009 frame counts match the species sidecars. Input database SHA256 values are unchanged.', '',
        '**Acceptance boundary:** three complete-source NET examples are verified, but none is established as a compact elementary mechanism. The precursor networks are complex and cannot honestly be replaced by textbook preparation steps. Every necessary branch is retained in the audit, including singleton-H production and actual recapture. No orphan-H stage is approved. The three selected persistent occurrences are re-entries, not first formation events.', '',
        'Selection: minimum full-ancestor event count among the earliest 12 entries with >500 fs residence per seed (108 screened); not a global simplest-route claim or an exhaustive pathway classification. Exact graph/atom/bond returns alone are cancelled; all raw event proof is preserved.', '']
    for ex in routes:
        r = ex['target']
        lines += ['## '+ex['header'], '',
            f"Seed {r['seed']}; first same-pair HCl at {ex['first_pair_birth_ps']:.2f} ps; representative {r['birth_ps']:.2f} ps, residence {r['residence_fs']} fs. Full closure: {len(ex['initialcomponents'])} initial A/X components, {len(ex['events'])} events; {len(ex['recapture_additions'])} added H/Cl-recapture consumers.", '']
        for st in ex['STEP']:
            lines += [f"**NET {st['STEP']} — {st['heading']}:**", '', '`'+st['netformula']+'`', '']
        dist = {g['frame']:g['HCl_distance_A'] for g in ex['geometry']}
        lines += [f"Raw H–Cl distance at representative birth / +500 fs: {dist[r['birth_frame']]:.4f} / {dist[r['birth_frame']+50]:.4f} Å (configured ASE cutoff {ex['geometry'][0]['cutoff_A']:.3f} Å).", '']
    lines += ['## Files and checks', '',
        '- `hcl_census/summary.csv`: nine-run summary; `occurrences.csv`: every birth, death, residence, atom pair and independent A/X origin.',
        '- `hcl_routes.audit.json`: complete roots, chronological event proof, all component graph/atom/bond payloads, two connected NET steps per example, occurrence cancellations, exact returns and raw geometry.',
        '- `hcl_routes.index.json`: compact assembly index with formula and canonical original-graph reaction SMILES. Preparation SMILES are lengthy because all required branches remain present; do not omit them and call the terminal transfer a complete route.',
        '- `hcl_validation.json`: independent replay/reduction/SMILES tests and immutable-input checks.',
        '- No charges/spins or intermediate bond orders inferred. A cutoff graph and residence do not independently establish an elementary chemical mechanism.', '']
    (h.HERE/'hcl_findings.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    finalize()