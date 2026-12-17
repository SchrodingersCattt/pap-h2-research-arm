"""Final N2/CO2 representative source-closed stage graphs, not mechanism templates."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
from rdkit import Chem

from co2_n2_close_core import (HERE, Database, census_rows, complete_hydrogen_handoffs,
    digest, graph_reaction, inventory_replay, local_returns, normalized_replay,
    occurrence_boundary, render_side, stage_partition, write_json)


def graph_payload(db, cid, elements):
    """Keep the ORIGINAL graph string; explicitly map its vertices to atom IDs."""
    c = dict(db.comp(cid))
    pars = Chem.SmilesParserParams()
    pars.sanitize = False
    pars.removeHs = False
    molecule = Chem.MolFromSmiles(c['graph'], pars)
    assert molecule is not None, cid
    original, parsed = nx.Graph(), nx.Graph()
    original.add_nodes_from((a, dict(element=elements[a])) for a in c['atoms'])
    for bond in c['bonds']:
        a, b, order = map(int, bond.split('-'))
        assert a in original and b in original and order == 1
        original.add_edge(a, b, order=order)
    parsed.add_nodes_from((a.GetIdx(), dict(element=a.GetSymbol())) for a in molecule.GetAtoms())
    for atom in molecule.GetAtoms():
        assert atom.GetFormalCharge() == 0 and atom.GetNumExplicitHs() == 0
        assert atom.GetNumImplicitHs() == 0
    for bond in molecule.GetBonds():
        assert bond.GetBondTypeAsDouble() == 1
        parsed.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), order=1)
    matcher = nx.algorithms.isomorphism.GraphMatcher(parsed, original,
        node_match=nx.algorithms.isomorphism.categorical_node_match('element', ''),
        edge_match=nx.algorithms.isomorphism.categorical_edge_match('order', 0))
    assert matcher.is_isomorphic(), cid
    mapping = matcher.mapping
    assert Counter(elements[a] for a in c['atoms']) == Counter(
        atom.GetSymbol() for atom in molecule.GetAtoms())
    formula = Counter()
    for symbol, n in re.findall(r'([A-Z][a-z]?)(\d*)', c['formula']):
        formula[symbol] += int(n or 1)
    assert formula == Counter(elements[a] for a in c['atoms'])
    c['graph_atom_ids'] = [mapping[i] for i in range(molecule.GetNumAtoms())]
    c['source_units'] = sorted({db.sources[a]['source_unit'] for a in c['atoms']})
    c['identity_sha256'] = hashlib.sha256(json.dumps(db.identity(cid),
        separators=(',', ':')).encode()).hexdigest()
    return c


def read_elements(db):
    import analyze_co2_n2 as shared
    record = next(r for r in shared.MANIFEST['records'] if r['material'] == db.material
                  and r['seed'] == db.seed and r['temperature_K'] == 1666)
    types = shared.STRUCTURES['materials'][db.material]['elements_by_lammps_type']
    with Path(record['trajectory']['path']).open() as f:
        frame, _, raw = shared.frame_read(f)
    assert frame == 0
    return {a: types[t - 1] for a, (t, _) in raw.items()}, record


def existing_geometry(target):
    for name in ['co2_n2_example_DAP-2_CO2.audit.json',
                 'co2_n2_example_PAP-2_CO2.audit.json',
                 'co2_n2_example_PAP-H2_CO2.audit.json',
                 'co2_n2_example_PAP-2_N2.audit.json',
                 'co2_n2_example_PAP-H2_N2.audit.json',
                 'co2_n2_addendum_N2.audit.json']:
        data = json.loads((HERE / name).read_text())
        old = data['target']
        if (old['material'], old['seed'], old['component']) == (
                target['material'], target['seed'], target['component']):
            return dict(source=name, source_sha256=digest(HERE / name),
                        samples=data['geometry'], remeasured=False)
    return None


def sparse_geometry(target, record, elements):
    """Measured alternative: birth, +50/+100/+250/+500 fs, +1 ps if resident."""
    import numpy as np
    import analyze_co2_n2 as shared
    last = 10000 if target['death_frame'] is None else target['death_frame'] - 1
    frames = {min(target['birth_frame'] + k, last) for k in (0, 5, 10, 25, 50, 100)}
    samples = []
    atoms = list(map(int, target['atoms'].split(';')))
    with Path(record['trajectory']['path']).open() as f:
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
            frame, cell, raw = shared.frame_read(f)
            def vector(a, b):
                frac = (raw[b][1] - raw[a][1]) @ np.linalg.inv(cell)
                frac -= np.rint(frac)
                return min(((frac + np.array([i, j, k])) @ cell
                    for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)),
                    key=np.linalg.norm)
            sample = dict(frame=frame, time_ps=frame * .01, atoms_zero_based=atoms,
                positions_A=[raw[a][1].tolist() for a in atoms], cell_A=cell.tolist())
            if target['target'] == 'N2':
                sample['NN_distance_A'] = float(np.linalg.norm(vector(*atoms)))
            else:
                carbon = next(a for a in atoms if elements[a] == 'C')
                oxygens = [a for a in atoms if elements[a] == 'O']
                v, w = (vector(carbon, a) for a in oxygens)
                sample.update(carbon=carbon, oxygens=oxygens,
                    CO_distances_A=[float(np.linalg.norm(v)), float(np.linalg.norm(w))],
                    OCO_angle_deg=float(np.degrees(np.arccos(np.clip(
                        np.dot(v, w) / np.linalg.norm(v) / np.linalg.norm(w), -1, 1)))))
            samples.append(sample)
    assert {s['frame'] for s in samples} == frames
    return dict(source='raw trajectory', samples=samples, remeasured=True)


def build_one(target):
    db = Database(target['material'], target['seed'])
    name = f"{target['material']}_{target['target']}_{target['seed']}_{target['component']}"
    print('BUILD', name, flush=True)
    events, roots, additions = complete_hydrogen_handoffs(db, target)
    print('CLOSED', name, len(events), 'events', len(roots), 'roots',
          len(additions), 'H-consumer additions', flush=True)
    raw_final = inventory_replay(db, events, roots)
    assert raw_final[target['component']] == 1
    kept, cycles, reduction = local_returns(db, events, roots)
    virtual, aliases, final = normalized_replay(db, kept, roots)
    print('REDUCED', name, len(kept), 'events', len(cycles), 'exact returns', flush=True)
    groups, grouping = stage_partition(db, virtual,
        chain_span_frames=5 if target['target'] == 'CO2' else 50)
    print('STAGED', name, len(groups), 'steps', flush=True)
    elements, record = read_elements(db)
    used = set(roots) | set(final) | {c for e in virtual for c in e['before'] + e['after']}
    used.update(c for alias in aliases for c in (alias['expected'], alias['supplied']))
    components = {c: graph_payload(db, c, elements) for c in sorted(used)}
    target_atoms = set(map(int, target['atoms'].split(';')))
    target_sources = {a: dict(db.sources[a], element=elements[a]) for a in sorted(target_atoms)}
    root_sources = {c: db.sources[db.comp(c)['atoms'][0]] for c in roots}
    assert all(s['source'] in ('A', 'X') for s in root_sources.values())
    for c in roots:
        assert db.comp(c)['born_frame'] == 0
        assert all(db.sources[a]['initial_component'] == c for a in db.comp(c)['atoms'])
    steps = []
    produced_by = {}
    needed_roots = set()
    live = set(roots)
    for number, group in enumerate(groups, 1):
        before, after, cancelled = occurrence_boundary(group)
        assert not set(before) - live
        assert all(n == 1 for n in before.values()) and all(n == 1 for n in after.values())
        aa = Counter(a for c in before for a in db.comp(c)['atoms'])
        bb = Counter(a for c in after for a in db.comp(c)['atoms'])
        assert aa == bb and all(n == 1 for n in aa.values())
        deps = sorted({produced_by[c] for c in before if c in produced_by})
        for c in before:
            if c not in produced_by:
                assert c in roots
                needed_roots.add(c)
        live.difference_update(before)
        live.update(after)
        for c in after:
            produced_by[c] = number
        active_targets = target_atoms & set(aa)
        if active_targets:
            labels = sorted({target_sources[a]['source_unit'] for a in active_targets})
            branch = 'Target branch — ' + ' + '.join(labels)
            if active_targets == target_atoms:
                branch = 'Joined target branch'
        else:
            branch = 'Shared co-reactant preparation'
        left_formula, right_formula = render_side(db, before), render_side(db, after)
        equation = left_formula + ' -> ' + right_formula
        steps.append(dict(STEP=number, id=f'S{number:04d}', branch=branch,
            heading=branch, kind='NET' if len(group) > 1 else 'sampled event',
            depends_on=deps, event_ids=[e['id'] for e in group],
            frames=[min(e['frame'] for e in group), max(e['frame'] for e in group)],
            before=dict(before), after=dict(after), cancelled_occurrences=dict(cancelled),
            before_payloads=[dict(count=n, **components[c]) for c, n in sorted(before.items())],
            after_payloads=[dict(count=n, **components[c]) for c, n in sorted(after.items())],
            formula=equation, netformula=equation,
            original_graphReactionSMILES=graph_reaction(db, before, after),
            canonical_graphReactionSMILES=graph_reaction(db, before, after),
            formula_silent=Counter(db.comp(c)['formula'] for c in before.elements()) ==
                Counter(db.comp(c)['formula'] for c in after.elements()),
            graph_silent=Counter(db.comp(c)['graph'] for c in before.elements()) ==
                Counter(db.comp(c)['graph'] for c in after.elements()),
            target_atoms=sorted(active_targets)))
    assert live == set(final) and target['component'] in live
    omitted_roots = set(roots) - needed_roots
    assert omitted_roots <= live
    assert Counter(db.identity(c) for c in final) == Counter(
        db.identity(c) for c in raw_final.elements())
    singleton_boundary = []
    for c in sorted(live):
        if len(db.comp(c)['atoms']) != 1:
            continue
        consumer = db.consumers.get(c)
        singleton_boundary.append(dict(component=c, formula=db.comp(c)['formula'],
            atom=db.comp(c)['atoms'][0], consumer=consumer,
            consumer_search_through_frame=db.consumer_horizon,
            note='Explicit subsystem exit; no assertion of absent downstream chemistry.'))
    raw_hash = hashlib.sha256()
    for e in events:
        raw_hash.update((json.dumps(e, sort_keys=True, separators=(',', ':')) + '\n').encode())
    geometry = existing_geometry(target) or sparse_geometry(target, record, elements)
    event_of = {e['id']: e for e in events}
    # Validate every removed cone directly with original, unaliased graph IDs.
    for cycle in cycles:
        delta = Counter()
        for eid in cycle['event_ids']:
            e = event_of[eid]
            delta.update(db.identity(c) for c in e['after'])
            delta.subtract(db.identity(c) for c in e['before'])
        assert not {i: n for i, n in delta.items() if n}
    assert len({e for cycle in cycles for e in cycle['event_ids']}) + len(kept) == len(events)
    statuses = []
    if grouping['unmerged_short_H']:
        statuses.append('Some short-H edges remain explicit at stage boundaries')
    if len(steps) > 200:
        statuses.append('Detailed source-closed network is long; not a compact mechanism')
    if grouping['largest_boundary_components'] > 12:
        statuses.append('A mandatory H dependency group exceeds the normal boundary cap')
    stats = dict(raw_events=len(events), retained_events=len(kept), exact_return_groups=len(cycles),
        raw_roots=len(roots), displayed_roots=len(needed_roots),
        displayed_root_sources=dict(Counter(root_sources[c]['source'] for c in needed_roots)),
        exact_return_only_roots=len(omitted_roots), steps=len(steps),
        net_steps=sum(s['kind'] == 'NET' for s in steps),
        formula_silent_steps=sum(s['formula_silent'] for s in steps),
        short_H_links=len(grouping['short_hydrogen_links']),
        unfolded_short_H_links=len(grouping['unmerged_short_H']),
        boundary_singletons=len(singleton_boundary),
        maximum_stage_events=grouping['largest_group_events'],
        maximum_stage_boundary=grouping['largest_boundary_components'])
    result = dict(route_id=name, header=f"{target['material']} — {target['target']}: "
        f"{target['source_relation']}-{'X oxygen' if target['target'] == 'CO2' else 'A nitrogen'} origins",
        material=target['material'], product=target['target'], target=target,
        status='SOURCE_CLOSED_DETAILED_STAGE_GRAPH', limitations=statuses,
        stats=stats, target_sources=target_sources,
        initial_components=roots, displayed_initial_components=sorted(needed_roots),
        exact_return_only_roots=sorted(omitted_roots), components=components,
        atom_elements={a: elements[a] for c in roots for a in db.comp(c)['atoms']},
        atom_sources={a: db.sources[a] for c in roots for a in db.comp(c)['atoms']},
        raw_event_ids=[e['id'] for e in events], raw_event_records_sha256=raw_hash.hexdigest(),
        raw_final_components=sorted(raw_final), retained_events=virtual,
        removed_exact_returns=cycles, input_identity_aliases=aliases,
        H_consumer_additions=additions, grouping=grouping, steps=steps,
        final_components=final, singleton_subsystem_exits=singleton_boundary,
        geometry=geometry, provenance=dict(database=str(db.path), database_sha256=db.sha256,
            trajectory=record['trajectory'], trajectory_hash_status='Existing manifest hash, not rehashed'),
        source_proof='Every displayed input is an initial A/X or an earlier displayed output. '
            'Raw occurrence replay and exact-identity reduced replay agree; all sideproducts retained.',
        boundary_scope='Asynchronous selected-subsystem exits, not simultaneous inventory at target birth.',
        smiles_policy='Original explicit-H, single-edge ReacNet connectivity string; graph_atom_ids '
            'maps each parsed vertex to the stored atom ID. No charge, bond-order or spin inference. '
            'The compatibility field canonical_graphReactionSMILES is identical to the ORIGINAL string.')
    assert digest(db.path) == db.sha256
    result['provenance']['database_unchanged'] = True
    from orphan_h_publication import attach_publication
    attach_publication(db, result)
    work_file = 'co2_n2_closed_' + name + '.work.json'
    write_json(work_file, result)
    print('DONE', name, json.dumps(stats), flush=True)
    return work_file


def default_targets(include_different_n2=False, extra_co2=False):
    rows = census_rows()
    names = ['co2_n2_example_DAP-2_CO2.audit.json',
             'co2_n2_example_PAP-2_CO2.audit.json',
             'co2_n2_example_PAP-H2_CO2.audit.json',
             'co2_n2_example_PAP-2_N2.audit.json',
             'co2_n2_example_PAP-H2_N2.audit.json']
    if include_different_n2:
        names.append('co2_n2_addendum_N2.audit.json')
    selected = []
    for name in names:
        t = json.loads((HERE / name).read_text())['target']
        selected.append(next(r for r in rows if (r['material'], r['seed'], r['component']) ==
                             (t['material'], t['seed'], t['component'])))
    if extra_co2:
        selected.append(min((r for r in rows if r['material'] == 'PAP-2' and
            r['target'] == 'CO2' and r['source_relation'] == 'different' and
            r['first_formation'] and r['residence_fs'] >= 500),
            key=lambda r: (r['birth_frame'], r['seed'], r['component'])))
    return selected


def decorate_route(route):
    """Navigation labels only: never substitute a branch summary for its steps."""
    components = {int(k): c for k, c in route['components'].items()}
    elements = {int(k): e for k, e in route['atom_elements'].items()}
    sources = {int(k): s for k, s in route['atom_sources'].items()}
    atoms = set(map(int, route['target']['atoms'].split(';')))
    needed_later = {int(cid) for st in route['steps'] for cid in st['before']}
    branches = {}
    for st in route['steps']:
        active = set(st['target_atoms'])
        units = sorted({sources[a]['source_unit'] for a in active})
        after = [components[int(c)] for c in st['after']]
        if route['target']['component'] in {c['id'] for c in after}:
            key, heading = ('release',), 'Target release'
        elif active:
            key = ('target', tuple(sorted(active)))
            heading = 'Target-atom preparation — ' + ' + '.join(units)
        else:
            carriers = [c for c in after if c['id'] in needed_later]
            if carriers:
                main = max(carriers, key=lambda c: (
                    sum(elements[a] != 'H' for a in c['atoms']), len(c['atoms']), -c['id']))
                units = sorted({sources[a]['source_unit'] for a in main['atoms'] if elements[a] != 'H'})
                if not units:
                    units = sorted({sources[a]['source_unit'] for a in main['atoms']})
                key = ('cofactor', tuple(units))
                heading = 'Co-reactant preparation — ' + ' + '.join(units)
            else:
                key, heading = ('exits',), 'Side-product completion'
        if key not in branches:
            branches[key] = dict(id=f'B{len(branches) + 1:03d}', header=heading, steps=[])
        branch = branches[key]
        branch['steps'].append(st['STEP'])
        st.update(branch_id=branch['id'], branch=heading, heading=heading)
        topology = {}
        for name in ('before', 'after'):
            payloads = [components[int(cid)] for cid in st[name]]
            topology[name + '_all_target_atoms_in_one_component'] = any(
                atoms <= set(c['atoms']) for c in payloads)
            if route['product'] == 'N2':
                topology[name + '_target_NN_edge'] = any(
                    set(map(int, bond.split('-')[:2])) == atoms
                    for c in payloads for bond in c['bonds'])
        st['target_connectivity'] = topology
        st['graph_silent_identity_change'] = st['graph_silent'] and Counter(
            c['identity_sha256'] for c in st['before_payloads']) != Counter(
            c['identity_sha256'] for c in st['after_payloads'])
    route['branches'] = list(branches.values())
    route['branch_policy'] = ('Navigation groups may interleave; stage depends_on, not branch order, '
        'defines the acyclic source proof. Every stage must be rendered once for a complete route.')
    route['compactness_status'] = 'LONG_DETAILED_NETWORK' if len(route['steps']) > 200 else 'COMPACT_REPRESENTATIVE'
    route['status'] = 'SOURCE_CLOSED_BUT_NOT_COMPACT' if len(route['steps']) > 200 else 'SOURCE_CLOSED_DETAILED_STAGE_GRAPH'
    route['complete_display_requires_all_steps'] = True
    route['singleton_exit_policy'] = ('Displayed IDs can represent an earlier identical occurrence '
        'after an exact return. The validator matches each exit to its raw boundary occurrence '
        'before looking up its true consumer and residence over 0-100 ps. A consumer listed for '
        'an earlier display ID alone must not be mistaken for the raw exit fate.')
    route['geometry_summary'] = dict(sample_count=len(route['geometry']['samples']),
        frames=[g['frame'] for g in route['geometry']['samples']])
    samples = route['geometry']['samples']
    if route['product'] == 'CO2':
        distances = [d for g in samples for d in g['CO_distances_A']]
        angles = [g['OCO_angle_deg'] for g in samples]
        route['geometry_summary'].update(CO_distance_range_A=[min(distances), max(distances)],
            OCO_angle_range_deg=[min(angles), max(angles)],
            samples_ge_160deg=sum(a >= 160 for a in angles))
    else:
        distances = [g['NN_distance_A'] for g in samples]
        route['geometry_summary']['NN_distance_range_A'] = [min(distances), max(distances)]
    return route


def assemble(files):
    routes = []
    for name in files:
        route = decorate_route(json.loads((HERE / name).read_text()))
        write_json(name, route)
        routes.append(route)
    summary = json.loads((HERE / 'co2_n2_census.audit.json').read_text())
    statuses = [dict(material=r['material'], product=r['target'], seed=r['seed'],
        status='NOT_OBSERVED' if r['component_entries'] == 0 else 'OBSERVED',
        entries=r['component_entries'], distinct_atom_sets=r['distinct_atom_sets'],
        render_path_header=r['component_entries'] > 0)
        for r in summary['summary']]
    policy = dict(scope='Representative instance routes, not all possible mechanisms.',
        time_resolution_fs=10, initial_sources='Original A organic components and X ClO4 only',
        stage_kind='NET groups compose actual event occurrences; no elementary mechanism claim.',
        reduction='Only complete graph/atom/bond-identity returns removed; actual H consumers of all '
            'lifetimes added with full ancestors before selected-target disappearance. No species-only cancellation.',
        order='Dependency order; independent branches can overlap in physical time.',
        shared_steps='Each selected event is assigned to exactly one stage per route; common branches appear once.',
        branch_labels='Target-atom preparation does NOT assert a direct N-N bond. '
            'Same-component and direct N-N-edge predicates are stored independently.',
        formula_silent='Retained with graph_atom_ids and bond payloads, even when unmapped SMILES also agree.',
        no_global_preparation_shortcut='Normal chains <=12 retained events / 500 fs / 12 boundary components '
            'and <=4 original-root inputs; CO2 uses the finer 50-fs chain cap. '
            'Mandatory H-group exceptions reported.',
        final_rendering='Main assembly handles H2O/HCl and 4 products x 3 materials x 2 representations. '
            'DAP-2 N2 is metadata only: no fictitious pathway header.')
    write_json('co2_n2_closed_routes.audit.json', dict(schema='source-closed-stage-graph-v1',
        policy=policy, material_product_status=statuses, routes=routes,
        candidate_scan='co2_n2_closed_candidate_scan.json'))
    index = []
    for i, route in enumerate(routes):
        index.append(dict(route_id=route['route_id'], route_index=i,
            audit='co2_n2_closed_routes.audit.json', material=route['material'],
            product=route['product'], header=route['header'], target=route['target'],
            status=route['status'], stats=route['stats'], limitations=route['limitations'],
            publication_status=route['publication_status'],
            publication=__import__('orphan_h_publication').summary(route['publication']),
            compactness_status=route['compactness_status'], branches=route['branches'],
            complete_display_requires_all_steps=True, geometry_summary=route['geometry_summary'],
            displayed_initial_components=route['displayed_initial_components'],
            initial_formula_inventory=dict(Counter(route['components'][str(c)]['formula']
                for c in route['displayed_initial_components'])),
            steps=[{k: s[k] for k in ('STEP', 'id', 'branch', 'heading', 'kind', 'depends_on',
                'frames', 'netformula', 'original_graphReactionSMILES',
                'canonical_graphReactionSMILES', 'formula_silent', 'graph_silent',
                'branch_id', 'target_connectivity', 'graph_silent_identity_change')}
                for s in route['steps']]))
    write_json('co2_n2_closed_routes.index.json', dict(schema='source-closed-stage-index-v1',
        policy=policy, material_product_status=statuses, routes=index,
        candidate_scan='co2_n2_closed_candidate_scan.json'), pretty=True)
    lines = ['# Source-closed N2 / CO2 representative routes', '',
        'Constructed from actual instance events, including every required co-reactant ancestry to frame 0. '
        'No global preparation-NET shortcut, invented reaction template, charge, radical or bond order. '
        'These are sampled connectivity networks, not established elementary mechanisms.', '',
        '| Material | Product / source relation | Steps | Displayed roots (raw roots) | Raw → retained events | Residence / ps |',
        '|---|---|---:|---:|---:|---:|']
    for r in routes:
        t, s = r['target'], r['stats']
        lines.append(f"| {r['material']} | {r['product']} / {t['source_relation']} | {s['steps']} | "
            f"{s['displayed_roots']} ({s['raw_roots']}) | {s['raw_events']} → {s['retained_events']} | "
            f"{t['residence_fs']/1000:.2f} |")
    lines += ['', '**DAP-2 N2: NOT OBSERVED in all three runs (metadata only; no path header).**', '',
        '## Reading and acceptance boundaries', '',
        '- `co2_n2_closed_routes.index.json`: dependency-ordered steps with branch headers and paired formula / original-connectivity SMILES.',
        '- `co2_n2_closed_routes.audit.json`: concrete per-stage graph/atom/bond payloads, graph-vertex mapping, raw event IDs, exact-return groups, identity aliases, all roots and exits.',
        '- The raw source-root count includes ions whose entire participation returns exactly. Displayed roots exclude only those absent from the retained network and proven unchanged.',
        '- Common prerequisite stages occur once, with `depends_on` references. Formula-silent atom/bond changes remain explicitly indexed.',
        '- Exit inventories are asynchronous subsystem boundaries. They are not claims that every coproduct survives until the target birth.',
        '- Long N2 source networks are not disguised as compact mechanisms. Exactness and visible intermediate preparation take precedence over a two-equation summary.', '',
        f'Coverage: **{len(routes)} representative routes**, not all source patterns, mechanisms or possible pathways.', '']
    for r in routes:
        if r['limitations']:
            lines += ['- ' + r['route_id'] + ': ' + '; '.join(r['limitations']) + '.']
    lines += ['', '## N2 compactness limit and alternatives', '',
        'The earlier PAP-2 same-A and PAP-H2 different-A examples are fully source-closed, but '
        '**the requested concise N2 presentation has not been achieved**. Their full indexed steps '
        'are complete finite stage graphs, not concise pathways. The 200-step compactness marker '
        'is a presentation diagnostic, not a chemical threshold or a proven minimum.', '',
        'The bounded scan also expanded the previously discussed PAP-2 different-A example '
        '(seed26083101, component535424, 36.90 ps): **284,536 raw events, 768 frame-0 roots, '
        '25,105 retained events before additional H-consumer closure**. It is not promoted to a '
        'short complete route. Its CH2NO2/CNO2Cl preparation and Cl/H sinks must not be replaced '
        'by coupling/release snippets or by an assertion that no Cl-consumption event exists. '
        'The PAP-H2 seed26083102 alternative required 310,493 raw / 24,839 retained events and '
        '767 roots, so the earlier seed26083103 instance was retained. These scans do not prove '
        'global minimality; see `co2_n2_closed_candidate_scan.json`.', '',
        '## Target geometry and residence', '',
        '| Route | Seed / target occurrence | Sparse geometry |',
        '|---|---|---|']
    for r in routes:
        g = r['geometry_summary']
        if r['product'] == 'CO2':
            value = f"C–O {g['CO_distance_range_A'][0]:.3f}–{g['CO_distance_range_A'][1]:.3f} Å; "
            value += f"O–C–O {g['OCO_angle_range_deg'][0]:.2f}–{g['OCO_angle_range_deg'][1]:.2f}°"
        else:
            value = f"N–N {g['NN_distance_range_A'][0]:.3f}–{g['NN_distance_range_A'][1]:.3f} Å"
        lines.append(f"| {r['material']} {r['product']} ({r['target']['source_relation']}) | "
            f"{r['target']['seed']} / {r['target']['component']} | {value} |")
    lines += ['', 'Five existing geometry sets are reused with their audit hashes; the additional '
        'different-X PAP-2 CO2 example was measured directly at six sparse frames. These checks '
        'do not validate electronic states or all intermediate geometries.', '',
        'Validation results are written separately by `validate_co2_n2_closed_routes.py`. '
        'All new files and outputs stay in this temporary directory; no commit/push.', '']
    (HERE / 'co2_n2_closed_routes.findings.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--products', nargs='+', choices=['CO2', 'N2'], default=['CO2', 'N2'])
    parser.add_argument('--include-different-n2', action='store_true')
    parser.add_argument('--extra-co2', action='store_true')
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    targets = [t for t in default_targets(args.include_different_n2, args.extra_co2)
               if t['target'] in args.products]
    files, pending = [], []
    for target in targets:
        name = f"co2_n2_closed_{target['material']}_{target['target']}_{target['seed']}_{target['component']}.work.json"
        if args.reuse and (HERE / name).exists():
            files.append(name)
        else:
            pending.append(target)
    with ProcessPoolExecutor(max_workers=min(4, args.workers)) as pool:
        files.extend(pool.map(build_one, pending))
    files.sort()
    assemble(files)