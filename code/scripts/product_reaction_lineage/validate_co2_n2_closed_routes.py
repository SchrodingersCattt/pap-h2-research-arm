"""Independent raw-DAG, displayed-stage, connectivity-mapping and negative checks."""
import copy
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import networkx as nx
import numpy as np
from rdkit import Chem

from co2_n2_close_core import HERE, Database, census_rows, digest, write_json


def counts(values):
    return {int(k): int(v) for k, v in values.items()}


def atom_inventory(db, side):
    return Counter(a for cid, n in side.items() for a in db.comp(cid)['atoms'] for _ in range(n))


def check_balance(db, left, right):
    a, b = atom_inventory(db, left), atom_inventory(db, right)
    assert a == b and all(n == 1 for n in a.values()), 'atom identity imbalance'


def formula_side(db, side):
    species = Counter()
    for cid, n in side.items():
        species[db.comp(cid)['formula']] += n
    return ' + '.join((f'{n} ' if n != 1 else '') + name for name, n in sorted(species.items()))


def raw_graph_side(db, side):
    return '.'.join(sorted(db.comp(cid)['graph'] for cid, n in side.items() for _ in range(n)))


def check_payload(db, payload, elements):
    raw = db.comp(payload['id'])
    assert all(payload[k] == v for k, v in raw.items()), 'payload differs from database'
    assert payload['identity_sha256'] == hashlib.sha256(json.dumps(db.identity(payload['id']),
        separators=(',', ':')).encode()).hexdigest()
    formula = Counter()
    for symbol, n in re.findall(r'([A-Z][a-z]?)(\d*)', raw['formula']):
        formula[symbol] += int(n or 1)
    assert formula == Counter(elements[a] for a in raw['atoms'])
    pars = Chem.SmilesParserParams()
    pars.removeHs = False
    pars.sanitize = False
    mol = Chem.MolFromSmiles(payload['graph'], pars)
    assert mol is not None
    mapping = payload['graph_atom_ids']
    assert len(mapping) == mol.GetNumAtoms() and sorted(mapping) == sorted(raw['atoms'])
    edges = set()
    for atom in mol.GetAtoms():
        assert atom.GetSymbol() == elements[mapping[atom.GetIdx()]]
        assert atom.GetFormalCharge() == 0
        assert atom.GetNumExplicitHs() == atom.GetNumImplicitHs() == 0
    for bond in mol.GetBonds():
        assert bond.GetBondTypeAsDouble() == 1
        a, b = sorted((mapping[bond.GetBeginAtomIdx()], mapping[bond.GetEndAtomIdx()]))
        edges.add((a, b, 1))
    stored = set()
    for bond in raw['bonds']:
        a, b, order = map(int, bond.split('-'))
        a, b = sorted((a, b))
        stored.add((a, b, order))
    assert edges == stored, 'SMILES atom map does not reproduce original bond IDs'


def displayed_replay(db, stages, roots, target):
    live = set(roots)
    parents = {}
    original_atoms = atom_inventory(db, Counter(live))
    assert all(n == 1 for n in original_atoms.values())
    for st in stages:
        left, right = counts(st['before']), counts(st['after'])
        assert all(n == 1 for n in left.values()) and all(n == 1 for n in right.values())
        assert set(left) <= live, ('unprepared displayed reactant', st['STEP'])
        assert not set(right) & (live - set(left)), 'reused output occurrence'
        check_balance(db, left, right)
        deps = sorted({parents[c] for c in left if c in parents})
        assert deps == st['depends_on'] and all(d < st['STEP'] for d in deps)
        for cid in left:
            assert cid in parents or cid in roots
        live.difference_update(left)
        live.update(right)
        for cid in right:
            parents[cid] = st['STEP']
    assert target in live, 'target absent from displayed exit inventory'
    assert atom_inventory(db, Counter(live)) == original_atoms
    return live


def rejected(function):
    try:
        function()
    except (AssertionError, KeyError):
        return True
    raise AssertionError('Corrupted negative control was accepted')


def validate_route(item):
    filename, index_entry = item
    route = json.loads((HERE / filename).read_text())
    t = route['target']
    db = Database(t['material'], t['seed'])
    assert db.sha256 == route['provenance']['database_sha256']
    assert all(db.comp(t['component'])[k] == t[v] for k, v in (
        ('producer', 'producer'), ('born_frame', 'birth_frame'), ('graph', 'graph')))
    assert db.comp(t['component'])['atoms'] == list(map(int, t['atoms'].split(';')))
    elements = {int(k): v for k, v in route['atom_elements'].items()}
    sources = {int(k): v for k, v in route['atom_sources'].items()}
    import analyze_co2_n2 as shared
    record = next(r for r in shared.MANIFEST['records'] if r['material'] == t['material']
                  and r['seed'] == t['seed'] and r['temperature_K'] == 1666)
    types = shared.STRUCTURES['materials'][t['material']]['elements_by_lammps_type']
    with open(record['trajectory']['path']) as stream:
        frame, _, frame_zero = shared.frame_read(stream)
    assert frame == 0
    assert all(elements[a] == types[frame_zero[a][0] - 1] for a in elements)
    roots = route['initial_components']
    for cid in roots:
        c = db.comp(cid)
        assert c['producer'] == 0 and c['born_frame'] == 0
        assert c['formula'] in ('ClO4', {'DAP-2': 'C6H14N2',
            'PAP-2': 'C4H12N2', 'PAP-H2': 'C5H14N2'}[t['material']])
        for atom in c['atoms']:
            assert sources[atom] == db.sources[atom]
            assert sources[atom]['initial_component'] == cid
            assert sources[atom]['source'] in ('A', 'X')
    # Independent occurrence replay of the FULL raw ancestry, not just the target spine.
    raw_ids = route['raw_event_ids']
    assert raw_ids == sorted(set(raw_ids))
    raw_events = {eid: db.event(eid) for eid in raw_ids}
    live = set(roots)
    raw_hash = hashlib.sha256()
    initial_atoms = atom_inventory(db, Counter(roots))
    for eid in raw_ids:
        e = raw_events[eid]
        raw_hash.update((json.dumps(e, sort_keys=True, separators=(',', ':')) + '\n').encode())
        assert set(e['before']) <= live
        assert not set(e['after']) & live
        check_balance(db, Counter(e['before']), Counter(e['after']))
        for cid in e['after']:
            assert db.comp(cid)['producer'] == eid
            assert db.comp(cid)['born_frame'] == e['frame']
        live.difference_update(e['before'])
        live.update(e['after'])
    assert sorted(live) == route['raw_final_components'] and t['component'] in live
    assert atom_inventory(db, Counter(live)) == initial_atoms
    assert raw_hash.hexdigest() == route['raw_event_records_sha256']
    raw_final = Counter(db.identity(cid) for cid in live)
    # Each loop is independently zero in graph + atoms + bonds, with no formula-only shortcut.
    covered = set()
    for loop in route['removed_exact_returns']:
        assert not covered & set(loop['event_ids'])
        covered.update(loop['event_ids'])
        delta = Counter()
        for eid in loop['event_ids']:
            assert eid in raw_events
            e = raw_events[eid]
            delta.update(db.identity(c) for c in e['after'])
            delta.subtract(db.identity(c) for c in e['before'])
        assert all(n == 0 for n in delta.values())
        for out, incoming in loop['aliases']:
            assert db.identity(out) == db.identity(incoming)
    virtual = {e['id']: e for e in route['retained_events']}
    assert not set(virtual) & covered
    assert set(virtual) | covered == set(raw_events)
    # Verify all aliases against live occurrence availability, not graph labels alone.
    live = set(roots)
    found_aliases = []
    for e in route['retained_events']:
        raw = raw_events[e['id']]
        assert e['after'] == raw['after'] and e['frame'] == raw['frame']
        assert len(e['before']) == len(raw['before'])
        for expected, supplied in zip(raw['before'], e['before']):
            assert supplied in live and db.identity(expected) == db.identity(supplied)
            if expected != supplied:
                found_aliases.append(dict(event=e['id'], expected=expected, supplied=supplied))
        check_balance(db, Counter(e['before']), Counter(e['after']))
        live.difference_update(e['before'])
        live.update(e['after'])
    assert found_aliases == route['input_identity_aliases']
    assert sorted(live) == route['final_components']
    assert Counter(db.identity(c) for c in live) == raw_final
    components = {int(k): c for k, c in route['components'].items()}
    for payload in components.values():
        check_payload(db, payload, elements)
    # Compose each displayed stage from its source events independently.
    assigned = []
    graph_silent_identity_changes = 0
    for st in route['steps']:
        group = [virtual[eid] for eid in st['event_ids']]
        incidence = nx.Graph()
        for e in group:
            incidence.add_node(('event', e['id']))
            incidence.add_edges_from((('event', e['id']), ('component', cid))
                for cid in e['before'] + e['after'])
        assert nx.is_connected(incidence), 'disconnected global NET masquerading as one stage'
        assigned.extend(st['event_ids'])
        left, right = Counter(), Counter()
        for e in group:
            left.update(e['before'])
            right.update(e['after'])
        common = left & right
        left -= common
        right -= common
        assert dict(left) == counts(st['before']) and dict(right) == counts(st['after'])
        assert dict(common) == counts(st['cancelled_occurrences'])
        check_balance(db, left, right)
        # Group size is a publication diagnostic, not atom/source correctness.
        # Also replay the inside of each group; set subtraction alone is insufficient.
        inside = set(left)
        for e in group:
            assert set(e['before']) <= inside
            inside.difference_update(e['before'])
            inside.update(e['after'])
        assert inside == set(right)
        assert st['frames'] == [min(e['frame'] for e in group), max(e['frame'] for e in group)]
        assert st['netformula'] == formula_side(db, left) + ' -> ' + formula_side(db, right)
        reaction = raw_graph_side(db, left) + '>>' + raw_graph_side(db, right)
        assert st['original_graphReactionSMILES'] == st['canonical_graphReactionSMILES'] == reaction
        for key, side in [('before_payloads', left), ('after_payloads', right)]:
            assert {p['id']: p['count'] for p in st[key]} == dict(side)
            for payload in st[key]:
                assert {k: v for k, v in payload.items() if k != 'count'} == components[payload['id']]
        identity_changed = Counter(db.identity(c) for c in left.elements()) != Counter(
            db.identity(c) for c in right.elements())
        formula_silent = Counter(db.comp(c)['formula'] for c in left.elements()) == Counter(
            db.comp(c)['formula'] for c in right.elements())
        graph_silent = Counter(db.comp(c)['graph'] for c in left.elements()) == Counter(
            db.comp(c)['graph'] for c in right.elements())
        assert formula_silent == st['formula_silent'] and graph_silent == st['graph_silent']
        assert st['graph_silent_identity_change'] == (graph_silent and identity_changed)
        target_atoms = set(map(int, t['atoms'].split(';')))
        for name, side in [('before', left), ('after', right)]:
            together = any(target_atoms <= set(db.comp(cid)['atoms']) for cid in side)
            assert st['target_connectivity'][name + '_all_target_atoms_in_one_component'] == together
            if t['target'] == 'N2':
                bonded = any(set(map(int, bond.split('-')[:2])) == target_atoms
                    for cid in side for bond in db.comp(cid)['bonds'])
                assert st['target_connectivity'][name + '_target_NN_edge'] == bonded
        if st['graph_silent'] and identity_changed:
            graph_silent_identity_changes += 1
        entry = index_entry['steps'][st['STEP'] - 1]
        assert all(st[key] == value for key, value in entry.items())
    assert len(assigned) == len(set(assigned)) and set(assigned) == set(virtual)
    branch_steps = [n for b in route['branches'] for n in b['steps']]
    assert sorted(branch_steps) == list(range(1, len(route['steps']) + 1))
    for branch in route['branches']:
        assert all(route['steps'][n - 1]['branch_id'] == branch['id'] for n in branch['steps'])
    display_roots = route['displayed_initial_components']
    final_display = displayed_replay(db, route['steps'], display_roots, t['component'])
    omitted = set(roots) - set(display_roots)
    assert omitted == set(route['exact_return_only_roots'])
    assert final_display | omitted == set(route['final_components'])
    assert not final_display & omitted
    # Actual H consumers of ANY lifetime and all co-reactants are sourced above.
    db.load_consumers(10000)
    for added in route['H_consumer_additions']:
        cid = added['component']
        assert db.comp(cid)['formula'] == 'H'
        assert db.consumers[cid] == added['consumer']
        e = raw_events[added['consumer']]
        assert cid in e['before'] and added['residence_fs'] == (e['frame'] - db.comp(cid)['born_frame']) * 10
        assert added['residence_fs'] > 0
    assigned_stage = {eid: st['STEP'] for st in route['steps'] for eid in st['event_ids']}
    for link in route['grouping']['hydrogen_links']:
        cid, p, q = link['component'], link['producer'], link['consumer']
        assert cid in virtual[p]['after'] and cid in virtual[q]['before']
        assert db.comp(cid)['formula'] == 'H'
        assert link['span_fs'] == (virtual[q]['frame'] - virtual[p]['frame']) * 10
        assert assigned_stage[p] == assigned_stage[q] and link['same_stage']
    consumer = db.consumers.get(t['component'])
    death = db.event(consumer)['frame'] if consumer else None
    assert death == t['death_frame']
    assert t['residence_fs'] == ((death if death is not None else 10000) - t['birth_frame']) * 10
    singleton_exits = []
    raw_exit_by_identity = {db.identity(cid): cid for cid in route['raw_final_components']}
    exit_aliases = []
    for cid in sorted(final_display):
        raw_exit = raw_exit_by_identity[db.identity(cid)]
        if raw_exit != cid:
            exit_aliases.append(dict(displayed_component=cid, raw_exit_component=raw_exit))
        c = db.comp(raw_exit)
        if len(c['atoms']) != 1:
            continue
        consumer = db.consumers.get(raw_exit)
        end = db.event(consumer)['frame'] if consumer else None
        lifetime = ((end if end is not None else 10000) - c['born_frame']) * 10
        singleton_exits.append(dict(displayed_component=cid, raw_exit_component=raw_exit,
            atom=c['atoms'][0], formula=c['formula'],
            born_frame=c['born_frame'], consumer_event=consumer, consumed_frame=end,
            residence_fs=lifetime, censored=end is None))
    short_h_exits = [x for x in singleton_exits if x['formula'] == 'H' and
                     not x['censored'] and x['residence_fs'] <= 50]
    from orphan_h_publication import verify_publication
    publication = verify_publication(db, route)
    geometry = route['geometry']
    if geometry['source'] != 'raw trajectory':
        source = HERE / geometry['source']
        assert digest(source) == geometry['source_sha256']
        old = json.loads(source.read_text())
        assert old['geometry'] == geometry['samples']
        assert old['target']['component'] == t['component'] and old['target']['seed'] == t['seed']
    assert all(t['birth_frame'] <= g['frame'] < (t['death_frame'] or 10001) for g in geometry['samples'])
    assert t['birth_frame'] in {g['frame'] for g in geometry['samples']}
    if geometry['remeasured']:
        for g in geometry['samples']:
            xyz = {a: np.array(p) for a, p in zip(g['atoms_zero_based'], g['positions_A'])}
            cell = np.array(g['cell_A'])
            def vector(a, b):
                frac = (xyz[b] - xyz[a]) @ np.linalg.inv(cell)
                frac -= np.rint(frac)
                return min(((frac + np.array(shift)) @ cell for shift in product(range(-2, 3), repeat=3)),
                           key=np.linalg.norm)
            if t['target'] == 'N2':
                assert abs(np.linalg.norm(vector(*g['atoms_zero_based'])) - g['NN_distance_A']) < 1e-9
            else:
                v, w = (vector(g['carbon'], a) for a in g['oxygens'])
                assert np.allclose([np.linalg.norm(v), np.linalg.norm(w)], g['CO_distances_A'], atol=1e-9)
                angle = np.degrees(np.arccos(np.clip(np.dot(v, w) / np.linalg.norm(v) / np.linalg.norm(w), -1, 1)))
                assert abs(angle - g['OCO_angle_deg']) < 1e-9
    # Corruptions must fail the independent displayed proof.
    victim = next(st for st in route['steps'] if st['depends_on'])
    required = victim['depends_on'][0]
    missing = [st for st in route['steps'] if st['STEP'] != required]
    negatives = dict(missing_preparation=rejected(lambda: displayed_replay(db, missing,
        display_roots, t['component'])))
    first = route['steps'][0]
    bad_right = counts(first['after'])
    bad_right.pop(next(iter(bad_right)))
    negatives['missing_coproduct_atom_loss'] = rejected(lambda: check_balance(db,
        counts(first['before']), bad_right))
    bonded = next(c for c in components.values() if c['bonds'])
    corrupted = copy.deepcopy(bonded)
    corrupted['bonds'] = corrupted['bonds'][1:]
    negatives['same_formula_changed_bond_payload'] = rejected(lambda: check_payload(db, corrupted, elements))
    corrupted_map = copy.deepcopy(bonded)
    corrupted_map['graph_atom_ids'][0] = max(elements) + 1
    negatives['wrong_SMILES_atom_mapping'] = rejected(lambda: check_payload(db, corrupted_map, elements))
    wrong_target = next(cid for cid in roots if cid not in final_display)
    negatives['wrong_target_occurrence'] = rejected(lambda: displayed_replay(db,
        route['steps'], display_roots, wrong_target))
    h_event = next(e for e in raw_events.values() if any(db.comp(c)['formula'] == 'H' for c in e['after']))
    h_id = next(c for c in h_event['after'] if db.comp(c)['formula'] == 'H')
    without_h = Counter(h_event['after'])
    del without_h[h_id]
    negatives['isolated_H_deletion_by_name'] = rejected(lambda: check_balance(db, Counter(h_event['before']), without_h))
    assert digest(db.path) == db.sha256
    result = dict(route_id=route['route_id'], status='PASS', stats=route['stats'],
        raw_ancestry_replayed=len(raw_events), displayed_stages_replayed=len(route['steps']),
        mapped_component_graphs_verified=len(components), exact_return_groups_verified=len(route['removed_exact_returns']),
        graph_silent_but_identity_changed_stages=graph_silent_identity_changes,
        original_SMILES_equals_formula_payloads=True, every_displayed_reactant_prepared=True,
        all_sideproducts_atom_balanced=True, retained_and_removed_events_partition_raw=True,
        database_unchanged=True, target_residence_fs=t['residence_fs'],
        boundary_singleton_lifetimes=singleton_exits, short_H_subsystem_exits=len(short_h_exits),
        source_validation_status='PASS', publication_status=publication['status'], publication=publication,
        final_display_to_raw_exit_aliases=exit_aliases,
        target_geometry='Existing hashed geometry reused' if not geometry['remeasured'] else 'Raw sparse geometry measured',
        negative_controls=negatives)
    print('PASS', route['route_id'], len(route['steps']), 'stages', flush=True)
    return result


def absence(job):
    material, seed, expected_hash = job
    db = Database(material, seed)
    assert db.sha256 == expected_hash
    count = db.db.execute("SELECT count(*) FROM components WHERE formula='N2'").fetchone()[0]
    assert count == 0
    return dict(material=material, seed=seed, product='N2', status='NOT_OBSERVED',
                checked_component_count=0, database_sha256=db.sha256)


if __name__ == '__main__':
    audit = json.loads((HERE / 'co2_n2_closed_routes.audit.json').read_text())
    index = json.loads((HERE / 'co2_n2_closed_routes.index.json').read_text())
    assert audit['policy'] == index['policy']
    assert audit['material_product_status'] == index['material_product_status']
    assert len(audit['routes']) == len(index['routes'])
    jobs = []
    for route, entry in zip(audit['routes'], index['routes']):
        assert route['route_id'] == entry['route_id'] and route['target'] == entry['target']
        path = f"co2_n2_closed_{route['route_id']}.work.json"
        assert json.loads((HERE / path).read_text()) == route
        jobs.append((path, entry))
    assert {(r['material'], r['product']) for r in audit['routes']} == {
        ('DAP-2', 'CO2'), ('PAP-2', 'CO2'), ('PAP-H2', 'CO2'), ('PAP-2', 'N2'), ('PAP-H2', 'N2')}
    census = json.loads((HERE / 'co2_n2_census.audit.json').read_text())
    absent_jobs = [(p['material'], p['seed'], p['database_sha256']) for p in census['provenance']
        if p['material'] == 'DAP-2' or (p['material'] == 'PAP-H2' and p['seed'] == 26083101)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        checks = list(pool.map(validate_route, jobs))
        absent = list(pool.map(absence, absent_jobs))
    result = dict(status='PASS', schema='source-closed-stage-validation-v1',
        source_validation_status='PASS',
        publication_status='PASS' if all(c['publication_status']=='PASS' for c in checks) else 'NOT_READY',
        audit_sha256=digest(HERE / 'co2_n2_closed_routes.audit.json'),
        index_sha256=digest(HERE / 'co2_n2_closed_routes.index.json'),
        route_checks=checks, absent_N2_checks=absent,
        coverage='Six representative routes if the different-X PAP-2 CO2 alternative is included; '
            'not exhaustive pathway or mechanism coverage.',
        compactness='N2 source closure passes, but the full detailed preparation networks remain long.')
    write_json('co2_n2_closed_routes.validation.json', result, pretty=True)
    print('PASS: all raw ancestry, displayed source closure, mapped SMILES, and negative controls', flush=True)