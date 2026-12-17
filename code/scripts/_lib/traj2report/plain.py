"""Final-product paired equation reader over sealed source/H/generation banks.

python -m scripts._lib.traj2report.plain --output-root SOURCE_ROOT
    --destination-root FRESH_DEST --workers N

Only the full-carrier final-product backbone is displayed, not all mechanisms.
Full cases and imported precursor NETs remain in JSON and explicitly sealed SQL
sources. No old report, species database, local-state chemistry or pagination.
"""
import argparse
import hashlib
import json
import multiprocessing
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from . import equations as eq
from .cli import typing
from .core import TARGETS, component, digest, read_db, require
from .hydrogen_flow import validated_hflow
from .net import net_block
from .reaction_report import normalize_reaction, species_record
from .terminal import check_seals, packed

SCHEMA = 'plain-final-product-backbone-v2'
PROJECTION = dict(
    selected_events='actual global NET boundaries carrying final skeleton anchors through final surviving occurrence',
    order='one global dependency-topological NET pass; physical carrier occurrence continuity checked',
    state='full unsanitized typed graphs with explicit H; anchors color 1, other final atoms in carriers color 2',
    reduction='online full marked species-class loop erasure; DISPLAY equivalence, NOT physical occurrence return',
    chemistry='actual SAME-H dependency-convex full occurrence boundary; full canonical SMILES Counter cancellation',
    grouping='identical paired displayed full reaction sequence within material/product',
    omitted_from_md='full-state loops and carrier-unchanged cofactor events; never truncate at first generation',
    preserved='complete cases, ALL source NETs with ancestry masks, H evidence and sealed original source rows',
    null_policy='retained marked-state change: full boundary; missing endpoint species: endpoint_exchange_uncancelled',
    initial_target_policy='only an actual initial surviving occurrence may be empty; noninitial return to initial class retains actual endpoint NET',
    precursor_normalization='nonvisible NET species nullness not evaluated; full boundaries resolve in sealed source',
    limitations='reader backbone, NOT all chemical mechanisms or elementary steps; NETs may cross generation time; '
                'species-class return does NOT prove physical return or the same birth time; member/path counts are NOT mechanism counts; '
                'CENSORED H is not closed chemistry; no inferred charge, spin, bond order or proton/radical assignment')


def paired_reaction(record):
    """Coefficients are per full species, NEVER per formula (including isomers)."""
    def text(view):
        if view == 'graph':
            return ' -> '.join(' + '.join(t['graph'] for t in record[side]
                                         for _ in range(t['coefficient']))
                               for side in ('before', 'after'))
        return ' -> '.join(' + '.join(
            (f"{t['coefficient']} " if t['coefficient'] > 1 else '') + t[view]
            for t in record[side]) for side in ('before', 'after'))
    return (text('formula'), text('graph'))


def carrier_state(current, anchors, final_atoms, comp, symbols):
    """Whole molecules, including both disconnected N carriers; maps stay internal."""
    from rdkit import Chem
    cids = sorted(set(current.values()))
    molecules = [comp(cid) for cid in cids]
    atoms = sorted(a for c in molecules for a in c['atoms'])
    require(len(atoms) == len(set(atoms)), 'overlapping carrier components')
    index = {a: i for i, a in enumerate(atoms)}
    mol = Chem.RWMol()
    for a in atoms:
        atom = Chem.Atom(symbols[a])
        atom.SetNoImplicit(True)
        atom.SetAtomMapNum(1 if a in anchors else 2 if a in final_atoms else 0)
        mol.AddAtom(atom)
    orders = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for c in molecules:
        for a, b, order in c['bonds']:
            require(order in orders and a != b, 'invalid carrier bond')
            require(mol.GetBondBetweenAtoms(index[a], index[b]) is None, 'duplicate carrier bond')
            mol.AddBond(index[a], index[b], orders[order])
    key = Chem.MolToSmiles(mol, canonical=True)
    # Only an opaque equality signature is serialized; never marked SMILES.
    return dict(signature=hashlib.sha256(key.encode()).hexdigest(), components=cids,
                anchor_components=[[a, current[a]] for a in sorted(anchors)],
                final_atoms_in_carriers=sorted(final_atoms.intersection(atoms)))


def carrier_traces(plan, events, cases, sources, comp, symbols):
    """Advance all cases in ONE global NET pass, indexed by skeleton atom identity.

    Physical occurrence maps are never rewound when the display stack folds.
    Every physical step and each removed NET remain independently replayable.
    """
    by_anchor, traces = defaultdict(list), []
    elements = dict(H2O='O', CO2='C', N2='N', HCl='Cl')
    for bit, case in enumerate(cases):
        final = comp(case['component'])
        final_atoms = set(final['atoms'])
        anchors = {a for a in final_atoms if symbols[a] == elements[case['formula']]}
        require(len(anchors) == (2 if case['formula'] == 'N2' else 1), 'wrong skeleton anchors')
        if 'anchors' in case:
            require(set(case['anchors']) == anchors, 'case skeleton anchor mismatch')
        current = {a: sources[a][0] for a in anchors}
        require(all(not comp(cid)['producer'] and a in comp(cid)['atoms']
                    for a, cid in current.items()), 'wrong initial carrier source')
        initial = carrier_state(current, anchors, final_atoms, comp, symbols)
        traces.append(dict(anchors=anchors, final_atoms=final_atoms, current=current,
                           initial_carrier_state=initial, physical_steps=[], return_aliases=[],
                           states=[initial], positions={initial['signature']: 0}, selected_nets=[]))
        for a in anchors:
            by_anchor[a].append(bit)
    for i, ids in enumerate(plan['groups']):
        boundary = net_block(ids, events, None)
        touched = [defaultdict(dict), defaultdict(dict)]
        for side, name in zip(touched, ('before', 'after')):
            for cid in boundary[name]:
                for a in comp(cid)['atoms']:
                    for bit in by_anchor.get(a, ()):
                        require(a not in side[bit], 'duplicate anchor in NET boundary')
                        side[bit][a] = cid
        require(touched[0].keys() == touched[1].keys(), 'NET carrier case imbalance')
        for bit in sorted(touched[0]):
            trace = traces[bit]
            before, after = touched[0][bit], touched[1][bit]
            require(before.keys() == after.keys(), 'NET skeleton atom imbalance')
            require(all(trace['current'][a] == cid for a, cid in before.items()),
                    'NET before does not match current physical carrier')
            old = (trace['physical_steps'][-1]['after_state'] if trace['physical_steps']
                   else trace['initial_carrier_state'])
            trace['current'].update(after)
            new = carrier_state(trace['current'], trace['anchors'], trace['final_atoms'], comp, symbols)
            step = dict(net=i, before_state=old, after_state=new)
            trace['physical_steps'].append(step)
            signature = new['signature']
            if old['signature'] == signature:
                step['action'] = 'carrier_class_unchanged'
            elif signature in trace['positions']:
                position = trace['positions'][signature]
                removed = trace['selected_nets'][position:]
                step.update(action='species_class_loop_fold', removed_nets=removed,
                            return_state=trace['states'][position])
                for state in trace['states'][position + 1:]:
                    del trace['positions'][state['signature']]
                del trace['states'][position + 1:]
                del trace['selected_nets'][position:]
            else:
                step['action'] = 'append'
                trace['selected_nets'].append(i)
                trace['positions'][signature] = len(trace['states'])
                trace['states'].append(new)
            if step['action'] != 'append':
                trace['return_aliases'].append(dict(net=i, kind=step['action'],
                    retained_state=trace['states'][-1], physical_after_state=new,
                    same_occurrence=trace['states'][-1]['components'] == new['components'],
                    physical_return_proved=False))
    for case, trace in zip(cases, traces):
        require(set(trace['current'].values()) == {case['component']}, 'wrong final physical carrier')
        trace['final_carrier_state'] = (trace['physical_steps'][-1]['after_state']
                                       if trace['physical_steps'] else trace['initial_carrier_state'])
        # A noninitial occurrence must still have an actual endpoint equation even
        # when its entire history returns to the initial target species class.
        trace['endpoint_initial_class_return'] = False
        if not trace['selected_nets'] and case['source_dag_root']:
            last = trace['physical_steps'][-1]
            trace['selected_nets'] = [last['net']]
            trace['states'] = [last['before_state'], last['after_state']]
            trace['endpoint_initial_class_return'] = True
        trace['retained_endpoint_state'] = trace['states'][-1]
        require(trace['retained_endpoint_state']['signature'] == trace['final_carrier_state']['signature'],
                'display endpoint is not final carrier species class')
    return traces


def full_boundary_reaction(before, after):
    """Uncancelled actual NET boundary, counted by full species (never formula)."""
    sides, species = [], {}
    for side in (before, after):
        counts = Counter()
        for c in side:
            s = species_record(c)
            require(s['graph'] not in species or species[s['graph']] == s, 'conflicting species formula')
            species[s['graph']] = s
            counts[s['graph']] += 1
        sides.append(tuple(sorted(counts.items())))
    key = tuple(sides)
    terms = [[dict(species[g], coefficient=n) for g, n in side] for side in key]
    return dict(id='U' + hashlib.sha256(packed(key).encode()).hexdigest()[:20],
                key=key, before=terms[0], after=terms[1])


def _write_json(path, fields, arrays=None):
    """Stream large arrays as a single valid JSON object, not JSONL."""
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write('{')
        separator = ''
        for name, value in fields.items():
            stream.write(separator + packed(name) + ':' + packed(value))
            separator = ','
        for name, rows in (arrays or {}).items():
            stream.write(separator + packed(name) + ':[')
            comma = ''
            for row in rows:
                stream.write(comma + packed(row))
                comma = ','
            stream.write(']')
            separator = ','
        stream.write('}\n')


def audit_run(path, *, run, material, events, components, sources, symbols, cases, hrows, frames, bindings):
    """Plan once, normalize only visible NETs, stream all source NETs once.

    Component/event/root IDs explicitly address bindings.source (not deleted report
    databases). Its components.graph/formula are the complete observed species;
    events.before_ids/after_ids/parents resolve every raw reaction and preparation.
    """
    hrows = list(hrows)
    plan = eq.plan_equations(events, components, cases, hrows, frames)
    groups, owner, masks = (plan[k] for k in ('groups', 'event_group', 'masks'))
    comp = lru_cache(maxsize=32768)(lambda cid: component(components[cid]))
    require(set(sources) <= symbols.keys(), 'missing source atom typing')
    traces = carrier_traces(plan, events, cases, sources, comp, symbols)
    visible = {i for trace in traces for i in trace['selected_nets']}
    reactions, net_reactions, full_reactions, boundaries = {}, {}, {}, {}
    for i in sorted(visible):
        b = eq.boundary(groups[i], events, components, comp)
        require(all(h in plan['censored'] for h in b['isolated_H']), 'known H left open')
        boundaries[i] = b
        sides = [[comp(cid) for cid in b[k]] for k in ('before', 'after')]
        r = normalize_reaction(*sides)
        net_reactions[i] = r['id'] if r else None
        if r:
            require(r['id'] not in reactions or reactions[r['id']] == r, 'reaction hash collision')
            reactions[r['id']] = r
        full_reactions[i] = full_boundary_reaction(*sides)
    paths = {}
    inventory = []
    for bit, (case, trace) in enumerate(zip(cases, traces)):
        indexes = trace['selected_nets']
        target = species_record(comp(case['component']))
        display = []
        for position, i in enumerate(indexes):
            rid = net_reactions[i]
            r = reactions[rid] if rid else None
            mode = 'normalized_native_counter'
            if position == len(indexes) - 1 and (not r or
                    not any(t['graph'] == target['graph'] for t in r['after'])):
                mode = 'endpoint_exchange_uncancelled'
            elif not r:
                mode = 'marked_state_change_uncancelled'
            if mode != 'normalized_native_counter':
                r = full_reactions[i]
                reactions[r['id']] = r
            display.append(dict(net=i, reaction=r['id'], mode=mode))
        if indexes:
            last = boundaries[indexes[-1]]
            endpoint_cids = trace['retained_endpoint_state']['components']
            require(len(endpoint_cids) == 1 and endpoint_cids[0] in last['after'] and
                    species_record(comp(endpoint_cids[0])) == target, 'last NET lacks exact target species')
            require(any(t['graph'] == target['graph'] and t['formula'] == case['formula']
                        for t in reactions[display[-1]['reaction']]['after']), 'printed RHS lacks exact target species')
        require(indexes or not case['source_dag_root'], 'noninitial final member has zero display')
        trace['display_steps'] = display
        sequence = tuple(paired_reaction(reactions[step['reaction']]) for step in display)
        key = (case['formula'], sequence)
        group = paths.setdefault(key, dict(product=case['formula'], sequence=sequence, members=[]))
        group['members'].append([run, bit, case['component']])
        inventory.append([case['component'], case['mainline'], case['preparation_route'], case['formula']])
        origins = case['final_origins']
        require(len(origins) == len(comp(case['component'])['atoms']) and
                {o['atom'] for o in origins} == set(comp(case['component'])['atoms']), 'final origin coverage')
        for o in origins:
            require(tuple(sources[o['atom']]) == (o['initial_component'], o['role'], o['unit']),
                    'wrong initial origin identity')
    h_by_net = defaultdict(list)
    for cid, text in hrows:
        h_by_net[owner[json.loads(text)['provider']]].append(cid)
    roots = {}

    def nets():
        for i, ids in enumerate(groups):
            # Integer/set boundaries only: no millions of repeated graph conversions.
            b = net_block(ids, events, None)
            parents = sorted({owner[p] for e in ids for p in json.loads(events[e][4])} - {i})
            require(all(masks[i] & ~masks[p] == 0 for p in parents), 'missing precursor ownership')
            isolated = sorted(c for side in ('before', 'after') for c in b[side] if components[c][4] == 'H')
            require(all(c in plan['censored'] for c in isolated), 'known H left open in precursor')
            for cid in b['before']:
                if not components[cid][5] and masks[i]:
                    roots[cid] = roots.get(cid, 0) | masks[i]
            rid = net_reactions.get(i)
            b.update(net=i, parents=parents, member_mask=hex(masks[i]),
                     product_mask=plan['product_masks'][i], h_refs=h_by_net.get(i, []), isolated_H=isolated,
                     h_state='OPEN_CENSORED' if isolated else 'CLOSED_COMPOUND_NET',
                     visible=i in visible, reaction=rid,
                     null_classification=('NON_NULL' if rid else 'NULL_CHEMISTRY') if i in visible
                                         else 'NOT_EVALUATED_SEALED_SOURCE')
            yield b

    def members():
        for bit, (case, trace) in enumerate(zip(cases, traces)):
            indexes = trace['selected_nets']
            if not case['source_dag_root']:
                roots[case['component']] = roots.get(case['component'], 0) | (1 << bit)
            display = trace['display_steps']
            for step in display:
                step['h_refs'] = h_by_net.get(step['net'], [])
                step['same_h_proof'] = 'validated global NET contraction; hydrogen rows resolved by h_refs'
            yield dict(bit=bit, case=case,
                       selected_events=[e for i in indexes for e in groups[i]], selected_nets=indexes,
                       displayed_nets=indexes, display_steps=display,
                       null_nets=[i for i in indexes if not net_reactions[i]],
                       witness_net_refs=[owner.get(w['event']) if w['event'] else None for w in case['witness']],
                       initial_carrier_state=trace['initial_carrier_state'],
                       final_carrier_state=trace['final_carrier_state'],
                       physical_steps=trace['physical_steps'], return_aliases=trace['return_aliases'],
                       retained_endpoint_state=trace['retained_endpoint_state'],
                       endpoint_initial_class_return=trace['endpoint_initial_class_return'],
                       endpoint_occurrence_alias=dict(
                           retained_components=trace['retained_endpoint_state']['components'],
                           final_component=case['component'],
                           same_occurrence=trace['retained_endpoint_state']['components'] == [case['component']],
                           physical_return_proved=False),
                       zero_display=not indexes)

    summary = dict(run=run, material=material, final_members=len(cases), case_inventory=inventory,
                   source_nets=len(groups),
                   product_members=dict(Counter(c['formula'] for c in cases)),
                   selected_ancestry_nets=sum(bool(m) for m in masks), visible_nets=len(visible),
                   visible_null_nets=sum(r is None for r in net_reactions.values()),
                   h_classes=plan['h_classes'], censored_H=len(plan['censored']),
                   displayed_path_groups=sum(bool(k[1]) for k in paths),
                   zero_display_members=sum(len(v['members']) for k, v in paths.items() if not k[1]))
    paths = [paths[k] for k in sorted(paths)]
    resolver = dict(database=bindings.get('source'), components='components.id -> graph,formula,atoms,bonds,producer,frame',
                    events='events.id -> frame,before_ids,after_ids,parents,equation',
                    origins='sources.atom -> component,role,unit',
                    boundary_equations='resolve every before/after component to full graph/formula; no local motifs',
                    carrier_signature='SHA256 of canonical unsanitized RDKit MolToSmiles from full source atoms/bonds; '
                                      'NoImplicit=True, atom-map roles 1=anchors, 2=other final atoms, 0=others; maps internal only',
                    display_modes=['normalized_native_counter', 'marked_state_change_uncancelled',
                                   'endpoint_exchange_uncancelled'],
                    physical_actions=['append', 'carrier_class_unchanged', 'species_class_loop_fold'],
                    member_mask='hex integer; bit i = cases[i].bit', net_ids='zero-based plan groups',
                    product_mask=list(TARGETS), raw_source_scope='ALL original DAG rows, including outside final ancestry')
    _write_json(path, dict(schema=SCHEMA, projection=PROJECTION, bindings=bindings, resolver=resolver,
                          atom_elements={str(a): symbols[a] for a in sorted(symbols)},
                          summary=summary, paths=paths, reactions=reactions),
                dict(nets=nets(), cases=members(), hydrogen=(json.loads(t) for _, t in hrows),
                     roots=(dict(component=c, member_mask=hex(m)) for c, m in sorted_roots(roots))))
    comp.cache_clear()
    return dict(summary=summary, paths=paths)


def sorted_roots(roots):
    # Deferred until NET and case generators above have populated root ownership.
    yield from sorted(roots.items())


def _input_files(root, item):
    md = item['metadata']
    record = json.loads(md['record'])
    files = {root / 'chemical/validation.json', root / 'chemical/hydrogen_flow.audit.json',
             root / 'chemical/hydrogen_flow.validation.json', Path(item['path']),
             Path(md['source']), Path(item['binding']['path']), Path(record['path']), Path(record['trajectory'])}
    files.update(Path(p) for p in item['approved']['source_files'])
    if 'canonical' in record:
        trusted = Path(record['trajectory']).parent / 'input_manifest.json'
        files.add(trusted)
        files.add(Path(json.loads(trusted.read_text())['lammps_input']))
    return files


def _worker(root, destination, item, expected_hashes, code_hashes):
    run, md = item['run'], item['metadata']
    files = _input_files(Path(root), item)
    before = eq.snapshot(files)
    require(all(expected_hashes.get(p) == h for p, h in before.items()), 'worker input hash mismatch')
    require(eq.snapshot(code_hashes) == code_hashes, 'code changed before worker')
    require(digest(item['path']) == item['approved']['output_sha256'], 'generation changed before read')
    record, cfg = json.loads(md['record']), json.loads(md['config'])
    path = Path(destination) / 'audit' / f'{run}.json'
    with read_db(md['source']) as db, read_db(item['path']) as bank, read_db(md['hflow']) as hb:
        for connection in (db, bank, hb):
            connection.execute('BEGIN')
        require(dict(bank.execute('SELECT * FROM metadata')) == md, 'generation metadata changed')
        seals = check_seals(db, record, cfg)
        require(seals == json.loads(md['source_seals']), 'source seal binding mismatch')
        hcompletion = dict(hb.execute('SELECT * FROM completion'))
        hs = json.loads(hcompletion['summary'])
        require(hcompletion['state'] == 'complete' and Path(hs['source']).resolve() == Path(md['source']).resolve()
                and all(hs['source_completion_seals'][k] == v for k, v in seals.items()), 'H/source binding mismatch')
        events = {r[0]: r for r in db.execute('SELECT * FROM events ORDER BY id')}
        components = {r[0]: r for r in db.execute('SELECT * FROM components ORDER BY id')}
        sources = {r[0]: r[1:] for r in db.execute('SELECT * FROM sources ORDER BY atom')}
        cases = []
        for cid, mid, variant, text in bank.execute('SELECT * FROM cases ORDER BY component'):
            case = json.loads(text)
            require((cid, mid, variant) == (case['component'], case['mainline'], case['preparation_route']),
                    'generation case row mismatch')
            cases.append(case)
        result = audit_run(path, run=run, material=record['material'], events=events, components=components,
            sources=sources, symbols=typing(record, cfg['elements_by_lammps_type']), cases=cases, frames=cfg['frames'],
            hrows=hb.execute('SELECT component,evidence FROM hydrogen_flow ORDER BY component'),
            bindings=dict(source=md['source'], source_seals=seals, generation=str(item['path']),
                          generation_metadata=md, generation_approval=item['approved'],
                          hflow=item['binding'], h_completion=hcompletion, input_files_sha256=before,
                          code_files_sha256=code_hashes))
        require(dict(hb.execute('SELECT * FROM completion')) == hcompletion, 'H completion changed')
    require(eq.snapshot(files) == before, 'source physical bytes changed during reader')
    require(validated_hflow(root, run, item['binding']) == item['binding'], 'H approval changed')
    result['audit_file'] = dict(bytes=path.stat().st_size, sha256=digest(path))
    return result


def _merge_paths(results):
    merged = {}
    for result in results:
        material = result['summary']['material']
        for p in result['paths']:
            sequence = tuple(tuple(pair) for pair in p['sequence'])
            key = (material, p['product'], sequence)
            group = merged.setdefault(key, dict(material=material, product=p['product'],
                                               sequence=sequence, members=[]))
            group['members'].extend(p['members'])
    for p in merged.values():
        p['members'].sort()
        p['frequency'] = len(p['members'])
    return merged


def render(destination, results):
    """Both views have exactly the same heading and reaction line positions."""
    out = eq.Output(destination, False)
    merged, inventory, paths = _merge_paths(results), [], []
    for material in eq.MATERIALS:
        selected = [r for r in results if r['summary']['material'] == material]
        for product in TARGETS:
            groups = [p for (m, f, _), p in merged.items() if (m, f) == (material, product)]
            groups.sort(key=lambda p: (-p['frequency'], packed(p['sequence'])))
            heading = 0
            for p in groups:
                heading += bool(p['sequence'])
                p['heading'] = heading if p['sequence'] else None
                paths.append(p)
            count = sum(p['frequency'] for p in groups)
            inventory.append(dict(material=material, product=product, final_members=count,
                displayed_path_groups=heading, zero_display_members=sum(p['frequency'] for p in groups if not p['sequence']),
                status='NOT_RUN' if not selected else 'ABSENT_FINAL_PRODUCT' if not count else
                       'PRESENT_NO_DISPLAY' if not heading else 'PRESENT'))
            for column, view in enumerate(('formula', 'smiles')):
                with out.open(f'{view}/{material}_{product}.md') as write:
                    first_line = True
                    for p in groups:
                        if p['sequence']:
                            for line in [f"## 路径 {p['heading']}", *(pair[column] for pair in p['sequence'])]:
                                if not first_line:
                                    write('\n\n')
                                write(line)
                                first_line = False
                    if not first_line:
                        write('\n')
    require(sum(p['frequency'] for p in paths) == sum(r['summary']['final_members'] for r in results),
            'path/member coverage mismatch')
    _write_json(Path(destination) / 'audit/paths.json',
                dict(schema=SCHEMA, projection=PROJECTION, inventory=inventory), dict(paths=iter(paths)))
    return out.files, inventory


def run_plain(*, output_root, destination_root, workers=1):
    """All approved runs, fresh disjoint destination; never write any input database."""
    require(type(workers) is int and workers > 0, 'workers must be a positive integer')
    root = Path(output_root).resolve()
    stage = eq.protect_destination(destination_root, (), (root,))
    approval_files = [root / 'chemical' / name for name in
                      ('validation.json', 'hydrogen_flow.audit.json', 'hydrogen_flow.validation.json')]
    approvals = eq.snapshot(approval_files)
    inputs = eq._inputs(root, None, None)
    require(all(item['run'] not in ('manifest', 'paths') for item in inputs), 'reserved audit filename')
    files = set().union(*(_input_files(root, item) for item in inputs))
    eq.protect_destination(stage, files, (root,))
    before = eq.snapshot(files)
    require(all(before.get(p) == h for p, h in approvals.items()), 'approval changed during input binding')
    code_hashes = eq.snapshot(Path(__file__).parent.glob('*.py'))
    expected_inventory = {}
    for item in inputs:
        with read_db(item['path']) as bank:
            expected_inventory[item['run']] = [[c, m, v, json.loads(t)['formula']]
                for c, m, v, t in bank.execute('SELECT * FROM cases ORDER BY component')]
    (stage / 'audit').mkdir(parents=True)
    arguments = [(str(root), str(stage), item, before, code_hashes) for item in inputs]
    if workers == 1:
        results = [_worker(*args) for args in arguments]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(_worker, *args) for args in arguments]
            results = [future.result() for future in futures]
    for item, result in zip(inputs, results):
        summary = result['summary']
        require(summary['run'] == item['run'] and summary['material'] == json.loads(item['metadata']['record'])['material']
                and summary['case_inventory'] == expected_inventory[item['run']], 'returned case_inventory mismatch')
        mapped = [member for p in result['paths'] for member in p['members']]
        require(sorted(mapped) == [[item['run'], bit, row[0]] for bit, row in enumerate(summary['case_inventory'])],
                'returned path coverage mismatch')
        audit = stage / 'audit' / f"{item['run']}.json"
        require(digest(audit) == result['audit_file']['sha256'], 'worker audit changed')
    main_files, inventory = render(stage, results)
    require(eq.snapshot(files) == before, 'input buffers changed during plain delivery')
    require(eq.snapshot(code_hashes) == code_hashes, 'code changed during plain delivery')
    audits = {f"audit/{r['summary']['run']}.json": r['audit_file'] for r in results}
    paths = stage / 'audit/paths.json'
    audits['audit/paths.json'] = dict(bytes=paths.stat().st_size, sha256=digest(paths))
    report = dict(schema=SCHEMA, status='COMPLETE_READER_PROJECTION', projection=PROJECTION,
        input_files_sha256=before, code_files_sha256=code_hashes, inputs_unchanged=True,
        main_documents=main_files, audit_files=audits, inventory=inventory,
        runs=[{k: v for k, v in r['summary'].items() if k != 'case_inventory'} for r in results],
        final_members=sum(r['summary']['final_members'] for r in results),
        displayed_path_groups=sum(i['displayed_path_groups'] for i in inventory),
        zero_display_members=sum(i['zero_display_members'] for i in inventory),
        has_censored_H=any(r['summary']['censored_H'] for r in results),
        all_approved_runs=True, closed_chemistry_claim=False,
        main_bytes=sum(f['bytes'] for f in main_files.values()))
    _write_json(stage / 'audit/manifest.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', required=True)
    parser.add_argument('--destination-root', required=True)
    parser.add_argument('--workers', type=int, default=1)
    result = run_plain(**vars(parser.parse_args()))
    print(packed({k: result[k] for k in ('status', 'final_members', 'displayed_path_groups', 'main_bytes')}))


if __name__ == '__main__':
    main()