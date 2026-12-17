"""Independent, source-bound acceptance of the v2 final-product reader.

Only a fresh JSON receipt is written. No renderer/planner normalization is used:
Source.groups independently rebuilds the SAME-H quotient; occurrence boundaries,
species Counters, full typed carrier replay and aggregate reader paragraphs are
checked against approved source/generation/H banks. Case derivation and H
classification inherit exhaustive upstream approval, not a second scientific replay.
At most three complete per-run source/audit objects coexist (default: one).
"""
import argparse
import hashlib
import json
import multiprocessing
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts._lib.traj2report.core import TARGETS, digest, formula_inventory, graph_signature, read_db, require, typed_signature
from scripts._lib.traj2report.cli import typing
from scripts._lib.traj2report.hydrogen_flow import _physical_hashes, validated_hflow
from scripts._lib.traj2report.terminal import check_seals
from scripts.qa.traj2report_equations import MATERIALS, Source, equal, packed

SCHEMA = 'plain-final-product-backbone-v2'
QA_SCHEMA = 'plain-final-product-backbone-independent-qa-v2'
VIEWS = ('formula', 'smiles')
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


def progress(phase, run='delivery'):
    print(f'{run}: {phase}', flush=True)


def load(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def snapshot(paths):
    result = {}
    for path in sorted(set(map(str, paths))):
        result.update(_physical_hashes(path))
    return result


def local_file(root, relative):
    path = Path(relative)
    require(not path.is_absolute() and '..' not in path.parts and relative == path.as_posix(),
            'unsafe delivery path')
    actual = root / path
    require(actual.resolve() == actual and root in actual.parents, 'delivery symlink/escape')
    return actual


def sealed_bank(path):
    wal = Path(str(path) + '-wal')
    require(not wal.exists() or not wal.stat().st_size, 'unapproved derived bank WAL')


def delivery_files(root):
    files = set()
    for path in root.rglob('*'):
        require(not path.is_symlink(), 'delivery symlink')
        relative = path.relative_to(root).as_posix()
        if path.is_file():
            files.add(relative)
        else:
            require(path.is_dir() and relative in ('formula', 'smiles', 'audit'), 'unexpected delivery directory')
    return files


def identity(prefix, value):
    return prefix + hashlib.sha256(packed(value).encode()).hexdigest()[:20]


@lru_cache(maxsize=32768)
def species(graph, formula):
    atoms, canonical = graph_signature(graph)
    equal(atoms, formula_inventory(formula), 'full species graph/formula')
    return dict(id=identity('S', canonical), graph=canonical, formula=formula)


def normalize(before, after, *, cancel=True):
    """Independent full canonical SMILES subtraction, never formula coalescing."""
    inventory, sides = {}, []
    for occurrences in (before, after):
        counts = Counter()
        for row in occurrences:
            entry = species(row[1], row[4])
            graph = entry['graph']
            equal(inventory.get(graph, entry), entry, 'species formula identity')
            inventory[graph] = entry
            counts[graph] += 1
        sides.append(counts)
    common = sides[0] & sides[1] if cancel else Counter()
    remainder = [side - common for side in sides]
    if not any(remainder):
        return None
    require(all(remainder), 'one-sided normalized reaction')
    key = [sorted(side.items()) for side in remainder]
    # JSON-native key, exactly as persisted (tuples serialize to arrays).
    key = [[[graph, n] for graph, n in side] for side in key]
    return dict(id=identity('R' if cancel else 'U', key), key=key, **{
        name: [dict(inventory[graph], coefficient=n) for graph, n in side]
        for name, side in zip(('before', 'after'), key)})


def pair(record):
    formula, smiles = [], []
    for name in ('before', 'after'):
        formula.append(' + '.join((str(t['coefficient']) + ' ' if t['coefficient'] > 1 else '')
                                  + t['formula'] for t in record[name]))
        smiles.append(' + '.join(t['graph'] for t in record[name] for _ in range(t['coefficient'])))
    return (' -> '.join(formula), ' -> '.join(smiles))


def bind_inputs(source_root, report):
    """Resolve actual approved paths, including relocated H and source databases."""
    approval = load(source_root / 'chemical/validation.json')
    require(approval.get('passed') is True and approval.get('all_case_mappings_recomputed') is True,
            'generation lacks exhaustive approval')
    approved = {r['run']: r for r in approval['runs']}
    require(approved and len(approved) == len(approval['runs']), 'duplicate/empty generation approval')
    equal([r['run'] for r in report['runs']], sorted(approved), 'all approved runs')
    h_audit = load(source_root / 'chemical/hydrogen_flow.audit.json')
    jobs, files = [], set()
    for run in sorted(approved):
        require(re.fullmatch(r'[A-Za-z0-9_-]+', run) and run not in ('manifest', 'paths', 'validation'),
                'unsafe/reserved run name')
        a = approved[run]
        generation = Path(a['output']).resolve()
        sealed_bank(generation)
        equal(digest(generation), a['output_sha256'], 'approved generation hash')
        with read_db(generation) as bank:
            md = dict(bank.execute('SELECT * FROM metadata'))
        require(md.get('state') == 'complete' and md.get('schema') == 'chemical-center-generation-v4-heavy-rings',
                'generation schema/state')
        record, cfg = json.loads(md['record']), json.loads(md['config'])
        require(record['id'] == run and record['material'] in MATERIALS, 'source run/material')
        h = validated_hflow(source_root, run, json.loads(md['hflow_binding']))
        equal(Path(md['hflow']).resolve(), Path(h['path']), 'H path binding')
        source = Path(md['source']).resolve()
        h_records = [r for r in h_audit['runs'] if Path(r['output']).resolve() == Path(h['path'])]
        require(len(h_records) == 1 and Path(h_records[0]['source']).resolve() == source,
            'approved H actual source binding')
        require(str(source) in a['source_files'] and str(Path(record['path']).resolve()) in a['source_files'],
                'approved physical source/original coverage')
        inputs = {source_root / 'chemical' / n for n in
                  ('validation.json', 'hydrogen_flow.audit.json', 'hydrogen_flow.validation.json')}
        inputs.update(map(Path, (str(generation), md['source'], h['path'], record['path'], record['trajectory'])))
        inputs.update(map(Path, a['source_files']))
        if 'canonical' in record:
            trusted = Path(record['trajectory']).parent / 'input_manifest.json'
            inputs.update((trusted, Path(load(trusted)['lammps_input'])))
        files.update(inputs)
        jobs.append(dict(run=run, material=record['material'], generation=str(generation), metadata=md,
                         approved=a, hflow=h, inputs=sorted(map(str, inputs)), config=cfg, record=record))
    hashes = snapshot(files)
    equal(hashes, report['input_files_sha256'], 'complete physical input seals')
    for job in jobs:
        for path, sha in job['approved']['source_files'].items():
            equal(hashes[str(Path(path).resolve())], sha, 'approved physical source hash')
    return jobs, hashes


def boundary(source, ids):
    consumed, produced = Counter(), Counter()
    for eid in ids:
        before, after, _ = source.event(eid)
        consumed.update(before)
        produced.update(after)
        source.balance(before, after, 'raw event')
    require(all(n == 1 for n in consumed.values()) and all(n == 1 for n in produced.values()),
            'duplicate NET occurrence incidence')
    common = consumed & produced
    before, after = [sorted((side - common).elements()) for side in (consumed, produced)]
    source.balance(before, after, 'NET boundary')
    return dict(raw_events=ids, before=before, after=after, internal_occurrences=sorted(common),
                raw_target_birth=None, cancellation='identical component occurrence IDs only; no formula cancellation')


def check_atom_elements(source, elements):
    """Bind atom identities to dump types, not canonical-SMILES atom ordering."""
    equal(set(elements), set(source.sources), 'atom element source coverage')
    for cid in source.rows:
        c = source.comp(cid)
        equal(Counter(elements[a] for a in c['atoms']), formula_inventory(c['formula']),
              'typed component formula')
        positions = {a: n for n, a in enumerate(c['atoms'])}
        graph = typed_signature(tuple(elements[a] for a in c['atoms']),
            tuple((positions[a], positions[b], order) for a, b, order in c['bonds']))
        equal(graph, graph_signature(c['graph'])[1], 'typed component full graph')


def carrier_state(source, carriers, anchors, final_atoms, elements):
    """Full marked graph multiset; no radius, residence or local-state lookup."""
    from rdkit import Chem
    graphs = []
    observed = set()
    for cid in sorted(carriers):
        c = source.comp(cid)
        require(not observed.intersection(c['atoms']), 'carrier atom overlap')
        observed.update(c['atoms'])
        positions = {a: n for n, a in enumerate(c['atoms'])}
        mol = Chem.RWMol()
        for a in c['atoms']:
            atom = Chem.Atom(elements[a])
            atom.SetNoImplicit(True)
            atom.SetAtomMapNum(1 if a in anchors else 2 if a in final_atoms else 0)
            mol.AddAtom(atom)
        orders = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
        for a, b, order in c['bonds']:
            mol.AddBond(positions[a], positions[b], orders[order])
        require(len(Chem.GetMolFrags(mol)) == 1, 'disconnected carrier')
        graphs.append(Chem.MolToSmiles(mol, canonical=True))
    require(set(anchors) <= observed, 'missing carrier anchor')
    locations = [[a, c] for a in sorted(anchors) for c in sorted(carriers)
                 if a in source.comp(c)['atoms']]
    # Canonical disconnected SMILES sorts canonical fragments. Build each full
    # component independently, never use the builder's signature/path function.
    return dict(signature=hashlib.sha256('.'.join(sorted(graphs)).encode()).hexdigest(),
                components=sorted(carriers), anchor_components=locations,
                final_atoms_in_carriers=sorted(final_atoms & observed))


def erase_loops(states):
    """Independent chronological state-class erasure, returning edge indexes.

    A revisit retains the old display state, not its physical occurrence.
    Physical identity must be advanced separately by the source replay.
    """
    stack, edges = [states[0]], []
    for edge, state in enumerate(states[1:]):
        if state in stack:
            index = stack.index(state)
            del stack[index + 1:]
            del edges[index:]
        else:
            stack.append(state)
            edges.append(edge)
    return edges


def replay_all_carriers(source, cases, groups, elements):
    """One source NET pass, independent physical maps and display-class stacks."""
    tracked, work = defaultdict(set), []
    for bit, case in enumerate(cases):
        final_atoms = set(source.comp(case['component'])['atoms'])
        element = dict(H2O='O', CO2='C', N2='N', HCl='Cl')[case['formula']]
        anchors = {a for a in final_atoms if elements[a] == element}
        equal(len(anchors), 2 if case['formula'] == 'N2' else 1, 'target skeleton anchor count')
        if 'anchors' in case:
            equal(set(case['anchors']), anchors, 'case skeleton anchors')
        current = {a: source.sources[a][0] for a in anchors}
        require(all(not source.rows[c][5] and a in source.comp(c)['atoms']
                    for a, c in current.items()), 'carrier initial source')
        initial = carrier_state(source, set(current.values()), anchors, final_atoms, elements)
        work.append(dict(current=current, anchors=anchors, final_atoms=final_atoms,
                         stack=[initial], selected=[], initial=initial, physical=initial,
                         positions={initial['signature']: 0}, steps=[], aliases=[]))
        for a in anchors:
            tracked[a].add(bit)
    for net, ids in enumerate(groups):
        b = boundary(source, ids)
        sides = []
        for name in ('before', 'after'):
            touched = defaultdict(dict)
            for cid in b[name]:
                for atom in source.comp(cid)['atoms']:
                    for bit in tracked.get(atom, ()):
                        require(atom not in touched[bit], 'duplicate NET skeleton atom')
                        touched[bit][atom] = cid
            sides.append(touched)
        equal(set(sides[0]), set(sides[1]), 'NET carrier coverage')
        for bit, before in sides[0].items():
            after, w = sides[1][bit], work[bit]
            equal(set(before), set(after), 'NET anchor inventory')
            equal(before, {a: w['current'][a] for a in before}, 'current physical carrier')
            w['current'].update(after)
            state = carrier_state(source, set(w['current'].values()), w['anchors'], w['final_atoms'], elements)
            step = dict(net=net, before_state=w['physical'], after_state=state)
            if state['signature'] == w['physical']['signature']:
                step['action'] = 'carrier_class_unchanged'
            elif state['signature'] in w['positions']:
                pos = w['positions'][state['signature']]
                step.update(action='species_class_loop_fold', removed_nets=w['selected'][pos:],
                            return_state=w['stack'][pos])
                for removed in w['stack'][pos + 1:]:
                    del w['positions'][removed['signature']]
                del w['stack'][pos + 1:]
                del w['selected'][pos:]
            else:
                step['action'] = 'append'
                w['positions'][state['signature']] = len(w['stack'])
                w['stack'].append(state)
                w['selected'].append(net)
            if step['action'] != 'append':
                retained = w['stack'][-1]
                w['aliases'].append(dict(net=net, kind=step['action'], retained_state=retained,
                    physical_after_state=state, same_occurrence=retained['components'] == state['components'],
                    physical_return_proved=False))
            w['steps'].append(step)
            w['physical'] = state
    result = []
    for case, w in zip(cases, work):
        equal(set(w['current'].values()), {case['component']}, 'carrier final component endpoint')
        fallback = not w['selected'] and bool(case['source_dag_root'])
        if fallback:
            require(w['steps'], 'noninitial endpoint has no physical step')
            last = w['steps'][-1]
            w['selected'] = [last['net']]
            w['stack'] = [last['before_state'], last['after_state']]
        endpoint = w['stack'][-1]
        equal(endpoint['signature'], w['physical']['signature'], 'retained final species class')
        result.append(dict(selected_nets=w['selected'], initial_carrier_state=w['initial'],
            final_carrier_state=w['physical'], physical_steps=w['steps'], return_aliases=w['aliases'],
            retained_endpoint_state=endpoint, endpoint_initial_class_return=fallback,
            endpoint_occurrence_alias=dict(retained_components=endpoint['components'], final_component=case['component'],
                same_occurrence=endpoint['components'] == [case['component']], physical_return_proved=False)))
    return result


def replay_carriers(source, case, groups, elements):
    return replay_all_carriers(source, [case], groups, elements)[0]


def check_projection(audit, source, cases, hrows, run, material):
    """Rebuild all source quotient ownership, but normalize only visible boundaries."""
    equal(audit['schema'], SCHEMA, 'run schema')
    equal(audit['projection'], PROJECTION, 'run projection')
    equal([c['component'] for c in cases], source.finals, 'full final case coverage')
    progress('independent SAME-H quotient and ancestry masks', run)
    groups = source.groups()
    owner = {e: i for i, ids in enumerate(groups) for e in ids}
    masks = [0] * len(groups)
    raw_elements = audit['atom_elements']
    require(all(re.fullmatch(r'0|[1-9][0-9]*', a) and isinstance(s, str)
                for a, s in raw_elements.items()), 'invalid atom element map')
    elements = {int(a): s for a, s in raw_elements.items()}
    check_atom_elements(source, elements)
    traces = replay_all_carriers(source, cases, groups, elements)
    for bit, case in enumerate(cases):
        target = source.comp(case['component'])
        equal((target['formula'], target['producer']), (case['formula'], case['source_dag_root']), 'final identity')
        equal(case['final_birth'], target['producer'], 'final birth')
        first = source.rows[case['first_generation_component']]
        equal((first[4], first[5]), (case['formula'], case['first_generation_event']), 'first generation identity')
        # Local transitions/first generation are approved evidence only. They
        # cannot choose or truncate the final-product display path.
        if target['producer']:
            masks[owner[target['producer']]] |= 1 << bit
        origins = case['final_origins']
        equal(sorted(o['atom'] for o in origins), sorted(target['atoms']), 'final origin coverage')
        for origin in origins:
            equal(source.sources[origin['atom']], (origin['initial_component'], origin['role'], origin['unit']),
                  'initial source origin')
            equal(origin['element'], elements[origin['atom']], 'final origin element')
    for i in reversed(range(len(groups))):
        for eid in groups[i]:
            for p in source.event(eid)[2]:
                require(owner[p] <= i, 'quotient order')
                masks[owner[p]] |= masks[i]
    product_bits = {f: sum(1 << b for b, c in enumerate(cases) if c['formula'] == f) for f in TARGETS}
    visible = {i for trace in traces for i in trace['selected_nets']}
    progress('approved H evidence field comparison and endpoint closure', run)
    h_by_net, classes, censored, seen = defaultdict(list), Counter(), set(), set()
    sentinel = object()
    for actual, expected in zip_longest(audit['hydrogen'], hrows, fillvalue=sentinel):
        require(actual is not sentinel and expected is not sentinel, 'H evidence coverage')
        cid, text = expected
        evidence = json.loads(text)
        equal(actual, evidence, 'approved H evidence fields')
        require(cid not in seen and cid == evidence['component'], 'H row identity')
        seen.add(cid)
        row = source.rows[cid]
        equal((row[4], tuple(source.comp(cid)['atoms']), row[5], source.consumers.get(cid)),
              ('H', (evidence['atom'],), evidence['provider'], evidence['consumer']), 'actual H endpoints')
        if evidence['consumer'] is None:
            require(evidence['classification'] == 'CENSORED' and not evidence.get('compound_flow_proved'),
                    'unproved censored H')
            censored.add(cid)
        else:
            require(evidence['classification'] in ('EXACT_RETURN', 'SIMPLE_TRANSFER', 'COUPLED_TRANSFER', 'MULTICENTER')
                    and evidence['compound_flow_proved'], 'unresolved H evidence')
            equal(owner[evidence['provider']], owner[evidence['consumer']], 'known H endpoint closure')
        h_by_net[owner[evidence['provider']]].append(cid)
        classes[evidence['classification']] += 1
    equal(seen, {c for c, r in source.rows.items() if r[4] == 'H'}, 'all source H coverage')
    progress('all NET raw boundaries, parents, memberships and visible species Counters', run)
    reactions, net_reactions, full_reactions, boundaries, roots = {}, {}, {}, {}, {}
    wanted = range(len(groups))
    for actual, i in zip_longest(audit['nets'], wanted, fillvalue=sentinel):
        require(actual is not sentinel and i is not sentinel, 'NET ancestry coverage')
        ids, mask = groups[i], masks[i]
        b = boundary(source, ids)
        parents = sorted({owner[p] for e in ids for p in source.event(e)[2]} - {i})
        require(all(mask & ~masks[p] == 0 for p in parents), 'precursor parent membership')
        isolated = sorted(c for side in ('before', 'after') for c in b[side] if source.rows[c][4] == 'H')
        require(set(isolated) <= censored, 'known H left open')
        rid = None
        if i in visible:
            sides = [[source.rows[c] for c in b[side]] for side in ('before', 'after')]
            r = normalize(*sides)
            rid = r['id'] if r else None
            net_reactions[i] = rid
            if r:
                reactions[rid] = r
            full_reactions[i] = normalize(*sides, cancel=False)
            boundaries[i] = b
        for cid in b['before']:
            if not source.rows[cid][5] and mask:
                roots[cid] = roots.get(cid, 0) | mask
        b.update(net=i, parents=parents, member_mask=hex(mask),
                 product_mask=sum(1 << j for j, f in enumerate(TARGETS) if mask & product_bits[f]),
                 h_refs=h_by_net.get(i, []), isolated_H=isolated,
                 h_state='OPEN_CENSORED' if isolated else 'CLOSED_COMPOUND_NET', visible=i in visible,
                 reaction=rid, null_classification=('NON_NULL' if rid else 'NULL_CHEMISTRY') if i in visible
                 else 'NOT_EVALUATED_SEALED_SOURCE')
        equal(actual, b, f'NET {i} source boundary/ownership')
    progress('full approved cases, physical carrier replay and actual final RHS', run)
    paths = {}
    equal(len(audit['cases']), len(cases), 'case count')
    for bit, (case, trace, actual) in enumerate(zip(cases, traces, audit['cases'])):
        indexes = trace['selected_nets']
        require(all(masks[i] & (1 << bit) for i in indexes), 'selected member ownership')
        refs = [owner[w['event']] if w['event'] else None for w in case['witness']]
        require(all(i is None or masks[i] & (1 << bit) for i in refs), 'full witness membership')
        target = species(source.rows[case['component']][1], case['formula'])
        display = []
        for position, i in enumerate(indexes):
            rid = net_reactions[i]
            r = reactions[rid] if rid else None
            last = position == len(indexes) - 1
            mode = 'normalized_native_counter'
            if last and (r is None or not any(t['graph'] == target['graph'] for t in r['after'])):
                mode = 'endpoint_exchange_uncancelled'
            elif r is None:
                mode = 'marked_state_change_uncancelled'
            if mode != 'normalized_native_counter':
                r = full_reactions[i]
                reactions[r['id']] = r
            display.append(dict(net=i, reaction=r['id'], mode=mode, h_refs=h_by_net.get(i, []),
                same_h_proof='validated global NET contraction; hydrogen rows resolved by h_refs'))
        require(indexes or not case['source_dag_root'], 'noninitial final has zero display')
        if indexes:
            endpoint = trace['retained_endpoint_state']['components']
            require(len(endpoint) == 1 and endpoint[0] in boundaries[indexes[-1]]['after'],
                    'last NET missing retained endpoint')
            equal(species(source.rows[endpoint[0]][1], source.rows[endpoint[0]][4]), target,
                  'last NET exact target species')
            require(any(t['graph'] == target['graph'] and t['formula'] == case['formula']
                        for t in reactions[display[-1]['reaction']]['after']), 'last printed RHS missing exact target')
        expected = dict(bit=bit, case=case, selected_events=[e for i in indexes for e in groups[i]],
                        **trace, displayed_nets=indexes, display_steps=display,
                        null_nets=[i for i in indexes if not net_reactions[i]],
                        witness_net_refs=refs, zero_display=not indexes)
        equal(actual, expected, 'full approved case/selection')
        if not case['source_dag_root']:
            roots[case['component']] = roots.get(case['component'], 0) | (1 << bit)
        sequence = tuple(pair(reactions[s['reaction']]) for s in display)
        group = paths.setdefault((case['formula'], sequence), dict(product=case['formula'], sequence=sequence, members=[]))
        group['members'].append([run, bit, case['component']])
    equal(audit['reactions'], reactions, 'actual full species reaction records')
    equal(audit['roots'], [dict(component=c, member_mask=hex(m)) for c, m in sorted(roots.items())], 'root coverage')
    paths = [paths[k] for k in sorted(paths)]
    equal(packed(audit['paths']), packed(paths), 'run display sequence grouping')
    summary = dict(run=run, material=material, final_members=len(cases), source_nets=len(groups),
        case_inventory=[[c['component'], c['mainline'], c['preparation_route'], c['formula']] for c in cases],
        product_members=dict(Counter(c['formula'] for c in cases)), selected_ancestry_nets=sum(bool(m) for m in masks),
        visible_nets=len(visible), visible_null_nets=sum(r is None for r in net_reactions.values()),
        h_classes=dict(classes), censored_H=len(censored), displayed_path_groups=sum(bool(p['sequence']) for p in paths),
        zero_display_members=sum(len(p['members']) for p in paths if not p['sequence']))
    equal(audit['summary'], summary, 'run summary')
    return dict(summary=summary, paths=paths)


def check_run(root, job, hashes, code_hashes):
    run, md = job['run'], job['metadata']
    progress('read one run audit; verify logical source and original SHA seals', run)
    audit = load(Path(root) / 'audit' / f'{run}.json')
    with read_db(md['source']) as db, read_db(job['generation']) as bank, read_db(job['hflow']['path']) as hb:
        for connection in (db, bank, hb):
            connection.execute('BEGIN')
        equal(dict(bank.execute('SELECT * FROM metadata')), md, 'generation metadata unchanged')
        seals = check_seals(db, job['record'], job['config'])
        equal(seals, json.loads(md['source_seals']), 'generation source seals')
        completion = dict(hb.execute('SELECT * FROM completion'))
        hs = json.loads(completion['summary'])
        require(completion['state'] == 'complete' and Path(hs['source']).resolve() == Path(md['source']).resolve(),
                'H completion source')
        require(all(hs['source_completion_seals'][k] == v for k, v in seals.items()), 'H completion seals')
        # Reconstruct per-run physical file inventory without hashing again.
        paths = set()
        for p in job['inputs']:
            p = str(Path(p).resolve())
            paths.add(p)
            if p + '-wal' in hashes:
                paths.add(p + '-wal')
        expected = dict(source=md['source'], source_seals=seals, generation=job['generation'],
            generation_metadata=md, generation_approval=job['approved'], hflow=job['hflow'], h_completion=completion,
            input_files_sha256={p: hashes[p] for p in paths}, code_files_sha256=code_hashes)
        equal(audit['bindings'], expected, 'run approved bindings')
        resolver = dict(database=md['source'], components='components.id -> graph,formula,atoms,bonds,producer,frame',
            events='events.id -> frame,before_ids,after_ids,parents,equation', origins='sources.atom -> component,role,unit',
            boundary_equations='resolve every before/after component to full graph/formula; no local motifs',
            carrier_signature='SHA256 of canonical unsanitized RDKit MolToSmiles from full source atoms/bonds; '
                              'NoImplicit=True, atom-map roles 1=anchors, 2=other final atoms, 0=others; maps internal only',
            display_modes=['normalized_native_counter', 'marked_state_change_uncancelled',
                           'endpoint_exchange_uncancelled'],
            physical_actions=['append', 'carrier_class_unchanged', 'species_class_loop_fold'],
            member_mask='hex integer; bit i = cases[i].bit', net_ids='zero-based plan groups',
            product_mask=list(TARGETS), raw_source_scope='ALL original DAG rows, including outside final ancestry')
        equal(audit['resolver'], resolver, 'sealed actual source resolver')
        cases = []
        for cid, mid, variant, text in bank.execute('SELECT * FROM cases ORDER BY component'):
            case = json.loads(text)
            equal((cid, mid, variant), (case['component'], case['mainline'], case['preparation_route']), 'bank case identity')
            cases.append(case)
        source = Source(db, job['config']['frames'])
        elements = typing(job['record'], job['config']['elements_by_lammps_type'])
        equal(audit['atom_elements'], {str(a): s for a, s in elements.items()}, 'actual source dump atom typing')
        result = check_projection(audit, source, cases,
            hb.execute('SELECT component,evidence FROM hydrogen_flow ORDER BY component'), run, job['material'])
        source.comp.cache_clear()
        source.event.cache_clear()
        source.elements.cache_clear()
        # Source installs self-referencing caches. Break these cycles before a
        # worker loads its next potentially multi-GB run, rather than waiting for GC.
        del source.comp, source.event, source.elements
        species.cache_clear()
    progress('PASS run source reconstruction', run)
    return result


def check_readers(root, results, report):
    progress('aggregate all cases; compare all 24 paired paragraph streams')
    merged = {}
    for result in results:
        material = result['summary']['material']
        for p in result['paths']:
            key = material, p['product'], p['sequence']
            merged.setdefault(key, []).extend(p['members'])
    inventory, paths = [], []
    for material in MATERIALS:
        for product in TARGETS:
            groups = [dict(material=m, product=f, sequence=s, members=sorted(members), frequency=len(members))
                      for (m, f, s), members in merged.items() if (m, f) == (material, product)]
            groups.sort(key=lambda p: (-p['frequency'], packed(p['sequence'])))
            heading = 0
            for p in groups:
                heading += bool(p['sequence'])
                p['heading'] = heading if p['sequence'] else None
            paths.extend(groups)
            count = sum(p['frequency'] for p in groups)
            selected = any(r['summary']['material'] == material for r in results)
            inventory.append(dict(material=material, product=product, final_members=count,
                displayed_path_groups=heading, zero_display_members=sum(p['frequency'] for p in groups if not p['sequence']),
                status='NOT_RUN' if not selected else 'ABSENT_FINAL_PRODUCT' if not count else
                       'PRESENT_NO_DISPLAY' if not heading else 'PRESENT'))

            def lines(column):
                first = True
                for p in groups:
                    if p['sequence']:
                        for text in (f"## 路径 {p['heading']}", *(s[column] for s in p['sequence'])):
                            if not first:
                                yield b'\n'
                            yield (text + '\n').encode('utf-8')
                            first = False

            for column, view in enumerate(VIEWS):
                relative = f'{view}/{material}_{product}.md'
                with local_file(root, relative).open('rb') as stream:
                    sentinel = object()
                    for n, (actual, expected) in enumerate(zip_longest(stream, lines(column), fillvalue=sentinel), 1):
                        equal(actual, expected, f'{relative}:{n} independent plain paragraph')
    # Exact byte reconstruction enforces grammar, aligned H2 headings, blanks,
    # native stoichiometry and no metadata/HTML/links, with no line/size limit.
    equal(load(root / 'audit/paths.json'), json.loads(packed(dict(schema=SCHEMA, projection=PROJECTION,
          inventory=inventory, paths=paths))), 'aggregate path membership/ordering')
    equal(report['inventory'], inventory, 'manifest inventory')
    equal(report['runs'], [{k: v for k, v in r['summary'].items() if k != 'case_inventory'} for r in results],
          'manifest run summaries')
    for key, value in dict(final_members=sum(r['summary']['final_members'] for r in results),
        displayed_path_groups=sum(i['displayed_path_groups'] for i in inventory),
        zero_display_members=sum(i['zero_display_members'] for i in inventory),
        has_censored_H=any(r['summary']['censored_H'] for r in results),
        main_bytes=sum(f['bytes'] for f in report['main_documents'].values())).items():
        equal(report[key], value, 'manifest ' + key)


def validate_delivery(*, delivery_root, source_root, workers=1, output=None):
    require(type(workers) is int and workers > 0, 'workers must be a positive integer')
    root, source_root = Path(delivery_root).resolve(), Path(source_root).resolve()
    output = Path(output).absolute() if output is not None else root / 'audit/validation.json'
    require(output.parent == root / 'audit' and output.suffix == '.json' and output.resolve() == output,
            'validation output must be a fresh audit JSON file')
    require(not output.exists(), 'validation output already exists; choose a fresh file')
    progress('delivery layout, output hashes and production code seals')
    report_path = local_file(root, 'audit/manifest.json')
    manifest_hash = digest(report_path)
    report = load(report_path)
    equal(report['schema'], SCHEMA, 'manifest schema')
    equal(report['projection'], PROJECTION, 'manifest projection')
    equal(report['status'], 'COMPLETE_READER_PROJECTION', 'manifest state')
    require(report['inputs_unchanged'] is True and report['all_approved_runs'] is True and
            report['closed_chemistry_claim'] is False, 'manifest scope/claims')
    documents = {f'{v}/{m}_{p}.md' for v in VIEWS for m in MATERIALS for p in TARGETS}
    equal(set(report['main_documents']), documents, '24 strict reader filenames')
    audits = {'audit/paths.json'} | {f"audit/{r['run']}.json" for r in report['runs']}
    equal(set(report['audit_files']), audits, 'run JSON audit inventory')
    allowed = documents | audits | {'audit/manifest.json'}
    equal(delivery_files(root), allowed, 'only plain readers and JSON audits')
    outputs = {'audit/manifest.json': manifest_hash}
    for relative, info in {**report['main_documents'], **report['audit_files']}.items():
        p = local_file(root, relative)
        equal(p.stat().st_size, info['bytes'], 'output byte size')
        outputs[relative] = digest(p)
        equal(outputs[relative], info['sha256'], 'output hash')
    codes = report['code_files_sha256']
    required = {str(p.resolve()) for p in (Path(__file__).resolve().parents[1] / '_lib/traj2report').glob('*.py')}
    require(required <= set(codes), 'production code hash coverage')
    equal(snapshot(codes), codes, 'production code hashes (supersets allowed)')
    progress('approved generation/H bindings and physical input hashes')
    jobs, hashes = bind_inputs(source_root, report)
    require(str(output) not in hashes and str(output) not in codes, 'validation output overlaps input')
    parallelism = min(workers, 3, len(jobs))
    progress(f'source reconstruction; bounded run workers={parallelism}')
    if parallelism == 1:
        results = [check_run(str(root), job, hashes, codes) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=parallelism, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(check_run, str(root), job, hashes, codes) for job in jobs]
            results = [future.result() for future in futures]
    check_readers(root, results, report)
    progress('final input/code/output immutability guard')
    equal(snapshot(hashes), hashes, 'inputs changed during validation')
    equal(snapshot(codes), codes, 'code changed during validation')
    equal({p: digest(local_file(root, p)) for p in outputs}, outputs, 'outputs changed during validation')
    equal(delivery_files(root), allowed, 'delivery layout changed during validation')
    # Recheck bank WAL absence: approved derived hashes cannot certify added WAL.
    for job in jobs:
        sealed_bank(job['generation'])
        sealed_bank(job['hflow']['path'])
    receipt = dict(schema=QA_SCHEMA, status='PASS', workers=parallelism,
        all_approved_runs=True, runs=[r['summary'] for r in results],
        final_members=report['final_members'], displayed_path_groups=report['displayed_path_groups'],
        output_files_sha256=outputs, input_files_sha256=hashes, code_files_sha256=codes,
        checker_sha256=digest(__file__), inputs_unchanged=True,
        evidence='Independent source quotient, dump-bound typed full carrier graphs, physical NET replay, '
             'display-class loop erasure, exact final RHS, full cases/H fields and paired readers; '
             'case derivation and H classification rely on sealed exhaustive upstream approval.')
    with output.open('x', encoding='utf-8') as stream:
        stream.write(packed(receipt) + '\n')
    progress('PASS; fresh ' + str(output))
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--delivery-root', required=True)
    parser.add_argument('--source-root', required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', default=None)
    args = parser.parse_args(argv)
    try:
        validate_delivery(**vars(args))
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f'FAIL: {error}\n')


if __name__ == '__main__':
    main()