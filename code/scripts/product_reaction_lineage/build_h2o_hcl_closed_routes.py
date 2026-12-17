"""H2O/HCl assembly in analysis/. Import, never edit, the validated closure core."""
import argparse
import hashlib
import json
from collections import Counter

from co2_n2_close_core import (HERE, Database, complete_hydrogen_handoffs, digest,
	graph_reaction, inventory_replay, local_returns, normalized_replay,
	occurrence_boundary, render_side, stage_partition, write_json)
from build_co2_n2_closed_routes import graph_payload, read_elements
from lineage_paths import CODE_DIR


PREFIX = 'h2o_hcl_closed_routes'


def close_consumers(db, target):
	"""Close H and Cl fates with the same selected-target-presence constraint."""
	events, roots, additions = complete_hydrogen_handoffs(db, target, ('H', 'Cl'))
	return (events, roots, [a for a in additions if a['species']=='H'],
		[a for a in additions if a['species']=='Cl'])


def selected():
	jobs = []
	for i in (1, 2, 3, 5):
		name = f'h2o_example_{i}.audit.json'
		old = json.loads((HERE / name).read_text())
		jobs.append((name, None, old, 'primary long-residence' if i <= 3 else
			'PAP-2 different-A donor contrast; transient 80 fs, not a persistent example'))
	name = 'hcl_routes.audit.json'
	for i, old in enumerate(json.loads((HERE / name).read_text())['routes']):
		jobs.append((name, i, old, 'Original HCl occurrence; full precursor preparation'))
	return jobs


def build_one(job):
	source, source_index, old, selection = job
	target = dict(old['target'])
	db = Database(target['material'], target['seed'])
	target['graph'] = db.comp(target['component'])['graph']
	name = f"{target['material']}_{target['target']}_{target['seed']}_{target['component']}"
	print('BUILD', name, flush=True)
	events, roots, additions, chlorine_additions = close_consumers(db, target)
	raw_final = inventory_replay(db, events, roots)
	assert raw_final[target['component']] == 1
	kept, cycles, reduction = local_returns(db, events, roots)
	virtual, aliases, final = normalized_replay(db, kept, roots)
	groups, grouping = stage_partition(db, virtual, chain_span_frames=5)
	elements, record = read_elements(db)
	used = set(roots) | set(final) | {c for e in virtual for c in e['before'] + e['after']}
	used.update(c for a in aliases for c in (a['expected'], a['supplied']))
	components = {c: graph_payload(db, c, elements) for c in sorted(used)}
	atoms = set(map(int, target['atoms'].split(';')))
	target_sources = {a: dict(db.sources[a], element=elements[a]) for a in sorted(atoms)}
	donors = sorted({db.sources[a]['source_unit'] for a in atoms if elements[a] == 'H'})
	relation = ('same-A' if len(donors) == 1 else 'different-A') if target['target'] == 'H2O' else 'A-H / X-Cl'
	target['source_relation'] = relation
	target['hydrogen_donor_source_units'] = donors
	for c in roots:
		assert db.comp(c)['born_frame'] == db.comp(c)['producer'] == 0
		for a in db.comp(c)['atoms']:
			assert db.sources[a]['initial_component'] == c
			assert db.sources[a]['source'] in ('A', 'X'), 'Unexpected non-A/X root; do not silently admit reactive K'
	steps, branches, produced_by, needed = [], {}, {}, set()
	live = set(roots)
	later = {c for e in virtual for c in e['before']}
	for number, group in enumerate(groups, 1):
		left, right, cancelled = occurrence_boundary(group)
		assert set(left) <= live
		assert all(n == 1 for n in list(left.values()) + list(right.values()))
		aa = Counter(a for c in left for a in db.comp(c)['atoms'])
		bb = Counter(a for c in right for a in db.comp(c)['atoms'])
		assert aa == bb and all(n == 1 for n in aa.values())
		deps = sorted({produced_by[c] for c in left if c in produced_by})
		needed.update(c for c in left if c not in produced_by)
		live.difference_update(left)
		live.update(right)
		produced_by.update({c: number for c in right})
		active = atoms & set(aa)
		if target['component'] in right:
			key, heading = ('release',), 'Target release'
		elif active:
			units = sorted({db.sources[a]['source_unit'] for a in active})
			key, heading = ('target', tuple(sorted(active))), 'Target-atom preparation — ' + ' + '.join(units)
		else:
			carriers = [c for c in right if c in later]
			units = sorted({db.sources[a]['source_unit'] for c in carriers for a in db.comp(c)['atoms'] if elements[a] != 'H'})
			key, heading = ('cofactor', tuple(units)), 'Co-reactant preparation — ' + ' + '.join(units)
			if not carriers:
				key, heading = ('exits',), 'Side-product completion'
		if key not in branches:
			branches[key] = dict(id=f'B{len(branches)+1:03d}', header=heading, steps=[])
		branch = branches[key]
		branch['steps'].append(number)
		formula_silent = Counter(db.comp(c)['formula'] for c in left) == Counter(db.comp(c)['formula'] for c in right)
		graph_silent = Counter(db.comp(c)['graph'] for c in left) == Counter(db.comp(c)['graph'] for c in right)
		identity_changed = Counter(db.identity(c) for c in left) != Counter(db.identity(c) for c in right)
		equation = render_side(db, left) + ' -> ' + render_side(db, right)
		reaction = graph_reaction(db, left, right)
		steps.append(dict(STEP=number, id=f'S{number:04d}', branch_id=branch['id'],
			branch=heading, heading=heading, kind='NET' if len(group)>1 else 'sampled event',
			depends_on=deps, event_ids=[e['id'] for e in group],
			frames=[min(e['frame'] for e in group), max(e['frame'] for e in group)],
			before=dict(left), after=dict(right), cancelled_occurrences=dict(cancelled),
			before_payloads=[dict(count=n, **components[c]) for c,n in sorted(left.items())],
			after_payloads=[dict(count=n, **components[c]) for c,n in sorted(right.items())],
			formula=equation, netformula=equation, original_graphReactionSMILES=reaction,
			canonical_graphReactionSMILES=reaction, formula_silent=formula_silent,
			graph_silent=graph_silent, graph_silent_identity_change=graph_silent and identity_changed,
			minimal_note='Formula identity; retain this indexed graph/atom/bond transition.' if formula_silent else '',
			target_atoms=sorted(active), target_connectivity={side+'_all_target_atoms_in_one_component':
				any(atoms <= set(db.comp(c)['atoms']) for c in counts)
				for side, counts in [('before',left),('after',right)]}))
	assert needed <= set(roots) and live == set(final) and target['component'] in live
	omitted = set(roots)-needed
	assert omitted <= live
	assert Counter(db.identity(c) for c in final) == Counter(db.identity(c) for c in raw_final)
	# Record true RAW exit fates, not the lifetime of an aliased display occurrence.
	db.load_consumers(10000)
	raw_by_identity = {db.identity(c): c for c in raw_final}
	singleton_exits = []
	for c in sorted(live-omitted):
		raw = raw_by_identity[db.identity(c)]
		payload = db.comp(raw)
		if len(payload['atoms']) != 1:
			continue
		consumer = db.consumers.get(raw)
		end = db.event(consumer)['frame'] if consumer else None
		singleton_exits.append(dict(displayed_component=c, raw_exit_component=raw,
			formula=payload['formula'], atom=payload['atoms'][0], producer=payload['producer'],
			born_frame=payload['born_frame'], consumer_event=consumer, consumed_frame=end,
			residence_fs=((end if end is not None else 10000)-payload['born_frame'])*10,
			censored=end is None, consumer_in_route=consumer in {e['id'] for e in events},
			note='Asynchronous subsystem exit, not an unproduced intermediate or a claim of survival.'))
	limits = []
	if len(steps)>200:
		limits.append('Detailed source-closed network exceeds 200 steps; not compact and no minimum proven.')
	if grouping['unmerged_short_H']:
		limits.append('Bounded folding leaves explicit sourced short-H links; see grouping audit.')
	if singleton_exits:
		limits.append('Singleton subsystem exits have explicit true-occurrence fate records; downstream chemistry outside selected scope is not a displayed step.')
	stats = dict(raw_events=len(events), retained_events=len(kept), exact_return_groups=len(cycles),
		raw_roots=len(roots), displayed_roots=len(needed),
		displayed_root_sources=dict(Counter(db.sources[db.comp(c)['atoms'][0]]['source'] for c in needed)),
		exact_return_only_roots=len(omitted), steps=len(steps), net_steps=sum(s['kind']=='NET' for s in steps),
		formula_silent_steps=sum(s['formula_silent'] for s in steps), short_H_links=len(grouping['short_hydrogen_links']),
		unfolded_short_H_links=len(grouping['unmerged_short_H']), boundary_singletons=len(singleton_exits),
		maximum_stage_events=grouping['largest_group_events'], maximum_stage_boundary=grouping['largest_boundary_components'])
	raw_hash = hashlib.sha256()
	for e in events:
		raw_hash.update((json.dumps(e,sort_keys=True,separators=(',',':'))+'\n').encode())
	result = dict(route_id=name, material=target['material'], product=target['target'], target=target,
		header=f"{target['material']} — {target['target']}: {relation}; {selection}", selection=selection,
		original_target=old['target'], original_audit=dict(file=source,route_index=source_index,sha256=digest(HERE/source)),
		status='SOURCE_CLOSED_BUT_NOT_COMPACT' if len(steps)>200 else 'SOURCE_CLOSED_DETAILED_STAGE_GRAPH',
		compactness_status='LONG_DETAILED_NETWORK' if len(steps)>200 else 'COMPACT_REPRESENTATIVE',
		limitations=limits, stats=stats, target_sources=target_sources, initial_components=roots,
		displayed_initial_components=sorted(needed), exact_return_only_roots=sorted(omitted), components=components,
		atom_elements={a:elements[a] for c in roots for a in db.comp(c)['atoms']},
		atom_sources={a:db.sources[a] for c in roots for a in db.comp(c)['atoms']},
		raw_event_ids=[e['id'] for e in events], raw_event_records_sha256=raw_hash.hexdigest(),
		raw_final_components=sorted(raw_final), retained_events=virtual, removed_exact_returns=cycles,
		input_identity_aliases=aliases, reduction=reduction, H_consumer_additions=additions,
		Cl_consumer_additions=chlorine_additions, grouping=grouping,
		steps=steps, branches=list(branches.values()), complete_display_requires_all_steps=True,
		final_components=final, singleton_subsystem_exits=singleton_exits,
		geometry=dict(source=source,source_route_index=source_index,source_sha256=digest(HERE/source),
			samples=old['geometry'],remeasured=False),
		geometry_summary=dict(sample_count=len(old['geometry']),frames=[g['frame'] for g in old['geometry']],
			phase_by_frame={g['frame']:('prebirth same-atom geometry, not target residence' if g['frame']<target['birth_frame']
				else 'target residence') for g in old['geometry']}),
		provenance=dict(database=str(db.path),database_sha256=db.sha256,trajectory=record['trajectory'],
			trajectory_hash_status='Existing manifest hash, not rehashed'),
		source_proof='Raw occurrence inventory and reduced exact graph/atom/bond inventory agree. Every displayed input is a frame-zero A/X or earlier output; all coproducts retained.',
		boundary_scope='Dependency-ordered asynchronous selected subsystem, not simultaneous target-birth inventory.',
		smiles_policy='Original explicit-H single-edge graphs, no inferred charges/bond orders/spin; graph_atom_ids map all vertices. Both representations retain identical step indices.')
	assert digest(db.path)==db.sha256
	result['provenance']['database_unchanged']=True
	from orphan_h_publication import attach_publication
	attach_publication(db,result)
	filename=f'{PREFIX}.{name}.work.json'
	write_json(filename,result)
	print('DONE',name,json.dumps(stats),flush=True)
	return filename


def assemble(files, protected):
	routes=[json.loads((HERE/f).read_text()) for f in files]
	policy=dict(scope='H2O/HCl representative original occurrences only; not exhaustive mechanisms.',
		time_resolution_fs=10, initial_sources='Verified frame-zero A/X; no K needed.',
		reduction='Exact local-return removal plus actual H/Cl consumers of every lifetime with full ancestry; additions stop before selected-target disappearance. No formula-label deletion; unresolved fates are NOT READY.',
		stage_kind='Actual connected dependency-convex event groups, not elementary reactions.',
		no_global_preparation_shortcut='50-fs linear chain cap, bounded stage boundaries; every preparation step rendered.',
		order='Dependency order across interleaving branch headings; each event occurs once.',
		formula_silent='Keep formula A -> A and its matching SMILES step with minimal_note and full mapped graph payload.',
		selection='Water 1/2/3 primary; 5 transient PAP-2 donor-identity contrast; omit donor-pattern duplicates 4/6.',
		H2O3='PAP-H2 example 3: different-A, A:128 and A:180. PAP-2 primary example 2: same-A A:183.',
		limitations='Connectivity/source proofs do not establish electronic states, elementary mechanisms or intermediate geometry.')
	entries=[]
	for i,r in enumerate(routes):
		entry={k:r[k] for k in ('route_id','material','product','header','target','status','stats','limitations',
			'compactness_status','branches','complete_display_requires_all_steps','geometry_summary','displayed_initial_components','selection')}
		entry.update(route_index=i,audit=PREFIX+'.audit.json',
			publication_status=r['publication_status'],
			publication=__import__('orphan_h_publication').summary(r['publication']),
			initial_formula_inventory=dict(Counter(r['components'][str(c)]['formula'] for c in r['displayed_initial_components'])),
			steps=[{k:s[k] for k in ('STEP','id','branch','heading','kind','depends_on','frames','netformula',
				'original_graphReactionSMILES','canonical_graphReactionSMILES','formula_silent','graph_silent',
				'branch_id','target_connectivity','graph_silent_identity_change','minimal_note')} for s in r['steps']])
		entries.append(entry)
	write_json(PREFIX+'.audit.json',dict(schema='source-closed-stage-graph-v1',policy=policy,routes=routes,protected_input_hashes=protected))
	write_json(PREFIX+'.index.json',dict(schema='source-closed-stage-index-v1',policy=policy,routes=entries),pretty=True)
	lines=['# H2O/HCl source-closed stage networks','','| Route | Steps | Display roots / raw roots | Raw / retained events | Target residence fs |',
		'|---|---:|---:|---:|---:|']
	for r in routes:
		s=r['stats']
		lines.append(f"| {r['header']} | {s['steps']} | {s['displayed_roots']} / {s['raw_roots']} | {s['raw_events']} / {s['retained_events']} | {r['target']['residence_fs']} |")
	lines+=['','Branch headings are navigation, never substitutes for preparation equations. Formula and original graph-SMILES have identical STEP indices. Full audit stores all boundaries, raw IDs, exact-return groups, aliases, graph/atom/bond payloads and singleton raw-exit fates.',
		'',policy['H2O3'],policy['selection'],'','Water example 5 is only 80 fs, retained solely for within-material donor contrast. No new trajectory/ReacNet analysis; existing geometry is hash-linked, not remeasured.',
		'',policy['limitations'],'','Validation is separate; build success alone is not approval. No other products modified.']
	for r in routes:
		lines.extend('- '+r['route_id']+': '+v for v in r['limitations'])
	(HERE/(PREFIX+'.findings.md')).write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
	parser=argparse.ArgumentParser()
	parser.add_argument('--reuse',action='store_true')
	args=parser.parse_args()
	protected={p.name:digest(p) for pattern in ('co2_n2_close_core.py','build_co2_n2_closed_routes.py',
		'co2_n2_closed_routes.*','h2o_example_*.audit.json','hcl_routes.*')
		for p in (CODE_DIR if pattern.endswith('.py') else HERE).glob(pattern)}
	files=[]
	for job in selected():
		t=job[2]['target']
		filename=f"{PREFIX}.{t['material']}_{t['target']}_{t['seed']}_{t['component']}.work.json"
		files.append(filename if args.reuse and (HERE/filename).exists() else build_one(job))
	assert all(digest((CODE_DIR if name.endswith('.py') else HERE)/name)==value
		for name,value in protected.items())
	assemble(files,protected)