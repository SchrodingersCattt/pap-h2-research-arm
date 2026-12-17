"""Independent H2O/HCl inventory/atom/source/graph validation and negative controls.

Does not invoke construction, closure, reduction or stage partitioning. Shared
validator helpers only read database records, compare graphs and replay sets.
"""
import copy
import csv
import gzip
import hashlib
import json
from collections import Counter

import networkx as nx

from co2_n2_close_core import HERE, Database, digest, write_json
from validate_co2_n2_closed_routes import (atom_inventory, check_balance, check_payload,
    counts, displayed_replay, formula_side, raw_graph_side, rejected)
from lineage_paths import protected_input_matches


PREFIX = 'h2o_hcl_closed_routes'


def source_catalog(audit):
    from water_stream import STAGES
    required={(r['material'],r['target']['seed'],int(a)) for r in audit['routes'] for a in r['atom_sources']}
    found={}
    with gzip.open(STAGES,'rt') as stream:
        for row in csv.DictReader(stream):
            if row['stage_rank']!='0':
                continue
            key=(row['material'],int(row['seed']),int(row['atom_id_zero_based']))
            if key in required:
                value=(row['source'],row['source_unit_id'])
                assert key not in found or found[key]==value
                found[key]=value
            if len(found)==len(required):
                break
    assert set(found)==required
    return found,dict(path=str(STAGES),sha256=digest(STAGES),verified_atoms=len(found))


def index_alignment(route,entry):
    assert len(entry['steps'])==len(route['steps'])
    assert [s['STEP'] for s in entry['steps']]==list(range(1,len(route['steps'])+1))
    for st,display in zip(route['steps'],entry['steps']):
        assert all(st[k]==v for k,v in display.items())
        assert bool(st['minimal_note'])==st['formula_silent']
    assert entry['branches']==route['branches']


def verify_sources(db,route,catalog):
    roots=route['initial_components']
    organic={'DAP-2':'C6H14N2','PAP-2':'C4H12N2','PAP-H2':'C5H14N2'}[db.material]
    for cid in roots:
        c=db.comp(cid)
        assert c['producer']==c['born_frame']==0
        assert c['formula'] in (organic,'ClO4')
        expected='X' if c['formula']=='ClO4' else 'A'
        units=set()
        for atom in c['atoms']:
            source=route['atom_sources'][str(atom)]
            assert source==db.sources[atom] and source['initial_component']==cid
            assert source['source']==expected
            assert (source['source'],source['source_unit'])==catalog[(db.material,db.seed,atom)]
            units.add(source['source_unit'])
        assert len(units)==1
    # Independently compare initial graph/atoms/bonds to the existing frame-zero timeline.
    path=HERE/'timeline'/db.material/str(db.seed)/'dump_nvt_freq-100.lammpstrj.molecules.csv'
    frame_zero=set()
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if int(row['Timestep'])!=0:
                break
            frame_zero.add((row['Species'],tuple(sorted(map(int,row['AtomIDs'].split(';')))),
                tuple(sorted(row['BondIDs'].split(';'))) if row['BondIDs'] else ()))
    assert all(db.identity(c) in frame_zero for c in roots)
    return path


def alias_check(db,expected,supplied,live):
    assert supplied in live and db.identity(expected)==db.identity(supplied)


def validate_route(route,entry,catalog):
    t=route['target']
    db=Database(t['material'],t['seed'])
    assert db.sha256==route['provenance']['database_sha256']
    source=route['original_audit']
    assert digest(HERE/source['file'])==source['sha256']
    old=json.loads((HERE/source['file']).read_text())
    if source['route_index'] is not None:
        old=old['routes'][source['route_index']]
    assert route['original_target']==old['target']
    assert all(t[k]==v for k,v in old['target'].items())
    target=db.comp(t['component'])
    assert target['producer']==t['producer'] and target['born_frame']==t['birth_frame']
    assert target['graph']==t['graph'] and target['formula']==t['target']
    assert target['atoms']==list(map(int,t['atoms'].split(';')))
    elements={int(k):v for k,v in route['atom_elements'].items()}
    from analyze_co2_n2 import MANIFEST,STRUCTURES,frame_read
    record=next(r for r in MANIFEST['records'] if r['material']==db.material and
        r['seed']==db.seed and r['temperature_K']==1666)
    types=STRUCTURES['materials'][db.material]['elements_by_lammps_type']
    with open(record['trajectory']['path']) as stream:
        frame,_,initial=frame_read(stream)
    assert frame==0 and all(elements[a]==types[initial[a][0]-1] for a in elements)
    initial_timeline=verify_sources(db,route,catalog)
    roots=route['initial_components']
    initial_atoms=atom_inventory(db,Counter(roots))
    assert all(n==1 for n in initial_atoms.values()) and set(initial_atoms)==set(elements)
    # All raw events replay with exact occurrence inventory AND exact atom conservation.
    ids=route['raw_event_ids']
    assert ids==sorted(set(ids))
    events={eid:db.event(eid) for eid in ids}
    live=set(roots)
    raw_hash=hashlib.sha256()
    for e in events.values():
        assert len(set(e['before']))==len(e['before']) and len(set(e['after']))==len(e['after'])
        assert set(e['before'])<=live and not set(e['after'])&live
        check_balance(db,Counter(e['before']),Counter(e['after']))
        for cid in e['after']:
            assert db.comp(cid)['producer']==e['id'] and db.comp(cid)['born_frame']==e['frame']
        live.difference_update(e['before'])
        live.update(e['after'])
        raw_hash.update((json.dumps(e,sort_keys=True,separators=(',',':'))+'\n').encode())
    assert raw_hash.hexdigest()==route['raw_event_records_sha256']
    assert sorted(live)==route['raw_final_components'] and t['component'] in live
    assert atom_inventory(db,Counter(live))==initial_atoms
    final_identity=Counter(db.identity(c) for c in live)
    removed=set()
    for loop in route['removed_exact_returns']:
        assert not removed&set(loop['event_ids'])
        removed.update(loop['event_ids'])
        delta=Counter()
        for eid in loop['event_ids']:
            e=events[eid]
            delta.update(db.identity(c) for c in e['after'])
            delta.subtract(db.identity(c) for c in e['before'])
        assert not any(delta.values())
        for a,b in loop['aliases']:
            assert db.identity(a)==db.identity(b)
    virtual={e['id']:e for e in route['retained_events']}
    assert not set(virtual)&removed and set(virtual)|removed==set(events)
    live=set(roots)
    aliases=[]
    for e in virtual.values():
        raw=events[e['id']]
        assert e['after']==raw['after'] and e['frame']==raw['frame']
        assert len(e['before'])==len(raw['before']) and len(set(e['before']))==len(e['before'])
        for expected,supplied in zip(raw['before'],e['before']):
            alias_check(db,expected,supplied,live)
            if expected!=supplied:
                aliases.append(dict(event=e['id'],expected=expected,supplied=supplied))
        check_balance(db,Counter(e['before']),Counter(e['after']))
        live.difference_update(e['before'])
        assert not live&set(e['after'])
        live.update(e['after'])
    assert aliases==route['input_identity_aliases'] and sorted(live)==route['final_components']
    assert Counter(db.identity(c) for c in live)==final_identity
    components={int(k):v for k,v in route['components'].items()}
    for payload in components.values():
        check_payload(db,payload,elements)
        assert payload['source_units']==sorted({db.sources[a]['source_unit'] for a in payload['atoms']})
    assigned=[]
    stage_of={}
    for number,st in enumerate(route['steps'],1):
        assert st['STEP']==number and st['id']==f'S{number:04d}'
        group=[virtual[eid] for eid in st['event_ids']]
        assert st['event_ids']==sorted(st['event_ids'])
        left,right=Counter(),Counter()
        incidence=nx.Graph()
        for e in group:
            left.update(e['before'])
            right.update(e['after'])
            incidence.add_edges_from((('e',e['id']),('c',c)) for c in e['before']+e['after'])
        assert nx.is_connected(incidence)
        common=left&right
        left-=common
        right-=common
        assert dict(left)==counts(st['before']) and dict(right)==counts(st['after'])
        assert dict(common)==counts(st['cancelled_occurrences'])
        check_balance(db,left,right)
        # Readability limits are evaluated separately from source/atom proof.
        inside=set(left)
        for e in group:
            assert set(e['before'])<=inside
            inside.difference_update(e['before'])
            assert not inside&set(e['after'])
            inside.update(e['after'])
        assert inside==set(right)
        assert st['frames']==[min(e['frame'] for e in group),max(e['frame'] for e in group)]
        assert st['formula']==st['netformula']==formula_side(db,left)+' -> '+formula_side(db,right)
        assert st['original_graphReactionSMILES']==st['canonical_graphReactionSMILES']==raw_graph_side(db,left)+'>>'+raw_graph_side(db,right)
        for key,side in [('before_payloads',left),('after_payloads',right)]:
            assert {p['id']:p['count'] for p in st[key]}==dict(side)
            assert all({k:v for k,v in p.items() if k!='count'}==components[p['id']] for p in st[key])
        for field in ('formula','graph'):
            assert st[field+'_silent']==(Counter(db.comp(c)[field] for c in left)==Counter(db.comp(c)[field] for c in right))
        changed=Counter(db.identity(c) for c in left)!=Counter(db.identity(c) for c in right)
        assert st['graph_silent_identity_change']==(st['graph_silent'] and changed)
        for name,side in [('before',left),('after',right)]:
            assert st['target_connectivity'][name+'_all_target_atoms_in_one_component']==any(set(target['atoms'])<=set(db.comp(c)['atoms']) for c in side)
        assigned.extend(st['event_ids'])
        stage_of.update({e['id']:number for e in group})
    assert len(assigned)==len(set(assigned)) and set(assigned)==set(virtual)
    index_alignment(route,entry)
    assert sorted(n for b in route['branches'] for n in b['steps'])==list(range(1,len(route['steps'])+1))
    for branch in route['branches']:
        assert all(route['steps'][n-1]['branch_id']==branch['id'] for n in branch['steps'])
    display_roots=route['displayed_initial_components']
    displayed=displayed_replay(db,route['steps'],display_roots,t['component'])
    omitted=set(roots)-set(display_roots)
    assert omitted==set(route['exact_return_only_roots'])
    assert not displayed&omitted and displayed|omitted==set(route['final_components'])
    assert set(display_roots)=={int(c) for s in route['steps'] for c in s['before'] if int(c) in roots}
    # Complete consumer lookup; all actual Cl intermediates have a sourced consumer.
    db.load_consumers(10000)
    producer={c:e['id'] for e in virtual.values() for c in e['after']}
    consumer={c:e['id'] for e in virtual.values() for c in e['before']}
    singletons=[]
    short_links=[]
    for cid in sorted(set(producer)|set(consumer)):
        c=db.comp(cid)
        if c['formula'] not in ('Cl','H'):
            continue
        if cid not in producer or cid not in consumer:
            continue  # Publication gate records incomplete fates as NOT READY.
        p,q=producer[cid],consumer[cid]
        assert stage_of[p]<=stage_of[q]
        span=(virtual[q]['frame']-virtual[p]['frame'])*10
        raw_input=next(x for x in events[q]['before'] if db.identity(x)==db.identity(cid))
        assert db.consumers[raw_input]==q
        if c['formula']=='H':
            assert stage_of[p]==stage_of[q]
            if span<=50:
                short_links.append(dict(component=cid,atom=c['atoms'][0],producer=p,consumer=q,span_fs=span,same_stage=True))
        singletons.append(dict(component=cid,formula=c['formula'],atom=c['atoms'][0],
            producer_event=p,consumer_event=q,producer_STEP=stage_of[p],consumer_STEP=stage_of[q],
            effective_span_fs=span,raw_consumer_input=raw_input,
            raw_input_residence_fs=(events[q]['frame']-db.comp(raw_input)['born_frame'])*10,
            folded=stage_of[p]==stage_of[q]))
    assert sorted(short_links,key=lambda x:x['component'])==sorted(route['grouping']['short_hydrogen_links'],key=lambda x:x['component'])
    assert not route['grouping']['unmerged_short_H']
    from orphan_h_publication import verify_publication
    publication=verify_publication(db,route)
    for key,symbol in [('H_consumer_additions','H'),('Cl_consumer_additions','Cl')]:
        for added in route[key]:
            c=db.comp(added['component'])
            assert c['formula']==symbol and c['producer']==added['producer']
            assert db.consumers[c['id']]==added['consumer'] and added['consumer'] in events
            assert added['residence_fs']==(events[added['consumer']]['frame']-c['born_frame'])*10
            assert added['residence_fs']>0
    end=db.consumers.get(t['component'])
    death=db.event(end)['frame'] if end else None
    assert death==t['death_frame'] and t['residence_fs']==((death or 10000)-t['birth_frame'])*10
    hydrogens=[a for a in target['atoms'] if elements[a]=='H']
    donor_units=sorted({db.sources[a]['source_unit'] for a in hydrogens})
    assert donor_units==t['hydrogen_donor_source_units']
    assert all(db.sources[a]['source']=='A' for a in hydrogens)
    if t['target']=='H2O':
        assert Counter(elements[a] for a in target['atoms'])=={'H':2,'O':1}
        assert len(target['bonds'])==2 and all(t['oxygen'] in list(map(int,b.split('-')[:2])) for b in target['bonds'])
        assert db.sources[t['oxygen']]['source']=='X'
        assert t['source_relation']==('same-A' if len(donor_units)==1 else 'different-A')
    else:
        assert Counter(elements[a] for a in target['atoms'])=={'H':1,'Cl':1} and len(target['bonds'])==1
        assert db.sources[t['chlorine']]['source']=='X'
    assert route['target_sources']=={str(a):dict(db.sources[a],element=elements[a]) for a in target['atoms']}
    assert route['geometry']['samples']==old['geometry']
    assert t['birth_frame'] in route['geometry_summary']['frames']
    assert all(g['frame']<(death or 10001) for g in old['geometry'])
    for g in old['geometry']:
        assert route['geometry_summary']['phase_by_frame'][str(g['frame'])]==('prebirth same-atom geometry, not target residence' if g['frame']<t['birth_frame'] else 'target residence')
    # Independent destructive controls: every intended corruption MUST fail.
    first=route['steps'][0]
    bad_after=counts(first['after'])
    bad_after.pop(next(iter(bad_after)))
    victim=next(s for s in route['steps'] if s['depends_on'])
    removed_preparation=[s for s in route['steps'] if s['STEP']!=victim['depends_on'][0]]
    neg=dict(missing_preparation=rejected(lambda:displayed_replay(db,removed_preparation,display_roots,t['component'])),
        reversed_dependency_order=rejected(lambda:displayed_replay(db,list(reversed(route['steps'])),display_roots,t['component'])),
        missing_initial_root=rejected(lambda:displayed_replay(db,route['steps'],display_roots[1:],t['component'])),
        missing_coproduct_atom_loss=rejected(lambda:check_balance(db,counts(first['before']),bad_after)))
    bonded=next(c for c in components.values() if c['bonds'])
    damaged=copy.deepcopy(bonded)
    damaged['bonds']=damaged['bonds'][1:]
    neg['same_formula_wrong_bonds']=rejected(lambda:check_payload(db,damaged,elements))
    badmap=copy.deepcopy(bonded)
    badmap['graph_atom_ids'][0]=max(elements)+1
    neg['wrong_SMILES_atom_map']=rejected(lambda:check_payload(db,badmap,elements))
    badsource=copy.deepcopy(route)
    badsource['atom_sources'][str(db.comp(roots[0])['atoms'][0])]['source']='K'
    neg['incorrect_initial_source']=rejected(lambda:verify_sources(db,badsource,catalog))
    wrong=next(c for c in roots if c not in displayed)
    neg['wrong_target_occurrence']=rejected(lambda:displayed_replay(db,route['steps'],display_roots,wrong))
    h_event=next(e for e in events.values() if any(db.comp(c)['formula']=='H' for c in e['after']))
    h_id=next(c for c in h_event['after'] if db.comp(c)['formula']=='H')
    bad_h=Counter(h_event['after']); del bad_h[h_id]
    neg['H_deletion_by_label']=rejected(lambda:check_balance(db,Counter(h_event['before']),bad_h))
    alias=aliases[0]
    wrong_alias=next(c for c in roots if db.identity(c)!=db.identity(alias['expected']))
    neg['wrong_occurrence_alias']=rejected(lambda:alias_check(db,alias['expected'],wrong_alias,set(roots)))
    broken_index=copy.deepcopy(entry)
    broken_index['steps'].pop(next((i for i,s in enumerate(route['steps']) if s['formula_silent']),0))
    neg['omitted_formula_or_SMILES_step']=rejected(lambda:index_alignment(route,broken_index))
    assert digest(db.path)==db.sha256
    result=dict(route_id=route['route_id'],status='PASS',stats=route['stats'],
        raw_events_replayed=len(events),displayed_stages_replayed=len(route['steps']),
        graph_atom_bond_payloads_verified=len(components),exact_return_groups_verified=len(route['removed_exact_returns']),
        occurrence_aliases_verified=len(aliases),source_initial_timeline=str(initial_timeline),
        all_branches_dependency_closed=True,all_sideproducts_atom_balanced=True,raw_reduced_final_identities_equal=True,
        formula_SMILES_STEP_alignment=True,RDKit_explicit_H_single_edge_mapping=True,
        free_Cl_and_H_producer_consumer_links=singletons,unfolded_short_H=0,
        singleton_exits=len(route['singleton_subsystem_exits']),
        source_validation_status='PASS',publication_status=publication['status'],publication=publication,
        initial_roots_verified=True,database_unchanged=True,target_residence_fs=t['residence_fs'],
        negative_controls=neg,geometry_status='Original hashed geometry reused; prebirth samples explicitly distinguished.')
    print('PASS',route['route_id'],len(route['steps']),'steps;',len(neg),'negative controls',flush=True)
    return result


if __name__=='__main__':
    audit=json.loads((HERE/(PREFIX+'.audit.json')).read_text())
    index=json.loads((HERE/(PREFIX+'.index.json')).read_text())
    assert audit['schema']=='source-closed-stage-graph-v1' and index['schema']=='source-closed-stage-index-v1'
    assert audit['policy']==index['policy'] and len(audit['routes'])==len(index['routes'])==7
    assert Counter(r['product'] for r in audit['routes'])=={'H2O':4,'HCl':3}
    catalog,source_provenance=source_catalog(audit)
    checks=[]
    for i,(route,entry) in enumerate(zip(audit['routes'],index['routes'])):
        assert entry['route_index']==i and entry['audit']==PREFIX+'.audit.json'
        assert route['route_id']==entry['route_id'] and route['stats']==entry['stats'] and route['target']==entry['target']
        assert entry['initial_formula_inventory']==dict(Counter(route['components'][str(c)]['formula'] for c in route['displayed_initial_components']))
        assert json.loads((HERE/f"{PREFIX}.{route['route_id']}.work.json").read_text())==route
        checks.append(validate_route(route,entry,catalog))
    protected={name:protected_input_matches(name,value) for name,value in audit['protected_input_hashes'].items()}
    assert all(protected.values())
    result=dict(status='PASS',schema='source-closed-stage-validation-v1',route_count=len(checks),
        source_validation_status='PASS',
        publication_status='PASS' if all(c['publication_status']=='PASS' for c in checks) else 'NOT_READY',
        audit_sha256=digest(HERE/(PREFIX+'.audit.json')),index_sha256=digest(HERE/(PREFIX+'.index.json')),
        route_checks=checks,source_catalog=source_provenance,protected_inputs_unchanged=protected,
        negative_control_count=sum(len(c['negative_controls']) for c in checks),
        scope='H2O/HCl source validation after shared H correction; no ReacNet rerun.',
        limits=['Source/atom/graph correctness is not an elementary-mechanism/electronic-state proof.',
            'PAP-2 different-A contrast is 80 fs, not long-resident.',
            'Independent branches and side-product completion form an asynchronous subsystem, not simultaneous inventory.',
            'Geometry reused, not new intermediate-geometry validation; compactness is not proven minimality.'])
    write_json(PREFIX+'.validation.json',result,pretty=True)
    print('PASS: seven fully source-closed routes; all independent inventory/atom/graph and negative tests.',flush=True)