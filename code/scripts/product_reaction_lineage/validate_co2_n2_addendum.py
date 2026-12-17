"""Independent database comparison, inventory replay and adversarial controls."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import analyze_co2_n2 as s

from lineage_paths import ANALYSIS_DIR, resolve_historical_data_path

HERE=ANALYSIS_DIR

def identity(c):
    return c['graph'],tuple(c['atoms']),tuple(c['bonds'])

def validate(ex, closed):
    cs={int(k):v for k,v in ex['components'].items()};es=ex['events'];by={e['id']:e for e in es}
    path=resolve_historical_data_path(ex['provenance']['database']);checksum=s.digest(path)
    assert checksum==ex['provenance']['database_sha256']
    db=s.connect(path)
    for c in cs.values():
        x=db.execute('SELECT * FROM components WHERE id=?',(c['id'],)).fetchone()
        assert (x[1],json.loads(x[2]),json.loads(x[3]),x[4],x[5],x[6])==(c['graph'],c['atoms'],c['bonds'],c['formula'],c['producer'],c['born_frame'])
    atomcount=lambda ids:Counter(a for c in ids for a in cs[c]['atoms'])
    for e in es:
        x=db.execute('SELECT frame,before_ids,after_ids FROM events WHERE id=?',(e['id'],)).fetchone()
        assert (x[0],json.loads(x[1]),json.loads(x[2]))==(e['frame'],e['before'],e['after'])
        assert atomcount(e['before'])==atomcount(e['after'])
    row=ex['target'];cid=row['component']
    deaths=[f for f,b in db.execute('SELECT frame,before_ids FROM events WHERE frame>=?',(row['birth_frame'],)) if cid in json.loads(b)]
    assert deaths==[row['death_frame']]
    assert (row['death_frame']-row['birth_frame'])*10==row['residence_fs']
    checks=['database_component_and_event_identity','all_raw_event_atom_balance','target_residence']
    stages=ex['milestones']+[ex['full_net']] if closed else ex['final_milestones']
    for st in stages:
        l=Counter(c for eid in st['event_ids'] for c in by[eid]['before'])
        r=Counter(c for eid in st['event_ids'] for c in by[eid]['after']);common=l&r
        assert dict(common)=={int(k):v for k,v in st['cancelled_occurrences'].items()}
        l-=common;r-=common
        assert dict(l)=={int(k):v for k,v in st['before'].items()}
        assert dict(r)=={int(k):v for k,v in st['after'].items()}
        for pair in st['exact_identity_returns']:
            a,b,n=pair['before'],pair['after'],pair['count']
            assert identity(cs[a])==identity(cs[b]);assert l[a]>=n and r[b]>=n
            l[a]-=n;r[b]-=n
        l=+l;r=+r
        assert dict(l)=={int(k):v for k,v in st['net_before'].items()}
        assert dict(r)=={int(k):v for k,v in st['net_after'].items()}
        assert atomcount(l.elements())==atomcount(r.elements())
        formula=lambda side:s.side(sum((Counter({cs[c]['formula']:n}) for c,n in side.items()),Counter()))
        assert st['exact_net_equation']==formula(l)+' -> '+formula(r)
    checks+=['grouped_occurrence_cancellation','exact_identity_boundary_returns','grouped_atom_balance_and_equations']
    negative=[]
    if closed:
        roots=ex['complete_initial_components']
        assert set(roots)=={c for e in es for c in e['before'] if not cs[c]['producer']}
        for c in roots:
            assert cs[c]['born_frame']==0 and not cs[c]['producer']
            for a in cs[c]['atoms']:
                i,t,u=db.execute('SELECT initial_component,source,source_unit FROM sources WHERE atom=?',(a,)).fetchone()
                assert i==c and t in ('A','X','K')
                assert ex['atom_sources'][str(a)]==dict(initial_component=i,source=t,source_unit=u)
            orphan=ex['former_external_free_atoms'][0]
            assert orphan['atom']==6305 and orphan['source']['source_unit']=='X:499'
            oe=by[orphan['producer']['event_ids'][0]]
            assert oe['frame']==242 and cs[oe['before'][0]]['atoms']==[6305,6407]
            assert cs[orphan['component']]['atoms']==[6305] and orphan['component'] in oe['after']
        def replay(events, exact=False):
            key=lambda c:identity(cs[c]) if exact else c
            inv=Counter(key(c) for c in roots)
            for e in events:
                before=Counter(key(c) for c in e['before'])
                if before-inv:return False,inv
                inv-=before;inv.update(key(c) for c in e['after'])
            return inv[key(cid)]==1,inv
        ok,inv=replay(es);assert ok
        assert inv==Counter({int(k):v for k,v in ex['full_net']['after'].items()})
        assert replay([by[i] for i in ex['retained_event_ids']],True)[0]
        for cycle in ex['exact_closed_excursions']:
            delta=Counter()
            for eid in cycle:
                e=by[eid];delta.update(identity(cs[c]) for c in e['after']);delta.subtract(identity(cs[c]) for c in e['before'])
            assert not any(delta.values())
        partition=ex['retained_event_ids']+[i for cycle in ex['exact_closed_excursions'] for i in cycle]
        assert Counter(partition)==Counter(by.keys())
        # Same formulas never license a changed atom or bond identity.
        c=cs[cid];assert identity(c)!=identity(dict(c,bonds=[]))
        assert identity(c)!=identity(dict(c,atoms=[-1]+c['atoms'][1:]))
        producer=ex['former_external_free_atoms'][0]['producer']['event_ids'][0]
        assert not replay([e for e in es if e['id']!=producer])[0]
        final=list(inv.elements());h=next(c for c in final if cs[c]['formula']=='H');final.remove(h)
        assert atomcount(roots)!=atomcount(final)
        negative=['omit_external_O_producer_rejected','omit_H_coproduct_rejected','same_formula_changed_bonds_rejected','same_formula_changed_atoms_rejected']
        checks+=['complete_initial_occurrence_replay','reduced_exact_identity_replay','cycle_zero_delta_and_event_partition','only_initial_AXK_roots']
    else:
        paths=ex['atom_paths'];assert len({p['source_unit'] for p in paths})==2
        pair={p['atom'] for p in paths}
        edge=lambda c:any(set(map(int,b.split('-')[:2]))==pair for b in cs[c]['bonds'])
        joins=[e for e in es if any(edge(c) for c in e['after']) and not any(edge(c) for c in e['before'])]
        assert [(e['id'],e['frame']) for e in joins]==[(329227,3670)]
        for p in paths:
            assert db.execute('SELECT initial_component,source,source_unit FROM sources WHERE atom=?',(p['atom'],)).fetchone()==(p['initial_component'],p['source'],p['source_unit'])
            chain=p['component_path'];assert cs[chain[0]]['born_frame']==0 and chain[-1]==cid
            for a,b in zip(chain,chain[1:]):
                assert a in by[cs[b]['producer']]['before'] and p['atom'] in cs[a]['atoms'] and p['atom'] in cs[b]['atoms']
        for a,src in ex['final_atom_sources'].items():
            assert db.execute('SELECT initial_component,source,source_unit FROM sources WHERE atom=?',(int(a),)).fetchone()==(src['initial_component'],src['source'],src['source_unit'])
        for g in ex['geometry']:
            cell=np.array(g['cell_A']);xyz=np.array(g['positions_A']);f=(xyz[1]-xyz[0])@np.linalg.inv(cell);f-=np.rint(f)
            distance=min(np.linalg.norm((f+np.array([i,j,k]))@cell) for i in range(-2,3) for j in range(-2,3) for k in range(-2,3))
            assert abs(distance-g['NN_distance_A'])<1e-10
        assert [g['frame'] for g in ex['geometry']]==[row['birth_frame'],row['birth_frame']+50]
        assert cs[cid]['atoms']==sorted(p['atom'] for p in paths) and len(cs[cid]['bonds'])==1
        checks+=['different_A_atom_paths_to_frame0','first_NN_edge_at_source_mixing','final_coproduct_atom_provenance','birth_plus500fs_geometry_recomputed_125_images']
    db.close();assert s.digest(path)==checksum
    return dict(status='PASS',raw_events=len(es),checks=checks,negative_controls=negative,database_unchanged=True)

if __name__=='__main__':
    results={}
    for name in ('CO2','N2'):
        path=HERE/f'co2_n2_addendum_{name}.audit.json'
        ex=json.loads(path.read_text())
        results[name]=validate(ex,name=='CO2')
        results[name]['audit_sha256']=s.digest(path)
        report=(HERE/'co2_n2_addendum.md').read_text()
        stages=ex['milestones']+[ex['full_net']] if name=='CO2' else ex['final_milestones']
        for stage in stages:assert stage['exact_net_equation'].replace(' -> ',' → ') in report
        results[name]['report_equations_match_audit']=True
    s.write_json('co2_n2_addendum_validation.json',dict(status='PASS',results=results,
        limits='No regeneration; sparse geometry is not electronic-state validation. N2 partner histories NOT fully expanded.'))
    print(json.dumps(results,indent=2))