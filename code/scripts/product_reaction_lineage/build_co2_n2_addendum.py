"""Read existing DAGs only; full CO2 partner closure and a different-A N2 case."""
import csv
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import analyze_co2_n2 as s

from lineage_paths import ANALYSIS_DIR

HERE = ANALYSIS_DIR

def compose(events, cs):
    left = Counter(c for e in events for c in e['before'])
    right = Counter(c for e in events for c in e['after'])
    common = left & right
    left -= common
    right -= common
    atoms = lambda side: Counter(a for c,n in side.items() for a in cs[c]['atoms'] for _ in range(n))
    assert atoms(left) == atoms(right)
    formula = lambda side: s.side(sum((Counter({cs[c]['formula']:n}) for c,n in side.items()), Counter()))
    identity=lambda c:(cs[c]['graph'],tuple(cs[c]['atoms']),tuple(cs[c]['bonds']))
    netleft=left.copy();netright=right.copy();exact=[]
    for a in left:
        for b in right:
            if identity(a)==identity(b):
                n=min(netleft[a],netright[b])
                if n:
                    exact.append(dict(before=a,after=b,count=n))
                    netleft[a]-=n;netright[b]-=n
    netleft=+netleft;netright=+netright
    return dict(event_ids=[e['id'] for e in events], frames=[events[0]['frame'],events[-1]['frame']],
                before=dict(left), after=dict(right), cancelled_occurrences=dict(common),
                equation=formula(left)+' -> '+formula(right),exact_identity_returns=exact,
                net_before=dict(netleft),net_after=dict(netright),
                exact_net_equation=formula(netleft)+' -> '+formula(netright))

def expand_co2():
    old = json.loads((HERE/'co2_n2_example_PAP-2_CO2.audit.json').read_text())
    path = HERE/'full_dag_PAP-2_26083101.sqlite'
    checksum = s.digest(path)
    db = s.connect(path)
    @lru_cache(None)
    def comp(cid):
        x=db.execute('SELECT * FROM components WHERE id=?',(cid,)).fetchone()
        return dict(id=x[0],graph=x[1],atoms=json.loads(x[2]),bonds=json.loads(x[3]),formula=x[4],producer=x[5],born_frame=x[6])
    events={}; visited=set(); pending=[old['target']['component']]
    while pending:
        cid=pending.pop()
        if cid in visited: continue
        visited.add(cid); c=comp(cid)
        if c['producer']:
            eid=c['producer']
            if eid not in events:
                x=db.execute('SELECT id,frame,before_ids,after_ids FROM events WHERE id=?',(eid,)).fetchone()
                events[eid]=dict(id=x[0],frame=x[1],before=json.loads(x[2]),after=json.loads(x[3]))
            pending.extend(events[eid]['before'])
    es=sorted(events.values(),key=lambda e:(e['frame'],e['id']))
    used=visited | {c for e in es for c in e['after']}
    cs={c:comp(c) for c in sorted(used)}
    roots=sorted(c for c in visited if not cs[c]['producer'])
    sources={a:dict(initial_component=i,source=t,source_unit=u) for a,i,t,u in db.execute('SELECT * FROM sources') if any(a in cs[c]['atoms'] for c in roots)}
    root_inventory=[dict(component=c,formula=cs[c]['formula'],graph=cs[c]['graph'],atoms=cs[c]['atoms'],bonds=cs[c]['bonds'],
                         source_units=sorted({sources[a]['source_unit'] for a in cs[c]['atoms']})) for c in roots]
    # Preserve raw occurrences for composition; separately prove exact graph/atom/bond loops.
    identity=lambda c:(cs[c]['graph'],tuple(cs[c]['atoms']),tuple(cs[c]['bonds']))
    delta=Counter(); stack=[]; keys=[frozenset()]; seen={frozenset():0};cycles=[]
    for e in es:
        delta.update(identity(c) for c in e['after']);delta.subtract(identity(c) for c in e['before'])
        key=frozenset((k,v) for k,v in delta.items() if v)
        if key in seen:
            n=seen[key];cycles.append([x['id'] for x in stack[n:]]+[e['id']]);stack=stack[:n]
            for k in keys[n+1:]:seen.pop(k)
            keys=keys[:n+1]
        else:stack.append(e);keys.append(key);seen[key]=len(stack)
    orphan=[]
    oldproduced={c for e in old['events'] for c in e['after']}
    for cid in sorted({c for e in old['events'] for c in e['before']} - oldproduced):
        c=comp(cid)
        if len(c['atoms'])!=1 or not c['producer']:continue
        atom=c['atoms'][0]; chain=[]; cur=cid
        while comp(cur)['producer']:
            e=events[comp(cur)['producer']];chain.append(e['id'])
            cur=next(i for i in e['before'] if atom in comp(i)['atoms'])
        orphan.append(dict(component=cid,atom=atom,formula=c['formula'],source=sources[atom],
                           producer=compose([events[c['producer']]],cs),atom_ancestry_event_ids=list(reversed(chain))))
    # Deliberate milestone windows, not claims of elementary steps or 50 fs clusters.
    cuts=[243,303,429,446];lo=-1;stages=[]
    for hi in cuts:
        group=[e for e in es if lo<e['frame']<=hi]
        if group:stages.append(compose(group,cs))
        lo=hi
    ex=dict(target=old['target'],components=cs,events=es,complete_initial_components=roots,
            root_inventory=root_inventory,atom_sources=sources,former_external_free_atoms=orphan,
            exact_closed_excursions=cycles,retained_event_ids=[e['id'] for e in stack],
            milestones=stages,full_net=compose(es,cs),geometry=old['geometry'],
            scope='ALL recursively required co-reactants to initial roots; raw occurrence cancellation, no formula-only cancellation. Milestones are time-window NET accounting, not elementary reactions.',
            provenance=dict(database=str(path),database_sha256=checksum,trajectory_hash_status='CO2 geometry reused from prior audit; N2 sampled directly below'))
    db.close();assert s.digest(path)==checksum
    return ex

def n2_example():
    rows=list(csv.DictReader((HERE/'co2_n2_census.csv').open()))
    pairs={};first={}
    for r in rows:
        if r['material']!='PAP-2' or r['target']!='N2':continue
        k=(r['seed'],r['atoms']);pairs[k]=len({p.split(':',1)[1] for p in r['atom_sources'].split(';')})
        if k not in first or int(r['birth_frame'])<int(first[k]['birth_frame']):first[k]=r
    candidates=[r for k,r in first.items() if pairs[k]==2 and int(r['residence_fs'])>=1000]
    row=dict(min(candidates,key=lambda r:(int(r['birth_frame']),int(r['seed']))))
    for k in ('seed','component','birth_frame','producer','death_frame','residence_fs','net_target_change'):
        row[k]=int(row[k]) if row[k] else None
    row['birth_ps']=float(row['birth_ps']);row['censored']=row['censored']=='True'
    path=HERE/f"full_dag_PAP-2_{row['seed']}.sqlite";checksum=s.digest(path)
    ex=s.trace(row);cs=ex['components'];es=ex['events'];aa=set(map(int,row['atoms'].split(';')))
    joins=[e for e in es if any(aa<=set(cs[c]['atoms']) for c in e['after']) and not any(aa<=set(cs[c]['atoms']) for c in e['before'])]
    ex['pair_join_events']=[compose([e],cs) for e in joins]
    ex['final_raw_events']=[compose([e],cs) for e in es[-12:]]
    ex['final_milestones']=[compose([e for e in es if lo<=e['frame']<=hi],cs)
                            for lo,hi in [(3670,3671),(3675,3685),(3690,3690)]]
    db=s.connect(path)
    relevant={a for stage in ex['final_milestones'] for side in ('before','after') for c in stage[side] for a in cs[c]['atoms']}
    ex['final_atom_sources']={a:dict(initial_component=i,source=t,source_unit=u)
                             for a,i,t,u in db.execute('SELECT * FROM sources') if a in relevant}
    db.close()
    ex['selection']=dict(rule='Earliest FIRST pair entry with >=1000 fs observed residence, among PAP-2 different-A pairs; ties by seed.',
                         different_A_pairs=sum(v==2 for v in pairs.values()),same_A_pairs=sum(v==1 for v in pairs.values()),eligible_pairs=len(candidates))
    ex['provenance']=dict(database=str(path),database_sha256=checksum)
    assert s.digest(path)==checksum
    # Only birth and +500 fs requested, without scanning to the later death frame.
    rec=next(r for r in s.MANIFEST['records'] if r['material']=='PAP-2' and r['seed']==row['seed'] and r['temperature_K']==1666)
    types=s.STRUCTURES['materials']['PAP-2']['elements_by_lammps_type'];frames=[row['birth_frame'],row['birth_frame']+50];geom=[]
    with Path(rec['trajectory']['path']).open() as f:
        while True:
            pos=f.tell();line=f.readline()
            if not line:break
            assert line.strip()=='ITEM: TIMESTEP';frame=int(f.readline())//100
            if frame>max(frames):break
            if frame not in frames:
                assert f.readline().strip()=='ITEM: NUMBER OF ATOMS';n=int(f.readline())
                for _ in range(n+5):f.readline()
                continue
            f.seek(pos);frame,cell,raw=s.frame_read(f);a,b=sorted(aa)
            assert types[raw[a][0]-1]==types[raw[b][0]-1]=='N'
            d=raw[b][1]-raw[a][1];frac=d@np.linalg.inv(cell);frac-=np.rint(frac)
            distance=min(np.linalg.norm((frac+np.array([i,j,k]))@cell) for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1))
            geom.append(dict(frame=frame,time_ps=frame*.01,NN_distance_A=float(distance),atoms=sorted(aa),
                             positions_A=[raw[a][1].tolist(),raw[b][1].tolist()],cell_A=cell.tolist()))
    assert [g['frame'] for g in geom]==frames
    ex['geometry']=geom;ex['provenance']['trajectory']=rec['trajectory']
    ex['provenance']['trajectory_hash_status']='Manifest hash, not rehashed; coordinates read directly at birth/+500fs.'
    return ex

if __name__=='__main__':
    co2=expand_co2()
    s.write_json('co2_n2_addendum_CO2.audit.json',co2)
    print('CO2',len(co2['events']),'events;',len(co2['root_inventory']),'roots',flush=True)
    print('CO2 net:',co2['full_net']['equation'],flush=True)
    for st in co2['milestones']:print(st['frames'],st['equation'],flush=True)
    for atom in co2['former_external_free_atoms']:print('former orphan',atom,flush=True)
    n2=n2_example();s.write_json('co2_n2_addendum_N2.audit.json',n2)
    print('N2',n2['target'],n2['geometry'],flush=True)
    for st in n2['final_raw_events']:print(st['frames'],st['equation'],flush=True)