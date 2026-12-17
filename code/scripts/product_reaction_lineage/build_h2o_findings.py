"""H2O-only report inputs; immutable existing databases and trajectory sidecars."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import analyze_co2_n2 as shared

from lineage_paths import ANALYSIS_DIR

HERE = ANALYSIS_DIR

def output(name, obj):
    shared.write_json('h2o_' + name + '.json', obj)

def census():
    allrows, summaries, provenance = [], [], []
    for rec in shared.MANIFEST['records']:
        if rec['temperature_K'] != 1666:
            continue
        mat, seed = rec['material'], rec['seed']
        path = HERE / f'full_dag_{mat}_{seed}.sqlite'
        if not path.exists():
            continue
        print('H2O census', mat, seed, flush=True)
        checksum = shared.digest(path)
        db = shared.connect(path)
        with Path(rec['trajectory']['path']).open() as f:
            _, _, raw = shared.frame_read(f)
        types = shared.STRUCTURES['materials'][mat]['elements_by_lammps_type']
        elements = {a: types[v[0]-1] for a,v in raw.items()}
        sources = {a:(s,u) for a,_,s,u in db.execute('SELECT * FROM sources')}
        selected = {}
        for cid, graph, atoms, bonds, formula, producer, birth in db.execute("SELECT * FROM components WHERE formula='H2O'"):
            aa, bb = json.loads(atoms), json.loads(bonds)
            assert Counter(elements[a] for a in aa) == {'H':2,'O':1}
            oxygen = next(a for a in aa if elements[a]=='O')
            edges = {tuple(sorted(map(int,b.split('-')[:2]))) for b in bb}
            assert edges == {tuple(sorted((oxygen,h))) for h in aa if h!=oxygen}
            selected[cid] = dict(material=mat, seed=seed, target='H2O', component=cid,
                atoms=';'.join(map(str,sorted(aa))), oxygen=oxygen, birth_frame=birth,
                producer=producer, death_frame=None, censored=True,
                source_pattern=''.join(sorted(sources[a][0] for a in aa)),
                atom_sources=';'.join(f'{a}:{sources[a][0]}:{sources[a][1]}' for a in aa))
        for eid,frame,before in db.execute('SELECT id,frame,before_ids FROM events'):
            for cid in json.loads(before):
                if cid in selected:
                    assert selected[cid]['death_frame'] is None
                    selected[cid].update(death_frame=frame,censored=False)
        stock = np.zeros(10001,dtype=int)
        seen = set()
        for r in sorted(selected.values(),key=lambda r:(r['birth_frame'],r['component'])):
            birth, death = r['birth_frame'], r['death_frame']
            r.update(birth_ps=birth*.01, residence_fs=((10000 if death is None else death)-birth)*10,
                     first_triple_formation=r['atoms'] not in seen)
            seen.add(r['atoms'])
            stock[birth:10001 if death is None else death] += 1
        ledger = list(db.execute('SELECT component FROM water_entries'))
        assert {c for (c,) in ledger} == set(selected) and len(ledger)==len(selected)
        species = shared.RUN / rec['sidecars']['species']['path']
        sh = shared.digest(species)
        assert sh == rec['sidecars']['species']['sha256']
        frames = 0
        with species.open() as f:
            for line in f:
                tok=line.split(); assert int(tok[1][:-1])==frames*100
                count=sum(int(n) for graph,n in zip(tok[2::2],tok[3::2])
                    if Counter(re.findall(r'\[([A-Z][a-z]?)',graph))=={'H':2,'O':1})
                assert count==stock[frames], (mat,seed,frames,count,stock[frames])
                frames+=1
        assert frames==10001
        rr=list(selected.values()); lifetimes=[r['residence_fs'] for r in rr]
        summaries.append(dict(material=mat,seed=seed,entries=len(rr),distinct_triples=len(seen),
            first_formations=sum(r['first_triple_formation'] for r in rr),
            reentries=sum(not r['first_triple_formation'] for r in rr),end_stock=int(stock[-1]),
            entries_ge_500fs=sum(t>=500 for t in lifetimes),AAX_entries=sum(r['source_pattern']=='AAX' for r in rr),
            censored=sum(r['censored'] for r in rr),
            **{f'residence_{q}_fs':float(np.percentile(lifetimes,p)) for q,p in [('min',0),('p25',25),('median',50),('p75',75),('p95',95),('max',100)]},
            lt50fs=sum(t<50 for t in lifetimes),fs50_499=sum(50<=t<500 for t in lifetimes),species_frames_verified=frames))
        db.close(); assert shared.digest(path)==checksum
        provenance.append(dict(material=mat,seed=seed,database=str(path),database_sha256=checksum,
            database_unchanged=True,species=str(species),species_sha256=sh,trajectory=rec['trajectory']))
        allrows.extend(rr)
    assert len(summaries)==9
    shared.write_csv('h2o_census.csv',allrows); shared.write_csv('h2o_summary.csv',summaries)
    output('census.audit',dict(summary=summaries,provenance=provenance,
        definition='All exact component occurrences, 0–100 ps; 10 fs frames. Residence is birth to consumption; final survivors right-censored. Re-entry means same atom triple appeared previously, not necessarily same bonds. 500 fs is diagnostic only.'))
    return allrows

def examples(rows):
    chosen=[]
    for mat in ('DAP-2','PAP-2','PAP-H2'):
        rr=[r for r in rows if r['material']==mat and r['source_pattern']=='AAX' and r['first_triple_formation']]
        robust=[r for r in rr if r['residence_fs']>=500]
        chosen.append(min(robust or rr,key=lambda r:(r['birth_frame'],r['seed'])))
    for short in json.loads((HERE/'AX_short_examples.json').read_text()):
        p=short['provenance'][0]
        r=next(r for r in rows if r['material']==short['material'] and r['seed']==p['seed'] and r['component']==p['target_component'])
        if r not in chosen: chosen.append(r)
    exs=[]
    for r in chosen:
        print('Trace H2O',r['material'],r['seed'],r['birth_ps'],r['residence_fs'],flush=True)
        ex=shared.trace(r)
        # Expand ALL co-reactants recursively, not just the three target atoms.
        db=shared.connect(HERE/f"full_dag_{r['material']}_{r['seed']}.sqlite")
        cs=ex['components']; es={e['id']:e for e in ex['events']}
        pending=[c for e in es.values() for c in e['before']]; visited=set()
        while pending:
            cid=pending.pop()
            if cid in visited:continue
            visited.add(cid)
            if cid not in cs:
                x=db.execute('SELECT * FROM components WHERE id=?',(cid,)).fetchone()
                cs[cid]=dict(id=x[0],graph=x[1],atoms=json.loads(x[2]),bonds=json.loads(x[3]),formula=x[4],producer=x[5],born_frame=x[6])
            eid=cs[cid]['producer']
            if eid:
                if eid not in es:
                    x=db.execute('SELECT id,frame,before_ids,after_ids FROM events WHERE id=?',(eid,)).fetchone()
                    es[eid]=dict(id=x[0],frame=x[1],before=json.loads(x[2]),after=json.loads(x[3]))
                pending.extend(es[eid]['before'])
                for other in es[eid]['after']:
                    if other not in cs:
                        x=db.execute('SELECT * FROM components WHERE id=?',(other,)).fetchone()
                        cs[other]=dict(id=x[0],graph=x[1],atoms=json.loads(x[2]),bonds=json.loads(x[3]),formula=x[4],producer=x[5],born_frame=x[6])
        db.close()
        ex['events']=sorted(es.values(),key=lambda e:(e['frame'],e['id']))
        ex['complete_initial_components']=sorted(c for c in visited if not cs[c]['producer'])
        delta=Counter();stack=[];keys=[frozenset()];seen={frozenset():0};cycles=[]
        ident=lambda c:(cs[c]['graph'],tuple(cs[c]['atoms']),tuple(cs[c]['bonds']))
        for e in ex['events']:
            delta.update(ident(c) for c in e['after']);delta.subtract(ident(c) for c in e['before'])
            key=frozenset((k,v) for k,v in delta.items() if v)
            if key in seen:
                n=seen[key];cycles.append([x['id'] for x in stack[n:]]+[e['id']]);stack=stack[:n]
                for old in keys[n+1:]:seen.pop(old)
                keys=keys[:n+1]
            else:stack.append(e);keys.append(key);seen[key]=len(stack)
        ex['exact_closed_excursions']=cycles;ex['retained_event_ids']=[e['id'] for e in stack]
        ex['scope']='Full recursive co-reactant ancestry to initial components; exact full-state cycles removed; net summaries are not elementary steps.'
        cs=ex['components']; comp=lambda c:cs[c]
        retained=[e for e in ex['events'] if e['id'] in ex['retained_event_ids']]
        clusters=[]
        for e in retained:
            if clusters and e['frame']-clusters[-1][0]['frame']<=5 and set(e['before']) & {c for x in clusters[-1] for c in x['after']}:
                clusters[-1].append(e)
            else: clusters.append([e])
        stages=[]
        for cluster in clusters:
            left=Counter(c for e in cluster for c in e['before']); right=Counter(c for e in cluster for c in e['after'])
            common=left&right;left-=common;right-=common
            assert Counter(a for c,n in left.items() for a in comp(c)['atoms'] for _ in range(n))==Counter(a for c,n in right.items() for a in comp(c)['atoms'] for _ in range(n))
            a=Counter();b=Counter()
            for c,n in left.items():a[comp(c)['formula']]+=n
            for c,n in right.items():b[comp(c)['formula']]+=n
            stages.append(dict(event_ids=[e['id'] for e in cluster],frames=[cluster[0]['frame'],cluster[-1]['frame']],
                before=dict(left),after=dict(right),cancelled_occurrences=dict(common),
                equation=shared.side(a)+' -> '+shared.side(b),formula_silent=a==b))
        ex['report_stages']=stages
        ex['isolated_H_transfers']=[]
        # Inspect all actual isolated-H intermediates in composed clusters, not formula matching.
        for stage in stages:
            for cid in stage['cancelled_occurrences']:
                c=comp(cid)
                if c['formula']!='H':continue
                h=c['atoms'][0]
                birth=next(e for e in retained if cid in e['after'])
                death=next(e for e in retained if cid in e['before'])
                donor=next(comp(i) for i in birth['before'] if h in comp(i)['atoms'])
                acceptor=next(comp(i) for i in death['after'] if h in comp(i)['atoms'])
                neighbors=lambda x:sorted({a for bond in x['bonds'] for a in map(int,bond.split('-')[:2]) if h in list(map(int,bond.split('-')[:2])) and a!=h})
                ex['isolated_H_transfers'].append(dict(hydrogen=h,birth_frame=birth['frame'],death_frame=death['frame'],
                    donor_neighbors=neighbors(donor),acceptor_neighbors=neighbors(acceptor),geometry=[]))
        exs.append(ex)
    geometry(exs)
    for i,ex in enumerate(exs):output(f'example_{i+1}.audit',ex)
    output('examples.index',[dict(file=f'h2o_example_{i+1}.audit.json',target=e['target'],
        stages=e['report_stages'],atom_paths=e['atom_paths'],geometry=e['geometry'],isolated_H_transfers=e['isolated_H_transfers']) for i,e in enumerate(exs)])
    return exs

def geometry(exs):
    groups=defaultdict(list)
    for ex in exs:groups[(ex['target']['material'],ex['target']['seed'])].append(ex)
    for (mat,seed),group in groups.items():
        rec=next(r for r in shared.MANIFEST['records'] if r['material']==mat and r['seed']==seed and r['temperature_K']==1666)
        types=shared.STRUCTURES['materials'][mat]['elements_by_lammps_type'];requests=set()
        for ex in group:
            r=ex['target'];birth=r['birth_frame'];last=10000 if r['death_frame'] is None else r['death_frame']-1
            ex['geometry_requested_frames']=sorted({min(birth+d,last) for d in (0,1,2,5,10,25,50)})
            ex['geometry']=[];requests.update(ex['geometry_requested_frames'])
            for h in ex['isolated_H_transfers']:
                h['requested_frames']=list(range(max(0,h['birth_frame']-1),h['death_frame']+2));requests.update(h['requested_frames'])
        print('Geometry H2O',mat,seed,'through frame',max(requests),flush=True)
        with Path(rec['trajectory']['path']).open() as f:
            while True:
                pos=f.tell();line=f.readline()
                if not line:break
                assert line.strip()=='ITEM: TIMESTEP'
                frame=int(f.readline())//100
                if frame>max(requests):break
                if frame not in requests:
                    assert f.readline().strip()=='ITEM: NUMBER OF ATOMS'
                    n=int(f.readline())
                    for _ in range(n+5):f.readline()
                    continue
                f.seek(pos);frame,cell,raw=shared.frame_read(f);inv=np.linalg.inv(cell)
                def vec(a,b):
                    frac=(raw[b][1]-raw[a][1])@inv;frac-=np.rint(frac)
                    return min(((frac+np.array([i,j,k]))@cell for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1)),key=np.linalg.norm)
                for ex in group:
                    if frame in ex['geometry_requested_frames']:
                        aa=list(map(int,ex['target']['atoms'].split(';')));o=ex['target']['oxygen'];hh=[a for a in aa if a!=o]
                        assert types[raw[o][0]-1]=='O' and all(types[raw[h][0]-1]=='H' for h in hh)
                        v,w=(vec(o,h) for h in hh)
                        ex['geometry'].append(dict(frame=frame,OH_distances_A=[float(np.linalg.norm(v)),float(np.linalg.norm(w))],
                            HOH_angle_deg=float(np.degrees(np.arccos(np.clip(np.dot(v,w)/np.linalg.norm(v)/np.linalg.norm(w),-1,1))))))
                    for h in ex['isolated_H_transfers']:
                        if frame in h['requested_frames']:
                            h['geometry'].append(dict(frame=frame,donor_H_A={a:float(np.linalg.norm(vec(a,h['hydrogen']))) for a in h['donor_neighbors']},
                                acceptor_H_A={a:float(np.linalg.norm(vec(a,h['hydrogen']))) for a in h['acceptor_neighbors']}))
        for ex in group:assert [g['frame'] for g in ex['geometry']]==ex['geometry_requested_frames']

if __name__=='__main__':
    import sys
    if '--examples' in sys.argv:
        import csv
        rows=list(csv.DictReader((HERE/'h2o_census.csv').open()))
        for r in rows:
            for k in ('seed','component','oxygen','birth_frame','producer','death_frame','residence_fs'):
                r[k]=int(r[k]) if r[k] else None
            for k in ('censored','first_triple_formation'):r[k]=r[k]=='True'
            r['birth_ps']=float(r['birth_ps'])
    else:rows=census()
    examples(rows)