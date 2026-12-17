"""Export and replay any water's full-reactant ancestry, with exact DB references.

The output is event-complete but references the immutable audited database for
component graph/atom/bond payloads rather than copying those millions of times.
"""
import argparse
import gzip
import json

from complete_water_chains import HERE, MATERIALS, SEEDS
from full_water_inventory import digest
from validate_full_water_dag import ancestors, connect


def export(material, seed, water_id, output):
    output=output.resolve()
    if not output.is_relative_to(HERE):
        raise ValueError('Output must stay within product_reaction_lineage')
    database=HERE/f'full_dag_{material}_{seed}.sqlite'
    db=connect(database)
    water=db.execute('SELECT frame,component,event,atoms,first_all,first_oxygen FROM water_entries WHERE id=?',(water_id,)).fetchone()
    if water is None:
        raise ValueError('Unknown water ID')
    frame,target,root,aa,fresh,first_x=water
    events=ancestors(db,root)
    live, initial=set(),{}
    with gzip.open(output,'wt') as f:
        header=dict(record='header',material=material,seed=seed,water_id=water_id,
            frame=frame,time_ps=frame*.01,target_component=target,target_atoms=json.loads(aa),
            first_all=bool(fresh),first_oxygen=bool(first_x),database=database.name,
            database_sha256=digest(database),root_event=root,event_count=len(events),
            component_payloads='components table, keyed by occurrence ID in the referenced database')
        f.write(json.dumps(header)+'\n')
        for eid,ef,before,after,parents,eq in events:
            b,a=json.loads(before),json.loads(after)
            for cid in set(b)-live:
                c=db.execute('SELECT graph,atoms,bonds,formula,producer,born_frame FROM components WHERE id=?',(cid,)).fetchone()
                assert c[4]==0 and c[5]==0 and cid not in initial
                initial[cid]=dict(graph=c[0],atoms=json.loads(c[1]),bonds=json.loads(c[2]),formula=c[3])
                live.add(cid)
            assert set(b)<=live and not(set(a)&live)
            live.difference_update(b)
            live.update(a)
            f.write(json.dumps(dict(record='event',id=eid,frame=ef,before=b,after=a,
                parents=json.loads(parents),equation=eq),separators=(',',':'))+'\n')
        assert target in live
        f.write(json.dumps(dict(record='replay_result',initial_components=initial,
            target_present=True,events=len(events),live_components=len(live)),separators=(',',':'))+'\n')
    db.close()
    result=dict(material=material,seed=seed,water_id=water_id,frame=frame,
        full_ancestor_events=len(events),initial_components=len(initial),target_present=True,
        file=output.name,bytes=output.stat().st_size,sha256=digest(output))
    output.with_suffix('.summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--material',choices=MATERIALS,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--water-id',type=int,required=True)
    p.add_argument('--output',type=str,required=True)
    args=p.parse_args()
    export(args.material,args.seed,args.water_id,HERE/args.output)


if __name__=='__main__':
    main()