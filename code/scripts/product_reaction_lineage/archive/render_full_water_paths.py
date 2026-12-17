"""Equation-only oxygen-spine display, with full-reactant DAG references outside it.

Group only exactly equal ordered non-null formula equations along the target
oxygen's observed component lineage. No time/top-N/persistence filter and no
recrossing removal. These display families are not elementary mechanisms.
"""
import csv
import gzip
import hashlib
import json
from collections import Counter

from complete_water_chains import HERE, MATERIALS, SEEDS
from full_water_inventory import digest
from render_formula_only import atoms, latex
from validate_full_water_dag import connect


def main():
    assert all((HERE/f'full_dag_{m}_{s}.summary.json').is_file() for m in MATERIALS for s in SEEDS), 'Finish all DAG builds before rendering'
    summary, catalog = [], []
    with gzip.open(HERE/'first_water_path_index.jsonl.gz','wt') as index:
        for material in MATERIALS:
            families = {}
            instances = equation_instances = topology_instances = 0
            for seed in SEEDS:
                database=f'full_dag_{material}_{seed}.sqlite'
                db=connect(HERE/database)
                spines={r[0]:r[1:] for r in db.execute('SELECT id,oxygen,event,previous,formula_hash,equation_count FROM oxygen_spines')}
                events={r[0]:r[1:] for r in db.execute('SELECT id,frame,equation FROM events WHERE id IN (SELECT event FROM oxygen_spines)')}
                query='''SELECT w.id,w.frame,w.event,w.atoms,w.oxygen,w.ledger_line,
                    p.spine,p.formula_hash,p.equation_count,p.first_all,p.first_oxygen
                    FROM first_water_paths p JOIN water_entries w ON p.water_id=w.id ORDER BY w.id'''
                for wid,frame,root,aa,oxygen,line,spine,sig,n,fresh,first_x in db.execute(query):
                    chain=[]
                    cursor=spine
                    while cursor:
                        o,event,previous,signature,length=spines[cursor]
                        assert o==oxygen and previous<cursor
                        chain.append(event)
                        cursor=previous
                    chain.reverse()
                    assert chain[-1]==root
                    sequence=tuple(events[e][1] for e in chain if events[e][1])
                    assert len(sequence)==n
                    calculated=''
                    for eq in sequence:
                        calculated=hashlib.sha256((calculated+'\0'+eq).encode()).hexdigest()
                        a,b=eq.split(' -> ')
                        assert atoms(a)==atoms(b)
                    assert calculated==sig
                    if sig not in families:
                        families[sig]=dict(block=len(families)+1,sequence=sequence,
                            instances=0,first_all=0,first_frame=frame,last_frame=frame)
                    family=families[sig]
                    assert family['sequence']==sequence
                    family['instances']+=1
                    family['first_all']+=fresh
                    family['first_frame']=min(family['first_frame'],frame)
                    family['last_frame']=max(family['last_frame'],frame)
                    target=json.loads(aa)
                    source=[]
                    for a in target:
                        c,s,u=db.execute('SELECT initial_component,source,source_unit FROM sources WHERE atom=?',(a,)).fetchone()
                        source.append(dict(atom=a,initial_component=c,source=s,source_unit=u))
                    record=dict(material=material,seed=seed,database=database,water_id=wid,
                        frame=frame,time_ps=frame*.01,target_atoms=target,oxygen=oxygen,
                        initial_sources=source,full_ancestry_root_event=root,
                        oxygen_spine_events=chain,first_all=bool(fresh),first_oxygen=bool(first_x),
                        ledger_line=line,formula_family=sig,
                        display_file=f'{material}.first_water_spines.md',block=family['block'])
                    index.write(json.dumps(record,separators=(',',':'))+'\n')
                    instances+=1
                    equation_instances+=n
                    topology_instances+=len(chain)-n
                db.close()
            output=HERE/f'{material}.first_water_spines.md'
            with output.open('w') as f:
                for sig,family in families.items():
                    rows=[]
                    for eq in family['sequence']:
                        a,b=eq.split(' -> ')
                        rows.append(latex(a)+r' &\longrightarrow '+latex(b))
                    assert rows
                    f.write('$$\n\\begin{aligned}\n'+' \\\\\n'.join(rows)+'\n\\end{aligned}\n$$\n\n')
                    catalog.append(dict(material=material,formula_family=sig,
                        display_file=output.name,block=family['block'],instances=family['instances'],
                        first_all=family['first_all'],equations=len(rows),
                        first_frame=family['first_frame'],last_frame=family['last_frame']))
            result=dict(material=material,first_water_instances=instances,
                oxygen_spine_formula_families=len(families),equation_instances=equation_instances,
                formula_silent_spine_transitions=topology_instances,
                rendered_equations=sum(len(v['sequence']) for v in families.values()),
                display_file=output.name,display_bytes=output.stat().st_size,display_sha256=digest(output))
            summary.append(result)
            print(json.dumps(result),flush=True)
    with (HERE/'first_water_families.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(catalog[0]))
        writer.writeheader()
        writer.writerows(catalog)
    (HERE/'full_path_render_summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()