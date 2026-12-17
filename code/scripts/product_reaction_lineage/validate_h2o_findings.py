"""Independent replay and negative controls for selected H2O chains."""
import json
import sqlite3
from collections import Counter
from pathlib import Path
import numpy as np
import analyze_co2_n2 as shared

from lineage_paths import ANALYSIS_DIR

HERE=ANALYSIS_DIR

def identity(c):
    return (c['graph'],tuple(c['atoms']),tuple(c['bonds']))

def balanced(left,right,cs):
    return Counter(a for c in left for a in cs[str(c)]['atoms'])==Counter(a for c in right for a in cs[str(c)]['atoms'])

def validate(ex):
    cs=ex['components'];events=ex['events']
    r=ex['target']
    path=HERE/f"full_dag_{r['material']}_{r['seed']}.sqlite"
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    assert db.execute('SELECT born_frame FROM components WHERE id=?',(r['component'],)).fetchone()[0]==r['birth_frame']
    deaths=[frame for frame,before in db.execute('SELECT frame,before_ids FROM events WHERE frame=?',(r['death_frame'],)) if r['component'] in json.loads(before)]
    assert deaths==[r['death_frame']]
    assert (r['death_frame']-r['birth_frame'])*10==r['residence_fs']
    for p in ex['atom_paths']:
        assert db.execute('SELECT initial_component,source,source_unit FROM sources WHERE atom=?',(p['atom'],)).fetchone()==(p['initial_component'],p['source'],p['source_unit'])
    db.close()
    for e in events:assert balanced(e['before'],e['after'],cs)
    byid={e['id']:e for e in events}
    # Replay full unabridged spine from original initial components. An untraced
    # co-reactant, including a non-target free atom, causes failure here.
    initial=set(ex['complete_initial_components'])
    inventory=Counter(identity(cs[str(i)]) for i in initial)
    for e in events:
        before=Counter(identity(cs[str(i)]) for i in e['before'])
        assert not before-inventory, ('unexplained co-reactant',e['id'])
        inventory-=before
        inventory.update(identity(cs[str(i)]) for i in e['after'])
    assert inventory[identity(cs[str(ex['target']['component'])])]==1
    for cycle in ex['exact_closed_excursions']:
        delta=Counter()
        for eid in cycle:
            e=byid[eid]
            delta.update(identity(cs[str(c)]) for c in e['after'])
            delta.subtract(identity(cs[str(c)]) for c in e['before'])
        assert all(v==0 for v in delta.values())
    for s in ex['report_stages']:
        left=Counter(c for eid in s['event_ids'] for c in byid[eid]['before'])
        right=Counter(c for eid in s['event_ids'] for c in byid[eid]['after'])
        common=left&right
        assert dict(left-common)=={int(k):v for k,v in s['before'].items()}
        assert dict(right-common)=={int(k):v for k,v in s['after'].items()}
        assert dict(common)=={int(k):v for k,v in s['cancelled_occurrences'].items()}
    # Negative controls: atom omission and formula-equal bond rearrangement.
    e=events[-1]
    assert not balanced(e['before'],e['after'][:-1],cs)
    c=cs[str(ex['target']['component'])];fake=dict(c,bonds=[])
    assert c['formula']==fake['formula'] and identity(c)!=identity(fake)
    bad=json.loads(json.dumps(ex));bad['events']=bad['events'][1:]
    # A missing producing event must prevent complete initial-state replay.
    inv=Counter(identity(cs[str(i)]) for i in initial);missing_detected=False
    for e in bad['events']:
        before=Counter(identity(cs[str(i)]) for i in e['before'])
        if before-inv:missing_detected=True;break
        inv-=before;inv.update(identity(cs[str(i)]) for i in e['after'])
    assert missing_detected
    return dict(status='PASS',complete_initial_source_replay=True,events=len(events),
                exact_cycles=len(ex['exact_closed_excursions']),negative_controls=3)

def main():
    results=[]
    for i in range(1,7):
        name=f'h2o_example_{i}.audit.json';ex=json.loads((HERE/name).read_text())
        result=validate(ex);result['file']=name;results.append(result)
    shared.write_json('h2o_validation.json',dict(status='PASS',examples=results,
        census_checks='Independent species composition at all 90,009 frames; water_entries set equality; exact H-O-H topology; source database SHA256 unchanged, enforced during census.',
        limits='Species is an independent sidecar count, not an independent bond model. Geometry samples do not establish electronic charge/spin or an elementary mechanism.'))
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()