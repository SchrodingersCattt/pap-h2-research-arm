"""Lossless iterative ancestor export; no depth/window/step cap or formula cancellation."""
import json
import os
from pathlib import Path

from .core import read_db, require, component, equation
from .net import convex_groups, net_block
from .closure import collect


def export(database, target, output):
    output = Path(output)
    partial = output.with_suffix(output.suffix+'.partial')
    def protect(inputs):
        for path in (output, partial):
            for source in map(Path, inputs):
                require(path.resolve() != source.resolve() and
                        not (path.exists() and source.exists() and os.path.samefile(path, source)),
                        f'output would overwrite input: {source}')

    protect([database])
    with read_db(database) as db:
        from .cli import verify_completion
        # Hash checks and all exported rows share one read snapshot, including WAL.
        db.execute('begin')
        done = verify_completion(db)
        record = json.loads(done['input_record'])
        config = json.loads(done['input_config'])
        protected = [database]
        for item in [record, *config.get('inputs', [])]:
            protected.extend(item[key] for key in ('path', 'trajectory', 'species') if key in item)
        if 'canonical' in record:
            md_manifest = Path(record['trajectory']).parent / 'input_manifest.json'
            protected.extend([md_manifest, json.loads(md_manifest.read_text())['lammps_input']])
        protect(protected)
        marker = db.execute('select * from targets where component=?', (target,)).fetchone()
        require(marker is not None, 'not an indexed target occurrence')
        events, components, roots, original, hydrogens, handoffs = collect(db, target)
        groups = convex_groups(events, handoffs)
        output.parent.mkdir(parents=True, exist_ok=True)
        with partial.open('w') as f:
            def write(kind, value):
                f.write(json.dumps(dict(kind=kind, value=value), ensure_ascii=False)+'\n')
            write('coverage', dict(target=marker, raw_birth_event=marker[2], events=len(events),
                                   raw_target_prerequisite_events=len(original),
                                   components=len(components), initial_roots=sorted(roots),
                                   readable_NET='dependency-convex occurrence NET; NOT_READY if any H unresolved',
                                   hydrogen_complete=all(h['target_relative_status'] == 'READY' for h in hydrogens),
                                   all_H_normalized_linearizations='NOT_COMPUTED'))
            for cid in sorted(components):
                c = components[cid]
                write('component', dict(zip(('id','smiles','atoms','bonds','formula','producer','born_frame'),
                                             (c[0],c[1],json.loads(c[2]),json.loads(c[3]),c[4],c[5],c[6]))))
            for eid in sorted(events):
                e = events[eid]
                write('event', dict(id=e[0], frame=e[1], before=json.loads(e[2]), after=json.loads(e[3]),
                                    parents=json.loads(e[4]),
                                    equation=equation([component(components[i]) for i in json.loads(e[2])],
                                                      [component(components[i]) for i in json.loads(e[3])], e[5]),
                                    raw_equation=e[5], target_birth=eid == marker[2],
                                    in_raw_target_prerequisites=eid in original))
            for h in hydrogens:
                write('hydrogen', h)
            for group in groups:
                write('net_block', net_block(group, events, marker[2], components))
            for row in db.execute('select * from sources order by atom'):
                if row[1] in roots:
                    write('initial_source', row)
        os.replace(partial, output)