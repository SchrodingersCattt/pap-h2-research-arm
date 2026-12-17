"""Explicit manifests; per-trajectory atomic checkpoints; independently replayable validation."""
import argparse
import json
import os
import time
import hashlib
import re
import sqlite3
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

from tqdm import tqdm

from .core import TARGETS, digest, immutable_hash, table_hash, derived_hash, initialize, read_db, replay, require
from .export import export
from .species import compare
from .report import render_report


def atomic_json(path, value):
    temporary = path.with_suffix('.json.partial')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    os.replace(temporary, path)


def manifest(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    require(data['adapter'] == 'cached-component-dag-v1', 'only cached-component-dag-v1 supported')
    require(data['frames'] > 0 and data['step_fs'] > 0, 'invalid observation interval')
    require(data['elements_by_lammps_type'] == ['H', 'C', 'N', 'O', 'Cl', 'K'], 'wrong type-map')
    base = (path.parent / data['base']).resolve()
    if 'run_manifest' in data:
        run_path = base / data['run_manifest']
        canonical = json.loads(run_path.read_text())
        for key in ('model', 'variant'):
            require(key in canonical and (key not in data or data[key] == canonical[key]), f'canonical {key} mismatch')
            data[key] = canonical[key]
        for r in data['inputs']:
            matches = [x for x in canonical['records'] if f'{x["material"]}_{x["seed"]}' == r['id']
                       and x['temperature_K'] == data['temperature_K']]
            require(len(matches) == 1, 'ambiguous canonical species record')
            match = matches[0]
            require(match['material'] == r['material'], 'canonical material mismatch')
            for key in ('model', 'variant'):
                require(match[key] == data[key], f'canonical record {key} mismatch')
            require(os.path.samefile(base / r['trajectory'], match['trajectory']['path']), 'canonical trajectory mismatch')
            r['seed'] = match['seed']
            r['canonical'] = match
            r['species'] = str(run_path.parent / matches[0]['sidecars']['species']['path'])
    require(all(k in data for k in ('model','variant')), 'explicit model and variant required')
    require(len({r['id'] for r in data['inputs']}) == len(data['inputs']), 'duplicate input IDs')
    for r in data['inputs']:
        require(Path(r['id']).name == r['id'], 'unsafe input ID')
        r['path'] = str(base / r['path'])
        r['trajectory'] = str(base / r['trajectory'])
    return data


def input_identity(record, cfg, db):
    expected = {k: cfg[k] for k in ('model','variant','frames','step_fs')}
    expected.update({k: record[k] for k in ('material','seed')})
    require(record['id'] == f'{record["material"]}_{record["seed"]}', 'input ID mismatch')
    for k in ('temperature_K','steps_per_frame'):
        if k in cfg:
            expected[k] = cfg[k]
    metadata = {}
    for k,v in db.execute('select key,value from metadata'):
        try:
            metadata[k] = json.loads(v)
        except (ValueError, TypeError):
            metadata[k] = v
    for k,v in expected.items():
        if k in metadata:
            require(metadata[k] == v, f'source metadata {k} mismatch')
    trajectory = Path(record['trajectory'])
    evidence = {}
    if 'canonical' in record:
        trusted = trajectory.parent / 'input_manifest.json'
        md = json.loads(trusted.read_text())
        for k in ('material','seed','temperature_K'):
            require(md[k] == expected[k], f'MD {k} mismatch')
        require(md['model_id'] == cfg['model'], 'MD model mismatch')
        lmp = Path(md['lammps_input'])
        text = lmp.read_text()
        units = re.findall(r'^\s*units\s+(\w+)', text, re.M)
        steps = re.findall(r'^\s*timestep\s+([\d.eE+-]+)', text, re.M)
        dumps = re.findall(r'^\s*dump\s+\S+\s+all\s+custom\s+(\d+)\s+'+re.escape(trajectory.name)+r'\s', text, re.M)
        require(units == ['metal'] and len(steps) == len(dumps) == 1, 'ambiguous MD timestep evidence')
        require(int(dumps[0]) == cfg['steps_per_frame'] and float(steps[0])*1000*int(dumps[0]) == cfg['step_fs'], 'MD frame time mismatch')
        evidence = {str(p): digest(p) for p in (trusted,lmp)}
        require(digest(trajectory) == record['canonical']['trajectory']['sha256'], 'canonical trajectory content mismatch')
    else:
        require(metadata.get('step_fs') == cfg['step_fs'], 'trusted source step_fs required')
    types = typing(record, cfg['elements_by_lammps_type'])
    payload = dict(config=cfg, record=record, expected=expected, evidence=evidence, atom_types=types)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), types


def verify_completion(db):
    """Export requires both seals; unsealed v2 needs a successful full validate."""
    done = dict(db.execute('select key,value from completion'))
    require(done.get('state') == 'complete' and done.get('integrity_version') == '2', 'incomplete or legacy output; full upgrade required')
    require(table_hash(db) == done['table_sha256'], 'output copied tables changed')
    require(done.get('derived_sha256') == derived_hash(db), 'derived tables changed or unsealed; full validation required')
    record, cfg = json.loads(done['input_record']), json.loads(done['input_config'])
    require(immutable_hash(record['path']) == done['source_sha256'], 'source changed')
    identity, _ = input_identity(record, cfg, db)
    require(identity == done['input_identity_sha256'], 'effective input identity changed')
    return done


def typing(record, symbols):
    """Read only the first raw frame for identity/type; never infer bonds from raw dump."""
    with open(record['trajectory']) as f:
        require(f.readline().strip() == 'ITEM: TIMESTEP', 'invalid dump header')
        require(int(f.readline()) == 0, 'initial dump timestep not zero')
        require(f.readline().strip() == 'ITEM: NUMBER OF ATOMS', 'invalid atom header')
        n = int(f.readline())
        require(f.readline().startswith('ITEM: BOX BOUNDS'), 'invalid box header')
        for _ in range(3):
            f.readline()
        columns = f.readline().split()[2:]
        iid, itype = columns.index('id'), columns.index('type')
        result = {}
        for _ in range(n):
            row = f.readline().split()
            atom, typ = int(row[iid])-1, int(row[itype])
            require(atom not in result and 1 <= typ <= len(symbols), 'invalid dump identity/type')
            result[atom] = symbols[typ-1]
    return result


def check_index(db, summary):
    # Symmetric difference, not just aggregate totals: every target root is indexed once.
    wanted = "select id,formula,producer,case when producer=0 then 'initial' else 'entry' end from components where formula in ('H2O','CO2','N2','HCl')"
    actual = 'select component,formula,event,kind from targets'
    for a, b in ((wanted, actual), (actual, wanted)):
        require(db.execute(f'select count(*) from ({a} except {b})').fetchone()[0] == 0, 'target index mismatch')
    require(db.execute("select count(*) from components where formula='H'").fetchone()[0] ==
            db.execute('select count(*) from hydrogen').fetchone()[0], 'H coverage mismatch')
    require(summary['entries'] == {f: db.execute("select count(*) from targets where formula=? and kind='entry'", (f,)).fetchone()[0] for f in TARGETS}, 'census mismatch')


def validate_one(record, cfg, output, upgrade=False):
    """Full replay may seal missing v2 metadata, never unverified derived data.

    Existing seals must match before and after replay. Migration changes only
    completion metadata, under a writer lock after checking for raced changes.
    """
    require(output.exists(), 'missing output')
    with read_db(output) as db:
        db.execute('begin')
        done = dict(db.execute('select key,value from completion'))
        require(done.get('state') == 'complete', 'incomplete output')
        derived = derived_hash(db)
        if 'derived_sha256' in done:
            require(done['derived_sha256'] == derived, 'output derived tables changed')
        source_hash = immutable_hash(record['path'])
        require(done['source_sha256'] == source_hash, 'source changed')
        copied_hash = table_hash(db)
        with read_db(record['path']) as source:
            require(table_hash(source) == copied_hash, 'output/source copied table mismatch')
        identity, types = input_identity(record, cfg, db)
        if done.get('integrity_version') == '2':
            require(done['table_sha256'] == copied_hash, 'output copied tables changed')
            require(done['input_identity_sha256'] == identity, 'effective input identity changed')
        else:
            require(upgrade, 'legacy output requires build upgrade')
        # Recompute every H row, independently comparing identity and counterpart fields.
        import sqlite3
        with sqlite3.connect(':memory:') as audit:
            audit.execute('create table targets(component primary key,formula,event,kind)')
            audit.execute('create table hydrogen(component primary key,atom,provider,consumer,lifetime_fs,donor,donor_residuals,product,acceptors,neighbors,status)')
            summary = replay(db, cfg['frames'], cfg['step_fs'], sink=audit,
                             atom_types=types)
            require(json.loads(done['summary']) == summary, 'replay summary mismatch')
            check_index(db, summary)
            require(audit.execute('select count(*) from hydrogen').fetchone() ==
                    db.execute('select count(*) from hydrogen').fetchone(), 'same-H row count')
            for expected, actual in zip(audit.execute('select * from hydrogen order by component'), db.execute('select * from hydrogen order by component')):
                require(expected == actual, 'same-H audit mismatch')
        require(immutable_hash(record['path']) == source_hash, 'source mutated during validation')
    with sqlite3.connect(output) as writable:
        writable.execute('begin immediate')
        require(dict(writable.execute('select key,value from completion')) == done,
                'completion changed during validation')
        require(table_hash(writable) == copied_hash, 'output copied tables changed during validation')
        require(derived_hash(writable) == derived, 'output derived tables changed during validation')
        require(immutable_hash(record['path']) == source_hash, 'source mutated during validation')
        require(input_identity(record, cfg, writable)[0] == identity, 'effective input identity changed during validation')
        if upgrade and done.get('integrity_version') != '2':
            writable.executemany('insert or replace into completion values(?,?)', [
                ('integrity_version','2'), ('table_sha256',copied_hash),
                ('input_identity_sha256',identity), ('input_record',json.dumps(record)),
                ('input_config',json.dumps(cfg))])
        if 'derived_sha256' not in done:
            writable.execute('insert into completion values(?,?)', ('derived_sha256',derived))
    return summary


def run(args):
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    audit_path = root / 'audit.json'
    started = time.time()
    history = []
    if audit_path.exists():
        try:
            previous = json.loads(audit_path.read_text())
            history = previous.get('history', [])
            if not history:
                history = [command_summary(previous)]
        except (ValueError, AttributeError):
            pass  # An unreadable prior audit cannot approve the new attempt.
    audit = dict(state='in_progress', command=args.command, started_at_unix=started,
                 input_manifest=str(Path(args.input_manifest).resolve()),
                 inputs={}, completions={}, history=history)
    atomic_json(audit_path, audit)
    try:
        cfg = manifest(args.input_manifest)
        require(bool(cfg['inputs']), 'no inputs to validate')
        audit.update(adapter=cfg['adapter'], manifest_sha256=digest(args.input_manifest),
                     requested_inputs=[r['id'] for r in cfg['inputs']])
        atomic_json(audit_path, audit)
        run_inputs(args, cfg, root, audit)
        audit.update(state='complete', integrity_version=2,
                     elapsed_seconds=time.time()-started,
                     checks=dict(typed_topology=True, equation=True, source_copy=True))
        audit['history'] = history + [command_summary(audit)]
        # A source-census rebuild must not replace the final-product reading surface.
        report_path = root / ('source-census.md' if (root / 'terminal.audit.json').exists() else 'README.md')
        report_path.write_text(render_report(cfg, audit))
        atomic_json(audit_path, audit)
    except BaseException as exc:
        for key in ('integrity_version', 'checks', 'validation'):
            audit.pop(key, None)
        audit.update(state='failed', elapsed_seconds=time.time()-started,
                     error=f'{type(exc).__name__}: {exc}')
        audit['history'] = history + [command_summary(audit)]
        atomic_json(audit_path, audit)
        raise
    print(json.dumps(audit, ensure_ascii=False), flush=True)


def command_summary(audit):
    """Historical timing is not an approval of current inputs."""
    return {**{k: audit[k] for k in ('command', 'state', 'started_at_unix', 'elapsed_seconds',
                                    'manifest_sha256', 'requested_inputs', 'total_entries', 'error') if k in audit},
            'completed_inputs': list(audit.get('inputs', {})), 'audit_reference': 'audit.json'}


def process_record(r, cfg, bulk, command):
    """Own one trajectory checkpoint; return results without writing shared reports."""
    output = bulk / (r['id'] + '.sqlite')
    print(f'{r["id"]}: {command}', flush=True)
    if command == 'validate' or output.exists():
        report = validate_one(r, cfg, output, upgrade=command == 'build')
    else:
        partial = output.with_suffix('.sqlite.partial')
        # Interrupted current trajectory restarts; completed trajectories are checkpoints.
        for p in (partial, Path(str(partial)+'-wal'), Path(str(partial)+'-shm')):
            p.unlink(missing_ok=True)
        source_hash = immutable_hash(r['path'])
        with initialize(r['path'], partial) as db:
            copied_hash = table_hash(db)
            with read_db(r['path']) as source:
                require(table_hash(source) == copied_hash, 'snapshot table mismatch')
            identity, types = input_identity(r, cfg, db)
            report = replay(db, cfg['frames'], cfg['step_fs'], db, types)
            check_index(db, report)
            require(immutable_hash(r['path']) == source_hash, 'source mutated during build')
            db.executemany('insert into completion values(?,?)', [('state','complete'),
                           ('source_sha256',source_hash), ('summary',json.dumps(report)),
                           ('integrity_version','2'), ('table_sha256',copied_hash),
                           ('derived_sha256',derived_hash(db)),
                           ('input_identity_sha256',identity), ('input_record',json.dumps(r)),
                           ('input_config',json.dumps(cfg))])
            db.execute('create index target_formula on targets(formula,component)')
            db.execute('create index hydrogen_provider on hydrogen(provider)')
            db.commit()
            db.execute('pragma wal_checkpoint(TRUNCATE)')
        db.close()
        os.replace(partial, output)
    with read_db(output) as db:
        done = verify_completion(db)
        species = compare(db, r['species'], cfg['frames'], cfg['steps_per_frame']) if 'species' in r else None
    completion = {k: done[k] for k in (
        'integrity_version', 'source_sha256', 'table_sha256', 'derived_sha256', 'input_identity_sha256')}
    return report, completion, species


def run_inputs(args, cfg, root, audit):
    bulk = root / 'runtime'
    bulk.mkdir(parents=True, exist_ok=True)
    reports = audit['inputs']
    species_audits, hashes = {}, {}
    audit.update(source_sha256=hashes, independent_species=species_audits)
    workers = getattr(args, 'workers', 1)
    require(workers > 0, 'workers must be a positive integer')
    require(len({r['id'] for r in cfg['inputs']}) == len(cfg['inputs']), 'duplicate input IDs')

    def record_result(r, result):
        report, completion, species = result
        hashes[r['id']] = completion['source_sha256']
        if species is not None:
            species_audits[r['id']] = species
        audit['completions'][r['id']] = completion
        reports[r['id']] = report
        atomic_json(root / 'audit.json', audit)
        print(json.dumps(report, ensure_ascii=False), flush=True)

    with tqdm(total=len(cfg['inputs']), desc=args.command, unit='trajectory') as progress:
        if workers == 1:
            for r in cfg['inputs']:
                record_result(r, process_record(r, cfg, bulk, args.command))
                progress.update(1)
        else:
            failure = None
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
                futures = {pool.submit(process_record, r, cfg, bulk, args.command): r for r in cfg['inputs']}
                for future in as_completed(futures):
                    try:
                        result = future.result()
                    except Exception as exc:
                        # Drain other trajectories so their successful checkpoints remain audited.
                        if failure is None:
                            failure = exc
                        audit.update(state='failed', error=f'{type(exc).__name__}: {exc}')
                        atomic_json(root / 'audit.json', audit)
                    else:
                        record_result(futures[future], result)
                    finally:
                        progress.update(1)
            if failure is not None:
                raise failure
    totals = {f: sum(x['entries'][f] for x in reports.values()) for f in TARGETS}
    audit.update(total_entries=totals,
                 source_sha256=hashes, independent_species=species_audits,
                 validation='full replay' if args.command == 'validate' else 'full source replay + exact output index comparison',
                 semantic_family_deduplication='NOT_COMPUTED', all_H_normalized_linearizations='NOT_COMPUTED',
                 all_readable_exports_rendered=False)


def positive_int(value):
    try:
        result = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError('workers must be a positive integer') from None
    if result < 1:
        raise argparse.ArgumentTypeError('workers must be a positive integer')
    return result


def main():
    p = argparse.ArgumentParser(description='traj2report：完整观测谱系（cached DAG；不从 raw dump 推断键）')
    sub = p.add_subparsers(dest='command', required=True)
    for name, help_text in (('build', '构建或续跑逐轨迹索引'), ('validate', '完整重放校验并更新报告')):
        q = sub.add_parser(name, help=help_text)
        q.add_argument('--input-manifest', required=True)
        q.add_argument('--output-root', required=True)
        q.add_argument('--workers', type=positive_int, default=1,
                   help='bounded trajectory processes (default: 1; e.g. --workers 3); tqdm progress on stderr, nohup compatible')
    q = sub.add_parser('export', help='按需导出任意目标的完整前置谱系 JSONL')
    q.add_argument('--database', required=True)
    q.add_argument('--component', required=True, type=int)
    q.add_argument('--output', required=True)
    q = sub.add_parser('routes', aliases=['terminal-routes'], help='末帧全部存活目标、完整化学 NET 路线合并、共享准备网络及可读目录')
    q.add_argument('--input-manifest', required=True)
    q.add_argument('--output-root', required=True)
    q.add_argument('--workers', type=positive_int, default=1)
    q.add_argument('--resume', action='store_true', help='只读复用已完成的准备 bank；复核输入封印并重新分组和验证')
    q = sub.add_parser('route-export', help='完整展开一个末帧路线等价类，不截断准备分支')
    q.add_argument('--route-directory', required=True)
    q.add_argument('--route-id', '--route', dest='route', required=True)
    q.add_argument('--format', choices=('formula', 'smiles'), default='formula')
    q.add_argument('--output', required=True)
    q = sub.add_parser('terminal-validate', help='独立核对末帧覆盖、完整共享 NET、来源及等价类成员')
    q.add_argument('--output-root', required=True)
    q.add_argument('--workers', type=positive_int, default=1)
    for name in ('chemical-report', 'chemical-validate'):
        q = sub.add_parser(name, help='最终分子的中心生成主线与完整制备变体；旧缓存只读')
        q.add_argument('--input-manifest', required=True)
        q.add_argument('--output-root', required=True)
        q.add_argument('--workers', type=positive_int, default=1)
    q = sub.add_parser('chemical-export', help='按最终成员展开真实完整分子及所有制备分支')
    q.add_argument('--output-root', required=True)
    q.add_argument('--run', required=True)
    q.add_argument('--component', required=True, type=int)
    q.add_argument('--format', choices=('formula', 'smiles'), default='formula')
    q.add_argument('--output', required=True)
    q = sub.add_parser('coarse-report', help='已撤回的局部特征分桶入口；不是化学路径')
    q.add_argument('--output-root', required=True)
    q = sub.add_parser('equations-report', help='全量完整分子反应式及全部共享制备支路；formula/SMILES 同步导出')
    q.add_argument('--output-root', required=True, help='已验证的 traj2report 输入银行根目录')
    q.add_argument('--staging-output-root', required=True, help='新的交付输出目录，不覆盖已有文件')
    q.add_argument('--workers', type=positive_int, default=1)
    q = sub.add_parser('reaction-report', help='按完整 SMILES 抵消与归并的 reactionabcd 式双格式报告')
    q.add_argument('--output-root', required=True, help='已验证的 traj2report 输入银行根目录')
    q.add_argument('--staging-output-root', required=True, help='新的输出目录；验收前不覆盖正式交付')
    q.add_argument('--workers', type=positive_int, default=1)
    q = sub.add_parser('plain-report', help='仅二级路径标题和逐行完整方程；所有审计另存 JSON')
    q.add_argument('--output-root', required=True, help='已验证的 traj2report 输入银行根目录')
    q.add_argument('--destination-root', required=True, help='新的暂存输出目录')
    q.add_argument('--workers', type=positive_int, default=1)
    args = p.parse_args()
    if args.command == 'export':
        export(args.database, args.component, args.output)
    elif args.command in ('routes', 'terminal-routes'):
        from .terminal import run_terminal
        run_terminal(args)
    elif args.command == 'route-export':
        from .terminal import route_export
        route_export(args.route_directory, args.route, args.format, args.output)
    elif args.command == 'terminal-validate':
        from .terminal import validate_terminal
        validate_terminal(args.output_root, args.workers)
    elif args.command in ('chemical-report', 'chemical-validate'):
        require(args.command != 'chemical-report',
            'chemical-report local-motif documents are retired; no old formula/SMILES indexes will be regenerated')
        from .chemical import run_chemical
        run_chemical(args)
    elif args.command == 'chemical-export':
        from .chemical_report import chemical_export
        chemical_export(args)
    elif args.command == 'coarse-report':
        raise ValueError('coarse-report is withdrawn: local-feature bins do not establish chemical pathways; '
                         'use equations-report for full molecular formula/SMILES equations')
    elif args.command == 'equations-report':
        from .equations import run_equations
        run_equations(output_root=args.output_root, staging_output_root=args.staging_output_root,
                      workers=args.workers)
    elif args.command == 'reaction-report':
        from .reaction_report import run_report
        run_report(output_root=args.output_root, staging_output_root=args.staging_output_root,
                   workers=args.workers)
    elif args.command == 'plain-report':
        from .plain import run_plain
        run_plain(output_root=args.output_root, destination_root=args.destination_root,
                  workers=args.workers)
    else:
        run(args)