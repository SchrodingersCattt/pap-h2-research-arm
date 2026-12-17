"""Focused read-only replay of stored routes; writes only a compact supplement."""
import gc
import hashlib
import json
from collections import Counter
from pathlib import Path

from co2_n2_close_core import Database, HERE, digest, inventory_replay, render_side, write_json
from orphan_h_publication import describe_handoff, publication_check


def main():
    paths = sorted([*HERE.glob('h2o_hcl_closed_routes.*.work.json'),
                    *HERE.glob('co2_n2_closed_*.work.json')])
    assert len(paths) == 13
    protected = set(paths)
    for pattern in ('*.audit.json', '*closed_routes.index.json', '*closed_routes.validation.json',
                    'migration_evidence/**/*', '*migration*.json', 'relocation*.json'):
        protected.update(p for p in HERE.glob(pattern) if p.is_file())
    hashes = {p: digest(p) for p in protected}
    rows, examples, originals, databases = [], [], [], {}
    for path in paths:
        r = json.loads(path.read_text())
        db = Database(r['material'], r['target']['seed'])
        assert db.sha256 == r['provenance']['database_sha256'], 'changed source database'
        databases[db.path.name] = db.sha256
        raw_hash = hashlib.sha256()
        events = [db.event(eid) for eid in r['raw_event_ids']]
        for event in events:
            raw_hash.update((json.dumps(event, sort_keys=True, separators=(',', ':'))+'\n').encode())
        assert raw_hash.hexdigest() == r['raw_event_records_sha256'], 'changed raw source events'
        for cid in r['initial_components']:
            c = db.comp(cid)
            assert c['producer'] == c['born_frame'] == 0 and c['formula'] != 'H'
            assert all(db.sources[a]['source'] in ('A', 'X') for a in c['atoms']), 'non-A/X source'
        final = inventory_replay(db, events, r['initial_components'])
        assert sorted(final) == r['raw_final_components'] and r['target']['component'] in final
        check = publication_check(db, r)
        assert check == r['publication'], 'publication result changed'
        assert not check['unsourced_H'] and not check['unresolved_raw_H_exits']
        stages = {eid:s for s in r['steps'] for eid in s['event_ids']}
        multineighbor = 0
        for fate in check['raw_H_fates']:
            proof = describe_handoff(db, fate['component'])
            multineighbor += len(proof['donor']['neighbors']) > 1 or len(proof['product']['neighbors']) > 1
            original = (r['material']=='DAP-2' and r['product']=='CO2' and
                (proof['atom'], fate['consumed_frame'], proof['residence_fs']) in
                ((3791,374,120),(3783,553,60)))
            stage = stages.get(proof['consumer'])
            # A small actual displayed exchange, not a synthetic production example.
            example = (stage is not None and proof['producer'] in stage['event_ids'] and
                len(examples) < 3 and len(stage['event_ids']) <= 6 and
                proof['donor']['component'] != proof['product']['component'] and
                set(proof['donor']['neighbors']).isdisjoint(proof['product']['neighbors']) and
                not any(x['route_id']==r['route_id'] and
                    any(s['STEP']==stage['STEP'] for s in x['actual_net_stages']) for x in examples) and
                proof['donor']['formula'] in ('HCl','CH4','H2O') and
                proof['donor']['formula'] != proof['product']['formula'])
            if original or example:
                proof.update(route_id=r['route_id'], target=r['target']['component'])
                proof['raw_producer_equation'] = render_side(db,Counter(db.event(proof['producer'])['before']))+' -> '+render_side(db,Counter(db.event(proof['producer'])['after']))
                proof['raw_consumer_equation'] = render_side(db,Counter(db.event(proof['consumer'])['before']))+' -> '+render_side(db,Counter(db.event(proof['consumer'])['after']))
                proof['actual_net_stages'] = [dict(STEP=s['STEP'],event_ids=s['event_ids'],net=s['netformula'])
                    for s in r['steps'] if {proof['producer'],proof['consumer']} & set(s['event_ids'])]
                proof['exact_return_groups'] = [g for g in r['removed_exact_returns']
                    if {proof['producer'],proof['consumer']} & set(g['event_ids'])]
                (originals if original else examples).append(proof)
        rows.append(dict(route_id=r['route_id'], isolated_H_verified=check['raw_H_occurrences'],
            long_H_over_50fs=check['long_H_occurrences'], multi_neighbor_handoffs=multineighbor,
            publication_status=check['status'], publication_result_identical=True,
            raw_source_sha256=raw_hash.hexdigest(), preparation_replay='PASS',
            initial_AX_components=len(r['initial_components'])))
        print(r['route_id'], rows[-1]['isolated_H_verified'], check['status'], flush=True)
        db.db.close()
        db.comp.cache_clear(); db.event.cache_clear(); db.identity.cache_clear()
        del db, r, check, events, stages
        gc.collect()
    assert len(originals) == 2 and examples
    assert Counter(r['publication_status'] for r in rows) == {'PASS':11,'NOT_READY':2}
    assert all(digest(p) == value for p,value in hashes.items()), 'protected source changed'
    assert all(digest(HERE/name) == value for name,value in databases.items()), 'database changed'
    write_json('donor_acceptor_validation.json', dict(schema='same-H-donor-acceptor-validation-v1',
        status='PASS', routes=rows, route_count=len(rows),
        isolated_H_route_occurrences=sum(r['isolated_H_verified'] for r in rows),
        long_H_over_50fs=sum(r['long_H_over_50fs'] for r in rows),
        source_ambiguities=0, publication_results_identical=True,
        protected_files_unchanged=len(hashes),
        protected_sha256={str(p.relative_to(HERE)):v for p,v in sorted(hashes.items())},
        database_sha256=databases, examples=examples, original_60_120fs_proofs=originals,
        policy='Same raw H occurrence: bonded original donor -> actual acceptor neighbors and bonded product; full A/X preparation. No residence gate.',
        scope='Route-occurrence counts, not unique trajectory population. Multi-neighbor graph transfers are not unique donor mechanisms. No elementary, charge, spin or radical assignment. Exact-return H may have no surviving displayed stage.',
        helper_sha256={name:digest(Path(__file__).with_name(name)) for name in
            ('verify_donor_acceptor.py','orphan_h_publication.py')}), pretty=True)


if __name__ == '__main__':
    main()