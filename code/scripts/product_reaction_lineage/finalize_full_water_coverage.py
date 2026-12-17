"""Validate equation-only exports and write honest, machine-readable scope."""
import csv
import gzip
import json
import re
from collections import Counter

from complete_water_chains import HERE, MATERIALS, SEEDS
from full_water_inventory import digest
from render_formula_only import atoms


def read_json(name):
    return json.loads((HERE/name).read_text())


def formula_side(text):
    terms=[]
    for term in text.split(' + '):
        match=re.fullmatch(r'(?:(\d+)\\,)?\\mathrm\{(.+)\}',term)
        assert match,term
        coefficient,formula=match.groups()
        formula=re.sub(r'_\{(\d+)\}',r'\1',formula)
        assert re.fullmatch(r'(?:[A-Z][a-z]?\d*)+',formula),formula
        terms.append((coefficient+' ' if coefficient else '')+formula)
    return ' + '.join(terms)


def main():
    inventory=read_json('full_inventory_summary.json')
    dags=read_json('full_dag_summary.json')
    validation=read_json('full_dag_validation.json')
    rendering=read_json('full_path_render_summary.json')
    assert len(inventory)==len(dags)==len(validation)==9
    assert all(v['all_checks_passed'] and v['last_traced_frame']==10000 for v in validation)
    counts=Counter()
    by_material={m:Counter() for m in MATERIALS}
    for row in inventory:
        counts.update(row['counts'])
        by_material[row['material']].update(row['counts'])
    expected={}
    old_first_oxygen=old_first_all=0
    first_non_net=first_all_non_net=0
    for m in MATERIALS:
        for s in SEEDS:
            old=read_json(f'complete_chains_{m}_{s}.json')
            old_keys={(r['frame'],tuple(r['target_atoms'])) for r in old['chains']}
            for row in read_json(f'full_inventory_{m}_{s}.json')['selected']:
                key=(m,s,row['frame'],tuple(row['target_atoms']))
                assert key not in expected
                expected[key]=row
                if (row['frame'],tuple(row['target_atoms'])) in old_keys:
                    old_first_oxygen+=row['first_X_oxygen_use']
                    old_first_all+=row['all_three_first_use']
                first_non_net+=row['net_water']<=0
                first_all_non_net+=(row['net_water']<=0 and row['all_three_first_use'])
    with (HERE/'first_water_families.csv').open() as f:
        families={(r['display_file'],int(r['block'])):r for r in csv.DictReader(f)}
    instance_counts=Counter()
    with gzip.open(HERE/'first_water_path_index.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line)
            key=(r['material'],r['seed'],r['frame'],tuple(r['target_atoms']))
            census=expected.pop(key)
            assert r['first_all']==census['all_three_first_use'] and r['first_oxygen']==census['first_X_oxygen_use']
            assert r['ledger_line']==census.get('ledger_line')
            for got,want in zip(r['initial_sources'],census['initial_sources']):
                assert got['source']==want['source'] and got['source_unit']==want['unit']
            family_key=(r['display_file'],r['block'])
            assert families[family_key]['formula_family']==r['formula_family']
            assert r['oxygen_spine_events'][-1]==r['full_ancestry_root_event']
            instance_counts[family_key]+=1
    assert not expected
    assert all(instance_counts[k]==int(r['instances']) for k,r in families.items())
    formula_checks=[]
    for m in MATERIALS:
        file=f'{m}.first_water_spines.md'
        state='outside'
        blocks=equations=rows=0
        with (HERE/file).open() as f:
            for line in f:
                line=line.rstrip('\n')
                if not line:
                    assert state=='outside'
                    continue
                if state=='outside':
                    assert line=='$$'
                    state='begin'
                elif state=='begin':
                    assert line==r'\begin{aligned}'
                    state='equations'
                    blocks+=1
                    rows=0
                elif state=='equations':
                    if line==r'\end{aligned}':
                        assert rows==int(families[(file,blocks)]['equations'])
                        state='end'
                    else:
                        if line.endswith(' \\\\'):
                            line=line[:-3]
                        a,b=line.split(r' &\longrightarrow ')
                        assert atoms(formula_side(a))==atoms(formula_side(b))
                        equations+=1
                        rows+=1
                else:
                    assert state=='end' and line=='$$'
                    state='outside'
        assert state=='outside'
        rendered=next(r for r in rendering if r['material']==m)
        assert blocks==rendered['oxygen_spine_formula_families']
        assert equations==rendered['rendered_equations']
        assert digest(HERE/file)==rendered['display_sha256']
        formula_checks.append(dict(material=m,blocks=blocks,equations=equations,
            equation_only=True,all_elements_balanced=True))
    (HERE/'full_formula_validation.json').write_text(json.dumps(formula_checks,indent=2)+'\n')
    endpoint=read_json('late100ps_full_ancestry.jsonl.summary.json')
    assert endpoint['frame']==10000 and endpoint['target_present']
    assert digest(HERE/endpoint['file'])==endpoint['sha256']
    result=dict(scope='Nine 1666 K ft_iter7/reacnet-si01-10fs trajectories, frames 0..10000 at 0.01 ps',
        counts=dict(counts),by_material={m:dict(c) for m,c in by_material.items()},
        last_scanned_frame=10000,last_traced_frame=10000,
        all_three_first_use_last_frame=max(r['all_three_first_use_last_frame'] for r in inventory),
        first_X_oxygen_last_frame=max(r['first_X_oxygen_last_frame'] for r in inventory),
        initial_X_oxygens=sum(r['initial_X_oxygen_count'] for r in inventory),
        X_oxygens_never_in_water=sum(r['initial_X_oxygen_count'] for r in inventory)-counts['first_X_oxygen_use'],
        non_net_positive_water_entries=counts['water_component_entries']-counts['net_water_ledger_entries'],
        first_X_oxygen_entries_not_net_positive=first_non_net,
        all_three_first_use_entries_not_net_positive=first_all_non_net,
        prior_complete_chains=sum(r['old_expanded_chains_exactly_matched'] for r in validation),
        newly_covered_first_X_oxygen_paths=counts['first_X_oxygen_use']-old_first_oxygen,
        newly_covered_all_three_first_use_paths=counts['all_three_first_use']-old_first_all,
        shared_events=sum(r['events'] for r in dags),component_occurrences=sum(r['component_occurrences'] for r in dags),
        database_bytes=sum(r['database_bytes'] for r in dags),
        oxygen_spine_formula_families=sum(r['oxygen_spine_formula_families'] for r in rendering),
        rendered_equations=sum(r['rendered_equations'] for r in rendering),
        full_trajectory_census_complete=True,all_observed_water_entries_have_full_reactant_DAG=True,
        all_first_X_oxygen_paths_indexed=True,all_histories_individually_expanded=False,
        mechanistic_equivalence_or_elementary_barriers_established=False,
        family_definition='Identical ordered non-null formula equations on target oxygen lineage; not full-reactant DAG isomorphism or elementary mechanisms',
        endpoint_export=endpoint,trajectories=inventory,validation=validation,formula_validation=formula_checks,
        source_map_sha256=inventory[0]['source_map_sha256'],
        preserved_equation_docs={f'{m}.md':digest(HERE/f'{m}.md') for m in MATERIALS})
    assert digest(__import__('water_stream').STAGES)==result['source_map_sha256']
    (HERE/'full_water_coverage.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Full 100 ps water ancestry: coverage and reading guide','',
        'All outputs here are exploratory and confined to this temporary directory. No manuscript, SI, formal workflow or repository configuration was changed.','',
        '## Completed scope','',
        f"Nine trajectories, 10,001 frames each (0–100.00 ps). All {counts['water_component_entries']:,} observed water-component entries have exact full-reactant ancestry represented by shared event DAGs. This includes every one of the {counts['net_water_ledger_entries']:,} original net-water ledger rows and the {result['non_net_positive_water_entries']:,} additional non-net-positive entries. No time/top-N truncation was used.",'',
        '| Material | Water entries | Net-water ledger | All three atoms first use | X oxygen first use |',
        '|---|---:|---:|---:|---:|']
    for m,c in by_material.items():
        lines.append(f"| {m} | {c['water_component_entries']:,} | {c['net_water_ledger_entries']:,} | {c['all_three_first_use']:,} | {c['first_X_oxygen_use']:,} |")
    lines += ['',
        f"All-three first use extends to frame {result['all_three_first_use_last_frame']} ({result['all_three_first_use_last_frame']*.01:.2f} ps); first X-oxygen use extends to frame 10000 (100.00 ps). Of {result['initial_X_oxygens']:,} initial X oxygens, {result['X_oxygens_never_in_water']:,} were never observed in water. There are {counts['recycling_or_exchange_entries']:,} entries with at least one target atom previously in water; this class overlaps first-X-oxygen use when only its H atoms have prior water history.",'',
        f"First-use tests compare to all preceding observed water, not just the net-water ledger. {first_non_net:,} first-X-oxygen entries are non-net-positive and would be missed by selecting only the original ledger. Simultaneous current-frame waters are tested against the same prior-frame history.",'',
        f"Relative to the preserved 209 early expanded chains, {result['newly_covered_all_three_first_use_paths']:,} all-three-first-use targets and {result['newly_covered_first_X_oxygen_paths']:,} first-X-oxygen targets now have full shared ancestry. The two groups overlap and must not be added.",'',
        '## Files and exact meaning','',
        '- `DAP-2.md`, `PAP-2.md`, `PAP-H2.md`, `complete_chains_*.json` and `formula_only_index.json`: preserved early **full-reactant expanded chains**, still only 0–2 ps. Their old coverage files are historical, not the new full-time scope.',
        '- `*.first_water_spines.md`: equation-only documents for **all first-X-oxygen paths**. These follow the actual target oxygen through balanced adjacent-frame events. They do **not** expand the upstream histories of every accompanying reactant; do not present a spine block as a full-reactant chain. Full companion-reactant ancestry is in its referenced DAG.',
        f"- `first_water_families.csv`: {result['oxygen_spine_formula_families']:,} display families, defined solely by identical ordered formula sequences on the oxygen lineage. This is not a count of distinct elementary mechanisms. No recrossing deduplication or residence cutoff is applied.",
        '- `first_water_path_index.jsonl.gz`: every first-X-oxygen instance; exact target atoms, initial A/X unit IDs, frame, database, water ID, full-ancestry root event, oxygen-spine event IDs and formula-document block. It preserves formula-silent events omitted from equation display.',
        '- `full_dag_<material>_<seed>.sqlite`: `components` stores graph/atom/bond identities and occurrence-specific producer events; `events` stores balanced before/after occurrences and all reactant-parent events; `sources` maps frame-zero atoms to original A/X units; `water_entries` includes all water identities and original ledger line references; `oxygen_spines` and `first_water_paths` index first use.',
        f"- Nine DAGs store {result['shared_events']:,} shared events and {result['component_occurrences']:,} component occurrences in {result['database_bytes']:,} bytes. Recurring identical atom/bond configurations receive new occurrence IDs after consumption; this prevents false cyclic ancestry.",
        '- `full_inventory_*.json`: independent full raw-timeline census, first-use target identities and direct balanced steps; `full_water_coverage.json`: consolidated authoritative scope; `full_dag_validation.json` and `full_formula_validation.json`: independent validation.',
        f"- `late100ps_full_ancestry.jsonl.gz`: actually exported and replayed first-X-oxygen water at 100.00 ps (PAP-H2 seed 26083101, water ID {endpoint['water_id']}); {endpoint['full_ancestor_events']:,} ancestor events from {endpoint['initial_components']} frame-zero components. Event records refer to the hashed database for component payloads.",
        '- `export_full_dag_chain.py`: parameterized export/replay for any water ID, not just the endpoint demonstration. `parents` recursively followed with deduplication gives full-reactant ancestry, not just the oxygen spine.','',
        '## Validation','',
        f"All 90,009 sampled frames and {result['shared_events']:,} events passed independent persisted-database replay: live precursor availability, atom-ID and element balance, acyclic parent dependencies and exact water-target membership. All 209 old expanded chains match the new ancestor DAGs event-for-event using graph/atom/bond identity. Every ledger row was matched during build, including equality of its balanced direct equation. All {result['rendered_equations']:,} displayed equations passed an independent equation-only syntax/element-balance check; all 15,595 first-use path index entries match the independent census and source units.",'',
        '## Boundaries (not silently omitted)','',
        '- Full observed microscopic ancestry is stored as a shared DAG, not printed separately millions of times. We do not enumerate every possible linearization of simultaneous independent events or solve mechanistic graph-isomorphism classification. The formula-family display is a narrower, explicitly defined grouping.',
        '- A lineage event is a connected component of the adjacent-frame component-overlap graph at 10 fs resolution. It is not proof of an elementary reaction, a rate-limiting step, a barrier or a causal electronic mechanism. Unobserved sub-frame intermediates cannot be recovered.',
        '- No 500 fs persistence filter is applied. Short-lived H2O/H3O exchanges and other recrossings remain in the exact DAG and census; they are not counted as independent physical reaction mechanisms.',
        '- Formulas omit charges/radical assignments and may hide isomerization. Such transitions remain in the exact graph/atom/bond audit even when the canceled formula equation is empty.',
        '- All-three-first-use refers only to the three target atoms, not to all atoms in its extended upstream reaction network.',
        '- Existing A/X source maps omit K. Only initial components explicitly verified as K are allowed to lack a source entry; no B-unit ID is invented.',
        '- Pipeline readers require completed per-database summary manifests. An existing SQLite file alone is not a completion signal; one premature validation launch failed this condition, and the final nine-database validation was rerun after completion.',
        '', '## Reproduction order','',
        'Run the local scripts with bytecode disabled: `full_water_inventory.py` → `full_water_dag.py` → `validate_full_water_dag.py` → `render_full_water_paths.py`; use `export_full_dag_chain.py` for a chosen exact water ID, then `finalize_full_water_coverage.py`. The builder refuses to overwrite existing databases. `test_full_water_dag.py` covers partition/closure equivalence and spectator cancellation. Source hashes and per-database hashes are retained in the JSON audits.','']
    (HERE/'FULL_COVERAGE.md').write_text('\n'.join(lines))
    print(json.dumps({k:v for k,v in result.items() if k not in ('trajectories','validation','formula_validation')},indent=2),flush=True)


if __name__=='__main__':
    main()