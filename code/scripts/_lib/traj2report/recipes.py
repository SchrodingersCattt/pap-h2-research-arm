"""Chemical NET recipe candidates, never merge proofs.

Recipe trees unfold sharing; exact complete NET DAG equality or an explicit
terminal-twin automorphism is required for merging. Raw history is provenance.
"""
import hashlib
import json
from collections import Counter, defaultdict

from .core import graph_signature, read_db, require


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


class RecipePool:
    """Hash-cons immutable expressions, checking bucket contents byte for byte.

    Local child tokens give exact inductive equality within a pool. Stable
    digests use child digests instead of those tokens and are only cross-run
    necessary-condition keys. Multiplicity is retained by lists, never sets.
    """

    def __init__(self, hash_function=None):
        self.hash_function = hash_function or (lambda b: hashlib.sha256(b).digest())
        self.buckets = defaultdict(list)
        self.encodings = []
        self.stable = ['']

    def intern(self, value, stable_value=None):
        encoded = packed(value).encode()
        bucket = self.buckets[self.hash_function(encoded)]
        for old, token in bucket:
            if old == encoded:
                return token
        token = len(self.encodings) + 1
        bucket.append((encoded, token))
        self.encodings.append(encoded)
        self.stable.append(hashlib.sha256(packed(value if stable_value is None else stable_value).encode()).hexdigest())
        return token


def candidate_index(run, cases, directory):
    """One chemical boundary DP/run; no strict-bank or source-consumer keys."""
    from .terminal import target_source_pattern, bank_path, state_component
    from .cli import typing
    with read_db(bank_path(directory, run)) as bank:
        metadata = dict(bank.execute('select * from metadata'))
        symbols = typing(json.loads(metadata['record']), ['H', 'C', 'N', 'O', 'Cl', 'K'])
        with read_db(metadata['source_database']) as db:
            # Intern SMILES strings, not one duplicate Python string per occurrence.
            species = {}
            graphs = {}
            for cid, graph, formula in db.execute('select id,graph,formula from components'):
                if graph not in species:
                    species[graph] = (formula, graph_signature(graph)[1])
                graphs[cid] = species[graph]
            sources = {r[0]: r[1:] for r in db.execute('select * from sources')}
            target_rows = {c['component']: db.execute('select * from components where id=?', (c['component'],)).fetchone()
                           for c in cases}
        roots = {cid: (role, formula, graph_signature(smiles)[1])
             for cid, role, formula, smiles in bank.execute('select * from roots')}
        pool, tokens = RecipePool(), {0: 0}
        root_tokens = {cid: pool.intern(('initial', label)) for cid, label in roots.items()}
        terminal_blocks = {c['block'] for c in cases}
        terminal_keys = {0: ''}
        for bid, before, after, preps in bank.execute(
            'select id,before_ids,after_ids,preparations from blocks order by id'):
            before, after, preps = map(json.loads, (before, after, preps))
            require([c for c, _ in preps] == before, 'recipe preparation boundary mismatch')
            incoming = sorted((graphs[c], tokens[p] if p else root_tokens[c]) for c, p in preps)
            stable_incoming = sorted((graphs[c], pool.stable[tokens[p] if p else root_tokens[c]]) for c, p in preps)
            outgoing = sorted(graphs[c] for c in after)
            tokens[bid] = pool.intern((incoming, outgoing), (stable_incoming, outgoing))
            if bid in terminal_blocks:
                terminal_keys[bid] = pool.stable[tokens[bid]]
        for case in cases:
            row = target_rows[case['component']]
            require(row is not None and row[5] == case['birth'], 'candidate target provenance')
            case['target_source_pattern'] = target_source_pattern(row, sources, symbols)
            case['canonical_product'] = graphs[case['component']]
            case['chemical_recipe_bucket'] = (terminal_keys[case['block']] if case['block']
                                              else pool.stable[root_tokens[state_component(case)]])
        stats = dict(run=run, net_blocks=len(tokens) - 1, exact_interned_recipes=len(pool.encodings),
                     reused_recipe_nodes=len(tokens) - 1 + len(roots) - len(pool.encodings),
                     hash_only_route_merges=0)
    return cases, {}, stats


def refine_candidates(cases, directory, workers=1):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    from tqdm import tqdm
    by_run = defaultdict(list)
    for case in cases:
        by_run[case['run']].append(case)
    stats, enriched = [], []
    if workers == 1:
        results = (candidate_index(run, members, directory) for run, members in sorted(by_run.items()))
        for members, colors, result in tqdm(results, total=len(by_run), desc='shared recipe DP', unit='run'):
            enriched.extend(members)
            stats.append(result)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
            jobs = [pool.submit(candidate_index, run, members, directory) for run, members in sorted(by_run.items())]
            for job in tqdm(as_completed(jobs), total=len(jobs), desc='shared recipe DP', unit='run'):
                members, colors, result = job.result()
                enriched.extend(members)
                stats.append(result)
    for case in enriched:
        case['candidate_key'] = (case['chemical_recipe_bucket'], packed(case['canonical_product']),
                                 packed(case['target_source_pattern']))
    return enriched, dict(runs=sorted(stats, key=lambda r: r['run']), local_graphs_exactly_checked=0,
                          definition='Chemical NET recipe + canonical target + target source partition only; '
                          'no raw signatures/source-consumer decoration. Trees are candidates, not proofs.')