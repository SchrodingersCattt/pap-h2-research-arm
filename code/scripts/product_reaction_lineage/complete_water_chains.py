"""Exact balanced backward ancestry, confined to this temporary directory.

All net-water ledger entries in frames 1..200 are traced, not a top-N sample.
Every atom of every upstream reactant is recursively traced to frame zero.
The full 10001-frame ledgers are inventoried, but late ancestry is not claimed.
"""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

from verify_existing import formula, side

from lineage_paths import ANALYSIS_DIR

HERE = ANALYSIS_DIR
WINDOW = 200
MATERIALS = ('DAP-2', 'PAP-2', 'PAP-H2')
SEEDS = (26083101, 26083102, 26083103)


def elements(graph):
    return Counter(re.findall(r'\[([A-Z][a-z]?)', graph))


def equation(before, after, components):
    a = Counter(components[k]['formula'] for k in before)
    b = Counter(components[k]['formula'] for k in after)
    common = a & b
    a -= common
    b -= common
    return side(a) + ' -> ' + side(b) if a or b else None


def closure(atoms, left, right, components):
    atoms = set(atoms)
    todo = list(atoms)
    while todo:
        atom = todo.pop()
        for owner in (left, right):
            for other in components[owner[atom]]['atoms']:
                if other not in atoms:
                    atoms.add(other)
                    todo.append(other)
    return atoms


def trace(target, stop, owners, components):
    needed = set(target)
    reverse = []
    for f in range(stop, 0, -1):
        left, right = owners[f - 1], owners[f]
        # Separate independent affected-component transitions within the frame.
        changed = {a for a in needed if left[a] != right[a]}
        while changed:
            affected = closure({min(changed)}, left, right, components)
            before = sorted({left[a] for a in affected})
            after = sorted({right[a] for a in affected})
            a_ids = {a for k in before for a in components[k]['atoms']}
            b_ids = {a for k in after for a in components[k]['atoms']}
            assert a_ids == b_ids == affected
            a_el = sum((elements(components[k]['graph']) for k in before), Counter())
            b_el = sum((elements(components[k]['graph']) for k in after), Counter())
            assert a_el == b_el
            reverse.append(dict(frame=f, time_ps=f * 0.01, before=before,
                                after=after, equation=equation(before, after, components)))
            needed.update(affected)
            changed.difference_update(affected)
    events = sorted(reverse, key=lambda e: (e['frame'], e['before']))
    initial = sorted({owners[0][a] for a in needed})
    # Replay exact component identities from initial reactants: no external
    # intermediary may appear without its own observed initial ancestry.
    inventory = set(initial)
    for e in events:
        assert set(e['before']) <= inventory, ('missing precursor', e)
        inventory.difference_update(e['before'])
        inventory.update(e['after'])
    target_id = owners[stop][target[0]]
    assert target_id in inventory
    assert components[target_id]['atoms'] == list(target)
    assert components[target_id]['formula'] == 'H2O'
    return initial, events


def run(material, seed):
    ledger = HERE / f'water_events_{material}_{seed}.csv'
    direct = Counter()
    early = []
    total = 0
    digest = hashlib.sha256(ledger.read_bytes()).hexdigest()
    with ledger.open() as handle:
        for row in csv.DictReader(handle):
            total += 1
            direct[(row['X_O_precursor'], row['equation'])] += 1
            if int(row['frame']) <= WINDOW:
                early.append(row)
    path = HERE / 'timeline' / material / str(seed) / 'dump_nvt_freq-100.lammpstrj.molecules.csv'
    components, identities, owners, water_seen = {}, {}, [], set()
    water_prior = {}
    prefix_hash = hashlib.sha256()
    with path.open() as handle:
        for ts, rows in groupby(csv.DictReader(handle), lambda r: int(r['Timestep'])):
            f = ts // 100
            if f > WINDOW:
                break
            assert ts == len(owners) * 100
            owner = {}
            water_now = set()
            for r in rows:
                atoms = tuple(sorted(map(int, r['AtomIDs'].split(';'))))
                bonds = tuple(sorted(r['BondIDs'].split(';'))) if r['BondIDs'] else ()
                key = (r['Species'], atoms, bonds)
                prefix_hash.update(json.dumps((ts, key), separators=(',', ':')).encode())
                if key not in identities:
                    cid = str(len(identities))
                    identities[key] = cid
                    components[cid] = dict(graph=r['Species'], atoms=list(atoms),
                                           bonds=list(bonds), formula=formula(r['Species']))
                    assert sum(elements(r['Species']).values()) == len(atoms)
                cid = identities[key]
                for a in atoms:
                    assert a not in owner
                    owner[a] = cid
                if components[cid]['formula'] == 'H2O':
                    water_now.update(atoms)
            if owners:
                assert owner.keys() == owners[0].keys()
            for row in early:
                if int(row['frame']) == f:
                    target = tuple(sorted(map(int, row['water_atoms'].split(';'))))
                    water_prior[(f, target)] = sorted(set(target) & water_seen)
            water_seen.update(water_now)
            owners.append(owner)
    assert len(owners) == WINDOW + 1
    initial_counts = Counter(components[k]['formula'] for k in set(owners[0].values()))
    chains = []
    for row in early:
        f = int(row['frame'])
        target = tuple(sorted(map(int, row['water_atoms'].split(';'))))
        initial, events = trace(target, f, owners, components)
        parents = [owners[0][a] for a in target]
        parent_formulas = [components[k]['formula'] for k in parents]
        assert sum(x == 'ClO4' for x in parent_formulas) == 1
        assert sum('C' in x and 'N' in x for x in parent_formulas) == 2
        prior = water_prior[(f, target)]
        chains.append(dict(id=f'{material}_{seed}_{len(chains)+1:03d}',
                           material=material, seed=seed, frame=f, time_ps=f*.01,
                           target_atoms=list(target), target_initial_components=parents,
                           initial_components=initial,
                           classification='recycling_or_exchange' if prior else 'first_use_AAX',
                           target_atoms_previously_in_water=prior,
                           ledger=row, events=events))
    used = {k for c in chains for k in c['initial_components']}
    used.update(k for c in chains for e in c['events'] for side_ in ('before','after') for k in e[side_])
    audit = dict(material=material, seed=seed, temperature_K=1666,
                 variant='ft_iter7/reacnet-si01-10fs', atom_index_base=0,
                 frame_interval_ps=.01, last_traced_frame=WINDOW,
                 timeline=str(path.relative_to(HERE)), timeline_size=path.stat().st_size,
                 parsed_prefix_sha256=prefix_hash.hexdigest(),
                 ledger_sha256=digest, initial_formula_counts=dict(initial_counts),
                 components={k: components[k] for k in sorted(used, key=int)}, chains=chains)
    dest = HERE / f'complete_chains_{material}_{seed}.json'
    dest.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    stats = dict(material=material, seed=seed, all_ledger_entries=total,
                 all_direct_types=len(direct), early_ledger_entries=len(early),
                 complete_chains=len(chains), first_use_chains=sum(c['classification']=='first_use_AAX' for c in chains),
                 recycling_chains=sum(c['classification']!='first_use_AAX' for c in chains),
                 earliest_frame=min(int(r['frame']) for r in early),
                 audited_transitions=sum(len(c['events']) for c in chains))
    print(json.dumps(stats), flush=True)
    return audit, stats, direct


def main():
    all_audits, stats, catalog = [], [], []
    for material in MATERIALS:
        for seed in SEEDS:
            audit, stat, direct = run(material, seed)
            all_audits.append(audit)
            stats.append(stat)
            catalog.extend(dict(material=material, seed=seed, oxygen_precursor=k[0],
                                equation=k[1], ledger_entries=v) for k,v in sorted(direct.items()))
    with (HERE / 'all_direct_water_types.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(catalog[0]))
        writer.writeheader()
        writer.writerows(catalog)
    families = defaultdict(list)
    for audit in all_audits:
        for chain in audit['chains']:
            if chain['classification'] != 'first_use_AAX':
                continue
            seq = tuple(e['equation'] for e in chain['events'] if e['equation'])
            families[(chain['material'], seq)].append((chain, audit))
    lines = ['# A/X 到水的逐帧反应链', '',
             '1666 K；ft_iter7/reacnet-si01-10fs；DAP-2、PAP-2、PAP-H2，各三条 seed。', '',
             '## 范围与读法', '',
             '对九条完整轨迹的全部直接净产水事件目录作了统计。**完整上游回溯仅覆盖各轨迹前 200 帧（0–2.00 ps）内的全部目录事件，不是全部 100 ps 的所有路径。** 没有按 top N 挑选早期事件。', '',
             '以下仅展示目标水的三个原子此前均未出现在水中的完整链（first-use）；若任一原子此前进入过水，则归入循环/交换类，只在审计文件保存完整链。此分类是原子历史定义，不等于所有伴随反应均无水循环。', '',
             '每一步来自相邻 10 fs 帧，以前后组分成员交替扩展直到原子集合守恒；所有引入的反应物递归追溯到帧 0。保留伴随产物，因此这些是守恒的局部反应网络，不是把同名分子强行串接的单分子机理。', '',
             '式中只写元素组成，不写电荷或自由基标识；ClO4 表示初始 X 位高氯酸根的组成。相同组成不保证相同结构。箭头是采样帧间变化，不是已证明的基元反应或持久性筛选结果。拓扑变化但组成完全相同的步骤只保留在 JSON 审计。', '',
             '同一材料、完整有序组成方程序列完全一致时才合并显示；不宣称这是唯一的机理分类。时间对应所列代表实例，其他实例的时间和原子身份见 JSON。', '',
             '## 实际覆盖', '',
             '| 材料 | seed | 全程净产水目录条目 | 前2 ps完整链 | 三原子首次用水链 | 循环/交换链 |',
             '|---|---:|---:|---:|---:|---:|']
    for s in stats:
        lines.append(f"| {s['material']} | {s['seed']} | {s['all_ledger_entries']} | {s['complete_chains']} | {s['first_use_chains']} | {s['recycling_chains']} |")
    lines += ['', '目录条目按目标水计数，多个水共享一个守恒反应时可能重复计条，不能当作独立反应次数。全程直接类型目录见 `all_direct_water_types.csv`；它不是完整上游路径全集。', '']
    for i, ((material, seq), entries) in enumerate(families.items(), 1):
        chain, audit = entries[0]
        chain['display_family'] = i
        parents = Counter(audit['components'][k]['formula'] for k in chain['initial_components'])
        lines += [f'## 路径 {i} · {material}', '',
                  f"代表：`{chain['id']}`；目标水原子（0-based）：{', '.join(map(str,chain['target_atoms']))}；产水时间 {chain['time_ps']:.2f} ps。", '',
                  f"递归初始反应物：{side(parents)}。同组成序列实例数：{len(entries)}。", '']
        j = 0
        for event in chain['events']:
            if not event['equation']:
                continue
            j += 1
            lines.append(f"{j}. {event['time_ps']:.2f} ps：{event['equation'].replace(' -> ', ' → ')}")
        lines += ['', '实例：' + '、'.join('`'+c['id']+'`' for c,a in entries) + '。', '']
    lines += ['## 验证与边界', '',
              '所有保存的链均检查每帧原子唯一归属、相邻帧原子全集不变、每步原子ID守恒、元素守恒，并从帧0初始组分按原始图/原子/键身份重放全部步骤，确认无需凭空引入中间体且最终包含指定水。', '',
              '本结果没有穷尽全程所有微观上游历史；晚于2 ps的完整链、无净产水的纯交换事件，以及10 fs采样间无法分辨的过程不在完整链覆盖中。未采用500 fs持久性判据，因此短寿命水/组分切换亦可能存在。原始“所有路径”要求尚未完全满足。', '']
    (HERE / 'water_pathways.md').write_text('\n'.join(lines))
    summary = dict(window_frames=WINDOW, window_ps=2., trajectories=stats,
                   displayed_formula_families=len(families),
                   total_ledger_entries=sum(s['all_ledger_entries'] for s in stats),
                   complete_chains=sum(s['complete_chains'] for s in stats),
                   first_use_chains=sum(s['first_use_chains'] for s in stats),
                   recycling_chains=sum(s['recycling_chains'] for s in stats),
                   all_paths_request_fully_met=False)
    (HERE / 'complete_chain_coverage.json').write_text(json.dumps(summary, indent=2)+'\n')
    print('DONE', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()