"""Chinese reading surface, exhaustive weighted indexes and lazy source expansion."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .core import TARGETS, component, digest, immutable_hash, read_db, require
from .hydrogen_flow import validated_hflow
from .terminal import packed


def state_words(state):
    from rdkit import Chem
    graph, sizes = state
    mol = Chem.MolFromSmiles(graph, sanitize=False)
    descriptions = []
    for atom in mol.GetAtoms():
        if atom.GetAtomMapNum() != 1:
            continue
        adjacent = Counter(n.GetSymbol() for n in atom.GetNeighbors())
        words = '、'.join(f'{n}{s}' for s, n in sorted(adjacent.items())) or '无键邻居'
        descriptions.append(f'{atom.GetSymbol()}中心({words})')
    suffix = '；处于' + '/'.join(map(str, sizes)) + '元重原子环' if sizes else ''
    return ' + '.join(sorted(descriptions)) + suffix


def operator_words(operator):
    labels = []
    for action, pair, order, central, ring in operator['changes']:
        text = ('断' if action == 'break' else '成') + pair + '键'
        if ring:
            text += '(涉及该中心的重原子环上键；其他环可保留)'
        if order != 1:
            text += f'[观测键级{order}]'
        labels.append(text)
    text = '、'.join(dict.fromkeys(labels)) or '中心邻域配位/环环境改变'
    flows = []
    for _, _, donors, recipients in operator['hflows']:
        flow = (' + '.join(state_words((g, ())) for g in donors) + ' → ' +
                (' + '.join(state_words((g, ())) for g in recipients) or '消费者未观测'))
        if flow not in flows:
            flows.append(flow)
    if flows:
        text += '〔同H供/受位点局部环境：' + '；'.join(flows) + '〕'
    return text


def pattern_words(key):
    pieces = [state_words(key['states'][0])]
    for i, (op, state) in enumerate(zip(key['operators'], key['states'][1:])):
        actual_before = key.get('before_states', key['states'][:-1])[i]
        prefix = ('〔制备分支后：' + state_words(actual_before) + '〕' if actual_before != key['states'][i] else '')
        pieces.append(prefix + operator_words(op) + ' → ' + state_words(state))
    return '；'.join(pieces)


def features(case):
    result = set()
    oxygen, opening, cl_loss, h_gain = [], [], [], []
    for i, op in enumerate(case['key']['operators']):
        for action, pair, _, central, ring in op['changes']:
            if action == 'break':
                if pair in ('C-N', 'C-C', 'Cl-O', 'C-O', 'N-O'):
                    result.add('断' + pair)
                if ring:
                    result.add('开环' + pair)
                    if pair in ('C-N', 'C-C'):
                        opening.append(i)
                if pair == 'Cl-O' and central:
                    cl_loss.append(i)
            if action == 'form' and pair == 'C-O' and central:
                oxygen.append(i)
            if action == 'form' and central and pair == ('H-O' if case['formula'] == 'H2O' else 'Cl-H'):
                h_gain.append(i)
        for action, pair, donors, _ in op['hflows']:
            if action != 'form' or pair not in ('H-O', 'Cl-H'):
                continue
            from rdkit import Chem
            for graph in donors:
                mol = Chem.MolFromSmiles(graph, sanitize=False)
                for atom in mol.GetAtoms():
                    if atom.GetAtomMapNum():
                        result.add(atom.GetSymbol() + '-H供氢')
    if oxygen and opening:
        result.add('加氧先于开环' if min(oxygen) < min(opening) else
                   '开环先于加氧' if min(opening) < min(oxygen) else '同事件加氧开环')
    elif oxygen:
        result.add('有加氧；保留主线无开环')
    elif opening:
        result.add('有开环；保留主线无加氧')
    if case['formula'] in ('H2O', 'HCl') and cl_loss and h_gain:
        loss = min(cl_loss) if case['formula'] == 'H2O' else max(cl_loss)
        result.add('先脱氯氧键后得H' if loss < min(h_gain) else
                   '先得H后脱氯氧键' if min(h_gain) < loss else '同事件脱氯氧键得H')
    return result


def nn_environment(key):
    from rdkit import Chem
    if key['nn_milestone'] is None:
        return None
    mol = Chem.MolFromSmiles(key['nn_milestone'][0], sanitize=False)
    states = []
    for atom in mol.GetAtoms():
        if atom.GetAtomMapNum():
            counts = Counter(n.GetSymbol() for n in atom.GetNeighbors() if not n.GetAtomMapNum())
            states.append('N(' + ','.join(f'{e}{n}' for e, n in sorted(counts.items())) + ')')
    return '—'.join(sorted(states))


def aggregate(results):
    groups, cells = {}, defaultdict(list)
    for run in results:
        for case in run['cases']:
            case = dict(case, run=run['run'], material=run['material'])
            cells[run['material'], case['formula']].append(case)
            mid = case['mainline']
            group = groups.setdefault(mid, dict(mainline=mid, key=case['key'], cases=[]))
            require(packed(group['key']) == packed(case['key']), 'mainline digest collision')
            group['cases'].append(case)
    return groups, cells


def summary_rows(groups, cells):
    rows = []
    for material in ('DAP-2', 'PAP-2', 'PAP-H2'):
        for formula in TARGETS:
            cases = cells[material, formula]
            counter = Counter(feature for c in cases for feature in features(c))
            rows.append(dict(material=material, product=formula, final_molecules=len(cases),
                mainlines=len({c['mainline'] for c in cases}),
                full_preparation_variants=len({(c['mainline'], c['preparation_route']) for c in cases}),
                raw_preparation_classes=len({c['preparation_route'] for c in cases}),
                source_trace_verified=sum(c['source_trace_verified'] for c in cases),
                hflow_available=sum(c['hflow_available'] for c in cases),
                recipient_known=sum(c['recipient_known'] for c in cases),
                unique_H_site=sum(c['unique_H_site'] for c in cases),
                local_issue_counts={k: sum(c[k] for c in cases) for k in
                                    ('local_censored', 'local_unknown', 'local_multicenter')},
                local_issue_cases=dict(Counter(kind for c in cases for kind in {x[0] for x in c['local_issues']})),
                post_generation_cases=sum(c['post_generation_events'] > 0 for c in cases),
                post_generation_reformation_cases=sum(c['post_generation_nonproduct_states'] > 0 for c in cases),
                feature_counts=dict(sorted(counter.items())),
                productive_nn_environments=dict(Counter(nn_environment(c['key']) for c in cases)) if formula == 'N2' else {},
                source_partitions=dict(Counter(packed(c['source_partition']) for c in cases))))
    return rows


def write_reports(root, results, validate=False):
    from .cli import atomic_json
    require(validate,
            'local-motif reports are retired; do not overwrite the delivery with local-motif indexes; '
            'whole-molecule reaction reporting must be used instead')
    groups, cells = aggregate(results)
    rows = summary_rows(groups, cells)
    result = dict(state='complete', passed=True, final_molecules=sum(r['final_molecules'] for r in rows),
                  mainlines=len(groups), full_preparation_variants=sum(r['full_preparation_variants'] for r in rows),
                  raw_preparation_classes=sum(r['raw_preparation_classes'] for r in rows), counts=rows,
                  source_trace_verified=sum(r['source_trace_verified'] for r in rows),
                  hflow_available=sum(r['hflow_available'] for r in rows),
                  recipient_known=sum(r['recipient_known'] for r in rows),
                  unique_H_site=sum(r['unique_H_site'] for r in rows),
                  local_issue_cases=dict(Counter(kind for g in groups.values() for c in g['cases']
                                                for kind in {x[0] for x in c['local_issues']})),
                  local_issue_counts={k: sum(r['local_issue_counts'][k] for r in rows) for k in
                                      ('local_censored', 'local_unknown', 'local_multicenter')},
                  physical_events_deleted=0)
    if validate:
        previous = json.loads((root / 'chemical/summary.json').read_text())
        for k, value in result.items():
            require(previous[k] == value, 'independent summary/count mismatch: ' + k)
        require(sum(len(g['cases']) for g in groups.values()) == result['final_molecules'], 'member partition')
        for path, expected in previous['report_files_sha256'].items():
            require(digest(root / path) == expected, 'report/index changed after build: ' + path)
        # Verify every persisted member identity and assigned variant, not counts alone.
        expected = {(c['run'], str(c['component']), mid, c['preparation_route'])
                    for mid, g in groups.items() for c in g['cases']}
        with open(root / 'chemical/members.csv') as stream:
            actual_rows = list(csv.DictReader(stream))
        actual = {(r['run'], r['component'], r['mainline'], r['preparation_route']) for r in actual_rows}
        require(actual == expected and len(actual_rows) == len(expected), 'member index mismatch')
        result['all_case_mappings_recomputed'] = True
        result['all_report_files_verified'] = True
        return result
    files = []
    path = root / 'chemical/initial-parents.json'
    atomic_json(path, {r['run']: r.get('initial_parent_identities', []) for r in results})
    files.append(path)
    path = root / 'chemical/members.csv'
    with path.open('w') as stream:
        fields = ['run', 'component', 'material', 'formula', 'mainline', 'preparation_route',
                  'source_trace_verified', 'hflow_available', 'recipient_known', 'unique_H_site',
                  'local_censored', 'local_unknown', 'local_multicenter', 'local_issues',
                  'source_partition', 'post_generation_events', 'post_generation_nonproduct_states']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for mid, group in sorted(groups.items()):
            for c in group['cases']:
                row = {k: c[k] for k in fields}
                row['source_partition'] = packed(row['source_partition'])
                row['local_issues'] = packed(row['local_issues'])
                writer.writerow(row)
    files.append(path)
    path = root / 'chemical/mainlines.jsonl'
    with path.open('w') as stream:
        for mid, group in sorted(groups.items()):
            stream.write(packed(dict(mainline=mid, key=group['key'], description=pattern_words(group['key']),
                final_molecules=len(group['cases']), full_preparation_variants=len({c['preparation_route'] for c in group['cases']}),
                local_issue_cases=dict(Counter(kind for c in group['cases'] for kind in {x[0] for x in c['local_issues']})),
                members=[{k: c[k] for k in ('run', 'component', 'preparation_route', 'source_trace_verified',
                    'hflow_available', 'recipient_known', 'unique_H_site', 'local_issues')}
                         for c in group['cases']])) + '\n')
    files.append(path)
    for row in rows:
        material, formula = row['material'], row['product']
        for view in ('formula', 'smiles'):
            path = root / 'chemical' / view / f'{material}_{formula}.md'
            path.parent.mkdir(exist_ok=True)
            label = '主线文字索引' if view == 'formula' else '局部连接图 SMILES 索引'
            lines = [f'# {material} · {formula} · {label}', '',
                '[当前报告](../../README.md) · [全部成员/完整制备变体](../members.csv)', '',
                '以下是全部主线，不是代表例。局部图不能冒充完整分子 SMILES。每个成员的真实整分子序列、',
                '所有并行供体/受体制备、同原子 H 证据均可用 `chemical-export` 按 run/component 完整展开；',
                '旧 `preparation_route` ID 也可供 `route-export` 查看历史完整制备图。旧 H 状态不是当前 H 流结论。', '']
            for mid, group in sorted(groups.items()):
                if (group['key']['material'], group['key']['product']) != (material, formula):
                    continue
                lines += [f'## {mid}', '', pattern_words(group['key']), '',
                          f'最终分子 **{len(group["cases"])}**；完整制备变体 **{len({c["preparation_route"] for c in group["cases"]})}**。', '']
                if view == 'smiles':
                    lines += ['C/N 中心二键、O/Cl 中心一键邻域（`:1` 标记骨架；不是完整分子，环信息来自完整重原子键图；H 桥仍保留在局部图）：', '',
                              '；'.join('`' + b[0] + '` → `' + a[0] + '`' for b, a in
                                       zip(group['key']['before_states'], group['key']['states'][1:])), '']
                lines += ['| run | 最终 component | 完整制备变体 | 局部 H 问题（不等于来源未知） |', '|---|---:|---|---|']
                lines += [f'| {c["run"]} | {c["component"]} | {c["preparation_route"]} | {packed(c["local_issues"])} |'
                          for c in group['cases']]
                lines += ['']
            path.write_text('\n'.join(lines) + '\n')
            files.append(path)
    path = root / 'README.md'
    path.write_text(render_front_page(root, rows, result))
    files.append(path)
    result['report_files_sha256'] = {str(p.relative_to(root)): digest(p) for p in files}
    return result


def render_front_page(root, rows, result):
    """Present existing counts; never infer first-formation donors from final atoms."""
    materials = ('DAP-2', 'PAP-2', 'PAP-H2')
    by_cell = {(r['material'], r['product']): r for r in rows}
    labels = dict(H2O='H₂O', CO2='CO₂', N2='N₂', HCl='HCl')
    n = result['final_molecules']
    lines = ['# A 与高氯酸根如何生成水、二氧化碳、氮气和氯化氢', '',
        'A 是初始有机组分，X 是初始 ClO₄ 组分。以下沿最终产物的骨架追踪：含氧片段接收 H 成水，',
        '含碳骨架断键并加氧生成 CO₂，两个 N 连接后释放 N₂，含氯片段失氧并接收 H 生成 HCl。',
        '范围：1666 K，三材料各三条轨迹；只计 100 ps 末帧存活分子，瞬态产物仅作上游证据。', '',
        '| 材料 | H₂O | CO₂ | N₂ | HCl |', '|---|---:|---:|---:|---:|']
    for material in materials:
        lines.append('| ' + material + ' | ' + ' | '.join(
            str(by_cell[material, f]['final_molecules']) for f in TARGETS) + ' |')
    lines += ['', f'共 {n:,} 个末帧分子；表中是存量，不是生成事件数。DAP-2 的 N₂ 为零不等于轨迹中从未瞬态生成。', '',
        '**该骨架首次生成过程：**以末帧产物的 O（水）、C（CO₂）、两个 N（N₂）或 Cl（HCl）为锚点，',
        '主线截止于**首次包含该最终骨架锚点的独立目标分子**。首次成水的 H、首次 CO₂ 的 O 可以不同于末帧原子。',
        '后续全部 H/O 交换、破坏和再生成，以及最终 H/O 的实际来源分支仍保留，均可完整导出。', '',
        '## 生成过程中，哪些变化在先？', '',
        '下表按末帧成员加权，分母是该材料该产物的全部末帧分子；不是互异机理数。比较的是保留主线中的算符顺序，',
        '并非完整历史中每种变化的首次物理发生。水比较首次保留的 O–H 成键与该 O 的首次保留 Cl–O 断裂；',
        'HCl 比较该 Cl 的最后一次保留 Cl–O 断裂与首次保留 Cl–H 成键；CO₂ 比较首次保留环断裂与 C–O 成键。', '',
        '| 产物／比较的顺序 | 材料 | 此顺序／全部成员 | 反向 | 同事件 | 缺少比较项 |',
        '|---|---|---:|---:|---:|---:|']
    orders = (
        ('H2O', '先得 H，后脱离 Cl', '先得H后脱氯氧键', '先脱氯氧键后得H', '同事件脱氯氧键得H'),
        ('CO2', '先断重原子环键，后加氧', '开环先于加氧', '加氧先于开环', '同事件加氧开环'),
        ('HCl', '先失 O，后得 H', '先脱氯氧键后得H', '先得H后脱氯氧键', '同事件脱氯氧键得H'))
    for formula, words, forward, reverse, simultaneous in orders:
        for material in materials:
            r = by_cell[material, formula]
            a, b, c = (r['feature_counts'].get(k, 0) for k in (forward, reverse, simultaneous))
            lines.append(f'| {labels[formula]}：{words} | {material} | {a}/{r["final_molecules"]} | {b} | {c} | '
                         f'{r["final_molecules"]-a-b-c} |')
    missing = by_cell['PAP-H2', 'CO2']
    lines += ['', f'PAP-H2 CO₂ 的缺项为 {missing["feature_counts"].get("有加氧；保留主线无开环", 0)}/{missing["final_molecules"]}：'
        '有加氧、但保留主线无上述环断裂；不归入“先加氧后开环”。',
        '这里的环断裂专指 C–N/C–C 键属于断裂前包含锚点的重原子 SymmSSSR 环；环由完整非 H 键图求得，',
        '不是仅 C/N 子图或局部邻域，也不把 C–N–H 桥算作重原子环。其他环可保留，不表示整分子无环，亦不保证断的是初始 A 环。', '',
        '**N₂：**两个 N 在脱去原有配位的过程中连接并释放。主线保留的是通向首次独立 N₂ 的有效连接（productive connection）：',
        '首次释放前最后一次 N–N 成键，且此后至该次释放不再断开；不是第一次失败相遇，也不是驻留时间或不可逆性判据。']
    n2_path = root / 'chemical/n2-productive-validation.json'
    if n2_path.exists():
        n2 = json.loads(n2_path.read_text())
        if n2.get('passed'):
            lines.append(f'[全部 {n2["productive_intervals_verified"]} 个 N₂ 的独立核验](chemical/n2-productive-validation.json)中，'
                         f'{n2["first_encounters_failed"]}/{n2["productive_intervals_verified"]} 个曾有失败相遇；失败区间仍完整保留。')
            example = next((c for c in n2['cases'] if c['run'] == 'PAP-H2_26083103' and c['final_component'] == 593570), None)
            if example:
                lines.append(f'例如 PAP-H2：{example["first_encounter_ps"]:.2f} ps 首次相遇失败，'
                             f'{example["productive_connection_ps"]:.2f} ps 有效连接，{example["release_ps"]:.2f} ps 首次释放独立 N₂。')
    lines += ['', '## 末帧原子来源：不能替代首次供体判定', '',
        '末帧水的 O 来自 X、H 来自 A；CO₂ 的 C 来自 A、O 来自 X；N₂ 的 N 来自 A；HCl 的 Cl 来自 X、H 来自 A。',
        '下表每格为“来自同一初始组分／来自不同初始组分”的分子数，二者之和是首表对应存量；不是顺序表中的 H/O 供体配对。', '',
        '| 材料 | 水的两个最终 H：同一 A／不同 A | CO₂ 的两个最终 O：同一 X／不同 X | N₂：同一 A／不同 A |',
        '|---|---:|---:|---:|']
    for material in materials:
        partitions = []
        for formula, role in (('H2O', 'A'), ('CO2', 'X'), ('N2', 'A')):
            r = by_cell[material, formula]
            same = sum(count for encoded, count in r['source_partitions'].items()
                       if sum(source == role for source, _ in json.loads(encoded)) == 1)
            partitions.append(f'{same}／{r["final_molecules"]-same}')
        lines.append('| ' + material + ' | ' + ' | '.join(partitions) + ' |')
    lines += ['', '**同／不同 A 的末帧 H 分布不能证明首次成水的供氢机制偏好；不同 X 的末帧 O 也不能证明首次 CO₂ 由不同 X 供氧。**',
        f'{sum(r["post_generation_cases"] for r in rows):,}/{n:,} 个成员在该骨架首次生成后仍有骨架关联事件；'
        '首次生成过程与末帧来源必须分开阅读，全部交换及来源制备分支不因主线截止而丢失。', '',
        '## 已完成什么，什么仍未解决', '',
        f'全部 {n:,} 个成员已有来源与主线的独立重算证明；本次仅刷新展示，不重跑 ReacNet、H census 或分类。',
        f'来源核验 `source_trace_verified`：{result["source_trace_verified"]:,}/{n:,}；'
        f'H 证据可用 `hflow_available`：{result["hflow_available"]:,}/{n:,}。',
        f'受体已知 `recipient_known`：{result["recipient_known"]:,}/{n:,}；'
        f'供／受 H 位点唯一 `unique_H_site`：{result["unique_H_site"]:,}/{n:,}。',
        f'局部多中心涉及直接有键态转移 {result["local_issue_cases"].get("MULTICENTER_DIRECT", 0)} 个成员、'
        f'孤立 H 接力 {result["local_issue_cases"].get("MULTICENTER", 0)} 个成员（两类重叠，不能相加）；',
        f'成员内去重后共 {result["local_issue_counts"]["local_multicenter"]} 条多中心问题记录，'
        f'局部未知 {result["local_issue_counts"]["local_unknown"]} 条、局部截尾 {result["local_issue_counts"]["local_censored"]} 条。',
        'COUPLED 表示同 H 的供体／受体已知而伴随其他键变化，不等于可认定为独立基元步骤；多中心也不能简写成唯一位点转移。',
        '不设 H 寿命过滤。旧全量 H 银行的 4,364,775 条记录及其中 710 条 CENSORED 仍保留；外部截尾不等于本队列局部截尾。', '']
    export_path = root / 'chemical/export-validation.json'
    exports = json.loads(export_path.read_text()) if export_path.exists() else {}
    if exports.get('passed'):
        accepted = exports['runs']
        lines += [f'完整人读导出语义验收仅覆盖 **{len(accepted)} 个成员**：'
            f'{sum(r["events_independently_verified"] for r in accepted):,} 个事件、'
            f'{sum(r["closed_compound_nets_verified"] for r in accepted):,} 个已闭合 NET、',
            f'以及 **{sum(r["unclosed_expression_stages"] for r in accepted):,} 个未闭合表达阶段**。'
            '已显示 NET 经依赖凸闭包与原子守恒检查；未闭合阶段保留同 H 流及全依赖，不删 H、不虚构受体。']
    else:
        lines.append('完整人读导出的独立语义验收尚未完成；来源追溯不能替代净式闭合检查。')
    lines += ['因此，来源可追溯不等于全部跨步 NET 或外部副产物归宿已闭合，更不表示全部路径均已化学求解。',
        '高温硬键图的快速往返、多中心态及未闭合表达仍在；SMILES 只表示缓存连通图，不证明电荷、质子／自由基身份、电子转移、过渡态或势垒。', '',
        '## 全量索引与证据', '',
        f'下列 24 个索引覆盖 {result["mainlines"]:,} 条操作性局部主线、{result["full_preparation_variants"]:,} 个'
        '（主线 ID，原制备图 ID）组合；不是基元机理数，不将索引长度当作化学发现。',
        '分类分辨率不变：C/N 中心二键诱导图，O/Cl 中心一键配位；含 H、观测键级与近邻异构，环另由完整重原子图计算。',
        '只在分类投影中折叠重访；省略事件均有 witness，未删除物理反应。真实 before/after、首次独立释放、配体制备和远端异构仍可追溯。', '',
        '| 材料 | H₂O | CO₂ | N₂ | HCl |', '|---|---|---|---|---|']
    for material in materials:
        links = [f'[文字](chemical/formula/{material}_{f}.md) / [局部 SMILES](chemical/smiles/{material}_{f}.md)' for f in TARGETS]
        lines.append('| ' + material + ' | ' + ' | '.join(links) + ' |')
    lines += ['', '`run` 是轨迹，`component` 是末帧分子，`mainline` 是局部主线，`preparation_route` 是原完整制备图；C/E 分别为组分／事件编号。',
        '索引的 formula/ 是文字而非分子式方程，局部 SMILES 不是完整分子。完整导出分别标出首次骨架产物 C/E 与最终 C/出生 E。',
        '`scripts/traj2report.py chemical-export` 按 `--output-root data/traj2report --run <run> --component <component>`',
        '配合 `--format formula|smiles --output <文件>` 展开全部前驱、共享制备、实际整分子及所有最终 H/O 来源分支；不选代表例、不截断步骤。',
        '[初始 A/X 的实际分子式与完整 SMILES](chemical/initial-parents.json) · [全部主线](chemical/mainlines.jsonl) · [全部成员与变体](chemical/members.csv)',
        '[汇总](chemical/summary.json) · [全量重算证明及展示刷新记录](chemical/validation.json) · [H 全量证明](chemical/hydrogen_flow.validation.json)',
        '[两份完整导出验收](chemical/export-validation.json) · [测试与字节保护、各自验证范围](chemical/qa.json)',
        '九组末帧已与 species 末行对账；源 DB/WAL、原 H 银行、旧缓存及用户 export.audit 哈希保留。此前核心验收与本次展示检查分开记录，非全仓测试通过声明。']
    require(len(lines) <= 120, 'compact report exceeded 120 lines')
    return '\n'.join(lines) + '\n'


def render_validated_banks(root):
    """Refresh wording/indexes only; bind to the completed independent raw replay."""
    from .cli import atomic_json
    root = Path(root)
    summary = json.loads((root / 'chemical/summary.json').read_text())
    validation = json.loads((root / 'chemical/validation.json').read_text())
    require(validation.get('passed') and validation.get('all_case_mappings_recomputed'), 'full source replay required')
    results = []
    fields = ('component', 'formula', 'mainline', 'preparation_route', 'key', 'source_partition',
              'source_trace_verified', 'hflow_available', 'recipient_known', 'unique_H_site',
              'local_censored', 'local_unknown', 'local_multicenter', 'local_issues',
              'post_generation_events', 'post_generation_nonproduct_states')
    for run in summary['runs']:
        require(digest(run['output']) == run['output_sha256'], 'changed classified bank')
        approved = next(r for r in validation['runs'] if r['run'] == run['run'])
        require(approved['output_sha256'] == run['output_sha256'], 'bank was not independently replayed')
        with read_db(run['output']) as db:
            cases = []
            for evidence, in db.execute('select evidence from cases order by component'):
                case = json.loads(evidence)
                cases.append({k: case[k] for k in fields})
        results.append(dict(run, cases=cases))
    refreshed = write_reports(root, results)
    for k in ('final_molecules', 'mainlines', 'full_preparation_variants', 'counts'):
        require(refreshed[k] == summary[k] == validation[k], 'render-only operation changed classification')
    summary.update(refreshed)
    summary['render_code_sha256'] = digest(__file__)
    atomic_json(root / 'chemical/summary.json', summary)
    write_reports(root, results, validate=True)
    validation['report_refresh'] = dict(classification_unchanged=True, validated_bank_hashes_match=True,
                                      all_report_files_verified=True, render_code_sha256=digest(__file__))
    atomic_json(root / 'chemical/validation.json', validation)
    return {k: refreshed[k] for k in ('final_molecules', 'mainlines', 'full_preparation_variants')}


def closed_pair_net(events, components, evidence):
    """A conservative NET *renderer*, never a history/classification filter.

    Only directly dependency-convex p/q pairs with no free H at the boundary
    are rendered as compound equations. Intervening preparations are NOT
    dropped: those cases retain their full raw DAG and an explicit stage gap.
    """
    from .terminal import net_block
    p, q = evidence['provider'], evidence.get('consumer')
    if q is None:
        return None, 'consumer_end_censored'
    pending, ancestors = [q], set()
    while pending:
        eid = pending.pop()
        if eid < p or eid in ancestors:
            continue
        require(eid in events, 'missing handoff preparation event')
        ancestors.add(eid)
        if eid != p:
            pending.extend(json.loads(events[eid][4]))
    reached = {p}
    for eid in sorted(ancestors):
        if eid != p and any(parent in reached for parent in json.loads(events[eid][4])):
            reached.add(eid)
    require(q in reached, 'wrong SAME-H consumer ancestry')
    if reached != {p, q}:
        return None, 'intervening_cofactor_preparation_requires_full_cluster_net'
    block = net_block(sorted(reached), events, None, components)
    if any(components[c][4] == 'H' for c in block['before'] + block['after']):
        return None, 'other_boundary_H_requires_additional_consumer_closure'
    block['external_preparation_events'] = sorted({parent for eid in reached
        for parent in json.loads(events[eid][4])} - reached)
    return block, None


def export_case(root, run, cid):
    bank = root / 'runtime/chemical' / (run + '.generation.sqlite')
    validation = json.loads((root / 'chemical/validation.json').read_text())
    require(validation.get('passed'), 'requires independent chemical validation')
    approved = next(r for r in validation['runs'] if r['run'] == run)
    require(immutable_hash(bank) == approved['output_sha256'], 'generation bank differs from validated output')
    require(all(digest(p) == h for p, h in approved['source_files'].items()), 'validated source bytes changed')
    with read_db(bank) as centers:
        centers.execute('BEGIN')
        metadata = dict(centers.execute('select * from metadata'))
        row = centers.execute('select evidence from cases where component=?', (cid,)).fetchone()
        require(row is not None, 'not a mapped final case')
        case = json.loads(row[0])
    binding = validated_hflow(root, run, json.loads(metadata['hflow_binding']))
    require(Path(metadata['hflow']).resolve() == Path(binding['path']), 'unbound H flow path')
    return metadata, case, binding, approved


def chemical_export(args):
    """Lazy FULL raw DAG export; every precursor and all coproducts are retained.

    H flow is shown as evidence, NOT an unbalanced pair-of-events net equation.
    One shared event section per node, with actual full molecular views.
    """
    root = Path(args.output_root).resolve()
    metadata, case, binding, approved = export_case(root, args.run, args.component)
    with read_db(metadata['source']) as source, read_db(metadata['hflow']) as hbank:
        source.execute('BEGIN')
        hbank.execute('BEGIN')
        events = {r[0]: r for r in source.execute('select * from events')}
        components = {r[0]: r for r in source.execute('select * from components')}
        sources = {r[0]: r[1:] for r in source.execute('select * from sources')}
        pending, seen = [case['source_dag_root']], set()
        while pending:
            eid = pending.pop()
            if not eid or eid in seen:
                continue
            require(eid in events, 'missing required preparation branch')
            seen.add(eid)
            pending.extend(json.loads(events[eid][4]))
        # Every output-H consumer is a linked external fate, not silently imported
        # as an independent net. The complete source bank addresses those branches.
        supplied_roots = {c for e in seen for c in json.loads(events[e][2]) if not components[c][5]}
        if not case['source_dag_root']:
            supplied_roots.add(case['component'])
        require({s['initial_component'] for s in case['final_origins']} <= supplied_roots,
                'dropped target source branch')
        target = component(components[args.component])
        require(target['producer'] == case['source_dag_root'], 'wrong final target')
        needed_h = {c for eid in seen for side in (2, 3) for c in json.loads(events[eid][side])
                if components[c][4] == 'H'}
        hrows = {cid: evidence for cid, evidence in hbank.execute('select component,evidence from hydrogen_flow')
             if cid in needed_h}
        require(set(hrows) == needed_h, 'missing required H evidence')
        print(f'{args.run}: exporting {len(seen):,} complete precursor events / {len(hrows):,} H flows', flush=True)
        view_index = 4 if args.format == 'formula' else 1
        def species(cid):
            c = components[cid]
            if c[4] == 'H':
                return f'同原子H接力节点 C{cid}（不是独立化学物种方程）'
            return f'`{c[view_index]}` [C{cid}]'
        output = Path(args.output)
        require(not output.exists(), 'refuse to overwrite export')
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('w', buffering=8 * 1024 * 1024) as stream:
            stream.write(f'# {args.run} · {case["formula"]} · 最终 C{args.component}\n\n')
            stream.write(f'主线 `{case["mainline"]}`；制备变体 `{case["preparation_route"]}`。\n\n')
            stream.write(f'首次骨架产物 C{case["first_generation_component"]} / E{case["first_generation_event"]}；'
                         f'最终产物 C{case["component"]} / 出生 E{case["final_birth"]}。\n\n')
            stream.write('首次产物与最终产物的 H/O 可因交换而不同；最终原子来源与全部生成后事件均保留在完整制备变体中。\n\n')
            if case['formula'] == 'N2':
                stream.write(f'首次 N–N 相遇 E{case["first_nn_event"]}；连续连接至首次释放的 productive connection '
                             f'E{case["productive_nn_event"]}（无驻留阈值/不可逆声明）。\n\n')
            stream.write('局部 H 问题（不等于来源未知）：`' + packed(case['local_issues']) + '`。\n\n')
            stream.write(f'原始只读共享来源：`{metadata["source"]}`；H 证据：`{metadata["hflow"]}`。\n\n')
            stream.write(pattern_words(case['key']) + '\n\n')
            stream.write('以下为此成员实际完整分子，不代表同主线的其他异构变体。所有前驱到初始组分完整展开；共享事件只列一次。\n\n')
            stream.write('## 最终原子来源\n\n')
            for origin in case['final_origins']:
                stream.write(f'- {origin["element"]}@{origin["atom"]} ← {origin["unit"]} / C{origin["initial_component"]}\n')
            stream.write('\n## 初始组分\n\n')
            for cid in sorted(supplied_roots):
                atom = json.loads(components[cid][2])[0]
                stream.write(f'- C{cid} {sources[atom][1:]}：{species(cid)}\n')
            stream.write('\n## 完整制备分支（拓扑序，无深度截断）\n\n')
            hseen, hcounts, net_counts = set(), Counter(), Counter()
            for number, eid in enumerate(sorted(seen), 1):
                _, frame, bids, aids, parents, _ = events[eid]
                before, after, parents = map(json.loads, (bids, aids, parents))
                require(set(parents) == {components[c][5] for c in before if components[c][5]},
                        'dropped required branch')
                require(set(parents) <= seen, 'missing prerequisite in export')
                stream.write(f'### E{eid} · frame {frame}\n\n')
                stream.write('前置：' + (', '.join(f'[E{p}](#e{p}--frame-{events[p][1]})' for p in parents) or '初始组分') + '\n\n')
                hs = [c for c in before + after if components[c][4] == 'H']
                if not hs:
                    stream.write(' + '.join(map(species, before)) + ' → ' + ' + '.join(map(species, after)) + '\n\n')
                else:
                    stream.write('**跨步 H：此原始事件不单列裸 H 化学方程；按同H的真实完整供/受体边界检查下列净式。**\n\n')
                    stream.write('- 完整输入清单：' + '；'.join(map(species, before)) + '\n')
                    stream.write('- 完整输出清单（含所有副产物）：' + '；'.join(map(species, after)) + '\n\n')
                    for h in hs:
                        if h in hseen:
                            stream.write(f'- H 流已见 C{h}；不重复计数。\n')
                            continue
                        hseen.add(h)
                        e = json.loads(hrows[h])
                        hcounts[e['classification']] += 1
                        stream.write(f'- C{h} / H@{e["atom"]}：**{e["classification"]}**；真实供体 {species(e["donor"])}，原 H 键 {e["donor_bonds"]}。\n')
                        if e.get('product'):
                            stream.write(f'  真实受体 B：{"；".join(map(species, e["acceptors"]))}；同 H 到达 {species(e["product"])}，新键 {e["product_bonds"]}；提供/消费事件 E{e["provider"]}/E{e["consumer"]}。\n')
                            if e['consumer'] not in seen:
                                stream.write('  该消费者属于外部副产物命运，保留 source DB 事件引用；不把它和提供事件强行拼成独立净反应。\n')
                        else:
                            stream.write('  末帧未观察到消费者；仅此支为 CENSORED，不发明 B。\n')
                        stream.write('  供体剩余原子真实分配：`' + packed(e['donor_residual_pieces']) + '`。\n')
                        if e.get('consumer') in seen:
                            net, reason = closed_pair_net(events, components, e)
                        else:
                            net, reason = None, ('consumer_end_censored' if not e.get('consumer') else
                                                'external_coproduct_consumer_not_in_generation_ancestry')
                        if net:
                            net_counts['closed_compound_net'] += 1
                            stream.write('  **已闭合整分子净式（含全部副产物）**：' +
                                ' + '.join(map(species, net['before'])) + ' → ' +
                                ' + '.join(map(species, net['after'])) + '。\n')
                            stream.write('  原始事件：`' + packed(net['raw_events']) + '`；完整外部制备：`' +
                                packed(net['external_preparation_events']) + '`（均已在本展开中）。\n')
                        else:
                            net_counts[reason] += 1
                            stream.write('  **此处净式表达未闭合**：`' + reason + '`；同 H 流证据保留，不把 p/q 当独立净反应，原始前驱不删。\n')
                    stream.write('\n')
                if number % 50000 == 0:
                    print(f'{args.run}: exported {number:,}/{len(seen):,} events', flush=True)
            stream.write('## 分类折叠与末期交换证据\n\n')
            stream.write('以下只是分类 disposition，物理事件删除数为 0。\n\n')
            for witness in case['witness']:
                stream.write(f'- E{witness["event"]}：{witness["disposition"]}；C{witness["before"]} → C{witness["after"]}\n')
        require(validated_hflow(root, args.run, binding) == binding, 'H flow changed during export')
        require(all(digest(p) == h for p, h in approved['source_files'].items()), 'source changed during export')
        audit = dict(run=args.run, component=args.component, mainline=case['mainline'], format=args.format,
                 hflow_binding=binding,
                     events=len(seen), roots=len(supplied_roots), all_required_branches=True,
                     hydrogen=dict(hcounts), compound_net_rendering=dict(net_counts), output_sha256=digest(output),
                     exporter_sha256=digest(__file__),
                     net_equations_for_free_H='ONLY proved closed compound boundaries; all other stages explicitly identified')
        output.with_suffix(output.suffix + '.audit.json').write_text(json.dumps(audit, indent=2) + '\n')
        print(f'{args.run}: export COMPLETE; {dict(net_counts)}', flush=True)


def validate_chemical_export(root, output):
    """Independent SQL closure and ALL displayed chemical boundaries, not a sample.

    Deliberately does not call the renderer or closed_pair_net. Text is checked
    even when a corrupt file's checksum has been refreshed in its sidecar.
    """
    import re
    root, output = Path(root), Path(output)
    audit = json.loads(output.with_suffix(output.suffix + '.audit.json').read_text())
    require(digest(output) == audit['output_sha256'], 'export content changed')
    md, case, binding, approved = export_case(root, audit['run'], audit['component'])
    require(audit['hflow_binding'] == binding, 'export H flow binding mismatch')
    with read_db(md['source']) as source, read_db(binding['path']) as hb:
        source.execute('BEGIN')
        hb.execute('BEGIN')
        required = {r[0] for r in source.execute('''WITH RECURSIVE needed(id) AS (
            SELECT ? UNION SELECT CAST(j.value AS INTEGER) FROM needed n
            JOIN events e ON e.id=n.id, json_each(e.parents) j)
            SELECT id FROM needed WHERE id!=0''', (case['source_dag_root'],))}
        components = {r[0]: r for r in source.execute('select * from components')}
        events = {r[0]: r for r in source.execute('select * from events')}
        roots = {c for eid in required for c in json.loads(events[eid][2]) if not components[c][5]}
        if not required:
            roots.add(case['component'])
        needed_h = {c for eid in required for side in (2, 3) for c in json.loads(events[eid][side])
                    if components[c][4] == 'H'}
        hrows = {cid: text for cid, text in hb.execute('select component,evidence from hydrogen_flow') if cid in needed_h}
        require(set(hrows) == needed_h, 'missing H evidence')
        actual, displayed_roots, pending_net = set(), set(), None
        checked_nets, bare_h, in_roots, ordinary = 0, 0, False, 0
        event_id, h, evidence = None, None, None
        boundaries, prerequisites, checked_h = defaultdict(set), set(), defaultdict(set)
        stages, hcounts = Counter(), Counter()
        endpoint_seen = False
        view_index = 4 if audit['format'] == 'formula' else 1

        def ids(text):
            return [int(m.group(2) or m.group(3)) for m in re.finditer(
                r'`([^`]+)` \[C(\d+)\]|同原子H接力节点 C(\d+)（不是独立化学物种方程）', text)]

        def check_species(text):
            for graph, cid in re.findall(r'`([^`]+)` \[C(\d+)\]', text):
                require(int(cid) in components and graph == components[int(cid)][view_index],
                        'displayed formula/SMILES differs from actual component')

        def balance(before, after):
            inventories = [Counter(a for c in side for a in json.loads(components[c][2])) for side in (before, after)]
            require(inventories[0] == inventories[1], 'displayed boundary atom imbalance')

        def bonds(cid, atom):
            return sorted([a, b, order] for a, b, order in component(components[cid])['bonds'] if atom in (a, b))

        def check_h(e):
            atom, donor, p = e['atom'], e['donor'], e['provider']
            require(json.loads(components[h][2]) == [atom] and components[h][5] == p,
                    'wrong same-H occurrence')
            require(donor in json.loads(events[p][2]) and e['donor_bonds'] == bonds(donor, atom),
                    'wrong actual H donor boundary')
            q = e.get('consumer')
            if q is not None:
                product = e['product']
                require(h in json.loads(events[q][2]) and product in json.loads(events[q][3]) and
                        atom in json.loads(components[product][2]) and e['product_bonds'] == bonds(product, atom),
                        'wrong actual H recipient boundary')
                neighbors = {b if a == atom else a for a, b, _ in bonds(product, atom)}
                acceptors = sorted(c for c in json.loads(events[q][2])
                                   if neighbors.intersection(json.loads(components[c][2])))
                require(e['acceptors'] == acceptors, 'wrong actual H acceptor preparation')

        with output.open() as stream:
            for line in stream:
                check_species(line)
                if line.startswith('## '):
                    in_roots = line.startswith('## 初始组分')
                    event_id = None
                if line.startswith('首次骨架产物 '):
                    require(line.strip() == f'首次骨架产物 C{case["first_generation_component"]} / E{case["first_generation_event"]}；'
                            f'最终产物 C{case["component"]} / 出生 E{case["final_birth"]}。', 'wrong first/final endpoint display')
                    endpoint_seen = True
                match = re.match(r'^### E(\d+) · frame (\d+)', line)
                if match:
                    eid, frame = map(int, match.groups())
                    require(eid not in actual and eid in required and events[eid][1] == frame,
                            'wrong/duplicate displayed event')
                    actual.add(eid)
                    event_id = eid
                if line.startswith('前置：'):
                    require(event_id is not None, 'dropped required preparation event heading')
                    parents = [int(x) for x in re.findall(r'\[E(\d+)\]', line)]
                    before = json.loads(events[event_id][2])
                    require(parents == json.loads(events[event_id][4]) and set(parents) ==
                            {components[c][5] for c in before if components[c][5]} and set(parents) <= required,
                            'omitted or wrong displayed preparation dependencies')
                    require(event_id not in prerequisites, 'duplicate prerequisite display')
                    prerequisites.add(event_id)
                match = re.match(r'^- C(\d+) ', line)
                if match and in_roots:
                    cid = int(match.group(1))
                    require(cid not in displayed_roots and ids(line) == [cid], 'wrong initial species display')
                    displayed_roots.add(cid)
                if line.startswith('`') and ' → ' in line:
                    require(event_id is not None, 'ordinary equation lacks event')
                    before, after = map(ids, line.split(' → '))
                    require(before == json.loads(events[event_id][2]) and after == json.loads(events[event_id][3]),
                            'ordinary displayed boundary differs from actual event')
                    require(not boundaries[event_id], 'duplicate event boundary')
                    balance(before, after)
                    boundaries[event_id].update((2, 3))
                    ordinary += 1
                for prefix, side in (('- 完整输入清单：', 2), ('- 完整输出清单（含所有副产物）：', 3)):
                    if line.startswith(prefix):
                        require(event_id is not None and ids(line) == json.loads(events[event_id][side]),
                                'H-event displayed boundary differs from actual event')
                        require(side not in boundaries[event_id], 'duplicate H-event boundary')
                        boundaries[event_id].add(side)
                        balance(json.loads(events[event_id][2]), json.loads(events[event_id][3]))
                match = re.match(r'^- C(\d+) / H@(\d+)：\*\*([^*]+)\*\*；真实供体 ', line)
                if match:
                    h, atom, classification = match.groups()
                    h = int(h)
                    require(h in hrows and h not in checked_h and event_id is not None and
                            h in json.loads(events[event_id][2]) + json.loads(events[event_id][3]), 'wrong/duplicate displayed H')
                    evidence = json.loads(hrows[h])
                    require(int(atom) == evidence['atom'] and classification == evidence['classification'] and
                            ids(line) == [evidence['donor']], 'wrong displayed H donor')
                    require(json.loads(line.split('原 H 键 ')[1].rstrip('。\n')) == evidence['donor_bonds'], 'wrong displayed donor bonds')
                    check_h(evidence)
                    checked_h[h].add('donor')
                    hcounts[classification] += 1
                if line.startswith('  真实受体 B：'):
                    require(evidence is not None, 'recipient without same-H evidence')
                    left, right = line.split('；同 H 到达 ')
                    require(ids(left) == evidence['acceptors'] and ids(right) == [evidence['product']],
                            'wrong displayed H recipient')
                    require([int(x) for x in re.findall(r'E(\d+)', right)] == [evidence['provider'], evidence['consumer']],
                            'wrong displayed H provider/consumer')
                    require(json.loads(right.split('新键 ')[1].split('；提供/消费')[0]) == evidence['product_bonds'],
                            'wrong displayed recipient bonds')
                    checked_h[h].add('recipient')
                if line.startswith('  末帧未观察到消费者'):
                    require(evidence is not None and evidence.get('consumer') is None, 'fake censored H destination')
                    checked_h[h].add('recipient')
                if line.startswith('  供体剩余原子真实分配：'):
                    pieces = json.loads(re.findall(r'`([^`]+)`', line)[0])
                    require(pieces == evidence['donor_residual_pieces'], 'wrong displayed donor residual')
                    checked_h[h].add('residual')
                if '**已闭合整分子净式' in line:
                    before, after = line.split('→')
                    require(pending_net is None and evidence is not None, 'unpaired displayed NET')
                    pending_net = (ids(before), ids(after))
                    require(all(components[c][4] != 'H' for side in pending_net for c in side),
                            'orphan H in claimed closed equation')
                if line.startswith('  原始事件：'):
                    raw, external = (json.loads(x) for x in re.findall(r'`([^`]+)`', line))
                    require(pending_net is not None and set(raw) <= required and set(external) <= required,
                            'missing net dependency')
                    p, q = evidence['provider'], evidence['consumer']
                    # Independently compute every p->q dependency path, not just
                    # boundary balance (a missing intervening event can balance).
                    todo, ancestors = [q], set()
                    while todo:
                        node = todo.pop()
                        if node < p or node in ancestors:
                            continue
                        ancestors.add(node)
                        if node != p:
                            todo.extend(json.loads(events[node][4]))
                    convex = {p}
                    for node in sorted(ancestors):
                        if any(parent in convex for parent in json.loads(events[node][4])):
                            convex.add(node)
                    require(q in convex and raw == sorted(convex), 'displayed NET omits dependency-convex closure')
                    expected_external = sorted({parent for node in raw for parent in json.loads(events[node][4])} - set(raw))
                    require(external == expected_external, 'omitted NET external preparation')
                    before = {c for eid in raw for c in json.loads(events[eid][2])}
                    after = {c for eid in raw for c in json.loads(events[eid][3])}
                    require(pending_net == (sorted(before - after), sorted(after - before)),
                            'wrong net boundary or omitted coproduct')
                    balance(*pending_net)
                    checked_nets += 1
                    stages['closed_compound_net'] += 1
                    require('stage' not in checked_h[h], 'duplicate H NET stage')
                    checked_h[h].add('stage')
                    pending_net = None
                if '**此处净式表达未闭合**' in line:
                    require(h is not None and 'stage' not in checked_h[h], 'duplicate/unpaired H expression stage')
                    stages[re.findall(r'`([^`]+)`', line)[0]] += 1
                    checked_h[h].add('stage')
                bare_h += '`H` [C' in line
        require(actual == required and len(actual) == audit['events'], 'dropped required preparation branch')
        require(prerequisites == required and set(boundaries) == required and
                all(sides == {2, 3} for sides in boundaries.values()), 'missing displayed ordinary/H event boundary')
        require(displayed_roots == roots and len(roots) == audit['roots'], 'missing initial A/X root')
        require(set(checked_h) == needed_h and all(fields == {'donor', 'recipient', 'residual', 'stage'}
                for fields in checked_h.values()), 'missing paired H donor/recipient evidence')
        require(dict(stages) == audit['compound_net_rendering'] and dict(hcounts) == audit['hydrogen'], 'H/NET stage count mismatch')
        require(pending_net is None and endpoint_seen, 'incomplete NET or first/final endpoint display')
        require(bare_h == 0, 'orphan-H molecular formula displayed')
        require(checked_nets == audit['compound_net_rendering'].get('closed_compound_net', 0), 'net coverage mismatch')
    validated_hflow(root, audit['run'], binding)
    require(all(digest(p) == h for p, h in approved['source_files'].items()), 'source changed during validation')
    return dict(output=str(output), sha256=digest(output), passed=True, final_component=case['component'],
                events_independently_verified=len(actual), initial_roots_verified=len(roots),
                closed_compound_nets_verified=checked_nets, orphan_H_formula_equations=bare_h,
                ordinary_equations_verified=ordinary, paired_H_evidence_verified=len(checked_h),
                unclosed_expression_stages=sum(stages.values())-checked_nets,
                all_preparation_branches_present=True, displayed_species_text_verified=True,
                each_net_dependency_convex_and_atom_balanced=True,
                method='recursive SQL closure + all displayed formula/SMILES boundaries + actual paired H + independent convex NET')