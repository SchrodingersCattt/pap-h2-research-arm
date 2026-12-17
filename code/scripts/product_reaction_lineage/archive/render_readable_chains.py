"""Short reading edition; all exact alternatives remain in water_pathways.md."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from lineage_paths import ANALYSIS_DIR

HERE = ANALYSIS_DIR
groups = defaultdict(list)
for path in sorted(HERE.glob('complete_chains_*_2608310[123].json')):
    audit = json.loads(path.read_text())
    for chain in audit['chains']:
        if chain['classification'] == 'first_use_AAX':
            groups[(chain['material'], chain['ledger']['equation'])].append((chain,audit))

lines = ['# A/X 到水：完整反应链阅读版', '',
         '**1666 K · ft_iter7/reacnet-si01-10fs · 三种材料各三条 seed。**', '',
         '已逐帧完整回溯前2 ps的全部209条净产水目录事件：62条目标水的三个原子此前均未进入水，147条含先前进入水的原子（循环/交换）。全100 ps共2,662,458条目录事件仅做直接类型统计；**尚未完成全程所有上游路径**。', '',
         '阅读版按材料和最终净产水式分为18组，各展示组成变化步骤最少的一条**完整**上游实证链；此分组只是阅读索引，不等同于18种唯一机理。全部62条首次用水链的不同完整组成式历史见 [完整路径](water_pathways.md)，所有209条精确图/原子/键历史见 `complete_chains_*.json`。', '',
         '所有方程均不标电荷或自由基，只表示元素组成；HO 与 H 的表示不指定电子态。时间分辨率10 fs，未作500 fs持久性筛选。相同组成的拓扑变化保留在审计但不在这里重复写等式。每步保留必要伴随产物并逐帧守恒；同名化学式的原子身份由审计连接，不依靠名称猜测。', '']
for number, ((material, endpoint), entries) in enumerate(groups.items(), 1):
    chain, audit = min(entries, key=lambda pair: sum(bool(e['equation']) for e in pair[0]['events']))
    parents = Counter(audit['components'][k]['formula'] for k in chain['initial_components'])
    parent_text = ' + '.join((str(v)+' ' if v>1 else '')+k for k,v in sorted(parents.items()))
    lines += [f'## {number}. {material}', '',
              f"代表 `{chain['id']}`；目标水原子（0-based）{', '.join(map(str,chain['target_atoms']))}；该最终方程对应 {len(entries)} 条首次用水完整历史。", '',
              f'帧0初始组分：{parent_text}。', '']
    index = 0
    for e in chain['events']:
        if e['equation']:
            index += 1
            lines.append(f"{index}. {e['time_ps']:.2f} ps：{e['equation'].replace(' -> ',' → ')}")
    lines += ['', '其余精确历史：'+'、'.join('`'+c['id']+'`' for c,a in entries if c['id']!=chain['id'])+'。' if len(entries)>1 else '此组仅有这一条早期首次用水历史。', '']
(HERE/'water_pathways_readable.md').write_text('\n'.join(lines))
print('Wrote water_pathways_readable.md:',len(groups),'groups;',len(lines),'lines')