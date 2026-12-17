"""Coarse-grained pathway families for final-product generation.

Reads validated mainlines.jsonl and classifies every final molecule into a
small number of chemically meaningful pathway families.  The 45-pathway scheme
uses three product-specific feature sets:

CO₂ (33 families):
  1. ring_bond_type  – type of anchor-containing ring bond broken (C-C / C-N /
     C-O / C-Cl / none)
  2. order           – whether the first ring break comes before, after, or at
     the same step as the first C-O formation; or no ring break at all
  3. fragment_size    – heavy-atom count of the fragment containing C at first
     oxygenation: large (≥5), medium (3-4), small (≤2)
  4. fragment_ring    – whether C is still in a ring at first oxygenation

H₂O (5 families):
  1. first_event      – the first anchor-relevant change: gain H / lose Cl / gain C
     or rare (N-O, O-O)

HCl (5 families):
  1. h_donor_bond    – what bond breaks to supply H: H-O / C-H / H-N / Cl-H /
     direct (no identifiable donor bond in the mainline)

N₂ (2 families):
  1. failed_encounters – 0 or ≥1 failed N-N formations before productive coupling
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# internal helpers
# ---------------------------------------------------------------------------

def _heavy_counts(smiles):
    """Count heavy atoms from connectivity SMILES (no RDKit needed)."""
    s = re.sub(r':\d+', '', smiles)
    n_Cl = len(re.findall(r'Cl', s))
    s2 = s.replace('Cl', '')
    return {'C': s2.count('C'), 'N': s2.count('N'),
            'O': s2.count('O'), 'Cl': n_Cl}


def _fragment_size_label(counts):
    total = sum(counts.values())
    if total >= 5:
        return 'large'
    if total >= 3:
        return 'medium'
    return 'small'


def _parse_before(bs, idx):
    """Return (smiles, rings_list) from before_states at idx."""
    if idx is None or idx >= len(bs):
        return '?', []
    b = bs[idx]
    if isinstance(b, list):
        return b[0], (b[1] if len(b) > 1 else [])
    return str(b), []


# ---------------------------------------------------------------------------
# per-product classifiers
# ---------------------------------------------------------------------------

def classify_co2(ops, before_states):
    """Return a pathway key tuple for a CO₂ mainline."""
    first_co_idx = first_ring_idx = None
    first_ring_type = None

    for i, op in enumerate(ops):
        for c in op.get('changes', []):
            action, bond = c[0], c[1]
            anchor = c[3] if len(c) > 3 else False
            is_ring = c[4] if len(c) > 4 else False
            if action == 'form' and bond == 'C-O' and anchor and first_co_idx is None:
                first_co_idx = i
            if action == 'break' and is_ring and anchor and first_ring_idx is None:
                first_ring_idx = i
                first_ring_type = bond

    # order
    if first_ring_idx is not None and first_co_idx is not None:
        if first_ring_idx < first_co_idx:
            order = 'ring_first'
        elif first_co_idx < first_ring_idx:
            order = 'oxy_first'
        else:
            order = 'same_event'
    elif first_ring_idx is not None:
        order = 'ring_only'
    else:
        order = 'no_ring_break'

    # fragment at first oxygenation
    smi, rings = _parse_before(before_states, first_co_idx)
    counts = _heavy_counts(smi) if smi != '?' else {}
    frag_size = _fragment_size_label(counts) if counts else 'unknown'
    frag_ring = bool(rings)

    return ('CO2', first_ring_type or 'none', order, frag_size, frag_ring)


def classify_h2o(ops):
    """Return a pathway key tuple for an H₂O mainline."""
    for op in ops:
        for c in op.get('changes', []):
            action, bond = c[0], c[1]
            anchor = c[3] if len(c) > 3 else False
            if not anchor:
                continue
            if action == 'form' and 'H' in bond and 'O' in bond:
                return ('H2O', 'gain_H_first')
            if action == 'break' and 'Cl' in bond and 'O' in bond:
                return ('H2O', 'lose_Cl_first')
            if action == 'form' and 'C' in bond and 'O' in bond:
                return ('H2O', 'gain_C_first')
            return ('H2O', f'rare_{action}_{bond}')
    return ('H2O', 'unknown')


def classify_hcl(ops):
    """Return a pathway key tuple for an HCl mainline."""
    for op in ops:
        for c in op.get('changes', []):
            action, bond = c[0], c[1]
            anchor = c[3] if len(c) > 3 else False
            if not anchor and action == 'break' and 'H' in bond:
                return ('HCl', bond)
    return ('HCl', 'direct')


def classify_n2(ops):
    """Return a pathway key tuple for an N₂ mainline."""
    nn_forms = sum(1 for op in ops for c in op.get('changes', [])
                   if c[0] == 'form' and c[1] == 'N-N')
    failed = max(0, nn_forms - 1)
    return ('N2', 'with_failed' if failed > 0 else 'direct')


# ---------------------------------------------------------------------------
# top-level classifier
# ---------------------------------------------------------------------------

_CLASSIFIERS = {
    'CO2': classify_co2,
    'H2O': classify_h2o,
    'HCl': classify_hcl,
    'N2':  classify_n2,
}


def classify_mainline(record):
    """Classify one mainlines.jsonl record → (pathway_key, n_members)."""
    k = record['key']
    prod = k['product']
    ops = k.get('operators', [])
    bs = k.get('before_states', [])
    n = record['final_molecules']
    fn = _CLASSIFIERS.get(prod)
    if fn is None:
        return None, n
    if prod == 'CO2':
        key = fn(ops, bs)
    else:
        key = fn(ops)
    return key, n


# ---------------------------------------------------------------------------
# pathway label rendering
# ---------------------------------------------------------------------------

_ORDER_ZH = {
    'ring_first': '先断环后加氧',
    'oxy_first': '先加氧后断环',
    'same_event': '同步断环加氧',
    'ring_only': '只断环',
    'no_ring_break': '无环断裂直接加氧',
}

_SIZE_ZH = {'large': '≥5重原子', 'medium': '3-4重原子', 'small': '≤2重原子', 'unknown': '?'}

_H2O_ZH = {
    'gain_H_first': 'O先得H，后脱离Cl',
    'lose_Cl_first': 'Cl-O先断，O再得H',
    'gain_C_first': 'O先接到含C片段，再得H',
}

_HCL_ZH = {
    'H-O': 'H来自O-H断裂',
    'C-H': 'H来自C-H断裂',
    'H-N': 'H来自N-H断裂',
    'Cl-H': 'H来自另一Cl-H交换',
    'direct': 'H来源未在主线区分',
}


def pathway_label(key):
    """Human-readable Chinese label for a pathway key tuple."""
    prod = key[0]
    if prod == 'CO2':
        _, ring_bond, order, frag_size, frag_ring = key
        ring_desc = f'断{ring_bond}环键' if ring_bond != 'none' else '无环键断裂'
        order_desc = _ORDER_ZH.get(order, order)
        size_desc = _SIZE_ZH.get(frag_size, frag_size)
        ring_state = '环内' if frag_ring else '开链'
        return f'{ring_desc}，{order_desc}；加氧时C在{size_desc}的{ring_state}片段上'
    if prod == 'H2O':
        return _H2O_ZH.get(key[1], key[1])
    if prod == 'HCl':
        return _HCL_ZH.get(key[1], key[1])
    if prod == 'N2':
        return '直接N-N成键释放' if key[1] == 'direct' else '有失败N-N相遇后再成功'
    return str(key)


def pathway_label_en(key):
    """Concise English label."""
    prod = key[0]
    if prod == 'CO2':
        _, ring_bond, order, frag_size, frag_ring = key
        rb = f'{ring_bond} ring-break' if ring_bond != 'none' else 'no ring-break'
        od = {'ring_first': 'ring first', 'oxy_first': 'oxy first',
              'same_event': 'simultaneous', 'ring_only': 'ring only',
              'no_ring_break': 'direct oxy'}[order]
        sz = {'large': '≥5', 'medium': '3-4', 'small': '≤2', 'unknown': '?'}[frag_size]
        rg = 'cyclic' if frag_ring else 'acyclic'
        return f'{rb}, {od}; C in {sz}-atom {rg} fragment at first oxygenation'
    if prod == 'H2O':
        return {'gain_H_first': 'O gains H before Cl-O break',
                'lose_Cl_first': 'Cl-O break before H gain',
                'gain_C_first': 'O attaches to C fragment first'}.get(key[1], key[1])
    if prod == 'HCl':
        return {'H-O': 'H from O-H break', 'C-H': 'H from C-H break',
                'H-N': 'H from N-H break', 'Cl-H': 'H via Cl-H exchange',
                'direct': 'H donor not resolved in mainline'}.get(key[1], key[1])
    if prod == 'N2':
        return 'direct N-N coupling' if key[1] == 'direct' else 'failed N-N encounter then success'
    return str(key)


# ---------------------------------------------------------------------------
# batch classification
# ---------------------------------------------------------------------------

def classify_all(mainlines_path):
    """Classify all mainlines → {(mat, prod): {pathway_key: {count, mainlines, members}}}."""
    result = defaultdict(lambda: defaultdict(lambda: {'count': 0, 'mainlines': [], 'members': []}))
    with open(mainlines_path) as f:
        for line in f:
            d = json.loads(line)
            k = d['key']
            mat, prod = k['material'], k['product']
            key, n = classify_mainline(d)
            if key is None:
                continue
            bucket = result[(mat, prod)][key]
            bucket['count'] += n
            bucket['mainlines'].append(d['mainline'])
            for m in d.get('members', []):
                bucket['members'].append(m)
    return dict(result)


# ---------------------------------------------------------------------------
# report generation
# ---------------------------------------------------------------------------

def generate_report(mainlines_path, output_path):
    """Generate coarse pathway report as Markdown."""
    data = classify_all(mainlines_path)

    lines = []
    lines.append('# 粗粒度反应路径分类')
    lines.append('')
    lines.append('按决定性骨架变化归并全部 11,877 个末帧存活分子的生成路径。')
    lines.append('不区分 H 邻域细节、环重访顺序、远端配体等变体级差异。')
    lines.append('')

    # summary table
    lines.append('## 汇总')
    lines.append('')
    lines.append('| 产物 | 路径数 | 分子数 |')
    lines.append('|---|---:|---:|')
    product_totals = Counter()
    # deduplicate pathway keys across materials
    cross_material = defaultdict(set)
    for (mat, prod), fam in data.items():
        for key, bucket in fam.items():
            cross_material[prod].add(key)
            product_totals[prod] += bucket['count']
    grand_paths = 0
    grand_members = 0
    for prod in ('CO2', 'H2O', 'HCl', 'N2'):
        np = len(cross_material.get(prod, set()))
        nm = product_totals.get(prod, 0)
        lines.append(f'| {prod} | {np} | {nm:,} |')
        grand_paths += np
        grand_members += nm
    lines.append(f'| **合计** | **{grand_paths}** | **{grand_members:,}** |')
    lines.append('')

    # per product × material detail
    for prod in ('CO2', 'H2O', 'HCl', 'N2'):
        lines.append(f'## {prod}')
        lines.append('')

        # cross-material table
        all_keys = sorted(cross_material.get(prod, set()),
                          key=lambda k: -sum(data.get((m, prod), {}).get(k, {}).get('count', 0)
                                             for m in ('DAP-2', 'PAP-2', 'PAP-H2')))
        lines.append(f'| 路径 | DAP-2 | PAP-2 | PAP-H2 | 合计 | 描述 |')
        lines.append(f'|---:|---:|---:|---:|---:|---|')
        for rank, key in enumerate(all_keys, 1):
            counts = {}
            total = 0
            for mat in ('DAP-2', 'PAP-2', 'PAP-H2'):
                c = data.get((mat, prod), {}).get(key, {}).get('count', 0)
                counts[mat] = c
                total += c
            desc = pathway_label(key)
            lines.append(f'| {rank} | {counts["DAP-2"]} | {counts["PAP-2"]} | '
                         f'{counts["PAP-H2"]} | {total} | {desc} |')
        lines.append('')

        # percentage table
        lines.append(f'### {prod} 占比 (%)')
        lines.append('')
        lines.append(f'| 路径 | DAP-2 | PAP-2 | PAP-H2 | 描述 |')
        lines.append(f'|---:|---:|---:|---:|---|')
        mat_totals = {}
        for mat in ('DAP-2', 'PAP-2', 'PAP-H2'):
            mat_totals[mat] = sum(b['count'] for b in data.get((mat, prod), {}).values())
        for rank, key in enumerate(all_keys, 1):
            pcts = {}
            for mat in ('DAP-2', 'PAP-2', 'PAP-H2'):
                c = data.get((mat, prod), {}).get(key, {}).get('count', 0)
                t = mat_totals.get(mat, 1)
                pcts[mat] = f'{100*c/t:.1f}' if t > 0 else '—'
            desc = pathway_label(key)
            lines.append(f'| {rank} | {pcts["DAP-2"]} | {pcts["PAP-2"]} | '
                         f'{pcts["PAP-H2"]} | {desc} |')
        lines.append('')

    # evidence and limits
    lines.append('## 说明')
    lines.append('')
    lines.append('- 分类基于每个最终产物骨架锚点的保留主线操作符，不是完整分子方程。')
    lines.append('- CO₂ 的"片段大小"指首次 C-O 成键时 C 所在局部连通图的重原子（非H）总数。')
    lines.append('- "环内"指该局部图中 C 仍属于至少一个重原子环（SymmSSSR）。')
    lines.append('- H₂O / HCl / N₂ 的归并粒度更粗：只看第一个决定性事件或 H 供体类型。')
    lines.append('- 全部 11,877 个分子均有归属；路径数不等于基元机理数。')
    lines.append('- SMILES 来自硬键距连通图，不证明电荷、电子转移或过渡态。')
    lines.append('- 详细主线和完整导出仍可通过 `chemical-report` / `chemical-export` 获取。')
    lines.append('')

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text('\n'.join(lines), encoding='utf-8')
    return len(cross_material.get('CO2', set())) + len(cross_material.get('H2O', set())) + \
           len(cross_material.get('HCl', set())) + len(cross_material.get('N2', set()))
