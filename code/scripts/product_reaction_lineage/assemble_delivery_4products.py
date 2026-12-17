"""Render the existing closed networks only; never rebuild or prune chemistry."""
import hashlib
import json
import re
from pathlib import Path

from lineage_paths import ANALYSIS_DIR, DELIVERY_DIR, AUDIT_DIR

HERE = ANALYSIS_DIR
OUT = DELIVERY_DIR
PREFIXES = ('h2o_hcl_closed_routes', 'co2_n2_closed_routes')
MATERIALS = ('DAP-2', 'PAP-2', 'PAP-H2')
PRODUCTS = ('H2O', 'N2', 'CO2', 'HCl')
FORMATS = ('formula', 'smiles')
ABSENT = '未观察到。范围：1666 K，0–100 ps，3 seeds（26083101、26083102、26083103）。'


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def source_indices():
    routes, evidence = [], {}
    for prefix in PREFIXES:
        report = read_json(HERE / f'{prefix}.validation.json')
        assert report['status'] == 'PASS'
        hashes = {suffix: sha256(HERE / f'{prefix}.{suffix}') for suffix in
                  ('index.json', 'audit.json', 'validation.json', 'findings.md')}
        for suffix in ('index', 'audit'):
            assert report[f'{suffix}_sha256'] == hashes[f'{suffix}.json'], 'stale source validation'
        index = read_json(HERE / f'{prefix}.index.json')
        assert [r['route_id'] for r in index['routes']] == [r['route_id'] for r in report['route_checks']]
        assert all(c['status'] == 'PASS' and all(c['negative_controls'].values())
                   for c in report['route_checks'])
        assert all(r['publication_status']==c['publication_status'] and r['publication']==c['publication']
                   for r,c in zip(index['routes'],report['route_checks']))
        routes.extend(index['routes'])
        evidence[prefix] = dict(status='PASS', hashes=hashes,
            source_validation_status='PASS', publication_status=report['publication_status'],
            validation_mode='Reuse existing independent source replay; audit/index SHA256 freshly matched',
            negative_controls=sum(len(c['negative_controls']) for c in report['route_checks']))
    assert len(routes) == len({r['route_id'] for r in routes}) == 13
    return routes, evidence


def route_label(route):
    product, target = route['product'], route['target']
    if product == 'HCl':
        return 'HCl 主例 · A-H / X-Cl'
    relation = target['source_relation']
    if product == 'H2O':
        return relation + (' · 短暂 80 fs 对照' if target['residence_fs'] == 80 else ' · 长驻留主例')
    return relation + ('-X' if product == 'CO2' else '-A')


def formula_math(formula):
    def term(text):
        match = re.fullmatch(r'(?:(\d+) )?((?:[A-Z][a-z]?\d*)+)', text)
        assert match, text
        coefficient, molecule = match.groups()
        body = re.sub(r'(\d+)', r'_{\1}', molecule)
        return (coefficient + r'\,' if coefficient else '') + r'\mathrm{' + body + '}'
    return r' \longrightarrow '.join(' + '.join(term(t) for t in side.split(' + '))
                                     for side in formula.split(' -> '))


def render_document(material, product, fmt, routes):
    lines = [f'# {product} — {material}', '']
    if not routes:
        assert (material, product) == ('DAP-2', 'N2')
        return '\n'.join(lines + [ABSENT, ''])
    for number, route in enumerate(routes, 1):
        lines += [f'## 路径 {number} · {route_label(route)}',
                  f"<!-- route: {route['route_id']} -->", '']
        lines += [f"> H display: {route['publication']['hydrogen_display_status']}; publication: {route['publication_status']}", '']
        lines += ['> Limit: ' + limit for limit in route['publication']['limits']]
        lines.append('')
        branches = {b['id']: b['header'] for b in route['branches']}
        previous, seen = None, set()
        # Iterate STEP, NOT branch: the same branch can recur after its prerequisites.
        for step in route['steps']:
            branch = step['branch_id']
            if branch != previous:
                suffix = '（续）' if branch in seen else ''
                lines += [f'### {branch} · {branches[branch]}{suffix}', '']
                seen.add(branch)
                previous = branch
            deps = ','.join(f'{d:04d}' for d in step['depends_on']) or '-'
            silent = ' · 分子式不变' if step['formula_silent'] else ''
            lines += [f"#### STEP {step['STEP']:04d} · depends_on: {deps}{silent}", '']
            if fmt == 'formula':
                lines += ['$$', formula_math(step['netformula']), '$$', '']
            else:
                lines += ['```text', step['original_graphReactionSMILES'], '```', '']
    return '\n'.join(lines)


def write_output(relative, text):
    root = AUDIT_DIR if relative == 'assembly.audit.json' else OUT
    path = root / relative
    assert path.resolve().is_relative_to(root.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return dict(path=relative, bytes=path.stat().st_size, sha256=sha256(path))


def main():
    routes, evidence = source_indices()
    docs = []
    for fmt in FORMATS:
        for material in MATERIALS:
            for product in PRODUCTS:
                selected = [r for r in routes if (r['material'], r['product']) == (material, product)]
                record = write_output(f'{fmt}/{material}_{product}.md',
                                      render_document(material, product, fmt, selected))
                record.update(format=fmt, material=material, product=product,
                    status='OBSERVED' if selected else 'NOT_OBSERVED',
                    routes=[r['route_id'] for r in selected],
                    steps=sum(len(r['steps']) for r in selected),
                    formula_silent_steps=sum(s['formula_silent'] for r in selected for s in r['steps']))
                docs.append(record)
    coverage = [dict(route_id=r['route_id'], label=route_label(r), material=r['material'],
        product=r['product'], source_index=r['audit'].replace('.audit.', '.index.'),
        steps=len(r['steps']), STEP_range=[1, len(r['steps'])], stats=r['stats'],
        branch_continuations=sum(s['branch_id'] != p['branch_id'] and
            s['branch_id'] in {x['branch_id'] for x in r['steps'][:i]}
            for i, (p, s) in enumerate(zip(r['steps'], r['steps'][1:]), 1))) for r in routes]
    total = sum(c['steps'] for c in coverage)
    ready = sum(r['publication_status']=='PASS' for r in routes)
    n2_counts = '; '.join(f"{r['material']} {len(r['steps']):,} 步" for r in routes if r['product']=='N2')
    index = ['# 四产物反应式交付索引', '',
        '**当前交付入口。** 以下为四产物 × 三材料 × 两种表达的 24 份文档。'
        '历史报告与原始文库已归档，不作为当前阅读入口。', '',
        '## 范围与读法', '',
        '- 1666 K，0–100 ps，3 seeds：26083101、26083102、26083103；连接采样间隔 10 fs。',
        '- 13 个代表性完整源网络，不是全部可能路径或全部机理。A 为原始有机阳离子，X 为原始 ClO4；'
        'same/different-A 指 H2O 的两个 H 或 N2 的两个 N 的原始 A 单元，same/different-X 指 CO2 的两个 O 的原始 X 单元。',
        '- 每条路线从原始 A/ClO4 制备全部必要前体；共用制备仅出现一次。STEP 全局依赖顺序不因分支标题改变；'
        '“续”表示返回同一分支，depends_on 指同一路线的前序 STEP。独立分支可在物理时间上交错。',
        '- 分子式不变的 STEP 仍保留，两种表达逐步对齐；即使未映射 SMILES 也相同，原子/键身份仍可能变化。',
        '- SMILES 为 **ReacNet connectivity SMILES**，逐字使用原始图反应字符串；不是已分配电子态的化学 canonical SMILES。'
        '不推断键级、电荷、自旋或自由基，不将所列阶段认定为基元反应。',
        '- H 的首要规则是同一原子 occurrence 的供体→受体溯源：核对 producer.before 的原始供体及 H 邻接键、'
        'consumer.before 的实际受体邻接原子/组分，以及 consumer.after 中同一 H 的成键产物；全部前体制备保留。'
        '多邻接图变化不强称唯一供体机理；不按驻留时间筛选，所有原始 H（含长驻留态）保留审计。'
        '裸 H 为 0 不代表源网络已成为简洁化学机理。异步出口不表示同时存活。',
        '- PAP-2 different-A 水仅为 **80 fs 短暂对照**；DAP-2 N2 在三条轨迹中未观察到，两份文档不设路径或方程。',
        f'- **Publication: {ready}/{len(routes)} PASS; {len(routes)-ready} NOT_READY。** 源/原子/图验证与化学显示门禁分开。',
        f'- **N2 篇幅限制：{n2_counts}。** 未实现简洁路线；超宽必需 H 依赖组明确报 NOT_READY，未以全局 preparation NET 替代源网络。',
        '', '## 24 份文档', '',
        '| 材料 | 产物 | 分子式（字节） | SMILES（字节） | 路线数 | STEP/格式 |',
        '|---|---|---|---|---:|---:|']
    lookup = {(d['format'], d['material'], d['product']): d for d in docs}
    for material in MATERIALS:
        for product in PRODUCTS:
            f, s = (lookup[fmt, material, product] for fmt in FORMATS)
            index.append(f"| {material} | {product} | [formula]({f['path']}) ({f['bytes']:,}) | "
                         f"[smiles]({s['path']}) ({s['bytes']:,}) | {len(f['routes'])} | {f['steps']:,} |")
    index += ['', '## 13 条路线的完整覆盖', '',
              '| 源 route_id | 类型 | STEP | 分子式不变 | 显示根 / 原始根 |',
              '|---|---|---:|---:|---:|']
    for c in coverage:
        stats = c['stats']
        index.append(f"| `{c['route_id']}` | {c['label']} | 1–{c['steps']} | "
            f"{stats['formula_silent_steps']} | {stats['displayed_roots']} / {stats['raw_roots']} |")
    index += ['', f'每种格式 **{total:,} STEP**；双格式共 **{2 * total:,} 条方程**。'
        f"分子式不变步骤每种格式 {sum(c['stats']['formula_silent_steps'] for c in coverage)} 个。"
        '仅移除经源验证证明 graph/atom/bond 完全返回且不参与保留网络的原始根；未以源标签代替前体方程。',
        '', '## 验证与来源', '',
        '需要核验来源、文件哈希和测试结果时，见 [审计说明](../audit/README.md)。']
    index_record = write_output('INDEX.md', '\n'.join(index) + '\n')
    audit = dict(schema='four-product-delivery-assembly-v1', status='ASSEMBLED',
        publication_status='PASS' if ready==len(routes) else 'NOT_READY',
        publication_ready_routes=ready,
        source_evidence=evidence, documents=docs, index=index_record, routes=coverage,
        document_count=len(docs), route_count=len(routes), steps_per_format=total,
        rendered_equations=2 * total, document_bytes=sum(d['bytes'] for d in docs),
        scope='13 representative closed source networks; no chemical filtering or regrouping',
        renderer_sha256=sha256(Path(__file__)))
    write_output('assembly.audit.json', json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    print(f'ASSEMBLED: {len(docs)} documents; {len(routes)} routes; {total} STEP/format; '
          f"{audit['document_bytes']} document bytes")


if __name__ == '__main__':
    main()