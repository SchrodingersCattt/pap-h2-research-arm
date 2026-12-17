"""Pure user-facing report rendering; no validation or filesystem access."""

from .core import TARGETS


def render_report(cfg, audit):
    lines = ['# traj2report：已观测目标产物的完整谱系', '',
             '入口：`audit.json`（当前状态、逐输入哈希与命令历史）；完整索引及 shared DAG：`runtime/*.sqlite`。',
             '历史成功仅代表当次检查，不批准当前输入；以当前 audit 状态为准。', '',
             f'本次命令：{audit["command"]}；状态：{audit["state"]}；'
             f'已完成输入：{len(audit["inputs"])}/{len(cfg["inputs"])}；'
             f'耗时：{audit["elapsed_seconds"]:.3f} s。', '',
             '| 材料 | H2O | CO2 | N2 | HCl |', '|---|---:|---:|---:|---:|']
    for material in sorted({r['material'] for r in cfg['inputs']}):
        ids = [r['id'] for r in cfg['inputs'] if r['material'] == material]
        counts = [sum(audit['inputs'][i]['entries'][f] for i in ids) for f in TARGETS]
        lines.append('| ' + material + ' | ' + ' | '.join(map(str, counts)) + ' |')
    lines += ['', f'已观测目标进入事件总数：{sum(audit["total_entries"].values()):,}。', '',
              '## 范围与边界',
              '- 穷尽输入观测区间内全部目标 occurrence，保留完整共享前置 DAG；包含再进入、交换和非净增出生，初始库存单列。',
              '- 不筛选代表路径、时间窗口、停留时间、首次使用、top-N 或净产量；不是未观测理论路径或全部基元机理。',
              '- 完成检查覆盖全部初始 A/X 来源及惰性 K、原子身份、typed topology、方程和源表副本；具体证据见 audit/completions。',
              '- 仅支持 `cached-component-dag-v1`；raw dump 用于首帧类型及身份/哈希绑定，不从 raw dump 推断键或反应，不重跑 ReacNet；不支持 timed-component CSV。',
              '- 任意目标均可按需完整导出 JSONL；未批量生成所有目标的可读文件。NET 块含显式 `formula_equation` 和 `reaction_smiles`，并保留原子身份、全部祖先和初始来源。',
              '- same-H READY 仅表示唯一观测对应关系；歧义/截尾保留 NOT_READY。NET 按 occurrence 身份消去，不删除原始目标出生；补齐 H 后续受体及其前置分支，但不允许吞掉所选目标。',
              '- 语义机理家族去重及全部 H-normalized 线性化枚举：`NOT_COMPUTED`，不宣称“所有机理”。',
              '- 输入只读；按轨迹续跑，失败审计只记录本次失败，不撤销已有 completion。成功要求逐输入 completion v2；validate 独立重放并重算 same-H。', '',
              '## 命令',
              '```text',
              'python scripts/traj2report.py build --input-manifest INPUTS.json --output-root OUTPUT --workers 3',
              'python scripts/traj2report.py validate --input-manifest INPUTS.json --output-root OUTPUT --workers 3',
              'python scripts/traj2report.py export --database OUTPUT/runtime/INPUT_ID.sqlite --component COMPONENT_ID --output PATH.jsonl',
              '```',
              '`--workers` 必须为正整数，默认 1；3 表示至多三个逐轨迹进程。依赖 tqdm，完成轨迹进度写入 stderr；兼容 nohup，stdout/stderr 可重定向至日志。',
              '仅主进程写 audit/README；失败保留本次已完成结果和逐轨迹 checkpoint，以 audit 当前状态为准。',
              '对同一 OUTPUT 的 build/validate 必须串行启动；等待现有 build 结束后再启动最终 validate，不并发操作旧输出。',
              '从 `targets(component,formula,event,kind)` 选择任意目标，不限定示例清单。',
              'build/validate 的实际耗时、输入列表、总数与 `audit.json` 引用保存在 `history`；历史记录不复用验证批准。']
    return '\n'.join(lines) + '\n'


def render_terminal_report(audit):
    lines = ['# traj2report：最终产物及合并路线', '',
             '**读者入口是 100 ps（frame 10000）的存活 H2O、CO2、N2、HCl，不是中间生成次数。**', '',
             f'九条轨迹全部执行完成：**{audit["total_final_molecules"]:,} 个最终分子 / '
             f'{audit["distinct_routes"]:,} 条完整化学 NET 路线**。'
             f'路线 multiplicity 合计 **{audit["route_multiplicity_sum"]:,}**；没有丢弃未就绪实例。', '',
             '[当前末帧审计](terminal.audit.json) · [独立验证](terminal.validation.json) · '
             '[全部成员及出生/来源](runtime/terminal/members.csv) · '
             '[分组及结构核验记录](runtime/terminal/routes.jsonl)', '',
             '| 材料 | 产物 | 最终分子 | 合并后路线 | NOT_READY 路线 | 完整路线目录 |',
             '|---|---|---:|---:|---:|---|']
    for r in audit['counts']:
        stem = f'{r["material"]}_{r["product"]}.md'
        links = f'[分子式](runtime/terminal/formula/{stem}) / [SMILES](runtime/terminal/smiles/{stem})'
        lines.append(f'| {r["material"]} | {r["product"]} | {r["final_molecules"]} | '
                     f'{r["distinct_routes"]} | {r["not_ready_routes"]} | {links} |')
    lines.extend(['', '## 怎么从 A/X 走到最终产物', '',
                  '- 上述 12 个材料×产物目录各有 formula/SMILES 两种表达，共 24 个文件；每一条路线均列出，不选代表候选、不设 top-N。'
                  '每组仅采用一个经过等价核验的 canonical rendering，所有成员保留。',
                  '- 每组列出最终 NET、完整准备分支 B 引用与共享 bank 链接。各轨迹 `.bank.tsv` 按拓扑顺序记录每个 B 的方程、'
                  '全部前驱 B/S、原始事件及 READY/NOT_READY；直到原始 A/X/初始库存/K，不把混合体系压成一个总 NET。'
                  '同一个 B 被多处引用表示共享前驱，不是重复发生。SQLite bank 支持完整展开，无深度/步骤/时间截断。',
                  '- 两种方程均来自同一 occurrence NET 边界；SMILES 表示缓存观测连通图，不补电子态、键级或未观测反应。'
                  '裸 H 只按同一 H 的原 HX 供体和实际 B 受体配对；无驻留阈值。歧义保留 NOT_READY。'
                  '大凸闭包明确标 broad；内部 raw steps、H 循环和持续时间只作证据，不进入路线等价条件。', '',
                  '## 合并的数学定义及限制', '', audit['equivalence'], '',
                  '- 单次拓扑 DP 对 NET 边界及完整前驱 recipe 做 hash-cons；桶内逐字节核对表达式，保留重复配料系数。'
                  '此准备树仅是加速器，不把展开树相等当作 DAG 相等。候选只加目标 canonical graph 和目标来源分区，'
                  '不使用旧 raw signature 或来源首个消费者签名。跨 bank/不同 NET 候选构造完整 NET 有向图，'
                  '经双射 canonical permutation 逐项比较颜色和完整边数组；同 bank、同 NET 的相同未消耗产物'
                  '可用交换两个末端节点、其余全部顶点固定的显式自同构证明，无需重复展开百万节点。'
                  '保留分支重汇合、共享准备、初始根数；同 A/不同 A、同 X/不同 X 是目标分区不变量，不对全历史逐原子装饰。'
                  '独立分支的时间交错不构成不同路线。',
                  '- 每个保留 NET 是一个化学步骤，不重引其内部回穿或反复解离历史。仅删除完整边界的 canonical graph、'
                  'sorted atom IDs、canonical bond endpoints/order 多重集全部相同的 exact-return NET；'
                  '逐输出映射到该 NET 实际供应的相同输入，全部其他上游准备、共享分支和副产物保留。'
                  '仅同分子式、同图不同原子或不同键均不删除；本次不扩展为跨 NET 的局部 return cone。'
                  '这不是“全部真实基元机理”，也不是按最终反应式粗并的机理族数。'
                  'NOT_READY 从保留 NET 的原始局部 H 记录及规范化祖先重新传播，不继承已删除返回块的标志；'
                  '删除块的 H 歧义仍留在审计，不推断电子态。',
                  '- 原始末帧 component/birth 与 normalized state/state birth 分列；alias 到早先状态不声称它是原始最后出生。'
                  '原始 NET banks 不变，规范化视图在 `runtime/terminal/normalized/`，`returns` 存完整原事件和 exact identity proof，'
                  '`aliases` 存输出、实际输入及最终 alias state。独立从完整初始库存重放，核对全部末帧精确身份及重数。', '',
                  '## 复现与完整展开', '',
                  '`python scripts/traj2report.py routes --input-manifest data/traj2report/inputs.json '
                  '--output-root data/traj2report --workers 3`', '',
                  '该命令要求已有 sealed v2 runtime DAG；已有 `runtime/terminal/` 时显式加 `--resume`，只读复用准备 bank、重新合并并核验。'
                  '依赖 RDKit、tqdm、NumPy、python-igraph（本次 0.11.9）。不重跑 ReacNet，不重新从 raw dump 推断反应。', '',
                  '`python scripts/traj2report.py terminal-validate --output-root data/traj2report --workers 3`', '',
                  '独立验证逐一核对全部最终成员、每个 NET 的 occurrence 边界/完整准备分支、H 的供体/实际受体、'
                  'raw/NET 末帧库存一致、全部来源闭包、24 份目录及实际合并成员的完整结构映射。', '',
                  '`python scripts/traj2report.py route-export --route-directory data/traj2report/runtime/terminal '
                  '--route-id R00001 --format formula --output NEW_FILE.md`', '',
                  '`--format smiles` 使用同一完整网络；输出拒绝覆盖已有文件。B 顺序为依赖顺序，而非唯一时间线。', '',
                  '## 内部历史证据（只读）', '',
                  '[audit.json](audit.json) 的全时段 occurrence census 与 [export.audit.json](export.audit.json) 的压力测试'
                  '均保持原字节与原始计数；它们不是本报告的最终库存或路线数。历史 SQLite 与原始 source 四表亦未改写。'
                  '中间生成再消耗的目标只作为准备网络证据，绝不列为 terminal cases。',
                  f'本次执行耗时 {audit["elapsed_seconds"]:.1f} s；完整输入封印、species 末帧交叉核对、H 复核、'
                  '结构核验和输出 hash 见 terminal.audit.json。'])
    if 'normalization' in audit:
        n = audit['normalization']
        lines[6:6] = [f'精确返回归一化：删除 **{n["exact_return_blocks"]:,}** 个已证实整块返回 NET，'
                      f'保留 **{n["retained_net_blocks"]:,}** 个 NET；原始事件与 **{n["output_aliases"]:,}** 个输出 alias 均有审计。'
                      f'最终端点 READY **{n["ready_endpoints"]:,}** / NOT_READY **{n["not_ready_endpoints"]:,}**。'
                      f'合并减少 **{audit["total_final_molecules"] - audit["distinct_routes"]:,}** 个重复路线条目。', '']
    if 'before_normalization' in audit:
        lines[6:6] = [f'同一完整化学 NET DAG 判据：精确返回删除前 **{audit["before_normalization"]["distinct_routes"]:,}** 类，'
                      f'删除后 **{audit["distinct_routes"]:,}** 类；不是与旧 raw-history 分类混比。', '']
    return '\n'.join(lines) + '\n'