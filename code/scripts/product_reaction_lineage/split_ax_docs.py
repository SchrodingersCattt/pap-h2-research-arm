"""Split every validated equation block into a preview-sized Markdown file."""
import json
from pathlib import Path

from lineage_paths import ANALYSIS_DIR

HERE = ANALYSIS_DIR
reports = json.loads((HERE / 'AX_validation.json').read_text())
index = ['# A/X 成水反应路径', '',
         '每个链接是一条纯反应式文档。覆盖九条轨迹 0–100 ps 中全部 X 氧首次成水的三原子路径；未删去往返步骤。完整伴随反应物祖先及后续水循环见 FULL_COVERAGE.md 所列审计。', '']
for report in reports:
    material = report['material']
    out = HERE / 'paths' / material
    out.mkdir(parents=True, exist_ok=True)
    index.extend([f'## {material}', ''])
    count = 0
    block = None
    with (HERE / f'{material}.AX_water_paths.md').open() as handle:
        for line in handle:
            if line.strip() == '$$':
                if block is None:
                    block = [line]
                else:
                    block.append(line)
                    count += 1
                    name = f'path_{count:05d}.md'
                    (out / name).write_text(''.join(block))
                    index.append(f'- [{count:05d}](paths/{material}/{name})')
                    block = None
            elif block is not None:
                block.append(line)
            else:
                assert not line.strip()
    assert block is None and count == report['blocks']
    index.append('')
    print(material, 'previewable paths:', count, flush=True)
(HERE / 'PATHS.md').write_text('\n'.join(index) + '\n')