"""Render all audited early chains as equation-only Markdown; scope stays in audit files."""
from collections import Counter
import json
from pathlib import Path
import re

from lineage_paths import ANALYSIS_DIR

HERE = ANALYSIS_DIR


def atoms(side):
    result = Counter()
    for term in side.split(' + '):
        parts = term.split()
        factor = int(parts[0]) if len(parts) == 2 else 1
        for element, n in re.findall(r'([A-Z][a-z]?)(\d*)', parts[-1]):
            result[element] += factor * (int(n) if n else 1)
    return result


def latex(side):
    terms = []
    for term in side.split(' + '):
        parts = term.split()
        coefficient = parts[0] + r'\,' if len(parts) == 2 else ''
        chemical = re.sub(r'(\d+)', r'_{\1}', parts[-1])
        terms.append(coefficient + r'\mathrm{' + chemical + '}')
    return ' + '.join(terms)


def main():
    index = []
    for material in ('DAP-2', 'PAP-2', 'PAP-H2'):
        unique = {}
        for path in sorted(HERE.glob(f'complete_chains_{material}_*.json')):
            audit = json.loads(path.read_text())
            for chain in audit['chains']:
                sequence = tuple(e['equation'] for e in chain['events'] if e['equation'])
                unique.setdefault(sequence, []).append(chain)
        blocks = []
        ordered = sorted(unique.items(), key=lambda item: (len(item[0]), item[0]))
        for number, (sequence, chains) in enumerate(ordered, 1):
            rows = []
            for equation in sequence:
                left, right = equation.split(' -> ')
                assert atoms(left) == atoms(right), equation
                rows.append(latex(left) + r' &\longrightarrow ' + latex(right))
            blocks.append('$$\n\\begin{aligned}\n' + ' \\\\\n'.join(rows) + '\n\\end{aligned}\n$$')
            index.append({'file': f'{material}.md', 'block': number,
                          'chain_ids': [c['id'] for c in chains],
                          'classification': [c['classification'] for c in chains],
                          'equations': len(rows)})
        (HERE / f'{material}.md').write_text('\n\n'.join(blocks) + '\n')
        print(material, 'complete formula chains:', len(unique), 'equations:', sum(len(k) for k in unique))
    (HERE / 'formula_only_index.json').write_text(json.dumps(index, indent=2) + '\n')


if __name__ == '__main__':
    main()