"""Publish validated A/X primary-document metadata and exact shortest excerpts."""
import gzip
import json

from complete_water_chains import HERE, MATERIALS
from full_water_inventory import digest
from render_ax_water_paths import read_blocks


def main():
    rendered = json.loads((HERE / 'AX_render_summary.json').read_text())
    validated = json.loads((HERE / 'AX_validation.json').read_text())
    assert len(rendered) == len(validated) == 3
    assert all(r['all_checks_passed'] for r in validated)
    examples = []
    for material in MATERIALS:
        report = next(r for r in rendered if r['material'] == material)
        audit = next(r for r in validated if r['material'] == material)
        assert digest(HERE / report['display_file']) == audit['display_sha256']
        assert digest(HERE / report['index_file']) == audit['index_sha256']
        # Copy, never simplify, the entire shortest block (including recrossings).
        lines = []
        with (HERE / report['display_file']).open() as f:
            for line in f:
                lines.append(line)
                if line == '\n':
                    break
        excerpt = HERE / f'{material}.AX_water_paths.short.md'
        excerpt.write_text(''.join(lines).rstrip('\n') + '\n')
        sequence, = list(read_blocks(excerpt))
        with gzip.open(HERE / report['index_file'], 'rt') as f:
            matches = [r for line in f if (r := json.loads(line))['block'] == 1]
        assert matches
        examples.append(dict(material=material, file=excerpt.name, bytes=excerpt.stat().st_size,
            sha256=digest(excerpt), primary_file=report['display_file'], block=1,
            equations=len(sequence), formula_sequence=sequence, provenance=matches))
    (HERE / 'AX_short_examples.json').write_text(json.dumps(examples, indent=2) + '\n')
    coverage_path = HERE / 'full_water_coverage.json'
    coverage = json.loads(coverage_path.read_text())
    coverage.update(primary_documents=[r['display_file'] for r in rendered],
        primary_document_scope='Complete A-H/A-H/X-O occurrence-lineage union for every first-X-oxygen water; unrelated companion histories remain in full DAG',
        AX_rendering=rendered, AX_validation=validated,
        AX_targets=sum(r['targets'] for r in rendered),
        AX_branches=sum(r['branches'] for r in rendered),
        AX_blocks=sum(r['blocks'] for r in rendered),
        AX_rendered_equations=sum(r['equations'] for r in rendered),
        AX_display_bytes=sum(r['display_bytes'] for r in rendered),
        oxygen_only_documents_role='Auxiliary; legacy rendered_equations and family_definition fields describe oxygen-only display, not primary A/X documents',
        AX_grouping='Only identical complete ordered non-null formula sequences; all 15595 sequences are distinct; no loop removal',
        AX_short_examples='AX_short_examples.json; exact first block of each sorted primary document, not replacement coverage')
    coverage_path.write_text(json.dumps(coverage, indent=2) + '\n')
    print(json.dumps(dict(targets=coverage['AX_targets'], branches=coverage['AX_branches'],
        blocks=coverage['AX_blocks'], equations=coverage['AX_rendered_equations'],
        bytes=coverage['AX_display_bytes'], examples=[dict(material=e['material'], equations=e['equations'],
        water_id=e['provenance'][0]['water_id'], seed=e['provenance'][0]['seed'],
        frame=e['provenance'][0]['frame']) for e in examples]), indent=2))


if __name__ == '__main__':
    main()