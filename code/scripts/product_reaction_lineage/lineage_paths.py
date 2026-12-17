"""Separate active code/data paths; retain historical audit path/hash semantics."""
import hashlib
from pathlib import Path
import tarfile

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parents[1]
PRODUCT_DIR = PROJECT_ROOT / 'data/product_reaction_lineage'
DATA_DIR = PRODUCT_DIR / 'archive/evidence'
DELIVERY_DIR = PRODUCT_DIR / 'delivery_4products'
AUDIT_DIR = PRODUCT_DIR / 'audit'
ANALYSIS_DIR = DATA_DIR  # Compatibility name for existing scientific scripts.
HISTORICAL_ROOTS = tuple(
    Path(mount) / 'researcher/personal/pap-h2' / prefix / 'product_reaction_lineage'
    for mount in ('/aisi-nas', '/aisi-vepfs') for prefix in ('_tmp', 'analysis', 'data')) + tuple(
        Path(prefix) / 'product_reaction_lineage' for prefix in ('_tmp', 'analysis', 'data'))


def resolve_historical_data_path(value):
    """Map only known lineage prefixes; leave unrelated upstream paths unchanged."""
    path = Path(value)
    for old_root in HISTORICAL_ROOTS:
        if path.is_relative_to(old_root):
            suffix = path.relative_to(old_root)
            if '..' in suffix.parts:
                raise ValueError(f'Historical lineage path escapes its root: {value}')
            if suffix.as_posix() in {
                    'delivery_4products/' + name for name in (
                        'assembly.audit.json', 'assembly.validation.json',
                        'assembly.validation.sha256', 'regression-tests.log')}:
                mapped = AUDIT_DIR / suffix.name
                boundary = AUDIT_DIR
            elif suffix.parts and suffix.parts[0] in ('archive', 'audit', 'delivery_4products'):
                mapped = PRODUCT_DIR / suffix
                boundary = PRODUCT_DIR
            else:
                mapped = ANALYSIS_DIR / suffix
                boundary = ANALYSIS_DIR
            if not mapped.resolve().is_relative_to(boundary.resolve()):
                raise ValueError(f'Historical lineage symlink escapes its root: {value}')
            return mapped
    return path


def protected_input_matches(name, expected_sha256):
    """Check current data; legacy source proofs may refer to archived bytes."""
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Protected input must be a local relative name: {name}')
    path = (CODE_DIR if relative.suffix == '.py' else ANALYSIS_DIR) / relative
    if relative.suffix == '.py' and not path.exists():
        path = CODE_DIR / 'archive' / relative
    with path.open('rb') as stream:
        current = hashlib.file_digest(stream, 'sha256').hexdigest()
    if current == expected_sha256:
        return True
    if relative.suffix != '.py':
        return False
    # Never claim a historical code hash describes edited active source.
    archive = ANALYSIS_DIR / 'migration_evidence/pre_migration_scripts.tar.gz'
    with tarfile.open(archive, 'r:gz') as bundle:
        with bundle.extractfile(relative.as_posix()) as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest() == expected_sha256