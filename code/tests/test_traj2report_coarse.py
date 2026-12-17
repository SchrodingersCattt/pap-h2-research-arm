"""Tests for coarse-grained pathway classification."""
import json
import pytest
from scripts._lib.traj2report.coarse import (
    classify_co2, classify_h2o, classify_hcl, classify_n2,
    classify_mainline, pathway_label, pathway_label_en,
)


# ---- CO2 classifiers ----

def _co2_ops(changes_list):
    """Build minimal ops list from change tuples."""
    return [{'changes': [list(c) for c in step], 'hflows': []} for step in changes_list]

def test_co2_ring_first_cn():
    ops = _co2_ops([
        [('break', 'C-N', 1, True, True)],   # ring break
        [('form', 'C-O', 1, True, False)],    # oxygenation
    ])
    bs = [['[H]C(N)[C:1]([H])NC', [7]], ['[H][C:1]N', []]]
    key = classify_co2(ops, bs)
    assert key[0] == 'CO2'
    assert key[1] == 'C-N'
    assert key[2] == 'ring_first'

def test_co2_oxy_first_cc():
    ops = _co2_ops([
        [('form', 'C-O', 1, True, False)],    # oxygenation first
        [('break', 'C-C', 1, True, True)],     # ring break
    ])
    bs = [['[H]C([H])(N)[C:1]([H])N([H])(C)C', [6, 6]], ['[H][C:1](O)N', [6]]]
    key = classify_co2(ops, bs)
    assert key[1] == 'C-C'
    assert key[2] == 'oxy_first'
    assert key[3] == 'large'   # 6+ heavy atoms
    assert key[4] is True      # in ring

def test_co2_no_ring_break():
    ops = _co2_ops([
        [('form', 'C-O', 1, True, False)],
        [('form', 'C-O', 1, True, False)],
        [('break', 'C-N', 1, True, False)],   # NOT a ring break
    ])
    bs = [['[H][C:1]NC', []], ['C[C:1]O', []], ['O[C:1]O', []]]
    key = classify_co2(ops, bs)
    assert key[1] == 'none'
    assert key[2] == 'no_ring_break'
    assert key[3] == 'medium'  # C,N,C = 3 heavy atoms
    assert key[4] is False

def test_co2_small_fragment():
    ops = _co2_ops([
        [('break', 'C-N', 1, True, True)],
        [('form', 'C-O', 1, True, False)],
    ])
    bs = [['CN[C:1]N', [6]], ['[C:1]O', []]]
    key = classify_co2(ops, bs)
    assert key[2] == 'ring_first'
    assert key[3] == 'small'   # C,O = 2 heavy atoms
    assert key[4] is False


# ---- H2O classifiers ----

def test_h2o_gain_h_first():
    ops = _co2_ops([[('form', 'H-O', 1, True, False)], [('break', 'Cl-O', 1, True, False)]])
    assert classify_h2o(ops) == ('H2O', 'gain_H_first')

def test_h2o_lose_cl_first():
    ops = _co2_ops([[('break', 'Cl-O', 1, True, False)], [('form', 'H-O', 1, True, False)]])
    assert classify_h2o(ops) == ('H2O', 'lose_Cl_first')

def test_h2o_gain_c_first():
    ops = _co2_ops([[('form', 'C-O', 1, True, False)], [('form', 'H-O', 1, True, False)]])
    assert classify_h2o(ops) == ('H2O', 'gain_C_first')


# ---- HCl classifiers ----

def test_hcl_ho_donor():
    ops = _co2_ops([[('break', 'Cl-O', 1, True, False)], [('break', 'H-O', 1, False, False)], [('form', 'Cl-H', 1, True, False)]])
    assert classify_hcl(ops) == ('HCl', 'H-O')

def test_hcl_ch_donor():
    ops = _co2_ops([[('break', 'C-H', 1, False, False)], [('form', 'Cl-H', 1, True, False)]])
    assert classify_hcl(ops) == ('HCl', 'C-H')

def test_hcl_direct():
    ops = _co2_ops([[('break', 'Cl-O', 1, True, False)], [('form', 'Cl-H', 1, True, False)]])
    assert classify_hcl(ops) == ('HCl', 'direct')


# ---- N2 classifiers ----

def test_n2_direct():
    ops = _co2_ops([[('break', 'C-N', 1, True, False)], [('form', 'N-N', 1, True, False)]])
    assert classify_n2(ops) == ('N2', 'direct')

def test_n2_with_failed():
    ops = _co2_ops([
        [('form', 'N-N', 1, True, False)],
        [('break', 'N-N', 1, True, False)],
        [('form', 'N-N', 1, True, False)],
    ])
    assert classify_n2(ops) == ('N2', 'with_failed')


# ---- labels ----

def test_co2_label_zh():
    key = ('CO2', 'C-N', 'ring_first', 'large', True)
    label = pathway_label(key)
    assert '断C-N环键' in label
    assert '先断环' in label
    assert '≥5重原子' in label
    assert '环内' in label

def test_h2o_label():
    assert 'H' in pathway_label(('H2O', 'gain_H_first'))

def test_en_label():
    key = ('CO2', 'C-C', 'oxy_first', 'medium', False)
    label = pathway_label_en(key)
    assert 'C-C' in label
    assert 'oxy first' in label
    assert '3-4' in label
    assert 'acyclic' in label


# ---- full record classification ----

def test_classify_mainline_co2():
    record = {
        'key': {
            'material': 'DAP-2', 'product': 'CO2',
            'operators': [
                {'changes': [['break', 'C-N', 1, True, True]], 'hflows': []},
                {'changes': [['form', 'C-O', 1, True, False]], 'hflows': []},
            ],
            'before_states': [['[H]C(N)[C:1]([H])NC', [7]], ['[H][C:1]N', []]],
        },
        'final_molecules': 3,
        'mainline': 'Mtest',
        'members': [],
    }
    key, n = classify_mainline(record)
    assert n == 3
    assert key[0] == 'CO2'
    assert key[1] == 'C-N'


# ---- integration: classify real mainlines if available ----

_MAINLINES = 'data/traj2report/chemical/mainlines.jsonl'

@pytest.fixture
def mainlines_path():
    from pathlib import Path
    p = Path(_MAINLINES)
    if not p.exists():
        pytest.skip('mainlines.jsonl not available')
    return p

def test_all_members_classified(mainlines_path):
    """Every member must be classified into exactly one pathway."""
    from scripts._lib.traj2report.coarse import classify_all
    data = classify_all(mainlines_path)
    total = sum(b['count'] for fam in data.values() for b in fam.values())
    assert total == 11877

def test_pathway_count(mainlines_path):
    """Cross-material unique pathway count should be 45."""
    from scripts._lib.traj2report.coarse import classify_all
    data = classify_all(mainlines_path)
    keys_per_product = {}
    for (mat, prod), fam in data.items():
        keys_per_product.setdefault(prod, set()).update(fam.keys())
    total = sum(len(v) for v in keys_per_product.values())
    assert total == 45, f'Expected 45 pathways, got {total}'

def test_product_pathway_counts(mainlines_path):
    """Check per-product pathway counts."""
    from scripts._lib.traj2report.coarse import classify_all
    data = classify_all(mainlines_path)
    keys_per_product = {}
    for (mat, prod), fam in data.items():
        keys_per_product.setdefault(prod, set()).update(fam.keys())
    assert len(keys_per_product.get('CO2', set())) == 33
    assert len(keys_per_product.get('H2O', set())) == 5
    assert len(keys_per_product.get('HCl', set())) == 5
    assert len(keys_per_product.get('N2', set())) == 2
