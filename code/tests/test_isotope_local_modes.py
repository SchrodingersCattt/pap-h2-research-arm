import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _lib.isotope_local_modes import central_hessian, harmonic_wavenumbers, reactant_quantum_classical_factor


def test_central_forces_recover_coupled_hessian():
    hessian = np.array([[3.0, -0.4], [-0.4, 5.0]])
    displacement = 0.01
    plus = -displacement * hessian.T
    minus = displacement * hessian.T
    assert np.allclose(central_hessian(plus, minus, displacement), hessian)


def test_heavier_hydrogen_shifts_harmonic_frequencies_and_reactant_factor():
    hessian = np.diag([2.0] * 3 + [20.0] * 3 + [3.0] * 3)
    h = harmonic_wavenumbers(hessian, [14.007, 1.008, 15.999])
    d = harmonic_wavenumbers(hessian, [14.007, 2.014, 15.999])
    assert h[-1] / d[-1] == pytest.approx(np.sqrt(2.014 / 1.008))
    assert reactant_quantum_classical_factor(h, d, 650) > 1
    with pytest.raises(ValueError, match="positive real"):
        reactant_quantum_classical_factor(np.array([-1.0]), np.array([1.0]), 650)
