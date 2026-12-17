"""Finite-difference and harmonic helpers for a frozen-environment subspace."""
from __future__ import annotations

import numpy as np
from scipy import constants


def central_hessian(plus_forces, minus_forces, displacement_A):
    """Return Cartesian Hessian, with one force vector per displacement coordinate."""
    plus, minus = np.asarray(plus_forces, dtype=float), np.asarray(minus_forces, dtype=float)
    if (plus.ndim != 2 or plus.shape != minus.shape or plus.shape[0] != plus.shape[1] or
            not np.isfinite(plus).all() or not np.isfinite(minus).all() or displacement_A <= 0):
        raise ValueError("force arrays must be finite matching square arrays and displacement positive")
    return -(plus - minus).T / (2.0 * float(displacement_A))


def harmonic_wavenumbers(hessian_eV_A2, atom_masses_u):
    matrix = np.asarray(hessian_eV_A2, dtype=float)
    masses = np.repeat(np.asarray(atom_masses_u, dtype=float), 3)
    if matrix.shape != (len(masses), len(masses)) or not np.isfinite(matrix).all() or (masses <= 0).any():
        raise ValueError("Hessian and positive atom masses must have matching finite dimensions")
    weighted = (matrix + matrix.T) / 2.0 / np.sqrt(np.outer(masses, masses))
    eigenvalues = np.linalg.eigvalsh(weighted)
    scale = np.sqrt(constants.electron_volt * 1e20 / constants.atomic_mass) / (2 * np.pi * constants.c * 100)
    return np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * scale


def reactant_quantum_classical_factor(h_wavenumbers, d_wavenumbers, temperature_K):
    """Reactant-only harmonic factor; it is not an isotope KIE without a TS."""
    h, d = np.asarray(h_wavenumbers, dtype=float), np.asarray(d_wavenumbers, dtype=float)
    if (h.shape != d.shape or not np.isfinite(h).all() or not np.isfinite(d).all() or
            (h <= 0).any() or (d <= 0).any() or temperature_K <= 0):
        raise ValueError("positive real frequencies and temperature are required")
    x_h = constants.h * constants.c * 100 * h / (constants.k * temperature_K)
    x_d = constants.h * constants.c * 100 * d / (constants.k * temperature_K)
    return float(np.exp(np.log(np.sinh(x_h / 2) / (x_h / 2)).sum() -
                        np.log(np.sinh(x_d / 2) / (x_d / 2)).sum()))
