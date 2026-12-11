"""Commensurate real displacement directions using Phonopy's phase convention."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np


def mode_direction(ph, qpoint, band, repeats):
    q = np.asarray(qpoint, dtype=float)
    repeats = np.asarray(repeats, dtype=int)
    if q.shape != (3,) or repeats.shape != (3,) or np.any(repeats <= 0):
        raise ValueError('Expected finite q and positive diagonal repeats')
    if not np.isfinite(q).all() or not np.allclose(q*repeats, np.rint(q*repeats), atol=1e-12, rtol=0):
        raise ValueError('Wave vector is not commensurate with the requested cell')
    modes = ph.run_qpoints([q], with_eigenvectors=True, with_dynamical_matrices=True)
    f = float(modes.frequencies[0, band])
    eigenvector = modes.eigenvectors[0, :, band]
    eigenvalue = float(np.sign(f)*(f/ph.unit_conversion_factor)**2)
    residual = float(np.linalg.norm(modes.dynamical_matrices[0]@eigenvector-eigenvalue*eigenvector))
    if residual > 1e-9:
        raise ValueError('Dynamical matrix eigenvector/frequency replay failed')
    modulation = ph.run_modulations(dimension=repeats.tolist(), phonon_modes=[[q.tolist(), int(band), 1., 0.]])
    complex_pattern = modulation.modulations[0]
    scale = float(np.linalg.norm(complex_pattern.real, axis=1).max())
    imaginary_ratio = float(abs(complex_pattern.imag).max()/scale)
    if not scale > 0 or imaginary_ratio > 1e-8:
        raise ValueError('This helper requires a real commensurate standing mode')
    direction = complex_pattern.real/scale
    cell = modulation.supercell
    # Independent geometric atom mapping and Bloch-phase replay. Do not assume
    # ASE repeat ordering agrees with Phonopy's ordering.
    fractional = cell.positions@np.linalg.inv(ph.primitive.cell)
    primitive = ph.primitive.scaled_positions
    mapped = []
    translations = []
    for symbol, position in zip(cell.symbols, fractional):
        delta = position[None, :]-primitive
        candidates = [i for i,d in enumerate(delta)
                      if ph.primitive.symbols[i] == symbol and np.max(abs(d-np.rint(d))) < 1e-8]
        if len(candidates) != 1:
            raise ValueError('Nonunique primitive-atom mapping')
        mapped.append(candidates[0]); translations.append(np.rint(delta[candidates[0]]).astype(int))
    manual = eigenvector.reshape(-1, 3)[mapped]*np.exp(2j*np.pi*(fractional@q))[:,None]/np.sqrt(cell.masses)[:,None]
    largest = manual.ravel()[np.argmax(abs(manual))]
    manual /= largest/abs(largest)
    manual = manual.real/np.linalg.norm(manual.real, axis=1).max()
    np.testing.assert_allclose(manual, direction, atol=1e-8, rtol=0)
    effective_mass = float(np.sum(np.asarray(cell.masses)[:,None]*direction**2))
    return cell, direction, dict(qpoint=q.tolist(), band=int(band), repeats=repeats.tolist(),
              frequency_THz=f, eigenvalue_eV_per_A2_per_amu=eigenvalue,
              effective_mass_amu=effective_mass, predicted_curvature_eV_per_A2=eigenvalue*effective_mass,
              eigen_residual=residual, imaginary_relative_residual=imaginary_ratio,
              geometric_phase_replay_passed=True, primitive_atom_indices=mapped,
              primitive_cell_translations=np.asarray(translations).tolist(),
              coordinate='Q in angstrom; max atomic displacement equals abs(Q).')
