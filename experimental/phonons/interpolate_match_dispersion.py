"""Interpolate saved ASR-corrected force constants without recomputing forces."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
import matched_phonon_core as core
from matched_dispersion_path import reciprocal_path

def interpolate(atoms,repeats,distance,geometry,arrays,intervals=40):
    ph,mapping=core.build(atoms,repeats,distance)
    if mapping!=geometry:raise ValueError('Reference geometry, masses, spin identity or ordering changed')
    fc=np.asarray(arrays['asr_compact_force_constants'])
    if fc.shape!=(len(atoms),len(ph.supercell),3,3) or not np.isfinite(fc).all():
        raise ValueError('Invalid saved force constants')
    if np.max(abs(fc.sum(axis=1)))>1e-8:raise ValueError('Saved ASR residual exceeds threshold')
    np.testing.assert_array_equal(arrays['displacements_atom_index'],[r['number'] for r in ph.dataset['first_atoms']])
    np.testing.assert_allclose(arrays['displacements_A'],[r['displacement'] for r in ph.dataset['first_atoms']],rtol=0,atol=1e-12)
    ph.force_constants=fc.copy()
    original=ph.run_qpoints(arrays['qpoints'],with_eigenvectors=True)
    replay_f=original.frequencies.copy();replay_v=original.eigenvectors.copy()
    np.testing.assert_allclose(replay_f,arrays['frequencies_THz'],rtol=0,atol=1e-7)
    comparison=core.mode_comparison(replay_f,replay_v,arrays['frequencies_THz'],arrays['eigenvectors'])
    minimum=min(min(g['principal_squared_overlaps']) for q in comparison['per_q'] for g in q['subspaces'])
    if minimum<1-1e-8:raise ValueError('Saved eigenspace replay differs')
    path=reciprocal_path(atoms.cell.array,intervals)
    modes=ph.run_qpoints(path['q_fractional'],with_eigenvectors=True)
    return dict(**path,frequencies_THz=modes.frequencies.copy(),eigenvectors=modes.eigenvectors.copy())
