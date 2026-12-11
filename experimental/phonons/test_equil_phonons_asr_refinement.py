"""Retain independent dispersion checks; reproduce the actual failed ASR case."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
import test_equilibrium_phonons as analytic_tests
import equilibrium_phonons as core
from equilibrium_phonons_asr_refinement import reconstruct,PARENT


def test_refined_projection_retains_analytic_dispersion(monkeypatch):
    monkeypatch.setattr(analytic_tests,'reconstruct',reconstruct)
    analytic_tests.test_compact_no_symmetry_dispersion_matches_analytic_fcc()
    analytic_tests.test_actual_multisite_cell_not_reduced_and_baseline_cancels()


def test_saved_real_cell_compact_full_and_acoustic_sum_rule():
    folder=PARENT/'SrMnO3__frozen_mace/size0_d005'
    saved=core.read(folder/'progress.json');case=saved['identity']['case']
    atoms=core.load_atoms(core.SOURCE/'SrMnO3__frozen_mace__rattled/final_structure.json')
    for name,digest in saved['force_files'].items():assert core.sha(folder/(name+'.npy'))==digest
    baseline=np.load(folder/'baseline.npy');forces=np.array([np.load(folder/f'displaced_{i:04d}.npy') for i in range(240)])
    compact=core.build(atoms,case);raw,corrected=reconstruct(compact,forces,baseline)
    assert abs(corrected.sum(axis=1)).max()<1e-8
    old=core.build(atoms,case);old.force_constants=raw.copy();old.symmetrize_force_constants(level=1,show_drift=False)
    assert abs(old.force_constants.sum(axis=1)).max()>1e-8
    full=core.build(atoms,case);reconstruct(full,forces,baseline,full=True)
    q=np.array([[0,0,0],[.2,.1,.3],[.5,0,0]])
    np.testing.assert_allclose(compact.run_qpoints(q).frequencies,full.run_qpoints(q).frequencies,rtol=0,atol=2e-5)
