"""Independent MTK physics and exact checkpoint continuation checks."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
from ase import units
from ase.build import bulk
from ase.calculators.lj import LennardJones

from npt_heating_cooling import (SETTINGS, capture_state, initialize_momenta,
    integrate_stage, make_dynamics, restore_state)


def argon():
    atoms = bulk('Ar', 'fcc', a=5.35, cubic=True).repeat((2,2,2))
    atoms.calc = LennardJones(epsilon=.0103, sigma=3.4, rc=8., smooth=True, ro=6.)
    initialize_momenta(atoms, 30., 741)
    return atoms


def test_mtk_extended_energy_step_halving():
    errors = []
    for dt in [2., 1.]:
        atoms = argon()
        settings = dict(SETTINGS, timestep_fs=dt)
        dyn = make_dynamics(atoms, 30., settings)
        energies = [dyn.get_conserved_energy()]
        dyn.attach(lambda: energies.append(dyn.get_conserved_energy()), interval=1)
        dyn.run(int(400/dt))
        errors.append(float(np.ptp(energies)/len(atoms)))
        assert errors[-1] < 1e-5
    assert 3.2 < errors[0]/errors[1] < 4.8


def test_positive_external_pressure_contracts_cell():
    volumes = []
    for pressure in [-.5, .5]:
        atoms = argon()
        dyn = make_dynamics(atoms, 30., dict(SETTINGS, pressure_GPa=pressure))
        dyn.run(30)
        volumes.append(atoms.get_volume())
    assert volumes[1] < volumes[0]


def test_full_mtk_checkpoint_matches_uninterrupted_dynamics(tmp_path):
    first = argon()
    uninterrupted = make_dynamics(first, 30., SETTINGS)
    uninterrupted.run(21)
    state = capture_state(uninterrupted)
    resumed_atoms = argon()
    resumed = make_dynamics(resumed_atoms, 30., SETTINGS)
    restore_state(resumed, state)
    uninterrupted.run(27)
    resumed.run(27)
    for key, value in capture_state(uninterrupted).items():
        np.testing.assert_allclose(value, capture_state(resumed)[key], atol=2e-12, rtol=1e-12)
    assert abs(uninterrupted.get_conserved_energy()-resumed.get_conserved_energy()) < 1e-11


def test_committed_trajectory_recovery_and_temperature_boundary(tmp_path):
    settings = dict(SETTINGS, checkpoint_interval_fs=20., sample_interval_fs=5.)
    stage = dict(index=0, direction='heating',temperature_K=30.,duration_ps=.08,equilibration_ps=.02)
    atoms = argon()
    initial_volume = atoms.get_volume()
    identity = dict(test='physical continuation')
    interrupted = integrate_stage(atoms,tmp_path/'split',stage,settings,initial_volume,identity,chunk_limit=1)
    assert interrupted['steps_completed']==20
    restarted = argon()
    completed = integrate_stage(restarted,tmp_path/'split',stage,settings,initial_volume,identity)
    whole = argon()
    integrate_stage(whole,tmp_path/'whole',stage,settings,initial_volume,identity)
    np.testing.assert_allclose(restarted.positions,whole.positions,rtol=0,atol=2e-12)
    np.testing.assert_allclose(restarted.cell.array,whole.cell.array,rtol=0,atol=2e-12)
    np.testing.assert_allclose(restarted.get_momenta(),whole.get_momenta(),rtol=0,atol=2e-12)
    assert completed['numerical_energy_check_passed']
    # Loading a completed plateau must restore its terminal state before the
    # next temperature, rather than silently beginning from the source cell.
    replay = argon()
    integrate_stage(replay,tmp_path/'split',stage,settings,initial_volume,identity)
    np.testing.assert_array_equal(replay.positions,restarted.positions)
    next_dyn = make_dynamics(replay,60.,settings)
    np.testing.assert_array_equal(next_dyn._p,restarted.get_momenta())
    np.testing.assert_array_equal(next_dyn._h,restarted.cell.array)
    assert np.all(next_dyn._thermostat._eta==0) and np.all(next_dyn._p_g==0)
