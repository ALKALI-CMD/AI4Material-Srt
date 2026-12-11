"""Independent physical checks of the relaxation/acceptance pipeline."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.lj import LennardJones
from ase.calculators.singlepoint import SinglePointCalculator

from relax_physical_structures import SETTINGS, assess, guard_geometry, relax_one


def test_lj_fcc_recovers_analytic_pair_minimum_under_cell_relaxation(tmp_path):
    sigma = 3.4
    a = np.sqrt(2)*2**(1/6)*sigma
    atoms = bulk('Ar','fcc',a=a,cubic=True).repeat((2,2,2))
    target_volume = atoms.get_volume()
    atoms.set_cell(atoms.cell*1.04,scale_atoms=True)
    atoms.rattle(stdev=.015,seed=7)
    # Cutoff includes exactly twelve nearest neighbours at the known minimum.
    atoms.calc = LennardJones(sigma=sigma,epsilon=.01,rc=4.5)
    settings = dict(SETTINGS, optimizer_fmax_eV_per_A=1e-6,
                    atomic_force_limit_eV_per_A=2e-6, stress_component_limit_GPa=1e-5)
    result = relax_one(atoms,tmp_path/'analytic_fcc',settings)
    assert result['accepted'], result
    assert abs(atoms.get_volume()/target_volume-1)<2e-5
    assert result['energy_change_eV_per_atom']<0
    assert len(result['artifacts_sha256'])>=5


def test_acceptance_requires_stress_even_when_atomic_forces_vanish():
    from ase import units
    atoms = Atoms('Ar',cell=[5,5,5],positions=[[0,0,0]],pbc=True)
    atoms.calc = SinglePointCalculator(atoms,energy=0.,forces=np.zeros((1,3)),
                                       stress=np.array([.1,.1,.1,0,0,0])*units.GPa)
    result = assess(atoms,SETTINGS)
    assert result['force_max_eV_per_A']==0
    assert not result['thresholds_passed']
    assert result['stress_max_component_GPa']==pytest.approx(.1)


def test_guard_detects_collision_across_periodic_boundary():
    atoms = Atoms('Ar2',cell=[5,5,5],positions=[[.1,0,0],[4.9,0,0]],pbc=True)
    with pytest.raises(ValueError,match='periodic atom separation'):
        guard_geometry(atoms,atoms.get_volume(),SETTINGS)
