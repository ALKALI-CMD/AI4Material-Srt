import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.lj import LennardJones
import matched_phonon_core as core
from interpolate_matched_dispersion import interpolate

def test_saved_force_constants_replay_and_identity_rejection():
    atoms=bulk('Ar','fcc',a=5.3);ph,mapping=core.build(atoms,[2,2,2],.002)
    def forces(cell):
        a=core.ase_supercell(cell);a.calc=LennardJones(epsilon=.0103,sigma=3.4,rc=8.);return a.get_forces()
    baseline=forces(ph.supercell)
    panel=np.array([forces(a) for a in ph.supercells_with_displacements])
    arrays,_=core.reconstruct(ph,panel,baseline)
    result=interpolate(atoms,[2,2,2],.002,mapping,arrays,intervals=2)
    assert result['frequencies_THz'].shape==(11,3)
    assert np.isfinite(result['eigenvectors']).all()
    altered=atoms.copy();altered.set_masses(atoms.get_masses()*1.01)
    with pytest.raises(ValueError):interpolate(altered,[2,2,2],.002,mapping,arrays)
    with pytest.raises(AssertionError):interpolate(atoms,[2,2,2],.003,mapping,arrays)
