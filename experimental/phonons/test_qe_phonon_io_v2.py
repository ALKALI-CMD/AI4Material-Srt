import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
import pytest
from ase.neighborlist import neighbor_list
from validate_qe_phonon_io_v2 import magnetic_fixture


@pytest.mark.parametrize('system',['SrMnO3','LaMnO3','CsPbI3_black'])
def test_reduced_fixture_preserves_periodic_spin_pattern_and_translated_displacements(system):
    # Use an exact cubic chemical cell, matching the actual input fixture.
    from ase import Atoms
    chemical=Atoms('CsPbI3' if system=='CsPbI3_black' else system,cell=np.eye(3)*4,pbc=True,
        scaled_positions=[[.5,.5,.5],[0,0,0],[.5,0,0],[0,.5,0],[0,0,.5]])
    full=chemical.repeat((2,2,2));full.set_initial_magnetic_moments(np.zeros(len(full)))
    result=magnetic_fixture(full,system);moments=result.get_initial_magnetic_moments()
    assert len(result)==(5 if system=='CsPbI3_black' else 10)
    assert abs(moments.sum())<1e-12
    if system!='CsPbI3_black':
        mn=result[np.where(result.numbers==25)[0]]
        i,j,d=neighbor_list('ijD',mn,4.01)
        assert len(i)==12
        for left,right,vector in zip(i,j,d):
            same_z=abs(vector[2])<1e-8
            expected=1 if system=='LaMnO3' and same_z else -1
            assert np.sign(mn.get_initial_magnetic_moments()[left]*mn.get_initial_magnetic_moments()[right])==expected
    fractional=result.positions/4;basis=fractional-np.floor(fractional+1e-9)
    displaced=np.isclose(basis[:,0],.5)&np.isclose(basis[:,2],0)
    np.testing.assert_allclose(basis[displaced,1],.023/4,rtol=0,atol=1e-12)
