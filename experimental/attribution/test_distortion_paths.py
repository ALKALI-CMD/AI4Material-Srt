import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
import pytest
from ase.calculators.calculator import Calculator,all_changes
from distortion_paths import make_path,integrate_path,MODES
from perovskite_geometry import make_reference,analyze


@pytest.mark.parametrize('mode',MODES)
def test_displacement_derivative_and_integrated_energy(mode):
    atoms,tangent=make_path('LaMnO3',64.,mode,0.)
    origin=atoms.positions.copy()
    class Harmonic(Calculator):
        implemented_properties=['energy','forces']
        def calculate(self,atoms=None,properties=['energy'],system_changes=all_changes):
            super().calculate(atoms,properties,system_changes)
            d=atoms.positions-origin
            self.results={'energy':float(.5*2.7*np.sum(d*d)),'forces':-2.7*d}
    amplitude=.3 if mode=='Q2_xy' else 8.
    endpoint,derivative=make_path('LaMnO3',64.,mode,amplitude)
    np.testing.assert_allclose(endpoint.positions-origin,tangent*amplitude,atol=1e-14)
    endpoint.calc=Harmonic()
    result=integrate_path(endpoint.calc,'LaMnO3',64.,mode,amplitude,4)
    assert result.sum()==pytest.approx(endpoint.get_potential_energy(),abs=1e-12)
    assert np.max(abs(result[np.array(endpoint.get_chemical_symbols())!='O']))==0.


def test_Q2_parameter_matches_measured_bond_mode():
    reference,_=make_path('LaMnO3',64.,'Q2_xy',0.)
    atoms,_=make_path('LaMnO3',64.,'Q2_xy',.3)
    measured=analyze(atoms,make_reference(reference,'Mn','O'))
    assert measured['mean_JT_amplitude_A']==pytest.approx(.3)
    assert measured['mean_rotation_magnitude_degrees']<1e-10
