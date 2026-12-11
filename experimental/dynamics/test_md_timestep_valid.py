"""Analytic oscillator energy check and reproducible physical initialization."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
from ase import Atoms,units
from ase.calculators.calculator import Calculator,all_changes
from md_timestep_validation import initialize_momenta,integrate


class PairSpring(Calculator):
    implemented_properties=['energy','forces']
    def calculate(self,atoms=None,properties=['energy'],system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        displacement=atoms.positions[1]-atoms.positions[0]-np.array([4.,0,0]);force=4*displacement
        self.results=dict(energy=float(2*np.dot(displacement,displacement)),forces=np.array([force,-force]))


def test_verlet_second_order_energy_error_and_exact_duration(tmp_path):
    errors=[]
    for dt in [1.,.5]:
        atoms=Atoms('Ar2',positions=[[0,0,0],[4.2,0,0]],cell=np.eye(3)*20,pbc=True);atoms.set_momenta(np.zeros((2,3)));atoms.calc=PairSpring()
        result=integrate(atoms,dt,.1,tmp_path/str(dt))
        assert result['integrator_finished'] and result['steps_completed']==int(100/dt)
        values=np.load(tmp_path/str(dt)/'trajectory.npz');np.testing.assert_allclose(values['time_ps'][-1],.1,rtol=0,atol=1e-12)
        # Two equal masses with harmonic relative motion: omega^2=2k/m.
        omega=np.sqrt(8/atoms.get_masses()[0]);t=100*units.fs
        exact=.2*np.cos(omega*t)
        assert abs(atoms.positions[1,0]-atoms.positions[0,0]-4-exact)<.001
        errors.append(result['energy_range_eV_per_atom'])
    assert 3.5<errors[0]/errors[1]<4.5


def test_common_velocity_state_has_zero_momentum_and_correct_temperature():
    atoms=Atoms('SrMnO3',positions=np.arange(15).reshape(5,3));other=atoms.copy()
    initialize_momenta(atoms,1000,92701);initialize_momenta(other,1000,92701)
    np.testing.assert_array_equal(atoms.get_momenta(),other.get_momenta())
    np.testing.assert_allclose(atoms.get_momenta().sum(axis=0),0,atol=1e-13,rtol=0)
    assert abs(2*atoms.get_kinetic_energy()/((3*len(atoms)-3)*units.kB)-1000)<1e-10
