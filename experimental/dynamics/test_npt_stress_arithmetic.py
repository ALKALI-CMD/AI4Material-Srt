import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import unittest
import numpy as np
from ase import Atoms,units
from ase.calculators.calculator import Calculator,all_changes
from npt_stress_arithmetic import check_stress


class FixedStress(Calculator):
    implemented_properties=['stress']
    def __init__(self,value):super().__init__();self.value=value
    def calculate(self,atoms=None,properties=None,system_changes=all_changes):
        super().calculate(atoms,properties,system_changes);self.results={'stress':self.value.copy()}


class StressArithmeticTests(unittest.TestCase):
    def fixture(self,dtype):
        rng=np.random.default_rng(80317);virial=[];total=[];pressure=[];momenta=[];cells=[]
        for _ in range(25):
            atoms=Atoms('HMnO',positions=[[0,0,0],[1,1,1],[2,2,2]],cell=np.diag([5.1,5.3,5.7]),pbc=True)
            atoms.set_momenta(rng.normal(size=(3,3)))
            atoms.calc=FixedStress(rng.normal(scale=.003,size=6).astype(dtype))
            virial.append(atoms.get_stress(voigt=False)/units.GPa)
            t=atoms.get_stress(voigt=False,include_ideal_gas=True)/units.GPa
            total.append(t);pressure.append(-np.trace(t)/3)
            momenta.append(atoms.get_momenta());cells.append(atoms.cell.array.copy())
        return [np.asarray(x) for x in [virial,total,pressure,momenta]],atoms.get_masses(),np.asarray(cells)

    def test_actual_ase_float32_and_float64_arithmetic(self):
        for dtype in [np.float32,np.float64]:
            values,masses,cells=self.fixture(dtype)
            result=check_stress(*values[:3],values[3],masses,cells)
            self.assertEqual(result['dtype'],np.dtype(dtype).name)
            if dtype==np.float32:self.assertGreater(result['maximum_float64_bookkeeping_difference_GPa'],1e-10)

    def test_corrupted_stress_sign_and_units_are_rejected(self):
        values,masses,cells=self.fixture(np.float32)
        for wrong in [values[1]*10,2*values[0]-values[1]]:
            with self.assertRaises(ValueError):check_stress(values[0],wrong,values[2],values[3],masses,cells)
        wrong=values[1].copy();wrong[0,0,0]+=.001
        with self.assertRaises(ValueError):check_stress(values[0],wrong,values[2],values[3],masses,cells)

    def test_wrong_pressure_is_rejected(self):
        values,masses,cells=self.fixture(np.float32)
        with self.assertRaises(AssertionError):check_stress(values[0],values[1],values[2]*10,values[3],masses,cells)


if __name__=='__main__':unittest.main()
