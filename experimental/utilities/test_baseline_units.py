import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import unittest
import json
import numpy as np
from ase import Atoms, units
from ase.calculators.singlepoint import SinglePointCalculator
from evaluate_frozen_baselines import errors


class BaselineUnitsChecks(unittest.TestCase):
    def test_total_energy_stress_and_mask_are_consistent(self):
        atoms = Atoms('H2',cell=[3,3,3],pbc=True)
        atoms.calc = SinglePointCalculator(atoms,energy=-8.,forces=np.zeros((2,3)),
            stress=np.array([2.,2.,2.,0.,0.,0.])*units.GPa,magmoms=np.array([-3.,99.]))
        record = dict(energy_per_atom_eV=-4.,forces_eV_per_A=[[0.,0.,0.]]*2,
            raw_energy_per_atom_eV=-3.,
            stress_GPa=np.eye(3).tolist(),magnetic_mask=[True,False],
            magnetic_magnitude_muB=[3.,None])
        result = errors(record,atoms,magnetic=True)
        self.assertEqual(result['energy_eV_per_atom'],0.)
        self.assertEqual(result['forces_eV_per_A'],0.)
        self.assertAlmostEqual(result['stress_GPa'],1./3.)
        self.assertEqual(result['magnetic_muB'],0.)
        self.assertIsInstance(result['energy_eV_per_atom'],float)
        json.dumps(result,allow_nan=False)
        self.assertEqual(errors(record,atoms,energy_reference='raw_vasp')['energy_eV_per_atom'],1.)


if __name__=='__main__':
    unittest.main()
