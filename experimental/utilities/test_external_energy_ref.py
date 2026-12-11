import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import math
import unittest
from evaluate_external_cspbi3 import relative_energy_error


class EnergyReferenceTests(unittest.TestCase):
    def test_independent_model_and_dft_energy_zeros_cancel(self):
        baseline=relative_energy_error(-3.,-4.,-20.,-21.5)
        shifted=relative_energy_error(-3.+100.,-4.+100.,-20.-1000.,-21.5-1000.)
        self.assertEqual(baseline,-.5)
        self.assertEqual(shifted,baseline)

    def test_no_mean_offset_is_fitted_over_evaluation_structures(self):
        reference_model,reference_dft=-4.,-5.
        errors=[relative_energy_error(e,reference_model,t,reference_dft) for e,t in [(-3.,-4.5),(-2.,-3.5)]]
        self.assertEqual(errors,[.5,.5])
        with self.assertRaises(ValueError):
            relative_energy_error(float('nan'),reference_model,-4.,reference_dft)


if __name__=='__main__':
    unittest.main()
