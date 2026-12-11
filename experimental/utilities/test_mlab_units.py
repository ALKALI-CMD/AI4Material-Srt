import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import unittest
from prepare_external_lamno3 import stress_tensor, numeric_matrix, parse_database, incar_settings


class MLABConversionTests(unittest.TestCase):
    def test_asymmetric_voigt_components_have_correct_order_and_sign(self):
        self.assertEqual(stress_tensor([10,20,30],[4,5,6]),
                         [[-1.,-.4,-.6000000000000001],[-.4,-2.,-.5],[-.6000000000000001,-.5,-3.]])

    def test_truncated_force_block_is_rejected(self):
        block=['Forces (eV ang.^-1)','---','1 2 3','===']
        with self.assertRaises(ValueError):numeric_matrix(block,'Forces (eV ang.^-1)',2,3)
        self.assertEqual(numeric_matrix(['value','---','1D+00 2D-01 3','==='],'value',1,3),[[1.,.2,3.]])

    def test_incar_comments_are_not_magnetic_targets(self):
        settings=incar_settings('ISPIN=2; MAGMOM=8*0 8*5 24*0 # initial condition\nLDAUU=0 3.5 0 ! U values')
        self.assertEqual(settings['MAGMOM'],'8*0 8*5 24*0')
        self.assertEqual(settings['LDAUU'],'0 3.5 0')
        self.assertEqual(settings['ISPIN'],'2')


if __name__=='__main__':unittest.main()
