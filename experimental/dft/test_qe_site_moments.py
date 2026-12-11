import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import unittest
from prepare_external_srmno3 import site_moments


class QuantumEspressoMomentTests(unittest.TestCase):
    def test_constraint_column_is_not_a_magnetic_label(self):
        lines=['atom: 1 charge: 11.6764 magn: 2.2032 constr: 0.0000',
               'atom: 2 charge: 11.6764 magn: -2.2032 constr: 0.0000']
        self.assertEqual(site_moments(lines,2),[2.2032,-2.2032])

    def test_missing_or_reordered_sites_are_rejected(self):
        for lines in [['atom: 2 charge: 11.0 magn: 2.0 constr: 0.0'],
                      ['atom: 1 charge: 11.0 constr: 0.0']]:
            with self.assertRaises(ValueError):
                site_moments(lines,1)


if __name__ == '__main__':
    unittest.main()
