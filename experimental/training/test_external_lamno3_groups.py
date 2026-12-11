import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import unittest
from evaluate_external_lamno3 import compare


class SeparateReferenceTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(frame_id='test:2', source_group='U-3p5_AFM', configuration_number=2,
                        volume_per_atom_A3=12., raw_energy_per_atom_eV=-8.,
                        forces_eV_per_A=[[0., 0., 0.]], stress_GPa=[[0., 0., 0.]]*3)
        self.prediction = dict(energy_eV_per_atom=-3., forces_eV_per_A=[[0., 0., 0.]],
                               stress_GPa=[[0., 0., 0.]]*3)

    def test_cannot_use_a_different_magnetic_surface_as_reference(self):
        for wrong_group in ['U-3p5_FM', 'U-2_AFM']:
            with self.assertRaisesRegex(ValueError, 'same U/spin'):
                compare(self.prediction, self.row, -4.,
                        dict(source_group=wrong_group, raw_energy_per_atom_eV=-9.))

    def test_independent_reference_zeros_cancel_without_fitting_evaluation(self):
        anchor = dict(source_group='U-3p5_AFM', raw_energy_per_atom_eV=-9.5)
        first = compare(self.prediction, self.row, -4., anchor)
        shifted = compare(dict(self.prediction, energy_eV_per_atom=97.),
                          dict(self.row, raw_energy_per_atom_eV=992.), 96.,
                          dict(anchor, raw_energy_per_atom_eV=990.5))
        self.assertEqual(first['relative_energy_error_eV_per_atom'], -.5)
        self.assertEqual(first['errors'], shifted['errors'])


if __name__ == '__main__':
    unittest.main()
