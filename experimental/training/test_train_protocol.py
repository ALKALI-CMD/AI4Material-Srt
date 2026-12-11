import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import unittest
from train_magnetic_mace import train_scales, verify_splits


class TrainingProtocolChecks(unittest.TestCase):
    def test_group_leakage_fails_before_model_loading(self):
        def row(identity):
            return dict(formula='CsPbI3', material_id=identity, task_id=identity, geometry_id=identity)
        rows = {name:[row(name)] for name in ['train','validation','test']}
        verify_splits(rows,['CsPbI3'])
        rows['test'][0]['task_id'] = 'train'
        with self.assertRaises(ValueError):
            verify_splits(rows,['CsPbI3'])

    def test_missing_material_is_not_silently_dropped(self):
        with self.assertRaises(ValueError):
            verify_splits(dict(train=[],validation=[],test=[]),['SrMnO3','LaMnO3','CsPbI3'])

    def test_scaling_uses_within_formula_energy_variation(self):
        def row(formula,energy):
            return dict(formula=formula,raw_energy_per_atom_eV=energy,forces_eV_per_A=[[0.,0.,0.]],
                        stress_GPa=None,magnetic_magnitude_muB=[None],magnetic_mask=[False])
        rows = [row('SrMnO3',-101.),row('SrMnO3',-99.),row('CsPbI3',-11.),row('CsPbI3',-9.)]
        scales = train_scales(rows)
        self.assertAlmostEqual(scales['energy'],1.)
        self.assertEqual(scales['magnetic'],.1)


if __name__=='__main__':
    unittest.main()
