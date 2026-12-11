import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import unittest

from prepare_training_data import grouped_split, normalize


class DataChecks(unittest.TestCase):
    def fixture(self):
        return dict(formula='SrMnO3', material_id='mp-1', task_id='task-1', frame_id='task-1-0-1',
                    raw=dict(structure=dict(lattice=dict(matrix=[[1,0,0],[0,1,0],[0,0,1]]),
                        sites=[dict(species=[dict(element='Sr',occu=1)],abc=[0,0,0])]),
                        energy_per_atom=-3.,uncorrected_total_energy=-2.,corrected_total_energy=-3.,force=[[0.,0.,0.]],
                        stress=[[10.,0.,0.],[0.,20.,0.],[0.,0.,30.]],magmom=None))

    def test_label_units_and_missing_mask(self):
        row = normalize(self.fixture())
        self.assertEqual(row['stress_GPa'][0][0], -1.)
        self.assertEqual(row['energy_total_eV'], -3.)
        self.assertEqual(row['raw_energy_per_atom_eV'], -2.)
        self.assertEqual(row['mp2020_correction_per_atom_eV'], -1.)
        self.assertEqual(row['magnetic_mask'], [False])
        self.assertEqual(row['magnetic_magnitude_muB'], [None])
        record = self.fixture()
        record['raw']['magmom'] = [-2.5]
        self.assertEqual(normalize(record)['magnetic_magnitude_muB'], [2.5])

    def test_bad_force_rejected(self):
        record = self.fixture()
        record['raw']['force'] = [[float('nan'),0.,0.]]
        with self.assertRaises(ValueError):
            normalize(record)

    def test_connected_groups_do_not_leak(self):
        rows = [dict(formula='SrMnO3',material_id=f'm{i}',task_id=f't{i}',geometry_id=f'g{i}')
                for i in range(8)]
        rows[1]['material_id'] = rows[0]['material_id']
        rows[2]['task_id'] = rows[1]['task_id']
        rows[3]['geometry_id'] = rows[2]['geometry_id']
        splits, coverage = grouped_split(rows)
        self.assertEqual(len({splits[i] for i in range(4)}), 1)
        self.assertTrue(coverage['SrMnO3']['independent_split_available'])
        self.assertEqual(splits, grouped_split(copy.deepcopy(rows))[0])

    def test_insufficient_groups_are_not_frame_split(self):
        rows = [dict(formula='CsPbI3',material_id='m1',task_id=f't{i}',geometry_id=f'g{i}')
                for i in range(10)]
        splits, coverage = grouped_split(rows)
        self.assertEqual(set(splits.values()), {'train_only'})
        self.assertFalse(coverage['CsPbI3']['independent_split_available'])


if __name__ == '__main__':
    unittest.main()
