import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
import math
from pathlib import Path
import tempfile
import unittest

from evaluate_bounded_test import TASKS, aggregate, error_stats, locked_runs


class EvaluationProtocolTests(unittest.TestCase):
    def test_running_study_is_rejected_before_opening_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root/'results/bounded_training_20261116'
            folder.mkdir(parents=True)
            (folder/'status.json').write_text(json.dumps(dict(phase='search')))
            with self.assertRaisesRegex(ValueError, 'finish first'):
                locked_runs(root)

    def test_structure_macro_does_not_overweight_large_cells(self):
        def row(identity, errors):
            tasks = {task: None for task in TASKS}
            tasks['forces_eV_per_A'] = error_stats(errors, [0.]*len(errors))
            return dict(formula='A', material_id=identity, errors=tasks, normalized_efs_score=1.)
        result = aggregate([row('small', [2.]), row('large', [0.]*9)])
        forces = result['all_structures']['metrics']['forces_eV_per_A']
        self.assertEqual(forces['structure_macro_MAE'], 1.)
        self.assertAlmostEqual(forces['component_micro_MAE'], .2)
        self.assertAlmostEqual(forces['structure_macro_RMSE'], math.sqrt(2.))
        self.assertIsNone(result['all_structures']['metrics']['magnetic_muB'])

    def test_invalid_numeric_predictions_cannot_enter_report(self):
        for predicted, target in [([], []), ([1.], []), ([float('nan')], [1.])]:
            with self.assertRaises(ValueError):
                error_stats(predicted, target)


if __name__ == '__main__':
    unittest.main()
