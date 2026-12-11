"""Guard the scientific selection boundary before committing GPU work."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import unittest
from auxiliary_weight_study import make_config, choose, numerical_config, VARIANTS, WEIGHTS, LRS


class WeightStudyTests(unittest.TestCase):
    def rows(self, variant='fusion'):
        return [dict(variant=variant, seed=17, magnetic_weight=w, learning_rate=lr,
                     validation_efs_score=.2, test_score=-w, magnetic_error=w)
                for w in WEIGHTS for lr in LRS]

    def test_test_and_magnetic_metrics_cannot_select(self):
        rows = self.rows(); target = rows[-1]; target['validation_efs_score'] = .1
        for row in rows:
            row['test_score'] = 1000 if row is target else -1000
            row['magnetic_error'] = 1000 if row is target else 0
        self.assertIs(choose(rows, 'fusion'), target)
        self.assertIs(choose(list(reversed(rows)), 'fusion'), target)

    def test_noise_band_prefers_less_auxiliary_weight_then_lr(self):
        rows = self.rows()
        for row in rows:
            row['validation_efs_score'] = .1 if row['magnetic_weight'] else .1000008
        selected = choose(rows, 'fusion')
        self.assertEqual((selected['magnetic_weight'], selected['learning_rate']), (0., 1e-5))

    def test_missing_duplicate_and_nonfinite_candidates_block_selection(self):
        rows = self.rows()
        for bad in [rows[:-1], rows[:-1] + [rows[0]]]:
            with self.assertRaises(ValueError):choose(bad, 'fusion')
        for value in [float('nan'), float('inf')]:
            bad = self.rows(); bad[2]['validation_efs_score'] = value
            with self.assertRaises(ValueError):choose(bad, 'fusion')

    def test_grid_overrides_unsafe_template_and_keeps_zero_weight_architecture(self):
        template = dict(data_dir='data/mptrj/prepared', materials=['SrMnO3', 'LaMnO3', 'CsPbI3'],
                        epochs=1, evaluate_test=True, weights={'magnetic': 99}, seed=999)
        for variant in VARIANTS:
            for weight in WEIGHTS:
                config = make_config(template, variant, weight, LRS[0], 17)
                self.assertFalse(config['evaluate_test'])
                self.assertEqual(config['epochs'], 20)
                self.assertEqual(config['variant'], variant)
                self.assertEqual(config['weights']['magnetic'], weight)
                self.assertEqual(config['weights']['energy'], 1.)
        with self.assertRaises(ValueError):make_config(template, 'fusion', 10., LRS[0], 17)
        with self.assertRaises(ValueError):make_config(template, 'fusion', .1, LRS[0], 999)
        a = make_config(template, 'fusion', .1, LRS[0], 17)
        b = dict(a, purpose='different prose')
        self.assertEqual(numerical_config(a), numerical_config(b))
        b['weights'] = dict(a['weights'], magnetic=1.)
        self.assertNotEqual(numerical_config(a), numerical_config(b))


if __name__ == '__main__':
    unittest.main()
