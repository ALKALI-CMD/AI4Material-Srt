import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import unittest
from run_bounded_training_study import select_config


class BoundedSelectionTests(unittest.TestCase):
    def test_uses_only_validation_score(self):
        # Best training loss must not determine hyperparameter selection.
        rows = [dict(score=.2,learning_rate=1e-4,train_loss=.01),
                dict(score=.1,learning_rate=1e-5,train_loss=.3)]
        self.assertIs(select_config(rows),rows[1])

    def test_deterministic_tie_and_nonfinite(self):
        rows = [dict(score=.1,learning_rate=1e-4),dict(score=.1,learning_rate=1e-5)]
        self.assertEqual(select_config(rows)['learning_rate'],1e-5)
        for bad in [[],[dict(score=float('nan'),learning_rate=1e-5)]]:
            with self.assertRaises(ValueError):select_config(bad)


if __name__=='__main__':unittest.main()
