"""Selection/coverage tests do not read labels or invoke a model."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import unittest

import auxiliary_weight_study as study
from evaluate_auxiliary_selection import validate_selection, check_coverage


def fixture():
    rows=[]
    for variant in study.VARIANTS:
        for weight in study.WEIGHTS:
            for lr in study.LRS:
                rows.append(dict(variant=variant,magnetic_weight=weight,learning_rate=lr,seed=17,
                                 validation_efs_score=0.1+weight+lr,optimizer_steps=5200,test_predictions_made=False))
    selected={v:study.choose(rows,v) for v in study.VARIANTS}
    replicas=[dict(row,seed=seed) for row in selected.values() for seed in study.REPLICATION_SEEDS]
    return [dict(optimizer_steps_per_run=5200),dict(results=rows,failures=[]),
            dict(selected=selected,protocol_sha256='hash',test_predictions_made=False,primary_test_already_observed=True),
            dict(results=replicas,failures=[]),
            dict(selected=selected,protocol_sha256='hash',search_candidates=30,replications=replicas),'hash']


class SelectionEvaluationTests(unittest.TestCase):
    def test_all_three_families_and_three_seeds(self):
        rows=validate_selection(*fixture())
        self.assertEqual(len(rows),9)
        self.assertEqual({(r['variant'],r['seed']) for r in rows},{(v,s) for v in study.VARIANTS for s in [17,29,43]})

    def test_incomplete_or_duplicate_search_rejected(self):
        args=fixture();args[1]['results'].pop()
        with self.assertRaises(ValueError):validate_selection(*args)
        args=fixture();args[1]['results'][-1]=copy.deepcopy(args[1]['results'][0])
        with self.assertRaises(ValueError):validate_selection(*args)
        args=fixture();args[1]['failures']=[dict(error='failed candidate')]
        with self.assertRaises(ValueError):validate_selection(*args)

    def test_replicas_cannot_change_weight_or_omit_a_seed(self):
        args=fixture();args[3]['results'].pop()
        with self.assertRaises(ValueError):validate_selection(*args)
        args=fixture();args[3]['results'][0]['magnetic_weight']=1.
        with self.assertRaises(ValueError):validate_selection(*args)

    def test_selection_cannot_be_replaced_by_test_choice(self):
        args=fixture();args[2]['selected']=copy.deepcopy(args[2]['selected']);args[2]['selected']['fusion']=args[1]['results'][15]
        with self.assertRaises(ValueError):validate_selection(*args)
        args=fixture();args[2]['test_predictions_made']=True
        with self.assertRaises(ValueError):validate_selection(*args)
        args=fixture();args[2]['primary_test_already_observed']=False
        with self.assertRaises(ValueError):validate_selection(*args)

    def test_wrong_training_budget_or_parent_rejected(self):
        args=fixture();args[1]['results'][0]['optimizer_steps']=5199
        with self.assertRaises(ValueError):validate_selection(*args)
        args=fixture();args[4]['protocol_sha256']='other'
        with self.assertRaises(ValueError):validate_selection(*args)

    def test_coverage_keeps_failures_and_rejects_silent_drops_or_overlap(self):
        self.assertEqual(check_coverage(['a','b','c'],['b','a'],['c']),dict(expected=3,successful=2,failed=1))
        for successes,failures in [(['a'],['c']),(['a','b'],['b']),(['a','b'],['extra'])]:
            with self.assertRaises(ValueError):check_coverage(['a','b','c'],successes,failures)
        with self.assertRaises(ValueError):check_coverage(['a','a'],['a'],['a'])


if __name__=='__main__':unittest.main()
