"""Numerical evaluator check on existing validation rows; no test predictions."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import gc
import json
from pathlib import Path
import torch
from evaluate_bounded_test import ROOT, aggregate, predict, restore, read, dump
from train_magnetic_mace import load, train_scales


def main():
    training = load(ROOT/'data/mptrj/prepared/train.jsonl')
    validation = load(ROOT/'data/mptrj/prepared/validation.jsonl')
    scales = train_scales(training)
    cases = [
        ('efs', 'results/training_pilot_20261116/efs_seed17'),
        ('fusion', 'results/training_pilot_20261116/fusion_seed17'),
        ('capacity', 'results/training_capacity_20261116/seed17'),
        ('chgnet_efsm', 'results/training_chgnet_20261116/seed17'),
    ]
    checks = []
    for variant, output in cases:
        run = dict(variant=variant, output=output, seed=17)
        calc, model = restore(run, ROOT, validation[0]['formula'])
        predictions = [predict(run, calc, model, row, scales) for row in validation]
        result = aggregate(predictions)
        stored = read(ROOT/output/'completed.json')['best_validation']
        score_difference = abs(result['all_structures']['normalized_efs_score']-stored['selection_efs_score'])
        tolerance = 1e-5 if 'chgnet' in variant else 1e-9
        if score_difference>tolerance:
            raise ValueError(f'{variant} validation score mismatch: {score_difference}')
        max_metric_difference = 0.
        for formula, group in result['by_formula'].items():
            for task, value in group['metrics'].items():
                expected = stored['by_formula'][formula][task]['structure_macro_MAE']
                if value is None:
                    if expected is not None:
                        raise ValueError('Missing metric in evaluator')
                    continue
                difference = abs(value['structure_macro_MAE']-expected)
                max_metric_difference = max(max_metric_difference, difference)
                if difference>tolerance:
                    raise ValueError(f'{variant} {formula} {task} mismatch: {difference}')
        checks.append(dict(variant=variant, validation_structures=len(validation),
                           score_difference=score_difference, max_metric_difference=max_metric_difference, passed=True))
        del model, calc
        gc.collect(); torch.cuda.empty_cache()
    destination = ROOT/'results/bounded_evaluator_preflight_20261116.json'
    dump(destination, dict(checks=checks, test_predictions_made=False, all_passed=True))
    print(json.dumps(checks, indent=2))


if __name__=='__main__':
    main()
