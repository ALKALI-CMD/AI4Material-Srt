"""Evaluate a locked validation selection; never select models using test results.

Keep this outside the training source tree so the running study remains immutable.
All model/data hashes and the evaluation protocol are saved before predictions.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ['efs', 'magnetic', 'auxiliary', 'fusion', 'capacity', 'chgnet_efsm']
SEEDS = [17, 29, 43]
TASKS = ['energy_eV_per_atom', 'forces_eV_per_A', 'stress_GPa', 'magnetic_muB']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def locked_runs(root):
    """Reject unfinished, altered, missing or nonselected experiments before inference."""
    folder = root / 'results/bounded_training_20261116'
    config_folder = root / 'configs/training/bounded_20261116'
    if read(folder / 'status.json')['phase'] != 'complete':
        raise ValueError('Training selection and seed replication must finish first')
    complete = read(folder / 'completed.json')
    registration = read(config_folder / 'preregistration.json')
    selection = read(config_folder / 'selected.json')
    if selection['preregistration_sha256'] != sha(config_folder / 'preregistration.json'):
        raise ValueError('Preregistration hash changed')
    if selection['test_predictions_made'] is not False:
        raise ValueError('Unexpected prior test-based selection')
    if complete['selected'] != selection['selected'] or set(selection['selected']) != set(VARIANTS):
        raise ValueError('Missing or altered validation selection')
    if complete['total_training_runs'] != 24:
        raise ValueError('Expected the entire registered 24-run study')
    for name, digest in registration['source_sha256'].items():
        if sha(root / name) != digest:
            raise ValueError('Training source changed: ' + name)
    for name, digest in registration['data_sha256'].items():
        if sha(root / f'data/mptrj/prepared/{name}.jsonl') != digest:
            raise ValueError('Dataset changed: ' + name)
    searches = read(folder / 'search_outcomes.json')
    replications = read(folder / 'replication_outcomes.json')
    if searches['failures'] or replications['failures']:
        raise ValueError('Incomplete candidate set')
    expected_search = {(v, lr, 17) for v in VARIANTS for lr in registration['learning_rates']}
    actual_search = {(r['variant'], r['learning_rate'], r['seed']) for r in searches['records']}
    if len(searches['records']) != 12 or actual_search != expected_search:
        raise ValueError('Unexpected search coverage')
    for variant in VARIANTS:
        candidates = [r for r in searches['records'] if r['variant'] == variant]
        chosen = min(candidates, key=lambda r: (r['score'], r['learning_rate']))
        if chosen != selection['selected'][variant]:
            raise ValueError('Choice disagrees with registered validation rule')
    if complete['replications'] != replications['records']:
        raise ValueError('Replication records changed')
    runs = list(selection['selected'].values()) + complete['replications']
    if len(runs) != 18 or {(r['variant'], r['seed']) for r in runs} != {(v, s) for v in VARIANTS for s in SEEDS}:
        raise ValueError('Expected three seeds for every selected model family')
    for run in runs:
        if run['learning_rate'] != selection['selected'][run['variant']]['learning_rate']:
            raise ValueError('Replication changed selected learning rate')
        output = root / run['output']
        if sha(output / 'best.pt') != run['best_checkpoint_sha256']:
            raise ValueError('Checkpoint changed: ' + run['output'])
        manifest, final = read(output / 'manifest.json'), read(output / 'completed.json')
        cfg = manifest['config']
        if any(cfg[k] != run[k] for k in ['variant', 'seed', 'learning_rate']):
            raise ValueError('Manifest and selected run disagree')
        if cfg['epochs'] != 20 or cfg.get('evaluate_test') is not False:
            raise ValueError('Unexpected training budget or prior test evaluation')
        if manifest['split_sha256'] != registration['data_sha256']:
            raise ValueError('Run used different splits')
        if not final['test_status'].startswith('not evaluated'):
            raise ValueError('Test previously evaluated during training')
        if final['best_epoch'] != run['best_epoch'] or final['best_validation']['selection_efs_score'] != run['score']:
            raise ValueError('Checkpoint selection record changed')
        history = [json.loads(s) for s in (output / 'history.jsonl').read_text().splitlines()]
        if [r['epoch'] for r in history] != list(range(1, 21)):
            raise ValueError('Incomplete training history')
    return sorted(runs, key=lambda r: (VARIANTS.index(r['variant']), r['seed'])), registration


def error_stats(predicted, expected):
    if len(predicted) != len(expected) or not predicted:
        raise ValueError('Nonempty, equal-sized prediction and target arrays required')
    errors = [a-b for a, b in zip(predicted, expected)]
    if not all(math.isfinite(v) for v in errors):
        raise ValueError('Nonfinite prediction error')
    return dict(mae=statistics.fmean(abs(v) for v in errors),
                mse=statistics.fmean(v*v for v in errors), components=len(errors))


def aggregate(rows):
    def group(values):
        tasks = {}
        for task in TASKS:
            valid = [r['errors'][task] for r in values if r['errors'][task] is not None]
            count = sum(v['components'] for v in valid)
            tasks[task] = None if not valid else dict(
                structure_macro_MAE=statistics.fmean(v['mae'] for v in valid),
                structure_macro_RMSE=math.sqrt(statistics.fmean(v['mse'] for v in valid)),
                component_micro_MAE=sum(v['mae']*v['components'] for v in valid)/count,
                component_micro_RMSE=math.sqrt(sum(v['mse']*v['components'] for v in valid)/count),
                labeled_structures=len(valid), labeled_components=count)
        return dict(n_structures=len(values), n_material_ids=len({r['material_id'] for r in values}),
                    normalized_efs_score=statistics.fmean(r['normalized_efs_score'] for r in values), metrics=tasks)
    if not rows:
        raise ValueError('Cannot aggregate an empty evaluation')
    by_formula = {f: group([r for r in rows if r['formula'] == f]) for f in sorted({r['formula'] for r in rows})}
    return dict(all_structures=group(rows), by_formula=by_formula,
                material_balanced_efs_score=statistics.fmean(v['normalized_efs_score'] for v in by_formula.values()))


def moment(values):
    return dict(mean=statistics.fmean(values), sample_std=statistics.stdev(values) if len(values)>1 else None,
                n=len(values))


def restore(run, root, formula):
    import torch
    from atomlens.models import calculator_by_name
    if 'chgnet' in run['variant']:
        torch.set_default_dtype(torch.float32)
        calc = calculator_by_name('chgnet', device='cuda')
        model = calc.model
        if run.get('output'):
            state = torch.load(root/run['output']/'best.pt', map_location='cuda', weights_only=False)
            model.load_state_dict(state['model'], strict=True)
    elif run.get('output'):
        from atomlens.training.checkpoint import load_trained_calculator
        calc = load_trained_calculator(root/run['output']/'best.pt', formula, device='cuda')
        model = calc.models[0]
    else:
        calc = calculator_by_name('mace-mp', device='cuda', float64=True)
        model = calc.models[0]
    model.eval()
    return calc, model


def predict(run, calc, model, row, scales):
    from ase import units
    from atomlens.training.data_loss import record_to_batch
    from atomlens.training.chgnet_training import record_forward
    if 'chgnet' in run['variant']:
        output, target = record_forward(row, model)
    else:
        if hasattr(model, 'formula'):
            model.formula = row['formula']
        data, target = record_to_batch(row, calc, run['variant'] in ['auxiliary', 'fusion'])
        output = model(data, training=False, compute_force=True, compute_stress=True)
    def array(tensor):
        return tensor.detach().cpu().reshape(-1).tolist()
    predicted = dict(energy_eV_per_atom=array(output['energy']/target['n_atoms']),
                     forces_eV_per_A=array(output['forces']),
                     stress_GPa=None if target['stress'] is None else array(output['stress']/units.GPa),
                     magnetic_muB=None)
    expected = dict(energy_eV_per_atom=array(target['energy_per_atom']),
                    forces_eV_per_A=array(target['forces']),
                    stress_GPa=None if target['stress'] is None else array(target['stress']), magnetic_muB=None)
    mask = target['magnetic_mask']
    has_magnetic = run['variant'] in ['magnetic', 'fusion', 'chgnet_efsm', 'frozen_chgnet']
    if has_magnetic and mask.any():
        predicted['magnetic_muB'] = array(output['magnetic_moment_magnitude'][mask])
        expected['magnetic_muB'] = array(target['magnetic'][mask])
    errors = {name: None if predicted[name] is None else error_stats(predicted[name], expected[name]) for name in TASKS}
    score = sum(errors[task]['mse']/scales[key]**2 for task, key in zip(TASKS[:3], ['energy', 'forces', 'stress']) if errors[task] is not None)
    return dict(formula=row['formula'], material_id=row['material_id'], frame_id=row['frame_id'],
                n_atoms=row['n_atoms'], predicted=predicted, target=expected, errors=errors,
                labeled_magnetic_atom_indices=mask.nonzero().reshape(-1).cpu().tolist() if has_magnetic else [],
                normalized_efs_score=score)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'results/bounded_test_20261116')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Resume identical locked evaluation after an interruption')
    args = parser.parse_args()
    os.chdir(ROOT)
    runs, registration = locked_runs(ROOT)
    if args.check_only:
        print(json.dumps(dict(locked_runs=len(runs), test_predictions_made=False)))
        return
    visible = [x for x in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if x.strip()]
    if not visible or len(visible)>2:
        raise ValueError('Set CUDA_VISIBLE_DEVICES to one or two devices')
    import torch
    from train_magnetic_mace import load, train_scales, verify_splits
    splits = {name: load(ROOT/f'data/mptrj/prepared/{name}.jsonl') for name in ['train', 'validation', 'test']}
    verify_splits(splits, ['SrMnO3', 'LaMnO3', 'CsPbI3'])
    scales = train_scales(splits['train'])
    baselines = [dict(variant='frozen_mace', seed=None), dict(variant='frozen_chgnet', seed=None)]
    initialization_hashes = {}
    for family in ['mace', 'chgnet']:
        values = {read(ROOT/run['output']/'manifest.json')['initialization_state_dict_sha256']
                  for run in runs if ('chgnet' in run['variant']) == (family=='chgnet')}
        if len(values) != 1:
            raise ValueError('Training runs used different foundation initializations')
        initialization_hashes[family] = values.pop()
    protocol = dict(runs=runs+baselines, training_registration=registration, script_sha256=sha(Path(__file__)),
                    metric_protocol='Per-structure and per-component MAE/RMSE; shared train-scaled E/F/S score; no offsets fitted on evaluation data',
                    energy_references=dict(mace='raw_vasp', chgnet='mp2020_corrected'),
                    scales=scales, foundation_state_dict_sha256=initialization_hashes,
                    seed_uncertainty='Sample SD on one fixed split; no population significance claim',
                    selection_frozen=True, test_role='Held out from fine-tuning only; MPtrj overlaps foundation pretraining')
    if args.output.exists():
        if not args.resume or read(args.output/'protocol.json') != protocol:
            raise ValueError('Existing evaluation requires --resume and identical locked protocol')
    else:
        if args.resume:
            raise ValueError('Nothing to resume')
        args.output.mkdir(parents=True)
        dump(args.output/'protocol.json', protocol)
    summaries = []
    for run in runs+baselines:
        name = run['variant'] + (f"_seed{run['seed']}" if run['seed'] is not None else '')
        finished = args.output/f'{name}.json'
        predictions = args.output/f'{name}.predictions.jsonl'
        if finished.exists():
            saved = read(finished)
            if saved['predictions_sha256'] != sha(predictions) or saved['run'] != run:
                raise ValueError('Completed evaluation changed: '+name)
            summaries.append(saved)
            continue
        dump(args.output/'status.json', dict(phase='evaluating', pid=os.getpid(), model=name, finished_models=len(summaries)))
        calc, model = restore(run, ROOT, splits['validation'][0]['formula'])
        if not run.get('output'):
            checksum = hashlib.sha256()
            for key, tensor in sorted(model.state_dict().items()):
                checksum.update(key.encode()); checksum.update(tensor.detach().cpu().numpy().tobytes())
            if checksum.hexdigest() != initialization_hashes['chgnet' if 'chgnet' in run['variant'] else 'mace']:
                raise ValueError('Frozen baseline differs from foundation training initialization')
        if run.get('output'):
            manifest = read(ROOT/run['output']/'manifest.json')
            if manifest['scales'] != scales:
                raise ValueError('Evaluation scales disagree with training')
            validation = aggregate([predict(run, calc, model, row, scales) for row in splits['validation']])
            difference = abs(validation['all_structures']['normalized_efs_score'] - run['score'])
            if difference > (1e-5 if 'chgnet' in run['variant'] else 1e-9):
                raise ValueError('Reloaded validation score does not match selected checkpoint')
        start = time.time()
        rows = [predict(run, calc, model, row, scales) for row in splits['test']]
        temporary = predictions.with_suffix('.tmp')
        temporary.write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in rows))
        temporary.replace(predictions)
        saved = dict(run=run, test=aggregate(rows), seconds=time.time()-start, predictions_sha256=sha(predictions))
        dump(finished, saved)
        summaries.append(saved)
        print(json.dumps(dict(model=name, test_score=saved['test']['all_structures']['normalized_efs_score'])), flush=True)
        del model, calc
        gc.collect(); torch.cuda.empty_cache()
    by_variant = {}
    for variant in VARIANTS:
        group = [s for s in summaries if s['run']['variant']==variant]
        by_variant[variant] = dict(test_efs_score=moment([s['test']['all_structures']['normalized_efs_score'] for s in group]),
                                  material_balanced_efs_score=moment([s['test']['material_balanced_efs_score'] for s in group]))
    paired = {}
    for baseline in ['efs', 'capacity', 'chgnet_efsm']:
        pairs = []
        for seed in SEEDS:
            def score(variant):
                return next(s['test']['all_structures']['normalized_efs_score'] for s in summaries if s['run']['variant']==variant and s['run']['seed']==seed)
            pairs.append(dict(seed=seed, fusion_minus_baseline=score('fusion')-score(baseline)))
        paired[baseline] = pairs
    locked_runs(ROOT)  # Recheck inputs after inference before committing completion.
    dump(args.output/'completed.json', dict(models=summaries, by_variant=by_variant, paired_fusion_differences=paired,
         test_status='Evaluated fixed validation-selected configurations; no further tuning on this test split'))
    dump(args.output/'status.json', dict(phase='complete', pid=os.getpid(), models=len(summaries)))


if __name__ == '__main__':
    main()
