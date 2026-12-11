"""Evaluate locked models on external LaMnO3, separately for each DFT condition.

U values and AFM/FM names describe reference calculations; these models do not
accept those conditions as inputs. No magnetic or temperature targets are inferred.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

from evaluate_bounded_test import ROOT, dump, error_stats, locked_runs, moment, read, restore, sha
from evaluate_external_cspbi3 import ase_prediction, relative_energy_error, summarize

FOLDER = ROOT/'data/external/4tu_428049a0/prepared'


def compare(prediction, row, model_reference, anchor):
    if row['source_group'] != anchor['source_group']:
        raise ValueError('Relative energy reference must have the same U/spin source group')
    error = relative_energy_error(prediction['energy_eV_per_atom'], model_reference,
                                  row['raw_energy_per_atom_eV'], anchor['raw_energy_per_atom_eV'])
    flatten = lambda matrix: [value for line in matrix for value in line]
    return dict(frame_id=row['frame_id'], source_group=row['source_group'],
                configuration_number=row['configuration_number'],
                volume_per_atom_A3=row['volume_per_atom_A3'], predicted=prediction,
                relative_energy_error_eV_per_atom=error,
                errors=dict(relative_energy_eV_per_atom=error_stats([error], [0.]),
                            forces_eV_per_A=error_stats(flatten(prediction['forces_eV_per_A']),
                                                       flatten(row['forces_eV_per_A'])),
                            stress_GPa=error_stats(flatten(prediction['stress_GPa']),
                                                 flatten(row['stress_GPa']))))


def audited_data(folder, registration):
    preparation, audit = read(folder/'manifest.json'), read(folder/'overlap_audit.json')
    if not preparation['identity_and_shape_checks_passed']:
        raise ValueError('Label parser checks incomplete')
    if sha(folder.parent/'Jansen_prb2023_dataset.zip') != preparation['archive_sha256']:
        raise ValueError('Source archive changed')
    if audit['external_manifest_sha256'] != sha(folder/'manifest.json') or audit['errors']:
        raise ValueError('External geometry audit incomplete or outdated')
    if audit['mptrj_split_sha256'] != registration['data_sha256']:
        raise ValueError('Overlap audit used different MPtrj splits')
    groups = {}
    for group, info in preparation['groups'].items():
        path = folder/f'{group}.jsonl'
        if sha(path) != info['records_sha256']:
            raise ValueError('Prepared records changed: '+group)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if (len(rows) != info['configurations'] or
                [r['configuration_number'] for r in rows] != list(range(1, len(rows)+1)) or
                any(r['source_group'] != group or r['formula'] != 'LaMnO3' for r in rows) or
                len({r['frame_id'] for r in rows}) != len(rows)):
            raise ValueError('Unexpected source coverage: '+group)
        if any(any(r['magnetic_mask']) or r['temperature_per_frame_K'] is not None for r in rows):
            raise ValueError('Unexpected inferred magnetic/temperature targets')
        if info['reference_configuration_number'] != 1:
            raise ValueError('Registered group reference changed')
        groups[group] = rows
    if sum(map(len, groups.values())) != preparation['total_structures']:
        raise ValueError('Total structure count changed')
    return groups, preparation, audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'results/external_lamno3_20261116')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    selected, registration = locked_runs(ROOT)
    groups, preparation, audit = audited_data(FOLDER, registration)
    initial_hashes = {}
    for family in ['mace', 'chgnet']:
        hashes = {read(ROOT/run['output']/'manifest.json')['initialization_state_dict_sha256']
                  for run in selected if ('chgnet' in run['variant']) == (family == 'chgnet')}
        if len(hashes) != 1:
            raise ValueError('Inconsistent foundation initializations')
        initial_hashes[family] = hashes.pop()
    runs = selected+[dict(variant='frozen_mace', seed=None), dict(variant='frozen_chgnet', seed=None)]
    protocol = dict(runs=runs, checkpoint_registration=registration, external_preparation=preparation,
        overlap_audit=audit, foundation_hashes=initial_hashes,
        scripts_sha256={name:sha(Path(__file__).with_name(name)) for name in
                        ['evaluate_external_lamno3.py', 'evaluate_external_cspbi3.py', 'evaluate_bounded_test.py']},
        relative_energy='Within each U/spin group: (E_model/N-E_model_ref/N_ref)-(E_DFT/N-E_DFT_ref/N_ref); reference configuration 1; no fitted offset',
        metrics='Structure-macro E/F/S MAE and RMSE, independently for each of six DFT conditions; no pooled primary score',
        input_scope='Geometry/elements and existing formula-derived scalar inputs only; U and reference magnetic order are not model inputs',
        label_scope='No site-magnetic or temperature targets. Distinct U/spin reference surfaces; pseudopotential compatibility not established',
        failure_policy='Save failed structures; common-success intersection separately per group for model comparisons; no error-based removal',
        selection_policy='All validation-selected seeds and frozen baselines; no checkpoint or hyperparameter changes based on external results',
        independence_scope='No fine-tuning on these labels; selected MPtrj geometries audited, not the full foundation pretraining set')
    if args.check_only:
        print(json.dumps(dict(ready=True, models=len(runs), groups={k:len(v) for k,v in groups.items()})))
        return
    visible = [v for v in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if v.strip()]
    if not visible or len(visible) > 2:
        raise ValueError('Explicit one/two GPU limit required')
    import torch
    if args.output.exists():
        if not args.resume or read(args.output/'protocol.json') != protocol:
            raise ValueError('Resume requires an identical saved evaluation protocol')
    else:
        if args.resume:
            raise ValueError('No existing evaluation to resume')
        args.output.mkdir(parents=True)
        dump(args.output/'protocol.json', protocol)
    completed_groups = 0
    for run in runs:
        name = run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
        calc = model = None
        for group, rows in groups.items():
            prefix = args.output/f'{name}__{group}'
            finish, predictions_path = prefix.with_suffix('.json'), prefix.with_suffix('.predictions.jsonl')
            if finish.exists():
                saved = read(finish)
                if (saved['run'] != run or saved['source_group'] != group or
                        sha(predictions_path) != saved['predictions_sha256']):
                    raise ValueError('Completed model/group result changed')
                completed_groups += 1
                continue
            dump(args.output/'status.json', dict(phase='evaluating', pid=os.getpid(), model=name,
                                                group=group, completed_groups=completed_groups))
            if model is None:
                calc, model = restore(run, ROOT, 'LaMnO3')
                if not run.get('output'):
                    checksum = hashlib.sha256()
                    for key, value in sorted(model.state_dict().items()):
                        checksum.update(key.encode()); checksum.update(value.detach().cpu().numpy().tobytes())
                    if checksum.hexdigest() != initial_hashes['chgnet' if 'chgnet' in run['variant'] else 'mace']:
                        raise ValueError('Frozen baseline differs from training initialization')
            started = time.time()
            anchor = rows[0]
            reference = ase_prediction(calc, anchor)
            predictions, failures = [], []
            for i, row in enumerate(rows):
                try:
                    value = reference if i == 0 else ase_prediction(calc, row)
                    predictions.append(compare(value, row, reference['energy_eV_per_atom'], anchor))
                except Exception as exc:
                    failures.append(dict(frame_id=row['frame_id'], configuration_number=row['configuration_number'],
                                         source_group=group, error=repr(exc)))
                    calc.reset(); gc.collect(); torch.cuda.empty_cache()
                if (i+1) % 100 == 0:
                    status = dict(phase='evaluating', pid=os.getpid(), model=name, group=group,
                                  processed=i+1, failures=len(failures), completed_groups=completed_groups)
                    dump(args.output/'status.json', status); print(json.dumps(status), flush=True)
            temporary = predictions_path.with_suffix('.tmp')
            temporary.write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in predictions))
            temporary.replace(predictions_path)
            dump(finish, dict(run=run, source_group=group, reference_frame=anchor['frame_id'],
                             reference_prediction=reference, results=summarize(predictions), failures=failures,
                             expected_structures=len(rows), seconds=time.time()-started,
                             predictions_sha256=sha(predictions_path)))
            completed_groups += 1
            print(json.dumps(dict(model=name, group=group, complete=True, successful=len(predictions),
                                  failed=len(failures))), flush=True)
        del model, calc
        gc.collect(); torch.cuda.empty_cache()
    comparisons = {}
    for group, rows in groups.items():
        outputs, summaries = {}, {}
        for run in runs:
            name = run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
            prefix = args.output/f'{name}__{group}'
            outputs[name] = [json.loads(line) for line in prefix.with_suffix('.predictions.jsonl').read_text().splitlines()]
            summaries[name] = read(prefix.with_suffix('.json'))
        common = set.intersection(*[{r['frame_id'] for r in values} for values in outputs.values()])
        comparison = {name:summarize([r for r in values if r['frame_id'] in common]) for name,values in outputs.items()}
        by_variant = {}
        for variant in sorted({r['variant'] for r in runs}):
            names = [name for name in comparison if name == variant or name.startswith(variant+'_seed')]
            by_variant[variant] = None if not common else {
                task:moment([comparison[name]['metrics'][task]['structure_macro_MAE'] for name in names])
                for task in comparison[names[0]]['metrics']}
        comparisons[group] = dict(expected_structures=len(rows), common_success_ids=sorted(common),
            common_success_structures=len(common), common_coverage_by_model=comparison,
            common_coverage_seed_aggregates=by_variant,
            failure_counts={name:len(value['failures']) for name,value in summaries.items()})
    locked_runs(ROOT)
    audited_data(FOLDER, registration)
    dump(args.output/'completed.json', dict(models=len(runs), model_group_results=completed_groups,
        groups=comparisons, no_training_updates=True, no_pooled_U_or_spin_score=True))
    dump(args.output/'status.json', dict(phase='complete', pid=os.getpid(), model_group_results=completed_groups))


if __name__ == '__main__':
    main()
