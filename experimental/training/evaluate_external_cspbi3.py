"""Frozen-checkpoint external DFT evaluation with fixed relative-energy reference.

No external labels enter training or checkpoint selection. Keep all structures,
report provenance/distance strata, and report failures without silently dropping
them. The raw MACE and corrected CHGNet energy zeros cancel in energy differences
at fixed composition; no offset is estimated from evaluation errors.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import collections
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

from evaluate_bounded_test import ROOT, dump, error_stats, locked_runs, moment, read, restore, sha

FOLDER = ROOT/'data/external/zenodo_8014365/prepared'


def relative_energy_error(model_value, model_reference, dft_value, dft_reference):
    values = [model_value, model_reference, dft_value, dft_reference]
    if not all(math.isfinite(x) for x in values):
        raise ValueError('Nonfinite energy')
    return (model_value-model_reference)-(dft_value-dft_reference)


def summarize(rows):
    if not rows:
        return dict(n_structures=0, metrics=None)
    metrics = {}
    for task in ['relative_energy_eV_per_atom', 'forces_eV_per_A', 'stress_GPa']:
        values = [row['errors'][task] for row in rows]
        metrics[task] = dict(structure_macro_MAE=statistics.fmean(v['mae'] for v in values),
                            structure_macro_RMSE=math.sqrt(statistics.fmean(v['mse'] for v in values)))
    return dict(n_structures=len(rows), metrics=metrics)


def stratified(rows):
    result = dict(all=summarize(rows))
    for key in ['provenance_group', 'phase', 'distance_regime']:
        result[key] = {name:summarize([r for r in rows if r[key]==name]) for name in sorted({r[key] for r in rows})}
    return result


def ase_prediction(calc, row):
    import numpy as np
    from ase import units
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    atoms = AseAtomsAdaptor.get_atoms(Structure.from_dict(row['structure']))
    atoms.calc = calc
    energy = float(atoms.get_potential_energy()/len(atoms))
    forces = atoms.get_forces()
    stress = atoms.get_stress(voigt=False)/units.GPa
    if not math.isfinite(energy) or not np.isfinite(forces).all() or not np.isfinite(stress).all():
        raise FloatingPointError('Nonfinite E/F/S prediction')
    return dict(energy_eV_per_atom=energy, forces_eV_per_A=forces.tolist(), stress_GPa=stress.tolist())


def compare(prediction, row, model_reference, dft_reference):
    relative_error = relative_energy_error(prediction['energy_eV_per_atom'], model_reference,
                                          row['raw_energy_per_atom_eV'], dft_reference)
    flatten = lambda array:[value for group in array for value in group]
    errors = dict(relative_energy_eV_per_atom=error_stats([relative_error], [0.]),
                  forces_eV_per_A=error_stats(flatten(prediction['forces_eV_per_A']), flatten(row['forces_eV_per_A'])),
                  stress_GPa=error_stats(flatten(prediction['stress_GPa']), flatten(row['stress_GPa'])))
    return dict(source_id=row['source_id'], filename=row['filename'], phase=row['phase'],
                provenance_group=row['provenance_group'], distance_regime=row['distance_regime'],
                volume_per_atom_A3=row['volume_per_atom_A3'], predicted=prediction, errors=errors,
                relative_energy_error_eV_per_atom=relative_error)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'results/external_cspbi3_20261116')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    selected, registration = locked_runs(ROOT)
    preparation = read(FOLDER/'manifest.json')
    if sha(FOLDER/'records.jsonl')!=preparation['records_sha256'] or sha(FOLDER.parent/'CsPbI3-PBE.db')!=preparation['source_sha256']:
        raise ValueError('External records changed since label audit')
    if not preparation['labels_roundtrip_passed'] or preparation['overlap_audit']['errors']:
        raise ValueError('External label/geometry audit incomplete')
    if preparation['overlap_audit']['mptrj_split_sha256']!=registration['data_sha256']:
        raise ValueError('External overlap audit used different MPtrj splits')
    rows = [json.loads(line) for line in (FOLDER/'records.jsonl').read_text().splitlines()]
    anchor = next(r for r in rows if r['source_id']==preparation['relative_energy_reference']['source_id'])
    if anchor['filename']!='run_orthorhombic-Pnma-fullrlx.xml.gz':
        raise ValueError('Fixed relative-energy reference changed')
    initial_hashes = {}
    for family in ['mace','chgnet']:
        hashes = {read(ROOT/run['output']/'manifest.json')['initialization_state_dict_sha256']
                  for run in selected if ('chgnet' in run['variant'])==(family=='chgnet')}
        if len(hashes)!=1:
            raise ValueError('Inconsistent foundation initializations')
        initial_hashes[family] = hashes.pop()
    runs = selected+[dict(variant='frozen_mace',seed=None),dict(variant='frozen_chgnet',seed=None)]
    protocol = dict(runs=runs, checkpoint_registration=registration, external_preparation=preparation,
        script_sha256=sha(Path(__file__)), evaluator_helper_sha256=sha(Path(__file__).with_name('evaluate_bounded_test.py')),
        reference_id=anchor['source_id'], relative_energy=preparation['relative_energy_reference'],
        foundation_hashes=initial_hashes, source_structures=len(rows),
        metrics='Structure-macro MAE/RMSE in physical units; all provenance groups, phases and distance bins; no error-based removal',
        failure_policy='Save every failed structure; report failure counts and common-success coverage for cross-model comparison',
        scope='External source, no fine-tuning on its labels; only selected MPtrj geometries checked, not all foundation pretraining data',
        selection_policy='No checkpoint/hyperparameter updates based on this evaluation')
    if args.check_only:
        print(json.dumps(dict(models=len(runs),external_structures=len(rows),ready=True)))
        return
    visible = [x for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x.strip()]
    if not visible or len(visible)>2:
        raise ValueError('Explicit one/two GPU limit required')
    import torch
    if args.output.exists():
        if not args.resume or read(args.output/'protocol.json')!=protocol:
            raise ValueError('Existing evaluation requires --resume with an identical protocol')
    else:
        if args.resume:
            raise ValueError('No evaluation exists to resume')
        args.output.mkdir(parents=True)
        dump(args.output/'protocol.json',protocol)
    all_outputs = {}
    for run in runs:
        name = run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
        finish = args.output/f'{name}.json'
        predictions_path = args.output/f'{name}.predictions.jsonl'
        if finish.exists():
            saved = read(finish)
            if saved['run']!=run or sha(predictions_path)!=saved['predictions_sha256']:
                raise ValueError('Completed predictions changed')
            all_outputs[name] = [json.loads(s) for s in predictions_path.read_text().splitlines()]
            continue
        dump(args.output/'status.json',dict(phase='evaluating',pid=os.getpid(),model=name,completed_models=len(all_outputs)))
        calc,model = restore(run,ROOT,'CsPbI3')
        if not run.get('output'):
            checksum=hashlib.sha256()
            for key,value in sorted(model.state_dict().items()):
                checksum.update(key.encode());checksum.update(value.detach().cpu().numpy().tobytes())
            if checksum.hexdigest()!=initial_hashes['chgnet' if 'chgnet' in run['variant'] else 'mace']:
                raise ValueError('Frozen baseline differs from training initialization')
        reference = ase_prediction(calc,anchor)
        predictions,failures = [],[]
        started=time.time()
        for i,row in enumerate(rows):
            try:
                prediction=reference if row['source_id']==anchor['source_id'] else ase_prediction(calc,row)
                predictions.append(compare(prediction,row,reference['energy_eV_per_atom'],anchor['raw_energy_per_atom_eV']))
            except Exception as exc:
                failures.append(dict(source_id=row['source_id'],filename=row['filename'],error=repr(exc),
                                     provenance_group=row['provenance_group'],distance_regime=row['distance_regime']))
                calc.reset();gc.collect();torch.cuda.empty_cache()
            if (i+1)%50==0:
                print(json.dumps(dict(model=name,processed=i+1,failures=len(failures))),flush=True)
        temporary=predictions_path.with_suffix('.tmp')
        temporary.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in predictions));temporary.replace(predictions_path)
        saved=dict(run=run,reference_prediction=reference,results=stratified(predictions),failures=failures,
                   expected_structures=len(rows),seconds=time.time()-started,predictions_sha256=sha(predictions_path))
        dump(finish,saved);all_outputs[name]=predictions
        print(json.dumps(dict(model=name,complete=True,successful=len(predictions),failed=len(failures))),flush=True)
        del model,calc
        gc.collect();torch.cuda.empty_cache()
    common=set.intersection(*[{r['source_id'] for r in values} for values in all_outputs.values()])
    comparison={name:stratified([r for r in values if r['source_id'] in common]) for name,values in all_outputs.items()}
    by_variant={}
    for variant in sorted({r['variant'] for r in runs}):
        names=[name for name in comparison if name==variant or name.startswith(variant+'_seed')]
        by_variant[variant] = None if not common else {task:moment([comparison[name]['all']['metrics'][task]['structure_macro_MAE'] for name in names])
                                                      for task in comparison[names[0]]['all']['metrics']}
    locked_runs(ROOT)
    if sha(FOLDER/'records.jsonl')!=preparation['records_sha256']:
        raise ValueError('External data changed during evaluation')
    dump(args.output/'completed.json',dict(models=len(all_outputs),common_success_ids=sorted(common),
        common_success_structures=len(common),common_coverage_by_model=comparison,common_coverage_seed_aggregates=by_variant,
        failure_counts={name:len(read(args.output/f'{name}.json')['failures']) for name in all_outputs},
        per_model_files=[name+'.json' for name in all_outputs],no_training_updates=True))
    dump(args.output/'status.json',dict(phase='complete',pid=os.getpid(),models=len(all_outputs)))


if __name__=='__main__':
    main()
