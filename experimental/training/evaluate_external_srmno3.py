"""Evaluate fixed checkpoints on published SrMnO3 PBEsol data, by U/spin group.

QE magnetic projections are reported separately from VASP training labels.
External E(V) rows have no force/stress/moment targets; missing labels stay absent.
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
from evaluate_external_cspbi3 import ase_prediction, relative_energy_error

FOLDER = ROOT/'data/external/materialscloud_2019_0054/prepared'
TASKS = ['relative_energy_eV_per_atom','forces_eV_per_A','stress_GPa','magnetic_projection_muB']


def predict_structure(run, calc, model, row):
    import numpy as np
    from ase import units
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    structure = Structure.from_dict(row['structure'])
    n = len(structure)
    if n != row['n_atoms']:
        raise ValueError('Structure atom count changed')
    if 'chgnet' in run['variant']:
        graph = model.graph_converter(structure).to(next(model.parameters()).device)
        output = model([graph], task='efsm')
        energy = output['e'].detach().cpu().numpy().reshape(-1)
        if energy.size != 1:
            raise ValueError('Expected a single structure prediction')
        energy = float(energy[0])/(1 if model.is_intensive else n)
        forces = output['f'][0].detach().cpu().numpy()
        stress = output['s'][0].detach().cpu().numpy()
        magnetic = output['m'][0].detach().cpu().numpy().reshape(-1)
    else:
        atoms = AseAtomsAdaptor.get_atoms(structure)
        data = calc._atoms_to_batch(atoms).to_dict()
        output = model(data, training=False, compute_force=True, compute_stress=True)
        energy = output['energy'].detach().cpu().numpy().reshape(-1)
        if energy.size != 1:
            raise ValueError('Expected a single structure prediction')
        energy = float(energy[0])/n
        forces = output['forces'].detach().cpu().numpy()
        stress = output['stress'].detach().cpu().numpy().reshape(3,3)/units.GPa
        magnetic = (output['magnetic_moment_magnitude'].detach().cpu().numpy().reshape(-1)
                    if run['variant'] in ['magnetic','fusion'] else None)
    if forces.shape != (n,3) or stress.shape != (3,3) or (magnetic is not None and magnetic.shape != (n,)):
        raise ValueError('Unexpected prediction shapes')
    if not all(np.isfinite(x).all() for x in [energy,forces,stress]+([] if magnetic is None else [magnetic])):
        raise FloatingPointError('Nonfinite model output')
    return dict(energy_eV_per_atom=energy,forces_eV_per_A=forces.tolist(),stress_GPa=stress.tolist(),
                magnetic_magnitude_muB=None if magnetic is None else magnetic.tolist())


def compare(prediction, row, reference, anchor):
    if row['evaluation_group'] != anchor['evaluation_group']:
        raise ValueError('Relative energy anchor has a different reference condition')
    value = relative_energy_error(prediction['energy_eV_per_atom'],reference['energy_eV_per_atom'],
                                  row['raw_energy_per_atom_eV'],anchor['raw_energy_per_atom_eV'])
    errors = {task:None for task in TASKS}
    errors[TASKS[0]] = error_stats([value],[0.])
    flatten = lambda x:[v for line in x for v in line]
    for task in TASKS[1:3]:
        if task in row:
            errors[task] = error_stats(flatten(prediction[task]),flatten(row[task]))
    if row.get('magnetic_mask') and prediction['magnetic_magnitude_muB'] is not None:
        ids = [i for i,known in enumerate(row['magnetic_mask']) if known]
        errors[TASKS[3]] = error_stats([prediction['magnetic_magnitude_muB'][i] for i in ids],
                                       [row['magnetic_magnitude_muB'][i] for i in ids])
    return dict(source_id=row['source_id'],evaluation_group=row['evaluation_group'],
        volume_per_atom_A3=row['volume_per_atom_A3'],predicted=prediction,
        dft_relative_energy_eV_per_atom=row['raw_energy_per_atom_eV']-anchor['raw_energy_per_atom_eV'],
        model_relative_energy_eV_per_atom=prediction['energy_eV_per_atom']-reference['energy_eV_per_atom'],
        errors=errors)


def summarize(rows):
    metrics = {}
    for task in TASKS:
        values = [row['errors'][task] for row in rows if row['errors'][task] is not None]
        metrics[task] = None if not values else dict(labeled_structures=len(values),
            structure_macro_MAE=statistics.fmean(v['mae'] for v in values),
            structure_macro_RMSE=math.sqrt(statistics.fmean(v['mse'] for v in values)))
    return dict(n_structures=len(rows),metrics=metrics)


def audited_data(registration):
    manifest = read(FOLDER/'manifest.json')
    if sha(FOLDER.parent/'paper_SMO.tar.gz') != manifest['source_archive_sha256']:
        raise ValueError('Source archive changed')
    if sha(FOLDER/'qha_reference.json') != manifest['qha_reference_sha256']:
        raise ValueError('QHA metadata changed')
    qha = read(FOLDER/'qha_reference.json')
    groups, anchors = collections.defaultdict(list), {}
    for kind in ['qha','relaxation']:
        name=kind+'_records';path=FOLDER/(name+'.jsonl')
        if sha(path) != manifest['records_sha256'][name]:
            raise ValueError('Prepared labels changed')
        for row in [json.loads(line) for line in path.read_text().splitlines()]:
            row['evaluation_group']=kind+'/'+row['source_group']
            groups[row['evaluation_group']].append(row)
        metadata = qha if kind=='qha' else manifest['relaxation_groups']
        for group,values in metadata.items():
            if kind=='relaxation' and not values['manual_EFS_comparison_passed']:
                raise ValueError('Raw-label check incomplete')
            key=kind+'/'+group
            anchors[key]=next(row for row in groups[key] if row['source_id']==values['reference_source_id'])
    for key,rows in groups.items():
        if len({row['source_id'] for row in rows})!=len(rows):
            raise ValueError('Repeated source IDs')
    return dict(groups),anchors,manifest


def overlap_audit(groups, registration):
    from pymatgen.core import Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher,ElementComparator
    settings=dict(ltol=1e-5,stol=1e-4,angle_tol=.01,primitive_cell=True,scale=False,
                  attempt_supercell=True,allow_subset=False)
    matcher=StructureMatcher(comparator=ElementComparator(),**settings)
    mp=[]
    for split,checksum in registration['data_sha256'].items():
        p=ROOT/f'data/mptrj/prepared/{split}.jsonl'
        if sha(p)!=checksum:raise ValueError('MPtrj split changed')
        for row in [json.loads(line) for line in p.read_text().splitlines()]:
            if row['formula']=='SrMnO3':
                s=Structure.from_dict(row['structure']);mp.append((split,row['frame_id'],s))
    matches=[];candidates=0
    for group,rows in groups.items():
        for row in rows:
            s=Structure.from_dict(row['structure']);volume=s.volume/len(s)
            for split,frame,reference in mp:
                if abs((reference.volume/len(reference))/volume-1)>1e-3:continue
                candidates+=1
                if matcher.fit(s,reference,symmetric=True):
                    matches.append(dict(group=group,source_id=row['source_id'],split=split,frame_id=frame))
    return dict(settings=settings,volume_relative_filter=1e-3,candidates=candidates,matches=matches,
        mptrj_structures=len(mp),external_structures=sum(map(len,groups.values())),
        mptrj_split_sha256=registration['data_sha256'],external_manifest_sha256=sha(FOLDER/'manifest.json'),
        scope='Strict equivalence to the selected 47 SrMnO3 frames; not a global foundation-pretraining audit')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'results/external_srmno3_20261116')
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();os.chdir(ROOT)
    selected,registration=locked_runs(ROOT)
    groups,anchors,manifest=audited_data(registration)
    audit=overlap_audit(groups,registration)
    runs=selected+[dict(variant='frozen_mace',seed=None),dict(variant='frozen_chgnet',seed=None)]
    initial={}
    for family in ['mace','chgnet']:
        hashes={read(ROOT/run['output']/'manifest.json')['initialization_state_dict_sha256'] for run in selected
                if ('chgnet' in run['variant'])==(family=='chgnet')}
        if len(hashes)!=1:raise ValueError('Inconsistent foundation initialization')
        initial[family]=hashes.pop()
    protocol=dict(runs=runs,registration=registration,external_manifest=manifest,overlap_audit=audit,
        anchors={key:row['source_id'] for key,row in anchors.items()},initialization_hashes=initial,
        scripts_sha256={name:sha(Path(__file__).with_name(name)) for name in
                        ['evaluate_external_srmno3.py','evaluate_bounded_test.py','evaluate_external_cspbi3.py']},
        settings_scope='PBEsol, separate U/spin references. U and magnetic order are not model inputs; functional and pseudopotentials differ from MPtrj',
        relative_energy='Within-group differences against published zero-strain cell (QHA) or final relaxation frame; no fitted offsets',
        magnetic_scope='Absolute QE magn: site projections vs model outputs trained on VASP projections; cross-definition diagnostic only',
        selection_scope='All previously locked checkpoints, no changes based on these data',
        missing_targets='QHA rows have E targets only; absent F/S/M remain null; all groups reported separately')
    if args.check_only:
        print(json.dumps(dict(ready=True,models=len(runs),groups={k:len(v) for k,v in groups.items()},audit=audit)));return
    if not 1<=len([v for v in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if v.strip()])<=2:
        raise ValueError('Explicit one/two GPU limit required')
    import numpy as np
    import torch
    if args.output.exists():
        if not args.resume or read(args.output/'protocol.json')!=protocol:
            raise ValueError('Resume requires identical registered protocol')
    else:
        if args.resume:raise ValueError('No existing run')
        args.output.mkdir(parents=True);dump(args.output/'protocol.json',protocol)
    all_outputs={};summaries={}
    for run in runs:
        name=run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
        finish=args.output/(name+'.json');path=args.output/(name+'.predictions.jsonl')
        if finish.exists():
            saved=read(finish)
            if saved['run']!=run or sha(path)!=saved['predictions_sha256']:raise ValueError('Completed result changed')
            summaries[name]=saved;all_outputs[name]=[json.loads(line) for line in path.read_text().splitlines()];continue
        dump(args.output/'status.json',dict(phase='evaluating',pid=os.getpid(),model=name,completed_models=len(all_outputs)))
        calc,model=restore(run,ROOT,'SrMnO3')
        if not run.get('output'):
            h=hashlib.sha256()
            for key,value in sorted(model.state_dict().items()):h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
            if h.hexdigest()!=initial['chgnet' if 'chgnet' in run['variant'] else 'mace']:raise ValueError('Foundation weights changed')
        predictions=[];failures=[];started=time.time()
        for group,rows in groups.items():
            anchor=anchors[group];reference=predict_structure(run,calc,model,anchor)
            ase=ase_prediction(calc,anchor)
            for key in ase:np.testing.assert_allclose(reference[key],ase[key],rtol=2e-5 if 'chgnet' in run['variant'] else 1e-10,atol=2e-5 if 'chgnet' in run['variant'] else 1e-9)
            for row in rows:
                try:
                    prediction=reference if row['source_id']==anchor['source_id'] else predict_structure(run,calc,model,row)
                    predictions.append(compare(prediction,row,reference,anchor))
                except Exception as exc:
                    failures.append(dict(evaluation_group=group,source_id=row['source_id'],error=repr(exc)))
                    calc.reset();gc.collect();torch.cuda.empty_cache()
        path.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in predictions))
        saved=dict(run=run,groups={key:summarize([v for v in predictions if v['evaluation_group']==key]) for key in groups},
            failures=failures,predictions_sha256=sha(path),seconds=time.time()-started,ase_interface_comparison_passed=True)
        dump(finish,saved);summaries[name]=saved;all_outputs[name]=predictions
        print(json.dumps(dict(model=name,successful=len(predictions),failed=len(failures))),flush=True)
        del model,calc;gc.collect();torch.cuda.empty_cache()
    comparisons={}
    for group,rows in groups.items():
        common=set.intersection(*[{r['source_id'] for r in values if r['evaluation_group']==group} for values in all_outputs.values()])
        comparison={name:summarize([r for r in values if r['evaluation_group']==group and r['source_id'] in common]) for name,values in all_outputs.items()}
        aggregated={}
        for variant in sorted({r['variant'] for r in runs}):
            names=[name for name in comparison if name==variant or name.startswith(variant+'_seed')]
            aggregated[variant]={task:None if comparison[names[0]]['metrics'][task] is None else
                moment([comparison[name]['metrics'][task]['structure_macro_MAE'] for name in names]) for task in TASKS}
        comparisons[group]=dict(expected_structures=len(rows),common_structures=len(common),common_ids=sorted(common),
            by_model=comparison,seed_aggregates=aggregated)
    locked_runs(ROOT);audited_data(registration)
    dump(args.output/'completed.json',dict(models=len(runs),groups=comparisons,
        failure_counts={name:len(v['failures']) for name,v in summaries.items()},no_training_updates=True,
        no_pooled_U_or_spin_score=True,source_and_ase_checks_passed=True))
    dump(args.output/'status.json',dict(phase='complete',pid=os.getpid(),models=len(runs)))


if __name__=='__main__':main()
