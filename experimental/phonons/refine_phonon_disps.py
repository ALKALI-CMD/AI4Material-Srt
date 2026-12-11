"""Resolve displacement convergence at the largest already-registered supercell.

This is a numerical follow-up, not a new model/checkpoint search. Keep the parent
benchmark, its failures, and the same pre-existing convergence thresholds.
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
from evaluate_external_phonons import ROOT,SOURCE,analyze_case
from evaluate_bounded_test import read,dump,sha,locked_runs,restore


def main():
    import numpy as np
    import phonopy
    import torch
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    os.chdir(ROOT)
    parent=ROOT/'results/external_phonon_cspbi3_20261116';output=ROOT/'results/phonon_displacement_refinement_20261116'
    complete=read(parent/'completed.json');registered=read(parent/'protocol.json')
    if complete['models']!=20 or complete['model_cases']!=100:raise ValueError('Parent benchmark incomplete')
    selected,registration=locked_runs(ROOT)
    if registration!=registered['registration']:raise ValueError('Training registration changed')
    cases=[dict(name='sc352_d005',supercell=[3,5,2],distance=.005),dict(name='sc352_d0025',supercell=[3,5,2],distance=.0025)]
    protocol=dict(parent_completed_sha256=sha(parent/'completed.json'),parent_protocol_sha256=sha(parent/'protocol.json'),
        runs=registered['runs'],cases=cases,thresholds={k:v for k,v in registered['convergence'].items() if k.startswith('displacement_')},
        scope='Post-benchmark numerical convergence at 600 atoms; all locked models retained. No retuning and no replacement of parent benchmark results.',
        scripts_sha256={name:sha(Path(__file__).with_name(name)) for name in ['refine_phonon_displacements.py','evaluate_external_phonons.py','evaluate_bounded_test.py']})
    if output.exists():
        if not args.resume or read(output/'protocol.json')!=protocol:raise ValueError('Resume requires the same protocol')
    else:
        output.mkdir();dump(output/'protocol.json',protocol)
    if not 1<=len([v for v in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if v.strip()])<=2:raise ValueError('GPU limit required')
    source=phonopy.load(SOURCE/'phonopy_params.yaml.xz',produce_fc=False,is_nac=True)
    reference=np.load(SOURCE/'prepared/reference.npz');qpoints=reference['qpoints'];count=registered['reference_manifest']['grid_qpoints']
    results={}
    for run in registered['runs']:
        name=run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
        calc=model=None
        for case in cases:
            prefix=output/(name+'__'+case['name']);finish=prefix.with_suffix('.json');arrays_path=prefix.with_suffix('.npz')
            if finish.exists():
                previous=read(finish)
                if previous['run']!=run or sha(arrays_path)!=previous['arrays_sha256']:raise ValueError('Completed case changed')
                continue
            if model is None:
                calc,model=restore(run,ROOT,'CsPbI3')
                if not run.get('output'):
                    h=hashlib.sha256()
                    for key,value in sorted(model.state_dict().items()):h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
                    if h.hexdigest()!=registered['initialization_hashes']['chgnet' if 'chgnet' in run['variant'] else 'mace']:raise ValueError('Frozen model identity changed')
            dump(output/'status.json',dict(phase='evaluating',pid=os.getpid(),model=name,case=case['name'],completed_models=len(results)))
            start=time.time();value,arrays=analyze_case(calc,source,case,qpoints,reference,count)
            np.savez_compressed(arrays_path,**arrays);dump(finish,dict(run=run,**value,seconds=time.time()-start,arrays_sha256=sha(arrays_path)))
            print(json.dumps(dict(model=name,case=case['name'],complete=True)),flush=True)
            del arrays;gc.collect();torch.cuda.empty_cache()
        previous=np.load(parent/(name+'__sc352_d010.npz'))['frequencies_no_nac_THz'][:count]
        previous_name='sc352_d010';comparisons={}
        for case in cases:
            current=np.load(output/(name+'__'+case['name']+'.npz'))['frequencies_no_nac_THz'][:count]
            error=current-previous;maximum=float(abs(error).max());rms=float(np.sqrt(np.mean(error**2)))
            comparisons[previous_name+'__'+case['name']]=dict(max_frequency_difference_THz=maximum,RMS_frequency_difference_THz=rms,
                passed=maximum<=protocol['thresholds']['displacement_max_THz'] and rms<=protocol['thresholds']['displacement_RMS_THz'],
                minimum_frequency_THz=float(current.min()),modes_below_minus_0p1_THz=int((current<-.1).sum()),
                sorted_frequency_RMSE_vs_published_DFT_THz=float(np.sqrt(np.mean((current-reference['frequencies_no_nac_THz'][:count])**2))))
            previous=current;previous_name=case['name']
        results[name]=dict(run=run,comparisons=comparisons)
        dump(output/(name+'.summary.json'),results[name])
        del calc,model;gc.collect();torch.cuda.empty_cache()
    locked_runs(ROOT)
    if sha(parent/'completed.json')!=protocol['parent_completed_sha256']:raise ValueError('Parent results changed')
    dump(output/'completed.json',dict(models=len(results),cases=40,results=results,scope=protocol['scope']))
    dump(output/'status.json',dict(phase='complete',pid=os.getpid(),models=len(results)))


if __name__=='__main__':main()
