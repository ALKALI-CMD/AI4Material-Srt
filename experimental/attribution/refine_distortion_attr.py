"""Post-benchmark quadrature refinement; retain all primary failed checks."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import gc
import hashlib
import os
from pathlib import Path
import numpy as np
from evaluate_bounded_test import dump,read,sha,locked_runs,restore
from distortion_paths import integrate_path

ROOT=Path(__file__).resolve().parents[2]
PARENT=ROOT/'results/distortion_paths_20261116'
OUT=ROOT/'results/distortion_attribution_refinement_20261116'


def main():
    import torch
    if not 1<=len([x for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x])<=2:raise ValueError('Explicit one/two GPU limit required')
    locked_runs(ROOT)
    complete=read(PARENT/'completed.json');parent=read(PARENT/'protocol.json')
    cases=[]
    for key,digest in complete['result_sha256'].items():
        if sha(PARENT/(key+'.json'))!=digest:raise ValueError('Parent output changed')
        d=read(PARENT/(key+'.json'))
        for mode,curve in d['curves'].items():
            if not curve['attribution']['32']['passed']:
                cases.append(dict(parent_key=key,run=d['run'],system=d['system'],mode=mode,original=curve['attribution']['32']))
    protocol=dict(parent_completion_sha256=sha(PARENT/'completed.json'),parent_protocol_sha256=sha(PARENT/'protocol.json'),
        cases=cases,quadratures=[64,128,256],relative_tolerance=.001,absolute_tolerance_eV=1e-5,
        scripts_sha256={n:sha(Path(__file__).with_name(n)) for n in ['refine_distortion_attribution.py','distortion_paths.py']},
        scope='Numerical follow-up after 32-point failures; no model/checkpoint changes; original 12 failures retained. Failure after refinement may need a separate continuity investigation.')
    if OUT.exists():raise FileExistsError('Existing refinement must be inspected before recovery')
    OUT.mkdir();dump(OUT/'protocol.json',protocol)
    results={}
    for case in cases:
        key=case['parent_key']+'__'+case['mode'];dump(OUT/'status.json',dict(pid=os.getpid(),phase='integrating',case=key,completed=len(results)))
        calc,model=restore(case['run'],ROOT,parent['sources'][case['system']]['formula'])
        if not case['run'].get('output'):
            h=hashlib.sha256()
            for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
            if h.hexdigest()!=parent['initialization_hashes']['chgnet' if 'chgnet' in case['run']['variant'] else 'mace']:raise ValueError('Foundation changed')
        source=parent['sources'][case['system']];endpoint=parent['amplitudes'][case['mode']][-1]
        delta=case['original']['energy_difference_eV'];previous=np.array(case['original']['atom_attribution_eV']);values={}
        for points in protocol['quadratures']:
            a=integrate_path(calc,source['formula'],source['path_volume_per_formula_A3'],case['mode'],endpoint,points)
            residual=float(a.sum()-delta);tolerance=max(protocol['absolute_tolerance_eV'],protocol['relative_tolerance']*abs(delta))
            values[str(points)]=dict(atom_attribution_eV=a.tolist(),sum_eV=float(a.sum()),residual_eV=residual,
                relative_residual=abs(residual)/max(abs(delta),1e-12),passed=abs(residual)<=tolerance,
                max_atom_difference_from_previous_eV=float(abs(a-previous).max()),tolerance_eV=tolerance)
            previous=a
        results[key]=dict(case=case,quadratures=values);dump(OUT/(key+'.json'),results[key])
        print(key,values['256']['relative_residual'],values['256']['passed'],flush=True)
        del calc,model;gc.collect();torch.cuda.empty_cache()
    locked_runs(ROOT)
    dump(OUT/'completed.json',dict(cases=len(results),passed_at_256=sum(d['quadratures']['256']['passed'] for d in results.values()),results=results,
        protocol_sha256=sha(OUT/'protocol.json'),parent_unchanged=sha(PARENT/'completed.json')==protocol['parent_completion_sha256']))
    dump(OUT/'status.json',dict(pid=os.getpid(),phase='complete',cases=len(results)))


if __name__=='__main__':main()
