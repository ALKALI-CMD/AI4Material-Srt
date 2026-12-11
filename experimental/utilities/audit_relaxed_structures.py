"""Reload each chosen cell and checkpoint in a separate process; replay E/F/S."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import gc
import hashlib
import os
from pathlib import Path
import numpy as np
from evaluate_bounded_test import dump,read,sha,locked_runs,restore
from relax_physical_structures import assess
from summarize_structural_relaxation import load_atoms

ROOT=Path(__file__).resolve().parents[2]
FOLDER=ROOT/'results/structural_relaxation_20261116'


def main():
    if not 1<=len([v for v in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if v])<=2:
        raise ValueError('Explicit one/two GPU limit required')
    import torch
    locked_runs(ROOT)
    protocol=read(FOLDER/'protocol.json');complete=read(FOLDER/'completed.json')
    if sha(FOLDER/'protocol.json')!=complete['protocol_sha256']:raise ValueError('Protocol changed')
    audit={}
    for system,models in complete['downstream_structures'].items():
        for name,choice in models.items():
            key=choice['chosen_case']
            if key is None:continue
            dump(FOLDER/'audit_status.json',dict(pid=os.getpid(),phase='replaying',case=key,completed=len(audit)))
            saved=read(FOLDER/(key+'.json'))
            if sha(FOLDER/(key+'.json'))!=complete['result_sha256'][key]:raise ValueError('Result changed')
            for filename,digest in saved['artifacts_sha256'].items():
                if sha(FOLDER/key/filename)!=digest:raise ValueError('Artifact changed')
            calc,model=restore(saved['run'],ROOT,protocol['source_structures'][system]['formula'])
            if not saved['run'].get('output'):
                h=hashlib.sha256()
                for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
                family='chgnet' if 'chgnet' in saved['run']['variant'] else 'mace'
                if h.hexdigest()!=protocol['initialization_state_dict_sha256'][family]:raise ValueError('Foundation changed')
            atoms=load_atoms(FOLDER/key/'final_structure.json');atoms.calc=calc
            actual=assess(atoms,protocol['settings']);deltas={}
            chg='chgnet' in saved['run']['variant']
            for field in ['energy_total_eV','force_max_eV_per_A','stress_GPa']:
                delta=float(abs(np.asarray(actual[field])-np.asarray(saved['final'][field])).max())
                tolerance=(1e-3 if field=='energy_total_eV' else 5e-5) if chg else 1e-8
                if delta>tolerance:raise ValueError(f'Replay differs: {key} {field} {delta}')
                deltas[field]=dict(max_absolute_difference=delta,tolerance=tolerance)
            if not actual['thresholds_passed']:raise ValueError('Replayed cell fails physical thresholds')
            audit[key]=dict(passed=True,replay_differences=deltas,actual=actual)
            del atoms,calc,model;gc.collect();torch.cuda.empty_cache()
    locked_runs(ROOT)
    dump(FOLDER/'independent_replay_audit.json',dict(cases=len(audit),all_passed=True,results=audit,
        script_sha256=sha(Path(__file__)),completion_sha256=sha(FOLDER/'completed.json'),
        scope='Fresh calculator/model loads and E/F/S replay at all 80 chosen cells; artifact hashes and training locks rechecked. No Hessian positivity claim.'))
    dump(FOLDER/'audit_status.json',dict(pid=os.getpid(),phase='complete',cases=len(audit)))
    print('Independent relaxed-cell replay passed:',len(audit),flush=True)


if __name__=='__main__':main()
