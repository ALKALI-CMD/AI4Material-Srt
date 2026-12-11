"""Preserved follow-up: converge successive ASR/permutation corrections.

Phonopy's traditional compact-FC correction alternates two projections. One
iteration left a 3.386e-6 eV/A^2 row residual on the first real relaxed cell;
ten iterations gave 1.962e-14. Keep the original 1e-8 acceptance threshold.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import equilibrium_phonons as core

PARENT=core.OUT
OUT=core.ROOT/'results/equilibrium_phonons_asr_refinement_20261116'


def reconstruct(ph,forces,baseline,full=False):
    ph.forces=np.asarray(forces)-np.asarray(baseline)[None,:,:]
    ph.produce_force_constants(calculate_full_force_constants=full,fc_calculator='traditional',show_drift=False)
    raw=ph.force_constants.copy()
    ph.symmetrize_force_constants(level=10,show_drift=False,use_symfc_projector=False)
    corrected=ph.force_constants.copy()
    residual=float(abs(corrected.sum(axis=1)).max())
    if residual>1e-8:raise ValueError('ASR residual still exceeds original 1e-8 eV/A^2 limit after 10 iterations')
    return raw,corrected


def register():
    old=core.read(PARENT/'protocol.json')
    if core.sha(Path(__file__).with_name('equilibrium_phonons.py'))!=old['scripts_sha256']['equilibrium_phonons.py']:
        raise ValueError('Original experiment code changed')
    # Verify the failed worker is absent, not merely slow or temporarily silent.
    receipt=core.read(PARENT/'launch.json')
    process=Path('/proc')/str(receipt['pid'])/'cmdline'
    if process.exists() and b'equilibrium_phonons.py' in process.read_bytes():
        raise RuntimeError('Original worker is still alive')
    log=(PARENT/'worker.log').read_text()
    if 'Acoustic sum rule residual exceeds' not in log:raise ValueError('Expected preserved ASR failure not found')
    core.OUT=OUT;core.register()
    protocol=core.read(OUT/'protocol.json')
    protocol['settings']=protocol['settings'].replace('ASR level=1','ASR level=10')
    protocol['scripts_sha256'][Path(__file__).name]=core.sha(Path(__file__))
    copied={}
    for progress_path in PARENT.glob('*/*/progress.json'):
        progress=core.read(progress_path);source=progress_path.parent;relative=source.relative_to(PARENT);target=OUT/relative
        target.mkdir(parents=True)
        for name,digest in progress['force_files'].items():
            path=source/(name+'.npy')
            if core.sha(path)!=digest:raise ValueError('Original force bytes changed')
            shutil.copy2(path,target/path.name);copied[str(path.relative_to(PARENT))]=digest
        shutil.copy2(progress_path,target/'progress.json');copied[str(progress_path.relative_to(PARENT))]=core.sha(progress_path)
    protocol['numerical_followup']=dict(parent_protocol_sha256=core.sha(PARENT/'protocol.json'),parent_log_sha256=core.sha(PARENT/'worker.log'),
        parent_folder=str(PARENT.relative_to(core.ROOT)),reason='Alternating translation/permutation projections were not converged at level=1; level=10 checked. Same forces, geometry, thresholds, models and physical scope.',
        reused_force_cache_sha256=copied,ASR_level=10,original_acceptance_limit_eV_per_A2=1e-8)
    core.dump(OUT/'protocol.json',protocol)
    print(json.dumps(dict(refinement_registered=True,reused_force_arrays=len(copied)-1,total_cases=protocol['total_cases'])))


if __name__=='__main__':
    if '--register' in sys.argv:register()
    else:
        core.OUT=OUT;core.reconstruct=reconstruct;core.main()
