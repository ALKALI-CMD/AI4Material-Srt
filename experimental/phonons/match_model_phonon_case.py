"""Resumable model forces on the exact registered DFT displacement panel.

An inference worker supplies an already locked calculator and checkpoint hash.
This module neither relaxes the DFT geometry nor selects model checkpoints.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import numpy as np
import matched_phonon_core as harmonic
from qe_matched_phonons import dump,read,sha


def geometry_record(atoms,case):
    ph,mapping=harmonic.build(atoms,case['repeats'],case['distance_A'])
    harmonic.assert_displacement_panel(ph)
    return ph,dict(case=case,mapping=mapping,
        displacements=[dict(number=int(r['number']),displacement=np.asarray(r['displacement']).tolist())
                       for r in ph.dataset['first_atoms']],supercell_atoms=len(ph.supercell))


def calculate_case(calc,atoms,case,directory,checkpoint_identity,reference_identity,qpoints=harmonic.QPOINTS):
    """Hash each full force array; resume only explicitly committed samples."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    ph,geometry=geometry_record(atoms,case)
    expected=dict(geometry=geometry,checkpoint=checkpoint_identity,reference=reference_identity,
        qpoints=np.asarray(qpoints).tolist(),core_sha256=sha(Path(harmonic.__file__)))
    progress_path=directory/'progress.json'
    if progress_path.exists():
        progress=read(progress_path)
        if progress['identity']!=expected:raise ValueError('Cached model/reference geometry or checkpoint changed')
    else:
        progress=dict(identity=expected,force_sha256={});dump(progress_path,progress)
    completion=directory/'completed.json'
    if completion.exists():
        old=read(completion)
        if old['progress_sha256']!=sha(progress_path) or old['arrays_sha256']!=sha(directory/'phonons.npz'):
            raise ValueError('Completed model phonon artifact changed')
    names=['baseline']+[f'displaced_{i:04d}' for i in range(6*len(atoms))]
    if not set(progress['force_sha256']).issubset(names):raise ValueError('Unknown force sample in cache')
    forces=[]
    for name,cell in zip(names,[ph.supercell,*ph.supercells_with_displacements]):
        target=directory/(name+'.npy')
        if name in progress['force_sha256']:
            if sha(target)!=progress['force_sha256'][name]:raise ValueError('Cached model force array changed')
            force=np.load(target,allow_pickle=False)
        else:
            if target.exists():raise FileExistsError('Uncommitted model force array requires diagnosis')
            a=harmonic.ase_supercell(cell);a.calc=calc;force=np.asarray(a.get_forces())
            if force.shape!=(len(cell),3) or not np.isfinite(force).all():raise ValueError('Invalid model force array')
            with target.open('xb') as output:np.save(output,force)
            progress['force_sha256'][name]=sha(target);dump(progress_path,progress)
        if force.shape!=(len(cell),3) or not np.isfinite(force).all():raise ValueError('Invalid cached force coverage')
        forces.append(force)
    if completion.exists():
        with np.load(directory/'phonons.npz',allow_pickle=False) as saved:arrays={k:saved[k].copy() for k in saved.files}
        np.testing.assert_array_equal(arrays['undisplaced_forces'],forces[0])
        np.testing.assert_array_equal(arrays['displaced_forces'],forces[1:])
        return arrays,old
    arrays,metrics=harmonic.reconstruct(ph,forces[1:],forces[0],qpoints)
    np.savez_compressed(directory/'phonons.npz',**arrays)
    result=dict(passed=True,metrics=metrics,progress_sha256=sha(progress_path),arrays_sha256=sha(directory/'phonons.npz'),
        interpretation='Model Hessian at unchanged DFT geometry. The residual model force is reported; this is not necessarily a model equilibrium or evidence of a material ground state.')
    dump(completion,result);return arrays,result


def compare_matched(model_directory,dft_directory,dft_reference_sha256):
    """Reject differing geometry, masses, displacement basis or q coverage."""
    model_directory,dft_directory=map(Path,[model_directory,dft_directory])
    result=read(model_directory/'completed.json');progress=read(model_directory/'progress.json')
    reference=read(dft_directory/'completed.json');geometry=read(dft_directory/'geometry.json')
    if not result['passed'] or not reference['passed']:raise ValueError('Reconstruction failed')
    for folder,row in [(model_directory,result),(dft_directory,reference)]:
        if sha(folder/'phonons.npz')!=row['arrays_sha256'] or sha(folder/'progress.json')!=row['progress_sha256']:
            raise ValueError('Comparison artifact changed')
    if sha(dft_directory/'geometry.json')!=reference['geometry_sha256']:raise ValueError('DFT geometry changed')
    expected=progress['identity']['geometry']
    if any(geometry[k]!=expected[k] for k in expected):raise ValueError('Model/DFT geometry, masses or displacements differ')
    if progress['identity']['reference']['selected_reference_sha256']!=dft_reference_sha256:
        raise ValueError('Different selected DFT reference')
    with np.load(model_directory/'phonons.npz',allow_pickle=False) as a,np.load(dft_directory/'phonons.npz',allow_pickle=False) as b:
        for field in ['qpoints','displacements_atom_index','displacements_A']:np.testing.assert_array_equal(a[field],b[field])
        comparison=harmonic.mode_comparison(a['frequencies_THz'],a['eigenvectors'],b['frequencies_THz'],b['eigenvectors'])
    return dict(comparison=comparison,model_completion_sha256=sha(model_directory/'completed.json'),
        DFT_completion_sha256=sha(dft_directory/'completed.json'),reference_sha256=dft_reference_sha256,
        scope='One exactly matched case. Separate DFT and model size/displacement convergence gates are required before a final spectral claim.')
