"""Locked-model curvature benchmark at the published delta-CsPbI3 geometry.

The reference functional is PBEsol. These are curvatures at a shared geometry,
not automatically equilibrium phonons of the trained models. Model relaxation
and the black perovskite phases are separate experiments.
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
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.physics-packages/phonopy-4.10'))
from evaluate_bounded_test import dump,locked_runs,read,restore,sha

SOURCE=ROOT/'data/external/mdr_89f94646_cspbi3_phonon'
CASES=[dict(name='sc231_d010',supercell=[2,3,1],distance=.01),
       dict(name='sc231_d005',supercell=[2,3,1],distance=.005),
       dict(name='sc231_d020',supercell=[2,3,1],distance=.02),
       dict(name='sc242_d010',supercell=[2,4,2],distance=.01),
       dict(name='sc352_d010',supercell=[3,5,2],distance=.01)]


def atoms_from_cell(cell):
    from ase import Atoms
    return Atoms(symbols=cell.symbols,cell=cell.cell,scaled_positions=cell.scaled_positions,masses=cell.masses,pbc=True)


def model_forces(calc,cell):
    import numpy as np
    atoms=atoms_from_cell(cell);atoms.calc=calc
    forces=atoms.get_forces()
    if forces.shape!=(len(atoms),3) or not np.isfinite(forces).all():raise ValueError('Invalid forces')
    return forces


def build_phonon(source,case):
    import numpy as np
    import phonopy
    ph=phonopy.Phonopy(source.unitcell.copy(),np.diag(case['supercell']),primitive_matrix=source.primitive_matrix)
    ph.generate_displacements(distance=case['distance'],is_plusminus=True,is_diagonal=False)
    first=ph.dataset['first_atoms']
    for record in first:
        if not any(other['number']==record['number'] and np.allclose(other['displacement'],-record['displacement'],rtol=0,atol=1e-12) for other in first):
            raise ValueError('Central-difference displacement is missing its opposite')
    return ph


def mode_comparison(frequencies,vectors,reference_frequencies,reference_vectors):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    delta=frequencies-reference_frequencies
    matched=[];subspace=[];mode_overlaps=[]
    for freq,vec,ref_freq,ref_vec in zip(frequencies,vectors,reference_frequencies,reference_vectors):
        overlap=abs(ref_vec.conj().T@vec)**2
        rows,cols=linear_sum_assignment(-overlap)
        if not np.array_equal(rows,np.arange(len(freq))):raise ValueError('Incomplete mode assignment')
        matched.extend((freq[cols]-ref_freq).tolist());mode_overlaps.extend(overlap[rows,cols].tolist())
        # Degenerate reference eigenvectors are basis dependent. Compare their
        # spans, grouping adjacent DFT frequencies separated by less than .05 THz.
        groups=np.split(np.arange(len(freq)),np.where(np.diff(ref_freq)>.05)[0]+1)
        for group in groups:
            singular=np.linalg.svd(ref_vec[:,group].conj().T@vec[:,cols[group]],compute_uv=False)
            subspace.extend((singular**2).tolist())
    return dict(sorted_frequency_MAE_THz=float(abs(delta).mean()),sorted_frequency_RMSE_THz=float(np.sqrt((delta**2).mean())),
        sorted_frequency_max_error_THz=float(abs(delta).max()),
        overlap_matched_frequency_RMSE_THz=float(np.sqrt(np.mean(np.array(matched)**2))),
        mean_matched_mode_squared_overlap=float(np.mean(mode_overlaps)),
        mean_degenerate_subspace_squared_overlap=float(np.mean(subspace)),
        dft_degeneracy_gap_THz=.05,model_minimum_frequency_THz=float(frequencies.min()),
        model_modes_below_minus_0p1_THz=int((frequencies<-.1).sum()),
        reference_modes_below_minus_0p1_THz=int((reference_frequencies<-.1).sum()),
        imaginary_mode_agreement_fraction=float(np.mean((frequencies<-.1)==(reference_frequencies<-.1))))


def source_force_comparison(calc,source):
    import numpy as np
    data=source.dataset['first_atoms']
    expected=np.array([r['forces'] for r in data])
    predicted=np.array([model_forces(calc,cell) for cell in source.supercells_with_displacements])
    pairs=[];seen=set()
    for i,row in enumerate(data):
        for j,other in enumerate(data):
            if j<=i or (i,j) in seen:continue
            if other['number']==row['number'] and np.allclose(other['displacement'],-row['displacement'],rtol=0,atol=1e-12):
                distance=np.linalg.norm(row['displacement'])
                pairs.append(((predicted[i]-predicted[j])-(expected[i]-expected[j]))/(2*distance));seen.add((i,j))
    error=predicted-expected
    return predicted,dict(displacements=len(predicted),absolute_force_MAE_eV_per_A=float(abs(error).mean()),
        absolute_force_RMSE_eV_per_A=float(np.sqrt((error**2).mean())),central_source_pairs=len(pairs),
        paired_force_derivative_RMSE_eV_per_A2=None if not pairs else float(np.sqrt(np.mean(np.array(pairs)**2))))


def analyze_case(calc,source,case,qpoints,reference,grid_count):
    import numpy as np
    ph=build_phonon(source,case)
    baseline=model_forces(calc,ph.supercell)
    raw_forces=np.array([model_forces(calc,cell) for cell in ph.supercells_with_displacements])
    ph.forces=raw_forces-baseline[None,:,:]
    ph.produce_force_constants(calculate_full_force_constants=True,fc_calculator='traditional',show_drift=False)
    raw_fc=ph.force_constants.copy();ph.symmetrize_force_constants(show_drift=False)
    asr_fc=ph.force_constants.copy()
    if float(np.max(abs(asr_fc.sum(axis=1))))>1e-8:raise ValueError('Acoustic sum rule residual is excessive')
    primary=case['name']=='sc231_d010'
    q=qpoints if primary else qpoints[:grid_count]
    modes=ph.run_qpoints(q,with_eigenvectors=primary)
    frequencies=modes.frequencies.copy()
    arrays=dict(frequencies_no_nac_THz=frequencies,raw_force_constants=raw_fc,asr_force_constants=asr_fc,
                undisplaced_forces=baseline,displaced_forces=raw_forces)
    result=dict(case=case,supercell_atoms=len(ph.supercell),displacements=len(raw_forces),
        undisplaced_max_force_norm_eV_per_A=float(np.linalg.norm(baseline,axis=1).max()),
        undisplaced_force_RMS_component_eV_per_A=float(np.sqrt(np.mean(baseline**2))),
        raw_asr_row_sum_max_eV_per_A2=float(np.max(abs(raw_fc.sum(axis=1)))),
        corrected_asr_row_sum_max_eV_per_A2=float(np.max(abs(asr_fc.sum(axis=1)))),
        max_fc_symmetrization_change_eV_per_A2=float(np.max(abs(raw_fc-asr_fc))))
    if primary:
        vectors=modes.eigenvectors.copy()
        arrays['eigenvectors_no_nac_grid']=vectors[:grid_count]
        result['no_nac']=mode_comparison(frequencies[:grid_count],vectors[:grid_count],
            reference['frequencies_no_nac_THz'][:grid_count],reference['eigenvectors_no_nac'][:grid_count])
        ph.nac_params=source.nac_params
        modes_nac=ph.run_qpoints(q,with_eigenvectors=True,nac_q_direction=[1,0,0])
        arrays['frequencies_shared_dft_nac_THz']=modes_nac.frequencies.copy()
        arrays['eigenvectors_shared_dft_nac_grid']=modes_nac.eigenvectors[:grid_count].copy()
        result['shared_dft_nac']=mode_comparison(modes_nac.frequencies[:grid_count],modes_nac.eigenvectors[:grid_count],
            reference['frequencies_nac_THz'][:grid_count],reference['eigenvectors_nac'][:grid_count])
        predicted,force_metrics=source_force_comparison(calc,source)
        arrays['published_displacement_predictions']=predicted;result['published_forces']=force_metrics
    return result,arrays


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'results/external_phonon_cspbi3_20261116')
    parser.add_argument('--check-only',action='store_true');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();os.chdir(ROOT)
    import numpy as np
    import phonopy
    selected,registration=locked_runs(ROOT)
    manifest=read(SOURCE/'prepared/manifest.json')
    for name,checksum in manifest['artifacts_sha256'].items():
        if sha(SOURCE/'prepared'/name)!=checksum:raise ValueError('Phonon reference changed')
    if sha(SOURCE/'phonopy_params.yaml.xz')!=manifest['source_yaml_sha256']:raise ValueError('Raw phonon data changed')
    source=phonopy.load(SOURCE/'phonopy_params.yaml.xz',is_nac=True,produce_fc=False)
    reference=np.load(SOURCE/'prepared/reference.npz');qpoints=reference['qpoints'];grid_count=manifest['grid_qpoints']
    runs=selected+[dict(variant='frozen_mace',seed=None),dict(variant='frozen_chgnet',seed=None)]
    cases=[]
    for case in CASES:
        ph=build_phonon(source,case);cases.append(dict(**case,supercell_atoms=len(ph.supercell),displacements=len(ph.supercells_with_displacements)))
    initial={}
    for family in ['mace','chgnet']:
        hashes={read(ROOT/r['output']/'manifest.json')['initialization_state_dict_sha256'] for r in selected if ('chgnet' in r['variant'])==(family=='chgnet')}
        if len(hashes)!=1:raise ValueError('Inconsistent foundation initialization')
        initial[family]=hashes.pop()
    protocol=dict(runs=runs,registration=registration,reference_manifest=manifest,reference_manifest_sha256=sha(SOURCE/'prepared/manifest.json'),
        cases=cases,initialization_hashes=initial,phonopy_version=phonopy.__version__,scripts_sha256={name:sha(Path(__file__).with_name(name)) for name in ['evaluate_external_phonons.py','evaluate_bounded_test.py']},
        geometry='Fixed published PBEsol delta-CsPbI3 structure; no model relaxation. Report residual forces; no equilibrium stability claim',
        force_constants='Central +/- displacements; subtract undisplaced model forces; traditional reconstruction; ASR level=1 for models and reference',
        nac='Primary: no NAC on either model or DFT. Secondary: published DFT Born/dielectric tensors applied to both, Gamma along a*. This is external DFT information, not learned electrostatics',
        mode_comparison='64 fixed q points. Sorted frequency errors and Hungarian overlap matching; .05 THz DFT degeneracy grouping for subspace overlap',
        convergence=dict(displacement_max_THz=.02,displacement_RMS_THz=.005,supercell_max_THz=.05,supercell_RMS_THz=.01,
                         scope='Model numerical convergence only; DFT source supplies one displacement/supercell'),
        source_scope=manifest['limitations'],no_model_selection_or_training=True)
    if args.check_only:
        print(json.dumps(dict(ready=True,models=len(runs),cases=cases,grid_qpoints=grid_count)));return
    if not 1<=len([x for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x.strip()])<=2:raise ValueError('Explicit one/two GPU limit required')
    import torch
    if args.output.exists():
        if not args.resume or read(args.output/'protocol.json')!=protocol:raise ValueError('Resume requires identical protocol')
    else:
        if args.resume:raise ValueError('No existing evaluation')
        args.output.mkdir(parents=True);dump(args.output/'protocol.json',protocol)
    completed={}
    for run in runs:
        name=run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
        calc=model=None;model_cases={}
        for case in CASES:
            prefix=args.output/(name+'__'+case['name']);finish=prefix.with_suffix('.json');arrays_path=prefix.with_suffix('.npz')
            if finish.exists():
                saved=read(finish)
                if saved['run']!=run or sha(arrays_path)!=saved['arrays_sha256']:raise ValueError('Completed phonon case changed')
                model_cases[case['name']]=saved;continue
            if model is None:
                calc,model=restore(run,ROOT,'CsPbI3')
                if not run.get('output'):
                    h=hashlib.sha256()
                    for key,value in sorted(model.state_dict().items()):h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
                    if h.hexdigest()!=initial['chgnet' if 'chgnet' in run['variant'] else 'mace']:raise ValueError('Foundation weights changed')
            dump(args.output/'status.json',dict(phase='evaluating',pid=os.getpid(),model=name,case=case['name'],completed_models=len(completed)))
            start=time.time();torch.cuda.reset_peak_memory_stats()
            result,arrays=analyze_case(calc,source,case,qpoints,reference,grid_count)
            np.savez_compressed(arrays_path,**arrays)
            saved=dict(run=run,**result,arrays_sha256=sha(arrays_path),seconds=time.time()-start,cuda_peak_bytes=torch.cuda.max_memory_allocated())
            dump(finish,saved);model_cases[case['name']]=saved
            print(json.dumps(dict(model=name,case=case['name'],seconds=saved['seconds'],complete=True)),flush=True)
            del arrays;gc.collect();torch.cuda.empty_cache()
        comparisons={}
        for left,right,kind in [('sc231_d010','sc231_d005','displacement'),('sc231_d010','sc231_d020','displacement'),('sc231_d010','sc242_d010','supercell'),('sc242_d010','sc352_d010','supercell')]:
            a=np.load(args.output/(name+'__'+left+'.npz'))['frequencies_no_nac_THz'][:grid_count]
            b=np.load(args.output/(name+'__'+right+'.npz'))['frequencies_no_nac_THz'][:grid_count]
            delta=a-b;maximum=float(abs(delta).max());rms=float(np.sqrt(np.mean(delta**2)))
            comparisons[left+'__'+right]=dict(kind=kind,max_frequency_difference_THz=maximum,RMS_frequency_difference_THz=rms,
                passed=maximum<=protocol['convergence'][kind+'_max_THz'] and rms<=protocol['convergence'][kind+'_RMS_THz'])
        completed[name]=dict(run=run,primary=model_cases['sc231_d010'],convergence=comparisons)
        dump(args.output/(name+'.summary.json'),completed[name])
        del calc,model;gc.collect();torch.cuda.empty_cache()
    locked_runs(ROOT)
    if sha(SOURCE/'prepared/manifest.json')!=protocol['reference_manifest_sha256']:raise ValueError('Reference changed during evaluation')
    dump(args.output/'completed.json',dict(models=len(completed),model_cases=len(completed)*len(CASES),results=completed,
        scope=protocol['geometry'],no_model_updates=True))
    dump(args.output/'status.json',dict(phase='complete',pid=os.getpid(),models=len(completed)))


if __name__=='__main__':main()
