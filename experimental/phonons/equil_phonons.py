"""Finite-displacement phonons at every independently replayed relaxed cell.

Keep the actual relaxed cell and all its atoms. No point-group symmetrization,
primitive-cell reduction, geometric snapping, or training/checkpoint selection.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import gc
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.physics-packages/phonopy-4.10'))
import numpy as np
import phonopy
from phonopy.structure.atoms import PhonopyAtoms
from ase import Atoms
from evaluate_bounded_test import locked_runs,restore,sha,read

SOURCE=ROOT/'results/structural_relaxation_20261116'
OUT=ROOT/'results/equilibrium_phonons_20261116'
LIMITS=dict(supercell_max_THz=.05,supercell_RMS_THz=.01,displacement_max_THz=.02,displacement_RMS_THz=.005)
QPOINTS=np.array(list(itertools.product([-.5,-.25,0.,.25],repeat=3)))


def dump(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def load_atoms(path):
    d=read(path)
    return Atoms(numbers=d['numbers'],cell=d['cell_A'],scaled_positions=d['scaled_positions'],pbc=True)


def cases_for(system):
    sizes=[[2,2,2],[3,3,3],[4,4,4]] if system!='CsPbI3_delta' else [[2,4,2],[3,5,2],[4,6,3]]
    return [dict(name=f'size{i}_d005',supercell=s,distance_A=.005) for i,s in enumerate(sizes)]+[dict(name='size2_d0025',supercell=sizes[-1],distance_A=.0025)]


def build(atoms,case):
    cell=PhonopyAtoms(symbols=atoms.get_chemical_symbols(),cell=atoms.cell.array,
        scaled_positions=atoms.get_scaled_positions(wrap=False),masses=atoms.get_masses())
    ph=phonopy.Phonopy(cell,np.diag(case['supercell']),primitive_matrix=np.eye(3),is_symmetry=False)
    ph.generate_displacements(distance=case['distance_A'],is_plusminus=True,is_diagonal=False)
    if len(ph.primitive)!=len(atoms):raise ValueError('Primitive reduction changed the relaxed cell')
    records=ph.dataset['first_atoms']
    if len(records)!=6*len(atoms):raise ValueError('Expected all atoms, all Cartesian axes, both displacement signs')
    for r in records:
        if not any(x['number']==r['number'] and np.allclose(x['displacement'],-np.asarray(r['displacement']),rtol=0,atol=1e-12) for x in records):
            raise ValueError('Missing central-difference pair')
    return ph


def ase_cell(cell):
    return Atoms(symbols=cell.symbols,cell=cell.cell,scaled_positions=cell.scaled_positions,masses=cell.masses,pbc=True)


def calculate_forces(calc,cell):
    atoms=ase_cell(cell);atoms.calc=calc;forces=atoms.get_forces()
    if forces.shape!=(len(atoms),3) or not np.isfinite(forces).all():raise ValueError('Invalid force output')
    return forces


def reconstruct(ph,forces,baseline,full=False):
    ph.forces=np.asarray(forces)-np.asarray(baseline)[None,:,:]
    ph.produce_force_constants(calculate_full_force_constants=full,fc_calculator='traditional',show_drift=False)
    raw=ph.force_constants.copy()
    ph.symmetrize_force_constants(level=1,show_drift=False,use_symfc_projector=False)
    corrected=ph.force_constants.copy()
    residual=float(abs(corrected.sum(axis=1)).max())
    if residual>1e-8:raise ValueError('Acoustic sum rule residual exceeds 1e-8 eV/A^2')
    return raw,corrected


def generic_path():
    nodes=np.array([[0,0,0],[.5,0,0],[.5,.5,0],[0,0,0],[.5,.5,.5],[.5,0,0]])
    points=np.concatenate([np.linspace(a,b,21)[:-1] for a,b in zip(nodes[:-1],nodes[1:])]+[nodes[-1:]])
    return nodes,points


def run_case(calc,atoms,case,directory,status_path,identity):
    import torch
    ph=build(atoms,case);directory.mkdir(exist_ok=True)
    record_path=directory/'progress.json'
    expected=dict(case=case,identity=identity,supercell_atoms=len(ph.supercell),displacements=len(ph.dataset['first_atoms']))
    if record_path.exists():
        progress=read(record_path)
        if progress['identity']!=expected:raise ValueError('Partial-case identity changed')
    else:
        progress=dict(identity=expected,force_files={},started_epoch=time.time());dump(record_path,progress)
    def cached_force(name,cell):
        file=directory/(name+'.npy')
        if name in progress['force_files']:
            if sha(file)!=progress['force_files'][name]:raise ValueError('Cached force bytes changed')
            force=np.load(file)
            if force.shape!=(len(cell),3) or not np.isfinite(force).all():raise ValueError('Invalid cached forces')
            return force
        if file.exists():raise FileExistsError('Uncommitted force file requires explicit diagnosis')
        force=calculate_forces(calc,cell)
        with file.open('xb') as stream:np.save(stream,force)
        progress['force_files'][name]=sha(file);dump(record_path,progress)
        return force
    baseline=cached_force('baseline',ph.supercell);forces=[]
    for i,cell in enumerate(ph.supercells_with_displacements):
        forces.append(cached_force(f'displaced_{i:04d}',cell))
        if i%12==0 or i+1==len(ph.dataset['first_atoms']):
            dump(status_path,dict(phase='forces',pid=os.getpid(),identity=identity,case=case['name'],done=i+1,total=len(ph.dataset['first_atoms']),elapsed_seconds=time.time()-progress['started_epoch']))
    raw,corrected=reconstruct(ph,forces,baseline)
    frequencies=ph.run_qpoints(QPOINTS,with_eigenvectors=False).frequencies.copy()
    if not np.isfinite(frequencies).all():raise ValueError('Nonfinite frequencies')
    iq,mode=np.unravel_index(frequencies.argmin(),frequencies.shape)
    detailed=ph.run_qpoints([QPOINTS[iq],[0,0,0]],with_eigenvectors=True)
    arrays=dict(qpoints=QPOINTS,frequencies_THz=frequencies,raw_compact_force_constants=raw,asr_compact_force_constants=corrected,
        minimum_mode_eigenvector=detailed.eigenvectors[0,:,mode],gamma_frequencies_THz=detailed.frequencies[1],
        undisplaced_forces=baseline,displacements_atom_index=np.array([r['number'] for r in ph.dataset['first_atoms']]),
        displacements_A=np.array([r['displacement'] for r in ph.dataset['first_atoms']]))
    if case['name']=='size2_d0025':
        nodes,path=generic_path();arrays['path_nodes']=nodes;arrays['path_qpoints']=path
        arrays['path_frequencies_THz']=ph.run_qpoints(path,with_eigenvectors=False).frequencies.copy()
    array_path=directory/'phonons.npz';np.savez_compressed(array_path,**arrays)
    cell=ph.supercell.cell
    heights=1/np.linalg.norm(np.linalg.inv(cell),axis=0)
    result=dict(case=case,identity=identity,unitcell_atoms=len(atoms),supercell_atoms=len(ph.supercell),displacements=len(forces),
        actual_supercell_perpendicular_heights_A=heights.tolist(),
        undisplaced_max_force_eV_per_A=float(np.linalg.norm(baseline,axis=1).max()),
        raw_ASR_residual_eV_per_A2=float(abs(raw.sum(axis=1)).max()),corrected_ASR_residual_eV_per_A2=float(abs(corrected.sum(axis=1)).max()),
        max_ASR_correction_eV_per_A2=float(abs(raw-corrected).max()),minimum_frequency_THz=float(frequencies.min()),
        minimum_qpoint_fractional=QPOINTS[iq].tolist(),minimum_mode_index=int(mode),
        modes_below_minus_0p1_THz=int((frequencies<-.1).sum()),qpoints_with_modes_below_minus_0p1=int((frequencies<-.1).any(axis=1).sum()),
        gamma_smallest_absolute_frequencies_THz=sorted(detailed.frequencies[1].tolist(),key=abs)[:3],
        arrays_sha256=sha(array_path),progress_sha256=sha(record_path),seconds=time.time()-progress['started_epoch'],cuda_peak_bytes=torch.cuda.max_memory_allocated())
    dump(directory/'completed.json',result)
    return result


def register():
    if OUT.exists():raise FileExistsError('Existing phonon protocol: inspect before resume')
    locked_runs(ROOT);source_protocol=read(SOURCE/'protocol.json');complete=read(SOURCE/'completed.json');audit=read(SOURCE/'independent_replay_audit.json')
    if sha(SOURCE/'protocol.json')!=complete['protocol_sha256'] or not audit['all_passed'] or audit['cases']!=80 or audit['completion_sha256']!=sha(SOURCE/'completed.json'):
        raise ValueError('Relaxed-structure audit not valid')
    jobs=[]
    for system,models in complete['downstream_structures'].items():
        for name,selection in models.items():
            key=selection['chosen_case'];saved=read(SOURCE/(key+'.json'));path=SOURCE/key/'final_structure.json'
            if not saved['accepted'] or sha(SOURCE/(key+'.json'))!=complete['result_sha256'][key] or sha(path)!=saved['artifacts_sha256']['final_structure.json']:
                raise ValueError('Chosen structure changed or was not accepted')
            atoms=load_atoms(path);cases=[]
            for case in cases_for(system):
                # Geometry-independent displacement count, tested by build() at execution.
                cases.append(dict(**case,supercell_atoms=int(len(atoms)*np.prod(case['supercell'])),displacements=6*len(atoms)))
            jobs.append(dict(system=system,name=name,chosen_case=key,run=saved['run'],formula=source_protocol['source_structures'][system]['formula'],
                structure_path=str(path.relative_to(ROOT)),structure_sha256=sha(path),cases=cases))
    protocol=dict(jobs=jobs,models=20,systems=4,total_cases=sum(len(j['cases']) for j in jobs),
        source_sha256={n:sha(SOURCE/n) for n in ['protocol.json','completed.json','independent_replay_audit.json']},
        initialization_hashes=source_protocol['initialization_state_dict_sha256'],phonopy_version=phonopy.__version__,qpoints=QPOINTS.tolist(),convergence=LIMITS,
        settings='Central +/- Cartesian displacements on every relaxed-cell atom. is_symmetry=False; primitive_matrix=identity. Subtract undisplaced forces. Traditional compact FC. ASR level=1 without symfc projector. No NAC.',
        supercells='Primary materials 2x2x2,3x3x3,4x4x4 of their actual 40/20-atom relaxed cells. Delta control 2x4x2,3x5x2,4x6x3. Distances .005 then .0025 A at largest cell.',
        stability='Negative modes at independently verified stationary cells, subject to model size/displacement convergence. No thermal free-energy, global-minimum, transition-temperature or complete Brillouin-zone proof.',
        path='Generic fractional reciprocal-coordinate path; nodes are coordinates, not assumed space-group high-symmetry labels.',
        scope='All 20 locked models, three primary materials plus delta control. Independent matched DFT phonons remain separate work. No point-group or geometric symmetrization.',
        scripts_sha256={n:sha(Path(__file__).with_name(n)) for n in ['equilibrium_phonons.py','evaluate_bounded_test.py']},
        documentation='https://phonopy.github.io/phonopy/phonopy-module.html')
    OUT.mkdir();dump(OUT/'protocol.json',protocol)
    print(json.dumps(dict(registered=True,jobs=len(jobs),cases=protocol['total_cases'])))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--register',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.register:register();return
    if not args.resume:parser.error('Execution requires existing registration and --resume')
    if not 1<=len([x for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x])<=2:raise ValueError('Explicit one/two GPU limit required')
    import torch
    protocol=read(OUT/'protocol.json');locked_runs(ROOT)
    if phonopy.__version__!=protocol['phonopy_version']:raise ValueError('Phonopy changed')
    for n,digest in protocol['scripts_sha256'].items():
        if sha(Path(__file__).with_name(n))!=digest:raise ValueError('Registered script changed')
    for n,digest in protocol['source_sha256'].items():
        if sha(SOURCE/n)!=digest:raise ValueError('Relaxation source changed')
    results={}
    for job in protocol['jobs']:
        key=job['system']+'__'+job['name'];folder=OUT/key;folder.mkdir(exist_ok=True)
        if sha(ROOT/job['structure_path'])!=job['structure_sha256']:raise ValueError('Equilibrium geometry changed')
        atoms=load_atoms(ROOT/job['structure_path']);calc=model=None;cases={}
        identity={k:job[k] for k in ['system','name','chosen_case','structure_sha256','run']}
        for case in job['cases']:
            directory=folder/case['name'];finish=directory/'completed.json'
            if finish.exists():
                value=read(finish)
                if value['identity']!=identity or value['case']!=case or sha(directory/'phonons.npz')!=value['arrays_sha256'] or sha(directory/'progress.json')!=value['progress_sha256']:raise ValueError('Completed result changed')
                cases[case['name']]=value;continue
            if calc is None:
                calc,model=restore(job['run'],ROOT,job['formula'])
                if not job['run'].get('output'):
                    h=hashlib.sha256()
                    for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
                    if h.hexdigest()!=protocol['initialization_hashes']['chgnet' if 'chgnet' in job['name'] else 'mace']:raise ValueError('Foundation changed')
            torch.cuda.reset_peak_memory_stats()
            cases[case['name']]=run_case(calc,atoms,case,directory,OUT/'status.json',identity)
            print(json.dumps(dict(job=key,case=case['name'],seconds=cases[case['name']]['seconds'],minimum_THz=cases[case['name']]['minimum_frequency_THz'])),flush=True)
            gc.collect();torch.cuda.empty_cache()
        comparisons={}
        for left,right,kind in [('size0_d005','size1_d005','supercell'),('size1_d005','size2_d005','supercell'),('size2_d005','size2_d0025','displacement')]:
            a=np.load(folder/left/'phonons.npz')['frequencies_THz'];b=np.load(folder/right/'phonons.npz')['frequencies_THz'];delta=a-b
            maximum=float(abs(delta).max());rms=float(np.sqrt(np.mean(delta**2)))
            comparisons[left+'__'+right]=dict(kind=kind,max_THz=maximum,RMS_THz=rms,passed=maximum<=LIMITS[kind+'_max_THz'] and rms<=LIMITS[kind+'_RMS_THz'])
        result=dict(job=job,results=cases,comparisons=comparisons,final_numerical_checks_passed=all(comparisons[k]['passed'] for k in ['size1_d005__size2_d005','size2_d005__size2_d0025']))
        dump(folder/'completed.json',result);results[key]=dict(path=str((folder/'completed.json').relative_to(ROOT)),sha256=sha(folder/'completed.json'))
        del calc,model,atoms;gc.collect();torch.cuda.empty_cache()
    locked_runs(ROOT)
    dump(OUT/'completed.json',dict(jobs=len(results),cases=protocol['total_cases'],results=results,protocol_sha256=sha(OUT/'protocol.json'),no_training_changes=True))
    dump(OUT/'status.json',dict(phase='complete',pid=os.getpid(),jobs=len(results),cases=protocol['total_cases']))


if __name__=='__main__':main()
