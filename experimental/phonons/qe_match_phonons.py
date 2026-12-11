"""Matched independent DFT phonons on each validated relaxed magnetic cell.

Retain all Cartesian +/- displacements, full original cell and spin identity.
One QE SCF at a time across the three material workers, after all relaxation
handles have exited. Every failed output is retained; no automatic restart.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import datetime
import hashlib
import json
import os
import io
import re
from pathlib import Path
import subprocess
import time

import numpy as np
import qe_identity_reference as ref
import qe_relaxed_references as relaxed
import matched_phonon_core as harmonic

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/qe_matched_phonons_20261117'
DEPENDENCY=ROOT/'results/qe_relaxed_references_20261117'
CASES=[dict(name='sc1_d010',repeats=[1]*3,distance_A=.01,kmesh=[6]*3),
       dict(name='sc1_d005',repeats=[1]*3,distance_A=.005,kmesh=[6]*3),
       dict(name='sc2_d005',repeats=[2]*3,distance_A=.005,kmesh=[3]*3),
       dict(name='sc3_d005',repeats=[3]*3,distance_A=.005,kmesh=[2]*3),
       dict(name='sc3_d0025',repeats=[3]*3,distance_A=.0025,kmesh=[2]*3),
       dict(name='sc3_d00125',repeats=[3]*3,distance_A=.00125,kmesh=[2]*3)]
PAIRS=[('sc1_d010','sc1_d005','displacement'),('sc1_d005','sc2_d005','supercell'),
       ('sc2_d005','sc3_d005','supercell'),('sc3_d005','sc3_d0025','displacement'),
       ('sc3_d0025','sc3_d00125','displacement')]
REQUIRED_PAIRS=[2,3,4]
PREFLIGHT='matched_phonon_preflight_v2_20261117.json'


def make_force_input(atoms,profile,level,directory,metadata,pseudo_root):
    """Retain XML/text observables without thousands of unused wavefunctions."""
    from ase.io.espresso import read_fortran_namelist
    text,identity,data=ref.make_input(atoms,profile,level,directory,metadata,pseudo_root,'scf')
    updated,count=re.subn(r"(?m)^(\s*disk_io\s*=\s*)'low'(\s*)$",r"\1'minimal'\2",text)
    if count!=1:raise ValueError('Unexpected disk_io field in frozen reference writer')
    old_namelist,old_cards=read_fortran_namelist(io.StringIO(text))
    new_namelist,new_cards=read_fortran_namelist(io.StringIO(updated))
    old_namelist['control']['disk_io']='minimal'
    if old_namelist!=new_namelist or old_cards!=new_cards:
        raise ValueError('Phonon I/O policy changed a physical setting')
    data['control']['disk_io']='minimal'
    return updated,identity,data


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())


def dump(p,data):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');t.replace(p)


def settings_for(base,case):
    repeats=np.asarray(case['repeats']);mesh=np.asarray(case['kmesh'])
    if not np.array_equal(repeats*mesh,[6]*3):raise ValueError('Supercell comparison changes equivalent k sampling')
    return dict(base,name=case['name'],kmesh=case['kmesh'])


def registered_counts(n_atoms=40):
    return dict(materials=3,cases_per_material=len(CASES),displacements_per_case=6*n_atoms,
        unique_baselines_per_material=len({tuple(c['repeats']) for c in CASES}),
        SCFs_per_material=len(CASES)*6*n_atoms+len({tuple(c['repeats']) for c in CASES}))


def phonopy_hashes():
    import phonopy
    package=Path(phonopy.__file__).parent
    names=['api_phonopy.py','harmonic/force_constants.py','harmonic/dynamical_matrix.py',
           'structure/cells.py','structure/atoms.py','structure/symmetry.py','phonon/qpoints.py']
    paths=[package/name for name in names]+sorted(package.glob('*.so'))
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def verify(protocol):
    import phonopy
    if sha(DEPENDENCY/'protocol.json')!=protocol['reference_protocol_sha256']:
        raise ValueError('Independent reference protocol changed')
    if sha(ROOT/'results'/PREFLIGHT)!=protocol['preflight_sha256']:
        raise ValueError('Matched phonon preflight changed')
    relaxed.verify(read(DEPENDENCY/'protocol.json'))
    for name,digest in protocol['scripts_sha256'].items():
        if sha(Path(__file__).with_name(name))!=digest:raise ValueError('Registered phonon source changed: '+name)
    if phonopy.__version__!=protocol['phonopy_version'] or phonopy_hashes()!=protocol['phonopy_source_sha256']:
        raise ValueError('Phonopy implementation changed')


def audit_reference(system,protocol):
    end=read(DEPENDENCY/system/'completed.json');saved=DEPENDENCY/system/'selected_reference.json'
    if not end['passed'] or end['protocol_sha256']!=protocol['reference_protocol_sha256'] or end['selected_reference_sha256']!=sha(saved):
        raise ValueError('Incomplete or changed relaxed reference')
    selected=read(saved);parent=read(DEPENDENCY/'protocol.json');outcomes=[];cases={}
    receipts=selected['case_receipts_sha256']
    required={branch+'/'+stage+'/completed.json' for branch in relaxed.BRANCHES for stage in ['relax','fresh_scf']}
    required|={'verification/'+stage+'/completed.json' for stage in ['higher_cutoff','denser_kmesh']}
    if set(receipts)!=required:raise ValueError('Relaxed reference is missing a start or convergence case')
    for rel,digest in receipts.items():
        completion=DEPENDENCY/system/rel;base=completion.parent;row=read(completion)
        if sha(completion)!=digest or not row['passed']:raise ValueError('Reference case changed or failed')
        for file,checksum in row['artifacts_sha256'].items():
            if sha(base/file)!=checksum:raise ValueError('Reference raw output changed')
        manifest=read(base/'input_manifest.json');atoms=ref.from_record(manifest['structure'])
        actual=relaxed.decode_reference(base/'pw.out',base/'scratch/reference.save/data-file-schema.xml',
            manifest['identity'],parent['profiles'][system],atoms,manifest['input_data']['control']['calculation']=='vc-relax')
        actual['stationarity']=ref.stationary(actual['prediction'],parent['acceptance']);actual['passed']=True;cases[rel]=actual
        if '/fresh_scf/' in rel:outcomes.append(dict(actual,branch=rel.split('/')[0]))
    replay=relaxed.select_reference(outcomes)
    if replay['branch']!=selected['branch'] or replay['structure']!=selected['structure']:
        raise ValueError('Fresh replay selects a different reference')
    for stage in ['higher_cutoff','denser_kmesh']:
        candidate=cases['verification/'+stage+'/completed.json']
        gate=relaxed.compare_convergence(replay['prediction'],candidate['prediction'],len(replay['structure']['numbers']),parent['convergence_thresholds'])
        if not gate['passed'] or not candidate['stationarity']['passed']:raise ValueError('Reference convergence replay failed')
    return replay,dict(passed=True,at_utc=now(),selected_reference_sha256=sha(saved),
        reference_completion_sha256=sha(DEPENDENCY/system/'completed.json'),case_receipts_sha256=receipts)


def register():
    import phonopy
    if OUT.exists():raise FileExistsError('DFT phonon protocol already registered')
    parent=read(DEPENDENCY/'protocol.json');relaxed.verify(parent)
    preflight=ROOT/'results'/PREFLIGHT;proof=read(preflight)
    if not proof['passed'] or proof['remote_test_exit_code']!=0:raise ValueError('Matched phonon preflight failed')
    for name,digest in proof['scripts_sha256'].items():
        if sha(Path(__file__).with_name(name))!=digest:raise ValueError('Preflight source changed')
    for system in parent['profiles']:
        for case in CASES:settings_for(parent['levels'][system]['base'],case)
    sources=sorted(set(parent['scripts_sha256'])|{Path(__file__).name,'matched_phonon_core.py',
        'test_matched_phonon_core.py','test_qe_matched_phonons.py','validate_matched_phonon_runtime.py'})
    protocol=dict(registered_at_utc=now(),reference_protocol_sha256=sha(DEPENDENCY/'protocol.json'),
        preflight_sha256=sha(preflight),profiles=parent['profiles'],cases=CASES,pairs=PAIRS,required_pairs=REQUIRED_PAIRS,
        counts=registered_counts(),reference_cell_atoms=40,qpoints=harmonic.QPOINTS.tolist(),convergence=harmonic.LIMITS,
        force_constants='All original 40 atoms, explicit Cartesian +/- displacements at identical amplitudes; no spatial-symmetry or primitive reduction. Subtract undisplaced forces; traditional compact FC; ten ASR/permutation projection iterations; residual <=1e-8 eV/A^2. Full complex eigenvectors at all 64 q points. No NAC.',
        electronic_settings='Inherited functional, Mn ortho-atomic U, pseudopotentials, spin identities, occupations/smearing, energy/force units and 1e-10 Ry SCF threshold. Fixed equivalent 6x6x6 reference-cell sampling: supercell sizes 1/2/3 use k meshes 6/3/2. Baseline at each size must still meet original stationary force/stress limits before displacements.',
        cpu_only=True,mpi_ranks_per_case=1,openmp_threads_per_SCF=8,maximum_concurrent_SCFs=1,
        output_policy='QE disk_io=minimal preserves final XML and printed energy, forces, stress and magnetic audit records; no wavefunction/charge-density archive or restart capability is promised. Original reference relaxations retain their own disk_io policy. Failed single points are preserved for diagnosis.',
        wait='Wait for all three actual reference-relaxation worker handles to exit. Each material independently requires its own complete successful reference. One cross-material file lock serializes SCFs; no GPU resources requested.',
        failed_case_policy='Preserve every input, output and XML. Missing/failed electronic or magnetic convergence halts that material worker; no automatic restart or threshold changes. Other independent material workers may continue.',
        scope='Independent analytic harmonic spectra of the selected zero-pressure collinear/nonspin references; finite-q grid, supercell and displacement convergence tested separately. No magnetic ground-state search, LO-TO splitting, phase-transition temperature or full-Brillouin-zone stability proof.',
        matched_model_requirement='Re-evaluate every primary model and separately locked auxiliary-weight follow-up at these exact DFT geometries, masses, supercells, Cartesian displacements and q points. Report residual model forces; model Hessians here need not be model equilibrium phonons. Compare frequencies and complex degenerate subspaces only after DFT numerical gates pass.',
        phonopy_version=phonopy.__version__,phonopy_source_sha256=phonopy_hashes(),
        scripts_sha256={name:sha(Path(__file__).with_name(name)) for name in sources},
        documentation=['https://phonopy.github.io/phonopy/qe.html','https://phonopy.github.io/phonopy/formulation.html'])
    OUT.mkdir();dump(OUT/'protocol.json',protocol)
    for system in parent['profiles']:(OUT/system).mkdir()
    print(json.dumps(dict(registered=True,protocol_sha256=sha(OUT/'protocol.json'),**registered_counts())))


def verify_force_receipt(base,result,protocol_sha256):
    required={'input.in','input_manifest.json','pw.out','scratch/reference.save/data-file-schema.xml'}
    if (not result['passed'] or result['protocol_sha256']!=protocol_sha256
            or set(result['artifacts_sha256'])!=required):
        raise ValueError('Incomplete or mismatched phonon SCF receipt')
    for file,digest in result['artifacts_sha256'].items():
        if sha(base/file)!=digest:raise ValueError('Phonon SCF artifact changed')


def run_force(system,name,atoms,level,protocol,is_baseline):
    import fcntl
    import qe_distortion_convergence as core
    base=OUT/system/'scfs'/name;base.mkdir(parents=True,exist_ok=True)
    metadata=read(core.PSEUDO/f"SSSP_1.3.0_{protocol['profiles'][system]['functional']}_efficiency.json")
    text,identity,data=make_force_input(atoms,protocol['profiles'][system],level,base,metadata,core.PSEUDO)
    manifest=dict(structure=ref.record(atoms),identity=identity,input_data=data,
        input_sha256=hashlib.sha256(text.encode()).hexdigest(),protocol_sha256=sha(OUT/'protocol.json'))
    if (base/'input.in').exists():
        if (base/'input.in').read_text()!=text or read(base/'input_manifest.json')!=manifest:raise ValueError('Prepared SCF input changed')
    else:
        (base/'input.in').write_text(text);(base/'scratch').mkdir();dump(base/'input_manifest.json',manifest)
    xml=base/'scratch/reference.save/data-file-schema.xml'
    if (base/'completed.json').exists():
        result=read(base/'completed.json')
        verify_force_receipt(base,result,sha(OUT/'protocol.json'))
        result.update(relaxed.decode_reference(base/'pw.out',xml,identity,protocol['profiles'][system],atoms,False))
    else:
        if (base/'pw.out').exists():raise FileExistsError('Partial phonon SCF retained; inspect actual process before continuation')
        dump(OUT/system/'status.json',dict(phase='waiting_for_CPU_slot',case=name,pid=os.getpid(),at_utc=now()))
        with (OUT/'cpu_scf.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);verify(protocol)
            env=dict(os.environ,OMP_NUM_THREADS='8',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            env['PATH']=str(core.QE/'bin')+os.pathsep+env['PATH']
            cmd=[str(core.QE/'bin/pw.x'),'-in',str(base/'input.in')];start=time.time()
            dump(OUT/system/'status.json',dict(phase='SCF',case=name,pid=os.getpid(),at_utc=now()))
            with (base/'pw.out').open('xb') as log:
                child=subprocess.Popen(cmd,cwd=base,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                dump(base/'process.json',dict(pid=child.pid,worker_pid=os.getpid(),command=cmd,at_utc=now()));code=child.wait()
            result=dict(exit_code=code,seconds=time.time()-start,
                protocol_sha256=sha(OUT/'protocol.json'),artifacts_sha256={p:sha(base/p) for p in
                    ['input.in','input_manifest.json','pw.out','scratch/reference.save/data-file-schema.xml'] if (base/p).exists()})
            try:
                if code!=0:raise RuntimeError('QE returned '+str(code))
                result.update(relaxed.decode_reference(base/'pw.out',xml,identity,protocol['profiles'][system],atoms,False));result['passed']=True
            except Exception as exc:
                result.update(passed=False,error=repr(exc));dump(base/'completed.json',result);raise
            dump(base/'completed.json',result)
    if is_baseline and not ref.stationary(result['prediction'])['passed']:
        raise ValueError('Supercell baseline no longer passes independent stationary-reference limits')
    return np.asarray(result['prediction']['forces_eV_per_A']),dict(path=str((base/'completed.json').relative_to(ROOT)),sha256=sha(base/'completed.json'))


def run_case(system,atoms,case,protocol):
    ph,mapping=harmonic.build(atoms,case['repeats'],case['distance_A']);harmonic.assert_displacement_panel(ph)
    base=OUT/system/case['name'];base.mkdir(exist_ok=True)
    geometry=dict(case=case,mapping=mapping,displacements=[dict(number=r['number'],displacement=np.asarray(r['displacement']).tolist()) for r in ph.dataset['first_atoms']],
        supercell_atoms=len(ph.supercell),reference_structure=ref.record(atoms),protocol_sha256=sha(OUT/'protocol.json'))
    if (base/'geometry.json').exists():
        if read(base/'geometry.json')!=geometry:raise ValueError('Displacement geometry changed')
    else:dump(base/'geometry.json',geometry)
    existing=read(base/'completed.json') if (base/'completed.json').exists() else None
    if existing is not None:
        if (not existing['passed'] or existing['protocol_sha256']!=sha(OUT/'protocol.json')
                or any(sha(base/name)!=existing[field] for name,field in [('phonons.npz','arrays_sha256'),('geometry.json','geometry_sha256'),('progress.json','progress_sha256')])):
            raise ValueError('Existing phonon reconstruction failed or changed')
    level=settings_for(read(DEPENDENCY/'protocol.json')['levels'][system]['base'],case)
    # Name the shared baseline setting by size, independent of displacement.
    baseline_level=dict(level,name='sc'+str(case['repeats'][0])+'_baseline')
    baseline,bproof=run_force(system,baseline_level['name'],harmonic.ase_supercell(ph.supercell),baseline_level,protocol,True)
    forces=[];proofs=[]
    for i,cell in enumerate(ph.supercells_with_displacements):
        value,proof=run_force(system,case['name']+f'__displaced_{i:04d}',harmonic.ase_supercell(cell),level,protocol,False)
        forces.append(value);proofs.append(proof)
        if existing is None:
            dump(base/'progress.json',dict(completed_displacements=len(forces),expected_displacements=6*len(atoms),baseline=bproof,force_receipts=proofs))
    if existing is not None:
        progress=read(base/'progress.json')
        if progress['baseline']!=bproof or progress['force_receipts']!=proofs or progress['completed_displacements']!=6*len(atoms):
            raise ValueError('Force coverage differs from completed reconstruction')
        with np.load(base/'phonons.npz',allow_pickle=False) as saved:arrays={k:saved[k].copy() for k in saved.files}
        np.testing.assert_array_equal(arrays['displaced_forces'],forces)
        np.testing.assert_array_equal(arrays['undisplaced_forces'],baseline)
        return arrays,existing
    arrays,metrics=harmonic.reconstruct(ph,forces,baseline,np.asarray(protocol['qpoints']))
    np.savez_compressed(base/'phonons.npz',**arrays)
    result=dict(passed=True,case=case,metrics=metrics,arrays_sha256=sha(base/'phonons.npz'),
        geometry_sha256=sha(base/'geometry.json'),progress_sha256=sha(base/'progress.json'),protocol_sha256=sha(OUT/'protocol.json'))
    dump(base/'completed.json',result);return arrays,result


def worker(system):
    import fcntl,resource
    import qe_distortion_grid as grid
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));protocol=read(OUT/'protocol.json');folder=OUT/system
    with (folder/'worker.lock').open('a') as worker_lock:
        fcntl.flock(worker_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            verify(protocol);receipts=read(DEPENDENCY/'launch.json')['workers']
            while True:
                live={s:r['pid'] for s,r in receipts.items() if grid.live_receipt(r)}
                if not live:break
                dump(folder/'status.json',dict(phase='waiting_for_live_reference_workers',pid=os.getpid(),live_dependencies=live,at_utc=now()));time.sleep(30)
            reference,proof=audit_reference(system,protocol);atoms=ref.from_record(reference['structure'])
            if len(atoms)!=40:raise ValueError('Reference cell unexpectedly changed size')
            gate=folder/'reference_gate.json'
            if gate.exists():
                if read(gate)['selected_reference_sha256']!=proof['selected_reference_sha256']:
                    raise ValueError('Selected reference changed after phonon preparation')
            else:dump(gate,proof)
            results={}
            for case in protocol['cases']:
                arrays,row=run_case(system,atoms,case,protocol);results[case['name']]=arrays
            comparisons=[harmonic.convergence(results[a]['frequencies_THz'],results[b]['frequencies_THz'],kind) for a,b,kind in protocol['pairs']]
            passed=all(comparisons[i]['passed'] for i in protocol['required_pairs'])
            completion=dict(system=system,passed=passed,comparisons=comparisons,
                protocol_sha256=sha(OUT/'protocol.json'),reference_gate_sha256=sha(folder/'reference_gate.json'),
                case_receipts_sha256={c['name']:sha(folder/c['name']/'completed.json') for c in protocol['cases']},
                selected_case='sc3_d00125' if passed else None,scope=protocol['scope'])
            if (folder/'completed.json').exists():
                old=read(folder/'completed.json');old.pop('at_utc')
                if old!=completion:raise ValueError('Completed numerical assessment changed')
            else:dump(folder/'completed.json',dict(at_utc=now(),**completion))
            dump(folder/'status.json',dict(phase='complete' if passed else 'numerical_convergence_failed',pid=os.getpid(),at_utc=now()))
        except Exception as exc:
            dump(folder/'status.json',dict(phase='needs_diagnosis',pid=os.getpid(),at_utc=now(),error=repr(exc)));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true');group.add_argument('--system',choices=['SrMnO3','LaMnO3','CsPbI3_black'])
    args=parser.parse_args()
    if args.register:register()
    else:worker(args.system)
