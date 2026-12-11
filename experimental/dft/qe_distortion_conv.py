"""Registered independent DFT convergence on the existing 40-atom mode paths.

All inputs and raw outputs are retained. A failed SCF stops its material worker;
no automatic numerical retuning, magnetic relabelling, or training occurs.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import time
import numpy as np
from ase import Atoms, units
from ase.io import read, write
from qe_reference_io import parse_total_output

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/qe_distortion_convergence_20261116'
QE = ROOT/'.physics-packages/qe-7.5'
PSEUDO = ROOT/'data/external/sssp_1_3_0'
PATHS = ROOT/'results/distortion_paths_20261116'
PROFILES = {
    'SrMnO3': dict(functional='PBEsol',U_eV=3.,order='G-AFM',initial_Mn_muB=3.,cutoffs_Ry=[[65,780],[80,960],[95,1140]]),
    'LaMnO3': dict(functional='PBE',U_eV=3.5,order='A-AFM-z',initial_Mn_muB=4.,cutoffs_Ry=[[65,780],[80,960],[95,1140]]),
    'CsPbI3_black': dict(functional='PBE',U_eV=0.,order='nonspin',initial_Mn_muB=0.,cutoffs_Ry=[[40,320],[60,480],[80,640]])}
SENTINELS = [('cubic','M_z',0.),('coupled6','R_xy_M_z',6.)]
THRESHOLDS = dict(absolute_energy_eV_per_atom=.001,relative_energy_eV_per_atom=.0005,
                  force_max_component_eV_per_A=.01,stress_max_component_GPa=.05)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def dump(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def starting_spins(atoms,profile):
    spins=np.zeros(len(atoms))
    if profile['order']=='nonspin':return spins
    indices=np.where(atoms.numbers==25)[0]
    grid=atoms.get_scaled_positions(wrap=False)[indices]*2
    if len(indices)!=8 or not np.allclose(grid,np.rint(grid),atol=1e-10):
        raise ValueError('Expected the registered 2x2x2 Mn grid')
    grid=np.rint(grid).astype(int)
    parity=grid.sum(axis=1) if profile['order']=='G-AFM' else grid[:,2]
    spins[indices]=np.where(parity%2,-1.,1.)*profile['initial_Mn_muB']
    if not np.isclose(spins.sum(),0):raise ValueError('Unbalanced AFM initialization')
    return spins


def atoms_from_record(record):
    return Atoms(numbers=record['numbers'],cell=record['cell_A'],positions=record['positions_A'],pbc=True)


def make_input(record,profile,level,case_dir,metadata):
    atoms=atoms_from_record(record);atoms.set_initial_magnetic_moments(starting_spins(atoms,profile))
    pseudos={e:metadata[e]['filename'] for e in set(atoms.get_chemical_symbols())}
    system=dict(ibrav=0,input_dft=profile['functional'],ecutwfc=level['ecutwfc_Ry'],ecutrho=level['ecutrho_Ry'])
    cards=None
    if profile['order']=='nonspin':system.update(nspin=1,occupations='fixed')
    else:
        system.update(nspin=2,occupations='smearing',smearing='gaussian',degauss=.05/units.create_units('2006').Ry)
        # ASE creates Mn and Mn1 for the two signed initial moments.
        cards=['HUBBARD (ortho-atomic)',f"U Mn-3d {profile['U_eV']}",f"U Mn1-3d {profile['U_eV']}"]
    data=dict(control=dict(calculation='scf',restart_mode='from_scratch',prefix='reference',
        pseudo_dir=str(PSEUDO/profile['functional']),outdir=str(case_dir/'scratch'),
        tstress=True,tprnfor=True,verbosity='high',disk_io='low',max_seconds=14400),system=system,
        electrons=dict(conv_thr=1e-9,electron_maxstep=200,mixing_beta=.2,diagonalization='david'))
    stream=io.StringIO()
    write(stream,atoms,format='espresso-in',input_data=data,pseudopotentials=pseudos,
          kpts=tuple(level['kmesh']),koffset=(0,0,0),additional_cards=cards,rescale_magmom_fac=1.)
    return stream.getvalue(),atoms,data


def magnetic_audit(text,atoms,profile):
    if profile['order']=='nonspin':return dict(applicable=False,passed=True,convention='ISPIN=1; no magnetic labels inferred')
    number=r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?'
    matches=list(re.finditer(r'atom:\s*(\d+)[^\n]*?magn:\s*('+number+r')',text))
    values={int(m[1])-1:float(m[2].replace('D','E')) for m in matches}
    indices=np.where(atoms.numbers==25)[0]
    if not all(int(i) in values for i in indices):
        return dict(applicable=True,passed=False,reason='Final site magnetization output not yet decoded; do not infer final magnetic order from initialization',decoded_atoms=len(values))
    actual=np.array([values[int(i)] for i in indices]);expected=starting_spins(atoms,profile)[indices]
    # A global reversal is physically equivalent in the absence of SOC/field.
    same=np.all(actual*expected>0) or np.all(actual*expected<0)
    totals=re.findall(r'total magnetization\s*=\s*('+number+r')',text)
    total=float(totals[-1].replace('D','E')) if totals else None
    return dict(applicable=True,passed=bool(same and np.min(abs(actual))>.1 and total is not None and abs(total)<.1),
        atom_indices_zero_based=indices.tolist(),site_magnetic_projection_muB=actual.tolist(),total_magnetization_muB=total,
        requested_pattern=profile['order'],minimum_absolute_site_moment_muB=.1,total_magnetization_limit_muB=.1,
        convention='QE atom sphere magn output, not a VASP or Hubbard-occupation magnetic projection')


def register():
    if OUT.exists():raise FileExistsError('Existing registered experiment: inspect, then use --system to continue')
    complete=load(PATHS/'completed.json')
    for name in ['protocol','structures']:
        if sha(PATHS/(name+'.json'))!=complete[name+'_sha256']:raise ValueError('Original paths changed')
    all_structures=load(PATHS/'structures.json');pseudo_manifest=load(PSEUDO/'prepared_manifest.json')
    material_jobs={};inputs={}
    for system,profile in PROFILES.items():
        metadata=load(PSEUDO/f"SSSP_1.3.0_{profile['functional']}_efficiency.json")
        cuts=profile['cutoffs_Ry']
        levels=[dict(name=f'cut{i}_k2',ecutwfc_Ry=c[0],ecutrho_Ry=c[1],kmesh=[2]*3) for i,c in enumerate(cuts)]
        levels += [dict(name=f'cut2_k{k}',ecutwfc_Ry=cuts[-1][0],ecutrho_Ry=cuts[-1][1],kmesh=[k]*3) for k in [3,4]]
        jobs=[]
        for level in levels:
            for name,mode,amplitude in SENTINELS:
                record=next(r for r in all_structures[system][mode] if abs(r['amplitude']-amplitude)<1e-12)
                key=level['name']+'__'+name;directory=OUT/system/key
                text,atoms,data=make_input(record,profile,level,directory,metadata)
                for element in set(atoms.get_chemical_symbols()):
                    p=PSEUDO/profile['functional']/metadata[element]['filename']
                    saved=pseudo_manifest['selected'][profile['functional']][element]
                    if sha(p)!=saved['sha256']:raise ValueError('Pseudopotential changed')
                jobs.append(dict(key=key,level=level,sentinel=name,mode=mode,amplitude=amplitude,
                    structure=record,input_data=data,initial_magnetic_moments_muB=atoms.get_initial_magnetic_moments().tolist(),
                    input_sha256=hashlib.sha256(text.encode()).hexdigest()))
                inputs[(system,key)]=text
        material_jobs[system]=jobs
    protocol=dict(profiles=PROFILES,jobs=material_jobs,thresholds=THRESHOLDS,
        pair_checks=[['cut0_k2','cut1_k2'],['cut1_k2','cut2_k2'],['cut2_k2','cut2_k3'],['cut2_k3','cut2_k4']],
        acceptance='Highest registered cutoff/kmesh is the candidate reference. Require final cutoff and final kmesh comparisons to pass at both sentinels, including their energy difference. Failed checks require a separately recorded extension.',
        koffset=[0,0,0],mpi_ranks_per_case=1,openmp_threads_per_worker=8,cpu_only=True,
        smearing='Oxides: Gaussian 0.05 eV; QE variational total energy includes smearing contribution. Cs: fixed occupations. No zero-smearing or SOC claim.',
        magnetism='Unconstrained collinear SCF initialized with two Mn species. Check final site sign pattern and net magnetization. No spin ground-state search.',
        hubbard='Dudarev effective U on Mn 3d with ortho-atomic projectors; same nominal U is not identical to VASP or another projector convention.',
        comparison_scope='Independent documented DFT references, not proven identical to MPtrj settings. No training/test selection. Exact previously registered distortion geometries.',
        prospective_path_grid=load(PATHS/'protocol.json')['prospective_DFT_grid'],
        source_hashes=dict(path_protocol=sha(PATHS/'protocol.json'),path_structures=sha(PATHS/'structures.json'),pseudopotentials=sha(PSEUDO/'prepared_manifest.json')),
        qe_binary_sha256=sha(QE/'bin/pw.x'),
        scripts_sha256={name:sha(Path(__file__).with_name(name)) for name in ['qe_distortion_convergence.py','qe_reference_io.py','run_qe_smoke.py']},
        documentation=['https://www.quantum-espresso.org/Doc/INPUT_PW.html','https://www.quantum-espresso.org/Doc/user_guide_PDF/Hubbard_input.pdf'])
    OUT.mkdir()
    for (system,key),text in inputs.items():
        d=OUT/system/key;d.mkdir(parents=True);(d/'scratch').mkdir();(d/'input.in').write_text(text)
    dump(OUT/'protocol.json',protocol)
    print(json.dumps(dict(registered=True,materials=len(material_jobs),SCFs=sum(map(len,material_jobs.values())))))


def summarize(system,protocol,results):
    comparisons={}
    for left,right in protocol['pair_checks']:
        checks={};relative={}
        for sentinel,_,_ in SENTINELS:
            a=results[left+'__'+sentinel]['prediction'];b=results[right+'__'+sentinel]['prediction']
            n=len(a['forces_eV_per_A'])
            checks[sentinel]=dict(absolute_energy_eV_per_atom=abs(a['energy_total_eV']-b['energy_total_eV'])/n,
                force_max_component_eV_per_A=float(abs(np.array(a['forces_eV_per_A'])-b['forces_eV_per_A']).max()),
                stress_max_component_GPa=float(abs(np.array(a['stress_tension_positive_GPa'])-b['stress_tension_positive_GPa']).max()))
        for level in [left,right]:relative[level]=(results[level+'__coupled6']['prediction']['energy_total_eV']-results[level+'__cubic']['prediction']['energy_total_eV'])/n
        delta=abs(relative[left]-relative[right])
        passed=all(v<=THRESHOLDS[k] for row in checks.values() for k,v in row.items()) and delta<=THRESHOLDS['relative_energy_eV_per_atom']
        comparisons[left+'__'+right]=dict(sentinels=checks,relative_energy_eV_per_atom=relative,
            relative_energy_change_eV_per_atom=delta,passed=passed)
    final_checks=['cut1_k2__cut2_k2','cut2_k3__cut2_k4']
    return dict(system=system,SCFs=len(results),checks=comparisons,numerically_converged=all(comparisons[k]['passed'] for k in final_checks),
        all_magnetic_checks_passed=all(r['magnetic_audit']['passed'] for r in results.values()),
        protocol_sha256=sha(OUT/'protocol.json'),results_sha256={key:sha(OUT/system/key/'completed.json') for key in results})


def worker(system):
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    protocol=load(OUT/'protocol.json')
    for name,digest in protocol['scripts_sha256'].items():
        if sha(Path(__file__).with_name(name))!=digest:raise ValueError('Registered code changed')
    if sha(QE/'bin/pw.x')!=protocol['qe_binary_sha256']:raise ValueError('QE binary changed')
    if sha(PSEUDO/'prepared_manifest.json')!=protocol['source_hashes']['pseudopotentials']:raise ValueError('Pseudo manifest changed')
    for item in load(PSEUDO/'prepared_manifest.json')['selected'][PROFILES[system]['functional']].values():
        if sha(ROOT/item['path'])!=item['sha256']:raise ValueError('Pseudopotential bytes changed')
    env=os.environ.copy();env.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    env['PATH']=str(QE/'bin')+os.pathsep+env['PATH'];results={}
    for job in protocol['jobs'][system]:
        d=OUT/system/job['key'];finish=d/'completed.json'
        if sha(d/'input.in')!=job['input_sha256']:raise ValueError('Input changed')
        if finish.exists():
            result=load(finish)
            if not result['passed'] or sha(d/'pw.out')!=result['output_sha256']:raise ValueError('Prior failed/changed case requires explicit diagnosis')
            results[job['key']]=result;continue
        if (d/'pw.out').exists():raise FileExistsError('Unfinished case: inspect its process before any recovery')
        dump(OUT/system/'status.json',dict(phase='SCF',worker_pid=os.getpid(),case=job['key'],completed=len(results)))
        start=time.time()
        with (d/'pw.out').open('xb') as log:
            process=subprocess.Popen([str(QE/'bin/pw.x'),'-in',str(d/'input.in')],cwd=d,env=env,stdout=log,stderr=subprocess.STDOUT)
            dump(d/'process.json',dict(pid=process.pid,worker_pid=os.getpid(),started_epoch=start));code=process.wait()
        result=dict(exit_code=code,seconds=time.time()-start,output_sha256=sha(d/'pw.out'),input_sha256=sha(d/'input.in'))
        try:
            if code!=0:raise RuntimeError(f'QE returned {code}')
            text=(d/'pw.out').read_text();atoms=atoms_from_record(job['structure']);pred=parse_total_output(text,len(atoms))
            independent=read(d/'pw.out',format='espresso-out')
            np.testing.assert_allclose(pred['energy_total_eV'],independent.get_potential_energy(),rtol=0,atol=1e-6)
            np.testing.assert_allclose(pred['forces_eV_per_A'],independent.get_forces(),rtol=0,atol=1e-7)
            np.testing.assert_allclose(pred['stress_tension_positive_GPa'],independent.get_stress(voigt=False)/units.GPa,rtol=0,atol=1e-5)
            mag=magnetic_audit(text,atoms,PROFILES[system]);result.update(prediction=pred,magnetic_audit=mag,independent_ASE_EFS_agreement=True,passed=True)
        except Exception as exc:result.update(passed=False,error=repr(exc))
        dump(finish,result);results[job['key']]=result
        print(json.dumps(dict(system=system,case=job['key'],passed=result['passed'],seconds=result['seconds'],magnetic=result.get('magnetic_audit'))),flush=True)
        if not result['passed'] or not result['magnetic_audit']['passed']:
            dump(OUT/system/'status.json',dict(phase='needs_diagnosis',case=job['key'],worker_pid=os.getpid(),completed=len(results)));return
    dump(OUT/system/'completed.json',summarize(system,protocol,results))
    dump(OUT/system/'status.json',dict(phase='complete',worker_pid=os.getpid(),SCFs=len(results)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--register',action='store_true');parser.add_argument('--system',choices=list(PROFILES));args=parser.parse_args()
    if args.register:register()
    elif args.system:worker(args.system)
    else:parser.error('Choose --register or --system')
