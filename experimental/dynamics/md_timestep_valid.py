"""Registered NVE time-step diagnostics before finite-temperature NPT studies.

Each model/material starts all step sizes from identical coordinates/momenta.
This 2 ps numerical study is not a thermal-equilibrium or transition study.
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
import numpy as np
from ase import Atoms,units
from ase.md.verlet import VelocityVerlet
from ase.neighborlist import neighbor_list
from evaluate_bounded_test import locked_runs,read,restore,sha

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'results/structural_relaxation_20261116'
OUT=ROOT/'results/md_timestep_validation_20261116'
SETTINGS=dict(timesteps_fs=[.5,1.,2.],duration_ps=2.,initial_temperature_K=1000.,velocity_seed=92701,
    repeat=[2,2,2],sample_interval_fs=20.,minimum_periodic_distance_A=.7,
    maximum_energy_range_eV_per_atom=.005,maximum_absolute_energy_drift_eV_per_atom_per_ps=.001,
    permitted_production_timesteps_fs=[.5,1.])


def dump(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def load_atoms(path):
    data=read(path)
    return Atoms(numbers=data['numbers'],cell=data['cell_A'],scaled_positions=data['scaled_positions'],pbc=True)


def initialize_momenta(atoms,temperature,seed):
    rng=np.random.default_rng(seed);masses=atoms.get_masses()[:,None]
    momentum=rng.normal(size=(len(atoms),3))*np.sqrt(masses*units.kB*temperature)
    momentum-=masses*momentum.sum(axis=0)/masses.sum()
    dof=3*len(atoms)-3
    if dof<=0:raise ValueError('Need multiple atoms for zero total momentum')
    momentum*=np.sqrt(dof*units.kB*temperature/np.sum(momentum**2/masses))
    atoms.set_momenta(momentum)


def integrate(atoms,dt_fs,duration_ps,directory,sample_fs=20.,distance_guard=.7,status=None):
    if directory.exists():raise FileExistsError('Prior/partial MD case requires explicit diagnosis')
    directory.mkdir(parents=True)
    steps=int(round(duration_ps*1000/dt_fs))
    if abs(steps*dt_fs-duration_ps*1000)>1e-10:raise ValueError('Duration must contain integer steps')
    sample_every=int(round(sample_fs/dt_fs))
    if sample_every<1 or abs(sample_every*dt_fs-sample_fs)>1e-10:raise ValueError('Sampling interval is incompatible')
    np.savez_compressed(directory/'initial_state.npz',numbers=atoms.numbers,cell_A=atoms.cell.array,positions_A=atoms.positions,momenta=atoms.get_momenta())
    energies=[];times=[];frames=[];velocities=[];frame_times=[];temperatures=[]
    start=time.time();failure=None
    dynamics=VelocityVerlet(atoms,timestep=dt_fs*units.fs)
    with (directory/'energies.jsonl').open('x') as stream:
        def observe():
            potential=float(atoms.get_potential_energy());kinetic=float(atoms.get_kinetic_energy());total=(potential+kinetic)/len(atoms)
            if not np.isfinite([potential,kinetic,*atoms.positions.ravel(),*atoms.get_momenta().ravel()]).all():raise ValueError('Nonfinite dynamics')
            t=dynamics.nsteps*dt_fs/1000;temperature=2*kinetic/((3*len(atoms)-3)*units.kB)
            row=dict(step=dynamics.nsteps,time_ps=t,potential_eV_per_atom=potential/len(atoms),kinetic_eV_per_atom=kinetic/len(atoms),
                total_eV_per_atom=total,temperature_K_dof3Nm3=temperature)
            stream.write(json.dumps(row,allow_nan=False)+'\n');energies.append(total);times.append(t);temperatures.append(temperature)
            if dynamics.nsteps%sample_every==0:
                stream.flush()
                distances=neighbor_list('d',atoms,distance_guard,self_interaction=False)
                if len(distances) and min(distances)<distance_guard:raise ValueError('Periodic collision guard triggered')
                frames.append(atoms.positions.copy());velocities.append(atoms.get_velocities().copy());frame_times.append(t)
                dump(directory/'status.json',dict(pid=os.getpid(),phase='NVE',step=dynamics.nsteps,planned_steps=steps,elapsed_seconds=time.time()-start))
                if status is not None:status(dynamics.nsteps,steps)
        dynamics.attach(observe,interval=1)
        try:dynamics.run(steps)
        except Exception as exc:failure=repr(exc)
    energies=np.array(energies);times=np.array(times)
    slope=float(np.polyfit(times,energies-energies[0],1)[0]) if len(times)>1 else None
    energy_range=float(np.ptp(energies)) if len(energies) else None
    np.savez_compressed(directory/'trajectory.npz',numbers=atoms.numbers,cell_A=atoms.cell.array,positions_A=np.array(frames),
        velocities_A_per_ASE_time=np.array(velocities),frame_times_ps=np.array(frame_times),time_ps=times,
        total_energy_eV_per_atom=energies,temperature_K_dof3Nm3=np.array(temperatures))
    result=dict(timestep_fs=dt_fs,duration_ps=duration_ps,steps_completed=dynamics.nsteps,planned_steps=steps,n_atoms=len(atoms),
        error=failure,energy_range_eV_per_atom=energy_range,energy_linear_drift_eV_per_atom_per_ps=slope,
        energy_end_minus_start_eV_per_atom=float(energies[-1]-energies[0]) if len(energies) else None,
        energy_error_RMS_eV_per_atom=float(np.sqrt(np.mean((energies-energies[0])**2))) if len(energies) else None,
        net_momentum_norm=float(np.linalg.norm(atoms.get_momenta().sum(axis=0))),seconds=time.time()-start,
        artifacts_sha256={p.name:sha(p) for p in directory.iterdir() if p.is_file()},
        integrator_finished=bool(failure is None and dynamics.nsteps==steps))
    result['passed']=bool(result['integrator_finished'] and energy_range<=SETTINGS['maximum_energy_range_eV_per_atom'] and abs(slope)<=SETTINGS['maximum_absolute_energy_drift_eV_per_atom_per_ps'])
    dump(directory/'completed.json',result)
    return result


def register():
    if OUT.exists():raise FileExistsError('Existing NVE protocol')
    locked_runs(ROOT);complete=read(SOURCE/'completed.json');protocol=read(SOURCE/'protocol.json');audit=read(SOURCE/'independent_replay_audit.json')
    if not audit['all_passed'] or audit['completion_sha256']!=sha(SOURCE/'completed.json'):raise ValueError('Relaxed cells not audited')
    jobs=[]
    for system,models in complete['downstream_structures'].items():
        if system=='CsPbI3_delta':continue
        for name,selection in models.items():
            key=selection['chosen_case'];saved=read(SOURCE/(key+'.json'));path=SOURCE/key/'final_structure.json'
            if not saved['accepted'] or sha(SOURCE/(key+'.json'))!=complete['result_sha256'][key] or sha(path)!=saved['artifacts_sha256']['final_structure.json']:raise ValueError('Relaxed source changed')
            jobs.append(dict(system=system,name=name,chosen_case=key,run=saved['run'],formula=protocol['source_structures'][system]['formula'],structure=str(path.relative_to(ROOT)),structure_sha256=sha(path)))
    import ase
    registered=dict(settings=SETTINGS,jobs=jobs,model_materials=len(jobs),NVE_cases=len(jobs)*len(SETTINGS['timesteps_fs']),ase_version=ase.__version__,
        initialization_hashes=protocol['initialization_state_dict_sha256'],source_sha256={n:sha(SOURCE/n) for n in ['completed.json','protocol.json','independent_replay_audit.json']},
        initial_state='2x2x2 repeat of independently replayed relaxed cell. Identical exact positions/momenta for all time steps of a given model/material. Gaussian mass-weighted velocities, remove center-of-mass momentum, rescale to 1000 K using 3N-3 DOF.',
        ensemble='NVE Velocity Verlet; fixed cell; no thermostat, barostat or velocity correction during integration.',
        selection='Largest of 0.5 and 1 fs passing the registered energy-range and drift thresholds. 2 fs is diagnostic only. Failure of 0.5 fs requires separate follow-up; no silent threshold relaxation.',
        scope='2 ps integration check, not equilibrated 1000 K ensemble, size/time convergence of material observables, heating/cooling, phase transition or Tc evidence.',
        scripts_sha256={n:sha(Path(__file__).with_name(n)) for n in ['md_timestep_validation.py','evaluate_bounded_test.py']},
        source='https://docs.ase-lib.org/_modules/ase/md/verlet.html')
    OUT.mkdir();dump(OUT/'protocol.json',registered);print(json.dumps(dict(registered=True,jobs=len(jobs),cases=registered['NVE_cases'])))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--register',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.register:register();return
    if not args.resume:parser.error('Execution requires prior registration and --resume')
    if not 1<=len([x for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x])<=2:raise ValueError('Explicit one/two GPU limit required')
    import torch,ase
    protocol=read(OUT/'protocol.json');locked_runs(ROOT)
    if ase.__version__!=protocol['ase_version']:raise ValueError('ASE changed')
    for n,h in protocol['scripts_sha256'].items():
        if sha(Path(__file__).with_name(n))!=h:raise ValueError('Protocol code changed')
    for n,h in protocol['source_sha256'].items():
        if sha(SOURCE/n)!=h:raise ValueError('Relaxation source changed')
    results={}
    for job in protocol['jobs']:
        key=job['system']+'__'+job['name'];folder=OUT/key;folder.mkdir(exist_ok=True)
        if sha(ROOT/job['structure'])!=job['structure_sha256']:raise ValueError('Chosen cell changed')
        initial=load_atoms(ROOT/job['structure']).repeat(SETTINGS['repeat']);initialize_momenta(initial,SETTINGS['initial_temperature_K'],SETTINGS['velocity_seed'])
        calc=model=None;cases={}
        for dt in SETTINGS['timesteps_fs']:
            label=str(dt).replace('.','p')+'fs';directory=folder/label
            if (directory/'completed.json').exists():
                value=read(directory/'completed.json')
                for n,h in value['artifacts_sha256'].items():
                    if sha(directory/n)!=h:raise ValueError('Completed NVE artifact changed')
                cases[label]=value;continue
            if calc is None:
                calc,model=restore(job['run'],ROOT,job['formula'])
                if not job['run'].get('output'):
                    h=hashlib.sha256()
                    for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
                    if h.hexdigest()!=protocol['initialization_hashes']['chgnet' if 'chgnet' in job['name'] else 'mace']:raise ValueError('Foundation changed')
            atoms=initial.copy();atoms.calc=calc
            def status(step,steps):dump(OUT/'status.json',dict(pid=os.getpid(),phase='NVE',job=key,timestep_fs=dt,step=step,planned_steps=steps))
            value=integrate(atoms,dt,SETTINGS['duration_ps'],directory,SETTINGS['sample_interval_fs'],SETTINGS['minimum_periodic_distance_A'],status)
            cases[label]=value;print(json.dumps(dict(job=key,timestep_fs=dt,passed=value['passed'],error=value['error'],energy_range=value['energy_range_eV_per_atom'],seconds=value['seconds'])),flush=True)
        valid=[v['timestep_fs'] for v in cases.values() if v['passed'] and v['timestep_fs'] in SETTINGS['permitted_production_timesteps_fs']]
        result=dict(job=job,cases=cases,selected_timestep_fs=max(valid) if valid else None)
        dump(folder/'completed.json',result);results[key]=dict(path=str((folder/'completed.json').relative_to(ROOT)),sha256=sha(folder/'completed.json'))
        del initial,calc,model;gc.collect();torch.cuda.empty_cache()
    locked_runs(ROOT);dump(OUT/'completed.json',dict(jobs=len(results),cases=protocol['NVE_cases'],results=results,protocol_sha256=sha(OUT/'protocol.json'),scope=protocol['scope']))
    dump(OUT/'status.json',dict(phase='complete',pid=os.getpid(),jobs=len(results)))


if __name__=='__main__':main()
