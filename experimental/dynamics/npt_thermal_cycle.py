"""Registered heating/cooling MD with explicit MTK state and chunked recovery.

This is a finite-temperature sampling experiment, not a phase classifier.
Unconverged trajectories and failed numerical checks remain in the record.
Training, model selection, and all source structures remain immutable.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import datetime
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

import numpy as np
from ase import Atoms, units
from ase.md.nose_hoover_chain import MTKNPT
from ase.neighborlist import neighbor_list

from evaluate_bounded_test import locked_runs, read, restore, sha
from md_timestep_validation import initialize_momenta, load_atoms

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/npt_heating_cooling_20261117'
RELAX = ROOT / 'results/structural_relaxation_20261116'
NVE = ROOT / 'results/md_timestep_validation_20261116'
SETTINGS = dict(
    timestep_fs=1., pressure_GPa=0., thermostat_time_fs=100.,
    barostat_time_fs=1000., tchain=3, pchain=3, tloop=1, ploop=1,
    sample_interval_fs=20., checkpoint_interval_fs=250.,
    initial_temperature_K=300., minimum_distance_A=.7,
    volume_ratio_limits=[.4, 2.], maximum_cell_condition_number=30.,
    maximum_extended_energy_range_eV_per_atom=.005,
    maximum_absolute_extended_energy_drift_eV_per_atom_per_ps=.001)
SYSTEMS = ['SrMnO3', 'LaMnO3', 'CsPbI3_black']
TEMPERATURES = dict(SrMnO3=[300, 600, 900, 1200],
                    LaMnO3=[300, 600, 900, 1200],
                    CsPbI3_black=[300, 450, 600, 750])
REPRESENTATIVES = ['frozen_mace', 'frozen_chgnet', 'efs_seed17',
                   'auxiliary_seed17', 'fusion_seed17']
SCRIPTS = ['npt_heating_cooling.py', 'evaluate_bounded_test.py',
           'md_timestep_validation.py', 'perovskite_geometry.py']


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save_npz(path, **arrays):
    if path.exists():
        raise FileExistsError('Refusing to replace recorded trajectory: ' + str(path))
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def make_dynamics(atoms, temperature, settings):
    return MTKNPT(atoms, timestep=settings['timestep_fs'] * units.fs,
                  temperature_K=temperature,
                  pressure_au=settings['pressure_GPa'] * units.GPa,
                  tdamp=settings['thermostat_time_fs'] * units.fs,
                  pdamp=settings['barostat_time_fs'] * units.fs,
                  tchain=settings['tchain'], pchain=settings['pchain'],
                  tloop=settings['tloop'], ploop=settings['ploop'])


def capture_state(dynamics):
    """All evolving variables of the pinned ASE MTKNPT implementation."""
    return dict(state_q=dynamics._q.copy(), state_p=dynamics._p.copy(),
                state_h=dynamics._h.copy(), state_p_g=dynamics._p_g.copy(),
                state_eta=dynamics._thermostat._eta.copy(),
                state_p_eta=dynamics._thermostat._p_eta.copy(),
                state_xi=dynamics._barostat._xi.copy(),
                state_p_xi=dynamics._barostat._p_xi.copy(),
                state_nsteps=np.array(dynamics.nsteps, dtype=np.int64))


def restore_state(dynamics, state):
    for key in ['q', 'p', 'h', 'p_g']:
        setattr(dynamics, '_' + key, state['state_' + key].copy())
    for obj, names in [(dynamics._thermostat, ['eta', 'p_eta']),
                       (dynamics._barostat, ['xi', 'p_xi'])]:
        for key in names:
            setattr(obj, '_' + key, state['state_' + key].copy())
    dynamics.nsteps = int(state['state_nsteps'])
    dynamics._update_atoms()


def guard_geometry(atoms, initial_volume, settings):
    values = [atoms.positions, atoms.get_momenta(), atoms.cell.array]
    if not all(np.isfinite(v).all() for v in values):
        raise FloatingPointError('Nonfinite atom/cell state')
    volume = float(np.linalg.det(atoms.cell.array))
    low, high = settings['volume_ratio_limits']
    if not low <= volume / initial_volume <= high:
        raise ValueError('Registered cell-volume/orientation guard triggered')
    if np.linalg.cond(atoms.cell.array) > settings['maximum_cell_condition_number']:
        raise ValueError('Registered cell-condition guard triggered')
    distances = neighbor_list('d', atoms, settings['minimum_distance_A'],
                              self_interaction=False)
    if len(distances) and min(distances) < settings['minimum_distance_A']:
        raise ValueError('Registered periodic collision guard triggered')


def sample(dynamics, settings, initial_volume):
    atoms = dynamics.atoms
    guard_geometry(atoms, initial_volume, settings)
    n = len(atoms)
    potential = float(atoms.get_potential_energy())
    kinetic = float(atoms.get_kinetic_energy())
    extended = dynamics.get_conserved_energy()
    virial_stress = atoms.get_stress(voigt=False) / units.GPa
    total_stress = atoms.get_stress(voigt=False, include_ideal_gas=True) / units.GPa
    row = dict(step=dynamics.nsteps,
               time_ps=dynamics.nsteps * settings['timestep_fs'] / 1000,
               positions_A=atoms.positions.copy(), momenta=atoms.get_momenta(),
               cell_A=atoms.cell.array.copy(),
               potential_eV_per_atom=potential / n, kinetic_eV_per_atom=kinetic / n,
               extended_energy_eV_per_atom=extended / n,
               temperature_K_dof3N=2 * kinetic / (3 * n * units.kB),
               temperature_K_dof3Nm3=2 * kinetic / ((3 * n - 3) * units.kB),
               volume_A3_per_atom=atoms.get_volume() / n,
               stress_virial_GPa=virial_stress, stress_total_GPa=total_stress,
               pressure_with_kinetic_GPa=-np.trace(total_stress) / 3,
               net_momentum_norm=float(np.linalg.norm(atoms.get_momenta().sum(axis=0))))
    if not all(np.isfinite(v).all() for v in row.values()):
        raise FloatingPointError('Nonfinite thermodynamic observation')
    return row


def checked_chunks(directory, manifest):
    for entry in manifest['chunks']:
        path = directory / entry['file']
        if sha(path) != entry['sha256']:
            raise ValueError('Recorded trajectory hash changed: ' + str(path))
        yield path


def summarize_stage(directory, manifest, settings, stage):
    keys = ['time_ps', 'extended_energy_eV_per_atom', 'temperature_K_dof3N',
            'volume_A3_per_atom', 'pressure_with_kinetic_GPa']
    values = {key: [] for key in keys}
    for path in checked_chunks(directory, manifest):
        with np.load(path, allow_pickle=False) as data:
            for key in keys:
                values[key].extend(data[key].tolist())
    arrays = {key: np.asarray(value) for key, value in values.items()}
    t = arrays['time_ps']
    e = arrays['extended_energy_eV_per_atom']
    slope = float(np.polyfit(t, e-e[0], 1)[0])
    spread = float(np.ptp(e))
    production = t > stage['equilibration_ps']
    if not production.any():
        raise ValueError('No samples after registered equilibration window')
    statistics = {}
    for key in keys[2:]:
        v = arrays[key][production]
        half = len(v)//2
        statistics[key] = dict(mean=float(v.mean()), standard_deviation=float(v.std(ddof=1)),
                               first_half_mean=float(v[:half].mean()),
                               second_half_mean=float(v[half:].mean()))
    return dict(stage=stage, integrator_finished=True,
                numerical_energy_check_passed=bool(
                    spread <= settings['maximum_extended_energy_range_eV_per_atom']
                    and abs(slope) <= settings['maximum_absolute_extended_energy_drift_eV_per_atom_per_ps']),
                extended_energy_range_eV_per_atom=spread,
                extended_energy_drift_eV_per_atom_per_ps=slope,
                sampled_frames=len(t), production_frames=int(production.sum()),
                statistics=statistics, production_equilibrated=None,
                note='Descriptive correlated samples only. Equilibration, effective sample size, geometry, size/time/seed checks are separate; no Tc or phase assignment.',
                manifest_sha256=sha(directory/'manifest.json'))


def integrate_stage(atoms, directory, stage, settings, initial_volume,
                    identity, status=None, chunk_limit=None):
    """Commit complete chunks; recover all MTK variables from the last commit.

    A failed stage is never implicitly retried. Orphaned files from an actual
    interruption are retained separately before exact-checkpoint continuation.
    """
    manifest_path = directory/'manifest.json'
    specification = dict(stage=stage, settings=settings, identity=identity,
                         initial_volume_A3=initial_volume)
    if (directory/'failed.json').exists():
        raise ValueError('Diagnose the recorded failed stage before any follow-up')
    dynamics = make_dynamics(atoms, stage['temperature_K'], settings)
    steps = int(round(stage['duration_ps']*1000/settings['timestep_fs']))
    every = int(round(settings['sample_interval_fs']/settings['timestep_fs']))
    chunk = int(round(settings['checkpoint_interval_fs']/settings['timestep_fs']))
    if (steps*settings['timestep_fs'] != stage['duration_ps']*1000 or every < 1
            or chunk < every or every*settings['timestep_fs'] != settings['sample_interval_fs']
            or chunk*settings['timestep_fs'] != settings['checkpoint_interval_fs']):
        raise ValueError('Duration/sample/checkpoint intervals must contain integer time steps')
    if directory.exists():
        manifest = read(manifest_path)
        if manifest['specification'] != specification:
            raise ValueError('Cannot continue a changed NPT specification')
        files = list(checked_chunks(directory, manifest))
        source = files[-1] if files else directory/'initial_state.npz'
        if not files and sha(source) != manifest['initial_state_sha256']:
            raise ValueError('Initial NPT state changed')
        with np.load(source, allow_pickle=False) as state:
            if not np.array_equal(state['numbers'], atoms.numbers):
                raise ValueError('Checkpoint atom order changed')
            restore_state(dynamics, state)
        if dynamics.nsteps != manifest['steps_committed']:
            raise ValueError('Checkpoint step does not match commit record')
        if (directory/'completed.json').exists():
            result = read(directory/'completed.json')
            if result['manifest_sha256'] != sha(manifest_path):
                raise ValueError('Completed stage manifest changed')
            return result
        committed = {p.name for p in files}
        orphans = [p for p in directory.glob('chunk_*.npz*') if p.name not in committed]
        if orphans:
            preserved = directory/'uncommitted'
            preserved.mkdir(exist_ok=True)
            for path in orphans:
                path.rename(preserved/(str(time.time_ns())+'_'+path.name))
        with (directory/'continuations.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(at_utc=utc(), pid=os.getpid(), from_step=dynamics.nsteps,
                                         uncommitted_files_preserved=len(orphans)))+'\n')
    else:
        directory.mkdir(parents=True)
        save_npz(directory/'initial_state.npz', numbers=atoms.numbers,
                 **capture_state(dynamics))
        manifest = dict(specification=specification, initial_state_sha256=sha(directory/'initial_state.npz'),
                        steps_committed=0, chunks=[], created_at_utc=utc())
        dump(manifest_path, manifest)
    rows = []
    last_observed = -1

    def observe():
        nonlocal last_observed
        if dynamics.nsteps == last_observed:
            return
        rows.append(sample(dynamics, settings, initial_volume))
        last_observed = dynamics.nsteps

    dynamics.attach(observe, interval=every)
    started = time.time()
    committed_now = 0
    try:
        while dynamics.nsteps < steps:
            begin = dynamics.nsteps
            rows = []
            if begin == 0:
                observe()
            dynamics.run(min(chunk, steps-begin))
            if dynamics.nsteps == steps and last_observed != steps:
                observe()
            if not rows:
                raise ValueError('Empty observation chunk')
            filename = f'chunk_{begin:07d}_{dynamics.nsteps:07d}.npz'
            arrays = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
            save_npz(directory/filename, numbers=atoms.numbers,
                     **arrays, **capture_state(dynamics))
            manifest['chunks'].append(dict(file=filename, sha256=sha(directory/filename),
                                            begin_step=begin, end_step=dynamics.nsteps))
            manifest['steps_committed'] = dynamics.nsteps
            dump(manifest_path, manifest)
            progress = dict(at_utc=utc(), pid=os.getpid(), phase='NPT', identity=identity,
                            stage=stage, step=dynamics.nsteps, planned_steps=steps,
                            seconds_this_invocation=time.time()-started)
            dump(directory/'status.json', progress)
            if status is not None:
                status(progress)
            committed_now += 1
            if chunk_limit is not None and committed_now >= chunk_limit and dynamics.nsteps < steps:
                return dict(checkpointed=True, steps_completed=dynamics.nsteps)
        result = summarize_stage(directory, manifest, settings, stage)
        dump(directory/'completed.json', result)
        dump(directory/'status.json', dict(pid=os.getpid(), phase='complete',
                                            numerical_energy_check_passed=result['numerical_energy_check_passed']))
        return result
    except Exception as exc:
        save_npz(directory/('failed_state_'+str(time.time_ns())+'.npz'),
                 numbers=atoms.numbers, **capture_state(dynamics))
        dump(directory/'failed.json', dict(error=repr(exc), at_utc=utc(), pid=os.getpid(),
                                           step=dynamics.nsteps, last_committed_step=manifest['steps_committed']))
        raise


def schedule(system, duration_ps):
    temperatures = TEMPERATURES[system]
    sequence = [('heating', t) for t in temperatures]
    sequence += [('cooling', t) for t in temperatures[-2::-1]]
    return [dict(index=i, direction=direction, temperature_K=t, duration_ps=duration_ps,
                 equilibration_ps=.4*duration_ps)
            for i, (direction, t) in enumerate(sequence)]


def register():
    if OUT.exists():
        raise FileExistsError('NPT protocol already exists')
    import ase
    import ase.md.nose_hoover_chain as mtk_module
    from perovskite_geometry import make_reference
    locked_runs(ROOT)
    completed = read(RELAX/'completed.json')
    relaxation_protocol = read(RELAX/'protocol.json')
    audit = read(RELAX/'independent_replay_audit.json')
    if not audit['all_passed'] or audit['completion_sha256'] != sha(RELAX/'completed.json'):
        raise ValueError('Source relaxed structures have not passed independent replay')
    nve_completed = read(NVE/'completed.json')
    sources = []
    for system in SYSTEMS:
        for name, chosen in completed['downstream_structures'][system].items():
            key = chosen['chosen_case']
            result = read(RELAX/(key+'.json'))
            path = RELAX/key/'final_structure.json'
            if (not result['accepted'] or sha(RELAX/(key+'.json')) != completed['result_sha256'][key]
                    or sha(path) != result['artifacts_sha256']['final_structure.json']):
                raise ValueError('Relaxed source changed')
            nve_key = system+'__'+name
            entry = nve_completed['results'][nve_key]
            if sha(ROOT/entry['path']) != entry['sha256']:
                raise ValueError('NVE result changed')
            if read(ROOT/entry['path'])['selected_timestep_fs'] != SETTINGS['timestep_fs']:
                raise ValueError('Requested time step has not passed NVE validation')
            sources.append(dict(system=system, name=name, run=result['run'],
                                formula=relaxation_protocol['source_structures'][system]['formula'],
                                structure=str(path.relative_to(ROOT)), structure_sha256=sha(path),
                                source_nve_sha256=entry['sha256']))
    jobs = []
    for tier in ['pilot', 'velocity_replicates', 'size_check', 'dwell_check']:
        for source in sources:
            name = source['name']
            if tier == 'velocity_replicates' and not (name in ['frozen_mace', 'frozen_chgnet']
                    or any(name.startswith(v+'_seed') for v in ['efs', 'auxiliary', 'fusion'])):
                continue
            if tier in ['size_check', 'dwell_check'] and name not in REPRESENTATIVES:
                continue
            seeds = [73, 109] if tier == 'velocity_replicates' else [37]
            repeat = [4, 4, 4] if tier == 'size_check' else [2, 2, 2]
            duration = 10. if tier == 'dwell_check' else 5.
            initial = load_atoms(ROOT/source['structure']).repeat(repeat)
            reference = make_reference(initial, 'Pb' if source['system']=='CsPbI3_black' else 'Mn',
                                        'I' if source['system']=='CsPbI3_black' else 'O')
            if not reference['regular_B_grid'] or not reference['R_compatible'] or not all(reference['M_compatible']):
                raise ValueError('MD cell does not accommodate all registered M/R tilt modes')
            for seed in seeds:
                key = f"{tier}__{source['system']}__{name}__v{seed}"
                jobs.append(dict(**source, key=key, tier=tier, velocity_seed=seed, repeat=repeat,
                                 n_atoms=len(initial), initial_volume_A3=initial.get_volume(),
                                 stages=schedule(source['system'], duration), geometry_reference=reference))
    protocol = dict(created_at_utc=utc(), settings=SETTINGS, jobs=jobs,
        tiers={tier:sum(j['tier']==tier for j in jobs) for tier in ['pilot','velocity_replicates','size_check','dwell_check']},
        ase_version=ase.__version__, ase_mtk_source_sha256=sha(Path(inspect.getfile(mtk_module))),
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [RELAX/'completed.json',RELAX/'protocol.json',
            RELAX/'independent_replay_audit.json',NVE/'completed.json',NVE/'protocol.json']},
        scripts_sha256={name:sha(Path(__file__).with_name(name)) for name in SCRIPTS},
        initialization_hashes=relaxation_protocol['initialization_state_dict_sha256'],
        temperature_grids=TEMPERATURES,
        ensemble='ASE full-cell MTK NPT, zero external pressure, no symmetry/atom constraints; pinned implementation uses 3N thermostat and 9 cell variables in chain masses.',
        initialization='Mass-weighted Gaussian momenta, zero total momentum, 300 K using 3N-3 DOF, fixed velocity seed. Both 3N and 3N-3 temperatures saved; thermostat uses the unmodified ASE 3N convention.',
        stage_boundary='Carry atom positions, momenta and full cell forward. Recreate MTK chains and zero cell momenta at each temperature change; no velocity rescaling. Exclude first 40 percent of each dwell from statistics. Never compare extended energies across thermostat resets.',
        continuation='Within a plateau preserve q,p,h,p_g,eta,p_eta,xi,p_xi and step count; hash verified chunks committed atomically. Preserve uncommitted chunks on explicit resume. Do not retry recorded failures.',
        coverage='All 20 locked models in all three materials for the initial 35 ps cycle. Three velocity seeds for frozen baselines and all three training seeds of EFS/auxiliary/fusion. Fixed seed17 representatives plus both baselines for 4x4x4 and 70 ps dwell comparisons. Magnetic/capacity/unchanged CHGNet copies remain in the initial panel, not three-velocity-seed MD claims.',
        size_rationale='Even 2x2x2 and 4x4x4 repeats accommodate M/R parity and the candidate La fusion q=(0,-1/2,-1/2); this does not establish convergence or resolve longer correlation lengths.',
        adequacy=dict(effective_independent_samples_minimum=20, temperature_relative_mean_tolerance=.05,
            within_dwell_half_mean_volume_relative_tolerance=.005,
            within_dwell_half_mean_JT_amplitude_A_tolerance=.02,
            within_dwell_half_mean_rotation_degrees_tolerance=1.,
            status='To be assessed with block/autocorrelation analysis after geometry extraction; unmet checks require separately registered longer sampling or larger sizes. A finished trajectory is not a converged result.'),
        phase_interpretation='No forced orthorhombic/tetragonal/cubic sequence. Report geometric order-parameter distributions and correlations with validity flags; no Tc until size, time, velocity seed, heating/cooling and independent-reference checks support it. No vector spin dynamics or magnetic transition prediction.',
        references=['https://docs.ase-lib.org/_modules/ase/md/nose_hoover_chain.html',
                    'https://doi.org/10.1063/1.467468',
                    'https://doi.org/10.1021/acs.jpcc.3c01542',
                    'https://doi.org/10.1063/5.0328174'],
        scope='Registered coarse heating/cooling and predefined follow-ups; 5/10 ps dwell times are starting sampling budgets, not an assertion of equilibrium or converged phase-transition temperatures.')
    OUT.mkdir()
    dump(OUT/'protocol.json', protocol)
    print(json.dumps(dict(registered=True, jobs=len(jobs), tiers=protocol['tiers'],
                          total_stages=sum(len(j['stages']) for j in jobs))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--system', choices=SYSTEMS)
    parser.add_argument('--tier', choices=['pilot','velocity_replicates','size_check','dwell_check'], default='pilot')
    args = parser.parse_args()
    if args.register:
        register()
        return
    if not args.resume or args.system is None:
        parser.error('Execution requires --resume --system and prior registration')
    if not 1 <= len([v for v in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if v.strip()]) <= 2:
        raise ValueError('Explicit one/two-GPU limit required')
    import torch
    import ase
    import ase.md.nose_hoover_chain as mtk_module
    torch.set_num_threads(2)
    protocol = read(OUT/'protocol.json')
    locked_runs(ROOT)
    if ase.__version__ != protocol['ase_version'] or sha(Path(inspect.getfile(mtk_module))) != protocol['ase_mtk_source_sha256']:
        raise ValueError('Pinned ASE integrator changed')
    for name, digest in protocol['scripts_sha256'].items():
        if sha(Path(__file__).with_name(name)) != digest:
            raise ValueError('Registered MD source changed: '+name)
    for name, digest in protocol['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Registered prerequisite changed: '+name)
    worker_key = args.tier+'__'+args.system
    worker_status = OUT/(worker_key+'_status.json')
    # Exclusive process lock prevents two workers from advancing the same cells.
    import fcntl
    with (OUT/(worker_key+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = [j for j in protocol['jobs'] if j['tier']==args.tier and j['system']==args.system]
        outcomes = []
        for job in jobs:
            directory = OUT/job['key']
            if (directory/'completed.json').exists() or (directory/'failed.json').exists():
                terminal = 'completed.json' if (directory/'completed.json').exists() else 'failed.json'
                outcomes.append(dict(key=job['key'], terminal=terminal, sha256=sha(directory/terminal)))
                continue
            directory.mkdir(exist_ok=True)
            calc = model = atoms = None
            try:
                if sha(ROOT/job['structure']) != job['structure_sha256']:
                    raise ValueError('Starting structure changed')
                calc, model = restore(job['run'], ROOT, job['formula'])
                if not job['run'].get('output'):
                    h = hashlib.sha256()
                    for k,v in sorted(model.state_dict().items()):
                        h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
                    if h.hexdigest() != protocol['initialization_hashes']['chgnet' if 'chgnet' in job['name'] else 'mace']:
                        raise ValueError('Foundation weights changed')
                atoms = load_atoms(ROOT/job['structure']).repeat(job['repeat'])
                initialize_momenta(atoms, SETTINGS['initial_temperature_K'], job['velocity_seed'])
                atoms.calc = calc
                stage_results = []
                for stage in job['stages']:
                    stage_dir = directory/f"stage_{stage['index']:02d}_{stage['direction']}_{stage['temperature_K']}K"
                    value = integrate_stage(atoms, stage_dir, stage, protocol['settings'],
                                             job['initial_volume_A3'], dict(job_key=job['key'],
                                             protocol_sha256=sha(OUT/'protocol.json')),
                                             status=lambda s:dump(worker_status,s))
                    stage_results.append(dict(path=str((stage_dir/'completed.json').relative_to(ROOT)),
                                              sha256=sha(stage_dir/'completed.json')))
                    print(json.dumps(dict(job=job['key'], stage=stage['index'],
                          energy_check=value['numerical_energy_check_passed'], statistics=value['statistics'])),flush=True)
                    if not value['numerical_energy_check_passed']:
                        raise ValueError('Registered extended-energy check failed; later temperature stages not run')
                dump(directory/'completed.json', dict(job_key=job['key'], stages=stage_results,
                      protocol_sha256=sha(OUT/'protocol.json'), finished_at_utc=utc(),
                      sampling_adequacy='Not yet assessed; numerical completion is not equilibrium or Tc evidence'))
                outcomes.append(dict(key=job['key'], terminal='completed.json',sha256=sha(directory/'completed.json')))
            except Exception as exc:
                dump(directory/'failed.json',dict(job_key=job['key'],error=repr(exc),at_utc=utc(),pid=os.getpid()))
                outcomes.append(dict(key=job['key'],terminal='failed.json',sha256=sha(directory/'failed.json')))
                print(json.dumps(dict(job=job['key'],error=repr(exc))),flush=True)
            finally:
                del atoms, calc, model
                gc.collect();torch.cuda.empty_cache()
        locked_runs(ROOT)
        dump(OUT/(worker_key+'_completed.json'),dict(outcomes=outcomes,at_utc=utc(),protocol_sha256=sha(OUT/'protocol.json')))
        dump(worker_status,dict(phase='complete',pid=os.getpid(),outcomes=outcomes))


if __name__ == '__main__':
    main()
