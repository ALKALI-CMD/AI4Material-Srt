"""Separate large-cell, double-precision follow-up for eight primary failures.

The original float32 calculations and all their failures remain untouched.
Wait for the existing precision diagnostic and large float32 worker to finish
before allocating large double-precision graphs on the shared 80 GB GPU.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import datetime
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
import equilibrium_phonons as core
from equilibrium_phonons_asr_refinement import reconstruct
from chgnet_force_precision import CHGNetFirstDerivativeCalculator, canonical_hash, official_source_hashes

ROOT = core.ROOT
OUT = ROOT / 'results/chgnet_large_cell_float64_20261117'
DIAGNOSTIC = ROOT / 'results/chgnet_phonon_precision_diagnostic_20261117'
LEGACY = ROOT / 'results/equilibrium_phonon_convergence_followup_20261117'
PREFLIGHT = ROOT / 'results/chgnet_float64_preflight_20261117'
SCRIPTS = ['chgnet_large_cell_float64.py', 'chgnet_force_precision.py',
           'equilibrium_phonons.py', 'equilibrium_phonons_asr_refinement.py', 'evaluate_bounded_test.py']


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def verify_native_controls(systems):
    """Compare the actual 240 displaced force arrays plus each baseline."""
    rows = []
    for system in systems:
        folders = [DIAGNOSTIC / (system + '__' + mode) / 'd0p0003125'
                   for mode in ['first_derivative64_deterministic', 'native64_deterministic']]
        progress = []
        for folder in folders:
            completed = core.read(folder / 'completed.json')
            if core.sha(folder / 'progress.json') != completed['progress_sha256'] or core.sha(folder / 'phonons.npz') != completed['arrays_sha256']:
                raise ValueError('Native control artifact changed')
            row = core.read(folder / 'progress.json')
            for key, digest in row['force_files'].items():
                if core.sha(folder / (key + '.npy')) != digest:
                    raise ValueError('Native control force file changed')
            progress.append(row)
        keys = set(progress[0]['force_files'])
        if keys != set(progress[1]['force_files']) or len(keys) != 241 or 'baseline' not in keys:
            raise ValueError('Native control does not cover every force sample')
        maximum = 0.
        for key in sorted(keys):
            a = np.load(folders[0] / (key + '.npy'), allow_pickle=False)
            b = np.load(folders[1] / (key + '.npy'), allow_pickle=False)
            if a.shape != (320, 3) or b.shape != a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError('Native control force shape or values invalid')
            maximum = max(maximum, float(abs(a - b).max()))
        if maximum > 1e-10:
            raise ValueError('Full displacement panel failed existing float64 force-parity tolerance')
        rows.append(dict(system=system, force_arrays_compared=len(keys), maximum_force_difference_eV_per_A=maximum,
                         force_atol_eV_per_A=1e-10,
                         completion_sha256=[core.sha(folder / 'completed.json') for folder in folders]))
    return rows


class HeadroomForces(Calculator):
    implemented_properties = ['forces']

    def __init__(self, calculator, required_MiB):
        super().__init__()
        self.wrapped = calculator
        self.required_MiB = required_MiB

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        while True:
            free, _ = torch.cuda.mem_get_info()
            reusable = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if (free + reusable) / 2**20 >= self.required_MiB:
                break
            gc.collect(); torch.cuda.empty_cache()
            core.dump(OUT / 'resource_status.json', dict(pid=os.getpid(), at_utc=now(),
                      phase='waiting_for_gpu_headroom', required_MiB=self.required_MiB, free_MiB=free / 2**20))
            time.sleep(15)
        self.wrapped.calculate(atoms, properties=['forces'], system_changes=all_changes)
        self.results = {'forces': self.wrapped.results['forces'].copy()}


def register():
    if OUT.exists():
        raise FileExistsError('Already registered; inspect its handle before --resume')
    preflight = core.read(PREFLIGHT / 'completed.json')
    if not preflight['passed'] or len(preflight['results']) != 4:
        raise ValueError('Four-case double-precision parity preflight required')
    for source, digest in preflight['source_hashes'].items():
        if core.sha(Path(__file__).with_name(source)) != digest:
            raise ValueError('Validated force implementation changed')
    # The Sr small-cell diagnostic is complete at registration. La remains an
    # explicitly pending dependency, not an assumed successful result.
    diagnostic = core.read(DIAGNOSTIC / 'summary.json')
    if not any(v['system'] == 'SrMnO3' for v in diagnostic['native_double_controls']):
        raise ValueError('Native-double spectral control for Sr is not present')
    native_control = verify_native_controls(['SrMnO3'])
    parent = core.read(LEGACY / 'protocol.json')
    sources = [p['job'] for p in parent['jobs'] if 'chgnet' in p['job']['name']]
    if len(sources) != 8:
        raise ValueError('Expected all eight primary CHGNet failures')
    cases = [dict(name='sc3_d00015625', supercell=[3, 3, 3], distance_A=.00015625, headroom_MiB=12000),
             dict(name='sc4_d0003125', supercell=[4, 4, 4], distance_A=.0003125, headroom_MiB=24000),
             dict(name='sc4_d00015625', supercell=[4, 4, 4], distance_A=.00015625, headroom_MiB=24000),
             dict(name='sc5_d0003125', supercell=[5, 5, 5], distance_A=.0003125, headroom_MiB=40000),
             dict(name='sc5_d00015625', supercell=[5, 5, 5], distance_A=.00015625, headroom_MiB=40000)]
    pairs = [['sc3_d00015625', 'sc4_d00015625', 'supercell'],
             ['sc4_d00015625', 'sc5_d00015625', 'supercell'],
             ['sc4_d0003125', 'sc5_d0003125', 'supercell'],
             ['sc4_d0003125', 'sc4_d00015625', 'displacement'],
             ['sc5_d0003125', 'sc5_d00015625', 'displacement']]
    protocol = dict(registered_at_utc=now(), jobs=sources, cases=cases, registered_cases=len(sources)*len(cases),
        pairs=pairs, accept_comparisons=[1, 4], final_case='sc5_d00015625',
        thresholds=core.LIMITS, qpoints=core.QPOINTS.tolist(),
        foundation_sha256=preflight['foundation_sha256'],
        preflight_completion_sha256=core.sha(PREFLIGHT / 'completed.json'),
        parent_protocol_sha256=core.sha(LEGACY / 'protocol.json'),
        diagnostic_protocol_sha256=core.sha(DIAGNOSTIC / 'protocol.json'),
        diagnostic_snapshot_at_registration=diagnostic,
        Sr_native_force_control_at_registration=native_control,
        full_native_force_control='Before large-cell inference require both oxides, all 240 displaced arrays plus baseline, to agree with the original float64 force-parity tolerance 1e-10 eV/A; verify force/progress/spectral artifact hashes.',
        official_source_hashes=official_source_hashes(),
        scripts_sha256={n: core.sha(Path(__file__).with_name(n)) for n in SCRIPTS},
        source_geometry_sha256={j['structure_path']: j['structure_sha256'] for j in sources},
        dependencies='Require completed 32-case precision diagnostic and completed 49-case float32 refinement. Confirm their worker handles have exited before large allocations. Numerical failures in those complete studies are retained and do not bar this separately registered precision study.',
        arithmetic='Deterministic float64 force inference with the independently validated first-coordinate-derivative interface. All stored float32 parameter/buffer values promoted exactly; model and geometry unchanged.',
        reconstruction='All atom/Cartesian +/- displacements; undisplaced force subtraction; compact force constants; ASR level 10; fixed 64 q points; no geometry symmetry projection or NAC.',
        acceptance='At the largest 5^3 cell require 0.0003125->0.00015625 A displacement convergence and 4^3->5^3 convergence at 0.00015625 A, using unchanged original max/RMS limits. Report every other comparison too.',
        rationale='Sr small-cell double precision passed the smallest tested displacement pair, while native float32 did not; native-double spectral control agrees. La is included because its validated interface and primary failure exist, without presuming its diagnostic or final convergence outcome.',
        resources='One GPU; serial cases. Large allocations wait for legacy worker completion and per-case free/cache headroom. Do not terminate or restart a live dependency.',
        scope='A changed numerical precision and larger-cell follow-up. It does not overwrite the original 69/80 result, establish matched DFT agreement, or establish finite-temperature phase stability.')
    OUT.mkdir(); core.dump(OUT / 'protocol.json', protocol)
    core.dump(OUT / 'status.json', dict(phase='registered', registered_cases=protocol['registered_cases']))
    print(json.dumps(dict(registered=True, cases=protocol['registered_cases'], protocol_sha256=core.sha(OUT / 'protocol.json'))))


def actual_dependency(folder):
    receipt = core.read(folder / 'launch.json')
    p = Path('/proc') / str(receipt['pid'])
    try:
        command = (p / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        state = (p / 'stat').read_text().split(') ', 1)[1].split()[0]
        live = state != 'Z' and receipt['command'][1] in command
    except FileNotFoundError:
        command, live = '', False
    return dict(pid=receipt['pid'], live=live, actual_command=command)


def dependencies(protocol):
    while True:
        observed = []
        for folder, count, field in [(DIAGNOSTIC, 32, 'cases'), (LEGACY, 49, 'cases')]:
            row = dict(folder=str(folder.relative_to(ROOT)), **actual_dependency(folder))
            finish = folder / 'completed.json'
            row['completed'] = finish.exists()
            if finish.exists():
                completed = core.read(finish)
                if completed[field] != count or completed['protocol_sha256'] != core.sha(folder / 'protocol.json'):
                    raise ValueError('Dependency completion identity/count mismatch')
                row['completion_sha256'] = core.sha(finish)
            elif not row['live']:
                raise RuntimeError('Dependency stopped without completion; inspect its retained outputs')
            observed.append(row)
        if all(v['completed'] and not v['live'] for v in observed):
            complete = core.read(DIAGNOSTIC / 'completed.json')
            if core.sha(DIAGNOSTIC / 'summary.json') != complete['summary_sha256']:
                raise ValueError('Completed diagnostic summary changed')
            controls = verify_native_controls(['SrMnO3', 'LaMnO3'])
            core.dump(OUT / 'dependency_completion.json', dict(at_utc=now(), observed=observed, native_force_controls=controls))
            return
        core.dump(OUT / 'status.json', dict(phase='waiting_for_live_dependencies', pid=os.getpid(),
                  at_utc=now(), dependencies=observed))
        time.sleep(15)


def verify_sources(protocol):
    core.locked_runs(ROOT)
    if core.sha(LEGACY / 'protocol.json') != protocol['parent_protocol_sha256']:
        raise ValueError('Parent protocol changed')
    if core.sha(DIAGNOSTIC / 'protocol.json') != protocol['diagnostic_protocol_sha256']:
        raise ValueError('Diagnostic protocol changed')
    if core.sha(PREFLIGHT / 'completed.json') != protocol['preflight_completion_sha256']:
        raise ValueError('Validated preflight changed')
    if official_source_hashes() != protocol['official_source_hashes']:
        raise ValueError('Installed CHGNet changed')
    for name, digest in protocol['scripts_sha256'].items():
        if core.sha(Path(__file__).with_name(name)) != digest:
            raise ValueError('Registered follow-up source changed')
    for name, digest in protocol['source_geometry_sha256'].items():
        if core.sha(ROOT / name) != digest:
            raise ValueError('Chosen relaxed cell changed')


def resume():
    import fcntl
    if not 1 <= len([v for v in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if v]) <= 2:
        raise ValueError('Explicit one/two GPU limit required')
    protocol = core.read(OUT / 'protocol.json')
    with (OUT / 'study.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_sources(protocol)
        if (OUT / 'completed.json').exists():
            print('Large-cell precision study already complete'); return
        dependencies(protocol)
        verify_sources(protocol)
        torch.set_num_threads(2); torch.set_default_dtype(torch.float32)
        torch.use_deterministic_algorithms(True); core.reconstruct = reconstruct
        results = {}
        for job in protocol['jobs']:
            key = job['system'] + '__' + job['name']; folder = OUT / key; folder.mkdir(exist_ok=True)
            identity = {k: job[k] for k in ['system', 'name', 'chosen_case', 'structure_sha256', 'run']}
            identity.update(precision='float64_deterministic_first_derivative', protocol_sha256=core.sha(OUT / 'protocol.json'))
            atoms = core.load_atoms(ROOT / job['structure_path'])
            original, model = core.restore(job['run'], ROOT, job['formula'])
            if canonical_hash(model, torch.float32) != protocol['foundation_sha256']:
                raise ValueError('Expected exactly retained-initialization CHGNet weights')
            precise = CHGNetFirstDerivativeCalculator(model, torch.float64)
            if canonical_hash(precise.model, torch.float32) != protocol['foundation_sha256']:
                raise ValueError('Precision promotion changed numerical weights')
            cases = {}
            for specification in protocol['cases']:
                case = {k: v for k, v in specification.items() if k != 'headroom_MiB'}
                directory = folder / case['name']; finish = directory / 'completed.json'
                if finish.exists():
                    value = core.read(finish)
                    if value['identity'] != identity or value['case'] != case or core.sha(directory / 'phonons.npz') != value['arrays_sha256']:
                        raise ValueError('Saved precision case changed')
                else:
                    calculator = HeadroomForces(precise, specification['headroom_MiB'])
                    torch.cuda.reset_peak_memory_stats()
                    value = core.run_case(calculator, atoms, case, directory, OUT / 'status.json', identity)
                    print(json.dumps(dict(job=key, case=case['name'], seconds=value['seconds'], peak_bytes=value['cuda_peak_bytes'])), flush=True)
                    del calculator
                cases[case['name']] = value
                gc.collect(); torch.cuda.empty_cache()
            comparisons = []
            for left, right, kind in protocol['pairs']:
                with np.load(folder / left / 'phonons.npz') as a, np.load(folder / right / 'phonons.npz') as b:
                    delta = a['frequencies_THz'] - b['frequencies_THz']
                maximum = float(abs(delta).max()); rms = float(np.sqrt(np.mean(delta**2)))
                comparisons.append(dict(left=left, right=right, kind=kind, max_THz=maximum, RMS_THz=rms,
                    passed=maximum <= protocol['thresholds'][kind + '_max_THz'] and rms <= protocol['thresholds'][kind + '_RMS_THz']))
            ph = core.build(atoms, cases[protocol['final_case']]['case'])
            with np.load(folder / protocol['final_case'] / 'phonons.npz') as data:
                ph.force_constants = data['asr_compact_force_constants']
            nodes, path = core.generic_path(); frequencies = ph.run_qpoints(path).frequencies
            np.savez_compressed(folder / 'final_path.npz', qpoints=path, path_nodes=nodes, frequencies_THz=frequencies)
            result = dict(job=job, cases=cases, comparisons=comparisons,
                final_case=protocol['final_case'], passed=all(comparisons[i]['passed'] for i in protocol['accept_comparisons']),
                original_failures_retained=True, final_path_sha256=core.sha(folder / 'final_path.npz'))
            core.dump(folder / 'completed.json', result)
            results[key] = dict(path=str((folder / 'completed.json').relative_to(ROOT)), sha256=core.sha(folder / 'completed.json'))
            del original, model, precise, atoms, ph; gc.collect(); torch.cuda.empty_cache()
        verify_sources(protocol)
        core.dump(OUT / 'completed.json', dict(cases=protocol['registered_cases'], results=results,
                  protocol_sha256=core.sha(OUT / 'protocol.json'), dependency_completion_sha256=core.sha(OUT / 'dependency_completion.json')))
        core.dump(OUT / 'status.json', dict(phase='complete', pid=os.getpid(), cases=protocol['registered_cases']))


def main():
    parser = argparse.ArgumentParser(); group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register', action='store_true'); group.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.register:
        register()
    else:
        resume()


if __name__ == '__main__':
    main()
