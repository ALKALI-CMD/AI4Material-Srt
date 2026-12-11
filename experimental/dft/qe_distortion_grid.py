"""Run the previously specified independent DFT path grid after convergence.

All four modes and both signs are retained. Only geometrically identical zero
points are shared. Each material waits for its actual convergence worker to exit
and independently rechecks all ten SCFs and both final convergence comparisons.
The original convergence calculations, failures and model outputs are immutable.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import time

import ase
import numpy as np
from ase.io import read as ase_read
import ase.io.espresso as espresso
import qe_distortion_convergence as core
from continue_qe_distortion_convergence import decode

ROOT = core.ROOT
DEPENDENCY = ROOT / 'results/qe_distortion_convergence_continuation_20261117'
OUT = ROOT / 'results/qe_distortion_grid_20261117'
MODES = ['M_z', 'R_z', 'R_xy_M_z', 'Q2_xy']
SOURCES = ['qe_distortion_grid.py', 'qe_distortion_convergence.py',
           'continue_qe_distortion_convergence.py', 'qe_reference_io.py', 'qe_hubbard_audit.py', 'run_qe_smoke.py']


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def geometry_key(record):
    fields = {k: record[k] for k in ['numbers', 'cell_A', 'positions_A']}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def make_jobs(structures, grid):
    """Deduplicate only exact geometries; never assume E(+q)=E(-q)."""
    jobs, known = [], {}
    for mode in MODES:
        amplitudes = grid['Q2_A' if mode == 'Q2_xy' else 'rotation_degrees']
        for amplitude in amplitudes:
            matches = [r for r in structures[mode] if abs(r['amplitude'] - amplitude) < 1e-12]
            if len(matches) != 1:
                raise ValueError(f'Missing or ambiguous registered structure: {mode} {amplitude}')
            record = matches[0]; digest = geometry_key(record)
            alias = dict(mode=mode, amplitude=amplitude)
            if digest in known:
                old = known[digest]
                if amplitude != 0 or any(a['amplitude'] != 0 for a in old['aliases']):
                    raise ValueError('Unexpected duplicate nonzero geometry; inspect rather than reduce the grid')
                old['aliases'].append(alias)
            else:
                key = mode + '__' + f'{amplitude:+.5f}'.replace('+', 'p').replace('-', 'm').replace('.', 'd')
                job = dict(key=key, structure=record, geometry_sha256=digest, aliases=[alias])
                jobs.append(job); known[digest] = job
    return jobs


def physical_lines(text):
    return [line for line in text.splitlines()
            if not re.match(r'\s*(outdir|max_seconds|restart_mode)\s*=', line)]


def live_receipt(receipt):
    proc = Path('/proc') / str(receipt['pid'])
    try:
        args = (proc / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
        state = (proc / 'stat').read_text().split(') ', 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return args == receipt['command'] and state != 'Z'


def verify_registered(protocol):
    if core.sha(DEPENDENCY / 'protocol.json') != protocol['dependency_protocol_sha256']:
        raise ValueError('Convergence protocol changed')
    for name, digest in protocol['scripts_sha256'].items():
        if core.sha(Path(__file__).with_name(name)) != digest:
            raise ValueError('Registered source changed: ' + name)
    for rel, digest in protocol['source_sha256'].items():
        if core.sha(ROOT / rel) != digest:
            raise ValueError('Registered input changed: ' + rel)
    if ase.__version__ != protocol['ase_version'] or np.__version__ != protocol['numpy_version']:
        raise ValueError('Registered numerical environment changed')
    if core.sha(Path(espresso.__file__)) != protocol['ase_espresso_sha256']:
        raise ValueError('Independent ASE parser changed')


def register():
    if OUT.exists():
        raise FileExistsError('Grid already registered; retain and inspect it')
    parent = core.load(DEPENDENCY / 'protocol.json')
    for name, digest in parent['scripts_sha256'].items():
        if core.sha(Path(__file__).with_name(name)) != digest:
            raise ValueError('Convergence code changed')
    for name, file in [('path_protocol', core.PATHS / 'protocol.json'),
                       ('path_structures', core.PATHS / 'structures.json'),
                       ('pseudopotentials', core.PSEUDO / 'prepared_manifest.json')]:
        if core.sha(file) != parent['source_hashes'][name]:
            raise ValueError('Parent input changed: ' + name)
    if core.sha(core.QE / 'bin/pw.x') != parent['qe_binary_sha256']:
        raise ValueError('QE binary changed')
    structures = core.load(core.PATHS / 'structures.json')
    pseudo = core.load(core.PSEUDO / 'prepared_manifest.json')
    source_files = [core.PATHS / 'protocol.json', core.PATHS / 'structures.json',
                    core.PSEUDO / 'prepared_manifest.json', core.QE / 'bin/pw.x']
    jobs_by_system, pending = {}, []
    for system, profile in parent['profiles'].items():
        metadata_file = core.PSEUDO / f"SSSP_1.3.0_{profile['functional']}_efficiency.json"
        metadata = core.load(metadata_file); source_files.append(metadata_file)
        highest = [j for j in parent['jobs'][system] if j['level']['name'] == 'cut2_k4']
        if len(highest) != 2:
            raise ValueError('Expected the two highest-setting reference sentinels')
        level = highest[0]['level']
        if any(j['level'] != level for j in highest):
            raise ValueError('Sentinel settings disagree')
        reusable = {geometry_key(j['structure']): j for j in highest}
        jobs = make_jobs(structures[system], parent['prospective_path_grid'])
        for job in jobs:
            directory = OUT / system / job['key']
            text, atoms, data = core.make_input(job['structure'], profile, level, directory, metadata)
            text, changed = re.subn(r'(max_seconds\s*=\s*)14400\b', r'\g<1>86400', text)
            if changed != 1:
                raise ValueError('Unexpected wall-time input')
            data['control']['max_seconds'] = 86400
            recovered = ase_read(io.StringIO(text), format='espresso-in')
            np.testing.assert_array_equal(recovered.numbers, atoms.numbers)
            np.testing.assert_allclose(recovered.positions, atoms.positions, rtol=0, atol=1e-9)
            np.testing.assert_allclose(recovered.cell.array, atoms.cell.array, rtol=0, atol=1e-9)
            for element in set(atoms.get_chemical_symbols()):
                item = pseudo['selected'][profile['functional']][element]
                if core.sha(ROOT / item['path']) != item['sha256']:
                    raise ValueError('Pseudopotential changed')
                source_files.append(ROOT / item['path'])
            job.update(level=level, input_data=data,
                       input_sha256=hashlib.sha256(text.encode()).hexdigest(),
                       initial_magnetic_moments_muB=atoms.get_initial_magnetic_moments().tolist())
            source = reusable.get(job['geometry_sha256'])
            if source is not None:
                original = DEPENDENCY / system / source['key'] / 'input.in'
                if core.sha(original) != source['input_sha256']:
                    raise ValueError('Reusable reference input changed')
                if physical_lines(original.read_text()) != physical_lines(text):
                    raise ValueError('Reusable geometry has different physical calculation settings')
                job['reuse_convergence_key'] = source['key']
            pending.append((directory, text))
        if len(jobs) != 17 or sum(len(j['aliases']) for j in jobs) != 20:
            raise ValueError('Expected all 20 mode points, represented by 17 unique structures')
        jobs_by_system[system] = jobs
    protocol = dict(registered_at_utc=now(), profiles=parent['profiles'], jobs=jobs_by_system,
        grid=parent['prospective_path_grid'], dependency_protocol_sha256=core.sha(DEPENDENCY / 'protocol.json'),
        convergence_thresholds=parent['thresholds'],
        start_gate='Per material: actual parent worker exited, ten SCFs independently decoded with requested magnetic pattern, final cutoff and final kmesh E/F/S and relative-energy checks pass. No automatic fallback or threshold changes.',
        reference_setting='Highest registered setting cut2_k4. Exact cubic and coupled6 references are reused only after independent E/F/S and magnetic replay.',
        scope='Three materials, all four previously registered modes, five amplitudes each. Exact zero geometries share one DFT calculation; positive and negative amplitudes stay separate. This fixed-cell path grid is not a relaxed phonon reference or a phase-transition calculation.',
        cpu_only=True, mpi_ranks_per_case=1, openmp_threads_per_worker=8, maximum_seconds=86400,
        no_training_or_model_selection=True, ase_version=ase.__version__, numpy_version=np.__version__,
        ase_espresso_sha256=core.sha(Path(espresso.__file__)),
        scripts_sha256={n: core.sha(Path(__file__).with_name(n)) for n in SOURCES},
        source_sha256={str(p.relative_to(ROOT)): core.sha(p) for p in set(source_files)})
    OUT.mkdir()
    for directory, text in pending:
        directory.mkdir(parents=True); (directory / 'scratch').mkdir()
        (directory / 'input.in').write_text(text)
    core.dump(OUT / 'protocol.json', protocol)
    print(json.dumps(dict(registered=True, unique_structures=51, mode_points=60, reusable_sentinels=6, new_SCFs=45)))


def independent_convergence_checks(results, protocol):
    """Check the full E/F/S gate, including both sentinels' energy difference."""
    thresholds = protocol['thresholds']; comparisons = {}
    for left, right in protocol['pair_checks']:
        changes, relative = {}, {}
        for sentinel, _, _ in core.SENTINELS:
            a = results[left + '__' + sentinel]; b = results[right + '__' + sentinel]
            if not all(x['magnetic_audit']['passed'] for x in [a, b]):
                raise ValueError('Final magnetic pattern failed')
            a, b = a['prediction'], b['prediction']; n = len(a['forces_eV_per_A'])
            changes[sentinel] = dict(absolute_energy_eV_per_atom=abs(a['energy_total_eV'] - b['energy_total_eV']) / n,
                force_max_component_eV_per_A=float(np.max(np.abs(np.asarray(a['forces_eV_per_A']) - b['forces_eV_per_A']))),
                stress_max_component_GPa=float(np.max(np.abs(np.asarray(a['stress_tension_positive_GPa']) - b['stress_tension_positive_GPa']))))
        for level in [left, right]:
            relative[level] = (results[level + '__coupled6']['prediction']['energy_total_eV'] - results[level + '__cubic']['prediction']['energy_total_eV']) / n
        delta = abs(relative[left] - relative[right])
        comparisons[left + '__' + right] = dict(sentinels=changes, relative_energy_change_eV_per_atom=delta,
            passed=all(v <= thresholds[k] for row in changes.values() for k, v in row.items()) and delta <= thresholds['relative_energy_eV_per_atom'])
    final = ['cut1_k2__cut2_k2', 'cut2_k3__cut2_k4']
    if not all(comparisons[k]['passed'] for k in final):
        raise ValueError('Highest reference settings failed the registered convergence gate: ' + json.dumps(comparisons))
    return comparisons


def audit_dependency(system, protocol):
    parent = core.load(DEPENDENCY / 'protocol.json'); end = DEPENDENCY / system / 'completed.json'
    if not end.exists():
        raise ValueError('Parent exited without a complete convergence panel; retain for diagnosis')
    summary = core.load(end)
    if summary['protocol_sha256'] != core.sha(DEPENDENCY / 'protocol.json'):
        raise ValueError('Parent completion has a different protocol')
    results, receipts = {}, {}
    for job in parent['jobs'][system]:
        base = DEPENDENCY / system / job['key']; receipt = core.load(base / 'completed.json')
        if not receipt['passed'] or not receipt['magnetic_audit']['passed']:
            raise ValueError('Failed parent SCF')
        if core.sha(base / 'input.in') != job['input_sha256'] or core.sha(ROOT / receipt['output_path']) != receipt['output_sha256']:
            raise ValueError('Parent input/output changed')
        if core.sha(base / 'completed.json') != summary['results_sha256'][job['key']]:
            raise ValueError('Parent convergence receipt changed')
        results[job['key']] = decode(ROOT / receipt['output_path'], job, system)
        receipts[job['key']] = core.sha(base / 'completed.json')
    checks = independent_convergence_checks(results, parent)
    return dict(checked_at_utc=now(), dependency_summary_sha256=core.sha(end),
                dependency_receipts_sha256=receipts, checks=checks, passed=True)


def worker(system):
    import fcntl
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); protocol = core.load(OUT / 'protocol.json')
    destination = OUT / system
    with (destination / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            verify_registered(protocol)
            parent = core.load(DEPENDENCY / 'launch.json')[system]
            while live_receipt(parent):
                core.dump(destination / 'status.json', dict(phase='waiting_for_live_convergence_worker', pid=os.getpid(), at_utc=now(), dependency_pid=parent['pid']))
                time.sleep(30)
            verify_registered(protocol)
            proof = audit_dependency(system, protocol)
            core.dump(destination / 'convergence_gate.json', proof)
            env = dict(os.environ, OMP_NUM_THREADS='8', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            env['PATH'] = str(core.QE / 'bin') + os.pathsep + env['PATH']
            results = {}
            for job in protocol['jobs'][system]:
                verify_registered(protocol)
                base = destination / job['key']; completion = base / 'completed.json'
                if core.sha(base / 'input.in') != job['input_sha256']:
                    raise ValueError('Grid input changed')
                if completion.exists():
                    row = core.load(completion)
                    if not row['passed'] or core.sha(ROOT / row['output_path']) != row['output_sha256']:
                        raise ValueError('Existing grid result failed or changed')
                    results[job['key']] = row; continue
                if (base / 'pw.out').exists():
                    raise FileExistsError('Partial grid SCF preserved; inspect the actual process before recovery')
                if 'reuse_convergence_key' in job:
                    source = DEPENDENCY / system / job['reuse_convergence_key']; old = core.load(source / 'completed.json')
                    if core.sha(source / 'completed.json') != proof['dependency_receipts_sha256'][job['reuse_convergence_key']]:
                        raise ValueError('Reusable result changed after gate')
                    row = dict(decode(ROOT / old['output_path'], job, system), reused=True, exit_code=old['exit_code'],
                        seconds=0., output_path=old['output_path'], output_sha256=old['output_sha256'],
                        source_completion_sha256=core.sha(source / 'completed.json'))
                else:
                    core.dump(destination / 'status.json', dict(phase='SCF', pid=os.getpid(), at_utc=now(), case=job['key'], completed=len(results)))
                    start = time.time(); command = [str(core.QE / 'bin/pw.x'), '-in', str(base / 'input.in')]
                    with (base / 'pw.out').open('xb') as log:
                        child = subprocess.Popen(command, cwd=base, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                        core.dump(base / 'process.json', dict(pid=child.pid, worker_pid=os.getpid(), started_at_utc=now(), command=command))
                        code = child.wait()
                    row = dict(exit_code=code, seconds=time.time() - start, reused=False,
                        output_path=str((base / 'pw.out').relative_to(ROOT)), output_sha256=core.sha(base / 'pw.out'))
                    try:
                        if code != 0: raise RuntimeError(f'QE returned {code}')
                        row.update(decode(base / 'pw.out', job, system))
                    except Exception as exc:
                        row.update(passed=False, error=repr(exc), input_sha256=job['input_sha256'])
                        core.dump(completion, row); raise
                row.update(passed=bool(row['magnetic_audit']['passed']), input_sha256=job['input_sha256'],
                           geometry_sha256=job['geometry_sha256'], aliases=job['aliases'], protocol_sha256=core.sha(OUT / 'protocol.json'))
                core.dump(completion, row)
                if not row['passed']: raise ValueError('Grid SCF reached an unrequested magnetic pattern')
                results[job['key']] = row
                print(json.dumps(dict(system=system, case=job['key'], passed=True, reused=row['reused'], seconds=row['seconds'])), flush=True)
            core.dump(destination / 'completed.json', dict(at_utc=now(), system=system, unique_structures=len(results), mode_points=20,
                protocol_sha256=core.sha(OUT / 'protocol.json'), convergence_gate_sha256=core.sha(destination / 'convergence_gate.json'),
                results_sha256={key: core.sha(destination / key / 'completed.json') for key in results},
                scope='Fixed-cell distortion reference grid. Phonon, finite-size and phase-transition references remain separate.'))
            core.dump(destination / 'status.json', dict(phase='complete', pid=os.getpid(), at_utc=now()))
        except Exception as exc:
            core.dump(destination / 'status.json', dict(phase='needs_diagnosis', pid=os.getpid(), at_utc=now(), error=repr(exc)))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument('--register', action='store_true'); options.add_argument('--system', choices=list(core.PROFILES))
    args = parser.parse_args()
    if args.register: register()
    else: worker(args.system)
