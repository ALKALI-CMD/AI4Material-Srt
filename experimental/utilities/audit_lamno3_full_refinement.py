"""Rebuild all eight refined La CHGNet phonon cases from saved force arrays.

This is a CPU numerical replay with the same registered Phonopy implementation,
not an independent electronic-structure calculation or a new trained model.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile

import numpy as np
import refine_lamno3_chgnet_double as experiment

core = experiment.core
ROOT, BASE, PARENT = experiment.ROOT, experiment.OUT, experiment.PARENT
OUT = ROOT / 'results/lamno3_chgnet_full_refinement_audit_20261118'
sha, read, dump = core.sha, core.read, core.dump
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()


def actual_worker():
    launch = read(BASE / 'launch.json')
    proc = Path('/proc') / str(launch['pid'])
    if not proc.exists():
        return dict(live=False, pid=launch['pid'])
    args = proc.joinpath('cmdline').read_bytes().decode().strip('\0').split('\0')
    state = proc.joinpath('stat').read_text().split(') ', 1)[1].split()[0]
    return dict(live=args == launch['command'] and state != 'Z', pid=launch['pid'], state=state, command=args)


def register():
    p = read(BASE / 'protocol.json')
    experiment.verify(p)
    assert p['registered_cases'] == 8 and len(p['jobs']) == 4
    OUT.mkdir(exist_ok=False)
    protocol = dict(at_utc=now(), cases=8, jobs=4,
        source_sha256=sha(Path(__file__)), experiment_protocol_sha256=sha(BASE / 'protocol.json'),
        experiment_launch_sha256=sha(BASE / 'launch.json'),
        numerical_replay_tolerances=dict(force_constants_atol_eV_per_A2=1e-10,
             signed_squared_frequencies_atol_THz2=1e-8, minimum_mode_subspace_overlap_atol=1e-6,
             minimum_mode_cluster_width_THz=1e-6),
        unchanged_scientific_thresholds=p['thresholds'],
        resources=dict(CPU_threads=1, GPU_required=False),
        scope='Verify all 1928 cached force arrays and rebuild eight compact force-constant tensors, ASR10 corrections, 64-q spectra, minimum-mode subspaces and final 101-q paths with the registered Phonopy library. Recompute unchanged displacement/size gates. Same-library numerical replay, not independent DFT, dynamical stability, or training gain. Preserve parent failures.')
    dump(OUT / 'protocol.json', protocol)
    print(json.dumps(dict(registered=True, protocol_sha256=sha(OUT / 'protocol.json'))))


def verify(protocol):
    assert sha(Path(__file__)) == protocol['source_sha256']
    assert sha(BASE / 'protocol.json') == protocol['experiment_protocol_sha256']
    assert sha(BASE / 'launch.json') == protocol['experiment_launch_sha256']
    experiment.verify(read(BASE / 'protocol.json'))


def status(phase, **kwargs):
    dump(OUT / 'status.json', dict(phase=phase, pid=os.getpid(), at_utc=now(), **kwargs))


def wait_for(path):
    while not path.exists():
        actual = actual_worker()
        if not actual['live']:
            raise RuntimeError('Missing completion after worker termination: ' + str(path))
        status('waiting_for_source', path=str(path.relative_to(ROOT)), actual=actual)
        time.sleep(30)


def square_signed(frequency):
    return frequency * np.abs(frequency)


def replay_case(job, key, record, tolerances):
    folder = BASE / (job['system'] + '__' + job['name']) / key
    assert read(folder / 'completed.json') == record
    assert sha(folder / 'progress.json') == record['progress_sha256']
    assert sha(folder / 'phonons.npz') == record['arrays_sha256']
    progress = read(folder / 'progress.json')
    assert len(progress['force_files']) == 241
    force = {}
    for name, digest in progress['force_files'].items():
        path = folder / (name + '.npy')
        assert sha(path) == digest
        array = np.load(path, allow_pickle=False)
        assert array.shape == (record['supercell_atoms'], 3) and np.isfinite(array).all()
        force[name] = array
    assert sha(ROOT / job['structure_path']) == job['structure_sha256']
    atoms = core.load_atoms(ROOT / job['structure_path'])
    ph = core.build(atoms, record['case'])
    displacement = ph.dataset['first_atoms']
    assert len(displacement) == 240
    forces = np.array([force[f'displaced_{i:04d}'] for i in range(240)])
    ph.forces = forces - force['baseline'][None, :, :]
    ph.produce_force_constants(calculate_full_force_constants=False, fc_calculator='traditional', show_drift=False)
    raw = ph.force_constants.copy()
    ph.symmetrize_force_constants(level=10, show_drift=False, use_symfc_projector=False)
    corrected = ph.force_constants.copy()
    residual = float(np.abs(corrected.sum(axis=1)).max())
    assert residual <= 1e-8
    with np.load(folder / 'phonons.npz', allow_pickle=False) as z:
        saved = {k: z[k].copy() for k in z.files}
    np.testing.assert_array_equal(saved['displacements_atom_index'], [d['number'] for d in displacement])
    np.testing.assert_array_equal(saved['displacements_A'], [d['displacement'] for d in displacement])
    np.testing.assert_array_equal(saved['undisplaced_forces'], force['baseline'])
    errors = {}
    for name, value in [('raw_compact_force_constants', raw), ('asr_compact_force_constants', corrected)]:
        np.testing.assert_allclose(value, saved[name], rtol=0, atol=tolerances['force_constants_atol_eV_per_A2'])
        errors[name] = float(np.abs(value - saved[name]).max())
    frequencies = ph.run_qpoints(saved['qpoints'], with_eigenvectors=False).frequencies.copy()
    error = float(np.abs(square_signed(frequencies) - square_signed(saved['frequencies_THz'])).max())
    assert error <= tolerances['signed_squared_frequencies_atol_THz2']
    iq, mode = np.unravel_index(saved['frequencies_THz'].argmin(), saved['frequencies_THz'].shape)
    detail = ph.run_qpoints([saved['qpoints'][iq]], with_eigenvectors=True)
    cluster = np.abs(detail.frequencies[0] - saved['frequencies_THz'][iq, mode]) <= tolerances['minimum_mode_cluster_width_THz']
    v = saved['minimum_mode_eigenvector']
    np.testing.assert_allclose(np.vdot(v, v).real, 1., rtol=0, atol=1e-10)
    overlap = float(np.sum(np.abs(detail.eigenvectors[0][:, cluster].conj().T @ v) ** 2))
    assert abs(overlap - 1.) <= tolerances['minimum_mode_subspace_overlap_atol']
    receipt = dict(case=key, force_arrays_verified=241, force_constant_max_errors=errors,
                   signed_squared_frequency_max_error_THz2=error, ASR_residual_eV_per_A2=residual,
                   minimum_mode_subspace_overlap=overlap, minimum_mode_cluster_size=int(cluster.sum()),
                   minimum_frequency_THz=record['minimum_frequency_THz'],
                   source_completion_sha256=sha(folder / 'completed.json'))
    return receipt, saved, ph


def run():
    protocol = read(OUT / 'protocol.json')
    verify(protocol)
    exp = read(BASE / 'protocol.json')
    jobs, files = [], [OUT / 'protocol.json', OUT / 'launch.json', BASE / 'protocol.json',
                      BASE / 'launch.json', PARENT / 'protocol.json', Path(__file__)]
    for job in exp['jobs']:
        name = job['system'] + '__' + job['name']
        folder = BASE / name
        wait_for(folder / 'completed.json')
        done = read(folder / 'completed.json')
        old = read(PARENT / name / 'completed.json')
        assert done['job'] == job and done['original_failure_retained'] and not old['passed']
        if job['run']['variant'] == 'chgnet_efsm':
            assert job['run']['best_epoch'] == 0 and job['run']['retained_initialization']
        spectra, qpoints, baselines, receipts = {}, {}, {}, []
        for key, record in done['cases'].items():
            status('reconstructing', job=name, case=key)
            receipt, saved, ph = replay_case(job, key, record, protocol['numerical_replay_tolerances'])
            receipts.append(receipt)
            spectra[key] = saved['frequencies_THz']
            qpoints[key] = saved['qpoints']
            baselines[key] = saved['undisplaced_forces']
            files += [folder / key / n for n in ['completed.json', 'progress.json', 'phonons.npz']]
            if key.startswith('sc5'):
                assert sha(folder / 'final_path.npz') == done['final_path_sha256']
                with np.load(folder / 'final_path.npz', allow_pickle=False) as z:
                    actual = ph.run_qpoints(z['qpoints']).frequencies
                    assert len(actual) == 101
                    path_error = float(np.abs(square_signed(actual) - square_signed(z['frequencies_THz'])).max())
                    assert path_error <= protocol['numerical_replay_tolerances']['signed_squared_frequencies_atol_THz2']
                receipt['final_path_signed_squared_frequency_max_error_THz2'] = path_error
        for size in [4, 5]:
            key = f'sc{size}_d00015625'
            path = PARENT / name / key / 'phonons.npz'
            assert sha(path) == old['cases'][key]['arrays_sha256']
            with np.load(path, allow_pickle=False) as z:
                spectra['parent_' + key] = z['frequencies_THz'].copy()
                qpoints['parent_' + key] = z['qpoints'].copy()
                np.testing.assert_allclose(z['undisplaced_forces'], baselines[f'sc{size}_d000078125'], rtol=0, atol=1e-10)
            files.append(path)
        checks = []
        for check in done['comparisons']:
            left, right = check['left'], check['right']
            np.testing.assert_array_equal(qpoints[left], qpoints[right])
            delta = spectra[left] - spectra[right]
            maximum, rms = float(np.abs(delta).max()), float(np.sqrt(np.mean(delta * delta)))
            np.testing.assert_allclose([maximum, rms], [check['max_THz'], check['RMS_THz']], rtol=0, atol=1e-12)
            kind = check['kind']
            passed = maximum <= exp['thresholds'][kind + '_max_THz'] and rms <= exp['thresholds'][kind + '_RMS_THz']
            assert passed == check['passed']
            checks.append(dict(check, independently_reduced=True))
        assert done['passed'] == all(checks[i]['passed'] for i in [1, 2])
        row = dict(job=name, passed=done['passed'], force_arrays_verified=482, cases=receipts,
                   comparisons=checks, parent_passed=False, source_completion_sha256=sha(folder / 'completed.json'))
        dump(OUT / (name + '.json'), row)
        jobs.append(row)
        files += [OUT / (name + '.json'), folder / 'completed.json', folder / 'final_path.npz', PARENT / name / 'completed.json']
    wait_for(BASE / 'completed.json')
    end = read(BASE / 'completed.json')
    assert end['cases'] == 8 and len(end['results']) == 4
    for row in jobs:
        assert end['results'][row['job']]['sha256'] == row['source_completion_sha256']
    verify(protocol)
    result = dict(at_utc=now(), jobs=jobs, jobs_audited=4, cases_reconstructed=8, force_arrays_verified=1928,
                  passed_jobs=sum(j['passed'] for j in jobs), completion_sha256=sha(BASE / 'completed.json'),
                  protocol_sha256=sha(OUT / 'protocol.json'), scope=protocol['scope'])
    dump(OUT / 'completed.json', result)
    files += [OUT / 'completed.json', BASE / 'completed.json']
    with zipfile.ZipFile(OUT / 'audit_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for path in dict.fromkeys(files):
            relative = str(path.relative_to(ROOT))
            z.write(path, relative)
            manifest[relative] = sha(path)
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    dump(OUT / 'archive_receipt.json', dict(sha256=sha(OUT / 'audit_evidence.zip'), files=len(manifest)))
    status('complete', cases=8, passed_jobs=result['passed_jobs'])


def launch():
    verify(read(OUT / 'protocol.json'))
    assert not (OUT / 'launch.json').exists()
    command = [sys.executable, str(Path(__file__).resolve()), '--run']
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    with (OUT / 'worker.log').open('xb') as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    receipt = dict(pid=process.pid, command=command, at_utc=now())
    dump(OUT / 'launch.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for name in ['register', 'launch', 'run']:
        group.add_argument('--' + name, action='store_true')
    args = parser.parse_args()
    if args.register:
        register()
    elif args.launch:
        launch()
    else:
        try:
            run()
        except Exception as error:
            dump(OUT / 'failure.json', dict(at_utc=now(), error=repr(error)))
            status('needs_diagnosis', error=repr(error))
            raise
