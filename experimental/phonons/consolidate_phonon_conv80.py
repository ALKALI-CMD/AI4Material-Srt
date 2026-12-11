"""Consolidate the registered convergence ladder for all 80 model/material jobs.

Recompute spectral comparisons; preserve all earlier failures and provenance.
No new fitting, force inference, DFT agreement or global stability claim.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import collections
import datetime
import hashlib
import json
import os
import subprocess
import sys
import zipfile
import numpy as np

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
BASES = [ROOT / ('results/' + name) for name in [
    'equilibrium_phonons_asr_refinement_20261116',
    'equilibrium_phonon_convergence_followup_20261117',
    'chgnet_large_cell_float64_20261117',
    'lamno3_chgnet_double_refinement_20261118']]
OUT = ROOT / 'results/phonon_convergence80_audit_20261118'
read = lambda p: json.loads(p.read_text())
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def register():
    sources = {}
    for base in BASES:
        for name in ['protocol.json', 'completed.json']:
            path = base / name
            sources[str(path.relative_to(ROOT))] = sha(path)
        assert read(base / 'completed.json')['protocol_sha256'] == sha(base / 'protocol.json')
    audit = ROOT / 'results/lamno3_chgnet_full_refinement_audit_20261118/completed.json'
    assert read(audit)['passed_jobs'] == 4 and read(audit)['force_arrays_verified'] == 1928
    sources[str(audit.relative_to(ROOT))] = sha(audit)
    prior_audit = ROOT / 'results/chgnet_large_precision_final_audit_20261118/audit.json'
    assert read(prior_audit)['force_arrays_verified'] == 9640
    sources[str(prior_audit.relative_to(ROOT))] = sha(prior_audit)
    OUT.mkdir(exist_ok=False)
    (OUT / 'jobs').mkdir()
    p = dict(at_utc=now(), source_sha256=sha(Path(__file__)), dependency_sha256=sources,
        expected_jobs=80, unchanged_thresholds=read(BASES[0] / 'protocol.json')['convergence'],
        scope='All 80 registered model/material jobs, using the first successful registered level of the preserved convergence ladder. Verify job/structure identities, spectral artifact hashes, q grids, and recompute every comparison at the chosen level. Retain the complete preceding pass/fail chain. This is a spectral-reduction and provenance audit, not a fresh force replay for all 80 jobs, independent DFT agreement, complete-Brillouin-zone stability or thermal phase evidence.')
    dump(OUT / 'protocol.json', p)
    print(json.dumps(dict(registered=True, jobs=80, protocol_sha256=sha(OUT / 'protocol.json'))))


def verify(p):
    assert sha(Path(__file__)) == p['source_sha256']
    for name, digest in p['dependency_sha256'].items():
        assert sha(ROOT / name) == digest


def run():
    p = read(OUT / 'protocol.json')
    verify(p)
    protocols = [read(base / 'protocol.json') for base in BASES]
    ends = [read(base / 'completed.json') for base in BASES]
    expected = {j['system'] + '__' + j['name']: j for j in protocols[0]['jobs']}
    assert set(expected) == set(ends[0]['results']) and len(expected) == 80
    for protocol in protocols[1:]:
        assert protocol['thresholds'] == p['unchanged_thresholds']
    for end in ends[1:]:
        assert set(end['results']).issubset(expected)
    rows, files = [], [OUT / 'protocol.json', OUT / 'launch.json', Path(__file__)]
    files += [ROOT / name for name in p['dependency_sha256']]
    for number, (name, identity) in enumerate(expected.items()):
        dump(OUT / 'status.json', dict(phase='audit', pid=os.getpid(), at_utc=now(), done=number, total=80, job=name))
        chain, selected = [], None
        for level, (base, end) in enumerate(zip(BASES, ends)):
            if name not in end['results']:
                continue
            ref = end['results'][name]
            path = ROOT / ref['path']
            assert path.parent == base / name and sha(path) == ref['sha256']
            done = read(path)
            assert done['job'] == identity
            passed = done['final_numerical_checks_passed'] if level == 0 else done['passed']
            chain.append(dict(level=level, source=str(path.relative_to(ROOT)), sha256=sha(path), passed=passed))
            files.append(path)
            if selected is None and passed:
                selected = (level, base, done)
        assert selected is not None, 'Unresolved job: ' + name
        level, base, done = selected
        assert sha(ROOT / identity['structure_path']) == identity['structure_sha256']
        files.append(ROOT / identity['structure_path'])
        folder = base / name
        cases = done['results'] if level == 0 else done['cases']
        comparisons = done['comparisons']
        if level == 0:
            comparisons = [dict(left=key.split('__')[0], right=key.split('__')[1], **value) for key, value in comparisons.items()]
            acceptance = [i for i, c in enumerate(comparisons) if (c['left'], c['right']) in [('size1_d005', 'size2_d005'), ('size2_d005', 'size2_d0025')]]
            final_case = 'size2_d0025'
        elif level == 1:
            spec = next(j for j in protocols[1]['jobs'] if j['job'] == identity)
            acceptance, final_case = spec['accept_comparisons'], spec['final_case']
            assert done['parent_failure_retained']
        elif level == 2:
            acceptance, final_case = protocols[2]['accept_comparisons'], protocols[2]['final_case']
            assert done['original_failures_retained']
        else:
            acceptance, final_case = [1, 2], 'sc5_d000078125'
            assert done['original_failure_retained']
        assert len(acceptance) == 2
        arrays, artifact_proof = {}, {}
        required = {c[key] for c in comparisons for key in ['left', 'right']} | {final_case}
        for key in sorted(required):
            if key.startswith('parent_'):
                raw_key, case_folder = key.removeprefix('parent_'), BASES[2] / name / key.removeprefix('parent_')
                record = read(BASES[2] / name / 'completed.json')['cases'][raw_key]
            else:
                case_folder, record = folder / key, cases[key]
            assert read(case_folder / 'completed.json') == record
            assert sha(case_folder / 'phonons.npz') == record['arrays_sha256']
            assert sha(case_folder / 'progress.json') == record['progress_sha256']
            with np.load(case_folder / 'phonons.npz', allow_pickle=False) as z:
                frequencies, qpoints = z['frequencies_THz'].copy(), z['qpoints'].copy()
                assert np.isfinite(frequencies).all() and frequencies.shape == (64, record['unitcell_atoms'] * 3)
                np.testing.assert_array_equal(qpoints, protocols[0]['qpoints'])
                np.testing.assert_allclose(frequencies.min(), record['minimum_frequency_THz'], rtol=0, atol=1e-12)
                arrays[key] = (frequencies, qpoints)
                if key == final_case:
                    final_frequency = frequencies
                    final_record = record
                    if level == 0:
                        path_q, path_f = z['path_qpoints'].copy(), z['path_frequencies_THz'].copy()
            assert record['corrected_ASR_residual_eV_per_A2'] <= 1e-8
            artifact_proof[key] = dict(path=str((case_folder / 'phonons.npz').relative_to(ROOT)), sha256=record['arrays_sha256'])
            files += [case_folder / 'completed.json', case_folder / 'progress.json']
        checks = []
        for c in comparisons:
            a, b = arrays[c['left']][0], arrays[c['right']][0]
            delta = a - b
            maximum, rms = float(np.abs(delta).max()), float(np.sqrt(np.mean(delta * delta)))
            np.testing.assert_allclose([maximum, rms], [c['max_THz'], c['RMS_THz']], rtol=0, atol=1e-12)
            kind = c['kind']
            passed = maximum <= p['unchanged_thresholds'][kind + '_max_THz'] and rms <= p['unchanged_thresholds'][kind + '_RMS_THz']
            assert passed == c['passed']
            checks.append(dict(c, independently_reduced=True))
        assert all(checks[i]['passed'] for i in acceptance)
        if level > 0:
            assert sha(folder / 'final_path.npz') == done['final_path_sha256']
            with np.load(folder / 'final_path.npz', allow_pickle=False) as z:
                path_q, path_f = z['qpoints'].copy(), z['frequencies_THz'].copy()
        assert path_q.shape == (101, 3) and path_f.shape == (101, final_record['unitcell_atoms'] * 3)
        assert np.isfinite(path_f).all()
        # Keep compact spectra locally; full FC/force caches remain at hashed paths.
        np.savez_compressed(OUT / 'jobs' / (name + '.npz'), qpoints=arrays[final_case][1], frequencies_THz=final_frequency,
                            path_qpoints=path_q, path_frequencies_THz=path_f)
        row = dict(job=name, identity=identity, selected_level=level, selected_source=str((folder / 'completed.json').relative_to(ROOT)),
            chain=chain, passed=True, acceptance_comparison_indices=acceptance, comparisons=checks,
            final_case=final_case, final_supercell=final_record['case']['supercell'], distance_A=final_record['case']['distance_A'],
            final_minimum_frequency_THz=final_record['minimum_frequency_THz'],
            modes_below_minus_0p1_THz=final_record['modes_below_minus_0p1_THz'],
            spectral_artifacts_verified=artifact_proof,
            compact_spectra_sha256=sha(OUT / 'jobs' / (name + '.npz')))
        dump(OUT / 'jobs' / (name + '.json'), row)
        files += [OUT / 'jobs' / (name + suffix) for suffix in ['.json', '.npz']]
        rows.append(row)
    verify(p)
    result = dict(at_utc=now(), jobs=80, passed=80, selected_level_counts=dict(collections.Counter(str(row['selected_level']) for row in rows)),
        by_system={system:dict(jobs=sum(row['identity']['system'] == system for row in rows),
                    jobs_with_modes_below_minus_0p1_THz=sum(row['identity']['system'] == system and row['modes_below_minus_0p1_THz'] > 0 for row in rows))
                   for system in sorted({row['identity']['system'] for row in rows})},
        rows=rows, protocol_sha256=sha(OUT / 'protocol.json'), scope=p['scope'])
    dump(OUT / 'completed.json', result)
    files.append(OUT / 'completed.json')
    with zipfile.ZipFile(OUT / 'audit_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for path in dict.fromkeys(files):
            relative = str(path.relative_to(ROOT))
            z.write(path, relative)
            manifest[relative] = sha(path)
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    dump(OUT / 'archive_receipt.json', dict(sha256=sha(OUT / 'audit_evidence.zip'), files=len(manifest)))
    dump(OUT / 'status.json', dict(phase='complete', pid=os.getpid(), at_utc=now(), jobs=80))


def launch():
    verify(read(OUT / 'protocol.json'))
    assert not (OUT / 'launch.json').exists()
    command = [sys.executable, str(Path(__file__).resolve()), '--run']
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with (OUT / 'worker.log').open('xb') as stream:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    receipt = dict(pid=child.pid, command=command, at_utc=now())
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
            raise
