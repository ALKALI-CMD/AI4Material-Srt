"""Read-only evidence audit; outputs a new, timestamped review directory."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import re
import zipfile
import numpy as np

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
NUMBER = r'[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def proc(pid):
    path = Path('/proc') / str(pid)
    try:
        state = (path / 'stat').read_text().split(') ', 1)[1].split()[0]
        args = [x.decode() for x in (path / 'cmdline').read_bytes().split(b'\0') if x]
        return dict(pid=pid, live=state != 'Z' and bool(args), state=state, command=args)
    except FileNotFoundError:
        return dict(pid=pid, live=False)


def iterations(text):
    starts = list(re.finditer(r'iteration #\s*(\d+)', text))
    rows = []
    for i, start in enumerate(starts):
        block = text[start.end():starts[i+1].start() if i+1 < len(starts) else len(text)]
        row = dict(iteration=int(start[1]))
        patterns = dict(residual_Ry=r'estimated scf accuracy\s*<\s*('+NUMBER+')',
                        energy_Ry=r'total energy\s*=\s*('+NUMBER+')',
                        total_moment_muB=r'^\s*total magnetization\s*=\s*('+NUMBER+')')
        for key, pattern in patterns.items():
            match = re.findall(pattern, block, re.M)
            if match:
                row[key] = float(match[-1].replace('D', 'E').replace('d', 'e'))
        moments = re.findall(r'Atomic magnetic moment for atom\s+(\d+)\s*=\s*('+NUMBER+')', block)
        row['hubbard_moments_muB'] = {site: float(value) for site, value in moments}
        rows.append(row)
    if not rows or [v['iteration'] for v in rows] != list(range(1, len(rows)+1)):
        raise ValueError('Missing or repeated SCF iterations')
    return rows


def solver_review():
    locations = [('plain_beta0.2', 'qe_phonon_io_preflight_v3_20261117/SrMnO3/low'),
                 ('plain_beta0.05', 'sr_scf_solver_diagnostic_20261117'),
                 ('localTF_beta0.05', 'sr_scf_local_tf_preparation_20261117')]
    result = []
    evidence = []
    for label, relative in locations:
        base = ROOT / 'results' / relative
        process = read(base / 'process.json')
        actual = proc(process['pid'])
        assert not actual['live'], 'Cannot freeze a running solver'
        output = (base / 'pw.out').read_text()
        rows = iterations(output)
        reported = 'convergence has been achieved' in output and 'convergence NOT achieved' not in output
        assert 'convergence NOT achieved' in output and not reported
        if (base / 'solver_outcome.json').exists():
            outcome = read(base / 'solver_outcome.json')
            assert sha(base / 'pw.out') == outcome['output_sha256']
            assert outcome['electronic_convergence_reported'] is reported
        else:
            outcome = None
        residuals = [v['residual_Ry'] for v in rows if 'residual_Ry' in v]
        files = [base / n for n in ['input.in', 'pw.out', 'process.json',
                                    'protocol.json', 'solver_outcome.json'] if (base / n).exists()]
        evidence.extend(files)
        result.append(dict(label=label, folder=str(base.relative_to(ROOT)), process=actual,
                           converged=reported, iterations=len(rows), last=rows[-1],
                           best_residual_Ry=min(residuals), last50_residual_min_Ry=min(residuals[-50:]),
                           last50_residual_max_Ry=max(residuals[-50:]),
                           diagonalization_warnings=output.count('eigenvalues not converged'),
                           artifacts_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},
                           history=rows, outcome=outcome))
    return result, evidence


def chgnet_review():
    base = ROOT / 'results/chgnet_large_cell_float64_20261117'
    protocol = read(base / 'protocol.json')
    results = []
    for jobname in ['SrMnO3__frozen_chgnet', 'SrMnO3__chgnet_efsm_seed17']:
        folder = base / jobname
        if not folder.exists():
            candidates = [p for p in base.glob('SrMnO3__*') if 'frozen' in p.name]
            assert 'frozen' in jobname and len(candidates) == 1
            folder = candidates[0]
        final = read(folder / 'completed.json')
        spectra, audit = {}, []
        for name, record in final['cases'].items():
            case = folder / name
            assert read(case / 'completed.json') == record
            assert sha(case / 'phonons.npz') == record['arrays_sha256']
            assert sha(case / 'progress.json') == record['progress_sha256']
            progress = read(case / 'progress.json')
            assert len(progress['force_files']) == 241 and 'baseline' in progress['force_files']
            for key, digest in progress['force_files'].items():
                path = case / (key+'.npy')
                assert sha(path) == digest
                forces = np.load(path, allow_pickle=False)
                assert forces.shape == (record['supercell_atoms'], 3) and np.isfinite(forces).all()
            with np.load(case / 'phonons.npz', allow_pickle=False) as arrays:
                freq = arrays['frequencies_THz'].copy()
                q = arrays['qpoints'].copy()
                assert freq.shape == (64, 120) and q.shape == (64, 3)
                assert np.isfinite(freq).all()
                np.testing.assert_allclose(freq.min(), record['minimum_frequency_THz'], atol=1e-12, rtol=0)
                assert int(np.sum(freq < -.1)) == record['modes_below_minus_0p1_THz']
                spectra[name] = (q, freq)
            audit.append(dict(name=name, completion_sha256=sha(case/'completed.json'),
                              verified_force_arrays=241, minimum_frequency_THz=float(freq.min()),
                              arrays_sha256=record['arrays_sha256']))
        comparisons = []
        for comparison in final['comparisons']:
            left, right = spectra[comparison['left']], spectra[comparison['right']]
            np.testing.assert_array_equal(left[0], right[0])
            delta = left[1]-right[1]
            maximum, rms = float(abs(delta).max()), float(np.sqrt(np.mean(delta**2)))
            np.testing.assert_allclose([maximum, rms], [comparison['max_THz'], comparison['RMS_THz']], atol=1e-12, rtol=0)
            kind = comparison['kind']
            passed = maximum <= protocol['thresholds'][kind+'_max_THz'] and rms <= protocol['thresholds'][kind+'_RMS_THz']
            assert passed == comparison['passed']
            comparisons.append(dict(comparison, independently_recomputed=True))
        passed = all(comparisons[i]['passed'] for i in protocol['accept_comparisons'])
        assert passed == final['passed']
        assert sha(folder / 'final_path.npz') == final['final_path_sha256']
        results.append(dict(job=folder.name, passed=passed, completion_sha256=sha(folder/'completed.json'),
                            cases=audit, comparisons=comparisons,
                            retained_initialization=final['job'].get('run', {}).get('retained_initialization')))
    return dict(protocol_sha256=sha(base/'protocol.json'), jobs=results,
                scope='Recomputed frequency comparisons and checked all 241 force arrays per case. Does not re-evaluate model forces or certify agreement with DFT.')


def main():
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'results' / ('solver_phonon_review_'+stamp)
    out.mkdir()
    solvers, evidence = solver_review()
    chgnet = chgnet_review()
    report = dict(at_utc=stamp, source_sha256=sha(Path(__file__)), solvers=solvers, chgnet=chgnet,
                  scope='Numerical diagnostics only. Failed SCFs remain ineligible for physical reference use.')
    (out/'audit.json').write_text(json.dumps(report, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.8), sharex=True, constrained_layout=True)
    for solver in solvers:
        rows = solver['history']
        for ax, key in zip(axes, ['residual_Ry', 'total_moment_muB']):
            present = [v for v in rows if key in v]
            ax.plot([v['iteration'] for v in present], [v[key] for v in present], lw=1, label=solver['label'])
    axes[0].set_yscale('log'); axes[0].axhline(1e-10, color='black', ls='--', lw=1, label='Required SCF tolerance')
    axes[0].set_ylabel('Estimated SCF error (Ry)'); axes[0].legend(fontsize=8, ncol=2)
    axes[0].set_title('SrMnO3 reduced-cell Gamma-point I/O fixture: all three attempts failed')
    axes[1].axhline(0, color='black', lw=.6)
    axes[1].set_ylabel('Unconverged total moment ($\\mu_B$/cell)'); axes[1].set_xlabel('SCF iteration')
    for ax in axes: ax.grid(alpha=.15)
    fig.savefig(out/'scf_solver_history.png', dpi=200)
    plt.close(fig)
    with zipfile.ZipFile(out/'review_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
        for path in evidence: archive.write(path, str(path.relative_to(ROOT)))
        archive.write(out/'audit.json', 'audit.json')
        archive.write(out/'scf_solver_history.png', 'scf_solver_history.png')
    summary = dict(out=str(out), archive_sha256=sha(out/'review_evidence.zip'),
                   solvers=[{k:v for k,v in row.items() if k not in ['history','artifacts_sha256','outcome']} for row in solvers],
                   chgnet=[dict(job=row['job'], passed=row['passed'], checked_force_arrays=sum(c['verified_force_arrays'] for c in row['cases'])) for row in chgnet['jobs']])
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
