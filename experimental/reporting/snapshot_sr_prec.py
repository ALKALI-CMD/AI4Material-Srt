"""Freeze and plot the complete Sr small-cell precision panel with raw evidence."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/chgnet_phonon_precision_diagnostic_20261117'
OUT = ROOT / 'results/chgnet_precision_sr_snapshot_20261117'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    if OUT.exists():
        raise FileExistsError('Immutable snapshot already exists')
    protocol = read(SOURCE / 'protocol.json')
    summary_bytes = (SOURCE / 'summary.json').read_bytes()
    summary = json.loads(summary_bytes)
    jobs = [j for j in protocol['jobs'] if j['source']['system'] == 'SrMnO3']
    if len(jobs) != 4 or sum(len(j['cases']) for j in jobs) != 16:
        raise ValueError('Expected full 16-case Sr panel')
    files, receipts = [], []
    for job in jobs:
        base = SOURCE / ('SrMnO3__' + job['mode'])
        files.append((base / 'baseline_repeatability.json', Path('raw') / job['mode'] / 'baseline_repeatability.json'))
        for case in job['cases']:
            folder = base / case['name']; completed = read(folder / 'completed.json')
            if completed['identity']['system'] != 'SrMnO3' or completed['case'] != case:
                raise ValueError('Case identity mismatch')
            if sha(folder / 'phonons.npz') != completed['arrays_sha256'] or sha(folder / 'progress.json') != completed['progress_sha256']:
                raise ValueError('Completed spectral artifact changed')
            progress = read(folder / 'progress.json')
            if len(progress['force_files']) != 241:
                raise ValueError('Incomplete force panel')
            for name, digest in progress['force_files'].items():
                if sha(folder / (name + '.npy')) != digest:
                    raise ValueError('Raw force file changed')
            for path in sorted(folder.iterdir()):
                if path.is_file():files.append((path, Path('raw') / job['mode'] / case['name'] / path.name))
            receipts.append(dict(mode=job['mode'], case=case['name'], completion_sha256=sha(folder / 'completed.json'),
                                 peak_bytes=completed['cuda_peak_bytes'], seconds=completed['seconds']))
    rows = [r for r in summary['displacement_comparisons'] if r['system'] == 'SrMnO3']
    controls = [r for r in summary['native_double_controls'] if r['system'] == 'SrMnO3']
    if len(rows) != 12 or len(controls) != 1:
        raise ValueError('Full Sr displacement/control summary missing')
    OUT.mkdir()
    result = dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        system='SrMnO3', unitcell_atoms=40, supercell_atoms=320, cases=receipts,
        displacement_comparisons=rows, native_double_controls=controls,
        native_force_array_control=read(ROOT / 'results/chgnet_large_cell_float64_20261117/protocol.json')['Sr_native_force_control_at_registration'],
        parent_summary_sha256=hashlib.sha256(summary_bytes).hexdigest(),
        parent_protocol_sha256=sha(SOURCE / 'protocol.json'), complete_Sr_panel=True,
        scope='Complete Sr 2x2x2 numerical precision diagnostic. La diagnostic and 3x3x3/4x4x4/5x5x5 size follow-up are not implied complete. No DFT or phase-stability conclusion.')
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    (OUT / 'parent_summary_at_snapshot.json').write_bytes(summary_bytes)
    shutil.copy2(SOURCE / 'protocol.json', OUT / 'protocol.json')
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    styles = [('native32_default', 'Native float32', '#406c91', 'o'),
              ('native32_deterministic', 'Deterministic float32', '#b66d34', 's'),
              ('first_derivative64_deterministic', 'Deterministic float64', '#27836d', '^')]
    for mode, label, color, marker in styles:
        selected = sorted([r for r in rows if r['mode'] == mode], key=lambda r: -r['right_A'])
        for ax, field in zip(axes, ['max_frequency_difference_THz', 'RMS_frequency_difference_THz']):
            ax.plot([r['right_A'] for r in selected], [r[field] for r in selected],
                    label=label, color=color, marker=marker, lw=1.7, ms=5)
    for ax, limit, title in zip(axes, [.02, .005], ['Maximum frequency difference', 'RMS frequency difference']):
        ax.axhline(limit, color='#555555', lw=1.2, ls='--', label=f'Original threshold: {limit:g} THz')
        ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.invert_xaxis()
        ax.set_xlabel('Smaller displacement in each halving pair (angstrom)')
        ax.set_ylabel('Frequency difference (THz)'); ax.set_title(title)
        ax.set_xticks([.0025, .00125, .000625, .0003125], ['0.0025', '0.00125', '0.000625', '0.0003125'])
        ax.grid(alpha=.2, which='both'); ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize=8.5)
    fig.suptitle('SrMnO3 | Fixed relaxed geometry | 2 x 2 x 2 repeats | 64 q points', fontsize=13)
    fig.text(.5, .01, 'Smallest-step native-double spectral control: max difference 1.88e-7 THz. Large-cell convergence remains pending.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, .94)); fig.savefig(OUT / 'sr_precision_convergence.png', dpi=190); plt.close(fig)
    for name in ['chgnet_force_precision.py', 'validate_chgnet_float64.py', 'diagnose_chgnet_phonon_precision.py',
                 'chgnet_large_cell_float64.py', Path(__file__).name]:
        dest = OUT / 'experimental/.original' / name; dest.parent.mkdir(exist_ok=True)
        shutil.copy2(Path(__file__).with_name(name), dest)
    files += [(p, p.relative_to(OUT)) for p in sorted(OUT.rglob('*')) if p.is_file()]
    manifest = dict(files=[dict(path=relative.as_posix(), bytes=p.stat().st_size, sha256=sha(p)) for p, relative in files],
                    note='Raw forces and spectra from all 16 completed Sr cases; separate immutable snapshot; original worker continues on La.')
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    archive = OUT.with_suffix('.tar.gz')
    with tarfile.open(archive, 'w:gz') as tar:
        for path, relative in files:
            tar.add(path, arcname=str(Path(OUT.name) / relative), recursive=False)
        tar.add(OUT / 'manifest.json', arcname=OUT.name + '/manifest.json', recursive=False)
    print(json.dumps(dict(snapshot=str(OUT), raw_cases=16, archived_files=len(files)+1,
                         archive=str(archive), archive_bytes=archive.stat().st_size, archive_sha256=sha(archive))))


if __name__ == '__main__':
    main()
