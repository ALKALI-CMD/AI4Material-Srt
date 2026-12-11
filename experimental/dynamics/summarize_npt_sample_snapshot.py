"""Freeze completed NPT analysis with explicit geometry and sampling limits.

The figure shows sampling diagnostics, never labels a phase or infers Tc.
Only complete analysis snapshots are accepted; raw trajectories stay at their
recorded paths and hashes, so this compact artifact is not a full MD archive.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from evaluate_bounded_test import read, sha, dump

ROOT = Path(__file__).resolve().parents[2]
MD = ROOT / 'results/npt_heating_cooling_20261117'
OBS = ROOT / 'results/npt_observables_20261117'


def main():
    state = read(OBS / 'status.json')
    if state['phase'] != 'snapshot_complete':
        raise RuntimeError('Geometry analysis is still active; wait for its completed snapshot')
    snapshot = read(OBS / 'snapshot.json'); snapshot_sha = sha(OBS / 'snapshot.json')
    protocol = read(MD / 'protocol.json'); jobs = {j['key']: j for j in protocol['jobs']}
    audit = read(MD / 'independent_trajectory_dtype_audit.json')
    if audit['protocol_sha256'] != sha(MD / 'protocol.json'):
        raise ValueError('Numerical audit belongs to a different MD protocol')
    checked = {(r['job'], r['stage']): r for r in audit['results']}
    now = datetime.datetime.now(datetime.timezone.utc)
    out = ROOT / 'results' / ('npt_sampling_snapshot_' + now.strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir()
    sources = [OBS / 'snapshot.json', OBS / 'protocol.json', MD / 'protocol.json',
               MD / 'independent_trajectory_dtype_audit.json',
               MD / 'independent_trajectory_audit_float32_failure_20261117.json',
               MD / 'stress_arithmetic_test_result.json']
    rows = []
    for entry in snapshot['analyzed_stages']:
        job = jobs[entry['job']]; stage = job['stages'][entry['stage']]
        name = f"stage_{stage['index']:02d}_{stage['direction']}_{stage['temperature_K']}K"
        base = OBS / job['key'] / name; source = MD / job['key'] / name
        record = read(base / 'completed.json')
        if record['stage'] != stage or record['job_key'] != job['key']:
            raise ValueError('Geometry result identity differs from the fixed protocol')
        if record['source_completion_sha256'] != sha(source / 'completed.json') or record['source_manifest_sha256'] != sha(source / 'manifest.json'):
            raise ValueError('Raw MD receipt changed')
        for filename, digest in record['artifact_sha256'].items():
            if sha(base / filename) != digest:
                raise ValueError('Geometry artifact changed')
        audited = checked.get((job['key'], stage['index']))
        if audited is None or audited['source_completion_sha256'] != sha(source / 'completed.json'):
            raise ValueError('Newly analyzed stage still needs independent numerical audit')
        sources.extend([base / 'completed.json', base / 'geometry.jsonl', base / 'geometry_arrays.npz',
                        source / 'completed.json', source / 'manifest.json'])
        rows.append(dict(job=job['key'], system=job['system'], name=job['name'], tier=job['tier'],
            velocity_seed=job['velocity_seed'], repeat=job['repeat'], n_atoms=job['n_atoms'], stage=stage,
            production_frames=record['production_frames'], fully_valid_production_frames=record['fully_valid_production_frames'],
            valid_geometry_fraction=record['fully_valid_production_frames'] / record['production_frames'],
            preliminary_sampling_checks_passed=record['preliminary_sampling_checks_passed'],
            failed_checks=[k for k, v in record['checks'].items() if not v], series=record['series'],
            numerical_audit_passed=audited['passed'], source_completion_sha256=record['source_completion_sha256'],
            geometry_completion_sha256=sha(base / 'completed.json')))
    if sha(OBS / 'snapshot.json') != snapshot_sha:
        raise ValueError('Geometry snapshot changed during collection')
    cycles = []
    for key in sorted({r['job'] for r in rows}):
        selected = sorted([r for r in rows if r['job'] == key], key=lambda r: r['stage']['index'])
        job = jobs[key]
        cycles.append(dict(job=key, system=job['system'], name=job['name'], tier=job['tier'],
            analyzed_stages=len(selected), planned_stages=len(job['stages']), complete_analysis=len(selected) == len(job['stages']),
            preliminary_passed_stages=sum(r['preliminary_sampling_checks_passed'] for r in selected),
            fully_valid_geometry_stages=sum(r['valid_geometry_fraction'] == 1 for r in selected)))
    summary = dict(created_at_utc=now.isoformat(), analysis_snapshot_sha256=snapshot_sha,
        source_analysis_snapshot_time_utc=snapshot['at_utc'], analyzed_stages=len(rows),
        preliminary_passed_stages=sum(r['preliminary_sampling_checks_passed'] for r in rows),
        numerically_audited_stages=len(rows), cycles=cycles, rows=rows,
        scope='Completed analysis snapshot; one velocity seed per displayed curve. Initial dwell 5 ps excludes 2 ps; dwell follow-up 10 ps excludes 4 ps. Geometry validity requires every B site in a frame to pass the registered BX6 checks.',
        interpretation='Preliminary sampling checks do not establish equilibrium, independent-model accuracy, finite-size or time convergence, phase identity or Tc. Invalid geometry is a limitation of the BX6 descriptors, not by itself proof of melting or a phase transition.',
        archive_scope='Includes all analyzed geometric time series, arrays and completion receipts plus raw MD manifests. Raw MD chunks remain at their recorded project paths; this is a compact evidence snapshot, not the full trajectory archive.')
    dump(out / 'summary.json', summary)

    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.8), sharex='col')
    systems = ['SrMnO3', 'LaMnO3', 'CsPbI3_black']
    colors = {('pilot', 'frozen_mace'): '#246b9c', ('pilot', 'frozen_chgnet'): '#be6829', ('dwell_check', 'frozen_mace'): '#765397', ('dwell_check', 'frozen_chgnet'): '#548d47'}
    for col, system in enumerate(systems):
        panel = [r for r in rows if r['system'] == system and (r['tier'], r['name']) in colors]
        for key in sorted({r['job'] for r in panel}):
            values = {r['stage']['index']: r for r in panel if r['job'] == key}
            example = next(iter(values.values())); color = colors[(example['tier'], example['name'])]
            x = np.arange(7); valid = np.full(7, np.nan); effective = np.full(7, np.nan)
            for i, row in values.items():
                valid[i] = 100 * row['valid_geometry_fraction']
                stat = row['series']['mean_rotation_magnitude_degrees']
                if row['valid_geometry_fraction'] == 1 and stat.get('effective_samples') is not None:
                    effective[i] = stat['effective_samples']
            for ax, data in [(axes[0, col], valid), (axes[1, col], effective)]:
                ax.plot(x, data, lw=1.25, color=color, alpha=.8)
                for i, row in values.items():
                    if not np.isfinite(data[i]): continue
                    marker = 'o' if row['stage']['direction'] == 'heating' else 'v'
                    face = color if row['preliminary_sampling_checks_passed'] else 'white'
                    ax.plot(i, data[i], marker=marker, ms=6, markerfacecolor=face, markeredgecolor=color, linestyle='none')
        axes[0, col].set_title(system.replace('_black', ' (black)'), fontsize=13)
        axes[0, col].set_ylim(-5, 105)
        axes[1, col].axhline(20, color='#666666', lw=.9, ls='--')
        axes[1, col].set_ylim(bottom=0)
        temperatures = [300, 450, 600, 750, 600, 450, 300] if system == 'CsPbI3_black' else [300, 600, 900, 1200, 900, 600, 300]
        axes[1, col].set_xticks(np.arange(7), [str(t) + ('↑' if i < 4 else '↓') for i, t in enumerate(temperatures)], rotation=45)
        axes[1, col].set_xlabel('Temperature sequence (K)')
        for ax in axes[:, col]:
            ax.set_xlim(-.3, 6.3); ax.grid(alpha=.18); ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].set_ylabel('Fully valid production frames (%)')
    axes[1, 0].set_ylabel('Rotation effective samples')
    present = {(r['tier'], r['name']) for r in rows}
    legend = [Line2D([0], [0], color=c, lw=2, label=('MACE' if name == 'frozen_mace' else 'CHGNet') + (' 5 ps' if tier == 'pilot' else ' 10 ps'))
              for (tier, name), c in colors.items() if (tier, name) in present]
    fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5, .925), ncol=len(legend), frameon=False)
    fig.suptitle('NPT sampling diagnostics | frozen baselines | velocity seed 37 | 320 atoms', fontsize=14, y=.98)
    fig.text(.5, .045, 'Filled: all preliminary checks pass. Open: at least one fails. Circles: heating; triangles: cooling.', ha='center', fontsize=10)
    fig.text(.5, .018, 'Rotation n_eff is shown only for fully valid production geometry; dashed line: 20. No phase or Tc inference.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .065, 1, .885)); fig.savefig(out / 'sampling_diagnostics.png', dpi=190); plt.close(fig)
    for src in sources:
        dst = out / 'evidence' / src.relative_to(ROOT); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
    for name in ['summarize_npt_sampling_snapshot.py', 'analyze_npt_heating_cooling.py', 'perovskite_geometry.py', 'audit_npt_dtype_aware.py', 'npt_stress_arithmetic.py']:
        dst = out / 'source' / name; dst.parent.mkdir(exist_ok=True); shutil.copy2(Path(__file__).with_name(name), dst)
    manifest = dict(created_at_utc=now.isoformat(), files=[dict(path=str(p.relative_to(out)), bytes=p.stat().st_size, sha256=sha(p))
                   for p in sorted(out.rglob('*')) if p.is_file()])
    dump(out / 'manifest.json', manifest)
    archive = out.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file(): z.write(p, p.relative_to(out).as_posix())
    print(json.dumps(dict(folder=str(out), archive=str(archive), sha256=sha(archive), bytes=archive.stat().st_size,
        stages=len(rows), preliminary_passed=summary['preliminary_passed_stages'], cycles=cycles)))


if __name__ == '__main__': main()
