"""Freeze this research increment with actual worker identities and raw SCF proof."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import zipfile

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
out=ROOT/'results'/('research_update_'+stamp);out.mkdir()
files=[]
for folder,names in {
    'sr_io_kmesh_diagnostic_20261118':['input.in','pw.out','protocol.json','process.json','solver_outcome.json','scratch/reference.save/data-file-schema.xml'],
    'qe_phonon_io_preflight_v4_20261118':['protocol.json','sr_diagnostic_decode.json','launch.json','status.json'],
    'lamno3_softmode_energy_20261118':['protocol.json','completed.json','independent_curve_audit.json','posthoc_anharmonicity.json','curvature_scaling.png','mode_energy_scan.png'],
    'npt_heating_cooling_20261117':['independent_trajectory_dtype_audit.json','dwell_check__CsPbI3_black_completed.json'],
    'npt_analysis_refresh_20261117T162014Z':['launch.json'],
    'npt_observables_20261117':['status.json','snapshot.json']
}.items():
    files.extend(ROOT/'results'/folder/name for name in names)
snapshots={str(p.relative_to(ROOT)):p.read_bytes() for p in files}
audit=read(ROOT/'results/npt_heating_cooling_20261117/independent_trajectory_dtype_audit.json')
assert audit['all_present_stages_passed'] and not audit['failures']
for result in audit['results']:
    job=result['job'];index=result['stage']
    matches=list((ROOT/'results/npt_heating_cooling_20261117'/job).glob(f'stage_{index:02d}_*/completed.json'))
    assert len(matches)==1 and sha(matches[0])==result['source_completion_sha256']
workers=[]
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():continue
    try:
        args=[a.decode(errors='replace') for a in (proc/'cmdline').read_bytes().split(b'\0') if a]
        stat=(proc/'stat').read_text().split(') ',1)[1].split()
    except (FileNotFoundError,ProcessLookupError):continue
    if stat[0]!='Z' and args and str(ROOT) in ' '.join(args) and any('python' in a or 'pw.x' in a for a in args[:1]):
        workers.append(dict(pid=int(proc.name),command=args,state=stat[0],cpu_ticks=int(stat[11])+int(stat[12])))
summary=dict(at_utc=stamp,npt_numerical_stages_independently_referenced=audit['stages_audited'],
             sr_diagnostic=read(ROOT/'results/sr_io_kmesh_diagnostic_20261118/solver_outcome.json'),
             sr_magnetic=read(ROOT/'results/qe_phonon_io_preflight_v4_20261118/sr_diagnostic_decode.json')['decoded']['magnetic_audit'],
             mode_scan_original_passed=read(ROOT/'results/lamno3_softmode_energy_20261118/completed.json')['passed'],
             mode_scan_interpretation='Direct local energy lowering and positive control observed. Original soft-mode 0.002 A force-curvature gate failed. Richardson analysis is explicitly post hoc.',
             workers=workers,
             remaining=['Complete I/O parity validation before separately recovering matched-phonon dispatch.',
                        'Complete independent DFT grid, relaxation, cutoff/k-grid and matched phonons.',
                        'Complete all registered temperature/size/duration/seed trajectories and sampling convergence.',
                        'Final physical interpretation and final reproducible project report.'])
(out/'checkpoint.json').write_text(json.dumps(summary,indent=2))
manifest={name:hashlib.sha256(data).hexdigest() for name,data in snapshots.items()}
with zipfile.ZipFile(out/'research_update_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
    for name,data in snapshots.items():z.writestr(name,data)
    z.write(out/'checkpoint.json','checkpoint.json')
    z.writestr('manifest.json',json.dumps(manifest,indent=2))
print(json.dumps(dict(folder=str(out),archive_sha256=sha(out/'research_update_evidence.zip'),npt_stages=audit['stages_audited'],live_workers=len(workers))))
