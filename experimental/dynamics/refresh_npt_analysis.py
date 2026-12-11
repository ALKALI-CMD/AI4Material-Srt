"""Refresh existing registered analysis after checking actual processes.

Archive the previous mutable snapshots before launching unchanged analyzers.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
ROOT = Path('/GenSIvePFS/users/yzhding/srt')
MD = ROOT/'results/npt_heating_cooling_20261117'
ANALYSIS = ROOT/'results/npt_observables_20261117'
NAMES = ['analyze_npt_heating_cooling.py', 'audit_npt_dtype_aware.py']
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit(): continue
    try:
        args = (proc/'cmdline').read_bytes().split(b'\0')
        state = (proc/'stat').read_text().split(') ',1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError): continue
    if state != 'Z' and any(Path(a.decode(errors='replace')).name in NAMES for a in args if a):
        raise RuntimeError('Analysis already live: '+proc.name)
protocol = json.loads((MD/'protocol.json').read_text())
stage_files = [p for p in MD.glob('*/stage_*/completed.json')]
snapshot = json.loads((ANALYSIS/'snapshot.json').read_text())
if len(stage_files) <= len(snapshot['analyzed_stages']):
    raise SystemExit('No newly completed stages to analyze')
backup = ROOT/'results'/('npt_analysis_refresh_'+stamp)
backup.mkdir()
digests = {}
for path in [ANALYSIS/'snapshot.json', ANALYSIS/'status.json', MD/'independent_trajectory_dtype_audit.json']:
    target = backup/(path.parent.name+'__'+path.name)
    shutil.copy2(path,target)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
    digests[str(path.relative_to(ROOT))] = digest
environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
launches = []
for name in NAMES:
    command = [sys.executable,str(ROOT/'experimental/.original'/name)]
    with (backup/(name+'.log')).open('xb') as log:
        process = subprocess.Popen(command,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,
                                   stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    launches.append(dict(pid=process.pid,command=command,source_sha256=hashlib.sha256((ROOT/'experimental/.original'/name).read_bytes()).hexdigest()))
receipt = dict(at_utc=stamp,prior_snapshot_stages=len(snapshot['analyzed_stages']),
               completed_stages_at_launch=len(stage_files),preserved_snapshots_sha256=digests,launches=launches)
(backup/'launch.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(dict(folder=str(backup),**receipt)))
