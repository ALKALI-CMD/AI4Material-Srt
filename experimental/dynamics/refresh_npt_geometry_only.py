"""Refresh unchanged geometry analysis, preserving the last frozen snapshot.

Numerical/statistical extensions are registered separately against the completed
new snapshot, so this launch does not overwrite any previous numerical audit.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import os
import subprocess
import sys

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
MD = ROOT / 'results/npt_heating_cooling_20261117'
BASE = ROOT / 'results/npt_observables_20261117'
NAME = 'analyze_npt_heating_cooling.py'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())


def main():
    old = read(BASE / 'snapshot.json')
    assert read(BASE / 'status.json')['phase'] == 'snapshot_complete'
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = proc.joinpath('cmdline').read_bytes().split(b'\0')
            state = proc.joinpath('stat').read_text().split(') ', 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            continue
        if state != 'Z' and any(Path(a.decode(errors='replace')).name == NAME for a in args if a):
            raise RuntimeError('Geometry analyzer already live: ' + proc.name)
    p = read(BASE / 'protocol.json')
    assert sha(MD / 'protocol.json') == p['md_protocol_sha256']
    for name, digest in p['scripts_sha256'].items():
        assert sha(ROOT / 'experimental/.original' / name) == digest
    stages = list(MD.glob('*/stage_*/completed.json'))
    assert len(stages) > len(old['analyzed_stages'])
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / ('results/npt_geometry_refresh_' + stamp)
    out.mkdir(exist_ok=False)
    preserved = {}
    for name in ['snapshot.json', 'status.json']:
        data = (BASE / name).read_bytes()
        (out / ('previous_' + name)).write_bytes(data)
        preserved[name] = hashlib.sha256(data).hexdigest()
    command = [sys.executable, str(ROOT / 'experimental/.original' / NAME)]
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with (out / 'worker.log').open('xb') as stream:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    receipt = dict(at_utc=stamp, pid=child.pid, command=command,
                   previous_stages=len(old['analyzed_stages']), completed_MD_stages_at_launch=len(stages),
                   preserved_sha256=preserved, analyzer_source_sha256=sha(ROOT / 'experimental/.original' / NAME),
                   launch_source_sha256=sha(Path(__file__)))
    (out / 'launch.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(dict(folder=str(out.relative_to(ROOT)), **receipt)))


if __name__ == '__main__':
    main()
