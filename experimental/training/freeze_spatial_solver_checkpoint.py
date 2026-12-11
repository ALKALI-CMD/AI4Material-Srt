"""Archive completed spatial evidence and the exact live solver registration."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import re
import zipfile

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
read = lambda p: json.loads(p.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def process(receipt):
    p = Path('/proc')/str(receipt['pid'])
    if not p.exists():
        return dict(live=False, reason='handle_missing')
    actual = [v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v]
    state = (p/'stat').read_text().split(') ',1)[1].split()[0]
    return dict(live=actual == receipt['command'] and state != 'Z', state=state, actual_command=actual)


def main():
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT/'results'/('spatial_solver_checkpoint_'+stamp)
    out.mkdir()
    archive_expected = {
        'results/npt_spatial440_audit_20261118/audit_evidence.zip':'3e294d3365e6fb49ef04abd9dc3f318626c8dd033b39372bf1b1b09bd9e4501d',
        'results/npt_joint440_diagnostic_20261118/diagnostic_evidence.zip':'6ee270992d437aa10f2adac64e02ffa609cac035799387e0b783d221687e836a',
        'results/npt_joint440_figure_20261118.zip':'1aac544eb5c6f99b49f5683654678d5b76ddd36ee9030ba5fb2165b1876e0efc',
    }
    checked, files = {}, [Path(__file__)]
    for name, digest in archive_expected.items():
        path = ROOT/name
        assert sha(path) == digest
        with zipfile.ZipFile(path) as z:
            manifest = json.loads(z.read('manifest.json'))
            for member, expected in manifest.items():
                assert hashlib.sha256(z.read(member)).hexdigest() == expected
        checked[name] = dict(sha256=digest, verified_files=len(manifest))
        files.append(path)
    base = ROOT/'results/qe_eigensolver_diagnostic_20261118_v2'
    protocol, launch = read(base/'protocol.json'), read(base/'launch.json')
    worker = process(launch)
    status = read(base/'status.json')
    active_child = None
    if status['phase'] == 'SCF':
        folder = base/status['case']
        handle = read(folder/'process.json')
        active_child = dict(case=status['case'], receipt=handle, actual=process(handle))
        raw = (folder/'pw.out').read_text()
        active_child.update(iteration=re.findall(r'iteration #\s+(\d+)',raw)[-1:],
                            last_printed_residual_Ry=re.findall(r'estimated scf accuracy\s*<\s*([\d.Ee+-]+)',raw)[-1:])
    files += [base/'protocol.json', base/'launch.json', ROOT/'experimental/dft/diag_qe_eigensolver_v2.py',
              ROOT/'experimental/dft/diag_qe_eigensolver.py',
              ROOT/'results/qe_eigensolver_diagnostic_20261118/registration_failure.json']
    files += [ROOT/c['folder']/'input.in' for c in protocol['cases']]
    source = ROOT/'.physics-packages/qe_gpu_build_20261118_v2/source/q-e-qe-7.5/PW/src/electrons.f90'
    assert sha(source) == protocol['dependencies_sha256'][str(source.relative_to(ROOT))]
    files.append(source)
    tight = ROOT/'results/qe_tight18_20261118'
    cpu_launch = read(tight/'launch.json')['workers']['CPU']
    state = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), verified_archives=checked,
                 eigensolver_protocol_sha256=sha(base/'protocol.json'), eigensolver_worker=dict(receipt=launch, actual=worker),
                 eigensolver_status=status, eigensolver_child=active_child,
                 CPU_control=dict(receipt=cpu_launch, actual=process(cpu_launch), status=read(tight/'CPU_status.json')),
                 scope='Completed 440-stage independent spatial audit and post hoc time/space intersection; '
                       'new four-case eigensolver control remains a separate live experiment. '
                       'No relaxed thresholds, completed independent physical reference, or project completion claim.')
    (out/'checkpoint.json').write_text(json.dumps(state,indent=2))
    files.append(out/'checkpoint.json')
    with zipfile.ZipFile(out/'checkpoint.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for path in dict.fromkeys(files):
            name=str(path.relative_to(ROOT));z.write(path,name);manifest[name]=sha(path)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    receipt=dict(path=str(out/'checkpoint.zip'),sha256=sha(out/'checkpoint.zip'),files=len(manifest),state=state)
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))


if __name__=='__main__':main()
