"""Extend the frozen 403-stage statistical audit by the 11 new snapshot stages.

The original audit and scientific thresholds remain unchanged. Carried-forward
records are explicitly distinguished from the statistics recomputed in this run.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys
import zipfile

import audit_npt_geometry403_20261118 as core

ROOT = core.ROOT
OLD = core.OUT
NUM = ROOT / 'results/npt_snapshot414_numeric_extension_20261118'
OUT = ROOT / 'results/npt_geometry414_extension_20261118'
sha, read, dump, now = core.sha, core.read, core.dump, core.now


def old_records():
    archive = OLD / 'audit_evidence.zip'
    assert sha(archive) == '6e568e9c57c656b05bb6d728f4ff70447bf62717171fe9426f559b6cd3b7c1f2'
    rows = {}
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read('manifest.json'))
        for name, digest in manifest.items():
            content = z.read(name)
            assert hashlib.sha256(content).hexdigest() == digest
            if '/cases/' in name and name.endswith('/audit.json'):
                row = json.loads(content)
                key = row['case']['relative_folder']
                assert key not in rows
                rows[key] = row
    assert len(rows) == 403
    return rows


def check_identity(case, prior=None):
    folder = core.MD / case['relative_folder']
    geometry = core.OBS / case['relative_folder']
    assert sha(folder / 'completed.json') == case['source_completion_sha256']
    assert sha(folder / 'manifest.json') == case['source_manifest_sha256']
    assert sha(geometry / 'completed.json') == case['geometry_completion_sha256']
    if prior is not None:
        assert prior['source_manifest_sha256'] == case['source_manifest_sha256']
        assert prior['source_geometry_completion_sha256'] == case['geometry_completion_sha256']
        assert prior['case']['source_completion_sha256'] == case['source_completion_sha256']
        assert prior['case']['job'] == case['job'] and prior['case']['stage'] == case['stage']


def register():
    numerical = read(NUM / 'completed.json')
    assert numerical['stages_audited'] == numerical['passed'] == 414 and not numerical['failures']
    old = old_records()
    cases = read(NUM / 'protocol.json')['cases']
    jobs = {j['key']: j for j in read(core.MD / 'protocol.json')['jobs']}
    for case in cases:
        case['system'] = jobs[case['job']]['system']
        case['reuse_statistical_audit'] = case['relative_folder'] in old
        check_identity(case, old.get(case['relative_folder']))
    assert len({c['relative_folder'] for c in cases}) == 414
    assert sum(c['reuse_statistical_audit'] for c in cases) == 403
    assert set(old).issubset({c['relative_folder'] for c in cases})
    source_paths = [Path(__file__), Path(core.__file__)]
    dependencies = [OLD / 'protocol.json', OLD / 'completed.json', NUM / 'protocol.json',
                    NUM / 'completed.json', NUM / 'analysis_snapshot.json',
                    core.MD / 'protocol.json', core.OBS / 'protocol.json']
    for name in read(core.OBS / 'protocol.json')['scripts_sha256']:
        dependencies.append(ROOT / 'experimental/.original' / name)
    OUT.mkdir(exist_ok=False)
    (OUT / 'cases').mkdir()
    p = dict(at_utc=now(), cases=cases, carried_forward=403, newly_audited=11,
             sources_sha256={str(p.relative_to(ROOT)): sha(p) for p in source_paths + dependencies},
             parent_statistics_archive_sha256=sha(OLD / 'audit_evidence.zip'),
             numeric_archive_sha256=sha(NUM / 'audit_evidence.zip'),
             scope='Fixed 414-stage snapshot only: carry forward 403 prior statistical audits after source identity verification; recompute 13 series and original checks for each of 11 new stages using the unchanged direct-autocovariance auditor. No changed thresholds, chemical-neighbour re-audit, equilibrium, phase, or Tc claim. Prior 403-stage report remains unchanged.')
    dump(OUT / 'protocol.json', p)
    print(json.dumps(dict(registered=True, cases=414, new=11, protocol_sha256=sha(OUT / 'protocol.json'))))


def verify(p):
    for name, digest in p['sources_sha256'].items():
        assert sha(ROOT / name) == digest, name
    assert sha(OLD / 'audit_evidence.zip') == p['parent_statistics_archive_sha256']
    assert sha(NUM / 'audit_evidence.zip') == p['numeric_archive_sha256']


def run():
    p = read(OUT / 'protocol.json')
    verify(p)
    prior = old_records()
    jobs = {j['key']: j for j in read(core.MD / 'protocol.json')['jobs']}
    rows, new = [], []
    core.OUT = OUT  # Route new receipts only; do not modify the frozen implementation.
    for index, case in enumerate(p['cases']):
        check_identity(case, prior.get(case['relative_folder']))
        if case['reuse_statistical_audit']:
            row = prior[case['relative_folder']]
        else:
            dump(OUT / 'status.json', dict(phase='audit', pid=os.getpid(), at_utc=now(),
                                           completed_new=len(new), case=case['relative_folder']))
            row = core.audit_stage(case, jobs[case['job']], index)
            new.append(row)
        rows.append(row)
    assert len(rows) == 414 and len(new) == 11
    verify(p)
    summary = {}
    for system in ['SrMnO3', 'LaMnO3', 'CsPbI3_black']:
        selected = [r for r in rows if r['case']['system'] == system]
        summary[system] = dict(stages=len(selected),
            preliminary_passed=sum(r['preliminary_passed'] for r in selected),
            all_six_mode_checks=sum(r['all_six_mode_checks'] for r in selected),
            preliminary_and_all_modes=sum(r['preliminary_passed'] and r['all_six_mode_checks'] for r in selected),
            production_frames=sum(r['production_frames'] for r in selected),
            fully_valid_production_frames=sum(r['fully_valid_production_frames'] for r in selected),
            mode_checks_passed={k: sum(r['mode_effective_sample_checks'][k] for r in selected) for k in core.MODES},
            original_failed_check_counts=dict(collections.Counter(k for r in selected for k, value in r['checks'].items() if not value)))
    done = dict(at_utc=now(), stages_audited=414, carried_forward=403, newly_audited=11,
                series_newly_recomputed=143, series_total_covered=5382,
                raw_chunks_newly_verified=sum(r['raw_chunks_verified'] for r in new),
                raw_chunks_total_covered=sum(r['raw_chunks_verified'] for r in rows),
                by_system=summary, parent_audit_completed_at_utc=read(OLD / 'completed.json')['at_utc'],
                protocol_sha256=sha(OUT / 'protocol.json'), scope=p['scope'])
    dump(OUT / 'completed.json', done)
    dump(OUT / 'status.json', dict(phase='complete', pid=os.getpid(), at_utc=now()))
    files = [OUT / 'protocol.json', OUT / 'completed.json', OUT / 'launch.json',
             Path(__file__), OLD / 'audit_evidence.zip', NUM / 'audit_evidence.zip']
    files += list((OUT / 'cases').glob('*/*'))
    with zipfile.ZipFile(OUT / 'audit_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for path in files:
            name = str(path.relative_to(ROOT))
            z.write(path, name)
            manifest[name] = sha(path)
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    dump(OUT / 'archive_receipt.json', dict(sha256=sha(OUT / 'audit_evidence.zip'), files=len(manifest)))
    print(json.dumps(done))


def launch():
    verify(read(OUT / 'protocol.json'))
    assert not (OUT / 'launch.json').exists()
    command = [sys.executable, str(Path(__file__).resolve()), '--run']
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with (OUT / 'worker.log').open('xb') as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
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
        run()
