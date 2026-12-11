"""Audit all 420 pilot stages plus the completed 35-stage Cs dwell control."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import collections
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
import audit_npt_geometry403_20261118 as statistics
import audit_npt_dtype_aware as numeric

ROOT, MD, OBS = statistics.ROOT, statistics.MD, statistics.OBS
OLD_NUM = ROOT / 'results/npt_sampling_extension_20261118_0911'
OLD_STAT = OLD_NUM
ANALYSIS = None
OUT = ROOT / 'results/npt_initial_batch455_audit_20261118'
read, dump, sha, now = statistics.read, statistics.dump, statistics.sha, statistics.now


def previous_statistics():
    path = OLD_STAT / 'audit_evidence.zip'
    assert sha(path) == 'a1a268b501d0d6fb72f60fe174cf5f04fcf26f9a19546f6184ca4e41b5decd08'
    rows = {}
    seen = set()
    def extract(content):
        archive_hash = hashlib.sha256(content).hexdigest()
        if archive_hash in seen:
            return
        seen.add(archive_hash)
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            manifest = json.loads(z.read('manifest.json'))
            assert len(z.namelist()) == len(set(z.namelist()))
            assert set(z.namelist()) == set(manifest) | {'manifest.json'}
            for name, digest in manifest.items():
                data = z.read(name)
                assert hashlib.sha256(data).hexdigest() == digest
                if '/cases/' in name and name.endswith('/audit.json'):
                    row = json.loads(data)
                    key = row['case']['relative_folder']
                    if key in rows:
                        assert rows[key] == row
                    else:
                        rows[key] = row
                elif name.endswith('.zip'):
                    extract(data)
    extract(path.read_bytes())
    assert len(rows) == 440
    return rows


def register():
    old = read(OLD_NUM / 'numeric_completed.json')
    assert old['selected_stages'] == old['passed'] == 440
    prior = previous_statistics()
    earlier = {(row['job'], row['stage']): row for row in old['results']}
    md = read(MD / 'protocol.json')
    assert sha(MD / 'protocol.json') == old['MD_protocol_sha256']
    cases = []
    selected_jobs = [j for j in md['jobs'] if j['tier']=='pilot' or (j['tier']=='dwell_check' and j['system']=='CsPbI3_black')]
    assert len(selected_jobs)==65 and sum(len(j['stages']) for j in selected_jobs)==455
    for job in selected_jobs:
        assert (MD / job['key'] / 'completed.json').exists(), 'Initial-batch cycle is unfinished: '+job['key']
        for stage in job['stages']:
            name = f"stage_{stage['index']:02d}_{stage['direction']}_{stage['temperature_K']}K"
            folder = MD / job['key'] / name
            assert (folder / 'completed.json').exists(), str(folder)
            relative = str(folder.relative_to(MD))
            reused = relative in prior
            completion = sha(folder / 'completed.json')
            manifest = sha(folder / 'manifest.json')
            if reused:
                assert earlier[(job['key'], stage['index'])]['source_completion_sha256'] == completion
                assert prior[relative]['source_manifest_sha256'] == manifest
                assert sha(OBS / relative / 'completed.json') == prior[relative]['source_geometry_completion_sha256']
            cases.append(dict(job=job['key'], system=job['system'], stage=stage, relative_folder=relative,
                              source_completion_sha256=completion, source_manifest_sha256=manifest, reused=reused))
    assert len(cases) == 455 and sum(c['reused'] for c in cases) == 440
    assert len({c['relative_folder'] for c in cases}) == len(cases)
    source_names = [Path(__file__).name, 'audit_npt_geometry403_20261118.py', 'audit_npt_dtype_aware.py', 'npt_stress_arithmetic.py']
    source_names += list(read(OBS / 'protocol.json')['scripts_sha256'])
    dependencies = [OLD_NUM / 'protocol.json', OLD_NUM / 'numeric_completed.json', OLD_NUM / 'audit_evidence.zip',
                    OLD_STAT / 'completed.json', OLD_STAT / 'audit_evidence.zip', MD / 'protocol.json',
                    OBS / 'protocol.json', ANALYSIS / 'launch.json', ANALYSIS / 'previous_snapshot.json']
    OUT.mkdir(exist_ok=False)
    (OUT / 'statistics/cases').mkdir(parents=True)
    (OUT / 'numeric').mkdir()
    p = dict(at_utc=now(), cases=cases, previous_stages=440, selected_stages=len(cases), new_stages=len(cases)-440,
        dependency_sha256={str(f.relative_to(ROOT)):sha(f) for f in dependencies},
        sources_sha256={name:sha(ROOT / 'experimental/.original' / name) for name in dict.fromkeys(source_names)},
        analyzer_launch=read(ANALYSIS / 'launch.json'),
        scope='Fixed initial batch: all 60 pilot cycles (420 stages) and five Cs dwell cycles (35 stages). Carry forward the 440-stage numerical/statistical evidence after identity checks. Apply unchanged kinetic/stress/extended-energy and direct-autocovariance/geometry-field auditors only to new stages. Later completions are excluded. Geometry neighbour assignment and spatial-correlation fitting are not independently rerun by this auditor. No equilibrium, phase, Tc or complete size/time/seed convergence claim.')
    dump(OUT / 'protocol.json', p)
    print(json.dumps(dict(registered=True, stages=len(cases), new_stages=len(cases)-440, protocol_sha256=sha(OUT / 'protocol.json'))))


def verify(p):
    for name, digest in p['dependency_sha256'].items():
        assert sha(ROOT / name) == digest
    for name, digest in p['sources_sha256'].items():
        assert sha(ROOT / 'experimental/.original' / name) == digest
    for case in p['cases']:
        folder = MD / case['relative_folder']
        assert sha(folder / 'completed.json') == case['source_completion_sha256']
        assert sha(folder / 'manifest.json') == case['source_manifest_sha256']


def process_state(receipt):
    proc = Path('/proc') / str(receipt['pid'])
    try:
        args = proc.joinpath('cmdline').read_bytes().decode().strip('\0').split('\0')
        state = proc.joinpath('stat').read_text().split(') ',1)[1].split()[0]
    except FileNotFoundError:
        return dict(live=False)
    return dict(live=args == receipt['command'] and state != 'Z', pid=receipt['pid'], command=args, state=state)


def run():
    p = read(OUT / 'protocol.json')
    verify(p)
    md = read(MD / 'protocol.json')
    jobs = {j['key']:j for j in md['jobs']}
    old_num = read(OLD_NUM / 'numeric_completed.json')
    numeric_rows = {(x['job'],x['stage']):x for x in old_num['results']}
    old_stats = previous_statistics()
    new_num, new_stats = [], []
    for i, case in enumerate(p['cases']):
        if case['reused']:
            continue
        job, stage = jobs[case['job']], case['stage']
        previous = None
        if stage['index'] > 0:
            old = next(s for s in job['stages'] if s['index'] == stage['index']-1)
            previous = MD / case['job'] / f"stage_{old['index']:02d}_{old['direction']}_{old['temperature_K']}K"
        dump(OUT / 'status.json', dict(phase='numeric_audit', pid=os.getpid(), at_utc=now(), done=len(new_num), new_stages=p['new_stages']))
        result = numeric.audit_stage(MD / case['relative_folder'], job, stage, md['settings'], previous)
        assert result['passed']
        numeric_rows[(case['job'],stage['index'])] = result
        new_num.append(result)
        dump(OUT / 'numeric' / f'{i:03d}.json', result)
    assert len(numeric_rows) == p['selected_stages'] and len(new_num) == p['new_stages']
    dump(OUT / 'numeric_completed.json', dict(at_utc=now(), selected_stages=p['selected_stages'], carried_forward=440,
        newly_audited=len(new_num), passed=len(numeric_rows), results=list(numeric_rows.values()),
        MD_protocol_sha256=sha(MD / 'protocol.json'), extension_protocol_sha256=sha(OUT / 'protocol.json')))
    statistics.OUT = OUT / 'statistics'
    rows = []
    for i, case in enumerate(p['cases']):
        if case['reused']:
            row = old_stats[case['relative_folder']]
            assert sha(OBS / case['relative_folder'] / 'completed.json') == row['source_geometry_completion_sha256']
        else:
            target = OBS / case['relative_folder'] / 'completed.json'
            while not target.exists():
                actual = process_state(p['analyzer_launch'])
                if not actual['live']:
                    if target.exists():
                        break
                    raise RuntimeError('Analyzer terminated with missing fixed-population case: ' + case['relative_folder'])
                dump(OUT / 'status.json', dict(phase='waiting_for_geometry', pid=os.getpid(), at_utc=now(),
                     case=case['relative_folder'], completed_new_statistics=len(new_stats), actual=actual))
                time.sleep(30)
            dump(OUT / 'status.json', dict(phase='statistical_audit', pid=os.getpid(), at_utc=now(), case=case['relative_folder']))
            row = statistics.audit_stage(case, jobs[case['job']], i)
            new_stats.append(row)
        rows.append(row)
    assert len(rows) == p['selected_stages'] and len(new_stats) == p['new_stages']
    summary = {}
    for system in ['SrMnO3','LaMnO3','CsPbI3_black']:
        selected = [r for r in rows if r['case']['system'] == system]
        summary[system] = dict(stages=len(selected), preliminary_passed=sum(r['preliminary_passed'] for r in selected),
            all_six_mode_checks=sum(r['all_six_mode_checks'] for r in selected),
            preliminary_and_all_modes=sum(r['preliminary_passed'] and r['all_six_mode_checks'] for r in selected),
            production_frames=sum(r['production_frames'] for r in selected),
            fully_valid_production_frames=sum(r['fully_valid_production_frames'] for r in selected),
            mode_checks_passed={k:sum(r['mode_effective_sample_checks'][k] for r in selected) for k in statistics.MODES},
            original_failed_check_counts=dict(collections.Counter(k for r in selected for k,v in r['checks'].items() if not v)))
    verify(p)
    result = dict(at_utc=now(), selected_stages=p['selected_stages'], carried_forward=440, newly_audited=p['new_stages'],
        all_selected_numerical_checks_passed=True, statistical_series_newly_recomputed=13*len(new_stats),
        statistical_series_total_covered=13*len(rows), raw_chunks_newly_verified=sum(r['raw_chunks_verified'] for r in new_stats),
        raw_chunks_total_covered=sum(r['raw_chunks_verified'] for r in rows), by_system=summary,
        protocol_sha256=sha(OUT / 'protocol.json'), scope=p['scope'])
    dump(OUT / 'completed.json', result)
    files = [OUT / n for n in ['protocol.json','launch.json','numeric_completed.json','completed.json']]
    files += [Path(__file__), OLD_NUM / 'audit_evidence.zip', OLD_STAT / 'audit_evidence.zip']
    files += list((OUT / 'numeric').glob('*.json')) + list((OUT / 'statistics/cases').glob('*/*'))
    for case in p['cases']:
        if not case['reused']:
            files += [MD / case['relative_folder'] / n for n in ['completed.json','manifest.json']]
    with zipfile.ZipFile(OUT / 'audit_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for f in dict.fromkeys(files):
            name = str(f.relative_to(ROOT))
            z.write(f,name)
            manifest[name] = sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    dump(OUT / 'archive_receipt.json',dict(sha256=sha(OUT / 'audit_evidence.zip'), files=len(manifest)))
    dump(OUT / 'status.json',dict(phase='complete',pid=os.getpid(),at_utc=now(),stages=len(rows)))


def launch():
    verify(read(OUT / 'protocol.json'))
    assert not (OUT / 'launch.json').exists()
    command = [sys.executable,str(Path(__file__).resolve()),'--run']
    env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (OUT / 'worker.log').open('xb') as stream:
        child = subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    receipt = dict(pid=child.pid,command=command,at_utc=now())
    dump(OUT / 'launch.json',receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    parser.add_argument('--analysis-folder', type=Path)
    for name in ['register','launch','run','preflight']:
        group.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.preflight:
        prior = previous_statistics()
        md = read(MD/'protocol.json')
        jobs = [j for j in md['jobs'] if j['tier']=='pilot' or (j['tier']=='dwell_check' and j['system']=='CsPbI3_black')]
        assert len(jobs)==65 and sum(len(j['stages']) for j in jobs)==455
        assert set(prior).issubset({j['key']+'/'+f"stage_{t['index']:02d}_{t['direction']}_{t['temperature_K']}K" for j in jobs for t in j['stages']})
        print(json.dumps(dict(carried_stages=len(prior), planned_initial_stages=455, new_stages=15)))
    elif args.register:
        assert args.analysis_folder is not None
        ANALYSIS = (ROOT/args.analysis_folder).resolve()
        ANALYSIS.relative_to(ROOT.resolve())
        register()
    elif args.launch:
        launch()
    else:
        try:
            run()
        except Exception as error:
            dump(OUT / 'failure.json',dict(at_utc=now(),error=repr(error)))
            raise
