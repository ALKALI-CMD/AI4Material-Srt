"""Run the remaining, already registered NPT tiers after current GPU work exits.

This dispatch registration changes scheduling only. It neither changes the MD
protocol nor treats numerical completion as adequate equilibrium sampling.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
MD_REL = 'results/npt_heating_cooling_20261117'
OUT_REL = 'results/npt_remaining_dispatch_20261117'
SYSTEMS = ['SrMnO3', 'LaMnO3', 'CsPbI3_black']
OTHER_DEPENDENCIES = [
    ('equilibrium_phonon_convergence_followup_20261117', 'cases', 49),
    ('chgnet_phonon_precision_diagnostic_20261117', 'cases', 32),
    ('auxiliary_weight_study_20261117', 'search_candidates', 30),
    ('chgnet_large_cell_float64_20261117', 'cases', 40),
    ('attribution_external_panel_20261117', 'cases', 672),
]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def process_state(receipt, proc_root=Path('/proc')):
    """A live handle must still belong to the exact launched command."""
    p = proc_root / str(receipt['pid'])
    try:
        actual = [v.decode() for v in (p / 'cmdline').read_bytes().split(b'\0') if v]
        state = (p / 'stat').read_text().rsplit(') ', 1)[1].split()[0]
    except FileNotFoundError:
        return dict(live=False, reason='handle_missing')
    matches = actual == receipt['command']
    return dict(live=matches and state not in ['Z', 'X'], state=state,
                command_matches=matches, actual_command=actual)


def build_queue(jobs, initial_workers):
    identities = [(w['tier'], w['system']) for w in initial_workers]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate initial worker')
    expected = {('pilot', s) for s in SYSTEMS} | {('dwell_check', 'CsPbI3_black')}
    if set(identities) != expected:
        raise ValueError('Unexpected initial NPT coverage')
    keys = [j['key'] for j in jobs]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate registered MD job')
    order = [('velocity_replicates', s) for s in SYSTEMS]
    order += [('dwell_check', s) for s in SYSTEMS if s != 'CsPbI3_black']
    order += [('size_check', s) for s in SYSTEMS]
    groups = []
    for tier, system in order:
        rows = [j for j in jobs if (j['tier'], j['system']) == (tier, system)]
        if not rows:
            raise ValueError('Missing registered tier: ' + str((tier, system)))
        groups.append(dict(key=tier + '__' + system, tier=tier, system=system,
                           job_keys=[j['key'] for j in rows], stages=sum(len(j['stages']) for j in rows),
                           minimum_free_GPU_MiB=68000 if tier == 'size_check' else 18000))
    initial = {j['key'] for j in jobs if (j['tier'], j['system']) in expected}
    remaining = [k for g in groups for k in g['job_keys']]
    if initial & set(remaining) or len(remaining) != len(set(remaining)) or initial | set(remaining) != set(keys):
        raise ValueError('Dispatch does not partition the existing experiment exactly')
    return groups


def verify_tier(root, tier, system):
    md = root / MD_REL
    protocol_hash = sha(md / 'protocol.json')
    jobs = [j for j in read(md / 'protocol.json')['jobs'] if (j['tier'], j['system']) == (tier, system)]
    completion = md / (tier + '__' + system + '_completed.json')
    value = read(completion)
    rows = value['outcomes']
    if value['protocol_sha256'] != protocol_hash or len(rows) != len(jobs) or {x['key'] for x in rows} != {j['key'] for j in jobs}:
        raise ValueError('Tier completion coverage or protocol mismatch')
    by_key = {j['key']: j for j in jobs}
    for row in rows:
        if row['terminal'] not in ['completed.json', 'failed.json']:
            raise ValueError('Unknown cycle terminal state')
        folder = md / row['key']
        if (folder / 'completed.json').exists() and (folder / 'failed.json').exists():
            raise ValueError('Cycle has contradictory terminal receipts')
        terminal = folder / row['terminal']
        if sha(terminal) != row['sha256'] or read(terminal)['job_key'] != row['key']:
            raise ValueError('Cycle terminal receipt changed')
        if row['terminal'] == 'failed.json':
            continue  # Preserve observed numerical/geometry failures; no retry.
        completed = read(terminal)
        job = by_key[row['key']]
        expected = {str((folder / f"stage_{s['index']:02d}_{s['direction']}_{s['temperature_K']}K" / 'completed.json').relative_to(root)) for s in job['stages']}
        if completed['protocol_sha256'] != protocol_hash or len(completed['stages']) != len(expected) or {v['path'] for v in completed['stages']} != expected:
            raise ValueError('Completed cycle has missing or substituted stages')
        for stage in completed['stages']:
            p = root / stage['path']
            if sha(p) != stage['sha256']:
                raise ValueError('Stage receipt changed')
            saved = read(p)
            if not saved['numerical_energy_check_passed'] or sha(p.parent / 'manifest.json') != saved['manifest_sha256']:
                raise ValueError('Successful cycle contains a failed numerical stage')
    return dict(tier=tier, system=system, cycles=len(rows),
                successful_cycles=sum(x['terminal'] == 'completed.json' for x in rows),
                failed_cycles=[x['key'] for x in rows if x['terminal'] == 'failed.json'],
                completion_sha256=sha(completion), scope='Recorded terminal outcomes; not sampling adequacy or DFT agreement.')


def dependency_state(dep, root=ROOT, proc_root=Path('/proc')):
    state = process_state(dep, proc_root)
    finish = root / dep['completion']
    state.update(name=dep['name'], completed=finish.exists())
    if state['live']:
        return state
    if not finish.exists():
        raise RuntimeError('Dependency exited without completion; do not restart: ' + dep['name'])
    if dep['kind'] == 'md':
        state['terminal_audit'] = verify_tier(root, dep['tier'], dep['system'])
    else:
        value = read(finish)
        if value.get(dep['count_field']) != dep['expected_count'] or value.get('protocol_sha256') != dep['protocol_sha256']:
            raise ValueError('Dependency count/protocol mismatch: ' + dep['name'])
        if dep['count_field'] == 'search_candidates' and len(value['replications']) != 6:
            raise ValueError('Auxiliary-weight replications incomplete')
        if 'summary_sha256' in value and sha(finish.with_name('summary.json')) != value['summary_sha256']:
            raise ValueError('Dependency summary changed')
    state['completion_sha256'] = sha(finish)
    return state


def verify_sources(protocol, root=ROOT):
    for path, digest in protocol['source_sha256'].items():
        if sha(root / path) != digest:
            raise ValueError('Dispatch source changed: ' + path)


def register():
    md, out = ROOT / MD_REL, ROOT / OUT_REL
    if out.exists():
        raise FileExistsError('Dispatch already registered')
    initial = []
    sources = [md / 'protocol.json', Path(__file__), Path(__file__).with_name('test_dispatch_npt_remaining.py')]
    for p in sorted(md.glob('*launch*.json')):
        sources.append(p)
        for worker in read(p)['workers']:
            command = worker['command']; tier = command[command.index('--tier') + 1]
            initial.append(dict(**worker, tier=tier, kind='md', name=tier + '__' + worker['system'],
                                completion=str((md / (tier + '__' + worker['system'] + '_completed.json')).relative_to(ROOT))))
    md_protocol = read(md / 'protocol.json')
    if sha(md / 'protocol.json') != 'b7b5821265720944b2bd2f5c3353fcc1062dc0d83c59a9a88f1d83ff99cd9ff3':
        raise ValueError('Unexpected parent MD experiment')
    for name, digest in md_protocol['scripts_sha256'].items():
        p = ROOT / 'experimental/.original' / name
        if sha(p) != digest: raise ValueError('Original registered MD source changed')
        sources.append(p)
    groups = build_queue(md_protocol['jobs'], initial)
    if len(groups) != 8 or sum(len(g['job_keys']) for g in groups) != 91 or sum(g['stages'] for g in groups) != 637:
        raise ValueError('Unexpected remaining experiment coverage')
    dependencies = list(initial)
    for folder, field, count in OTHER_DEPENDENCIES:
        d = ROOT / 'results' / folder
        p = d / 'launch.json'; sources += [p, d / 'protocol.json']
        dependencies.append(dict(**read(p), name=folder, kind='gpu_experiment', count_field=field,
                                 expected_count=count, completion=str((d / 'completed.json').relative_to(ROOT)),
                                 expected_protocol_sha256=sha(d / 'protocol.json')))
        dependencies[-1]['protocol_sha256'] = sha(d / 'protocol.json')
    observed = [dependency_state(d) for d in dependencies]
    protocol = dict(registered_at_utc=now(), parent_MD_protocol_sha256=sha(md / 'protocol.json'),
                    groups=groups, dependencies=dependencies, initial_observed=observed,
                    source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
                    cuda_visible_devices='0', maximum_simultaneous_new_MD_workers=1,
                    scheduling='All nine existing GPU worker handles must exit with complete registered coverage before dispatch. Then one tier/system worker at a time, checking memory before each launch. The 68000 MiB large-cell gate reserves room for the measured native CHGNet force/stress graph; it is not a numerical-convergence criterion.',
                    failure_policy='No automatic retry of partial or failed workers. Original cycle failures remain terminal evidence and are included in coverage, never relabeled as passing.',
                    scope='Schedules all 91 previously unlaunched cycles (637 temperature plateaus); no changed models, trajectories, seeds, durations, sizes, thresholds, or scientific selection. Does not establish adequate sampling or phase transitions.')
    out.mkdir(); (out / 'workers').mkdir(); dump(out / 'protocol.json', protocol)
    print(json.dumps(dict(registered=True, groups=len(groups), cycles=91, stages=637, protocol_sha256=sha(out / 'protocol.json'))))


def run():
    import fcntl
    out, md = ROOT / OUT_REL, ROOT / MD_REL
    protocol = read(out / 'protocol.json')
    with (out / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_sources(protocol)
        if (out / 'completed.json').exists():
            print('Registered dispatch already finished; no restart'); return
        try:
            while True:
                observed = [dependency_state(d) for d in protocol['dependencies']]
                if not any(v['live'] for v in observed):
                    dump(out / 'dependency_completion.json', dict(at_utc=now(), observed=observed)); break
                dump(out / 'status.json', dict(phase='waiting_for_live_dependencies', pid=os.getpid(), at_utc=now(), observed=observed))
                time.sleep(20)
            results = []
            for group in protocol['groups']:
                verify_sources(protocol)
                child = None
                receipt_path = out / 'workers' / (group['key'] + '.json')
                command = [str(ROOT / '.venv-gpu/bin/python'), 'experimental/dynamics/npt_thermal_cycle.py', '--resume', '--tier', group['tier'], '--system', group['system']]
                if receipt_path.exists():
                    receipt = read(receipt_path)
                    if receipt['command'] != command: raise ValueError('Worker command changed')
                else:
                    # A partial directory or an unrecorded live child is never retried.
                    if any((md / k).exists() for k in group['job_keys']):
                        raise RuntimeError('Untracked NPT outputs already exist: ' + group['key'])
                    for p in Path('/proc').iterdir():
                        if p.name.isdigit() and process_state(dict(pid=int(p.name), command=command))['live']:
                            raise RuntimeError('Untracked live NPT worker; do not duplicate')
                    while True:
                        free = float(subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
                        if free >= group['minimum_free_GPU_MiB']: break
                        dump(out / 'status.json', dict(phase='waiting_for_gpu_headroom', pid=os.getpid(), at_utc=now(), group=group['key'], free_MiB=free, required_MiB=group['minimum_free_GPU_MiB']))
                        time.sleep(20)
                    verify_sources(protocol)
                    if any((md / k).exists() for k in group['job_keys']):
                        raise RuntimeError('NPT output appeared while waiting for memory; do not duplicate')
                    log = out / 'workers' / (group['key'] + '.log')
                    env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUNBUFFERED='1')
                    with log.open('xb') as stream:
                        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    receipt = dict(pid=child.pid, command=command, system=group['system'], tier=group['tier'], at_utc=now(), log=str(log.relative_to(ROOT)), cuda_visible_devices='0')
                    dump(receipt_path, receipt)
                    dump(md / ('dispatch_launch__' + group['key'] + '.json'), dict(workers=[receipt], protocol_sha256=sha(md / 'protocol.json'), dispatch_protocol_sha256=sha(out / 'protocol.json')))
                while process_state(receipt)['live']:
                    dump(out / 'status.json', dict(phase='running_registered_tier', pid=os.getpid(), at_utc=now(), group=group['key'], worker=receipt))
                    time.sleep(20)
                if child is not None and child.wait() != 0:
                    raise RuntimeError('New NPT worker exited nonzero; preserve outputs')
                finish = md / (group['key'] + '_completed.json')
                if not finish.exists(): raise RuntimeError('NPT worker exited incomplete; preserve outputs and do not restart')
                result = verify_tier(ROOT, group['tier'], group['system'])
                results.append(result); dump(out / 'terminal_tiers.json', dict(at_utc=now(), results=results))
            verify_sources(protocol)
            dump(out / 'completed.json', dict(at_utc=now(), results=results, cycles=sum(v['cycles'] for v in results),
                                               failed_cycles=sum(len(v['failed_cycles']) for v in results), protocol_sha256=sha(out / 'protocol.json'),
                                               scope='Every remaining cycle has a recorded terminal outcome. Numerical audits, geometry, sampling adequacy and physical validation are separate.'))
            dump(out / 'status.json', dict(phase='complete', pid=os.getpid(), at_utc=now(), tiers=len(results)))
        except Exception as exc:
            dump(out / 'status.json', dict(phase='needs_diagnosis', pid=os.getpid(), at_utc=now(), error=repr(exc)))
            raise


def main():
    parser = argparse.ArgumentParser(); group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register', action='store_true'); group.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    register() if args.register else run()


if __name__ == '__main__':
    main()
