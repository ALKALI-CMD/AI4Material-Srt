"""Matched Cs SCF-threshold extension; retain the original full MPI panel.

Eight archived controls at 1e-10 Ry plus 16 fresh SCFs at 1e-14 / 1e-18 Ry.
All four MPI/pool layouts and two starts are retained at every threshold.
No production calculation, changed E/F/S tolerance, or automatic retry.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
import diagnose_qe_mpi_fftw_20261119 as base

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/qe_mpi_scf_sensitivity_20261119'
PARENT = ROOT / 'results/qe_mpi_fftw_20261119'
AUDIT = ROOT / 'results/qe_mpi_fftw_audit_20261119/cs_complete_0313'
PARENT_SHA = 'ca02a93f68ff7d40cff0f97115103ddf547594d50afe44d1158233e15b41a227'
BASE_SHA = 'd6e8e8dea27551d489c49fa22e342c082b5ea5e2a33365bc6175ccda4e3c56ac'
AUDIT_ARCHIVE_SHA = 'bf48fb9fa1db482d832a7ca2bb3e26373b16b4c82cd641de202137afd91224d3'
SYSTEM = 'CsPbI3_black'
LEVELS = (('original', 1e-10), ('strict14', 1e-14), ('strict18', 1e-18))
LAYOUTS = ((1, 1), (2, 1), (2, 2), (4, 2))
RANK_SCRIPT = 'qe_mpi_scf_rank_20261119.py'
TEST_SCRIPT = 'test_qe_mpi_scf_sensitivity_20261119.py'
RESOURCES = dict(sequential_new_SCFs=1, new_SCFs=16, maximum_MPI_ranks=4,
                 OMP_threads_per_rank=1, GPUs=0, minimum_available_memory_GiB=32)
sha = base.sha
read = base.read
dump = base.dump
now = base.now
process_state = base.process_state


def case_matrix():
    return [dict(name=f'{level}__r{r}_p{k}_repeat{rep}', level=level, conv_thr_Ry=threshold,
                 system=SYSTEM, MPI_ranks=r, pools=k, repeat=rep, atoms=5,
                 reused=level == 'original', parent_case=f'{SYSTEM}__r{r}_p{k}_repeat{rep}')
            for level, threshold in LEVELS for rep in (1, 2) for r, k in LAYOUTS]


def pair_matrix(cases):
    return [dict(left=a['name'], right=b['name'], same_threshold=a['level'] == b['level'],
                 same_layout=(a['MPI_ranks'], a['pools']) == (b['MPI_ranks'], b['pools']))
            for a, b in itertools.combinations(cases, 2)]


def enforce(p):
    expected = case_matrix()
    assert len(p['cases']) == 24
    assert all({k:c.get(k) for k in e} == e for c, e in zip(p['cases'], expected))
    assert p['comparisons'] == pair_matrix(expected) and len(p['comparisons']) == 276
    assert p['absolute_EFS_limit'] == 1e-7 and p['resources'] == RESOURCES
    for c in p['cases']:
        folder = PARENT / c['parent_case'] if c['reused'] else OUT / c['name']
        assert c['folder'] == folder.relative_to(ROOT).as_posix()


def adapt_input(text, threshold, folder):
    if threshold not in [1e-14, 1e-18] or not folder.resolve().is_relative_to(OUT.resolve()):
        raise ValueError('Unregistered threshold or output outside this experiment')
    changed, n = re.subn(r"(?m)^(\s*outdir\s*=\s*)'[^']*'\s*$",
                        lambda m: m.group(1) + "'" + str(folder / 'scratch') + "'", text)
    assert n == 1
    changed, n = re.subn(r'(?m)^(\s*conv_thr\s*=\s*)1e-10\s*$',
                        lambda m: m.group(1) + format(threshold, '.0e'), changed)
    assert n == 1
    return changed


def check_input(before, after, threshold, folder):
    import io
    from ase.io.espresso import read_fortran_namelist
    a, ca = read_fortran_namelist(io.StringIO(before))
    b, cb = read_fortran_namelist(io.StringIO(after))
    assert a['electrons']['conv_thr'] == 1e-10
    a['control']['outdir'] = str(folder / 'scratch'); a['electrons']['conv_thr'] = threshold
    assert a == b and ca == cb, 'Undeclared physical or numerical input change'
    assert b['control']['restart_mode'] == 'from_scratch' and b['control']['disk_io'] == 'low'
    assert b['electrons']['electron_maxstep'] == 200
    assert b['system']['ecutwfc'] == 40 and b['system']['ecutrho'] == 320
    ix = cb.index('K_POINTS automatic') + 1
    assert list(map(int, cb[ix].split())) == [2, 2, 2, 0, 0, 0]
    return dict(all_namelists_and_cards_checked=True, changed_fields=['outdir', 'conv_thr'])


def verify(p):
    enforce(p)
    for path, h in p['dependencies_sha256'].items(): assert sha(ROOT / path) == h, path
    for name, h in p['sources_sha256'].items(): assert sha(ROOT / 'experimental/.original' / name) == h, name
    for c in p['cases']: assert sha(ROOT / c['folder'] / 'input.in') == c['input_sha256']


def register():
    assert not OUT.exists(), 'Existing experiment is immutable'
    assert sha(PARENT / 'protocol.json') == PARENT_SHA and sha(Path(base.__file__)) == BASE_SHA
    assert sha(AUDIT / 'evidence.zip') == AUDIT_ARCHIVE_SHA
    parent = read(PARENT / 'protocol.json'); base.verify(parent)
    audited = read(AUDIT / 'completed.json'); assert audited['independently_replayed_cases'] == 8
    assert audited['protocol_sha256'] == PARENT_SHA
    with zipfile.ZipFile(AUDIT / 'evidence.zip') as z:
        assert z.testzip() is None
        for name, h in json.loads(z.read('manifest.json')).items():
            assert hashlib.sha256(z.read(name)).hexdigest() == h
    tests = subprocess.run([sys.executable, '-m', 'unittest', TEST_SCRIPT[:-3], '-v'],
                           cwd=ROOT / 'experimental/.original', text=True, capture_output=True)
    assert tests.returncode == 0, tests.stdout + tests.stderr
    dependencies = dict(parent['dependencies_sha256'])
    for path in [PARENT / 'protocol.json', AUDIT / 'completed.json', AUDIT / 'evidence.zip']:
        dependencies[path.relative_to(ROOT).as_posix()] = sha(path)
    sources = dict(parent['sources_sha256'])
    for name in [Path(__file__).name, RANK_SCRIPT, TEST_SCRIPT, 'verify_mpi_scf_raw_case_20261119.py']:
        sources[name] = sha(ROOT / 'experimental/.original' / name)
    old = {c['name']:c for c in parent['cases']}; cases = case_matrix()
    for c in cases:
        original = old[c['parent_case']]; source_folder = ROOT / original['folder']
        result = read(source_folder / 'completed.json')
        assert result['exit_code'] == 0 and result['passed_decode']
        for name in ['input.in', 'pw.out', 'completed.json', 'scratch/reference.save/data-file-schema.xml']:
            path = source_folder / name; dependencies[path.relative_to(ROOT).as_posix()] = sha(path)
        for path in list(source_folder.glob('rank_*.json')) + list(source_folder.glob('plans_rank*.jsonl')):
            dependencies[path.relative_to(ROOT).as_posix()] = sha(path)
        folder = source_folder if c['reused'] else OUT / c['name']
        before = (source_folder / 'input.in').read_text()
        prepared = before if c['reused'] else adapt_input(before, c['conv_thr_Ry'], folder)
        c.update(folder=folder.relative_to(ROOT).as_posix(), identity=original['identity'],
                 input_sha256=hashlib.sha256(prepared.encode()).hexdigest(),
                 origin_protocol_sha256=PARENT_SHA if c['reused'] else None,
                 prepared_input=prepared,
                 input_audit=dict(unchanged_control=True) if c['reused'] else check_input(before, prepared, c['conv_thr_Ry'], folder))
    p = dict(at_utc=now(), cases=cases, comparisons=pair_matrix(cases), absolute_EFS_limit=1e-7,
             resources=RESOURCES, dependencies_sha256=dependencies, sources_sha256=sources,
             executable=parent['executable'], mpi_launcher=parent['mpi_launcher'],
             fftw_interposer=parent['fftw_interposer'], runtime_environment=parent['runtime_environment'],
             scope='Cs matched threshold sensitivity only: eight original controls plus 16 new independent starts; '
                   'all 276 pairs retained, 84 within threshold and 192 across thresholds. Original three-material '
                   '24-case / 84-pair panel continues unchanged. Same 5 atoms, k2, 40/320 Ry, 200 steps, '
                   'fixed FFTW, four layouts, two repeats. Changes limited to SCF threshold and output path. '
                   'This does not establish a unique numerical cause, physical accuracy, large-cell capacity or production authorization.',
             failure_policy='Retain every failed case and unavailable pair; continue independent remaining cases; no retry.')
    enforce(p); OUT.mkdir()
    for c in cases:
        prepared = c.pop('prepared_input')
        if not c['reused']:
            folder = ROOT / c['folder']; folder.mkdir()
            for name in ['scratch', 'tmp', 'cache']: (folder / name).mkdir()
            (folder / 'input.in').write_text(prepared)
    (OUT / 'tests.txt').write_text(tests.stdout + tests.stderr)
    dump(OUT / 'protocol.json', p); verify(p)
    print(json.dumps(dict(registered_cases=24, new_SCFs=16, comparisons=276, protocol_sha256=sha(OUT/'protocol.json'))))


def decode(case, p):
    import validate_qe_io_fftw_estimate_20261118 as source
    folder = ROOT / case['folder']
    original = PARENT / case['parent_case'] / 'input.in'
    check_input(original.read_text(), (folder / 'input.in').read_text(), case['conv_thr_Ry'], folder)
    atoms, profile, _, identity, _ = source.make_input(SYSTEM, 'low', base.BASE / SYSTEM / 'low')
    raw = (folder / 'pw.out').read_text(); runtime = base.parse_header(raw, case)
    physics = source.io.decode(folder, atoms, profile, identity)
    tree = ET.parse(folder / 'scratch/reference.save/data-file-schema.xml').getroot()
    assert tree.attrib['Units'] == 'Hartree atomic units'
    conv = tree.find('output/convergence_info/scf_conv'); residual = 2 * float(conv.findtext('scf_error'))
    assert conv.findtext('convergence_achieved').strip() == 'true' and 0 <= residual <= case['conv_thr_Ry']
    pred = physics['prediction']; base.compare_predictions(pred, pred, SYSTEM)
    ranks = []
    for rank in range(case['MPI_ranks']):
        path = folder / f'rank_{rank:03d}.json'; receipt = read(path)
        trace = folder / f'plans_rank{rank:03d}.jsonl'
        assert receipt['rank'] == rank and receipt['size'] == case['MPI_ranks']
        assert receipt['protocol_sha256'] == sha(OUT/'protocol.json') and receipt['input_sha256'] == case['input_sha256']
        assert receipt['environment']['ATOMLENS_FFTW_LOG'] == str(trace)
        assert receipt['environment']['LD_PRELOAD'] == p['fftw_interposer']
        assert receipt['environment']['OMP_NUM_THREADS'] == '1'
        assert not process_state(dict(pid=receipt['pid'],start_ticks=receipt['start_ticks'],command=receipt['qe_command']))['live']
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        ranks.append(dict(rank=rank, pid=receipt['pid'], receipt_sha256=sha(path), trace_sha256=sha(trace), **base.trace_summary(rows)))
    assert len(list(folder.glob('rank_*.json'))) == len(list(folder.glob('plans_rank*.jsonl'))) == case['MPI_ranks']
    assert len({r['pid'] for r in ranks}) == case['MPI_ranks']
    return dict(prediction=pred, physics_decode=physics, runtime=runtime, per_rank_FFTW=ranks,
                residual_Ry=residual, iterations=int(conv.findtext('n_scf_steps')))


def summarize(p, rows):
    comparisons = []
    for pair in p['comparisons']:
        a, b = rows.get(pair['left']), rows.get(pair['right'])
        if a is None or b is None: result = dict(available=False, state='pending')
        elif not a['passed_decode'] or not b['passed_decode']: result = dict(available=False, state='failed_case', passed=False)
        else: result = dict(available=True, state='compared', **base.compare_predictions(a['decoded']['prediction'], b['decoded']['prediction'], SYSTEM))
        comparisons.append(dict(pair, **result))
    by_level = {}
    for level, _ in LEVELS:
        selected = [r for r in comparisons if r['same_threshold'] and r['left'].startswith(level + '__')]
        assert len(selected) == 28
        by_level[level] = dict(expected_pairs=28, available_pairs=sum(r['available'] for r in selected),
                               passing_pairs=sum(r.get('passed', False) for r in selected),
                               all_pairs_passed=all(r.get('passed', False) for r in selected))
    return dict(at_utc=now(), completed_cases=len(rows), expected_cases=24, complete=len(rows)==24,
                decoded_cases=sum(r['passed_decode'] for r in rows.values()), comparisons=comparisons,
                by_threshold=by_level, protocol_sha256=sha(OUT/'protocol.json'), scope=p['scope'])


def run():
    p = read(OUT/'protocol.json'); verify(p); rows = {}
    for c in p['cases']:
        if c['reused']: rows[c['name']] = read(ROOT/c['folder']/'completed.json')
    dump(OUT/'progress.json', summarize(p, rows))
    for c in [c for c in p['cases'] if not c['reused']]:
        verify(p); folder = ROOT / c['folder']
        assert not (folder/'pw.out').exists(), 'Partial output retained; no implicit restart'
        available = int(re.search(r'^MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text(), re.M).group(1))/1024**2
        assert available >= RESOURCES['minimum_available_memory_GiB'], 'Insufficient available memory'
        command = [p['mpi_launcher'],'--bind-to','none','--map-by','slot','-np',str(c['MPI_ranks']),
                   sys.executable,str(ROOT/'experimental/.original'/RANK_SCRIPT),str(OUT/'protocol.json'),c['name']]
        start = time.monotonic()
        with (folder/'pw.out').open('xb') as f:
            child = subprocess.Popen(command, cwd=folder, env=base.launcher_environment(p,folder),
                                     stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
            handle = dict(pid=child.pid, command=command, at_utc=now(), worker_pid=os.getpid())
            state=process_state(handle)
            if 'start_ticks' in state:handle['start_ticks']=state['start_ticks']
            dump(folder/'process.json',handle)
            dump(OUT/'status.json',dict(at_utc=now(),phase='SCF',case=c['name'],child=handle,worker_pid=os.getpid()))
            code=child.wait()
        result=dict(at_utc=now(),case=c['name'],exit_code=code,elapsed_seconds=time.monotonic()-start,
                    artifacts_sha256={n:sha(folder/n) for n in ['input.in','pw.out','scratch/reference.save/data-file-schema.xml'] if (folder/n).exists()})
        try:
            assert code==0, f'MPI/QE exit {code}'
            result.update(passed_decode=True,decoded=decode(c,p))
        except Exception as error:result.update(passed_decode=False,error=repr(error))
        dump(folder/'completed.json',result);rows[c['name']]=result
        dump(OUT/'progress.json',summarize(p,rows))
    verify(p);result=summarize(p,rows);result['cases']=rows
    dump(OUT/'completed.json',result)
    dump(OUT/'status.json',dict(at_utc=now(),phase='complete',worker_pid=os.getpid()))


def launch():
    verify(read(OUT/'protocol.json'))
    assert not (OUT/'launch.json').exists(), 'Already launched; inspect actual handles'
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as f:
        child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    handle=dict(pid=child.pid,command=command,at_utc=now());state=process_state(handle)
    assert state['live'];handle['start_ticks']=state['start_ticks']
    dump(OUT/'launch.json',handle);print(json.dumps(handle))


if __name__=='__main__':
    ap=argparse.ArgumentParser();g=ap.add_mutually_exclusive_group(required=True)
    for action in ['register','launch','run']:g.add_argument('--'+action,action='store_true')
    args=ap.parse_args()
    try:
        if args.register:register()
        elif args.launch:launch()
        else:run()
    except Exception as error:
        if args.run and OUT.exists():dump(OUT/'failure.json',dict(at_utc=now(),error=repr(error),worker_pid=os.getpid()))
        raise
