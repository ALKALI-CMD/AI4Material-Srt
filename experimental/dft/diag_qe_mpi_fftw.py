"""Fresh, matched MPI/FFTW repeatability panel; never dispatch production.

Three materials, four MPI/pool layouts, two starts, all 84 within-material
pairs. Original failed native-planner trials remain dependencies, not controls
with interchangeable numerical settings. One sequential SCF, <=4 CPU ranks.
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

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/qe_mpi_fftw_20261119'
BASE = ROOT / 'results/qe_io_fftw_estimate_20261118'
AUDIT = ROOT / 'results/qe_fftw_full_audit_20261119'
NATIVE = ROOT / 'results/qe_mpi_pool_diagnostic_20261118_v2'
MPI_CHECK = ROOT / 'results/qe_mpi_runtime_preflight_20261118_v5/completed.json'
SYSTEMS = ('CsPbI3_black', 'SrMnO3', 'LaMnO3')
LAYOUTS = ((1, 1), (2, 1), (2, 2), (4, 2))
LIMIT = 1e-7
RANK_SCRIPT = 'qe_mpi_fftw_rank_20261119.py'
TEST_SCRIPT = 'test_qe_mpi_fftw_20261119.py'
RESOURCES = dict(sequential_SCFs=1, maximum_MPI_ranks=4, OMP_threads_per_rank=1,
                 GPUs=0, minimum_available_memory_GiB=32)
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def case_matrix():
    return [dict(name=f'{s}__r{r}_p{k}_repeat{rep}', system=s, MPI_ranks=r,
                 pools=k, repeat=rep, OMP_threads=1, kmesh=[2, 2, 2],
                 atoms=5 if s == SYSTEMS[0] else 10)
            for s in SYSTEMS for rep in (1, 2) for r, k in LAYOUTS]


def pair_matrix(cases):
    return [dict(system=s, left=a['name'], right=b['name']) for s in SYSTEMS
            for a, b in itertools.combinations([c for c in cases if c['system'] == s], 2)]


def enforce(p):
    expected = case_matrix()
    if len(p['cases']) != 24 or any({k: c.get(k) for k in e} != e for c, e in zip(p['cases'], expected)):
        raise ValueError('The exact three-material, four-layout, two-start matrix is required')
    if p['comparisons'] != pair_matrix(expected) or len(p['comparisons']) != 84:
        raise ValueError('All 84 within-material pairs are required')
    if p['absolute_EFS_and_moment_limit'] != LIMIT or p['resources'] != RESOURCES:
        raise ValueError('Original tolerances and declared resource limits must be preserved')
    for c in p['cases']:
        if c['folder'] != str((OUT / c['name']).relative_to(ROOT)):
            raise ValueError('Unexpected case directory')


def adapt_input(text, system, folder):
    """Only a new output path and the explicitly registered Cs k1 -> k2 vary."""
    if system not in SYSTEMS:
        raise ValueError('Unknown material')
    if not Path(folder).resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('All runtime storage must stay in the project')
    changed, count = re.subn(r"(?m)^(\s*outdir\s*=\s*)'[^']*'\s*$",
                             lambda m: m.group(1) + "'" + str(folder / 'scratch') + "'", text)
    if count != 1:
        raise ValueError('Expected exactly one output destination')
    kmesh = re.findall(r'(?m)^K_POINTS automatic\s*\n([^\n]+)', text)
    required = [1, 1, 1, 0, 0, 0] if system == SYSTEMS[0] else [2, 2, 2, 0, 0, 0]
    if len(kmesh) != 1 or list(map(int, kmesh[0].split())) != required:
        raise ValueError('Unexpected source k mesh')
    if system == SYSTEMS[0]:
        changed = changed.replace('K_POINTS automatic\n' + kmesh[0], 'K_POINTS automatic\n2 2 2  0 0 0')
    return changed


def independent_input_check(before, after, system, folder):
    import io
    from ase.io.espresso import read_fortran_namelist
    a, ca = read_fortran_namelist(io.StringIO(before))
    b, cb = read_fortran_namelist(io.StringIO(after))
    a['control']['outdir'] = str(folder / 'scratch')
    if system == SYSTEMS[0]:
        ix = ca.index('K_POINTS automatic') + 1
        if list(map(int, ca[ix].split())) != [1, 1, 1, 0, 0, 0]:
            raise ValueError('Unexpected Cs source mesh')
        ca[ix] = '2 2 2  0 0 0'
    if a != b or ca != cb:
        raise ValueError('An undeclared namelist or physical card changed')
    magnetic = system != SYSTEMS[0]
    assert b['control']['restart_mode'] == 'from_scratch' and b['control']['disk_io'] == 'low'
    assert b['electrons']['conv_thr'] == (1e-18 if magnetic else 1e-10)
    assert b['electrons']['electron_maxstep'] == (600 if magnetic else 200)
    if magnetic:
        assert b['electrons']['startingwfc'] == 'atomic'
    return dict(all_namelists_and_cards_checked=True, kmesh=[2, 2, 2],
                only_changes=['outdir'] + (['Cs k1 -> k2, matched in every new case'] if not magnetic else []))


def process_state(handle):
    p = Path('/proc') / str(handle['pid'])
    try:
        st = (p / 'stat').read_text().split(') ', 1)[1].split()
        cmd = [x.decode() for x in (p / 'cmdline').read_bytes().split(b'\0') if x]
    except FileNotFoundError:
        return dict(live=False, reason='missing_handle')
    return dict(live=st[0] not in ('Z', 'X') and cmd == handle['command']
                and ('start_ticks' not in handle or handle['start_ticks'] == int(st[19])),
                state=st[0], start_ticks=int(st[19]), command=cmd)


def parse_header(raw, case):
    for pattern, want in [(r'Number of MPI processes:\s*(\d+)', case['MPI_ranks']),
                          (r'Threads/MPI process:\s*(\d+)', 1),
                          (r'MPI processes distributed on\s+(\d+)\s+nodes', 1)]:
        values = re.findall(pattern, raw)
        if values != [str(want)]:
            raise ValueError('Unexpected actual process/thread/node count: ' + str(values))
    pools = re.findall(r'K-points division:\s*npool\s*=\s*(\d+)', raw)
    if (case['pools'] > 1 and pools != [str(case['pools'])]) or (case['pools'] == 1 and pools not in ([], ['1'])):
        raise ValueError('Actual pool count differs')
    if 'JOB DONE.' not in raw or re.search(r'Error in routine|convergence NOT achieved|Maximum CPU time exceeded|GPU acceleration is ACTIVE', raw, re.I):
        raise ValueError('Incomplete or invalid CPU calculation')
    return dict(actual_MPI_ranks=case['MPI_ranks'], actual_OMP_threads=1, actual_nodes=1,
                actual_pools=case['pools'], pool_banner=pools)


def trace_summary(rows):
    if not rows or any(v.get('original_flags') != 0 or v.get('used_flags') != 64 for v in rows):
        raise ValueError('Missing or non-ESTIMATE FFTW plan')
    canonical = [{k: v for k, v in row.items() if k not in ('in_alignment_mod64', 'out_alignment_mod64')} for row in rows]
    return dict(outer_plans=len(rows), normalized_sequence_sha256=hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest())


def compare_predictions(a, b, system):
    import numpy as np
    nat = 5 if system == SYSTEMS[0] else 10
    shapes = dict(energy_total_eV=(), forces_eV_per_A=(nat, 3), stress_tension_positive_GPa=(3, 3))
    if nat == 10:
        shapes.update(hubbard_3d_moment_muB=(2,), total_magnetization_muB=())
    if set(a) != set(shapes) or set(b) != set(shapes):
        raise ValueError('Missing, extra or inconsistent prediction fields')
    differences = {}
    for key, shape in shapes.items():
        x, y = np.asarray(a[key]), np.asarray(b[key])
        if x.shape != shape or y.shape != shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Invalid prediction shape or finite values')
        differences[key] = float(abs(x - y).max())
    return dict(differences=differences, passed=all(v <= LIMIT for v in differences.values()))


def verify(p):
    enforce(p)
    for name, digest in p['dependencies_sha256'].items():
        assert sha(ROOT / name) == digest, name
    for name, digest in p['sources_sha256'].items():
        assert sha(ROOT / 'experimental/.original' / name) == digest, name
    for c in p['cases']:
        assert sha(ROOT / c['folder'] / 'input.in') == c['input_sha256'], c['name']


def register():
    import validate_qe_io_fftw_estimate_20261118 as source
    import audit_qe_fftw_full_panel_20261119 as independent
    import qe_phonon_fftw_runtime_20261119 as runtime
    if OUT.exists():
        raise FileExistsError('Registered experiments and partial files are immutable')
    parent = read(BASE / 'protocol.json'); source.verify(parent)
    runtime.require_complete_io_gate(read(BASE / 'completed.json'), read(AUDIT / 'completed.json'))
    old = read(NATIVE / 'completed.json'); mpi = read(MPI_CHECK)
    assert len(old['cases']) == 2 and not old['all_passed']
    assert all(c['exit_code'] == 0 and c['passed_decode'] and not c['comparison']['passed'] for c in old['cases'])
    assert all(c['passed'] for c in mpi['cases']) and [c['ranks'] for c in mpi['cases']] == [4, 8]
    launcher = ROOT / '.physics-packages/qe-7.5/bin/mpirun'
    version = subprocess.check_output([str(launcher), '--version'], text=True)
    assert 'Open MPI) 5.0.11' in version
    for name, digest in mpi['libraries_sha256'].items():
        assert sha(ROOT / name) == digest
    tests = subprocess.run([sys.executable, '-m', 'unittest', TEST_SCRIPT[:-3], '-v'],
                           cwd=ROOT / 'experimental/.original', capture_output=True, text=True)
    assert tests.returncode == 0, tests.stdout + tests.stderr
    dependencies = {**parent['dependencies_sha256'], **mpi['libraries_sha256']}
    for path in [BASE / 'protocol.json', BASE / 'completed.json', AUDIT / 'protocol.json',
                 AUDIT / 'completed.json', NATIVE / 'protocol.json', NATIVE / 'completed.json',
                 NATIVE / 'evidence.zip', MPI_CHECK, launcher, Path(parent['executable'])]:
        dependencies[str(path.relative_to(ROOT))] = sha(path)
    sources = dict(parent['sources_sha256'])
    for name in [Path(__file__).name, RANK_SCRIPT, TEST_SCRIPT,
                 'qe_phonon_fftw_runtime_20261119.py', 'audit_qe_fftw_full_panel_20261119.py']:
        sources[name] = sha(ROOT / 'experimental/.original' / name)
    cases = case_matrix(); fixture_checks = {}
    for system in SYSTEMS:
        folder = BASE / system / 'low'
        atoms, profile, text, identity, level = source.make_input(system, 'low', folder)
        assert text == (folder / 'input.in').read_text()
        replay = independent.decode(folder, system, 'low')
        fixture_checks[system] = dict(source_SCF_independently_replayed=True,
                                     source_iterations=replay['iterations'], source_scf_error_Ry=replay['scf_error_Ry'])
        for name in ['input.in', 'pw.out', 'plans.jsonl', 'scratch/reference.save/data-file-schema.xml']:
            path = folder / name; dependencies[str(path.relative_to(ROOT))] = sha(path)
        meta_path = source.io.original.PSEUDO / ('SSSP_1.3.0_' + profile['functional'] + '_efficiency.json')
        meta = read(meta_path); dependencies[str(meta_path.relative_to(ROOT))] = sha(meta_path)
        for element in set(atoms.get_chemical_symbols()):
            path = source.io.original.PSEUDO / profile['functional'] / meta[element]['filename']
            assert hashlib.md5(path.read_bytes()).hexdigest() == meta[element]['md5']
            dependencies[str(path.relative_to(ROOT))] = sha(path)
        for c in [x for x in cases if x['system'] == system]:
            dest = OUT / c['name']; prepared = adapt_input(text, system, dest)
            c.update(folder=str(dest.relative_to(ROOT)), input_sha256=hashlib.sha256(prepared.encode()).hexdigest(),
                     profile=profile, identity=identity, prepared_input=prepared,
                     input_audit=independent_input_check(text, prepared, system, dest))
    p = dict(at_utc=now(), cases=cases, comparisons=pair_matrix(cases),
             absolute_EFS_and_moment_limit=LIMIT, resources=RESOURCES,
             executable=parent['executable'], executable_sha256=parent['executable_sha256'],
             mpi_launcher=str(launcher), mpi_launcher_sha256=sha(launcher), mpi_version=version,
             fftw_interposer=parent['fftw_interposer'],
             runtime_environment=mpi['runtime'], dependencies_sha256=dependencies,
             sources_sha256=sources, source_fixture_checks=fixture_checks,
             scope='24 new small-fixture SCFs and all 84 pairwise comparisons. Fixed FFTW ESTIMATE, '
                   'one thread per rank, same-node MPI/pool layouts (1,1),(2,1),(2,2),(4,2). '
                   'Original 1e-7 E/F/S and printed-moment thresholds retained. Cs uses a new matched '
                   'k2 control in all eight cases; its old k1 output is not a parity control. '
                   'Original native-FFTW failures retained. This is a numerical parallelism diagnostic, '
                   'not independent physical convergence, large-cell capacity verification or production authorization.',
             failure_policy='Retain failed cases and unavailable pairs. Continue the remaining independent cases; no retries.',
             timing_scope='Shared host, different CPU counts and SCF iteration histories; elapsed time is not a controlled speedup measurement.')
    enforce(p)
    OUT.mkdir()
    for c in cases:
        folder = ROOT / c['folder']; folder.mkdir()
        for name in ['scratch', 'tmp', 'cache']:
            (folder / name).mkdir()
        (folder / 'input.in').write_text(c.pop('prepared_input'))
    (OUT / 'tests.txt').write_text(tests.stdout + tests.stderr)
    dump(OUT / 'protocol.json', p); verify(p)
    print(json.dumps(dict(registered=True, cases=24, comparisons=84, protocol_sha256=sha(OUT / 'protocol.json'))))


def launcher_environment(p, folder):
    env = dict(os.environ)
    for key in ['LD_PRELOAD', 'ATOMLENS_FFTW_LOG', 'ATOMLENS_FFTW_MODE', 'ATOMLENS_QE_EIGEN_FLOOR']:
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               OMPI_ALLOW_RUN_AS_ROOT='1', OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1',
               PRTE_ALLOW_RUN_AS_ROOT='1', PRTE_ALLOW_RUN_AS_ROOT_CONFIRM='1',
               HWLOC_COMPONENTS=p['runtime_environment']['HWLOC_COMPONENTS'],
               PATH=p['runtime_environment']['PATH_prefix'] + os.pathsep + env.get('PATH', ''),
               LD_LIBRARY_PATH=p['runtime_environment']['LD_LIBRARY_PATH_prefix'] + os.pathsep + env.get('LD_LIBRARY_PATH', ''),
               TMPDIR=str(folder / 'tmp'), XDG_CACHE_HOME=str(folder / 'cache'))
    return env


def decode(case, p):
    import validate_qe_io_fftw_estimate_20261118 as source
    folder = ROOT / case['folder']; system = case['system']
    atoms, profile, before, identity, _ = source.make_input(system, 'low', BASE / system / 'low')
    assert adapt_input(before, system, folder) == (folder / 'input.in').read_text()
    raw = (folder / 'pw.out').read_text(); header = parse_header(raw, case)
    value = source.io.decode(folder, atoms, profile, identity)
    root = ET.parse(folder / 'scratch/reference.save/data-file-schema.xml').getroot()
    assert root.attrib['Units'] == 'Hartree atomic units'
    conv = root.find('output/convergence_info/scf_conv'); magnetic = system != SYSTEMS[0]
    residual = 2 * float(conv.findtext('scf_error')); threshold = 1e-18 if magnetic else 1e-10
    assert conv.findtext('convergence_achieved').strip() == 'true' and 0 <= residual <= threshold
    if magnetic:
        starts = re.findall(r'^\s*Starting wfcs are\s+(\d+)\s+(.+)$', raw, re.M)
        bands = re.findall(r'number of Kohn-Sham states\s*=\s*(\d+)', raw)
        assert len(starts) == len(bands) == 1 and starts[0][1].strip() == 'atomic wfcs'
        assert int(starts[0][0]) == {'SrMnO3': 76, 'LaMnO3': 114}[system] and int(starts[0][0]) >= int(bands[0])
    pred = dict(value['prediction'])
    if magnetic:
        for key in ['hubbard_3d_moment_muB', 'total_magnetization_muB']:
            pred[key] = value['magnetic_audit'][key]
    compare_predictions(pred, pred, system)
    ranks = []
    for rank in range(case['MPI_ranks']):
        receipt_path = folder / f'rank_{rank:03d}.json'; receipt = read(receipt_path)
        trace = folder / f'plans_rank{rank:03d}.jsonl'
        assert receipt['rank'] == rank and receipt['size'] == case['MPI_ranks']
        assert receipt['protocol_sha256'] == sha(OUT / 'protocol.json')
        assert receipt['input_sha256'] == case['input_sha256']
        assert receipt['environment']['ATOMLENS_FFTW_LOG'] == str(trace)
        assert receipt['environment']['LD_PRELOAD'] == p['fftw_interposer']
        assert receipt['environment']['OMP_NUM_THREADS'] == '1'
        assert not process_state(dict(pid=receipt['pid'], start_ticks=receipt['start_ticks'], command=receipt['qe_command']))['live']
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        ranks.append(dict(rank=rank, pid=receipt['pid'], receipt_sha256=sha(receipt_path), trace_sha256=sha(trace), **trace_summary(rows)))
    assert len(list(folder.glob('rank_*.json'))) == len(list(folder.glob('plans_rank*.jsonl'))) == case['MPI_ranks']
    assert len({r['pid'] for r in ranks}) == case['MPI_ranks']
    return dict(prediction=pred, physics_decode=value, runtime=header, per_rank_FFTW=ranks,
                residual_Ry=residual, iterations=int(conv.findtext('n_scf_steps')))


def summarize(p, rows):
    comparisons = []
    for pair in p['comparisons']:
        a, b = rows.get(pair['left']), rows.get(pair['right'])
        if a is None or b is None:
            comparisons.append(dict(pair, available=False, state='pending'))
        elif not a['passed_decode'] or not b['passed_decode']:
            comparisons.append(dict(pair, available=False, state='failed_case', passed=False))
        else:
            comparisons.append(dict(pair, available=True, state='compared',
                                    **compare_predictions(a['decoded']['prediction'], b['decoded']['prediction'], pair['system'])))
    complete = len(rows) == 24
    return dict(at_utc=now(), completed_cases=len(rows), expected_cases=24,
                decoded_cases=sum(v['passed_decode'] for v in rows.values()),
                expected_comparisons=84, comparisons=comparisons, complete=complete,
                passed=complete and all(v['passed_decode'] for v in rows.values())
                and all(v.get('passed', False) for v in comparisons),
                protocol_sha256=sha(OUT / 'protocol.json'), scope=p['scope'])


def archive(p):
    files = [OUT / n for n in ['protocol.json', 'launch.json', 'tests.txt', 'completed.json']]
    files += [ROOT / 'experimental/.original' / n for n in p['sources_sha256']]
    files += [ROOT / n for n in p['dependencies_sha256'] if Path(n).suffix in ('.json', '.in')]
    for case in p['cases']:
        folder = ROOT / case['folder']
        files += [folder / n for n in ['input.in', 'pw.out', 'process.json', 'completed.json', 'scratch/reference.save/data-file-schema.xml'] if (folder / n).exists()]
        files += list(folder.glob('rank_*.json')) + list(folder.glob('plans_rank*.jsonl'))
    with zipfile.ZipFile(OUT / 'evidence.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for f in dict.fromkeys(files):
            name = str(f.relative_to(ROOT)); z.write(f, name); manifest[name] = sha(f)
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    dump(OUT / 'archive_receipt.json', dict(at_utc=now(), sha256=sha(OUT / 'evidence.zip'), members=len(manifest)))


def run():
    p = read(OUT / 'protocol.json'); verify(p); rows = {}
    for case in p['cases']:
        verify(p); folder = ROOT / case['folder']
        if (folder / 'pw.out').exists():
            raise FileExistsError('Partial output retained; no implicit restart')
        available = int(re.search(r'^MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text(), re.M).group(1)) / 1024**2
        if available < RESOURCES['minimum_available_memory_GiB']:
            raise RuntimeError('Insufficient currently available memory; no new SCF launched')
        command = [p['mpi_launcher'], '--bind-to', 'none', '--map-by', 'slot', '-np', str(case['MPI_ranks']),
                   sys.executable, str(ROOT / 'experimental/.original' / RANK_SCRIPT), str(OUT / 'protocol.json'), case['name']]
        started = time.monotonic()
        with (folder / 'pw.out').open('xb') as stream:
            child = subprocess.Popen(command, cwd=folder, env=launcher_environment(p, folder),
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            handle = dict(pid=child.pid, command=command, at_utc=now(), worker_pid=os.getpid())
            state = process_state(handle)
            if state.get('start_ticks') is not None:
                handle['start_ticks'] = state['start_ticks']
            dump(folder / 'process.json', handle)
            dump(OUT / 'status.json', dict(at_utc=now(), phase='SCF', case=case['name'], worker_pid=os.getpid(), child=handle, completed_cases=len(rows)))
            code = child.wait()
        result = dict(at_utc=now(), case=case['name'], exit_code=code, elapsed_seconds=time.monotonic() - started,
                      artifacts_sha256={str(f.relative_to(folder)): sha(f) for f in [folder / 'input.in', folder / 'pw.out', folder / 'scratch/reference.save/data-file-schema.xml'] if f.exists()})
        try:
            assert code == 0, 'MPI/QE exited with ' + str(code)
            result.update(passed_decode=True, decoded=decode(case, p))
        except Exception as error:
            result.update(passed_decode=False, error=repr(error))
        dump(folder / 'completed.json', result); rows[case['name']] = result
        dump(OUT / 'progress.json', summarize(p, rows))
    verify(p)
    completed = summarize(p, rows); completed['cases'] = rows
    dump(OUT / 'completed.json', completed); archive(p)
    dump(OUT / 'status.json', dict(at_utc=now(), phase='complete', worker_pid=os.getpid(), passed=completed['passed']))


def launch():
    verify(read(OUT / 'protocol.json'))
    if (OUT / 'launch.json').exists():
        raise FileExistsError('Already launched; inspect actual handles instead of restarting')
    command = [sys.executable, str(Path(__file__).resolve()), '--run']
    with (OUT / 'worker.log').open('xb') as stream:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    handle = dict(pid=child.pid, command=command, at_utc=now())
    state = process_state(handle); assert state['live']; handle['start_ticks'] = state['start_ticks']
    dump(OUT / 'launch.json', handle); print(json.dumps(handle))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); group = parser.add_mutually_exclusive_group(required=True)
    for action in ['register', 'launch', 'run']:
        group.add_argument('--' + action, action='store_true')
    args = parser.parse_args()
    try:
        if args.register: register()
        elif args.launch: launch()
        else: run()
    except Exception as exc:
        if args.run and OUT.exists():
            dump(OUT / 'failure.json', dict(at_utc=now(), error=repr(exc), worker_pid=os.getpid()))
        raise
