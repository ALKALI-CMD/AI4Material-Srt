"""Check CPU k-point-pool parallelism against the frozen strict Sr10 result."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
import diagnose_qe_tight18_20261118 as strict

ROOT, io, core = strict.ROOT, strict.io, strict.core
OUT = ROOT / 'results/qe_mpi_pool_diagnostic_20261118_v2'
RUNTIME = ROOT / 'results/qe_mpi_runtime_preflight_20261118_v5/completed.json'
PRIOR = ROOT / 'results/qe_mpi_pool_diagnostic_20261118'
BASE = strict.OUT / 'CPU_atomic_1e-18'
read, dump, sha, now = strict.read, strict.dump, strict.sha, strict.now


def make_input(folder):
    atoms, profile, text, identity, level = io.inputs('SrMnO3', 'low', folder)
    return atoms, profile, strict.make_input(text, 'atomic', '1e-18'), identity, level


def verify(p):
    for name,h in p['runtime_libraries_sha256'].items():
        assert sha(ROOT/name)==h, name
    for name, h in p['dependencies_sha256'].items():
        assert sha(ROOT / name) == h, name
    for name, h in p['sources_sha256'].items():
        assert sha(ROOT / 'experimental/.original' / name) == h, name
    assert sha(Path(p['executable'])) == p['executable_sha256']
    assert sha(Path(p['mpi_launcher'])) == p['mpi_launcher_sha256']
    for case in p['cases']:
        assert sha(ROOT / case['folder'] / 'input.in') == case['input_sha256']


def register():
    assert not OUT.exists()
    parent = read(strict.OUT / 'protocol.json')
    strict.verify(parent)
    done = read(BASE / 'completed.json')
    assert done['passed_decode']
    reference_text = (BASE / 'input.in').read_text()
    raw = (BASE / 'pw.out').read_text()
    assert re.findall(r'number of k points\s*=\s*(\d+)', raw) == ['8']
    assert '76 atomic wfcs' in raw and 'convergence NOT achieved' not in raw
    binary = ROOT / '.physics-packages/qe-7.5/bin/pw.x'
    launcher = ROOT / '.physics-packages/qe-7.5/bin/mpirun'
    mpi_version = subprocess.check_output([str(launcher), '--version'], text=True)
    assert 'Open MPI) 5.0.11' in mpi_version
    runtime = read(RUNTIME)
    assert all(c['passed'] for c in runtime['cases']) and [c['ranks'] for c in runtime['cases']] == [4,8]
    previous = read(PRIOR / 'completed.json')
    assert not previous['all_passed'] and all(c['exit_code']==134 for c in previous['cases'])
    dependencies = [strict.OUT / 'protocol.json', BASE / 'completed.json', RUNTIME, PRIOR / 'protocol.json', PRIOR / 'completed.json', PRIOR / 'evidence.zip']
    for name, h in done['artifacts_sha256'].items():
        assert sha(BASE / name) == h
        dependencies.append(BASE / name)
    cases = []
    for ranks in [4, 8]:
        folder = OUT / f'ranks{ranks}_pools{ranks}_threads1'
        atoms, profile, text, identity, level = make_input(folder)
        normalize = lambda t: re.sub(r"outdir\s*=\s*'[^']*'", 'outdir=PLACEHOLDER', t)
        assert normalize(text) == normalize(reference_text)
        cases.append(dict(name=folder.name, folder=str(folder.relative_to(ROOT)),
                          MPI_ranks=ranks, k_point_pools=ranks, OMP_threads=1, text=text))
    OUT.mkdir()
    for case in cases:
        folder = ROOT / case['folder']
        folder.mkdir()
        for name in ['scratch', 'tmp', 'cache']:
            (folder / name).mkdir()
        (folder / 'input.in').write_text(case.pop('text'))
        case['input_sha256'] = sha(folder / 'input.in')
    sources = list(parent['source_sha256']) + [Path(__file__).name]
    p = dict(at_utc=now(), cases=cases, executable=str(binary), executable_sha256=sha(binary),
             mpi_launcher=str(launcher), mpi_launcher_sha256=sha(launcher), mpi_version=mpi_version,
             runtime_environment=runtime['runtime'], runtime_libraries_sha256=runtime['libraries_sha256'],
             recovery='Prior system MPI 4.1.2 launcher crashed against bundled MPI 5.0.11 libraries. Bundled launcher also crashed while exporting hardware topology. Actual x86 CPUID discovery passed 4/8-rank integer communication probes. Freeze this runtime correction in a new experiment; prior failures retained. No solver patch, simulated topology, or numerical-threshold change.',
             dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in dict.fromkeys(dependencies)},
             sources_sha256={n:sha(ROOT/'experimental/.original'/n) for n in dict.fromkeys(sources)},
             baseline=str(BASE.relative_to(ROOT)), unchanged_absolute_EFS_and_moment_limit=1e-7,
             resources=dict(sequential_workers=1, maximum_CPU_threads=8, GPUs=0),
             official_parallelism_documentation='https://www.quantum-espresso.org/Doc/user_guide/node20.html',
             scope='Two new independent-start SCFs on the existing nonstationary Sr10 fixture. '
                   'Same unmodified CPU binary, atomic initializer, 1e-18 Ry convergence, input '
                   'Hamiltonian, geometry, k mesh and 600-iteration budget. Only MPI process/pool '
                   'layout and output directory differ. Original 1e-7 E/F/S/moment limits unchanged. '
                   'Passing is a fixture-level parallelism check, not production permission or '
                   'physical convergence. Existing live SCFs are not interrupted or restarted.',
             timing_scope='Record wall time and SCF iterations, but baseline used one CPU thread '
                          'and measurements share a host with other live jobs. Not a controlled '
                          'same-resource speedup or large-system performance claim.',
             failure_policy='Retain each failed output; continue the second independent case. No retry.')
    dump(OUT / 'protocol.json', p)
    verify(p)
    print(json.dumps(dict(registered=True, cases=2, protocol_sha256=sha(OUT/'protocol.json'))))


def run():
    p = read(OUT / 'protocol.json'); verify(p)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMPI_ALLOW_RUN_AS_ROOT='1', OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1',
               PRTE_ALLOW_RUN_AS_ROOT='1', PRTE_ALLOW_RUN_AS_ROOT_CONFIRM='1',
               HWLOC_COMPONENTS=p['runtime_environment']['HWLOC_COMPONENTS'],
               PATH=p['runtime_environment']['PATH_prefix']+os.pathsep+os.environ.get('PATH',''),
               LD_LIBRARY_PATH=p['runtime_environment']['LD_LIBRARY_PATH_prefix']+os.pathsep+os.environ.get('LD_LIBRARY_PATH',''))
    results = []
    files = [Path(__file__), OUT/'protocol.json', OUT/'launch.json']
    baseline = read(BASE/'completed.json')
    for case in p['cases']:
        verify(p)
        folder = ROOT / case['folder']
        assert not (folder/'pw.out').exists()
        atoms, profile, text, identity, level = make_input(folder)
        assert text == (folder/'input.in').read_text()
        env.update(TMPDIR=str(folder/'tmp'), XDG_CACHE_HOME=str(folder/'cache'))
        command = [p['mpi_launcher'], '--bind-to', 'none', '--map-by', 'slot',
                   '-np', str(case['MPI_ranks']), p['executable'],
                   '-nk', str(case['k_point_pools']), '-in', str(folder/'input.in')]
        start = time.monotonic()
        with (folder/'pw.out').open('xb') as stream:
            child = subprocess.Popen(command, cwd=folder, env=env, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT)
            dump(folder/'process.json', dict(pid=child.pid, worker_pid=os.getpid(), command=command, at_utc=now()))
            dump(OUT/'status.json', dict(phase='SCF', case=case['name'], pid=os.getpid(), child_pid=child.pid, at_utc=now()))
            code = child.wait()
        result = dict(case=case, exit_code=code, elapsed_seconds=time.monotonic()-start, at_utc=now())
        result['artifacts_sha256'] = {n:sha(folder/n) for n in ['input.in','pw.out','scratch/reference.save/data-file-schema.xml'] if (folder/n).exists()}
        try:
            assert code == 0
            raw = (folder/'pw.out').read_text()
            assert int(re.search(r'Number of MPI processes:\s*(\d+)', raw).group(1)) == case['MPI_ranks']
            assert int(re.search(r'Threads/MPI process:\s*(\d+)', raw).group(1)) == 1
            # Keep the exact pool banner as evidence; independently parse the declared count.
            pools = re.search(r'K-points division:\s*npool\s*=\s*(\d+)', raw)
            assert pools is not None and int(pools.group(1)) == case['k_point_pools']
            assert '76 atomic wfcs' in raw
            decoded = io.decode(folder, atoms, profile, identity)
            conv = ET.parse(folder/'scratch/reference.save/data-file-schema.xml').getroot().find('output/convergence_info/scf_conv')
            assert conv.find('convergence_achieved').text.strip() == 'true'
            residual = 2*float(conv.find('scf_error').text)
            assert residual <= 1e-18
            comparison = core.compare(baseline['decoded'], decoded, p['unchanged_absolute_EFS_and_moment_limit'])
            result.update(decoded=decoded, passed_decode=True, comparison=comparison,
                          residual_Ry=residual, iterations=int(conv.find('n_scf_steps').text))
        except Exception as exc:
            result.update(passed_decode=False, error=repr(exc))
        dump(folder/'completed.json', result); results.append(result)
        files += [folder/n for n in ['input.in','pw.out','process.json','completed.json','scratch/reference.save/data-file-schema.xml'] if (folder/n).exists()]
    verify(p)
    result = dict(at_utc=now(), protocol_sha256=sha(OUT/'protocol.json'), cases=results,
                  baseline_completion_sha256=sha(BASE/'completed.json'),
                  all_passed=all(x.get('passed_decode',False) and x['comparison']['passed'] for x in results),
                  scope=p['scope'], timing_scope=p['timing_scope'])
    dump(OUT/'completed.json', result); files.append(OUT/'completed.json')
    files += [ROOT/n for n in p['dependencies_sha256']]
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        hashes = {}
        for f in dict.fromkeys(files):
            name = str(f.relative_to(ROOT)); z.write(f,name); hashes[name]=sha(f)
        z.writestr('manifest.json', json.dumps(hashes,indent=2))
    dump(OUT/'status.json',dict(phase='complete',at_utc=now(),pid=os.getpid(),all_passed=result['all_passed'],archive_sha256=sha(OUT/'evidence.zip')))


def launch():
    verify(read(OUT/'protocol.json')); assert not (OUT/'launch.json').exists()
    command = [sys.executable, str(Path(__file__).resolve()), '--run']
    with (OUT/'worker.log').open('xb') as stream:
        child = subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    receipt = dict(pid=child.pid,command=command,at_utc=now())
    dump(OUT/'launch.json',receipt); print(json.dumps(receipt))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true');group.add_argument('--launch',action='store_true');group.add_argument('--run',action='store_true')
    args=parser.parse_args()
    try:
        if args.register: register()
        elif args.launch: launch()
        else: run()
    except Exception as exc:
        if OUT.exists():dump(OUT/'failure.json',dict(at_utc=now(),error=repr(exc)))
        raise
