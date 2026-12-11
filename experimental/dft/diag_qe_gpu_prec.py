"""Four registered Sr GPU SCFs to separate initializer/residual sensitivity.

Wait for the existing six-case capability panel. Preserve every original
threshold and result. This diagnostic does not dispatch production calculations.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import os
import re
import subprocess
import sys
import time

import validate_qe_gpu_parity_20261118_v2 as parity

ROOT, BUILD, io = parity.ROOT, parity.BUILD, parity.io
PARENT = parity.OUT
CPU = ROOT / 'results/qe_initializer_precision_20261118/atomic_1e-14'
OUT = ROOT / 'results/qe_gpu_precision_20261118'
read, dump, sha, now = parity.read, parity.dump, parity.sha, parity.now


def change_input(text, initializer, threshold):
    if initializer not in ['atomic', 'atomic+random'] or threshold not in ['1e-14', '1e-16']:
        raise ValueError('Unregistered setting')
    marker = '&ELECTRONS\n'
    addition = "   startingwfc      = '" + initializer + "'\n"
    if text.count('conv_thr         = 1e-10') != 1 or 'startingwfc' in text or text.count(marker) != 1:
        raise ValueError('Unexpected source input')
    output = text.replace(marker, marker + addition).replace('conv_thr         = 1e-10', 'conv_thr         = ' + threshold)
    assert output.replace(addition, '').replace('conv_thr         = ' + threshold, 'conv_thr         = 1e-10') == text
    return output


def verify(p):
    for name, digest in p['sources_sha256'].items():
        assert sha(ROOT / 'experimental/.original' / name) == digest
    for name, digest in p['dependencies_sha256'].items():
        assert sha(ROOT / name) == digest
    assert sha(Path(read(BUILD / 'completed.json')['executable'])) == p['executable_sha256']
    for case in p['cases']:
        assert sha(ROOT / case['folder'] / 'input.in') == case['input_sha256']


def register():
    build = read(BUILD / 'completed.json')
    assert build['compiled'] and read(ROOT / 'results/qe_gpu_build_verified_20261118/audit.json')['build_verified']
    cpu = read(CPU / 'completed.json')
    assert cpu['passed_decode'] and cpu['exit_code'] == 0 and not cpu['missing_artifacts']
    for name, digest in cpu['artifacts_sha256'].items():
        assert sha(CPU / name) == digest
    # Test the exact physical template, without inventing a new structure.
    _, _, old, _, _ = io.inputs('SrMnO3', 'low', CPU)
    assert change_input(old, 'atomic', '1e-14') == (CPU / 'input.in').read_text()
    for bad_init, bad_thr in [('random', '1e-14'), ('atomic', '1e-18')]:
        try:
            change_input(old, bad_init, bad_thr)
        except ValueError:
            pass
        else:
            raise AssertionError('Unregistered setting accepted')
    OUT.mkdir(exist_ok=False)
    cases = []
    for threshold in ['1e-14', '1e-16']:
        for initializer in ['atomic', 'atomic+random']:
            name = initializer.replace('+', '_') + '_' + threshold
            folder = OUT / name
            folder.mkdir()
            for child in ['scratch', 'tmp', 'cache']:
                (folder / child).mkdir()
            _, _, text, _, _ = io.inputs('SrMnO3', 'low', folder)
            text = change_input(text, initializer, threshold)
            (folder / 'input.in').write_text(text)
            cases.append(dict(name=name, initializer=initializer, conv_thr_Ry=threshold,
                              folder=str(folder.relative_to(ROOT)), input_sha256=sha(folder / 'input.in')))
    sources = list(read(PARENT / 'protocol.json')['source_sha256']) + [Path(__file__).name]
    deps = [PARENT / 'protocol.json', PARENT / 'launch.json', BUILD / 'protocol.json',
            BUILD / 'completed.json', BUILD / 'runtime_environment.json', CPU / 'completed.json',
            CPU.parent / 'protocol.json'] + [CPU / name for name in cpu['artifacts_sha256']]
    protocol = dict(at_utc=now(), cases=cases,
        sources_sha256={name: sha(ROOT / 'experimental/.original' / name) for name in dict.fromkeys(sources)},
        dependencies_sha256={str(path.relative_to(ROOT)): sha(path) for path in deps},
        executable_sha256=build['executable_sha256'], parent_launch=read(PARENT / 'launch.json'),
        absolute_comparison_limit=1e-7,
        resources=dict(CUDA_VISIBLE_DEVICES='0', GPU_uuid='GPU-94dc8bde-aa0c-b79f-cdc2-28a1bfa6385b',
                       minimum_free_MiB=20000, simultaneous_GPU_SCFs=1, OMP_NUM_THREADS=1),
        comparisons='GPU atomic versus atomic+random at each threshold; 1e-14 versus 1e-16 for each initializer; completed CPU atomic 1e-14 versus each GPU atomic result. Report all six comparisons at unchanged E/F/S/moment absolute 1e-7 limits.',
        unchanged='Same Sr10 geometry, pseudopotentials, k2, mixing0.05, 600-step maximum, 86400s maximum, functional/U, magnetic initialization and low-I/O template. Only initial wavefunction choice, tighter SCF threshold and device/build differ as recorded.',
        rationale='The completed CPU atomic 1e-12 to 1e-14 comparison still changes forces/stresses above the strict limit. Initial GPU repeats match but CPU/GPU coarse-SCF comparisons differ. Test tighter residuals before deciding the source of disagreement.',
        scope='Diagnostic only: no lowered comparison thresholds, no overwrite, no production adoption, no exact-DFT accuracy or controlled speedup claim. SCF nonconvergence is retained as a result; no automatic rerun.')
    dump(OUT / 'protocol.json', protocol)
    verify(protocol)
    print(__import__('json').dumps(dict(registered=True, cases=4, protocol_sha256=sha(OUT / 'protocol.json'))))


def run():
    p = read(OUT / 'protocol.json')
    verify(p)
    def status(phase, **extra):
        dump(OUT / 'status.json', dict(phase=phase, pid=os.getpid(), at_utc=now(), **extra))
    try:
        while not (PARENT / 'completed.json').exists():
            actual = parity.process_state(p['parent_launch'])
            if not actual['live']:
                if (PARENT / 'completed.json').exists():
                    break
                raise RuntimeError('Parent terminated without completion; preserve diagnostic inputs')
            status('waiting_for_parent', actual=actual)
            time.sleep(30)
        parent = read(PARENT / 'completed.json')
        assert parent['completed_gpu_cases'] == 6
        build = read(BUILD / 'completed.json')
        binary = Path(build['executable'])
        env = dict(os.environ, **read(BUILD / 'runtime_environment.json'))
        env.update(CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        values, receipts = {}, {}
        for case in p['cases']:
            folder = ROOT / case['folder']
            assert not (folder / 'pw.out').exists()
            atoms, profile, text, identity, _ = io.inputs('SrMnO3', 'low', folder)
            assert change_input(text, case['initializer'], case['conv_thr_Ry']) == (folder / 'input.in').read_text()
            while True:
                hardware = subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'], text=True).strip()
                uuid, free = [v.strip() for v in hardware.split(',')]
                assert uuid == p['resources']['GPU_uuid']
                if int(free) >= p['resources']['minimum_free_MiB']:
                    break
                status('waiting_for_headroom', hardware=hardware)
                time.sleep(30)
            env.update(TMPDIR=str(folder / 'tmp'), XDG_CACHE_HOME=str(folder / 'cache'), CUDA_CACHE_PATH=str(folder / 'cache/cuda'))
            command = [str(binary), '-in', str(folder / 'input.in')]
            status('SCF', case=case['name'])
            started = time.monotonic()
            with (folder / 'pw.out').open('xb') as stream:
                child = subprocess.Popen(command, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
                dump(folder / 'process.json', dict(pid=child.pid, worker_pid=os.getpid(), command=command,
                        at_utc=now(), hardware=hardware, executable_sha256=sha(binary)))
                code = child.wait()
            names = ['input.in', 'pw.out', 'scratch/reference.save/data-file-schema.xml']
            result = dict(at_utc=now(), exit_code=code, elapsed_seconds=time.monotonic()-started,
                          artifacts_sha256={name: sha(folder / name) for name in names if (folder / name).exists()})
            try:
                if code:
                    raise ValueError('QE exit code ' + str(code))
                raw = (folder / 'pw.out').read_text()
                assert re.search(r'GPU acceleration is ACTIVE\.\s+1 visible GPUs', raw)
                decoded = io.decode(folder, atoms, profile, identity)
                starting = re.findall(r'^\s*Starting wfcs are\s+(\d+)\s+(.+)$', raw, re.M)
                assert len(starting) == 1 and ('random' in starting[0][1]) == ('random' in case['initializer'])
                if case['initializer'] == 'atomic':
                    assert int(starting[0][0]) >= int(re.findall(r'number of Kohn-Sham states\s*=\s*(\d+)', raw)[0])
                from xml.etree import ElementTree as ET
                tree = ET.parse(folder / 'scratch/reference.save/data-file-schema.xml').getroot()
                residual = 2 * float(tree.find('output/convergence_info/scf_conv/scf_error').text)
                assert residual <= float(case['conv_thr_Ry'])
                result.update(passed_decode=True, decoded=decoded, residual_Ry=residual,
                              initializer_lines=starting, timing=parity.timing(raw))
                values[case['name']] = decoded
            except Exception as error:
                result.update(passed_decode=False, error=repr(error))
            dump(folder / 'completed.json', result)
            receipts[case['name']] = sha(folder / 'completed.json')
        values['CPU_atomic_1e-14'] = read(CPU / 'completed.json')['decoded']
        pairs = [('atomic_1e-14', 'atomic_random_1e-14'), ('atomic_1e-16', 'atomic_random_1e-16'),
                 ('atomic_1e-14', 'atomic_1e-16'), ('atomic_random_1e-14', 'atomic_random_1e-16'),
                 ('CPU_atomic_1e-14', 'atomic_1e-14'), ('CPU_atomic_1e-14', 'atomic_1e-16')]
        comparisons = []
        for left, right in pairs:
            comparison = parity.compare(values[left], values[right], p['absolute_comparison_limit']) if left in values and right in values else dict(not_comparable='SCF or decode failed')
            comparisons.append(dict(left=left, right=right, **comparison))
        verify(p)
        dump(OUT / 'completed.json', dict(at_utc=now(), cases=4, decoded_GPU_cases=len(values)-1,
            case_completion_sha256=receipts, comparisons=comparisons, protocol_sha256=sha(OUT / 'protocol.json'),
            parent_completion_sha256=sha(PARENT / 'completed.json'), scope=p['scope']))
        status('complete', decoded_GPU_cases=len(values)-1)
    except Exception as error:
        dump(OUT / 'failure.json', dict(at_utc=now(), error=repr(error)))
        status('needs_diagnosis', error=repr(error))
        raise


def launch():
    verify(read(OUT / 'protocol.json'))
    assert not (OUT / 'launch.json').exists()
    command = [sys.executable, str(Path(__file__).resolve()), '--run']
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with (OUT / 'worker.log').open('xb') as stream:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    receipt = dict(pid=child.pid, command=command, at_utc=now())
    dump(OUT / 'launch.json', receipt)
    print(__import__('json').dumps(receipt))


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
