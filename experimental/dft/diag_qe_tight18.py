"""A separate four-SCF extension with CPU/GPU residual controls at 1e-18 Ry."""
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
import zipfile
import validate_qe_gpu_parity_20261118_v2 as core

ROOT, io, BUILD = core.ROOT, core.io, core.BUILD
OUT = ROOT / 'results/qe_tight18_20261118'
AUDIT = ROOT / 'results/qe_precision_panels_audit_20261118/audit.json'
CPU14 = ROOT / 'results/qe_initializer_precision_20261118'
GPU16 = ROOT / 'results/qe_gpu_precision_20261118'
read, dump, sha, now = core.read, core.dump, core.sha, core.now


def make_input(text, initializer, threshold):
    assert initializer in ['atomic', 'atomic+random'] and threshold in ['1e-16', '1e-18']
    marker = '&ELECTRONS\n'
    assert text.count(marker) == 1 and text.count('conv_thr         = 1e-10') == 1 and 'startingwfc' not in text
    addition = "   startingwfc      = '" + initializer + "'\n"
    changed = text.replace(marker, marker + addition).replace('conv_thr         = 1e-10', 'conv_thr         = ' + threshold)
    assert changed.replace(addition, '').replace('conv_thr         = ' + threshold, 'conv_thr         = 1e-10') == text
    return changed


def verify(p):
    for name, digest in p['dependencies_sha256'].items():
        assert sha(ROOT / name) == digest
    for name, digest in p['source_sha256'].items():
        assert sha(ROOT / 'experimental/.original' / name) == digest
    for device, binary in p['binaries'].items():
        assert sha(Path(binary['path'])) == binary['sha256']
    for case in p['cases']:
        assert sha(ROOT / case['folder'] / 'input.in') == case['input_sha256']


def register():
    audit = read(AUDIT)
    assert audit['newly_XML_decoded_cases'] == 8 and audit['comparisons_recomputed'] == 14
    assert read(CPU14 / 'completed.json')['all_new_cases_decoded']
    assert read(GPU16 / 'completed.json')['decoded_GPU_cases'] == 4
    for base in [CPU14, GPU16]:
        assert not core.process_state(read(base / 'launch.json'))['live']
    OUT.mkdir(exist_ok=False)
    specs = [('CPU', 'atomic', '1e-16'), ('CPU', 'atomic', '1e-18'),
             ('GPU', 'atomic', '1e-18'), ('GPU', 'atomic+random', '1e-18')]
    cases = []
    for device, initializer, threshold in specs:
        name = device + '_' + initializer.replace('+', '_') + '_' + threshold
        folder = OUT / name
        folder.mkdir()
        for n in ['scratch', 'tmp', 'cache']:
            (folder / n).mkdir()
        _, _, text, _, _ = io.inputs('SrMnO3', 'low', folder)
        (folder / 'input.in').write_text(make_input(text, initializer, threshold))
        cases.append(dict(name=name, device=device, initializer=initializer, conv_thr_Ry=threshold,
                          folder=str(folder.relative_to(ROOT)), input_sha256=sha(folder / 'input.in')))
    dependencies = [AUDIT, CPU14 / 'protocol.json', CPU14 / 'completed.json', GPU16 / 'protocol.json',
                    GPU16 / 'completed.json', BUILD / 'completed.json', BUILD / 'runtime_environment.json']
    refs = {'CPU_atomic_1e-14': CPU14 / 'atomic_1e-14',
            'GPU_atomic_1e-16': GPU16 / 'atomic_1e-16',
            'GPU_atomic_random_1e-16': GPU16 / 'atomic_random_1e-16'}
    for folder in refs.values():
        done = read(folder / 'completed.json')
        assert done['passed_decode'] and done['exit_code'] == 0
        dependencies.append(folder / 'completed.json')
        for name, digest in done['artifacts_sha256'].items():
            assert sha(folder / name) == digest
            dependencies.append(folder / name)
    sources = list(read(GPU16 / 'protocol.json')['sources_sha256']) + [Path(__file__).name]
    binaries = {'CPU': ROOT / '.physics-packages/qe-7.5/bin/pw.x',
                'GPU': Path(read(BUILD / 'completed.json')['executable'])}
    protocol = dict(at_utc=now(), cases=cases,
        dependencies_sha256={str(f.relative_to(ROOT)): sha(f) for f in dependencies},
        source_sha256={n: sha(ROOT / 'experimental/.original' / n) for n in dict.fromkeys(sources)},
        binaries={name:dict(path=str(path), sha256=sha(path)) for name, path in binaries.items()},
        references={name:str(path.relative_to(ROOT)) for name, path in refs.items()},
        comparison_pairs=[['CPU_atomic_1e-14', 'CPU_atomic_1e-16'], ['CPU_atomic_1e-16', 'CPU_atomic_1e-18'],
            ['GPU_atomic_1e-16', 'GPU_atomic_1e-18'], ['GPU_atomic_random_1e-16', 'GPU_atomic_random_1e-18'],
            ['GPU_atomic_1e-18', 'GPU_atomic_random_1e-18'], ['CPU_atomic_1e-16', 'GPU_atomic_1e-16'],
            ['CPU_atomic_1e-18', 'GPU_atomic_1e-18']],
        absolute_comparison_limit=1e-7,
        resources=dict(CPU_workers=1, GPU_workers=1, GPUs_per_worker=1, GPU_uuid='GPU-94dc8bde-aa0c-b79f-cdc2-28a1bfa6385b',
                       minimum_free_GPU_MiB=20000, OMP_NUM_THREADS_per_SCF=1),
        rationale='GPU cross-initializer force difference at 1e-16 Ry passed the original force limit but stress remained 1.17e-6 GPa. Tighten residuals on both devices and compare like thresholds, without attributing the difference solely to a compiler/device.',
        unchanged='Same Sr10 physical input, k2, mixing0.05, 600 iterations and max_seconds86400. Atomic or atomic+random initial wavefunctions explicitly declared. Each SCF starts from scratch. CPU/GPU executables remain byte-identical to the verified existing builds.',
        scope='Four bounded diagnostic SCFs only; no threshold relaxation, protocol overwrite, automatic retry or production adoption. A plateau or nonconvergence is retained as evidence, not silently treated as a pass.')
    dump(OUT / 'protocol.json', protocol)
    verify(protocol)
    print(json.dumps(dict(registered=True, cases=4, protocol_sha256=sha(OUT / 'protocol.json'))))


def run_device(device):
    p = read(OUT / 'protocol.json')
    verify(p)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if device == 'GPU':
        env.update(read(BUILD / 'runtime_environment.json'))
        env.update(CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    else:
        env['CUDA_VISIBLE_DEVICES'] = ''
    receipts = {}
    for case in [c for c in p['cases'] if c['device'] == device]:
        folder = ROOT / case['folder']
        assert not (folder / 'pw.out').exists()
        atoms, profile, text, identity, _ = io.inputs('SrMnO3', 'low', folder)
        assert make_input(text, case['initializer'], case['conv_thr_Ry']) == (folder / 'input.in').read_text()
        if device == 'GPU':
            while True:
                hardware = subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'], text=True).strip()
                uuid, free = [v.strip() for v in hardware.split(',')]
                assert uuid == p['resources']['GPU_uuid']
                if int(free) >= p['resources']['minimum_free_GPU_MiB']:
                    break
                dump(OUT / (device + '_status.json'), dict(phase='waiting_for_headroom', pid=os.getpid(), at_utc=now(), hardware=hardware))
                time.sleep(30)
        env.update(TMPDIR=str(folder / 'tmp'), XDG_CACHE_HOME=str(folder / 'cache'), CUDA_CACHE_PATH=str(folder / 'cache/cuda'))
        command = [p['binaries'][device]['path'], '-in', str(folder / 'input.in')]
        dump(OUT / (device + '_status.json'), dict(phase='SCF', pid=os.getpid(), at_utc=now(), case=case['name']))
        started = time.monotonic()
        with (folder / 'pw.out').open('xb') as stream:
            child = subprocess.Popen(command, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            dump(folder / 'process.json', dict(pid=child.pid, worker_pid=os.getpid(), command=command, at_utc=now(),
                                             executable_sha256=p['binaries'][device]['sha256']))
            code = child.wait()
        result = dict(at_utc=now(), exit_code=code, elapsed_seconds=time.monotonic()-started,
            artifacts_sha256={n:sha(folder / n) for n in ['input.in', 'pw.out', 'scratch/reference.save/data-file-schema.xml'] if (folder / n).exists()})
        try:
            if code:
                raise ValueError('QE exit code ' + str(code))
            raw = (folder / 'pw.out').read_text()
            if device == 'GPU':
                assert re.search(r'GPU acceleration is ACTIVE\.\s+1 visible GPUs', raw)
            decoded = io.decode(folder, atoms, profile, identity)
            start = re.findall(r'^\s*Starting wfcs are\s+(\d+)\s+(.+)$', raw, re.M)
            assert len(start) == 1 and ('random' in start[0][1]) == ('random' in case['initializer'])
            if case['initializer'] == 'atomic':
                assert int(start[0][0]) >= int(re.findall(r'number of Kohn-Sham states\s*=\s*(\d+)', raw)[0])
            from xml.etree import ElementTree as ET
            tree = ET.parse(folder / 'scratch/reference.save/data-file-schema.xml').getroot()
            residual = 2 * float(tree.find('output/convergence_info/scf_conv/scf_error').text)
            assert residual <= float(case['conv_thr_Ry'])
            result.update(passed_decode=True, decoded=decoded, residual_Ry=residual, timing=core.timing(raw), initializer=start)
        except Exception as error:
            result.update(passed_decode=False, error=repr(error))
        dump(folder / 'completed.json', result)
        receipts[case['name']] = sha(folder / 'completed.json')
    verify(p)
    dump(OUT / (device + '_completed.json'), dict(at_utc=now(), cases=receipts, protocol_sha256=sha(OUT / 'protocol.json')))
    dump(OUT / (device + '_status.json'), dict(phase='complete', pid=os.getpid(), at_utc=now()))


def collect():
    p = read(OUT / 'protocol.json')
    verify(p)
    launch = read(OUT / 'launch.json')
    while not all((OUT / (d + '_completed.json')).exists() for d in ['CPU', 'GPU']):
        actual = {device: core.process_state(receipt) for device, receipt in launch['workers'].items()}
        for device, state in actual.items():
            if not state['live'] and not (OUT / (device + '_completed.json')).exists():
                raise RuntimeError(device + ' worker terminated without completion')
        dump(OUT / 'status.json', dict(phase='collecting', pid=os.getpid(), at_utc=now(), actual=actual))
        time.sleep(30)
    values, references = {}, {}
    for label, folder in p['references'].items():
        values[label] = read(ROOT / folder / 'completed.json')['decoded']
    for case in p['cases']:
        path = ROOT / case['folder'] / 'completed.json'
        assert sha(path) == read(OUT / (case['device'] + '_completed.json'))['cases'][case['name']]
        row = read(path)
        references[case['name']] = sha(path)
        if row['passed_decode']:
            values[case['name']] = row['decoded']
    comparisons = []
    for left, right in p['comparison_pairs']:
        result = core.compare(values[left], values[right], p['absolute_comparison_limit']) if left in values and right in values else dict(not_comparable='At least one SCF/decode failed')
        comparisons.append(dict(left=left, right=right, **result))
    verify(p)
    dump(OUT / 'completed.json', dict(at_utc=now(), cases=4, decoded_new_cases=sum(c['name'] in values for c in p['cases']),
         comparisons=comparisons, case_completion_sha256=references, protocol_sha256=sha(OUT / 'protocol.json'), scope=p['scope']))
    dump(OUT / 'status.json', dict(phase='complete', pid=os.getpid(), at_utc=now()))


def launch():
    verify(read(OUT / 'protocol.json'))
    assert not (OUT / 'launch.json').exists()
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    workers = {}
    for device in ['CPU', 'GPU']:
        command = [sys.executable, str(Path(__file__).resolve()), '--run', device]
        with (OUT / (device + '_worker.log')).open('xb') as stream:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        workers[device] = dict(pid=child.pid, command=command, at_utc=now())
    dump(OUT / 'launch.json', dict(at_utc=now(), workers=workers))
    command = [sys.executable, str(Path(__file__).resolve()), '--collect']
    with (OUT / 'collector.log').open('xb') as stream:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    receipt = dict(pid=child.pid, command=command, at_utc=now())
    dump(OUT / 'collector_launch.json', receipt)
    print(json.dumps(dict(workers=workers, collector=receipt)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register', action='store_true')
    group.add_argument('--launch', action='store_true')
    group.add_argument('--run', choices=['CPU', 'GPU'])
    group.add_argument('--collect', action='store_true')
    args = parser.parse_args()
    if args.register:
        register()
    elif args.launch:
        launch()
    elif args.run:
        run_device(args.run)
    else:
        collect()
