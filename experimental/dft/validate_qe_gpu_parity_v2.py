"""Registered six-run GPU capability/parity panel, independent of production.

Keep the previously converged CPU fixtures and their original absolute limits.
The known coarse-SCF/initializer uncertainty is retained as a confounder; this
panel cannot by itself authorize production or establish a hardware speedup.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import validate_qe_phonon_io_v4 as io

ROOT = io.ROOT
FAILED = ROOT/'results/qe_gpu_parity_20261118'
OUT = ROOT/'results/qe_gpu_parity_20261118_v2'
BUILD = ROOT/'.physics-packages/qe_gpu_build_20261118_v2'
SYSTEMS = ['CsPbI3_black', 'SrMnO3', 'LaMnO3']
read = io.workflow.read
dump = io.workflow.dump
sha = io.workflow.sha
now = io.workflow.now


def normalized_input(text):
    pattern = r"(?m)^(\s*outdir\s*=\s*)'[^']+'"
    if len(re.findall(pattern, text)) != 1:
        raise ValueError('Expected exactly one outdir')
    return re.sub(pattern, r"\1'OUTDIR'", text)


def elapsed_seconds(value):
    """QE prints optional day/hour/minute prefixes, e.g. 11m 6.26s."""
    tokens = re.findall(r'(\d+(?:\.\d+)?)\s*([dhms])', value)
    rest = re.sub(r'\d+(?:\.\d+)?\s*[dhms]', '', value).strip()
    if not tokens or rest:
        raise ValueError('Unrecognized timing '+value)
    weights = dict(d=86400, h=3600, m=60, s=1)
    return sum(float(n)*weights[u] for n, u in tokens)


def timing(text):
    matches = re.findall(r'^\s*PWSCF\s*:\s*(.*?)\s+CPU\s+(.*?)\s+WALL\s*$', text, re.M)
    if len(matches) != 1:
        raise ValueError('Missing or ambiguous final PWSCF timing')
    cpu, wall = matches[0]
    return dict(reported_CPU_seconds=elapsed_seconds(cpu), reported_wall_seconds=elapsed_seconds(wall))


def compare(a, b, limit):
    differences = {}
    for key in ['energy_total_eV', 'forces_eV_per_A', 'stress_tension_positive_GPa']:
        x, y = np.asarray(a['prediction'][key]), np.asarray(b['prediction'][key])
        if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Invalid prediction shape or values')
        differences[key] = float(abs(x-y).max())
    ma, mb = a['magnetic_audit'], b['magnetic_audit']
    if not ma['passed'] or not mb['passed'] or ma['applicable'] != mb['applicable']:
        raise ValueError('Incompatible magnetic identities')
    if ma['applicable']:
        if ma['atom_indices_zero_based'] != mb['atom_indices_zero_based']:
            raise ValueError('Different magnetic atom indices')
        for key in ['hubbard_3d_moment_muB', 'total_magnetization_muB']:
            x, y = np.asarray(ma[key]), np.asarray(mb[key])
            if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError('Invalid magnetic values')
            differences[key] = float(abs(x-y).max())
    return dict(differences=differences, passed=all(v <= limit for v in differences.values()))


def process_state(receipt):
    proc = Path('/proc')/str(receipt['pid'])
    try:
        command = [v.decode() for v in (proc/'cmdline').read_bytes().split(b'\0') if v]
        state = (proc/'stat').read_text().split(') ', 1)[1].split()[0]
    except FileNotFoundError:
        return dict(live=False, reason='missing_handle')
    return dict(live=state != 'Z' and command == receipt['command'], state=state, command=command)


def verify(p):
    assert sha(BUILD/'protocol.json') == p['build_protocol_sha256']
    assert sha(io.OUT/'protocol.json') == p['CPU_protocol_sha256']
    for name, digest in p['source_sha256'].items():
        assert sha(Path(__file__).with_name(name)) == digest, name
    for system, ref in p['CPU_references'].items():
        assert sha(ROOT/ref['receipt']) == ref['receipt_sha256']
        for name, digest in ref['artifacts_sha256'].items():
            assert sha(ROOT/ref['base']/name) == digest
    for case in p['cases']:
        assert sha(ROOT/case['base']/'input.in') == case['input_sha256']


def register():
    cpu_protocol = read(io.OUT/'protocol.json')
    io.verify(cpu_protocol)
    build = read(BUILD/'protocol.json')
    assert build['build_parallelism'] == 2
    OUT.mkdir(exist_ok=False)
    references, cases = {}, []
    for system in SYSTEMS:
        receipt = io.OUT/(system+'__low_decoded.json')
        ref = read(receipt)
        assert ref['passed']
        base = ROOT/ref['base']
        for name, digest in ref['artifacts_sha256'].items():
            assert sha(base/name) == digest
        atoms, profile, original, identity, level = io.inputs(system, 'low', base)
        assert (base/'input.in').read_text() == original
        io.decode(base, atoms, profile, identity)
        references[system] = dict(receipt=str(receipt.relative_to(ROOT)), receipt_sha256=sha(receipt),
            base=ref['base'], artifacts_sha256=ref['artifacts_sha256'],
            historical_timing=timing((base/'pw.out').read_text()))
        for repeat in range(2):
            new = OUT/system/('gpu_repeat'+str(repeat))
            new.mkdir(parents=True); (new/'scratch').mkdir(); (new/'tmp').mkdir(); (new/'cache').mkdir()
            _, _, text, new_identity, new_level = io.inputs(system, 'low', new)
            assert identity == new_identity and level == new_level
            assert normalized_input(text) == normalized_input(original)
            (new/'input.in').write_text(text)
            cases.append(dict(system=system, repeat=repeat, base=str(new.relative_to(ROOT)),
                input_sha256=sha(new/'input.in'), CPU_input_sha256=sha(base/'input.in'),
                only_input_change='outdir', level=level))
    sources = list(cpu_protocol['source_sha256'])+[Path(__file__).name]
    protocol = dict(at_utc=now(), cases=cases, CPU_references=references,
        source_sha256={name:sha(Path(__file__).with_name(name)) for name in sources},
        CPU_protocol_sha256=sha(io.OUT/'protocol.json'), build_protocol_sha256=sha(BUILD/'protocol.json'),
        build_launch=read(BUILD/'launch.json'), absolute_parity_limit=cpu_protocol['absolute_parity_limit'],
        resources=dict(visible_gpu='0', expected_uuid='GPU-94dc8bde-aa0c-b79f-cdc2-28a1bfa6385b',
                       minimum_free_MiB=20000, OMP_NUM_THREADS=1, mpi_ranks=1, simultaneous_SCFs=1),
        comparisons='CPU versus each GPU repeat and GPU repeat 0 versus 1 for each material, nine comparisons. All E/F/S and applicable signed Hubbard moments use unchanged absolute 1e-7 limits.',
        controls='Reuse converged CPU low-I/O fixtures with identical physical/numerical input except outdir. Each GPU SCF starts from scratch. Record the GPU activation banner, magnetic identity, XML/text/ASE serialization, residual, timing and executable identity.',
        limitations='Magnetic CPU fixtures already failed some original repeated-output limits. Coarse SCF and default randomized wavefunctions can confound compiler/device differences. Neither a pass nor a failure establishes exact-DFT accuracy. Historical CPU and current shared-GPU timings are descriptive, not a controlled speed benchmark.',
        scope='Initial GPU capability and strict output comparison only. No production adoption, failed-protocol replacement, physical input change, or automatic downstream dispatch.')
    previous=read(FAILED/'status.json')
    assert previous['phase']=='needs_diagnosis' and 'Build terminated' in previous['error']
    assert not process_state(read(FAILED/'launch.json'))['live']
    assert not list(FAILED.rglob('pw.out'))
    protocol['recovery']=dict(previous_protocol_sha256=sha(FAILED/'protocol.json'),previous_status_sha256=sha(FAILED/'status.json'),
        change='Previous dependency build terminated before any GPU SCF. This separate panel points to the archive-based build recovery; all six physical inputs, repeats, and absolute comparison limits are unchanged.')
    dump(OUT/'protocol.json', protocol); verify(protocol)
    print(json.dumps(dict(registered=True, new_SCFs=6, protocol_sha256=sha(OUT/'protocol.json'))))


def run():
    p = read(OUT/'protocol.json'); verify(p)
    def status(phase, **extra):
        dump(OUT/'status.json', dict(phase=phase, worker_pid=os.getpid(), at_utc=now(), **extra))
    try:
        while not (BUILD/'completed.json').exists():
            state = process_state(p['build_launch'])
            if not state['live']:
                if (BUILD/'completed.json').exists(): break
                raise RuntimeError('Build terminated without validated completion; do not restart')
            status('waiting_for_build', actual=state); time.sleep(30)
        done = read(BUILD/'completed.json')
        assert done['compiled'] and done['protocol_sha256'] == p['build_protocol_sha256']
        binary = Path(done['executable'])
        assert sha(binary) == done['executable_sha256']
        assert sha(BUILD/'runtime_environment.json') == done['runtime_environment_sha256']
        env = dict(os.environ, **read(BUILD/'runtime_environment.json'))
        env.update(CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        gpu_results, receipts = {}, {}
        for case in p['cases']:
            base = ROOT/case['base']; system, repeat = case['system'], case['repeat']
            assert not (base/'pw.out').exists(), 'Preserve any prior output; no automatic rerun'
            atoms, profile, text, identity, _ = io.inputs(system, 'low', base)
            assert text == (base/'input.in').read_text()
            while True:
                hardware = subprocess.check_output(['nvidia-smi', '--id=0',
                    '--query-gpu=uuid,name,driver_version,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True).strip()
                fields = [v.strip() for v in hardware.split(',')]
                assert fields[0] == p['resources']['expected_uuid']
                if int(fields[3]) >= p['resources']['minimum_free_MiB']: break
                status('waiting_for_GPU_headroom', hardware=hardware); time.sleep(30)
            env.update(TMPDIR=str(base/'tmp'), XDG_CACHE_HOME=str(base/'cache'), CUDA_CACHE_PATH=str(base/'cache/cuda'))
            command = [str(binary), '-in', str(base/'input.in')]
            status('SCF', system=system, repeat=repeat)
            started = time.monotonic()
            with (base/'pw.out').open('xb') as log:
                child = subprocess.Popen(command, cwd=base, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                dump(base/'process.json', dict(pid=child.pid, command=command, at_utc=now(), worker_pid=os.getpid(),
                    executable_sha256=sha(binary), build_completion_sha256=sha(BUILD/'completed.json'), hardware=hardware,
                    environment={key:env[key] for key in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NVHPC_CUDA_HOME','LD_LIBRARY_PATH','TMPDIR','CUDA_CACHE_PATH']}))
                code = child.wait()
            result = dict(exit_code=code, elapsed_wall_seconds=time.monotonic()-started, at_utc=now(),
                          artifacts_sha256={name:sha(base/name) for name in ['input.in','pw.out','scratch/reference.save/data-file-schema.xml'] if (base/name).exists()})
            try:
                if code: raise ValueError('QE exit code '+str(code))
                raw = (base/'pw.out').read_text()
                assert re.search(r'GPU acceleration is ACTIVE\.\s+1 visible GPUs', raw), 'No single-GPU activation banner'
                assert 'Program PWSCF v.7.5' in raw
                decoded = io.decode(base, atoms, profile, identity)
                result.update(passed_decode=True, decoded=decoded, timing=timing(raw),
                    final_printed_scf_error_Ry=float(re.findall(r'estimated scf accuracy\s*<\s*([-+\d.Ee]+)', raw)[-1]))
                gpu_results[(system, repeat)] = decoded
            except Exception as exc:
                result.update(passed_decode=False, error=repr(exc))
            dump(base/'completed.json', result); receipts[case['base']] = sha(base/'completed.json')
        comparisons = []
        for system in SYSTEMS:
            cpu = read(ROOT/p['CPU_references'][system]['receipt'])['decoded']
            for left, right in [('CPU',0), ('CPU',1), (0,1)]:
                a = cpu if left == 'CPU' else gpu_results.get((system,left))
                b = gpu_results.get((system,right))
                if a is None or b is None:
                    entry = dict(passed=False, not_comparable='At least one GPU SCF/decode failed')
                else:
                    entry = compare(a, b, p['absolute_parity_limit'])
                comparisons.append(dict(system=system, left=left, right=right, **entry))
        verify(p); assert sha(binary) == done['executable_sha256']
        result = dict(at_utc=now(), passed=len(gpu_results)==6 and all(c['passed'] for c in comparisons),
            completed_gpu_cases=6, decoded_gpu_cases=len(gpu_results), comparisons=comparisons,
            case_receipts_sha256=receipts, protocol_sha256=sha(OUT/'protocol.json'),
            build_completion_sha256=sha(BUILD/'completed.json'), limitations=p['limitations'], scope=p['scope'])
        dump(OUT/'completed.json', result); status('complete', passed=result['passed'])
    except Exception as exc:
        status('needs_diagnosis', error=repr(exc)); raise


def launch():
    verify(read(OUT/'protocol.json')); assert not (OUT/'launch.json').exists()
    command = [sys.executable, str(Path(__file__).resolve()), '--run']
    with (OUT/'worker.log').open('xb') as log:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    receipt = dict(pid=child.pid, command=command, at_utc=now(), protocol_sha256=sha(OUT/'protocol.json'))
    dump(OUT/'launch.json', receipt); print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); group = parser.add_mutually_exclusive_group(required=True)
    for name in ['register','launch','run']: group.add_argument('--'+name, action='store_true')
    args = parser.parse_args()
    if args.register: register()
    elif args.launch: launch()
    else: run()
