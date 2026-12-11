"""Four GPU eigensolver controls at unchanged SCF and comparison thresholds."""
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
import numpy as np
import diagnose_qe_tight18_20261118 as strict
import audit_qe_first_tight_scf as xml
import audit_qe_initializer_pair_20261118 as traces

ROOT, BUILD, io, core = strict.ROOT, strict.BUILD, strict.io, strict.core
OUT = ROOT / 'results/qe_eigensolver_diagnostic_20261118_v2'
AUDIT = ROOT / 'results/qe_gpu18_partial_audit_20261118/audit.json'
read, dump, sha, now = strict.read, strict.dump, strict.sha, strict.now
SOURCE = BUILD/'source/q-e-qe-7.5/PW/src/electrons.f90'


def inputs(folder, initializer, solver):
    atoms, profile, original, identity, _ = io.inputs('SrMnO3', 'low', folder)
    text = strict.make_input(original, initializer, '1e-18')
    original_solver = "   diagonalization  = 'david'\n"
    assert text.count(original_solver) == 1 and 'diago_' not in text
    without_solver = text.replace(original_solver, '')
    if solver == 'cg':
        controls = "   diagonalization  = 'cg'\n   diago_cg_maxiter  = 200\n"
    elif solver == 'david4':
        controls = "   diagonalization  = 'david'\n   diago_david_ndim = 4\n"
    else:
        raise ValueError(solver)
    changed = without_solver.replace('&ELECTRONS\n', '&ELECTRONS\n'+controls)
    assert changed.replace(controls, '') == without_solver
    return atoms, profile, changed, identity


def normalized(text):
    text = traces.normalized_input(text)
    return re.sub(r'(?m)^[ \t]*(diagonalization|diago_cg_maxiter|diago_david_ndim)\s*=[^\n]*\n', '', text)


def verify(p):
    for name, digest in p['dependencies_sha256'].items():
        assert sha(ROOT/name) == digest
    for name, digest in p['sources_sha256'].items():
        assert sha(ROOT/'experimental/.original'/name) == digest
    assert sha(Path(p['executable'])) == p['executable_sha256']
    for case in p['cases']:
        assert sha(ROOT/case['folder']/'input.in') == case['input_sha256']


def register():
    assert not OUT.exists()
    strict_protocol = read(strict.OUT/'protocol.json')
    strict.verify(strict_protocol)
    audit = read(AUDIT)
    assert audit['independently_decoded_GPU_cases'] == 4
    floor = re.findall(r'(?m)^\s*ethr\s*=\s*MAX\(\s*ethr,\s*1\.D-13\s*\)', SOURCE.read_text())
    assert len(floor) == 1
    references = {name:strict.OUT/name for name in ['GPU_atomic_1e-18', 'GPU_atomic_random_1e-18']}
    failed = ROOT/'results/qe_eigensolver_diagnostic_20261118'
    assert read(failed/'registration_failure.json')['no_SCF_launched']
    assert not (failed/'launch.json').exists() and not list(failed.rglob('pw.out'))
    deps = [AUDIT, strict.OUT/'protocol.json', strict.OUT/'GPU_completed.json', SOURCE,
            failed/'registration_failure.json', ROOT/'experimental/dft/diag_qe_eigensolver.py',
            BUILD/'completed.json', BUILD/'runtime_environment.json']
    for name, folder in references.items():
        receipt = read(folder/'completed.json')
        assert receipt['passed_decode'] and receipt['exit_code'] == 0
        assert sha(folder/'completed.json') == audit['cases'][name]['source_completion_sha256']
        raw = (folder/'pw.out').read_text()
        assert float(re.findall(r'ethr\s*=\s*([\d.Ee+-]+)', raw)[-1]) == 1e-13
        deps.append(folder/'completed.json')
        for relative, digest in receipt['artifacts_sha256'].items():
            assert sha(folder/relative) == digest
            deps.append(folder/relative)
    OUT.mkdir()
    cases = []
    for solver in ['cg', 'david4']:
        for initializer in ['atomic', 'atomic+random']:
            name = solver + '_' + initializer.replace('+', '_')
            folder = OUT/name
            folder.mkdir()
            for directory in ['scratch', 'tmp', 'cache']:
                (folder/directory).mkdir()
            _, _, text, _ = inputs(folder, initializer, solver)
            reference = references['GPU_'+initializer.replace('+', '_')+'_1e-18']/'input.in'
            assert normalized(text) == normalized(reference.read_text())
            (folder/'input.in').write_text(text)
            cases.append(dict(name=name, solver=solver, initializer=initializer,
                              folder=str(folder.relative_to(ROOT)), input_sha256=sha(folder/'input.in')))
    sources = list(strict_protocol['source_sha256']) + [Path(__file__).name, Path(xml.__file__).name, Path(traces.__file__).name]
    built = read(BUILD/'completed.json')
    p = dict(at_utc=now(), cases=cases, references={n:str(f.relative_to(ROOT)) for n,f in references.items()},
             dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in dict.fromkeys(deps)},
             sources_sha256={n:sha(ROOT/'experimental/.original'/n) for n in dict.fromkeys(sources)},
             executable=built['executable'], executable_sha256=built['executable_sha256'],
             resources=dict(simultaneous_SCFs=1, GPUs=1, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS=1,
                            GPU_uuid='GPU-94dc8bde-aa0c-b79f-cdc2-28a1bfa6385b', minimum_free_MiB=20000),
             conv_thr_Ry=1e-18, absolute_comparison_limit=1e-7,
             rationale='Both completed GPU initializers reached SCF 1e-18 Ry while their printed '
                       'eigenvalue threshold remained 1e-13. The pinned QE7.5 source and official '
                       'documentation impose this floor. Compare conjugate gradient and a larger '
                       'Davidson subspace without changing the binary, Hamiltonian, initial states, '
                       'SCF limit or original output-comparison limits. This tests solver sensitivity; '
                       'the floor alone does not prove the cause of the observed stress difference.',
             primary_documentation='https://www.quantum-espresso.org/Doc/INPUT_PW.html#diago_thr_init',
             scope='Four bounded diagnostic SCFs. Keep 600 electronic iterations and max_seconds86400. '
                   'All start from scratch; preserve failures with no automatic retries or production adoption. '
                   'The existing CPU controls and physical DFT jobs are unaffected.')
    dump(OUT/'protocol.json', p)
    verify(p)
    print(json.dumps(dict(registered=True, cases=4, protocol_sha256=sha(OUT/'protocol.json'))))


def run():
    p = read(OUT/'protocol.json')
    verify(p)
    env = dict(os.environ, **read(BUILD/'runtime_environment.json'))
    env.update(CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    values, receipts = {}, {}
    evidence = [OUT/'protocol.json', OUT/'launch.json', Path(__file__), Path(xml.__file__), Path(traces.__file__), SOURCE]
    for case in p['cases']:
        folder = ROOT/case['folder']
        assert not (folder/'pw.out').exists()
        atoms, profile, text, identity = inputs(folder, case['initializer'], case['solver'])
        assert text == (folder/'input.in').read_text()
        while True:
            hardware = subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=uuid,memory.free',
                                                 '--format=csv,noheader,nounits'], text=True).strip()
            uuid, free = [x.strip() for x in hardware.split(',')]
            assert uuid == p['resources']['GPU_uuid']
            if int(free) >= p['resources']['minimum_free_MiB']:
                break
            dump(OUT/'status.json', dict(phase='waiting_for_GPU_memory', pid=os.getpid(), at_utc=now(), hardware=hardware))
            time.sleep(30)
        env.update(TMPDIR=str(folder/'tmp'), XDG_CACHE_HOME=str(folder/'cache'), CUDA_CACHE_PATH=str(folder/'cache/cuda'))
        command = [p['executable'], '-in', str(folder/'input.in')]
        dump(OUT/'status.json', dict(phase='SCF', pid=os.getpid(), at_utc=now(), case=case['name']))
        start = time.monotonic()
        with (folder/'pw.out').open('xb') as stream:
            child = subprocess.Popen(command, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            dump(folder/'process.json', dict(pid=child.pid, worker_pid=os.getpid(), command=command, at_utc=now()))
            code = child.wait()
        result = dict(at_utc=now(), exit_code=code, elapsed_seconds=time.monotonic()-start,
                      artifacts_sha256={n:sha(folder/n) for n in ['input.in', 'pw.out', 'scratch/reference.save/data-file-schema.xml'] if (folder/n).exists()})
        try:
            assert code == 0
            decoded = io.decode(folder, atoms, profile, identity)
            prediction, solver = xml.decode_xml(folder/'scratch/reference.save/data-file-schema.xml')
            raw = (folder/'pw.out').read_text()
            assert re.search(r'GPU acceleration is ACTIVE\.\s+1 visible GPUs', raw)
            magnetic = traces.parse_magnetic_traces(raw)
            for group, original in [(prediction, decoded['prediction']), (magnetic, decoded['magnetic_audit'])]:
                for key, value in group.items():
                    np.testing.assert_allclose(value, original[key], rtol=0, atol=1e-12)
            assert solver['scf_error_Ry'] <= p['conv_thr_Ry']
            assert decoded['magnetic_audit']['passed']
            ethr = [float(s) for s in re.findall(r'ethr\s*=\s*([\d.Ee+-]+)', raw)]
            assert ethr
            result.update(passed_decode=True, decoded=decoded, independently_decoded=dict(prediction=prediction, magnetic=magnetic),
                          solver=solver, last_eigenvalue_threshold=ethr[-1], timing=core.timing(raw))
            values[case['name']] = dict(prediction=prediction, magnetic=magnetic)
        except Exception as error:
            result.update(passed_decode=False, error=repr(error))
        dump(folder/'completed.json', result)
        receipts[case['name']] = sha(folder/'completed.json')
        evidence += [folder/n for n in ['input.in', 'pw.out', 'process.json', 'completed.json', 'scratch/reference.save/data-file-schema.xml'] if (folder/n).exists()]
    reference = read(AUDIT)
    for name in p['references']:
        values[name] = reference['cases'][name]
    comparisons = []
    pairs = [('cg_atomic', 'cg_atomic_random'), ('david4_atomic', 'david4_atomic_random')]
    for initial in ['atomic', 'atomic_random']:
        pairs += [('cg_'+initial, 'GPU_'+initial+'_1e-18'),
                  ('david4_'+initial, 'GPU_'+initial+'_1e-18'), ('cg_'+initial, 'david4_'+initial)]
    for left, right in pairs:
        if left not in values or right not in values:
            comparisons.append(dict(left=left, right=right, available=False))
            continue
        delta = {key:float(np.max(np.abs(np.asarray(values[left][group][key])-np.asarray(values[right][group][key]))))
                 for group in ['prediction', 'magnetic'] for key in values[left][group]}
        comparisons.append(dict(left=left, right=right, available=True, differences=delta,
                                passed=all(v <= p['absolute_comparison_limit'] for v in delta.values())))
    verify(p)
    result = dict(at_utc=now(), cases=4, decoded_cases=len(values)-len(p['references']),
                  case_completion_sha256=receipts, comparisons=comparisons,
                  protocol_sha256=sha(OUT/'protocol.json'), scope=p['scope'])
    dump(OUT/'completed.json', result)
    evidence += [OUT/'completed.json', AUDIT]
    with zipfile.ZipFile(OUT/'evidence.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for path in dict.fromkeys(evidence):
            name = str(path.relative_to(ROOT)); z.write(path, name); manifest[name] = sha(path)
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    dump(OUT/'archive_receipt.json', dict(sha256=sha(OUT/'evidence.zip'), files=len(manifest)))
    dump(OUT/'status.json', dict(phase='complete', pid=os.getpid(), at_utc=now(), decoded_cases=result['decoded_cases']))


def launch():
    verify(read(OUT/'protocol.json'))
    assert not (OUT/'launch.json').exists()
    command = [sys.executable, str(Path(__file__).resolve()), '--run']
    with (OUT/'worker.log').open('xb') as stream:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    receipt = dict(pid=child.pid, command=command, at_utc=now())
    dump(OUT/'launch.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for action in ['register', 'launch', 'run']:
        group.add_argument('--'+action, action='store_true')
    args = parser.parse_args()
    if args.register:
        register()
    elif args.launch:
        launch()
    else:
        try:
            run()
        except Exception as error:
            dump(OUT/'failure.json', dict(at_utc=now(), error=repr(error)))
            raise
