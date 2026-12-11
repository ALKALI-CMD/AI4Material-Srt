"""Verify the completed CPU/GPU Sr precision diagnostics from XML and traces."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import json
import zipfile
import numpy as np
import audit_qe_first_tight_scf as xml
import audit_qe_initializer_pair_20261118 as traces
import diagnose_qe_gpu_precision_20261118 as gpu

ROOT = gpu.ROOT
CPU = ROOT / 'results/qe_initializer_precision_20261118'
GPU = gpu.OUT
OUT = ROOT / 'results/qe_precision_panels_audit_20261118'
read, sha, dump, now = gpu.read, gpu.sha, gpu.dump, gpu.now


def main():
    assert not OUT.exists()
    cpu_end, gpu_end = read(CPU / 'completed.json'), read(GPU / 'completed.json')
    assert cpu_end['all_new_cases_decoded'] and gpu_end['decoded_GPU_cases'] == 4
    gpu.verify(read(GPU / 'protocol.json'))
    previous = ROOT / 'results/qe_initializer_pair_audit_20261118/audit.json'
    old = read(previous)
    values = {('CPU', name): old['cases'][name] for name in ['atomic_1e-10', 'atomic_random_1e-10']}
    files = [Path(__file__), Path(xml.__file__), Path(traces.__file__), previous]
    normalized = []
    for device, base, end, reference_key in [('CPU', CPU, cpu_end, 'case_receipts_sha256'), ('GPU', GPU, gpu_end, 'case_completion_sha256')]:
        p = read(base / 'protocol.json')
        assert end['protocol_sha256'] == sha(base / 'protocol.json')
        files += [base / n for n in ['protocol.json', 'completed.json', 'launch.json']]
        for case in p['cases']:
            name = case['name']
            folder = base / name
            receipt = folder / 'completed.json'
            assert sha(receipt) == end[reference_key][name]
            done = read(receipt)
            assert done['exit_code'] == 0 and done['passed_decode']
            assert sha(folder / 'input.in') == case['input_sha256']
            for relative, digest in done['artifacts_sha256'].items():
                assert sha(folder / relative) == digest
            prediction, solver = xml.decode_xml(folder / 'scratch/reference.save/data-file-schema.xml')
            raw = (folder / 'pw.out').read_text()
            assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw
            if device == 'GPU':
                assert 'GPU acceleration is ACTIVE.' in raw
            magnetic = traces.parse_magnetic_traces(raw)
            assert done['decoded']['magnetic_audit']['passed']
            for key, value in prediction.items():
                np.testing.assert_allclose(value, done['decoded']['prediction'][key], rtol=0, atol=1e-12)
            for key, value in magnetic.items():
                np.testing.assert_allclose(value, done['decoded']['magnetic_audit'][key], rtol=0, atol=1e-12)
            assert solver['scf_error_Ry'] <= float(case['conv_thr_Ry'])
            normalized.append(traces.normalized_input((folder / 'input.in').read_text()))
            values[(device, name)] = dict(prediction=prediction, magnetic=magnetic, solver=solver,
                                          source_completion_sha256=sha(receipt))
            files += [folder / n for n in ['input.in', 'pw.out', 'process.json', 'completed.json', 'scratch/reference.save/data-file-schema.xml']]
    assert len(values) == 10 and all(text == normalized[0] for text in normalized)
    checks = []
    for device, end in [('CPU', cpu_end), ('GPU', gpu_end)]:
        for original in end['comparisons']:
            left = ('CPU', 'atomic_1e-14') if original['left'] == 'CPU_atomic_1e-14' else (device, original['left'])
            right = (device, original['right'])
            differences = {}
            for category in ['prediction', 'magnetic']:
                for key in values[left][category]:
                    a, b = np.asarray(values[left][category][key]), np.asarray(values[right][category][key])
                    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
                    differences[key] = float(np.max(np.abs(a-b)))
            assert differences.keys() == original['differences'].keys()
            for key, value in differences.items():
                np.testing.assert_allclose(value, original['differences'][key], rtol=0, atol=1e-12)
            passed = all(value <= 1e-7 for value in differences.values())
            assert passed == original.get('passed', original.get('within_original_absolute_1e7_limits'))
            checks.append(dict(device=device, left=left, right=right, differences=differences, passed=passed))
    assert len(checks) == 14
    OUT.mkdir()
    result = dict(at_utc=now(), newly_XML_decoded_cases=8, carried_forward_coarse_CPU_cases=2,
                  comparisons_recomputed=14, passed_comparisons=sum(c['passed'] for c in checks), comparisons=checks,
                  cases={str(key): value for key, value in values.items()},
                  CPU_completion_sha256=sha(CPU / 'completed.json'), GPU_completion_sha256=sha(GPU / 'completed.json'),
                  scope='All four CPU 1e-12/1e-14 and all four GPU 1e-14/1e-16 cases independently decoded. Two earlier coarse CPU cases carried forward explicitly. Original 1e-7 comparison limits unchanged. No exact-DFT error, distinct-state, production adoption or device-speedup conclusion.')
    dump(OUT / 'audit.json', result)
    files.append(OUT / 'audit.json')
    with zipfile.ZipFile(OUT / 'audit_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for path in dict.fromkeys(files):
            name = str(path.relative_to(ROOT))
            z.write(path, name)
            manifest[name] = sha(path)
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    print(json.dumps(dict(newly_decoded=8, comparisons=14, passed_comparisons=result['passed_comparisons'],
                         archive_sha256=sha(OUT / 'audit_evidence.zip'), files=len(manifest))))


if __name__ == '__main__':
    main()
