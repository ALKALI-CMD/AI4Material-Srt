"""Freeze the completed GPU half of the stricter SCF panel; leave CPU work live."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import json
import re
import zipfile
import numpy as np
import diagnose_qe_tight18_20261118 as experiment
import audit_qe_first_tight_scf as xml
import audit_qe_initializer_pair_20261118 as traces

ROOT, BASE = experiment.ROOT, experiment.OUT
OUT = ROOT / 'results/qe_gpu18_partial_audit_20261118'
read, dump, sha, now = experiment.read, experiment.dump, experiment.sha, experiment.now


def main():
    assert not OUT.exists()
    protocol = read(BASE / 'protocol.json')
    experiment.verify(protocol)
    end = read(BASE / 'GPU_completed.json')
    assert end['protocol_sha256'] == sha(BASE / 'protocol.json')
    files = [Path(__file__), Path(xml.__file__), Path(traces.__file__),
             BASE / 'protocol.json', BASE / 'GPU_completed.json', BASE / 'launch.json']
    values, normalized = {}, []
    for key in ['GPU_atomic_1e-16', 'GPU_atomic_random_1e-16',
                'GPU_atomic_1e-18', 'GPU_atomic_random_1e-18']:
        current = key.endswith('1e-18')
        folder = BASE / key if current else ROOT / protocol['references'][key]
        done = read(folder / 'completed.json')
        assert done['passed_decode'] and done['exit_code'] == 0
        if current:
            assert sha(folder / 'completed.json') == end['cases'][key]
            spec = next(c for c in protocol['cases'] if c['name'] == key)
            assert sha(folder / 'input.in') == spec['input_sha256']
        for relative, digest in done['artifacts_sha256'].items():
            assert sha(folder / relative) == digest
        prediction, solver = xml.decode_xml(folder / 'scratch/reference.save/data-file-schema.xml')
        raw = (folder / 'pw.out').read_text()
        assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw
        assert re.search(r'GPU acceleration is ACTIVE\.\s+1 visible GPUs', raw)
        magnetic = traces.parse_magnetic_traces(raw)
        assert done['decoded']['magnetic_audit']['passed']
        for group, expected in [(prediction, done['decoded']['prediction']),
                                (magnetic, done['decoded']['magnetic_audit'])]:
            for name, value in group.items():
                np.testing.assert_allclose(value, expected[name], rtol=0, atol=1e-12)
        assert solver['scf_error_Ry'] <= float(key.rsplit('_', 1)[1])
        normalized.append(traces.normalized_input((folder / 'input.in').read_text()))
        values[key] = dict(prediction=prediction, magnetic=magnetic, solver=solver,
                           source_completion_sha256=sha(folder / 'completed.json'))
        files += [folder / n for n in ['input.in', 'pw.out', 'completed.json', 'process.json',
                                       'scratch/reference.save/data-file-schema.xml']]
    assert all(x == normalized[0] for x in normalized)
    checks = []
    for left, right in [('GPU_atomic_1e-16', 'GPU_atomic_1e-18'),
                        ('GPU_atomic_random_1e-16', 'GPU_atomic_random_1e-18'),
                        ('GPU_atomic_1e-18', 'GPU_atomic_random_1e-18')]:
        differences = {}
        for group in ['prediction', 'magnetic']:
            for key in values[left][group]:
                differences[key] = float(np.max(np.abs(np.asarray(values[left][group][key]) -
                                                       np.asarray(values[right][group][key]))))
        checks.append(dict(left=left, right=right, differences=differences,
                           passed=all(v <= 1e-7 for v in differences.values())))
    OUT.mkdir()
    result = dict(at_utc=now(), independently_decoded_GPU_cases=4, comparisons=checks,
                  cases=values, strict_protocol_sha256=sha(BASE / 'protocol.json'),
                  original_absolute_limit=1e-7, passed=sum(c['passed'] for c in checks),
                  scope='Completed GPU half only. CPU 1e-16 and 1e-18 are outside this receipt. '
                  'No CPU/GPU parity or physical accuracy conclusion. Reported magnetic traces '
                  'have finite text precision. Differences between runs are not exact-force errors.')
    dump(OUT / 'audit.json', result)
    files.append(OUT / 'audit.json')
    with zipfile.ZipFile(OUT / 'audit_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
        manifest = {}
        for path in dict.fromkeys(files):
            name = str(path.relative_to(ROOT))
            archive.write(path, name)
            manifest[name] = sha(path)
        archive.writestr('manifest.json', json.dumps(manifest, indent=2))
    print(json.dumps(dict(comparisons=checks, archive_sha256=sha(OUT / 'audit_evidence.zip'),
                         files=len(manifest))))


if __name__ == '__main__':
    main()
