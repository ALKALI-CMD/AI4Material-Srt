"""Independent XML reduction for all six GPU SCFs and three CPU fixtures."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from ase import units
import validate_qe_gpu_parity_20261118_v2 as experiment

ROOT, BASE = experiment.ROOT, experiment.OUT
OUT = ROOT / 'results/qe_gpu_parity_audit_20261118'
read, dump, sha, now = experiment.read, experiment.dump, experiment.sha, experiment.now
U = units.create_units('2006')


def register():
    p = read(BASE / 'protocol.json')
    experiment.verify(p)
    OUT.mkdir(exist_ok=False)
    audit_protocol = dict(at_utc=now(), source_sha256=sha(Path(__file__)),
        parent_protocol_sha256=sha(BASE / 'protocol.json'), parent_launch=read(BASE / 'launch.json'),
        scope='Independent XML E/F/S reduction and final Hubbard-trace extraction for all six GPU cases and three CPU references; recompute all nine unchanged absolute-limit comparisons. Same-input model-physics scope, no controlled speedup or exact-DFT accuracy claim.')
    dump(OUT / 'protocol.json', audit_protocol)
    print(json.dumps(dict(registered=True, protocol_sha256=sha(OUT / 'protocol.json'))))


def verify(p):
    assert sha(Path(__file__)) == p['source_sha256']
    assert sha(BASE / 'protocol.json') == p['parent_protocol_sha256']
    experiment.verify(read(BASE / 'protocol.json'))


def decode(folder, expected):
    tree = ET.parse(folder / 'scratch/reference.save/data-file-schema.xml').getroot()
    assert tree.attrib['Units'] == 'Hartree atomic units'
    output = tree.find('output')
    nat = int(output.find('atomic_structure').attrib['nat'])
    conv = output.find('convergence_info/scf_conv')
    assert conv.find('convergence_achieved').text.strip() == 'true'
    residual = 2 * float(conv.find('scf_error').text)
    assert residual <= 1e-10
    prediction = dict(energy_total_eV=float(output.find('total_energy/etot').text) * U.Hartree,
        forces_eV_per_A=(np.fromstring(output.find('forces').text, sep=' ').reshape(nat, 3) * U.Hartree / U.Bohr).tolist(),
        stress_tension_positive_GPa=(-np.fromstring(output.find('stress').text, sep=' ').reshape(3, 3) * U.Hartree / U.Bohr**3 / U.GPa).tolist())
    for key, value in prediction.items():
        assert np.isfinite(value).all()
        np.testing.assert_allclose(value, expected['prediction'][key], rtol=0, atol=1e-12)
    raw = (folder / 'pw.out').read_text()
    assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw
    expected_m = expected['magnetic_audit']
    assert expected_m['passed']
    magnetic = dict(applicable=expected_m['applicable'])
    if expected_m['applicable']:
        block = raw[raw.rfind('HUBBARD OCCUPATIONS'):]
        moments = {}
        for line in block.splitlines():
            if 'Tr[ns(' in line:
                index = int(re.search(r'Tr\[ns\(\s*(\d+)\)', line).group(1)) - 1
                up, down, total = map(float, line.split('=')[1].split())
                assert abs(up + down - total) <= 3e-5 and index not in moments
                moments[index] = up - down
        indices = expected_m['atom_indices_zero_based']
        assert set(moments) == set(indices)
        values = [moments[i] for i in indices]
        net = float(re.findall(r'^\s*total magnetization\s*=\s*([-+\d.Ee]+)', raw, re.M)[-1])
        assert min(abs(v) for v in values) > .1 and abs(net) < .1
        np.testing.assert_allclose(values, expected_m['hubbard_3d_moment_muB'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(net, expected_m['total_magnetization_muB'], rtol=0, atol=1e-12)
        magnetic.update(hubbard_3d_moment_muB=values, total_magnetization_muB=net, atom_indices_zero_based=indices)
    return dict(prediction=prediction, magnetic=magnetic, residual_Ry=residual,
                iterations=int(conv.find('n_scf_steps').text), nat=nat)


def run():
    protocol = read(OUT / 'protocol.json')
    verify(protocol)
    def status(phase, **extra):
        dump(OUT / 'status.json', dict(phase=phase, pid=os.getpid(), at_utc=now(), **extra))
    while not (BASE / 'completed.json').exists():
        actual = experiment.process_state(protocol['parent_launch'])
        if not actual['live']:
            if (BASE / 'completed.json').exists():
                break
            raise RuntimeError('Parent process ended without a completion')
        status('waiting_for_parent', actual=actual)
        time.sleep(30)
    p, end = read(BASE / 'protocol.json'), read(BASE / 'completed.json')
    assert end['protocol_sha256'] == sha(BASE / 'protocol.json')
    assert end['completed_gpu_cases'] == end['decoded_gpu_cases'] == 6
    assert p['absolute_parity_limit'] == 1e-7
    values, files = {}, [Path(__file__), OUT / 'protocol.json', OUT / 'launch.json',
                         BASE / 'protocol.json', BASE / 'completed.json', BASE / 'launch.json']
    for system, ref in p['CPU_references'].items():
        receipt = ROOT / ref['receipt']
        assert sha(receipt) == ref['receipt_sha256']
        original = read(receipt)
        folder = ROOT / ref['base']
        for name, digest in ref['artifacts_sha256'].items():
            assert sha(folder / name) == digest
        values[(system, 'CPU')] = decode(folder, original['decoded'])
        files += [receipt] + [folder / n for n in ['input.in', 'pw.out', 'scratch/reference.save/data-file-schema.xml']]
    for case in p['cases']:
        folder = ROOT / case['base']
        receipt = folder / 'completed.json'
        assert sha(receipt) == end['case_receipts_sha256'][case['base']]
        done = read(receipt)
        assert done['exit_code'] == 0 and done['passed_decode']
        for name, digest in done['artifacts_sha256'].items():
            assert sha(folder / name) == digest
        raw = (folder / 'pw.out').read_text()
        assert re.search(r'GPU acceleration is ACTIVE\.\s+1 visible GPUs', raw)
        assert 'Program PWSCF v.7.5' in raw
        original = ROOT / p['CPU_references'][case['system']]['base']
        assert experiment.normalized_input((folder / 'input.in').read_text()) == experiment.normalized_input((original / 'input.in').read_text())
        values[(case['system'], case['repeat'])] = decode(folder, done['decoded'])
        files += [folder / n for n in ['input.in', 'pw.out', 'process.json', 'completed.json', 'scratch/reference.save/data-file-schema.xml']]
    comparisons = []
    for item in end['comparisons']:
        a, b = values[(item['system'], item['left'])], values[(item['system'], item['right'])]
        differences = {}
        for key in a['prediction']:
            x, y = np.asarray(a['prediction'][key]), np.asarray(b['prediction'][key])
            assert x.shape == y.shape
            differences[key] = float(np.max(np.abs(x - y)))
        if a['magnetic']['applicable']:
            assert a['magnetic']['atom_indices_zero_based'] == b['magnetic']['atom_indices_zero_based']
            for key in ['hubbard_3d_moment_muB', 'total_magnetization_muB']:
                differences[key] = float(np.max(np.abs(np.asarray(a['magnetic'][key]) - b['magnetic'][key])))
        assert differences.keys() == item['differences'].keys()
        for key, value in differences.items():
            np.testing.assert_allclose(value, item['differences'][key], rtol=0, atol=1e-12)
        passed = all(value <= p['absolute_parity_limit'] for value in differences.values())
        assert passed == item['passed']
        comparisons.append(dict(system=item['system'], left=item['left'], right=item['right'], differences=differences, passed=passed))
    assert len(comparisons) == 9 and end['passed'] == all(item['passed'] for item in comparisons)
    verify(protocol)
    audit = dict(at_utc=now(), cases_independently_decoded=9, GPU_cases=6, CPU_fixtures=3,
                 comparisons=comparisons, full_panel_passed=end['passed'],
                 decoded={str(key): value for key, value in values.items()},
                 parent_completion_sha256=sha(BASE / 'completed.json'), protocol_sha256=sha(OUT / 'protocol.json'),
                 scope=protocol['scope'])
    dump(OUT / 'completed.json', audit)
    files.append(OUT / 'completed.json')
    with zipfile.ZipFile(OUT / 'audit_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for path in dict.fromkeys(files):
            relative = str(path.relative_to(ROOT))
            z.write(path, relative)
            manifest[relative] = sha(path)
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    dump(OUT / 'archive_receipt.json', dict(sha256=sha(OUT / 'audit_evidence.zip'), files=len(manifest)))
    status('complete', full_panel_passed=end['passed'])


def launch():
    verify(read(OUT / 'protocol.json'))
    assert not (OUT / 'launch.json').exists()
    command = [sys.executable, str(Path(__file__).resolve()), '--run']
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with (OUT / 'worker.log').open('xb') as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    receipt = dict(pid=process.pid, command=command, at_utc=now())
    dump(OUT / 'launch.json', receipt)
    print(json.dumps(receipt))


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
        try:
            run()
        except Exception as error:
            dump(OUT / 'failure.json', dict(at_utc=now(), error=repr(error)))
            raise
