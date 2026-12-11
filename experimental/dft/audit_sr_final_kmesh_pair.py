"""Independently inspect the completed cubic k3/k4 pair while Sr k4 coupled runs.

This two-output audit can disprove a necessary final acceptance condition. It
cannot accept the full ten-case panel, replace its unfinished case, or validate
any finer k mesh.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import re
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
from ase.units import create_units

ROOT = Path(__file__).resolve().parents[2]
BASE = 'results/qe_distortion_convergence_continuation_20261117'
OUT = ROOT / 'results/qe_Sr_final_kmesh_partial_audit_20261119'
KEYS = ['cut2_k3__cubic', 'cut2_k4__cubic']
U = create_units('2006')
sha = lambda data: hashlib.sha256(data).hexdigest()


def verify(raw):
    read = lambda name: json.loads(raw[name])
    protocol = read(BASE + '/protocol.json')
    jobs = {j['key']: j for j in protocol['jobs']['SrMnO3']}
    assert len(jobs) == 10
    assert protocol['pair_checks'][-1] == ['cut2_k3', 'cut2_k4']
    limits = protocol['thresholds']
    assert limits == dict(absolute_energy_eV_per_atom=.001, relative_energy_eV_per_atom=.0005,
        force_max_component_eV_per_A=.01, stress_max_component_GPa=.05)
    values, records = {}, []
    for key in KEYS:
        job = jobs[key]
        base = BASE + '/SrMnO3/' + key
        receipt = read(base + '/completed.json')
        assert receipt['passed'] and receipt['exit_code'] == 0 and receipt['magnetic_audit']['passed']
        assert sha(raw[base + '/input.in']) == job['input_sha256'] == receipt['input_sha256']
        path = receipt['output_path']; folder = path.rsplit('/', 1)[0]
        assert sha(raw[path]) == receipt['output_sha256']
        text = raw[path].decode()
        assert 'JOB DONE.' in text and 'Error in routine' not in text and 'convergence NOT achieved' not in text
        inp = raw[folder + '/input.in'].decode()
        threshold = float(re.search(r'(?m)^\s*conv_thr\s*=\s*([0-9.Ee+\-]+)', inp)[1])
        assert threshold == 1e-9
        tree = ET.fromstring(raw[folder + '/scratch/reference.save/data-file-schema.xml'])
        assert tree.attrib['Units'] == 'Hartree atomic units'
        out = tree.find('output'); conv = out.find('convergence_info/scf_conv')
        error = 2 * float(conv.findtext('scf_error'))
        assert conv.findtext('convergence_achieved').strip() == 'true' and np.isfinite(error) and 0 <= error <= threshold
        structure = out.find('atomic_structure'); atoms = structure.findall('atomic_positions/atom')
        assert int(structure.attrib['nat']) == 40 and [int(a.attrib['index']) for a in atoms] == list(range(1, 41))
        lines = inp.split('ATOMIC_POSITIONS angstrom\n')[1].splitlines()[:40]
        assert [a.attrib['name'] for a in atoms] == [s.split()[0] for s in lines]
        np.testing.assert_allclose(np.array([np.fromstring(a.text, sep=' ') for a in atoms]) * .529177210903,
                                   job['structure']['positions_A'], rtol=0, atol=1e-9)
        np.testing.assert_allclose(np.array([np.fromstring(a.text, sep=' ') for a in structure.findall('cell/*')]) * .529177210903,
                                   job['structure']['cell_A'], rtol=0, atol=1e-9)
        value = dict(energy_total_eV=float(out.findtext('total_energy/etot')) * U.Hartree,
            forces_eV_per_A=(np.fromstring(out.findtext('forces'), sep=' ').reshape(40, 3) * U.Hartree / U.Bohr).tolist(),
            stress_tension_positive_GPa=(-np.fromstring(out.findtext('stress'), sep=' ').reshape(3, 3) * U.Hartree / U.Bohr**3 / U.GPa).tolist())
        bounds = dict(energy_total_eV=.5e-8*U.Ry+2e-10, forces_eV_per_A=.5e-8*U.Ry/U.Bohr+1e-12,
                      stress_tension_positive_GPa=.5e-8*U.Ry/U.Bohr**3/U.GPa+1e-10)
        differences = {}
        for field in value:
            a, b = np.asarray(value[field]), np.asarray(receipt['prediction'][field])
            assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            differences[field] = float(np.abs(a-b).max())
            assert differences[field] <= bounds[field]
        values[key] = value
        records.append(dict(case=key, scf_error_Ry=error, XML_text_differences=differences,
                            print_rounding_bounds=bounds, original_magnetic_audit_passed=True))
    a, b = [values[k] for k in KEYS]
    delta = dict(absolute_energy_eV_per_atom=abs(a['energy_total_eV']-b['energy_total_eV'])/40,
                force_max_component_eV_per_A=float(np.abs(np.asarray(a['forces_eV_per_A'])-b['forces_eV_per_A']).max()),
                stress_max_component_GPa=float(np.abs(np.asarray(a['stress_tension_positive_GPa'])-b['stress_tension_positive_GPa']).max()))
    failed = [field for field in delta if delta[field] > limits[field]]
    assert set(failed) == {'absolute_energy_eV_per_atom', 'stress_max_component_GPa'}
    return dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        cases=records, pair=['cut2_k3', 'cut2_k4'], sentinel='cubic', XML_differences=delta,
        original_thresholds=limits, failed_fields=failed, necessary_final_condition_passed=False,
        full_panel_accepted=False, original_panel_cases=10, audited_outputs=2,
        coupled_k4_result='Still pending at capture; not inferred from cubic.',
        scope='Independent XML/geometry/EFS replay of two completed cubic outputs. Magnetic occupation auditing is inherited from the original receipts, not repeated here. Original failed condition retained; a denser mesh is required, with no claim that it will pass.')


def capture():
    if OUT.exists() or OUT.with_suffix('.zip').exists():
        raise FileExistsError('Existing partial-pair evidence must remain unchanged')
    raw = {BASE + '/protocol.json': (ROOT / BASE / 'protocol.json').read_bytes()}
    for key in KEYS:
        base = ROOT / BASE / 'SrMnO3' / key
        receipt = json.loads((base / 'completed.json').read_text())
        source = (ROOT / receipt['output_path']).parent
        for p in [base / 'input.in', base / 'completed.json', source / 'input.in',
                  source / 'pw.out', source / 'scratch/reference.save/data-file-schema.xml']:
            raw[str(p.relative_to(ROOT))] = p.read_bytes()
    pending = ROOT / BASE / 'SrMnO3/cut2_k4__coupled6'
    assert not (pending / 'completed.json').exists()
    handle = json.loads((pending / 'process.json').read_text())
    proc = Path('/proc') / str(handle['pid'])
    state = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
    command = (proc / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    assert state[0] not in ['Z', 'X'] and command[-2:] == ['-in', str(pending / 'input.in')]
    captured = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        pending_case='cut2_k4__coupled6', pid=handle['pid'], start_ticks=int(state[19]),
        command=command, protocol_sha256=sha(raw[BASE + '/protocol.json']), SCFs_launched=0)
    raw['capture.json'] = (json.dumps(captured, indent=2) + '\n').encode()
    raw['scripts/' + Path(__file__).name] = Path(__file__).read_bytes()
    result = verify(raw)
    OUT.mkdir()
    (OUT / 'verified.json').write_text(json.dumps(result, indent=2) + '\n')
    raw[str((OUT / 'verified.json').relative_to(ROOT))] = (OUT / 'verified.json').read_bytes()
    with zipfile.ZipFile(OUT.with_suffix('.zip'), 'x', zipfile.ZIP_DEFLATED) as z:
        for name, value in raw.items(): z.writestr(name, value)
        z.writestr('manifest.json', json.dumps({n: sha(v) for n, v in raw.items()}, indent=2) + '\n')
    receipt = dict(archive_sha256=sha(OUT.with_suffix('.zip').read_bytes()),
        members=len(raw)+1, archive=str(OUT.with_suffix('.zip').relative_to(ROOT)),
        verified_sha256=sha((OUT / 'verified.json').read_bytes()), capture=captured)
    (OUT / 'archive_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(dict(receipt=receipt, differences=result['XML_differences'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', action='store_true')
    parser.add_argument('--verify-archive')
    parser.add_argument('--sha256')
    args = parser.parse_args()
    if args.capture:
        capture()
    elif args.verify_archive and args.sha256:
        archive = Path(args.verify_archive)
        assert sha(archive.read_bytes()) == args.sha256
        with zipfile.ZipFile(archive) as z:
            manifest = json.loads(z.read('manifest.json'))
            assert len(z.namelist()) == len(set(z.namelist())) and z.testzip() is None
            assert set(z.namelist()) == set(manifest) | {'manifest.json'}
            raw = {n: z.read(n) for n in manifest}
            assert all(sha(raw[n]) == h for n, h in manifest.items())
        result = verify(raw)
        target = ROOT / 'releases/Sr_final_kmesh_partial_20261119'
        target.mkdir(parents=True, exist_ok=True)
        result['archive_sha256'] = args.sha256
        (target / 'local_verified.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result['XML_differences']))
    else:
        parser.error('Use --capture or --verify-archive PATH --sha256 HASH')
