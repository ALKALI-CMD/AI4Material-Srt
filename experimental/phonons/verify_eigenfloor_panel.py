"""Replay the registered 12-case panel without importing its launcher/decoder.

Preflight retains pending cases. Full verification requires the terminal panel
receipt and all 12 case receipts, including unsuccessful calculations. Neither
mode launches QE or turns a comparison decision into production approval.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from ase.units import create_units

BASE = 'results/qe_eigenfloor_panel_20261119'
PROTOCOL_SHA = 'be26ab8bc02f572eaa7d4ff6eef64f6adf4c3d2235097d30debc5157439b6c73'
U = create_units('2006')
LIMIT = 1e-7
FIELDS = {'energy_total_eV', 'forces_eV_per_A', 'stress_tension_positive_GPa',
          'hubbard_3d_moment_muB', 'total_magnetization_muB'}
sha = lambda data: hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def differences(left, right):
    require(set(left) == set(right) == FIELDS, 'Incomplete prediction fields')
    shapes = {'energy_total_eV': (), 'forces_eV_per_A': (10, 3),
              'stress_tension_positive_GPa': (3, 3), 'hubbard_3d_moment_muB': (2,),
              'total_magnetization_muB': ()}
    out = {}
    for key in left:
        a, b = np.asarray(left[key]), np.asarray(right[key])
        require(a.shape == b.shape == shapes[key], 'Invalid prediction shape: ' + key)
        require(np.isfinite(a).all() and np.isfinite(b).all(), 'Nonfinite prediction')
        out[key] = max(abs(float(x) - float(y)) for x, y in zip(a.flat, b.flat))
    return out


def diagnostics(raw):
    floors = re.findall(r'ATOMLENS EXPERIMENTAL eigenvalue floor:\s*([0-9.Ee+\-]+)\s+Ry', raw)
    iterations = re.findall(r'iteration #\s*(\d+)', raw)
    residuals = re.findall(r'estimated scf accuracy\s*<\s*([0-9.Ee+\-]+)\s+Ry', raw)
    return dict(printed_floors_Ry=[float(v) for v in floors],
                last_started_iteration=int(iterations[-1]) if iterations else None,
                last_printed_residual_Ry=float(residuals[-1]) if residuals else None,
                fatal_errors=[dict(routine=a.strip(), message=b.strip()) for a, b in
                              re.findall(r'Error in routine\s+([^\n]+)\n\s*([^\n]+)', raw)],
                eigenvalue_warning_messages=len(re.findall('eigenvalues not converged', raw)),
                JOB_DONE='JOB DONE.' in raw)


def decode(inp, raw, xml, device):
    """Independent XML/text/geometry replay, with the original unit conventions."""
    require(device in {'CPU', 'GPU'}, 'Unknown device')
    require('JOB DONE.' in raw and 'convergence NOT achieved' not in raw
            and 'Error in routine' not in raw, 'No successful terminal SCF')
    require(('GPU acceleration is ACTIVE.' in raw) == (device == 'GPU'), 'Device mismatch')
    for key, expected in [('nat', 10), ('nspin', 2), ('ecutwfc', 65), ('ecutrho', 780), ('conv_thr', 1e-18)]:
        match = re.search(r'(?m)^\s*' + key + r'\s*=\s*([0-9.Ee+\-]+)', inp)
        require(match is not None and float(match[1]) == expected, 'Input setting changed: ' + key)
    require(re.findall(r'Starting wfcs are\s+(\d+)\s+([^\n]+)', raw) == [('76', 'atomic wfcs')], 'Initializer changed')
    lines = inp.split('ATOMIC_POSITIONS angstrom\n')[1].splitlines()[:10]
    labels = [line.split()[0] for line in lines]
    positions = np.array([[float(v) for v in line.split()[1:4]] for line in lines])
    cell = np.array([[float(v) for v in line.split()] for line in inp.split('CELL_PARAMETERS angstrom\n')[1].splitlines()[:3]])
    tree = ET.fromstring(xml)
    require(tree.attrib['Units'] == 'Hartree atomic units', 'XML unit convention changed')
    out = tree.find('output'); conv = out.find('convergence_info/scf_conv')
    residual = 2 * float(conv.findtext('scf_error'))
    require(conv.findtext('convergence_achieved').strip() == 'true' and
            math.isfinite(residual) and 0 <= residual <= 1e-18, 'SCF threshold not met')
    structure = out.find('atomic_structure'); nodes = structure.findall('atomic_positions/atom')
    require(int(structure.attrib['nat']) == 10 and [n.attrib['name'] for n in nodes] == labels
            and [int(n.attrib['index']) for n in nodes] == list(range(1, 11)), 'Atom identities changed')
    actual_pos = np.array([np.fromstring(n.text, sep=' ') for n in nodes]) * .529177210903
    actual_cell = np.array([np.fromstring(n.text, sep=' ') for n in structure.findall('cell/*')]) * .529177210903
    require(np.isfinite(actual_pos).all() and np.isfinite(actual_cell).all(), 'Nonfinite geometry')
    np.testing.assert_allclose(actual_pos, positions, atol=1e-9, rtol=0)
    np.testing.assert_allclose(actual_cell, cell, atol=1e-9, rtol=0)
    prediction = dict(energy_total_eV=float(out.findtext('total_energy/etot')) * U.Hartree,
        forces_eV_per_A=(np.fromstring(out.findtext('forces'), sep=' ').reshape(10, 3) * U.Hartree / U.Bohr).tolist(),
        stress_tension_positive_GPa=(-np.fromstring(out.findtext('stress'), sep=' ').reshape(3, 3) * U.Hartree / U.Bohr**3 / U.GPa).tolist())
    energy = float(re.findall(r'^!\s+total energy\s*=\s*([-+\d.]+)\s+Ry', raw, re.M)[-1]) * U.Ry
    force_lines = re.findall(r'^\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)', raw[raw.rfind('Forces acting on atoms'):], re.M)[:10]
    require([int(row[0]) for row in force_lines] == list(range(1, 11)), 'Printed force identities changed')
    forces = np.array([[float(v) for v in row[1:]] for row in force_lines]) * U.Ry / U.Bohr
    stress = -np.array([[float(v) for v in line.split()[:3]] for line in raw[raw.rfind('total   stress'):].splitlines()[1:4]]) * U.Ry / U.Bohr**3 / U.GPa
    errors = dict(energy_total_eV=abs(energy - prediction['energy_total_eV']),
        forces_eV_per_A=float(abs(forces - prediction['forces_eV_per_A']).max()),
        stress_tension_positive_GPa=float(abs(stress - prediction['stress_tension_positive_GPa']).max()))
    bounds = dict(energy_total_eV=.5e-8 * U.Ry + 2e-10, forces_eV_per_A=.5e-8 * U.Ry / U.Bohr + 1e-12,
                  stress_tension_positive_GPa=.5e-8 * U.Ry / U.Bohr**3 / U.GPa + 1e-10)
    require(all(errors[k] <= bounds[k] for k in errors), 'XML/text inconsistency beyond print rounding')
    moments = {}
    for line in raw[raw.rindex('HUBBARD OCCUPATIONS'):].splitlines():
        if 'Tr[ns(' not in line:
            continue
        index = int(re.search(r'Tr\[ns\(\s*(\d+)\)', line)[1]) - 1
        require(index not in moments, 'Repeated Hubbard site')
        up, down, total = map(float, line.split('=')[1].split())
        require(abs(up + down - total) <= 3e-5, 'Invalid printed occupation')
        moments[index] = up - down
    require(set(moments) == {1, 6} and labels[1] == 'Mn' and labels[6] == 'Mn1'
            and moments[1] * moments[6] < 0 and min(abs(v) for v in moments.values()) > .1, 'AFM branch changed')
    prediction.update(hubbard_3d_moment_muB=[moments[1], moments[6]], total_magnetization_muB=
        float(re.findall(r'^\s*total magnetization\s*=\s*([-+\d.Ee]+)', raw, re.M)[-1]))
    differences(prediction, prediction)
    return dict(prediction=prediction, iterations=int(conv.findtext('n_scf_steps')), scf_error_Ry=residual,
                XML_text_differences=errors, XML_text_rounding_bounds=bounds)


def replay(get, full):
    protocol_bytes = get(BASE + '/protocol.json')
    require(sha(protocol_bytes) == PROTOCOL_SHA, 'Registered panel protocol changed')
    p = json.loads(protocol_bytes); j = lambda path: json.loads(get(path))
    values = {}; rows = []; receipt_hashes = {}; inputs = []
    for c in p['cases']:
        folder = c['folder']; inp = get(folder + '/input.in')
        require(sha(inp) == c['input_sha256'], 'Input changed')
        inputs.append(re.sub(r'(?m)^\s*outdir\s*=.*$', '', inp.decode()))
        try:
            receipt_bytes = get(folder + '/completed.json')
        except (FileNotFoundError, KeyError):
            require(not full, 'Full panel still has pending case: ' + c['name'])
            rows.append(dict(case=c['name'], status='pending')); continue
        r = json.loads(receipt_bytes); receipt_hashes[c['name']] = sha(receipt_bytes)
        require(r['case'] == c, 'Completion belongs to different case')
        required = {'input.in', 'pw.out', 'process.json'}
        require(required <= set(r['artifacts_sha256']), 'Missing mandatory raw artifact')
        for name, digest in r['artifacts_sha256'].items():
            require(sha(get(folder + '/' + name)) == digest, 'Raw artifact changed: ' + name)
        raw = get(folder + '/pw.out').decode(); diag = diagnostics(raw)
        require(diag['printed_floors_Ry'] == [c['floor_Ry']], 'Wrong logged eigenvalue floor')
        row = dict(case=c['name'], status='validated' if r['passed_decode'] else 'failed',
                   receipt_sha256=sha(receipt_bytes), exit_code=r['exit_code'], diagnostics=diag)
        if r['passed_decode']:
            require(r['exit_code'] == 0, 'Successful decode with nonzero exit')
            require('scratch/reference.save/data-file-schema.xml' in r['artifacts_sha256'], 'No hashed final XML')
            result = decode(inp.decode(), raw, get(folder + '/scratch/reference.save/data-file-schema.xml'), c['device'])
            require(all(v == 0 for v in differences(result['prediction'], r['decoded']['prediction']).values()), 'Prediction replay mismatch')
            require(result['iterations'] == r['decoded']['iterations'] and result['scf_error_Ry'] == r['decoded']['scf_error_Ry'], 'Convergence replay mismatch')
            require(diag['eigenvalue_warning_messages'] == r['unconverged_band_warnings'], 'Warning count changed')
            values[c['name']] = result['prediction']; row['independent_decode'] = result
        else:
            require('decoded' not in r, 'Failed case carries an accepted prediction')
            row['stored_error'] = r['error']; row['prediction_available'] = False
        rows.append(row)
    for device, folder in p['references'].items():
        r = j(folder + '/completed.json')
        require(r['exit_code'] == 0 and r['passed_decode'], 'Legacy reference not converged')
        # The panel binds legacy raw files and receipt independently.
        for name in ['input.in', 'pw.out', 'scratch/reference.save/data-file-schema.xml', 'completed.json']:
            path = folder + '/' + name
            require(sha(get(path)) == p['dependencies_sha256'][path], 'Legacy evidence changed')
        inp = get(folder + '/input.in').decode()
        inputs.append(re.sub(r'(?m)^\s*outdir\s*=.*$', '', inp))
        result = decode(inp, get(folder + '/pw.out').decode(), get(folder + '/scratch/reference.save/data-file-schema.xml'), device)
        values['legacy_' + device] = result['prediction']
    require(len(set(inputs)) == 1, 'Physical inputs differ beyond scratch directory')
    comparisons = []
    for pair in p['comparison_pairs']:
        row = dict(pair); left, right = pair['left'], pair['right']
        if left not in values or right not in values:
            row.update(available=False, passed=False, reason='At least one case did not yield a validated prediction')
        else:
            delta = differences(values[left], values[right]); failed = [k for k, v in delta.items() if v > LIMIT]
            row.update(available=True, differences=delta, passed=not failed, failed_components=failed)
        comparisons.append(row)
    if full:
        completion = j(BASE + '/completed.json')
        require(completion['panel_completed'] and completion['expected_new_cases'] == 12 and
                completion['protocol_sha256'] == PROTOCOL_SHA, 'Invalid panel completion')
        require(completion['comparisons'] == comparisons, 'Comparison replay mismatch')
        failures = {r['case']: dict(exit_code=r['exit_code'], error=r['stored_error']) for r in rows if r['status'] == 'failed'}
        require(completion['failures'] == failures and completion['validated_new_cases'] == len(values) - 2, 'Failed cases were lost')
        for device in ['CPU', 'GPU']:
            device_end = j(BASE + '/' + device + '_completed.json')
            expected = {c['name']: receipt_hashes[c['name']] for c in p['cases'] if c['device'] == device}
            require(device_end['cases'] == expected and device_end['protocol_sha256'] == PROTOCOL_SHA, 'Device receipt coverage mismatch')
    return dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), full_panel_verified=full,
                original_protocol_sha256=PROTOCOL_SHA, expected_cases=12, expected_comparisons=24,
                cases=rows, comparisons=comparisons,
                counts=dict(validated=sum(r['status'] == 'validated' for r in rows), failed=sum(r['status'] == 'failed' for r in rows), pending=sum(r['status'] == 'pending' for r in rows),
                    comparisons_passed=sum(r['available'] and r['passed'] for r in comparisons), comparisons_failed=sum(r['available'] and not r['passed'] for r in comparisons), comparisons_unavailable_or_pending=sum(not r['available'] for r in comparisons)),
                original_limit=LIMIT, normalized_inputs_equal=True, production_runtime_approved=False,
                scope='Raw XML/text/geometry replay of the original Sr10 diagnostic matrix. Unavailable comparisons cannot pass. Printed moments retain their original precision. CPU legacy comparison confounds compiler and FFT. No exact-error, physical-accuracy, or production-runtime claim.')


def archive_content(path, digest):
    require(sha(path.read_bytes()) == digest, 'Archive digest mismatch')
    with zipfile.ZipFile(path) as z:
        names = z.namelist(); require(len(names) == len(set(names)) and z.testzip() is None, 'Invalid ZIP')
        manifest = json.loads(z.read('manifest.json'))
        require(set(names) == set(manifest) | {'manifest.json'}, 'Archive manifest coverage mismatch')
        content = {name: z.read(name) for name in manifest}
        require(all(sha(content[name]) == h for name, h in manifest.items()), 'Archive member changed')
    return content


def actual(handle):
    folder = Path('/proc') / str(handle['pid'])
    try:
        fields = (folder / 'stat').read_text().rsplit(')', 1)[1].split()
        command = (folder / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    except FileNotFoundError:
        return dict(live=False, reason='missing_handle')
    require(handle.get('start_ticks') is not None, 'No registered process start identity')
    return dict(live=fields[0] != 'Z' and command == handle['command'] and int(fields[19]) == handle['start_ticks'],
                state=fields[0], command=command, start_ticks=int(fields[19]))


def main():
    parser = argparse.ArgumentParser(); source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--root', type=Path); source.add_argument('--archive', type=Path)
    parser.add_argument('--sha256'); parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    terminal = None
    if args.archive:
        require(args.sha256 is not None, 'Expected archive digest required')
        content = archive_content(args.archive, args.sha256); get = content.__getitem__
    else:
        get = lambda name: (args.root / name).read_bytes()
        p = json.loads(get(BASE + '/protocol.json'))
        for name, digest in p['dependencies_sha256'].items():
            require(sha(get(name)) == digest, 'Registered dependency changed: ' + name)
        for binary in p['binaries'].values():
            require(sha(Path(binary['path']).read_bytes()) == binary['sha256'], 'Diagnostic executable changed')
        handles = json.loads(get(BASE + '/launch.json'))['workers']
        handles['collector'] = json.loads(get(BASE + '/collector_launch.json'))
        terminal = {name: actual(handle) for name, handle in handles.items()}
        require(args.preflight or not any(row['live'] for row in terminal.values()), 'Panel producers still live')
    result = replay(get, full=not args.preflight)
    result.update(verifier_sha256=sha(Path(__file__).read_bytes()), actual_handles=terminal)
    if args.archive:
        result['archive_sha256'] = args.sha256
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as out:
        out.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(args.output), full_panel_verified=result['full_panel_verified'], counts=result['counts'])))


if __name__ == '__main__':
    main()
