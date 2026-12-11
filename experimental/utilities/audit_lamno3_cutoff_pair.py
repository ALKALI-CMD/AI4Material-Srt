"""Partial independent XML/text audit of the two completed cubic La cutoffs.

No claim that the uncompleted distorted-sentinel or final-cutoff gates pass.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from ase import units

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
BASE = ROOT / 'results/qe_distortion_convergence_continuation_20261117'
OUT = ROOT / 'results/lamno3_cutoff_pair_audit_20261118'
U = units.create_units('2006')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())


def main():
    assert not OUT.exists()
    p = read(BASE / 'protocol.json')
    for name, digest in p['scripts_sha256'].items():
        assert sha(ROOT / 'experimental/.original' / name) == digest
    assert sha(ROOT / '.physics-packages/qe-7.5/bin/pw.x') == p['qe_binary_sha256']
    values, files, normalized, geometries = {}, [BASE / 'protocol.json', Path(__file__)], [], []
    for name in ['cut0_k2__cubic', 'cut1_k2__cubic']:
        folder = BASE / 'LaMnO3' / name
        done = read(folder / 'completed.json')
        assert done['exit_code'] == 0 and done['magnetic_audit']['passed']
        assert sha(folder / 'pw.out') == done['output_sha256']
        assert sha(folder / 'input.in') == done['input_sha256']
        job = next(j for j in p['jobs']['LaMnO3'] if j['key'] == name)
        xmls = list(folder.rglob('data-file-schema.xml'))
        assert len(xmls) == 1
        tree = ET.parse(xmls[0]).getroot()
        assert tree.attrib['Units'] == 'Hartree atomic units'
        out = tree.find('output')
        cell = out.find('atomic_structure')
        assert int(cell.attrib['nat']) == 40
        geometry = ET.tostring(cell, encoding='unicode')
        geometries.append(geometry)
        conv = out.find('convergence_info/scf_conv')
        assert conv.find('convergence_achieved').text.strip() == 'true'
        residual = 2 * float(conv.find('scf_error').text)
        assert residual <= 1e-9
        energy = float(out.find('total_energy/etot').text) * U.Hartree
        force = np.fromstring(out.find('forces').text, sep=' ').reshape(40, 3) * U.Hartree / U.Bohr
        stress = -np.fromstring(out.find('stress').text, sep=' ').reshape(3, 3) * U.Hartree / U.Bohr**3 / U.GPa
        raw = (folder / 'pw.out').read_text()
        assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw
        text_energy = float(re.findall(r'^!\s+total energy\s*=\s*([-+\d.]+)\s+Ry', raw, re.M)[-1]) * U.Ry
        total_force_block = raw[raw.rfind('Forces acting on atoms'):]
        records = re.findall(r'^\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)', total_force_block, re.M)[:40]
        assert [int(r[0]) for r in records] == list(range(1, 41))
        text_force = np.array([[float(v) for v in row[1:]] for row in records]) * U.Ry / U.Bohr
        stress_lines = raw[raw.rfind('total   stress'):].splitlines()[1:4]
        text_stress = -np.array([[float(v) for v in row.split()[:3]] for row in stress_lines]) * U.Ry / U.Bohr**3 / U.GPa
        kbar_stress = -np.array([[float(v) for v in row.split()[3:6]] for row in stress_lines]) * .1
        # stdout has eight decimal places in Ry-based values and two in kbar.
        # These bounds are serialization quantization, not physical/parity gates.
        quantization = dict(energy_total_eV=.5e-8 * U.Ry + 2e-10,
                            forces_eV_per_A=.5e-8 * U.Ry / U.Bohr + 1e-12,
                            stress_tension_positive_GPa=.5e-8 * U.Ry / U.Bohr**3 / U.GPa + 1e-10)
        prediction = dict(energy_total_eV=energy, forces_eV_per_A=force.tolist(), stress_tension_positive_GPa=stress.tolist())
        printed = dict(energy_total_eV=text_energy, forces_eV_per_A=text_force.tolist(), stress_tension_positive_GPa=text_stress.tolist())
        discrepancies = {}
        for key in prediction:
            np.testing.assert_allclose(printed[key], done['prediction'][key], rtol=0, atol=1e-12)
            difference = float(np.max(np.abs(np.asarray(prediction[key]) - printed[key])))
            assert difference <= quantization[key]
            discrepancies[key] = difference
        assert float(np.abs(kbar_stress - stress).max()) <= .00050001
        block = raw[raw.rfind('HUBBARD OCCUPATIONS'):]
        moments = {}
        for line in block.splitlines():
            if 'Tr[ns(' in line:
                idx = int(re.search(r'Tr\[ns\(\s*(\d+)\)', line).group(1)) - 1
                up, down, total = map(float, line.split('=')[1].split())
                assert abs(up + down - total) <= 3e-5 and idx not in moments
                moments[idx] = up - down
        indices = np.flatnonzero(np.array(job['structure']['numbers']) == 25)
        assert set(moments) == set(indices)
        fractional = np.asarray(job['structure']['positions_A']) @ np.linalg.inv(job['structure']['cell_A'])
        expected_sign = (-1.) ** np.rint(2 * fractional[indices, 2]).astype(int)
        actual = np.array([moments[i] for i in indices])
        assert np.min(np.abs(actual)) > .1 and (np.all(actual * expected_sign > 0) or np.all(actual * expected_sign < 0))
        np.testing.assert_allclose(actual, done['magnetic_audit']['hubbard_3d_moment_muB'], rtol=0, atol=1e-12)
        text = (folder / 'input.in').read_text()
        text = re.sub(r"(?m)^(\s*(?:outdir|restart_mode)\s*=).*", r'\1 NORMALIZED', text)
        text = re.sub(r'(?m)^(\s*(?:ecutwfc|ecutrho)\s*=).*', r'\1 CUTOFF', text)
        normalized.append(text)
        values[name] = dict(prediction=prediction, level=job['level'], scf_error_Ry=residual,
                            iterations=int(conv.find('n_scf_steps').text), moments_muB=actual.tolist(),
                            XML_stdout_discrepancies=discrepancies, serialization_bounds=quantization,
                            completion_sha256=sha(folder / 'completed.json'))
        files += [folder / n for n in ['completed.json', 'input.in', 'pw.out']] + xmls
    assert geometries[0] == geometries[1] and normalized[0] == normalized[1]
    a, b = [values[k]['prediction'] for k in ['cut0_k2__cubic', 'cut1_k2__cubic']]
    delta = dict(absolute_energy_eV_per_atom=abs(b['energy_total_eV'] - a['energy_total_eV']) / 40,
                 force_max_component_eV_per_A=float(np.abs(np.array(b['forces_eV_per_A']) - a['forces_eV_per_A']).max()),
                 stress_max_component_GPa=float(np.abs(np.array(b['stress_tension_positive_GPa']) - a['stress_tension_positive_GPa']).max()))
    gates = {key: value <= p['thresholds'][key] for key, value in delta.items()}
    result = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), independent_XML_stdout_check_passed=True,
                  cases=values, cubic_cutoff_differences=delta, original_single_sentinel_checks=gates,
                  protocol_sha256=sha(BASE / 'protocol.json'),
                  scope='Partial cubic-sentinel check at 65/780 versus 80/960 Ry, k=2^3. cut0 used registered restart; cut1 started from scratch. Same output geometry, final A-AFM pattern and numerical settings except cutoff; initialization history is not identical. Coupled-sentinel, final cutoff and kmesh comparisons remain unfinished. This does not establish a converged DFT reference.')
    OUT.mkdir()
    (OUT / 'audit.json').write_text(json.dumps(result, indent=2))
    files.append(OUT / 'audit.json')
    with zipfile.ZipFile(OUT / 'audit_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as z:
        manifest = {}
        for path in files:
            relative = str(path.relative_to(ROOT))
            z.write(path, relative)
            manifest[relative] = sha(path)
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    print(json.dumps(dict(differences=delta, checks=gates, archive_sha256=sha(OUT / 'audit_evidence.zip'))))


if __name__ == '__main__':
    main()
