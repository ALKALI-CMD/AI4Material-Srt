"""Offline XML/text and convergence-pair replay of all ten completed Cs SCFs."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import hashlib
import json
import re
import zipfile
import xml.etree.ElementTree as ET
import datetime

import numpy as np
from ase.units import create_units

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'artifacts/physical-study-20261117/qe_Cs_convergence_completed_20261119.zip'
DIGEST = 'e38f24fb33e2179053a48e08c8bc8984476d259a5b63622c2344fda8c068dd9d'
BASE = 'results/qe_Cs_convergence_restart_20261119'
GRID = 'results/qe_Cs_distortion_grid_continuation_20261119'
REF = 'results/qe_Cs_relaxed_references_continuation_20261119'
DEST = ROOT / 'releases/cs_grid_reference_started_20261119'
U = create_units('2006')
sha = lambda data: hashlib.sha256(data).hexdigest()


def main():
    assert sha(ARCHIVE.read_bytes()) == DIGEST
    with zipfile.ZipFile(ARCHIVE) as z:
        names = z.namelist(); manifest = json.loads(z.read('manifest.json'))
        assert len(names) == len(set(names)) == 103 and z.testzip() is None
        assert set(names) == set(manifest) | {'manifest.json'}
        content = {n: z.read(n) for n in manifest}
        assert all(sha(content[n]) == h for n, h in manifest.items())
    j = lambda name: json.loads(content[name])
    protocol = j(BASE + '/protocol.json'); summary = j(BASE + '/CsPbI3_black/completed.json')
    completion = j(BASE + '/completed.json'); capture = j('capture.json')
    assert completion['cases'] == 10 and completion['numerically_converged']
    assert completion['protocol_sha256'] == sha(content[BASE + '/protocol.json'])
    assert completion['material_summary_sha256'] == sha(content[BASE + '/CsPbI3_black/completed.json'])
    assert protocol['thresholds'] == dict(absolute_energy_eV_per_atom=.001, relative_energy_eV_per_atom=.0005,
        force_max_component_eV_per_A=.01, stress_max_component_GPa=.05)
    predictions = {}; xml_predictions = {}; rows = []
    expected = {level + '__' + s for level in ['cut0_k2', 'cut1_k2', 'cut2_k2', 'cut2_k3', 'cut2_k4'] for s in ['cubic', 'coupled6']}
    assert {job['key'] for job in protocol['jobs']['CsPbI3_black']} == expected
    assert len(protocol['jobs']['CsPbI3_black']) == 10
    for job in protocol['jobs']['CsPbI3_black']:
        key = job['key']; receipt_path = BASE + '/CsPbI3_black/' + key + '/completed.json'; receipt = j(receipt_path)
        assert sha(content[receipt_path]) == summary['results_sha256'][key] and receipt['passed'] and receipt['exit_code'] == 0
        output = receipt['output_path']; folder = output.rsplit('/', 1)[0]
        inp = content[folder + '/input.in'].decode(); raw = content[output].decode()
        assert sha(content[output]) == receipt['output_sha256']
        assert sha(content[BASE + '/CsPbI3_black/' + key + '/input.in']) == receipt['input_sha256']
        assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw and 'Error in routine' not in raw
        assert 'GPU acceleration is ACTIVE.' not in raw
        assert float(re.search(r'(?m)^\s*conv_thr\s*=\s*([0-9.Ee+\-]+)', inp)[1]) == 1e-9
        tree = ET.fromstring(content[folder + '/scratch/reference.save/data-file-schema.xml'])
        assert tree.attrib['Units'] == 'Hartree atomic units'
        out = tree.find('output'); conv = out.find('convergence_info/scf_conv'); residual = 2 * float(conv.findtext('scf_error'))
        assert conv.findtext('convergence_achieved').strip() == 'true' and np.isfinite(residual) and 0 <= residual <= 1e-9
        structure = out.find('atomic_structure'); atoms = structure.findall('atomic_positions/atom')
        assert int(structure.attrib['nat']) == 40 and [int(v.attrib['index']) for v in atoms] == list(range(1, 41))
        lines = inp.split('ATOMIC_POSITIONS angstrom\n')[1].splitlines()[:40]
        assert [v.attrib['name'] for v in atoms] == [line.split()[0] for line in lines]
        positions = np.array([np.fromstring(v.text, sep=' ') for v in atoms]) * .529177210903
        cell = np.array([np.fromstring(v.text, sep=' ') for v in structure.findall('cell/*')]) * .529177210903
        np.testing.assert_allclose(positions, job['structure']['positions_A'], rtol=0, atol=1e-9)
        np.testing.assert_allclose(cell, job['structure']['cell_A'], rtol=0, atol=1e-9)
        val = dict(energy_total_eV=float(out.findtext('total_energy/etot')) * U.Hartree,
            forces_eV_per_A=(np.fromstring(out.findtext('forces'), sep=' ').reshape(40, 3) * U.Hartree / U.Bohr).tolist(),
            stress_tension_positive_GPa=(-np.fromstring(out.findtext('stress'), sep=' ').reshape(3, 3) * U.Hartree / U.Bohr**3 / U.GPa).tolist())
        recorded = receipt['prediction']; errors = {}
        for name in val:
            a, b = np.asarray(val[name]), np.asarray(recorded[name])
            assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            errors[name] = float(abs(a-b).max())
        bounds = dict(energy_total_eV=.5e-8*U.Ry+2e-10, forces_eV_per_A=.5e-8*U.Ry/U.Bohr+1e-12,
                      stress_tension_positive_GPa=.5e-8*U.Ry/U.Bohr**3/U.GPa+1e-10)
        assert all(errors[k] <= bounds[k] for k in errors), (key, errors, bounds)
        predictions[key] = {k: recorded[k] for k in val}; xml_predictions[key] = val
        rows.append(dict(case=key, raw_output_path=output, scf_error_Ry=residual,
                         XML_text_prediction_differences=errors, print_rounding_bounds=bounds))

    def compare(values):
        result = {}
        limits = protocol['thresholds']
        for left, right in protocol['pair_checks']:
            sentinels = {}; relative = {}
            for sentinel in ['cubic', 'coupled6']:
                a, b = values[left+'__'+sentinel], values[right+'__'+sentinel]
                sentinels[sentinel] = dict(absolute_energy_eV_per_atom=abs(a['energy_total_eV']-b['energy_total_eV'])/40,
                    force_max_component_eV_per_A=float(abs(np.asarray(a['forces_eV_per_A'])-b['forces_eV_per_A']).max()),
                    stress_max_component_GPa=float(abs(np.asarray(a['stress_tension_positive_GPa'])-b['stress_tension_positive_GPa']).max()))
            for level in [left, right]:
                relative[level] = (values[level+'__coupled6']['energy_total_eV']-values[level+'__cubic']['energy_total_eV'])/40
            change = abs(relative[right]-relative[left])
            passed = all(v <= limits[k] for row in sentinels.values() for k, v in row.items()) and change <= limits['relative_energy_eV_per_atom']
            result[left+'__'+right] = dict(sentinels=sentinels, relative_energy_eV_per_atom=relative,
                relative_energy_change_eV_per_atom=change, passed=passed)
        return result

    checks = compare(predictions); xml_checks = compare(xml_predictions)
    assert checks == summary['checks']
    assert {k:v['passed'] for k,v in xml_checks.items()} == {k:v['passed'] for k,v in checks.items()}
    required = ['cut1_k2__cut2_k2', 'cut2_k3__cut2_k4']
    assert all(checks[k]['passed'] for k in required)
    grid = j(GRID+'/protocol.json'); reference = j(REF+'/protocol.json')
    assert len(grid['jobs']['CsPbI3_black']) == 17 and sum(len(v['aliases']) for v in grid['jobs']['CsPbI3_black']) == 20
    prepared = json.loads((ROOT/'releases/cs_downstream_preparation_20261119/input_audit.json').read_text())
    expected_inputs = {r['key']:r['input_sha256'] for r in prepared['grid_inputs']}
    for case in grid['jobs']['CsPbI3_black']:
        assert sha(content[GRID+'/CsPbI3_black/'+case['key']+'/input.in']) == case['input_sha256'] == expected_inputs[case['key']]
    assert reference['grid_protocol_sha256'] == sha(content[GRID+'/protocol.json'])
    result = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), archive_sha256=DIGEST,
        archive_members=103, all_ten_XML_outputs_replayed=True, original_SCF_threshold_Ry=1e-9,
        cases=rows, comparisons=checks, XML_comparisons=xml_checks, required_final_pairs=required,
        final_original_gate_passed=True, coarse_failed_pairs_retained=[k for k,v in checks.items() if not v['passed']],
        grid_inputs_match_preflight=17, downstream_registration=capture,
        verifier_sha256=sha(Path(__file__).read_bytes()),
        scope='All ten XML outputs converge at the original 1e-9 Ry threshold and agree with recorded text-derived E/F/S within printing precision. All four comparisons reproduced; final cutoff and k-mesh pairs pass, coarse failures retained. The full distortion grid, relaxed-reference tests and matched phonons remain incomplete.')
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST/'verified.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(XML_cases=10, comparisons=4, final_gate_passed=True, coarse_failed_pairs=result['coarse_failed_pairs_retained'], prepared_grid_inputs=17)))


if __name__ == '__main__':
    main()
