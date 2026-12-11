"""Read-only replay of La's first two completed cutoff pairs and all 20 models.

No SCF launch, model selection, relaxed reference, or full-convergence approval.
The remaining six registered SCFs remain required. Keep original predictions
and thresholds; XML is a separate rounding/geometry check, not a replacement.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
import numpy as np
from ase import units
from ase.io import read as ase_read

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
sys.path.insert(0, str(ROOT / 'experimental/.imports'))
import qe_distortion_convergence as core
from qe_reference_io import parse_total_output
from qe_hubbard_audit import audit_hubbard_spin

BASE = ROOT / 'results/qe_distortion_convergence_continuation_20261117'
PATHS = ROOT / 'results/distortion_paths_20261116'
OUT = ROOT / 'results/la_first_cutoff_replay_20261119'
KEYS = {level+'__'+point for level in ['cut0_k2', 'cut1_k2'] for point in ['cubic', 'coupled6']}
U = units.create_units('2006')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())


def main():
    assert not OUT.exists(), 'Preserve the previous replay'
    protocol = read(BASE / 'protocol.json')
    assert sha(BASE / 'protocol.json') == '310c8c88ffcb6563d98deba6b8d57582a7771f920af056c617fa1d7d1051460c'
    for name, expected in protocol['scripts_sha256'].items():
        assert sha(ROOT / 'experimental/.original' / name) == expected
    assert sha(core.QE / 'bin/pw.x') == protocol['qe_binary_sha256']
    provenance = {str((BASE/'protocol.json').relative_to(ROOT)): sha(BASE/'protocol.json'),
                  str(Path(__file__).relative_to(ROOT)): sha(Path(__file__))}
    cases = {}
    jobs = {j['key']: j for j in protocol['jobs']['LaMnO3']}
    assert len(jobs) == 10 and KEYS <= set(jobs)
    for key in sorted(KEYS):
        job = jobs[key]
        folder = BASE / 'LaMnO3' / key
        completed = read(folder / 'completed.json')
        assert completed['passed'] and completed['exit_code'] == 0 and completed['magnetic_audit']['passed']
        output = ROOT / completed['output_path']
        assert sha(output) == completed['output_sha256']
        assert sha(folder/'input.in') == completed['input_sha256'] == job['input_sha256']
        for path in [folder/'completed.json', folder/'input.in', output, folder/'scratch/reference.save/data-file-schema.xml']:
            provenance[str(path.relative_to(ROOT))] = sha(path)
        atoms = core.atoms_from_record(job['structure'])
        assert len(atoms) == 40
        raw = output.read_text()
        assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw
        prediction = parse_total_output(raw, len(atoms))
        ase = ase_read(output, format='espresso-out')
        np.testing.assert_allclose(prediction['energy_total_eV'], ase.get_potential_energy(), atol=1e-6, rtol=0)
        np.testing.assert_allclose(prediction['forces_eV_per_A'], ase.get_forces(), atol=1e-7, rtol=0)
        np.testing.assert_allclose(prediction['stress_tension_positive_GPa'], ase.get_stress(voigt=False)/units.GPa, atol=1e-5, rtol=0)
        magnetic = audit_hubbard_spin(raw, atoms, protocol['profiles']['LaMnO3'])
        assert magnetic['passed']
        tree = ET.parse(folder/'scratch/reference.save/data-file-schema.xml').getroot()
        assert tree.attrib['Units'] == 'Hartree atomic units'
        xml = tree.find('output')
        convergence = xml.find('convergence_info/scf_conv')
        threshold = float(re.search(r'(?m)^\s*conv_thr\s*=\s*([0-9.eE+\-]+)', (folder/'input.in').read_text()).group(1))
        residual = 2 * float(convergence.findtext('scf_error'))
        assert convergence.findtext('convergence_achieved').strip() == 'true' and 0 <= residual <= threshold
        structure = xml.find('atomic_structure')
        nodes = structure.findall('atomic_positions/atom')
        assert len(nodes) == 40 and [int(n.attrib['index']) for n in nodes] == list(range(1, 41))
        np.testing.assert_allclose(np.array([np.fromstring(n.text, sep=' ') for n in nodes])*.529177210903, atoms.positions, atol=1e-9, rtol=0)
        np.testing.assert_allclose(np.array([np.fromstring(n.text, sep=' ') for n in structure.findall('cell/*')])*.529177210903, atoms.cell.array, atol=1e-9, rtol=0)
        xp = dict(energy_total_eV=float(xml.findtext('total_energy/etot'))*U.Hartree,
                  forces_eV_per_A=np.fromstring(xml.findtext('forces'), sep=' ').reshape(40, 3)*U.Hartree/U.Bohr,
                  stress_tension_positive_GPa=-np.fromstring(xml.findtext('stress'), sep=' ').reshape(3, 3)*U.Hartree/U.Bohr**3/U.GPa)
        rounding = dict(energy_total_eV=.5e-8*U.Ry+2e-10, forces_eV_per_A=.5e-8*U.Ry/U.Bohr+1e-12,
                        stress_tension_positive_GPa=.5e-8*U.Ry/U.Bohr**3/U.GPa+1e-10)
        xml_errors = {}
        for field, value in xp.items():
            assert np.isfinite(value).all()
            np.testing.assert_allclose(prediction[field], completed['prediction'][field], atol=1e-12, rtol=0)
            xml_errors[field] = float(np.max(abs(np.asarray(value)-np.asarray(prediction[field]))))
            assert xml_errors[field] <= rounding[field]
        cases[key] = dict(level=job['level'], prediction=prediction, magnetic_audit=magnetic, scf_error_Ry=residual,
                          scf_threshold_Ry=threshold, XML_text_differences=xml_errors, XML_text_rounding_bounds=rounding,
                          geometry_matches_original_40_atom_structure=True)
    path_end = read(PATHS/'completed.json')
    pp = read(PATHS/'protocol.json')
    assert sha(PATHS/'protocol.json') == path_end['protocol_sha256'] == protocol['source_hashes']['path_protocol']
    assert sha(PATHS/'structures.json') == path_end['structures_sha256'] == protocol['source_hashes']['path_structures']
    for path in [PATHS/'protocol.json', PATHS/'structures.json', PATHS/'completed.json']:
        provenance[str(path.relative_to(ROOT))] = sha(path)
    structures = read(PATHS/'structures.json')['LaMnO3']
    records = {point: next(v for v in structures[mode] if v['amplitude'] == amp)
               for point, mode, amp in [('cubic', 'M_z', 0), ('coupled6', 'R_xy_M_z', 6)]}
    for key in KEYS:
        for field in ['numbers', 'cell_A', 'positions_A']:
            assert jobs[key]['structure'][field] == records[jobs[key]['sentinel']][field]
    tangent = np.array(records['coupled6']['derivative_A_per_parameter'])
    paired = {}
    for level in ['cut0_k2', 'cut1_k2']:
        cubic = cases[level+'__cubic']['prediction']
        distorted = cases[level+'__coupled6']['prediction']
        paired[level] = dict(relative_energy_meV_per_atom=1000*(distorted['energy_total_eV']-cubic['energy_total_eV'])/40,
                             directional_derivative_meV_per_atom_per_degree=-1000*float(np.sum(np.array(distorted['forces_eV_per_A'])*tangent))/40)
    changes = {}
    for point in ['cubic', 'coupled6']:
        a, b = [cases[level+'__'+point]['prediction'] for level in ['cut0_k2', 'cut1_k2']]
        values = dict(absolute_energy_eV_per_atom=abs(a['energy_total_eV']-b['energy_total_eV'])/40,
                      force_max_component_eV_per_A=float(np.max(abs(np.array(a['forces_eV_per_A'])-np.array(b['forces_eV_per_A'])))),
                      stress_max_component_GPa=float(np.max(abs(np.array(a['stress_tension_positive_GPa'])-np.array(b['stress_tension_positive_GPa'])))))
        changes[point] = dict(values=values, original_decisions={k: v <= protocol['thresholds'][k] for k, v in values.items()})
    relative_change = abs(paired['cut0_k2']['relative_energy_meV_per_atom']-paired['cut1_k2']['relative_energy_meV_per_atom'])/1000
    models = []
    for key, expected in path_end['result_sha256'].items():
        if not key.startswith('LaMnO3__'):
            continue
        source = PATHS/(key+'.json')
        assert sha(source) == expected
        data = read(source)
        assert data['system'] == 'LaMnO3' and data['run'] in pp['runs']
        point = next(v for v in data['curves']['R_xy_M_z']['values'] if v['amplitude'] == 6)
        cubic = next(v for v in data['curves']['M_z']['values'] if v['amplitude'] == 0)
        delta = (point['energy_total_eV']-cubic['energy_total_eV'])/40
        assert abs(cubic['energy_total_eV']-data['reference_energy_total_eV']) <= 1e-7
        assert abs(delta-point['relative_energy_eV_per_atom']) <= 1e-9
        values = dict(relative_energy_meV_per_atom=1000*delta,
                      directional_derivative_meV_per_atom_per_degree=1000*point['directional_derivative_eV_per_parameter']/40)
        models.append(dict(key=key, run=data['run'], **values,
                           differences_by_DFT_level={level: {k: v-reference[k] for k, v in values.items()} for level, reference in paired.items()}))
        provenance[str(source.relative_to(ROOT))] = expected
    assert len(models) == 20 and len({m['key'] for m in models}) == 20
    result = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), completed_sentinel_cases=4, expected_sentinel_cases=10,
                  remaining_registered_cases=sorted(set(jobs)-KEYS), profile=protocol['profiles']['LaMnO3'],
                  cases=cases, first_cutoff_comparison=changes, relative_energy_change_eV_per_atom=relative_change,
                  relative_energy_original_condition_passed=relative_change <= protocol['thresholds']['relative_energy_eV_per_atom'],
                  original_thresholds=protocol['thresholds'], DFT_pairs=paired, all_original_models=models,
                  energy_sign_agreement_by_level={level: sum(bool(np.sign(m['relative_energy_meV_per_atom']) == np.sign(v['relative_energy_meV_per_atom'])) for m in models) for level, v in paired.items()},
                  sources_sha256=provenance, full_reference_accepted=False, production_authorized=False,
                  scope='First two cutoff levels only, two fixed 40-atom structures, all 20 original model predictions. Post hoc diagnostic, no confidence intervals, model ranking, Hessian, phonon or phase claim. Final cutoff and kmesh pairs remain required. Native CHGNet repeatability limitations remain.')
    for name, expected in provenance.items():
        assert sha(ROOT/name) == expected
    OUT.mkdir()
    (OUT/'replay.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(OUT/'replay.json'), sha256=sha(OUT/'replay.json'), cases=4, models=20,
                          DFT_pairs=paired, first_cutoff_comparison=changes, full_reference_accepted=False)))


if __name__ == '__main__':
    main()
