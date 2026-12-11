"""Scientific failure/coverage guards using archived, actual SCF evidence."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import json
import pytest
import verify_eigenfloor_panel_20261119 as verifier

ROOT = Path(__file__).resolve().parents[2]
ARCHIVES = {
    'qe_eigenfloor_panel_registration_20261119.zip': '0249ffe0e9eadd74372443f769d107afb11653afad4cefc97d2112a42955f46a',
    'qe_eigenfloor_GPU_analysis_20261119.zip': '09c15ea2fcdd5a8f144c9c113b06158bc0b4a0652ccecef560268d3290e0135e',
}


@pytest.fixture(scope='module')
def evidence():
    content = {}
    for name, digest in ARCHIVES.items():
        values = verifier.archive_content(ROOT / 'artifacts/physical-study-20261117' / name, digest)
        for key in set(content) & set(values):
            assert content[key] == values[key]
        content.update(values)
    return content


def actual_inputs(content):
    folder = verifier.BASE + '/GPU_1e-13_r0'
    return [content[folder + '/' + n] for n in ['input.in', 'pw.out', 'scratch/reference.save/data-file-schema.xml']]


def test_actual_preflight_retains_entire_registered_matrix(evidence):
    result = verifier.replay(evidence.__getitem__, full=False)
    assert len(result['cases']) == 12 and len(result['comparisons']) == 24
    assert result['counts'] == dict(validated=4, failed=2, pending=6,
                                   comparisons_passed=4, comparisons_failed=2, comparisons_unavailable_or_pending=18)
    assert not result['full_panel_verified'] and not result['production_runtime_approved']
    failures = [r for r in result['cases'] if r['status'] == 'failed']
    assert all(r['diagnostics']['last_started_iteration'] == 76 and not r['prediction_available'] for r in failures)
    assert all(not row['passed'] for row in result['comparisons'] if not row['available'])


def test_incomplete_actual_evidence_cannot_be_a_full_verification(evidence):
    with pytest.raises(ValueError, match='pending case'):
        verifier.replay(evidence.__getitem__, full=True)


def test_actual_gpu_xml_text_replay(evidence):
    inp, raw, xml = actual_inputs(evidence)
    result = verifier.decode(inp.decode(), raw.decode(), xml, 'GPU')
    receipt = json.loads(evidence[verifier.BASE + '/GPU_1e-13_r0/completed.json'])
    assert result['prediction'] == receipt['decoded']['prediction']
    assert result['iterations'] == 168


def test_wrong_device_rejected(evidence):
    inp, raw, xml = actual_inputs(evidence)
    with pytest.raises(ValueError, match='Device mismatch'):
        verifier.decode(inp.decode(), raw.decode(), xml, 'CPU')


def test_nonconverged_xml_rejected(evidence):
    inp, raw, xml = actual_inputs(evidence)
    changed = xml.replace(b'<convergence_achieved>true</convergence_achieved>', b'<convergence_achieved>false</convergence_achieved>')
    assert changed != xml
    with pytest.raises(ValueError, match='SCF threshold'):
        verifier.decode(inp.decode(), raw.decode(), changed, 'GPU')


def test_fatal_log_cannot_be_decoded_as_success(evidence):
    inp, raw, xml = actual_inputs(evidence)
    with pytest.raises(ValueError, match='terminal SCF'):
        verifier.decode(inp.decode(), raw.decode() + '\nError in routine c_bands (1):\n', xml, 'GPU')


def test_partial_force_array_rejected(evidence):
    inp, raw, xml = actual_inputs(evidence)
    result = verifier.decode(inp.decode(), raw.decode(), xml, 'GPU')['prediction']
    changed = dict(result, forces_eV_per_A=result['forces_eV_per_A'][:-1])
    with pytest.raises(ValueError, match='shape'):
        verifier.differences(result, changed)


def test_nonfinite_energy_rejected(evidence):
    inp, raw, xml = actual_inputs(evidence)
    result = verifier.decode(inp.decode(), raw.decode(), xml, 'GPU')['prediction']
    with pytest.raises(ValueError, match='Nonfinite'):
        verifier.differences(result, dict(result, energy_total_eV=float('nan')))


def test_changed_registered_threshold_rejected(evidence):
    content = dict(evidence); path = verifier.BASE + '/protocol.json'
    protocol = json.loads(content[path]); protocol['absolute_EFS_and_printed_moment_limit'] = 1e-6
    content[path] = json.dumps(protocol).encode()
    with pytest.raises(ValueError, match='protocol changed'):
        verifier.replay(content.__getitem__, full=False)


def test_corrupt_raw_output_rejected(evidence):
    content = dict(evidence); path = verifier.BASE + '/GPU_1e-13_r0/pw.out'
    content[path] += b'changed'
    with pytest.raises(ValueError, match='artifact changed'):
        verifier.replay(content.__getitem__, full=False)


def test_failed_case_cannot_carry_accepted_prediction(evidence):
    content = dict(evidence); path = verifier.BASE + '/GPU_1e-15_r0/completed.json'
    receipt = json.loads(content[path]); receipt['decoded'] = {'prediction': {}}
    content[path] = json.dumps(receipt).encode()
    with pytest.raises(ValueError, match='Failed case carries'):
        verifier.replay(content.__getitem__, full=False)


def test_archive_digest_mismatch_rejected():
    path = ROOT / 'artifacts/physical-study-20261117' / next(iter(ARCHIVES))
    with pytest.raises(ValueError, match='digest mismatch'):
        verifier.archive_content(path, '0' * 64)
