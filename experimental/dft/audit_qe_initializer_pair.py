"""Independent four-case comparison: two initializers at 1e-10 and 1e-12 Ry.

Run only after both registered 1e-12 calculations have finished. The remaining
1e-14 runs are neither read nor interrupted. No expected scientific outcome is
asserted; original comparison limits are preserved.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import re
import zipfile

import numpy as np
import audit_qe_first_tight_scf as xml_audit

ROOT = xml_audit.ROOT
BASE = xml_audit.BASE
OUT = ROOT/'results/qe_initializer_pair_audit_20261118'
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def normalized_input(text):
    text = re.sub(r"(?m)^(\s*outdir\s*=\s*)'[^']+'", r"\1'OUTDIR'", text)
    text = re.sub(r'(?m)^(\s*conv_thr\s*=\s*)[^\n,]+', r'\1CONV_THR', text)
    return re.sub(r'(?m)^[ \t]*startingwfc[^\n]*\n', '', text)


def parse_magnetic_traces(raw):
    block = raw[raw.rfind('HUBBARD OCCUPATIONS'):]
    moments = {}
    for line in block.splitlines():
        if 'Tr[ns(' not in line:
            continue
        match = re.search(r'Tr\[ns\(\s*(\d+)\)', line)
        index = int(match.group(1))-1
        up, down, total = map(float, line.split('=')[1].split())
        assert abs(up+down-total) <= 3e-5 and index not in moments
        moments[index] = up-down
    assert set(moments) == {1, 6}
    assert moments[1]*moments[6] < 0 and min(abs(v) for v in moments.values()) > .1
    net = float(re.findall(r'^\s*total magnetization\s*=\s*([-+\d.Ee]+)', raw, re.M)[-1])
    assert abs(net) < .1
    return dict(hubbard_3d_moment_muB=[moments[1], moments[6]], total_magnetization_muB=net)


def main():
    assert not OUT.exists()
    protocol = read(BASE/'protocol.json')
    decoded = {}; files = [BASE/'protocol.json', Path(__file__), Path(xml_audit.__file__)]
    specifications = []
    for name in ['atomic_1e-12', 'atomic_random_1e-12']:
        folder = BASE/name
        receipt = folder/'completed.json'
        done = read(receipt)
        assert done['exit_code'] == 0 and done['passed_decode'] and not done['missing_artifacts']
        case = next(c for c in protocol['cases'] if c['name'] == name)
        assert sha(folder/'input.in') == case['input_sha256']
        specifications.append((name, folder, done['decoded'], done['artifacts_sha256']))
        files.append(receipt)
    atomic_receipt = ROOT/'results/qe_atomic_initializer_failure_audit_20261118/audit.json'
    old_atomic = read(atomic_receipt)['atomic_decoded']
    old_atomic_folder = ROOT/'results/qe_io_atomic_start_20261118/SrMnO3/low'
    # Original failure audit archives the raw files, even if its worker stopped
    # before writing a per-case completion. Verify those archived bytes directly.
    with zipfile.ZipFile(atomic_receipt.parent/'failure_evidence.zip') as archive:
        manifest = json.loads(archive.read('manifest.json'))
        old_atomic_hashes = {}
        for name in ['input.in','pw.out','scratch/reference.save/data-file-schema.xml']:
            full = str((old_atomic_folder/name).relative_to(ROOT))
            assert hashlib.sha256(archive.read(full)).hexdigest() == manifest[full] == sha(old_atomic_folder/name)
            old_atomic_hashes[name] = manifest[full]
    specifications.append(('atomic_1e-10', old_atomic_folder, old_atomic, old_atomic_hashes))
    random_receipt = ROOT/'results/qe_phonon_io_preflight_v4_20261118/SrMnO3__low_decoded.json'
    random = read(random_receipt)
    specifications.append(('atomic_random_1e-10', ROOT/random['base'], random['decoded'], random['artifacts_sha256']))
    files.extend([atomic_receipt, random_receipt])
    normalized = []
    for name, folder, expected, hashes in specifications:
        for relative, digest in hashes.items():
            assert sha(folder/relative) == digest
        raw = (folder/'pw.out').read_text()
        assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw
        prediction, solver = xml_audit.decode_xml(folder/'scratch/reference.save/data-file-schema.xml')
        for key, value in prediction.items():
            np.testing.assert_allclose(value, expected['prediction'][key], rtol=0, atol=1e-12)
        magnetic = parse_magnetic_traces(raw)
        assert expected['magnetic_audit']['passed']
        for key, value in magnetic.items():
            np.testing.assert_allclose(value, expected['magnetic_audit'][key], rtol=0, atol=1e-12)
        initializer = re.findall(r'^\s*Starting wfcs are\s+(\d+)\s+(.+)$', raw, re.M)
        assert len(initializer) == 1
        assert ('random' in initializer[0][1]) == ('atomic_random' in name)
        threshold = float(name.rsplit('_', 1)[1]); assert solver['scf_error_Ry'] <= threshold
        solver.update(printed_SCF_force_correction_Ry_per_bohr=float(re.findall(r'Total SCF correction\s*=\s*([\d.Ee+-]+)',raw)[-1]),
                      initializer=initializer, reported_moments=magnetic)
        normalized.append(normalized_input((folder/'input.in').read_text()))
        decoded[name] = dict(prediction=prediction, magnetic=magnetic, solver=solver, raw_sha256=hashes)
        files.extend(folder/n for n in ['input.in','pw.out','process.json','scratch/reference.save/data-file-schema.xml'])
    assert all(value == normalized[0] for value in normalized)
    comparisons = []
    pairs = [('atomic_1e-10','atomic_random_1e-10'), ('atomic_1e-12','atomic_random_1e-12'),
             ('atomic_1e-10','atomic_1e-12'), ('atomic_random_1e-10','atomic_random_1e-12')]
    for left, right in pairs:
        differences = {}
        for category in ['prediction','magnetic']:
            for key in decoded[left][category]:
                a,b = np.asarray(decoded[left][category][key]),np.asarray(decoded[right][category][key])
                assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
                differences[key] = float(np.max(abs(a-b)))
        comparisons.append(dict(left=left,right=right,differences=differences,
                                within_original_absolute_1e7_limits=all(v<=1e-7 for v in differences.values())))
    ratios = {key:comparisons[1]['differences'][key]/value if value else None
              for key,value in comparisons[0]['differences'].items()}
    OUT.mkdir()
    audit = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        independently_decoded_XML_cases=4, normalized_inputs_equal_except_initializer_threshold_outdir=True,
        cases=decoded, comparisons=comparisons, cross_initializer_1e12_over_1e10_difference_ratio=ratios,
        protocol_sha256=sha(BASE/'protocol.json'), reporting_units='ASE CODATA 2006 E/F/S, as registered; this is not QE internal constants.',
        scope='Only two initializers at 1e-10 and 1e-12 Ry. The two 1e-14 cases remain outside this receipt. Differences are not errors against exact DFT, proof of distinct electronic states, full I/O parity, or production approval. Magnetic traces have finite printed precision.')
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');files.append(OUT/'audit.json')
    with zipfile.ZipFile(OUT/'audit_evidence.zip','x',zipfile.ZIP_DEFLATED) as archive:
        manifest = {}
        for path in files:
            relative = str(path.relative_to(ROOT));data = path.read_bytes()
            archive.writestr(relative,data);manifest[relative] = hashlib.sha256(data).hexdigest()
        archive.writestr('manifest.json',json.dumps(manifest,indent=2))
    print(json.dumps(dict(comparisons=comparisons,ratios=ratios,archive_sha256=sha(OUT/'audit_evidence.zip'))))


if __name__ == '__main__':
    main()
