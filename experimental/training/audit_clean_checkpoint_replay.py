"""Read-only numerical audit of completed clean-environment prediction replay.

No model/evaluator imports: compare every saved component and independently
reconstruct errors and scores from prediction/target arrays.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import zipfile

import numpy as np

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
BASE = ROOT / 'results/clean_checkpoint_replay_20261118'
ENV = ROOT / '.reproduction/clean_20261118'
OUT = ROOT / 'results/clean_checkpoint_replay_audit_20261118'
TASKS = ('energy_eV_per_atom', 'forces_eV_per_A', 'stress_GPa', 'magnetic_muB')
SCALES = dict(zip(TASKS[:3], ('energy', 'forces', 'stress')))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    if OUT.exists():
        raise FileExistsError('Never overwrite a completed audit: ' + str(OUT))
    protocol = read(BASE / 'protocol.json')
    completed = read(BASE / 'completed.json')
    assert completed['protocol_sha256'] == sha(BASE / 'protocol.json')
    assert len(protocol['runs']) == completed['models'] == 9
    assert completed['predictions'] == 270
    for relative, expected in protocol['copied_sha256'].items():
        assert sha(BASE / relative) == expected, relative
    for name, expected in completed['environment'].items():
        source = {'protocol_sha256': 'protocol.json',
                  'completion_sha256': 'completed.json',
                  'import_audit_sha256': 'import_audit.json'}[name]
        assert sha(ENV / source) == expected
    original_rows = read_rows(BASE / 'reference/test.jsonl')
    assert len(original_rows) == len({r['frame_id'] for r in original_rows}) == 30
    files = [BASE / 'protocol.json', BASE / 'completed.json',
             ENV / 'protocol.json', ENV / 'completed.json', ENV / 'import_audit.json']
    files += [BASE / relative for relative in protocol['copied_sha256']
              if relative.startswith('reference/')]
    model_results = []
    comparisons = 0
    component_counts = dict.fromkeys(TASKS, 0)
    for run in protocol['runs']:
        name = run['variant'] + '_seed' + str(run['seed'])
        receipt_path = BASE / (name + '.json')
        assert sha(receipt_path) == completed['model_receipts_sha256'][name]
        receipt = read(receipt_path)
        new_path = BASE / 'predictions' / (name + '.jsonl')
        assert sha(new_path) == receipt['predictions_sha256']
        new = read_rows(new_path)
        old = read_rows(BASE / 'reference' / (name + '.test.predictions.jsonl'))
        assert len(new) == len(old) == receipt['cases'] == 30
        family = 'chgnet' if 'chgnet' in run['variant'] else 'mace'
        tolerance = protocol['comparison_tolerances'][family]
        score_limit = protocol['score_absolute_tolerances'][family]
        maxima = dict.fromkeys(TASKS, 0.0)
        passed = []
        by_formula = {}
        for index, (actual, expected, original) in enumerate(zip(new, old, original_rows)):
            assert set(actual) == set(expected)
            for key in ('frame_id', 'formula', 'material_id', 'n_atoms'):
                assert actual[key] == expected[key] == original[key]
            assert actual['labeled_magnetic_atom_indices'] == expected['labeled_magnetic_atom_indices']
            for group in ('predicted', 'target', 'errors'):
                assert set(actual[group]) == set(expected[group]) == set(TASKS)
            frame_pass = True
            recomputed_scores = []
            differences = {}
            for record in (actual, expected):
                total = 0.0
                for task in TASKS:
                    prediction, target = record['predicted'][task], record['target'][task]
                    if prediction is None:
                        assert target is None and record['errors'][task] is None
                        continue
                    x, y = np.asarray(prediction), np.asarray(target)
                    assert x.shape == y.shape and x.size > 0
                    assert np.isfinite(x).all() and np.isfinite(y).all()
                    delta = x - y
                    mse, mae = float(np.mean(delta ** 2)), float(np.mean(abs(delta)))
                    err = record['errors'][task]
                    assert err['components'] == x.size
                    np.testing.assert_allclose([mae, mse], [err['mae'], err['mse']], rtol=1e-12, atol=1e-12)
                    if task in SCALES:
                        total += mse / protocol['scales'][SCALES[task]] ** 2
                np.testing.assert_allclose(total, record['normalized_efs_score'], rtol=1e-12, atol=1e-12)
                recomputed_scores.append(total)
            for task in TASKS:
                x, y = actual['predicted'][task], expected['predicted'][task]
                assert (x is None) == (y is None)
                assert actual['target'][task] == expected['target'][task]
                if x is None:
                    continue
                x, y = np.asarray(x), np.asarray(y)
                assert x.shape == y.shape
                difference = abs(x - y)
                differences[task] = float(np.max(difference))
                maxima[task] = max(maxima[task], differences[task])
                component_counts[task] += int(x.size)
                frame_pass = frame_pass and bool(np.all(difference <= tolerance['atol'] + tolerance['rtol'] * abs(y)))
            score_difference = abs(recomputed_scores[0] - recomputed_scores[1])
            frame_pass = frame_pass and score_difference <= score_limit
            stored_check = receipt['checks'][index]
            assert stored_check['frame_id'] == actual['frame_id']
            assert stored_check['passed'] == frame_pass
            for task, value in differences.items():
                np.testing.assert_allclose(value, stored_check['maximum_absolute_differences'][task], atol=1e-12, rtol=0)
            passed.append(frame_pass)
            by_formula.setdefault(actual['formula'], []).append(recomputed_scores[0])
            comparisons += 1
        balanced = float(np.mean([np.mean(scores) for scores in by_formula.values()]))
        np.testing.assert_allclose(balanced, receipt['aggregate']['material_balanced_efs_score'], rtol=1e-12, atol=1e-12)
        assert receipt['passed'] == all(passed)
        model_results.append(dict(model=name,frames=30,passed_frames=sum(passed),
                                  maximum_absolute_prediction_differences=maxima,
                                  independently_recomputed_material_balanced_score=balanced,
                                  prediction_parity_passed=all(passed)))
        files.extend([receipt_path, new_path])
    parity = all(row['prediction_parity_passed'] for row in model_results)
    assert comparisons == 270 and completed['passed'] == parity
    OUT.mkdir()
    audit = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 independent_audit_completed=True,prediction_parity_passed=parity,
                 models=9,frame_comparisons=comparisons,component_counts=component_counts,
                 model_results=model_results,auditor_source_sha256=sha(Path(__file__)),
                 replay_completion_sha256=sha(BASE/'completed.json'),
                 scope='Same-host isolated-package checkpoint inference replay only; no retraining, external-set replay, new DFT validation or independent hardware claim.')
    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False))
    files.extend([OUT / 'audit.json', Path(__file__)])
    with zipfile.ZipFile(OUT / 'audit_evidence.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
        manifest = {}
        for path in files:
            relative = str(path.relative_to(ROOT))
            content = path.read_bytes()
            archive.writestr(relative, content)
            manifest[relative] = hashlib.sha256(content).hexdigest()
        archive.writestr('manifest.json', json.dumps(manifest, indent=2))
    print(json.dumps(dict(independent_audit_completed=True,prediction_parity_passed=parity,
                         frame_comparisons=comparisons,component_counts=component_counts,
                         archive_sha256=sha(OUT/'audit_evidence.zip'))))


if __name__ == '__main__':
    main()
