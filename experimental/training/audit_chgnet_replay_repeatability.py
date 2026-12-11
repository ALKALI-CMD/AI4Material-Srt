"""Independent saved-array audit for the full CHGNet repeatability panel."""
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
BASE = ROOT / 'results/chgnet_replay_repeatability_20261118'
PREVIOUS = ROOT / 'results/clean_checkpoint_replay_20261118'
OUT = ROOT / 'results/chgnet_replay_repeatability_audit_20261118'
TASKS = ['energy_eV_per_atom','forces_eV_per_A','stress_GPa','magnetic_muB']
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
rows = lambda p: [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def compare(left, right, protocol):
    assert len(left) == len(right) == 90
    maximum = dict.fromkeys(TASKS, 0.0)
    passed = exact = 0
    max_score = 0.0
    failed_frames = []
    for index, (a, b) in enumerate(zip(left, right)):
        for key in ['frame_id','formula','material_id','n_atoms','labeled_magnetic_atom_indices']:
            assert a[key] == b[key]
        assert a['target'] == b['target']
        assert set(a['predicted']) == set(b['predicted']) == set(TASKS)
        gate = bit_equal = True
        tol = protocol['comparison_tolerances']
        for task in TASKS:
            x, y = a['predicted'][task], b['predicted'][task]
            assert (x is None) == (y is None)
            if x is None:
                continue
            x, y = np.asarray(x), np.asarray(y)
            assert x.shape == y.shape and x.size > 0
            assert np.isfinite(x).all() and np.isfinite(y).all()
            difference = abs(x-y)
            maximum[task] = max(maximum[task],float(difference.max()))
            gate = gate and bool(np.all(difference <= tol['atol'] + tol['rtol'] * abs(y)))
            bit_equal = bit_equal and np.array_equal(x,y)
        score = abs(a['normalized_efs_score']-b['normalized_efs_score'])
        max_score = max(max_score,score)
        gate = gate and score <= protocol['score_absolute_tolerance']
        bit_equal = bit_equal and score == 0
        passed += int(gate); exact += int(bit_equal)
        if not gate:
            failed_frames.append(dict(index=index,frame_id=a['frame_id']))
    return dict(frame_comparisons=90,passed_original_tolerances=passed,
                exactly_equal_frames=exact,maximum_absolute_prediction_differences=maximum,
                maximum_score_difference=max_score,failed_frames=failed_frames)


def main():
    assert not OUT.exists(), 'Never overwrite an existing audit'
    protocol = read(BASE/'protocol.json'); completion = read(BASE/'completed.json')
    assert completion['protocol_sha256'] == sha(BASE/'protocol.json')
    assert sha(ROOT/'experimental/training/diag_chgnet_replay_repeatability.py') == protocol['source_sha256']
    assert sha(PREVIOUS/'protocol.json') == protocol['replay_protocol_sha256']
    assert completion['predictions'] == protocol['expected_predictions'] == 720
    scales = read(PREVIOUS/'protocol.json')['scales']
    data = {}; states = {}; graphs = {}; runtimes = {}; files = [BASE/'protocol.json',BASE/'completed.json']
    prediction_count = 0
    for environment in protocol['environments']:
        for mode in protocol['modes']:
            name = environment + '__' + mode; folder = BASE/name
            assert sha(folder/'completed.json') == completion['condition_completion_sha256'][name]
            completed = read(folder/'completed.json')
            assert sha(folder/'runtime.json') == completed['runtime_sha256']
            runtime = read(folder/'runtime.json'); runtimes[name] = runtime
            assert runtime['deterministic'] == (mode == 'float32_deterministic')
            assert runtime['default_dtype'] == 'torch.float32' and runtime['torch_threads'] == 2
            files += [folder/'completed.json',folder/'runtime.json']
            for repeat in range(2):
                key = (environment,mode,repeat); data[key] = []
                for run in protocol['runs']:
                    model = run['variant']+'_seed'+str(run['seed'])
                    stem = model+'__repeat'+str(repeat)
                    receipt_path = folder/(stem+'.json'); path = folder/(stem+'.jsonl')
                    assert sha(receipt_path) == completed['receipts_sha256'][stem]
                    receipt = read(receipt_path)
                    assert receipt['run'] == run and receipt['repeat'] == repeat
                    assert sha(path) == receipt['predictions_sha256']
                    values = rows(path); assert len(values) == receipt['frames'] == 30
                    assert receipt['state_sha256'] == states.setdefault(model,receipt['state_sha256'])
                    assert receipt['graph_sha256'] == graphs.setdefault(model,receipt['graph_sha256'])
                    for value in values:
                        assert set(value['predicted']) == set(value['target']) == set(value['errors']) == set(TASKS)
                        score = 0.0
                        for task in TASKS:
                            predicted, target = value['predicted'][task], value['target'][task]
                            if predicted is None:
                                assert target is None and value['errors'][task] is None
                                continue
                            x, y = np.asarray(predicted),np.asarray(target)
                            assert x.shape == y.shape and x.size > 0
                            assert np.isfinite(x).all() and np.isfinite(y).all()
                            difference = x-y
                            mae,mse = float(np.mean(abs(difference))),float(np.mean(difference**2))
                            err = value['errors'][task]
                            assert err['components'] == x.size
                            np.testing.assert_allclose([mae,mse],[err['mae'],err['mse']],atol=1e-12,rtol=1e-12)
                            if task in TASKS[:3]:
                                scale_name = dict(zip(TASKS[:3],['energy','forces','stress']))[task]
                                score += mse/scales[scale_name]**2
                        np.testing.assert_allclose(score,value['normalized_efs_score'],atol=1e-12,rtol=1e-12)
                    data[key] += values; prediction_count += len(values)
                    files += [receipt_path,path]
    first = next(iter(runtimes.values()))
    for name,runtime in runtimes.items():
        for field in ['package_versions','chgnet_module_sha256','torch_threads','default_dtype',
                      'cuda_build','cudnn_version','matmul_allow_tf32','cudnn_allow_tf32','gpu']:
            assert runtime[field] == first[field],(name,field)
    assert prediction_count == 720
    comparisons = []
    def add(kind,left,right,require_exact=False):
        result = compare(data[left],data[right],protocol)
        comparisons.append(dict(kind=kind,left=left,right=right,require_exact=require_exact,**result))
    for environment in protocol['environments']:
        for mode in protocol['modes']:
            add('within_environment_repeat',(environment,mode,0),(environment,mode,1),mode=='float32_deterministic')
    for mode in protocol['modes']:
        for repeat in range(2):
            add('cross_environment',('working',mode,repeat),('clean',mode,repeat),mode=='float32_deterministic')
    for environment in protocol['environments']:
        for repeat in range(2):
            add('default_vs_deterministic',(environment,'float32_default',repeat),(environment,'float32_deterministic',repeat))
        reference = []
        for run in protocol['runs']:
            name = run['variant']+'_seed'+str(run['seed'])
            path = PREVIOUS/('reference' if environment=='working' else 'predictions')/(name+('.test.predictions.jsonl' if environment=='working' else '.jsonl'))
            reference += rows(path);files.append(path)
        reference_key = (environment,'historical',0);data[reference_key] = reference
        for repeat in range(2):
            add('default_vs_historical',(environment,'float32_default',repeat),reference_key)
    deterministic_checks = [c for c in comparisons if c['require_exact']]
    deterministic_pass = all(c['exactly_equal_frames']==90 for c in deterministic_checks)
    assert len(deterministic_checks) == 4
    audit = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        audited_predictions=720,comparisons=comparisons,
        deterministic_exact_comparisons=sum(c['exactly_equal_frames'] for c in deterministic_checks),
        deterministic_required_comparisons=360,deterministic_repeat_and_environment_parity_passed=deterministic_pass,
        weights_and_graphs_identical=True,installed_chgnet_code_and_runtime_settings_checked=True,
        protocol_sha256=sha(BASE/'protocol.json'),completion_sha256=sha(BASE/'completed.json'),
        auditor_source_sha256=sha(Path(__file__)),
        scope='Same-host float32 inference repeatability. Original default-computation replay failures remain unchanged. This does not validate physical predictions or reproduce training.')
    OUT.mkdir();(OUT/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))
    files += [OUT/'audit.json',Path(__file__),ROOT/'experimental/training/diag_chgnet_replay_repeatability.py']
    with zipfile.ZipFile(OUT/'audit_evidence.zip','x',zipfile.ZIP_DEFLATED) as archive:
        manifest = {}
        for path in dict.fromkeys(files):
            content = path.read_bytes();relative = str(path.relative_to(ROOT))
            archive.writestr(relative,content);manifest[relative] = hashlib.sha256(content).hexdigest()
        archive.writestr('manifest.json',json.dumps(manifest,indent=2))
    print(json.dumps(dict(audited_predictions=720,deterministic_exact_comparisons=audit['deterministic_exact_comparisons'],
        deterministic_repeat_and_environment_parity_passed=deterministic_pass,archive_sha256=sha(OUT/'audit_evidence.zip'),
        comparison_summary=[{k:c[k] for k in ['kind','left','right','passed_original_tolerances','exactly_equal_frames','maximum_absolute_prediction_differences']} for c in comparisons])))


if __name__ == '__main__':
    main()
