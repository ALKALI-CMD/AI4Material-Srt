"""Register nested material-group learning curves before held-out evaluation."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import collections
import hashlib
import json
import math
from pathlib import Path
import time

from evaluate_bounded_test import ROOT, dump, locked_runs, read, sha


def main():
    runs, registration = locked_runs(ROOT)
    folder = ROOT/'data/mptrj/learning_curve_20261116'
    configs = ROOT/'configs/training/learning_curve_20261116'
    if folder.exists() or configs.exists():
        raise FileExistsError('Inspect the existing learning-curve registration before making changes')
    original = ROOT/'data/mptrj/prepared'
    lines = (original/'train.jsonl').read_text().splitlines()
    records = [json.loads(line) for line in lines]
    formulas = sorted({row['formula'] for row in records})
    ordered_ids = {}
    for formula in formulas:
        identifiers = {row['material_id'] for row in records if row['formula'] == formula}
        ordered_ids[formula] = sorted(identifiers, key=lambda value:
            hashlib.sha256(f'20261116|{formula}|{value}'.encode()).hexdigest())
    folder.mkdir(); configs.mkdir()
    subsets, planned_runs = {}, []
    for fraction in [.25, .5]:
        name = f'group{int(100*fraction)}'
        selected_ids = {formula:values[:max(1, math.ceil(fraction*len(values)))] for formula,values in ordered_ids.items()}
        indices = [i for i,row in enumerate(records) if row['material_id'] in selected_ids[row['formula']]]
        subset = folder/name; subset.mkdir()
        (subset/'train.jsonl').write_text(''.join(lines[i]+'\n' for i in indices))
        for split in ['validation', 'test']:
            (subset/f'{split}.jsonl').write_bytes((original/f'{split}.jsonl').read_bytes())
        counts = {}
        for formula in formulas:
            rows = [records[i] for i in indices if records[i]['formula'] == formula]
            counts[formula] = dict(structures=len(rows), material_ids=selected_ids[formula],
                                   magnetic_labeled_structures=sum(any(r['magnetic_mask']) for r in rows))
        if not any(any(records[i]['magnetic_mask']) for i in indices):
            raise ValueError('Registered subset has no magnetic supervision')
        subsets[name] = dict(requested_material_group_fraction=fraction, structures=len(indices),
            by_formula=counts, path=str(subset.relative_to(ROOT)),
            split_sha256={split:sha(subset/f'{split}.jsonl') for split in ['train', 'validation', 'test']})
        for run in runs:
            if run['variant'] not in ['efs', 'auxiliary', 'fusion']:
                continue
            cfg = dict(read(ROOT/run['output']/'manifest.json')['config'])
            cfg.update(data_dir=str(subset.relative_to(ROOT)), evaluate_test=False)
            tag = f"{name}_{run['variant']}_seed{run['seed']}"
            config_path = configs/(tag+'.json'); dump(config_path, cfg)
            planned_runs.append(dict(name=tag, subset=name, variant=run['variant'], seed=run['seed'],
                config=str(config_path.relative_to(ROOT)), config_sha256=sha(config_path),
                output='results/learning_curve_20261116/'+tag,
                epochs=cfg['epochs'], optimizer_updates=cfg['epochs']*len(indices)))
    protocol = dict(created_unix=time.time(), script_sha256=sha(Path(__file__)), training_registration=registration,
        variants=['efs', 'auxiliary', 'fusion'], seeds=[17, 29, 43], subsets=subsets, planned_runs=planned_runs,
        full_data_runs=[r for r in runs if r['variant'] in ['efs', 'auxiliary', 'fusion']],
        selection='Nested whole material-ID groups ordered by SHA256(20261116|formula|ID); ceil(fraction*groups) per formula; no label or prediction-based sample selection',
        hyperparameters='Reuse each variant learning rate and losses selected in the full-data bounded study; no subset-specific search',
        budget='20 epochs at each size; equal data and updates across variants at a given size, not equal updates across sizes',
        scales='Computed from each training subset only; compare physical-unit validation metrics across sizes, not differently normalized scores',
        checkpoint_selection='Minimum validation normalized E/F/S score including initialization; test remains unavailable during training',
        scope='Training-size sensitivity conditional on full-data hyperparameter selection; MPtrj overlaps foundation pretraining; CsPbI3 has only one train material ID and stays fully represented',
        initial_test_outputs_exist=(ROOT/'results/bounded_test_20261116').exists(),
        max_parallel_jobs=2, cuda_visible_devices='0')
    if protocol['initial_test_outputs_exist']:
        raise ValueError('This registration was intended to precede first held-out predictions')
    dump(configs/'preregistration.json', protocol)
    print(json.dumps(dict(subsets={k:v['structures'] for k,v in subsets.items()}, runs=len(planned_runs),
                          no_test_predictions=True)), flush=True)


if __name__ == '__main__':
    main()
