"""Deliver the exact twenty-model primary study, retaining all selection records."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import os
import zipfile
import evaluate_bounded_test as evaluation

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
OUT=ROOT/'results/primary_model_panel_delivery_20261118'
TRAIN=ROOT/'results/bounded_training_20261116'
TEST=ROOT/'results/bounded_test_20261116'
PATHS=ROOT/'results/distortion_paths_20261116'
CONFIG=ROOT/'configs/training/bounded_20261116'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def state_hash(model):
    result=hashlib.sha256()
    for key,tensor in sorted(model.state_dict().items()):
        result.update(key.encode());result.update(tensor.detach().cpu().numpy().tobytes())
    return result.hexdigest()


def main():
    assert not OUT.exists()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    torch.set_num_threads(1)
    runs,registration=evaluation.locked_runs(ROOT)
    test=read(TEST/'protocol.json');paths=read(PATHS/'protocol.json')
    assert test['training_registration']==registration==paths['training_registration']
    key=lambda run:run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
    assert {key(r):r for r in runs}=={key(r):r for r in paths['runs'] if r.get('output')}
    assert {key(r):r for r in test['runs']}=={key(r):r for r in paths['runs']}
    assert len(test['runs'])==20 and test['selection_frozen']
    assert sha(ROOT/'experimental/training/evaluate_bounded_test.py')==test['script_sha256']
    # Load only packaged initial assets on CPU, with the original inference dtypes.
    assets={'mace':ROOT/'results/clean_checkpoint_replay_20261118/assets/mace_mp_small.model',
            'chgnet':ROOT/'repro/chgnet/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar'}
    from mace.calculators import MACECalculator
    from chgnet.model.model import CHGNet
    calc=MACECalculator(model_paths=str(assets['mace']),device='cpu',default_dtype='float64')
    mace_hash=state_hash(calc.models[0]);del calc
    torch.set_default_dtype(torch.float32)
    chg=CHGNet.from_file(str(assets['chgnet']));chg_hash=state_hash(chg);del chg
    hashes={'mace':mace_hash,'chgnet':chg_hash}
    assert hashes==test['foundation_state_dict_sha256']==paths['initialization_hashes']
    items={}
    def add(path,name=None):
        path=Path(path);assert path.is_file(),path
        name=name or str(path.relative_to(ROOT))
        if name in items:assert items[name]==path
        items[name]=path
    add(Path(__file__))
    for name in registration['source_sha256']:add(ROOT/name)
    for name in paths['scripts_sha256']:add(ROOT/'experimental/.original'/name)
    for name in ['README.md','pyproject.toml']:add(ROOT/name)
    for p in CONFIG.glob('*.json'):add(p)
    all_training_runs=sorted(p for p in TRAIN.iterdir() if p.is_dir() and (p/'manifest.json').exists())
    assert len(all_training_runs)==24
    for folder in all_training_runs:
        rows=[json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
        assert [row['epoch'] for row in rows]==list(range(1,21))
        for name in ['manifest.json','completed.json','history.jsonl','initial_validation.json']:
            add(folder/name)
        for suffix in ['.log','.verified.json','.job.json']:add(TRAIN/(folder.name+suffix))
    for name in ['completed.json','status.json','search_outcomes.json','replication_outcomes.json']:add(TRAIN/name)
    inventory={}
    for run in runs:
        folder=ROOT/run['output'];add(folder/'best.pt')
        inventory[key(run)]={**run,'checkpoint_member':str((folder/'best.pt').relative_to(ROOT)),
                             'configuration_member':str((folder/'manifest.json').relative_to(ROOT))}
    for family,path in assets.items():
        name='assets/'+path.name;add(path,name)
        inventory['frozen_'+family]=dict(variant='frozen_'+family,seed=None,checkpoint_member=name,
                                       checkpoint_sha256=sha(path),initialization_state_dict_sha256=hashes[family])
    for run in test['runs']:
        name=key(run);result=read(TEST/(name+'.json'));pred=TEST/(name+'.predictions.jsonl')
        assert result['run']==run and sha(pred)==result['predictions_sha256']
        assert sum(bool(line.strip()) for line in pred.read_text().splitlines())==30
        add(TEST/(name+'.json'));add(pred)
    for name in ['protocol.json','completed.json']:add(TEST/name);add(PATHS/name)
    for name in ['train.jsonl','validation.jsonl','test.jsonl','manifest.json']:add(ROOT/'data/mptrj/prepared'/name)
    for name in ['requirements.torch.lock','requirements.non_torch.lock','protocol.json','completed.json','import_audit.json']:
        add(ROOT/'.reproduction/clean_20261118'/name,'environment/'+name)
    OUT.mkdir()
    delivery=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),models=inventory,
                  selected_checkpoints=18,frozen_baselines=2,training_histories=24,test_predictions=600,
                  foundation_state_hashes_verified_from_packaged_files=hashes,
                  inputs_bundle_sha256='fd9bc338efa059756cc0c9cbe6f97eac0faa673a550398a1aaf1cdaba82ab1ce',
                  source_bundle_sha256='c8eb36479f796ee3a78d8859c507aa2d3f3ffcc4304a14864cccc720d9459500',
                  scope='Exact twenty-model primary panel used by distortion and phonon/MD studies. '
                        'Eighteen validation-selected checkpoints plus two frozen initial models; '
                        'all twenty-four training histories and bounded validation selection records; '
                        'fixed train/validation/test data, original 600 test predictions and training sources. '
                        'CHGNet selected epoch zero for all three seeds. Distinct from the nine-model '
                        'auxiliary-weight-followup delivery. Full external datasets, learning-curve runs, '
                        'every intermediate weight, all physical trajectories and the full twelve-GB '
                        'MPtrj corpus are excluded. Packaging/CPU initialization-state checks do not '
                        'establish fresh retraining, independent hardware reproduction, or physical accuracy.',
                  reuse='Archive members retain original project-relative paths. Use a separate working '
                        'copy for reconstruction, install exact locked dependencies, and explicitly configure '
                        'foundation loading to use packaged assets. The bundled README is a historical '
                        'source file. No existing registered inputs or results were modified.')
    (OUT/'delivery.json').write_text(json.dumps(delivery,indent=2));add(OUT/'delivery.json','delivery.json')
    manifest={name:sha(path) for name,path in items.items()}
    with zipfile.ZipFile(OUT/'primary_models.zip','x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,path in items.items():z.write(path,name)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    # Confirm immutable files did not change during export.
    for name,path in items.items():assert sha(path)==manifest[name]
    receipt=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=len(manifest),
                 bytes=(OUT/'primary_models.zip').stat().st_size,archive_sha256=sha(OUT/'primary_models.zip'),
                 models=20,selected_checkpoints=18,training_histories=24,test_predictions=600)
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
