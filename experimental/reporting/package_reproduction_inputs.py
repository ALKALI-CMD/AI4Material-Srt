"""Export the small fixed training split, initialization assets and environment locks."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import zipfile

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
OUT=ROOT/'results/reproduction_inputs_delivery_20261118'
ENV=ROOT/'.reproduction/clean_20261118'
REPLAY=ROOT/'results/clean_checkpoint_replay_20261118'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert not OUT.exists()
    env=read(ENV/'protocol.json');replay=read(REPLAY/'protocol.json')
    assert sha(ENV/'protocol.json')==replay['clean_environment_protocol_sha256']
    split=ROOT/'data/mptrj/prepared';manifest=read(split/'manifest.json')
    assert sha(ROOT/'data/mptrj/three_materials.jsonl')==manifest['source_sha256']
    sample_run=read(ROOT/replay['runs'][0]['output']/'manifest.json')
    counts={}
    for name,expected in [('train',260),('validation',51),('test',30)]:
        p=split/(name+'.jsonl');assert sha(p)==sample_run['split_sha256'][name]
        counts[name]=sum(bool(line.strip()) for line in p.read_text().splitlines());assert counts[name]==expected
    mace=REPLAY/'assets/mace_mp_small.model'
    assert sha(mace)==replay['copied_sha256']['assets/mace_mp_small.model']
    chg=ROOT/'repro/chgnet/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar'
    # Compare the installed isolated package's bundled initialization with the pinned repository file.
    installed=list((ENV/'venv/lib').glob('python*/site-packages/chgnet/pretrained/0.3.0/'+chg.name))
    assert len(installed)==1 and sha(installed[0])==sha(chg)
    for n,h in env['requirements_sha256'].items():assert sha(ENV/n)==h
    items=[(Path(__file__),'export_source.py'),(mace,'assets/mace_mp_small.model'),(chg,'assets/'+chg.name)]
    items += [(split/n,'data/mptrj/prepared/'+n) for n in ['train.jsonl','validation.jsonl','test.jsonl','manifest.json']]
    items += [(ROOT/'data/mptrj'/n,'data/mptrj/'+n) for n in ['three_materials.jsonl','selection_manifest.json']]
    items += [(ENV/n,'environment/'+n) for n in ['requirements.torch.lock','requirements.non_torch.lock','protocol.json','completed.json','import_audit.json']]
    items += [(REPLAY/n,'replay_reference/'+n) for n in ['protocol.json','completed.json']]
    items += [(ROOT/'report/reference/融合模型训练计划.md','scope/融合模型训练计划.md')]
    OUT.mkdir()
    record=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),counts=counts,
                training_split_scope=manifest['scope'],mace_initialization_sha256=sha(mace),chgnet_initialization_sha256=sha(chg),
                source_bundle_sha256='c8eb36479f796ee3a78d8859c507aa2d3f3ffcc4304a14864cccc720d9459500',
                selected_weights_bundle_sha256='5c76cc69f50b744303763251724cfc522921419ca0ed6d8dea20e93cdeb84e14',
                scope='Fixed 341-frame fine-tuning inputs and initial weights plus dependency locks, complementing '
                      'the 143-file architecture/config snapshot and nine selected checkpoints. Does not include '
                      'the full 12GB MPtrj corpus, external test datasets, complete primary-run weights, cached wheels, '
                      'all physical trajectories, or a new clean retraining claim. Same-server isolated saved-weight '
                      'replay was previously audited; CHGNet nondeterministic default discrepancies remain recorded.')
    (OUT/'delivery.json').write_text(json.dumps(record,indent=2));items.append((OUT/'delivery.json','delivery.json'))
    with zipfile.ZipFile(OUT/'inputs.zip','x',zipfile.ZIP_DEFLATED) as z:
        hashes={}
        for path,name in items:z.write(path,name);hashes[name]=sha(path)
        z.writestr('manifest.json',json.dumps(hashes,indent=2,ensure_ascii=False))
    receipt=dict(sha256=sha(OUT/'inputs.zip'),files=len(hashes),bytes=(OUT/'inputs.zip').stat().st_size,counts=counts)
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))


if __name__=='__main__':main()
