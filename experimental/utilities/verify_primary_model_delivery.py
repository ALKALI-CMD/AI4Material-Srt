"""Check the full primary-panel archive and expose its compact model inventory."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import zipfile

ROOT=Path(__file__).resolve().parents[2]
ARCHIVE=ROOT/'artifacts/physical-study-20261117/primary_model_panel_delivery_20261118.zip'
EXPECTED='cbc5bcc37904f8c2ebeab7187b25cb77717b54ad433f789552e56db03c513b9c'


def digest(stream):
    result=hashlib.sha256()
    while data:=stream.read(1024*1024):result.update(data)
    return result.hexdigest()


def main():
    with ARCHIVE.open('rb') as stream:assert digest(stream)==EXPECTED
    with zipfile.ZipFile(ARCHIVE) as z:
        manifest=json.loads(z.read('manifest.json'))
        assert len(z.namelist())==len(set(z.namelist()))
        assert set(z.namelist())==set(manifest)|{'manifest.json'}
        for name,expected in manifest.items():
            with z.open(name) as stream:assert digest(stream)==expected,name
        inventory=json.loads(z.read('delivery.json'))
        assert len(inventory['models'])==20 and inventory['selected_checkpoints']==18
        for model in inventory['models'].values():
            path=model['checkpoint_member']
            assert manifest[path]==model.get('best_checkpoint_sha256',model.get('checkpoint_sha256'))
        assert inventory['training_histories']==24 and inventory['test_predictions']==600
        out=ROOT/'releases/primary_model_panel_20261118';assert not out.exists();out.mkdir(parents=True)
        (out/'delivery.json').write_bytes(z.read('delivery.json'))
        (out/'manifest.json').write_bytes(z.read('manifest.json'))
    receipt=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),archive=str(ARCHIVE),
                 archive_sha256=EXPECTED,verified_files=len(manifest),models=20,
                 scope='Whole archive and every member checked; all twenty model paths matched to exact checkpoint hashes. '
                       'Only inventory/manifest extracted. No new training or prediction performed by this verifier.')
    (out/'local_verified_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
