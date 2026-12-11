"""Package the frozen sampling figure, replay sources and comparison evidence."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import io
import json
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'releases/npt_efs_two_seeds_20261119'
FIG = ROOT / 'report/output/figures/npt_efs_two_seeds_20261119'
ARCHIVE = ROOT / 'artifacts/physical-study-20261117/npt_efs_two_seeds_snapshot_20261119.zip'
sha = lambda b: hashlib.sha256(b).hexdigest()


def main():
    assert sha(ARCHIVE.read_bytes()) == '3467e0e11df951476a6e2e45a2af934db8615fe818e0c1caf2c999eb2ca596de'
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        for name, digest in json.loads(z.read('manifest.json')).items():
            assert sha(z.read(name)) == digest
    files = [ARCHIVE, Path(__file__).resolve()]
    files += [ROOT / 'experimental/.original' / name for name in [
        'snapshot_npt_comparisons_20261119.py', 'snapshot_npt_efs_two_seeds_20261119.py',
        'verify_npt_efs_two_seeds_20261119.py', 'test_npt_efs_two_seeds_20261119.py',
        'plot_npt_efs_two_seeds_20261119.py']]
    files += [OUT / name for name in ['verified.json', 'remote_verified.json',
        'cross_environment_verification.json', 'local_verification_tests.txt',
        'remote_verification_tests.txt', '结果与范围说明.txt']]
    files += [FIG / name for name in ['La_two_training_seeds.pdf', 'La_two_training_seeds.png',
                                    'plot_data.json', 'pdf_qa.json', 'pdf_render.png']]
    manifest = {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in files}
    assert len(manifest) == len(files)
    bundle = OUT / 'AtomLens_La_two_training_seeds_evidence_20261119.zip'
    with zipfile.ZipFile(bundle, 'x', zipfile.ZIP_DEFLATED) as z:
        for path in files: z.write(path, path.relative_to(ROOT).as_posix())
        z.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8'))
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
        for name, digest in manifest.items():
            raw = z.read(name); assert sha(raw) == digest
            if name.endswith('.zip'):
                with zipfile.ZipFile(io.BytesIO(raw)) as nested: assert nested.testzip() is None
    receipt = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   bundle=bundle.relative_to(ROOT).as_posix(), bundle_sha256=sha(bundle.read_bytes()),
                   bytes=bundle.stat().st_size, content_members=len(manifest),
                   nested_CRC_passed=True, files=manifest)
    with (OUT / 'delivery_manifest.json').open('x', encoding='utf-8') as f:
        json.dump(receipt, f, ensure_ascii=False, indent=2); f.write('\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='files'}))


if __name__ == '__main__': main()
