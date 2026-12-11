"""Verify delivered archives and expose frozen sources/inputs for local review."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path, PurePosixPath
import datetime
import hashlib
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[2]
ARCHIVES = ROOT / 'artifacts/physical-study-20261117'
SPECS = [
    ('reproduction_sources_delivery_20261117.zip',
     'c8eb36479f796ee3a78d8859c507aa2d3f3ffcc4304a14864cccc720d9459500',
     'source_sha256', 'training_sources_20261117'),
    ('reproduction_inputs_delivery_20261118.zip',
     'fd9bc338efa059756cc0c9cbe6f97eac0faa673a550398a1aaf1cdaba82ab1ce',
     None, 'training_inputs_20261118'),
    ('selected_weights_delivery_20261117.zip',
     '5c76cc69f50b744303763251724cfc522921419ca0ed6d8dea20e93cdeb84e14',
     'files_sha256', None),
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    checked = []
    # All archives are checked before creating review copies.
    for name, expected, key, target in SPECS:
        path = ARCHIVES / name
        assert sha(path.read_bytes()) == expected, name
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            assert len(names) == len(set(names))
            for n in names:
                p = PurePosixPath(n)
                assert not p.is_absolute() and '..' not in p.parts
                assert '\\' not in n and ':' not in n
            manifest = json.loads(z.read('manifest.json'))
            hashes = manifest[key] if key else manifest
            assert set(names) == set(hashes) | {'manifest.json'}, name
            for n, h in hashes.items():
                assert sha(z.read(n)) == h, (name, n)
        checked.append(dict(archive=name, sha256=expected, files=len(hashes), target=target))
    for record in checked:
        if not record['target']:
            continue
        dest = ROOT / 'releases' / record['target']
        if dest.exists():
            raise FileExistsError(f'Review copy already exists: {dest}')
        dest.mkdir(parents=True)
        with zipfile.ZipFile(ARCHIVES / record['archive']) as z:
            for n in z.namelist():
                p = dest.joinpath(*PurePosixPath(n).parts)
                p.resolve().relative_to(dest.resolve())
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(z.read(n))
                assert sha(p.read_bytes()) == sha(z.read(n))
    old = ROOT / 'report/reference/history/README_phase1_snapshot_20261118.md'
    old.parent.mkdir(parents=True, exist_ok=True)
    assert not old.exists()
    shutil.copyfile(ROOT / 'README.md', old)
    receipt = dict(
        at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        archives=checked,
        preserved_readme_sha256=sha(old.read_bytes()),
        scope='Byte-verified review copies. No environment installation, retraining, '
              'remote experiment changes, or claim of a complete standalone physical study.')
    out = ROOT / 'releases/review_receipt_20261118.json'
    out.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
