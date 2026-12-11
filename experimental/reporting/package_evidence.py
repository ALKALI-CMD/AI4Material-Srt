"""Package files with recursively verified evidence manifests."""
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


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_zip(data, seen):
    archive_hash = digest(data)
    if archive_hash in seen:
        return
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        manifest = json.loads(z.read('manifest.json'))
        assert len(z.namelist()) == len(set(z.namelist()))
        assert set(z.namelist()) == set(manifest) | {'manifest.json'}
        assert z.testzip() is None
        nested = []
        for name, expected in manifest.items():
            content = z.read(name)
            assert digest(content) == expected, name
            if name.endswith('.zip'):
                nested.append(content)
        seen[archive_hash] = dict(sha256=archive_hash, members=len(z.namelist()), bytes=len(data))
    for child in nested:
        verify_zip(child, seen)


def package(target, files):
    assert len(files) == len(set(files))
    manifest = {}
    with zipfile.ZipFile(target, 'x', zipfile.ZIP_DEFLATED) as z:
        for path in files:
            name = path.relative_to(ROOT).as_posix()
            content = path.read_bytes()
            manifest[name] = digest(content)
            z.writestr(name, content, compress_type=zipfile.ZIP_STORED if path.suffix == '.zip' else zipfile.ZIP_DEFLATED)
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    seen = {}
    verify_zip(target.read_bytes(), seen)
    receipt = dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        package_sha256=digest(target.read_bytes()), package_bytes=target.stat().st_size,
        members=len(manifest)+1, recursively_verified_archives=list(seen.values()),
        total_verified_archive_members=sum(v['members'] for v in seen.values()))
    return receipt


