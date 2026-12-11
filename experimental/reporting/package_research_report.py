"""Package editable report sources and their shared assets without PDF duplicates."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    source = ROOT / 'report/research_report'
    assets = json.loads((source / 'assets.json').read_text(encoding='utf-8'))
    files = [p for p in source.rglob('*') if p.is_file() and p.suffix in {'.tex', '.ps1', '.md', '.json'}]
    for name, expected in assets.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(f'Asset outside project: {name}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Asset hash changed: {name}')
        files.append(path)
    destination = ROOT / 'dist/research_report_source.zip'
    destination.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Source archive verification failed')
    print(destination)


if __name__ == '__main__':
    main()
