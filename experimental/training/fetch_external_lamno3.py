"""Download and inspect the published archive; do not merge DFT+U/magnetic states."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import hashlib
import json
from pathlib import Path
import re
import requests
import zipfile

ROOT = Path(__file__).resolve().parents[2]
API = 'https://data.4tu.nl/v2/articles/428049a0-cb40-43d4-bf58-4276ede13402/versions/3'


def main():
    folder = ROOT/'data/external/4tu_428049a0'
    folder.mkdir(parents=True, exist_ok=True)
    response = requests.get(API, timeout=30)
    response.raise_for_status()
    metadata = response.json()
    (folder/'metadata_v3.json').write_text(json.dumps(metadata, indent=2)+'\n')
    entry = next(f for f in metadata['files'] if f['name']=='Jansen_prb2023_dataset.zip')
    destination = folder/entry['name']
    if not destination.exists():
        temporary = destination.with_suffix('.download')
        with requests.get(entry['download_url'], stream=True, timeout=(20, 45)) as download:
            download.raise_for_status()
            with temporary.open('wb') as stream:
                for chunk in download.iter_content(1024*1024):
                    stream.write(chunk)
        if hashlib.md5(temporary.read_bytes()).hexdigest() != entry['computed_md5']:
            raise ValueError('Publisher MD5 mismatch')
        temporary.replace(destination)
    if hashlib.md5(destination.read_bytes()).hexdigest() != entry['computed_md5']:
        raise ValueError('Existing archive checksum mismatch')
    files, datasets, settings = [], {}, {}
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise ValueError('Archive CRC check failed')
        for info in archive.infolist():
            files.append(dict(name=info.filename, bytes=info.file_size))
            basename = Path(info.filename).name
            if basename.startswith('ML_AB'):
                text = archive.read(info).decode('utf-8')
                count = re.search(r'number of configurations\s*\n[^\n]*\n\s*(\d+)', text, re.IGNORECASE)
                datasets[info.filename] = dict(header=text.splitlines()[:28],
                    configurations=int(count.group(1)) if count else None,
                    magnetic_label_text_present=bool(re.search('magnetic|magmom', text, re.IGNORECASE)))
            elif basename=='INCAR':
                text = archive.read(info).decode('utf-8')
                settings[info.filename] = [line for line in text.splitlines() if re.search(
                    r'\b(LDAU\w*|ISPIN|MAGMOM|GGA|ENCUT|EDIFF\w*|TEBEG|TEEND|POTIM|NSW|IBRION)\b', line)]
    manifest = dict(metadata_url=API, doi=metadata['doi'], license=metadata['license'],
        url=entry['download_url'], expected_md5=entry['computed_md5'],
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(), bytes=destination.stat().st_size,
        archive_files=files, training_databases=datasets, calculation_settings=settings,
        role='External reference candidate; different U values and spin states remain separate',
        scope='LaMnO3 requested; accompanying SrRuO3 is not the requested SrMnO3',
        independent_holdout_status='No model predictions made; geometry overlap and settings compatibility pending')
    (folder/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__=='__main__':
    main()
