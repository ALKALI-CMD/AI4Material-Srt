"""Fetch a published DFT reference separately from the locked MPtrj experiment."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import collections
import hashlib
import json
from pathlib import Path
import time
import requests
from ase.db import connect

ROOT = Path(__file__).resolve().parents[2]
URL = 'https://zenodo.org/records/8014365/files/CsPbI3-PBE.db?download=1'
MD5 = 'b77404f938e49f7127494d5235ab8c5b'


def main():
    folder = ROOT/'data/external/zenodo_8014365'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/'CsPbI3-PBE.db'
    if not target.exists():
        temporary = target.with_suffix('.download')
        with requests.get(URL, stream=True, timeout=(20, 45)) as response:
            response.raise_for_status()
            with temporary.open('wb') as stream:
                for chunk in response.iter_content(1024*1024):
                    stream.write(chunk)
        digest = hashlib.md5(temporary.read_bytes()).hexdigest()
        if digest != MD5:
            raise ValueError(f'Publisher MD5 mismatch: {digest}')
        temporary.replace(target)
    if hashlib.md5(target.read_bytes()).hexdigest() != MD5:
        raise ValueError('Existing reference has incorrect checksum')
    db = connect(target)
    counts = collections.Counter()
    sizes = collections.Counter()
    fields = collections.Counter()
    metadata_examples = []
    max_force = 0.
    for row in db.select():
        counts['structures'] += 1
        counts['energy_labels'] += int('energy' in row)
        counts['force_labels'] += int('forces' in row)
        counts['stress_labels'] += int('stress' in row)
        counts['site_magnetic_labels'] += int('magmoms' in row)
        sizes[row.natoms] += 1
        fields.update(row.key_value_pairs.keys())
        if len(metadata_examples)<5:
            metadata_examples.append(dict(id=row.id, formula=row.formula, metadata=row.key_value_pairs, data_keys=list(row.data)))
        if 'forces' in row:
            max_force = max(max_force, float(abs(row.forces).max()))
        elements = collections.Counter(row.toatoms().get_chemical_symbols())
        if set(elements) != {'Cs', 'Pb', 'I'} or elements['Cs'] != elements['Pb'] or elements['I'] != 3*elements['Cs']:
            raise ValueError('Unexpected composition')
    manifest = dict(url=URL, publication='https://doi.org/10.1021/acs.jpcc.3c01542',
        dataset='https://doi.org/10.5281/zenodo.8014365', expected_md5=MD5,
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(), bytes=target.stat().st_size,
        inspected_unix=time.time(), counts=dict(counts), atom_counts=dict(sizes),
        metadata_fields=dict(fields), metadata_examples=metadata_examples,
        maximum_absolute_force_component_eV_per_A=max_force,
        role='External reference candidate only; not used for model selection or training',
        next_checks=['DFT settings and pseudopotentials against MPtrj', 'trajectory/group provenance',
                     'geometry overlap with all MPtrj splits', 'physical-test coverage and target conventions'],
        independence='Separate publication and file; no assertion of no overlap until audited')
    (folder/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__=='__main__':
    main()
