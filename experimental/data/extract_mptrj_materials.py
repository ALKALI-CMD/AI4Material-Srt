"""Extract exact-composition trajectories, retaining original labels/identities."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import collections
import hashlib
import json
from pathlib import Path

import ijson

root = Path(__file__).resolve().parents[2]
folder = root / 'data/mptrj'
targets = {'SrMnO3': {'Sr': 1, 'Mn': 1, 'O': 3},
           'LaMnO3': {'La': 1, 'Mn': 1, 'O': 3},
           'CsPbI3': {'Cs': 1, 'Pb': 1, 'I': 3}}
counts = collections.Counter()
materials = collections.defaultdict(set)
tasks = collections.defaultdict(set)
missing = collections.Counter()
destination = folder / 'three_materials.jsonl'
temporary = destination.with_suffix('.jsonl.partial')
with (folder / 'MPtrj_2022.9_full.json').open('rb') as source, temporary.open('w') as output:
    for material_id, frames in ijson.kvitems(source, '', use_float=True):
        for frame_id, frame in frames.items():
            composition = collections.Counter()
            for site in frame['structure']['sites']:
                for species in site['species']:
                    composition[species['element']] += species['occu']
            atom_total = sum(composition.values())
            if atom_total <= 0:
                raise ValueError(f'Empty composition: {material_id}/{frame_id}')
            composition = {element: count/atom_total for element, count in composition.items()}
            for formula, expected in targets.items():
                total = sum(expected.values())
                if set(composition) != set(expected):
                    continue
                if any(abs(composition[e] - n / total) > 1e-8 for e, n in expected.items()):
                    continue
                task_id = frame_id.rsplit('-', 2)[0]
                record = dict(formula=formula, material_id=material_id, frame_id=frame_id,
                              task_id=task_id, raw=frame)
                output.write(json.dumps(record, allow_nan=False)+'\n')
                counts[formula] += 1
                materials[formula].add(material_id)
                tasks[formula].add(task_id)
                missing[formula] += int(frame.get('magmom') is None)
temporary.replace(destination)
manifest = dict(source_url='https://ndownloader.figshare.com/files/41619375',
    source_md5='50ead5f27f9a4f6beb7564c4188f1e9f',
    selected_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
    materials={name: dict(frames=counts[name], material_ids=sorted(materials[name]),
                         task_ids=sorted(tasks[name]), missing_magmom_frames=missing[name])
               for name in targets},
    split_status='not_split; all frames sharing material or trajectory must remain together',
    pretrained_overlap='MPtrj used in pretraining; not an independent physical test set',
    units=dict(energy_per_atom='eV/atom, MP2020 corrected', force='eV/angstrom',
               stress='raw VASP kbar; convert by -0.1 to GPa', magmom='signed muB; None is missing'),
    metadata_warning='Functional and Hubbard U may be absent; do not infer absent metadata')
(folder / 'selection_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
print(json.dumps(manifest, indent=2), flush=True)
