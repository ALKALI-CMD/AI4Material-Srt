"""Single-record real-label preflight, explicitly not a validation benchmark."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
import torch
from pathlib import Path
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from atomlens.models import calculator_by_name
from evaluate_frozen_baselines import errors
from prepare_training_data import normalize

source = Path('data/mptrj/three_materials.jsonl')
if not source.exists():
    source = source.with_suffix('.jsonl.partial')
with source.open() as stream:
    record = normalize(json.loads(stream.readline()))
rows = []
for model in ['mace-mp','chgnet']:
    # MACE sets the process default dtype; CHGNet's graph path requires float32.
    if model=='chgnet':
        torch.set_default_dtype(torch.float32)
    calc = calculator_by_name(model,device='cuda',float64=True)
    atoms = AseAtomsAdaptor.get_atoms(Structure.from_dict(record['structure']))
    atoms.calc = calc
    reference = 'raw_vasp' if model=='mace-mp' else 'mp2020_corrected'
    rows.append(dict(model=model,energy_reference=reference,
                     metrics=errors(record,atoms,magnetic=model=='chgnet',energy_reference=reference)))
result = dict(scope='One real record for interface/unit preflight only; not validation/generalization',
              material_id=record['material_id'],frame_id=record['frame_id'],formula=record['formula'],rows=rows)
Path('results/real_record_preflight_20261116.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
