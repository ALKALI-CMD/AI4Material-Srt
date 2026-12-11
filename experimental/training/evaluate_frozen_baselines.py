"""Frozen MACE/CHGNet validation baselines in the same ASE units as training."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from ase import units
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from atomlens.environment import collect_environment
from atomlens.models import calculator_by_name


def errors(record, atoms, magnetic=False, energy_reference='mp2020_corrected'):
    if energy_reference not in ['raw_vasp','mp2020_corrected']:
        raise ValueError('Unknown energy convention')
    energy_key = 'raw_energy_per_atom_eV' if energy_reference=='raw_vasp' else 'energy_per_atom_eV'
    result = dict(energy_eV_per_atom=float(abs(atoms.get_potential_energy()/len(atoms)-record[energy_key])),
        forces_eV_per_A=float(np.mean(abs(atoms.get_forces()-np.asarray(record['forces_eV_per_A'])))),
        stress_GPa=None,magnetic_muB=None)
    if record['stress_GPa'] is not None:
        result['stress_GPa'] = float(np.mean(abs(atoms.get_stress(voigt=False)/units.GPa-np.asarray(record['stress_GPa']))))
    mask = np.asarray(record['magnetic_mask'],dtype=bool)
    if magnetic and mask.any():
        expected = np.asarray([0. if v is None else v for v in record['magnetic_magnitude_muB']])
        result['magnetic_muB'] = float(np.mean(abs(abs(atoms.get_magnetic_moments()[mask])-expected[mask])))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',required=True,choices=['mace-mp','chgnet'])
    parser.add_argument('--data',type=Path,default=Path('data/mptrj/prepared/validation.jsonl'))
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.data.name != 'validation.jsonl':
        raise ValueError('Pilot baseline script only accepts validation.jsonl; test is sealed')
    if args.output.exists():
        raise FileExistsError('Existing baseline run must not be overwritten')
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('No validation records')
    calc = calculator_by_name(args.model,device='cuda',float64=True)
    network = calc.models[0] if args.model=='mace-mp' else calc.model
    checksum = hashlib.sha256()
    for name,value in sorted(network.state_dict().items()):
        checksum.update(name.encode()); checksum.update(value.detach().cpu().numpy().tobytes())
    args.output.mkdir(parents=True)
    manifest = dict(model=args.model,environment=collect_environment(),
        energy_reference='raw_vasp' if args.model=='mace-mp' else 'mp2020_corrected',
        reference_note='Each model compared to its native label convention; no fitted offsets',
        weights_sha256=checksum.hexdigest(),data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        scope='Frozen validation baseline; MPtrj overlaps pretraining, not independent generalization')
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    scores = []
    start = time.time()
    for index,row in enumerate(rows):
        atoms = AseAtomsAdaptor.get_atoms(Structure.from_dict(row['structure']))
        if len(atoms)!=row['n_atoms']:
            raise ValueError('Atom count mismatch')
        atoms.calc = calc
        metrics = errors(row,atoms,magnetic=args.model=='chgnet',
                         energy_reference=manifest['energy_reference'])
        if any(v is not None and not np.isfinite(v) for v in metrics.values()):
            raise ValueError('Nonfinite baseline error')
        score = dict(formula=row['formula'],material_id=row['material_id'],frame_id=row['frame_id'],metrics=metrics)
        scores.append(score)
        with (args.output/'per_structure.jsonl').open('a') as output:
            output.write(json.dumps(score,allow_nan=False)+'\n')
        print(f'{args.model} {index+1}/{len(rows)}',flush=True)
    summary = {}
    for formula in sorted({r['formula'] for r in rows}):
        selected = [r['metrics'] for r in scores if r['formula']==formula]
        summary[formula] = dict(n_structures=len(selected))
        for task in selected[0]:
            values = [r[task] for r in selected if r[task] is not None]
            summary[formula][task] = dict(structure_macro_MAE=float(np.mean(values)) if values else None,
                                          labeled_structures=len(values))
    (args.output/'completed.json').write_text(json.dumps(dict(by_formula=summary,seconds=time.time()-start),indent=2)+'\n')


if __name__=='__main__':
    main()
