"""Prepare the entire external DFT database and audit overlap, without predictions.

Published labels are retained, including collision-like structures. Evaluation
strata depend on filenames/geometry, never on model errors. No MP2020 correction
or site magnetic labels are fabricated for these non-spin-polarized calculations.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import collections
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from ase import units
from ase.db import connect
from ase.stress import voigt_6_to_full_3x3_stress
from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT/'data/external/zenodo_8014365'
EXPECTED_MD5 = 'b77404f938e49f7127494d5235ab8c5b'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(filename):
    match = re.fullmatch(r'run_(.+?)-(fullrlx|volsc\d+\.\d+|.+)\.xml\.gz', filename)
    if not match:
        raise ValueError('Unrecognized published filename: '+filename)
    # Phase names contain a hyphen, so parse against the five published names.
    phases = ['cubic-Pm-3m', 'delta-Pnma', 'orthorhombic-Pnma', 'tetragonal-I4mcm', 'tetragonal-P4mbm']
    phase = next((p for p in phases if filename.startswith('run_'+p+'-')), None)
    if phase is None:
        raise ValueError('Unknown phase label: '+filename)
    suffix = filename[len('run_'+phase+'-'):-len('.xml.gz')]
    if suffix=='fullrlx':
        return phase, 'relaxed', None
    if re.fullmatch(r'volsc\d+\.\d+', suffix):
        return phase, 'volume_scan', float(suffix.removeprefix('volsc'))
    if '-rattled' in suffix:
        return phase, 'rattled', None
    if '-gen' in suffix:
        return phase, 'generation_sample', None
    raise ValueError('Unclassified provenance: '+filename)


def main():
    started = time.time()
    database = FOLDER/'CsPbI3-PBE.db'
    if hashlib.md5(database.read_bytes()).hexdigest()!=EXPECTED_MD5:
        raise ValueError('Published data checksum changed')
    output = FOLDER/'prepared'
    if output.exists():
        raise FileExistsError('Keep existing preparation intact; inspect its status first')
    output.mkdir()
    source_hashes = {name:sha(ROOT/f'data/mptrj/prepared/{name}.jsonl') for name in ['train','validation','test']}
    mp_rows = []
    for split in source_hashes:
        for line in (ROOT/f'data/mptrj/prepared/{split}.jsonl').read_text().splitlines():
            row = json.loads(line)
            if row['formula']=='CsPbI3':
                structure = Structure.from_dict(row['structure'])
                mp_rows.append(dict(split=split, frame_id=row['frame_id'], material_id=row['material_id'],
                                    structure=structure, volume_per_atom=structure.volume/len(structure)))
    settings = dict(ltol=1e-5, stol=1e-4, angle_tol=.01, primitive_cell=True,
                    scale=False, attempt_supercell=True, allow_subset=False)
    matcher = StructureMatcher(comparator=ElementComparator(), **settings)
    rows, index, matches, errors = [], [], [], []
    candidates = 0
    for source in connect(database).select():
        atoms = source.toatoms()
        structure = AseAtomsAdaptor.get_structure(atoms)
        phase, kind, filename_scale = classify(source.filename)
        forces = np.asarray(source.forces)
        stress = np.asarray(source.stress)
        if stress.shape==(6,):
            stress = voigt_6_to_full_3x3_stress(stress)
        if forces.shape!=(len(atoms),3) or stress.shape!=(3,3):
            raise ValueError('Wrong force/stress shape')
        if not np.isfinite(forces).all() or not np.isfinite(stress).all() or not np.isfinite(source.energy):
            raise ValueError('Nonfinite published labels')
        distances = atoms.get_all_distances(mic=True)
        np.fill_diagonal(distances, np.inf)
        shortest = float(distances.min())
        regime = 'd_lt_1A' if shortest<1 else 'd_1_to_2A' if shortest<2 else 'd_ge_2A'
        volume = float(atoms.get_volume()/len(atoms))
        record = dict(formula='CsPbI3', frame_id=f'zenodo8014365:{source.id}', source_id=source.id,
                      filename=source.filename, phase=phase, provenance_group=kind,
                      filename_scale=filename_scale, n_atoms=len(atoms), structure=structure.as_dict(),
                      raw_energy_total_eV=float(source.energy), raw_energy_per_atom_eV=float(source.energy/len(atoms)),
                      forces_eV_per_A=forces.tolist(), stress_GPa=(stress/units.GPa).tolist(),
                      magnetic_magnitude_muB=[None]*len(atoms), magnetic_mask=[False]*len(atoms),
                      energy_reference='Published VASP/PBE; no MP2020 energy labels',
                      volume_per_atom_A3=volume, min_distinct_atom_separation_A=shortest, distance_regime=regime)
        rows.append(record)
        index.append({k:record[k] for k in ['source_id','frame_id','filename','phase','provenance_group',
                                          'filename_scale','n_atoms','volume_per_atom_A3','min_distinct_atom_separation_A','distance_regime']})
        for mp in mp_rows:
            if abs(volume/mp['volume_per_atom']-1)>1e-3:
                continue
            candidates += 1
            try:
                equivalent = matcher.fit(structure, mp['structure'], symmetric=True)
            except Exception as exc:
                errors.append(dict(source_id=source.id, mp_frame_id=mp['frame_id'], error=repr(exc)))
                continue
            if equivalent:
                matches.append(dict(source_id=source.id, mp_split=mp['split'], mp_frame_id=mp['frame_id'], mp_material_id=mp['material_id']))
        if len(rows)%100==0:
            print(json.dumps(dict(prepared=len(rows), overlap_candidates=candidates, matches=len(matches))), flush=True)
    if len(rows)!=529 or len({row['frame_id'] for row in rows})!=529:
        raise ValueError('Unexpected source count or identity collision')
    anchor = [row for row in rows if row['filename']=='run_orthorhombic-Pnma-fullrlx.xml.gz']
    if len(anchor)!=1:
        raise ValueError('Published energy reference must be unique')
    data_path = output/'records.jsonl'
    data_path.write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in rows))
    # Serialization and units round trip against every original stored label.
    original = connect(database)
    for line in data_path.read_text().splitlines():
        row = json.loads(line); source = original.get(id=row['source_id'])
        np.testing.assert_allclose(np.asarray(row['stress_GPa'])*units.GPa,
                                   voigt_6_to_full_3x3_stress(source.stress), rtol=1e-14, atol=1e-14)
        np.testing.assert_array_equal(row['forces_eV_per_A'], source.forces)
        if abs(row['raw_energy_per_atom_eV']*row['n_atoms']-source.energy)>1e-8:
            raise ValueError('Energy normalization roundtrip failed')
    for name, digest in source_hashes.items():
        if sha(ROOT/f'data/mptrj/prepared/{name}.jsonl')!=digest:
            raise ValueError('MPtrj split changed during read-only audit')
    manifest = dict(source_sha256=sha(database), records_sha256=sha(data_path), preparation_script_sha256=sha(Path(__file__)),
        count=len(rows), counts_by_group=dict(collections.Counter(r['provenance_group'] for r in rows)),
        counts_by_phase=dict(collections.Counter(r['phase'] for r in rows)),
        counts_by_distance_regime=dict(collections.Counter(r['distance_regime'] for r in rows)),
        labels_roundtrip_passed=True, model_predictions_made=False, records_removed=0,
        stress_convention='ASE tension-positive stress, native eV/A^3 divided by ase.units.GPa; no sign inversion',
        relative_energy_reference=dict(source_id=anchor[0]['source_id'], filename=anchor[0]['filename'],
            definition='(E_model(x)/N_x-E_model(ref)/N_ref) - (E_DFT(x)/N_x-E_DFT(ref)/N_ref)',
            offset_fitted=False, rationale='Fixed published orthorhombic reference; avoids model-specific additive energy zeros'),
        strata_policy='Report all four provenance groups and all three distance bins; thresholds are descriptive, not a physical acceptance test',
        overlap_audit=dict(settings=settings, volume_relative_filter=1e-3, mptrj_structures=len(mp_rows),
            mptrj_split_sha256=source_hashes, candidates=candidates, exact_equivalent_pairs=matches, errors=errors,
            scope='Only the 33 selected MPtrj CsPbI3 records; no global foundation-pretraining independence claim'),
        seconds=time.time()-started)
    (output/'index.json').write_text(json.dumps(index, indent=2)+'\n')
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__=='__main__':
    main()
