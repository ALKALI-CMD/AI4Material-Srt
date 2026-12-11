"""Reconstruct the published CsPbI3 delta-phase PBEsol phonon reference."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import hashlib
import json
import lzma
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.physics-packages/phonopy-4.10'))
from evaluate_bounded_test import dump,read,sha
FOLDER=ROOT/'data/external/mdr_89f94646_cspbi3_phonon'


def qpoint_grid():
    import numpy as np
    return np.array([[x,y,z] for x in [-.5,-.25,0,.25] for y in [-.5,-.25,0,.25] for z in [-.5,-.25,0,.25]])


def qpoint_path():
    import numpy as np
    vertices=np.array([[0,0,0],[.5,0,0],[.5,.5,0],[0,.5,0],[0,0,0],[0,0,.5],[.5,0,.5],[.5,.5,.5],[0,.5,.5],[0,0,.5]])
    labels=['G','X','S','Y','G','Z','U','R','T','Z']
    segments=[np.linspace(a,b,21) for a,b in zip(vertices[:-1],vertices[1:])]
    return np.concatenate(segments),dict(vertices=vertices.tolist(),labels=labels,points_per_segment=21,
        convention='Explicit orthorhombic reciprocal axes of the supplied cell; not an inferred SeeK-path label mapping')


def main():
    import numpy as np
    import phonopy
    import yaml
    validation=read(ROOT/'results/phonon_pipeline_validation_20261116/completed.json')
    if not validation['passed'] or validation['phonopy_version']!=phonopy.__version__:
        raise ValueError('Analytic phonon pipeline validation is missing')
    receipt=read(FOLDER/'download_manifest.json')
    for file in receipt['files']:
        if sha(FOLDER/file['name'])!=file['sha256']:raise ValueError('Downloaded source changed')
    path=FOLDER/'phonopy_params.yaml.xz'
    source=yaml.safe_load(lzma.decompress(path.read_bytes()))
    if source['physical_unit']['force_constants']!='eV/angstrom^2':raise ValueError('Unexpected force-constant units')
    ph=phonopy.load(path,produce_fc=False,is_nac=True)
    nac=ph.nac_params
    if len(ph.unitcell)!=20 or len(ph.supercell)!=120 or len(ph.dataset['first_atoms'])!=25:
        raise ValueError('Unexpected source geometry/displacement coverage')
    forces=np.array([x['forces'] for x in ph.dataset['first_atoms']])
    if forces.shape!=(25,120,3) or not np.isfinite(forces).all():raise ValueError('Invalid raw force labels')
    ph.produce_force_constants(calculate_full_force_constants=True,fc_calculator='traditional',show_drift=False)
    raw_fc=ph.force_constants.copy()
    ph.symmetrize_force_constants(show_drift=False)
    asr_fc=ph.force_constants.copy()
    grid=qpoint_grid();band,band_info=qpoint_path();all_q=np.concatenate([grid,band])
    ph.nac_params=None
    modes=ph.run_qpoints(all_q,with_eigenvectors=True)
    frequencies=modes.frequencies.copy();eigenvectors=modes.eigenvectors.copy()
    if np.max(abs(np.swapaxes(eigenvectors.conj(),1,2)@eigenvectors-np.eye(60)))>1e-10:
        raise ValueError('Reference mode normalization failed')
    ph.nac_params=nac
    modes_nac=ph.run_qpoints(all_q,with_eigenvectors=True,nac_q_direction=[1,0,0])
    from pymatgen.core import Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher
    structure=Structure(ph.unitcell.cell,ph.unitcell.symbols,ph.unitcell.scaled_positions)
    matches=[]
    matcher_settings=dict(ltol=.15,stol=.2,angle_tol=5.,scale=True,attempt_supercell=True)
    matcher=StructureMatcher(**matcher_settings)
    for row in [json.loads(line) for line in (ROOT/'data/external/zenodo_8014365/prepared/records.jsonl').read_text().splitlines()]:
        if row['provenance_group']=='relaxed' and matcher.fit(structure,Structure.from_dict(row['structure'])):matches.append(row['phase'])
    if matches!=['delta-Pnma']:raise ValueError('Phase identity requires investigation')
    output=FOLDER/'prepared'
    if output.exists():raise FileExistsError('Inspect existing reference before overwriting')
    output.mkdir()
    np.savez_compressed(output/'reference.npz',qpoints=all_q,frequencies_no_nac_THz=frequencies,
        eigenvectors_no_nac=eigenvectors,frequencies_nac_THz=modes_nac.frequencies,eigenvectors_nac=modes_nac.eigenvectors,
        raw_force_constants=raw_fc,asr_force_constants=asr_fc,source_displacement_forces=forces)
    dump(output/'structure.json',structure.as_dict())
    info=dict(source=receipt,source_yaml_sha256=sha(path),reconstruction_script_sha256=sha(Path(__file__)),
        phonopy_version=phonopy.__version__,original_phonopy_version=source['phonopy']['version'],
        phase='delta-Pnma',phase_match_settings=matcher_settings,matched_published_phase=matches,
        functional='PBEsol (GGA=PS in all published INCAR files)',spin='non-spin-polarized INCAR (ISPIN absent)',
        supercell_matrix=ph.supercell_matrix.tolist(),unitcell_atoms=20,supercell_atoms=120,displacements=25,
        displacement_magnitudes_A=sorted(set(round(float(np.linalg.norm(d['displacement'])),12) for d in ph.dataset['first_atoms'])),
        reference_volume_per_atom_A3=structure.volume/len(structure),fc_calculator='traditional',
        acoustic_sum_rule='Phonopy symmetrize_force_constants level=1 on both DFT and model force constants',
        raw_asr_row_sum_max_eV_per_A2=float(np.max(abs(raw_fc.sum(axis=1)))),
        corrected_asr_row_sum_max_eV_per_A2=float(np.max(abs(asr_fc.sum(axis=1)))),
        max_fc_symmetrization_change_eV_per_A2=float(np.max(abs(raw_fc-asr_fc))),
        frequency_conversion_current=ph.unit_conversion_factor,frequency_conversion_original=source['phonopy']['frequency_unit_conversion_factor'],
        grid_qpoints=len(grid),band_qpoints=len(band),band_path=band_info,
        raw_dft_minimum_no_nac_frequency_THz=float(frequencies[:len(grid)].min()),
        grid_modes_below_minus_0p1_THz=int((frequencies[:len(grid)]<-.1).sum()),
        nac='Published Born effective charges and dielectric tensor; secondary NAC comparison fixes Gamma direction along a*',
        limitations=['PBEsol reference vs MPtrj-derived model training; not a same-functional accuracy claim',
                    'Initial structure mp-540839 overlaps the material ID in this study; global pretraining independence is not established',
                    'Raw SCF histories and reference supercell/functional convergence are not supplied here',
                    'This is the delta phase, not the black corner-sharing perovskite phase'],
        artifacts_sha256={name:sha(output/name) for name in ['reference.npz','structure.json']})
    dump(output/'manifest.json',info)
    print(json.dumps({k:v for k,v in info.items() if k not in ['source','limitations','artifacts_sha256','band_path']}))


if __name__=='__main__':main()
