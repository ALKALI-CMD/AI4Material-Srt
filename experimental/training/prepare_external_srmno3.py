"""Prepare published PBEsol SrMnO3 volume paths and audited QE relaxation labels."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import collections
import io
import json
from pathlib import Path
import re

from evaluate_bounded_test import ROOT, dump, sha, read

FOLDER = ROOT/'data/external/materialscloud_2019_0054'
SOURCE = FOLDER/'selected/paper_SMO'
FLOAT = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?'
FORCE = re.compile(r'atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*('+FLOAT+r')\s+('+FLOAT+r')\s+('+FLOAT+r')')
MOMENT = re.compile(r'atom:\s*(\d+)\s+charge:\s*'+FLOAT+r'\s+magn:\s*('+FLOAT+r')')


def number(value):
    return float(value.replace('D','E').replace('d','e'))


def site_moments(lines, n_atoms):
    values = [MOMENT.search(line) for line in lines]
    values = [match for match in values if match]
    if len(values) != n_atoms or [int(match[1]) for match in values] != list(range(1,n_atoms+1)):
        raise ValueError('Site moments are missing or reordered')
    return [number(match[2]) for match in values]


def geometry(atoms):
    from pymatgen.io.ase import AseAtomsAdaptor
    counts = collections.Counter(atoms.get_chemical_symbols())
    if set(counts) != {'Sr','Mn','O'} or counts['Sr'] != counts['Mn'] or counts['O'] != 3*counts['Sr']:
        raise ValueError('Unexpected SrMnO3 composition')
    return AseAtomsAdaptor.get_structure(atoms).as_dict()


def settings(path):
    from ase.io.espresso import read_fortran_namelist
    with path.open() as stream:
        namelist, cards = read_fortran_namelist(stream)
    keys = ['nat','ntyp','ecutwfc','ecutrho','nspin','occupations','degauss','lda_plus_u','hubbard_u(1)','hubbard_u(2)']
    result = {key:dict(namelist['system']).get(key) for key in keys}
    start = next(i for i,line in enumerate(cards) if line.strip().upper() == 'ATOMIC_SPECIES')+1
    result['atomic_species_and_pseudopotential_files'] = [line.split() for line in cards[start:start+result['ntyp']]]
    result['ecut_units'] = 'Ry';result['hubbard_u_units'] = 'eV'
    return result


def qha_records():
    import numpy as np
    import yaml
    from ase.io import read as ase_read
    records, groups = [], {}
    for group in ['GGA','GGA+eU','GGA+Uscf']:
        directory = SOURCE/'thermal_expansion_AFM'/group/'qha'
        ev = np.loadtxt(directory/'e-v.dat')
        if (ev.ndim != 2 or ev.shape[1] != 2 or len(ev) < 3
                or not np.isfinite(ev).all() or np.any(ev[:,0] <= 0)
                or len(np.unique(ev[:,0])) != len(ev)):
            raise ValueError('Unexpected published E(V) table')
        matched = {};thermal = {};maximum = 0.
        for path in sorted(directory.glob('pw-*.in')):
            atoms = ase_read(path,format='espresso-in')
            offset = int(re.fullmatch(r'pw-(-?\d+)\.in',path.name)[1])
            row_index = int(np.argmin(abs(ev[:,0]-atoms.get_volume())))
            error = abs(float(ev[row_index,0])/atoms.get_volume()-1)
            if error > 1e-6 or row_index in matched:
                raise ValueError('Ambiguous input-cell to published E(V) correspondence')
            matched[row_index] = offset;maximum = max(maximum,error)
            records.append(dict(formula='SrMnO3',source_group=group,source_id=f'{group}:{offset}',
                volume_index=offset,n_atoms=len(atoms),structure=geometry(atoms),
                volume_per_atom_A3=atoms.get_volume()/len(atoms),published_volume_A3=float(ev[row_index,0]),
                raw_energy_total_eV=float(ev[row_index,1]),raw_energy_per_atom_eV=float(ev[row_index,1]/len(atoms)),
                source_input=str(path.relative_to(FOLDER)),source_input_sha256=sha(path),
                force_targets_available=False,stress_targets_available=False,magnetic_targets_available=False))
        for path in sorted(directory.glob('thermal_properties.yaml-*')):
            value = yaml.safe_load(path.read_text())
            offset = int(path.name.split('yaml-',1)[1])
            if value['natom'] != 40 or not value['thermal_properties']:
                raise ValueError('Unexpected thermal reference cell or data')
            thermal[str(offset)] = dict(source_file=str(path.relative_to(FOLDER)),sha256=sha(path),data=value)
        groups[group] = dict(settings=settings(directory/'pw-0.in'),functional='PBEsol',magnetic_order='AFM',
            published_ev_table=ev.tolist(),ev_sha256=sha(directory/'e-v.dat'),structure_records=len(matched),
            unmatched_ev_rows=[dict(table_index=i,volume_A3=float(ev[i,0]),energy_eV=float(ev[i,1])) for i in range(len(ev)) if i not in matched],
            maximum_relative_input_vs_table_volume_difference=maximum,reference_source_id=f'{group}:0',
            thermal_properties=thermal,thermal_expansion_table=np.loadtxt(directory/'thermal_expansion.dat').tolist(),
            volume_temperature_table=np.loadtxt(directory/'volume-temperature.dat').tolist())
    return records, groups


def relaxation_records():
    import numpy as np
    from ase.io import read as ase_read
    from ase.io.espresso import units as qe_units
    from ase import units
    result, groups = [], {}
    for spin in ['AFM','FM']:
        for method in ['GGA','GGA+eU']:
            directory = SOURCE/'stoichiometric'/spin/method
            paths = sorted(directory.glob('*.vcrelax.out'))
            if len(paths) != 1:
                raise ValueError('Expected one primary variable-cell relaxation')
            path = paths[0];raw = path.read_text();lines = raw.splitlines()
            if 'JOB DONE.' not in raw or 'convergence NOT achieved' in raw or 'PBESOL' not in raw:
                raise ValueError('Source completion/convergence/functional needs investigation: '+str(path))
            # Band data are irrelevant to E/F/S; the original source is retained.
            markers = ['number of k points=','End of self-consistent calculation','End of band structure calculation']
            filtered = ''.join('\n' if any(marker in line for marker in markers) else line for line in raw.splitlines(keepends=True))
            images = ase_read(io.StringIO(filtered),index=':',format='espresso-out')
            energies = [number(value)*qe_units['Ry'] for value in re.findall(r'!\s+total energy\s*=\s*('+FLOAT+r')\s+Ry',raw)]
            force_headers = [i for i,line in enumerate(lines) if 'Forces acting on atoms' in line]
            stress_headers = [i for i,line in enumerate(lines) if 'total   stress' in line and 'kbar' in line]
            moment_headers = [i for i,line in enumerate(lines) if 'Magnetic moment per site:' in line]
            if not (len(images) == len(energies) == len(force_headers) == len(stress_headers)):
                raise ValueError('Structure/E/F/S frame counts disagree')
            group = f'{spin}_{method}';frame_ids=[];mag_disagreements=[]
            for index,(atoms,energy,force_index,stress_index) in enumerate(zip(images,energies,force_headers,stress_headers)):
                n = len(atoms)
                forces = [FORCE.search(line) for line in lines[force_index+1:force_index+n+8]]
                forces = [match for match in forces if match][:n]
                if [int(match[1]) for match in forces] != list(range(1,n+1)):
                    raise ValueError('Force indices missing or reordered')
                raw_forces = np.array([[number(match[i]) for i in [2,3,4]] for match in forces])*qe_units['Ry']/qe_units['Bohr']
                raw_stress = -np.array([[number(value) for value in line.split()[:3]] for line in lines[stress_index+1:stress_index+4]])*qe_units['Ry']/qe_units['Bohr']**3
                np.testing.assert_allclose(atoms.get_potential_energy(),energy,rtol=0,atol=1e-9)
                np.testing.assert_allclose(atoms.get_forces(),raw_forces,rtol=0,atol=1e-12)
                np.testing.assert_allclose(atoms.get_stress(voigt=False),raw_stress,rtol=0,atol=1e-12)
                previous = force_headers[index-1] if index else -1
                candidates = [i for i in moment_headers if previous < i < force_index]
                if not candidates:
                    raise ValueError('No converged-frame site moment block')
                moment_index = candidates[-1]
                moments = site_moments(lines[moment_index+1:moment_index+n+1],n)
                if 'convergence has been achieved' not in '\n'.join(lines[previous+1:force_index]):
                    raise ValueError('Frame has no SCF convergence confirmation')
                original = atoms.calc.results.get('magmoms')
                if original is not None:
                    mag_disagreements.append(float(np.max(abs(np.array(moments)-original))))
                frame_id=f'{group}:{index}';frame_ids.append(frame_id)
                result.append(dict(formula='SrMnO3',source_group=group,source_id=frame_id,frame_id=frame_id,
                    frame_index=index,n_atoms=n,structure=geometry(atoms),volume_per_atom_A3=atoms.get_volume()/n,
                    raw_energy_total_eV=energy,raw_energy_per_atom_eV=energy/n,
                    forces_eV_per_A=raw_forces.tolist(),stress_GPa=(raw_stress/units.GPa).tolist(),
                    site_magnetic_moments_muB=moments,magnetic_magnitude_muB=list(map(abs,moments)),magnetic_mask=[True]*n,
                    scf_converged=True,source_output=str(path.relative_to(FOLDER))))
            input_path = path.with_suffix('.in')
            groups[group] = dict(source_output=str(path.relative_to(FOLDER)),source_sha256=sha(path),
                settings=settings(input_path),source_input_sha256=sha(input_path),functional='PBEsol',
                magnetic_order=spin,frames=len(images),reference_source_id=frame_ids[-1],
                original_ase_site_moment_max_disagreement_muB=max(mag_disagreements,default=0.),
                site_moment_policy='Read magn: field of the final SCF site block; constr: is not a magnetic moment',
                bands_excluded_from_ase_parser=True,manual_EFS_comparison_passed=True)
    return result,groups


def main():
    receipt = read(FOLDER/'download_receipt.json')
    if not receipt['accepted'] or sha(FOLDER/'paper_SMO.tar.gz') != receipt['sha256']:
        raise ValueError('Published archive checksum verification changed')
    files = read(FOLDER/'selected_files.json')
    for file in files['files']:
        if sha(FOLDER/file['path']) != file['sha256']:
            raise ValueError('Extracted source changed')
    output = FOLDER/'prepared'
    if output.exists():
        raise FileExistsError('Inspect existing preparation before overwriting')
    qha,qha_groups = qha_records()
    relax,relax_groups = relaxation_records()
    output.mkdir()
    for name,rows in [('qha_records',qha),('relaxation_records',relax)]:
        (output/(name+'.jsonl')).write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in rows))
    dump(output/'qha_reference.json',qha_groups)
    manifest = dict(source_archive_sha256=receipt['sha256'],parser_sha256=sha(Path(__file__)),
        qha_structures=len(qha),relaxation_structures=len(relax),relaxation_groups=relax_groups,
        records_sha256={name:sha(output/(name+'.jsonl')) for name in ['qha_records','relaxation_records']},
        qha_reference_sha256=sha(output/'qha_reference.json'),
        qha_missing_geometry={group:value['unmatched_ev_rows'] for group,value in qha_groups.items()},
        dft_setting_scope='PBEsol with separate U/spin conditions; not the same functional/pseudopotential convention as MPtrj',
        magnetic_scope='QE site-resolved magn: output, not initial magnetization. Projection definitions differ from VASP magnetic labels',
        units='ASE/QE CODATA2006 Ry and Bohr conversion; E in eV, F in eV/Angstrom, tension-positive stress in GPa',
        physics_scope='Published E(V), variable-cell relaxation E/F/S/M and QHA thermodynamic data; no full DFT force constants or eigenvectors verified yet',
        model_predictions_made=False)
    dump(output/'manifest.json',manifest)
    print(json.dumps(dict(qha=len(qha),relaxations=len(relax),groups={k:v['frames'] for k,v in relax_groups.items()},
                          missing_qha_geometry=manifest['qha_missing_geometry'])),flush=True)


if __name__ == '__main__':
    main()
