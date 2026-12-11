"""Read published LaMnO3 ML_ABN groups without conflating DFT+U/spin states.

Format reference: https://vasp.at/wiki/ML_AB (version 1.0).
VASP stress is compression-positive in kbar, stored as XX YY ZZ / XY YZ ZX;
converted tensors here follow ASE tension-positive GPa. No magnetic moment or
temperature labels are inferred from initial INCAR settings or configuration IDs.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import time
import zipfile

ROOT=Path(__file__).resolve().parents[2]
FOLDER=ROOT/'data/external/4tu_428049a0'


def header_payload(lines, title):
    indices=[i for i,line in enumerate(lines) if ' '.join(line.split())==title]
    if len(indices)!=1:
        raise ValueError(f'Expected one header {title!r}, found {len(indices)}')
    i=indices[0]+1
    def rule(line):return not line.strip() or set(line.strip())<={'-','*','='}
    while i<len(lines) and rule(lines[i]):i+=1
    values=[]
    while i<len(lines) and not rule(lines[i]):
        values.append(lines[i].strip());i+=1
    if not values:raise ValueError('Empty payload: '+title)
    return values


def numeric_matrix(lines,title,count,width):
    payload=header_payload(lines,title)
    if len(payload)!=count:raise ValueError('Wrong row count: '+title)
    values=[[float(v.replace('D','E')) for v in line.split()] for line in payload]
    if any(len(row)!=width or not all(math.isfinite(v) for v in row) for row in values):
        raise ValueError('Malformed numeric array: '+title)
    return values


def stress_tensor(diagonal,off_diagonal):
    xx,yy,zz=diagonal;xy,yz,zx=off_diagonal
    return [[-.1*v for v in row] for row in [[xx,xy,zx],[xy,yy,yz],[zx,yz,zz]]]


def parse_database(text):
    lines=text.splitlines()
    if lines[0].strip()!='1.0 Version':raise ValueError('Unsupported ML_AB version')
    starts=[(i,re.fullmatch(r'\s*Configuration num\.\s+(\d+)\s*',line)) for i,line in enumerate(lines)]
    starts=[(i,int(match.group(1))) for i,match in starts if match]
    if not starts:raise ValueError('No configuration blocks')
    expected=int(header_payload(lines[:starts[0][0]],'The number of configurations')[0])
    if [number for _,number in starts]!=list(range(1,expected+1)):
        raise ValueError('Configuration count/order disagrees with header')
    for k,(i,number) in enumerate(starts):
        block=lines[i:(starts[k+1][0] if k+1<len(starts) else len(lines))]
        n=int(header_payload(block,'The number of atoms')[0])
        types=int(header_payload(block,'The number of atom types')[0])
        species=header_payload(block,'Atom types and atom numbers')
        if len(species)!=types:raise ValueError('Atom type count mismatch')
        symbols=[]
        for line in species:
            symbol,count=line.split();symbols.extend([symbol]*int(count))
        if len(symbols)!=n:raise ValueError('Atom count mismatch')
        lattice=numeric_matrix(block,'Primitive lattice vectors (ang.)',3,3)
        positions=numeric_matrix(block,'Atomic positions (ang.)',n,3)
        forces=numeric_matrix(block,'Forces (eV ang.^-1)',n,3)
        energy=numeric_matrix(block,'Total energy (eV)',1,1)[0][0]
        diagonal=numeric_matrix(block,'XX YY ZZ',1,3)[0]
        off_diagonal=numeric_matrix(block,'XY YZ ZX',1,3)[0]
        yield dict(number=number,n_atoms=n,symbols=symbols,lattice=lattice,positions=positions,
                   raw_energy_total_eV=energy,forces_eV_per_A=forces,
                   original_stress_kbar_diagonal=diagonal,original_stress_kbar_off_diagonal=off_diagonal,
                   stress_GPa=stress_tensor(diagonal,off_diagonal))


def incar_settings(text):
    settings={}
    for line in text.splitlines():
        for entry in line.split('#',1)[0].split('!',1)[0].split(';'):
            if '=' in entry:
                key,value=entry.split('=',1);settings[key.strip().upper()]=value.strip()
    return {key:settings.get(key) for key in ['GGA','ISPIN','MAGMOM','LDAU','LDAUTYPE','LDAUU','LDAUJ','LDAUL',
                                            'ENCUT','EDIFF','TEBEG','TEEND','POTIM','NSW','ML_ISTART','ML_MODE']}


def main():
    import numpy as np
    from pymatgen.core import Structure
    started=time.time()
    archive_path=FOLDER/'Jansen_prb2023_dataset.zip'
    if hashlib.md5(archive_path.read_bytes()).hexdigest()!='c29ef337f93cc7cb26cd97ee753ea88a':
        raise ValueError('Published archive checksum changed')
    output=FOLDER/'prepared'
    if output.exists():raise FileExistsError('Existing preparation must be inspected before resumption')
    output.mkdir()
    groups={};total=0
    with zipfile.ZipFile(archive_path) as archive:
        sources=sorted(name for name in archive.namelist() if name.startswith('LaMnO3/') and name.endswith('/learning/ML_ABN'))
        if len(sources)!=6:raise ValueError('Expected six published LaMnO3 groups')
        for source in sources:
            group=source.split('/')[1]
            payload=archive.read(source)
            settings=incar_settings(archive.read(str(Path(source).parent/'INCAR')).decode())
            summary=dict(source=source,source_sha256=hashlib.sha256(payload).hexdigest(),settings=settings,
                         configurations=0,atom_counts=collections.Counter(),max_force_eV_per_A=0.,
                         max_stress_GPa=0.,reference_configuration_number=1)
            destination=output/f'{group}.jsonl'
            with destination.open('w') as stream:
                for raw in parse_database(payload.decode()):
                    counts=collections.Counter(raw['symbols'])
                    if set(counts)!={'La','Mn','O'} or counts['La']!=counts['Mn'] or counts['O']!=3*counts['La']:
                        raise ValueError('Unexpected composition in '+source)
                    n=raw['n_atoms']
                    structure=Structure(raw['lattice'],raw['symbols'],raw['positions'],coords_are_cartesian=True)
                    np.testing.assert_allclose(structure.cart_coords,raw['positions'],rtol=0,atol=1e-10)
                    if structure.volume<=0 or not np.isfinite(structure.volume):raise ValueError('Invalid cell')
                    row=dict(formula='LaMnO3',source_group=group,frame_id=f'4tu428049a0:{group}:{raw["number"]}',
                        configuration_number=raw['number'],n_atoms=n,structure=structure.as_dict(),
                        raw_energy_total_eV=raw['raw_energy_total_eV'],raw_energy_per_atom_eV=raw['raw_energy_total_eV']/n,
                        forces_eV_per_A=raw['forces_eV_per_A'],stress_GPa=raw['stress_GPa'],
                        original_stress_kbar_diagonal=raw['original_stress_kbar_diagonal'],
                        original_stress_kbar_off_diagonal=raw['original_stress_kbar_off_diagonal'],
                        magnetic_magnitude_muB=[None]*n,magnetic_mask=[False]*n,
                        temperature_per_frame_K=None,volume_per_atom_A3=structure.volume/n,
                        energy_reference='Published VASP DFT+U raw total energy; group-specific U and initial magnetic order',
                        labels_scope='E/F/S only; INCAR MAGMOM is an initial condition, not a DFT site-moment target')
                    stream.write(json.dumps(row,allow_nan=False)+'\n')
                    summary['configurations']+=1;summary['atom_counts'][n]+=1
                    summary['max_force_eV_per_A']=max(summary['max_force_eV_per_A'],float(np.abs(raw['forces_eV_per_A']).max()))
                    summary['max_stress_GPa']=max(summary['max_stress_GPa'],float(np.abs(raw['stress_GPa']).max()))
            summary['records_sha256']=hashlib.sha256(destination.read_bytes()).hexdigest()
            groups[group]=summary;total+=summary['configurations']
            print(group,summary['configurations'],flush=True)
    manifest=dict(total_structures=total,groups=groups,archive_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        parser_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        format_reference='https://vasp.at/wiki/ML_AB',
        stress_conversion='VASP compression-positive kbar (XX YY ZZ, XY YZ ZX) -> ASE tension-positive GPa by -0.1',
        identity_and_shape_checks_passed=True,model_predictions_made=False,records_removed=0,
        frame_temperatures='Unavailable; do not interpolate temperature from active-learning configuration numbers',
        magnetic_targets='Unavailable; initial MAGMOM values are not target labels',
        evaluation_policy='Keep U and magnetic-state groups separate; no mixing with MPtrj for the locked study',
        pending=['Cross-source geometry overlap audit','Potential/pseudopotential compatibility','External E/F/S evaluation'],
        seconds=time.time()-started)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(total=total,groups={k:v['configurations'] for k,v in groups.items()},seconds=manifest['seconds']),indent=2))


if __name__=='__main__':main()
