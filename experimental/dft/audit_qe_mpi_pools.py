"""Independently decode the completed native FFTW MPI panel and retain failures."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
from ase import units

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
BASE=ROOT/'results/qe_mpi_pool_diagnostic_20261118_v2'
OUT=ROOT/'results/qe_mpi_pool_audit_20261118'
U=units.create_units('2006')
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def decode(folder):
    saved=read(folder/'completed.json')
    assert saved['exit_code']==0 and saved['passed_decode']
    for name,digest in saved['artifacts_sha256'].items():assert sha(folder/name)==digest
    tree=ET.parse(folder/'scratch/reference.save/data-file-schema.xml').getroot()
    assert tree.attrib['Units']=='Hartree atomic units'
    out=tree.find('output');conv=out.find('convergence_info/scf_conv')
    assert conv.find('convergence_achieved').text.strip()=='true'
    residual=2*float(conv.find('scf_error').text);assert residual<=1e-18
    a=out.find('atomic_structure');assert int(a.attrib['nat'])==10
    xyz=np.array([np.fromstring(x.text,sep=' ') for x in a.findall('atomic_positions/atom')])*.529177210903
    cell=np.array([np.fromstring(x.text,sep=' ') for x in a.findall('cell/*')])*.529177210903
    np.testing.assert_allclose(xyz,saved['decoded']['structure']['positions_A'],atol=1e-9,rtol=0)
    np.testing.assert_allclose(cell,saved['decoded']['structure']['cell_A'],atol=1e-9,rtol=0)
    prediction=dict(energy_total_eV=float(out.find('total_energy/etot').text)*U.Hartree,
        forces_eV_per_A=(np.fromstring(out.find('forces').text,sep=' ').reshape(10,3)*U.Hartree/U.Bohr).tolist(),
        stress_tension_positive_GPa=(-np.fromstring(out.find('stress').text,sep=' ').reshape(3,3)*U.Hartree/U.Bohr**3/U.GPa).tolist())
    for key,value in prediction.items():np.testing.assert_allclose(value,saved['decoded']['prediction'][key],atol=1e-12,rtol=0)
    raw=(folder/'pw.out').read_text();assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw
    assert re.findall(r'Starting wfcs are\s+(\d+)\s+([^\n]+)',raw)==[('76','atomic wfcs')]
    text_e=float(re.findall(r'^!\s+total energy\s*=\s*([-+\d.]+)\s+Ry',raw,re.M)[-1])*U.Ry
    force_rows=re.findall(r'^\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)',raw[raw.rfind('Forces acting on atoms'):],re.M)[:10]
    assert [int(x[0]) for x in force_rows]==list(range(1,11))
    text_f=np.array([[float(x) for x in row[1:]] for row in force_rows])*U.Ry/U.Bohr
    text_s=-np.array([[float(x) for x in line.split()[:3]] for line in raw[raw.rfind('total   stress'):].splitlines()[1:4]])*U.Ry/U.Bohr**3/U.GPa
    assert abs(text_e-prediction['energy_total_eV'])<=.5e-8*U.Ry+2e-10
    assert np.max(abs(text_f-np.array(prediction['forces_eV_per_A'])))<=.5e-8*U.Ry/U.Bohr+1e-12
    assert np.max(abs(text_s-np.array(prediction['stress_tension_positive_GPa'])))<=.5e-8*U.Ry/U.Bohr**3/U.GPa+1e-10
    moments={}
    for line in raw[raw.rfind('HUBBARD OCCUPATIONS'):].splitlines():
        if 'Tr[ns(' not in line:continue
        index=int(re.search(r'Tr\[ns\(\s*(\d+)\)',line).group(1))-1
        up,down,total=map(float,line.split('=')[1].split());assert abs(up+down-total)<=3e-5
        moments[index]=up-down
    assert set(moments)=={1,6} and moments[1]*moments[6]<0
    prediction['hubbard_3d_moment_muB']=[moments[1],moments[6]]
    prediction['total_magnetization_muB']=float(re.findall(r'total magnetization\s*=\s*([-+\d.]+)',raw)[-1])
    for key in ['hubbard_3d_moment_muB','total_magnetization_muB']:
        np.testing.assert_allclose(prediction[key],saved['decoded']['magnetic_audit'][key],atol=1e-12,rtol=0)
    return dict(prediction=prediction,residual_Ry=residual,cell=cell.tolist(),positions=xyz.tolist())


def main():
    assert not OUT.exists()
    p=read(BASE/'protocol.json');done=read(BASE/'completed.json')
    assert done['protocol_sha256']==sha(BASE/'protocol.json')
    assert sha(Path(p['executable']))==p['executable_sha256']
    assert sha(Path(p['mpi_launcher']))==p['mpi_launcher_sha256']
    for mapping in ['dependencies_sha256','runtime_libraries_sha256']:
        for name,digest in p[mapping].items():assert sha(ROOT/name)==digest
    for name,digest in p['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==digest
    baseline=ROOT/p['baseline'];reference=decode(baseline)
    normalize=lambda text:re.sub(r'(?im)^\s*outdir\s*=.*$', '',text)
    rows=[];files=[Path(__file__),BASE/'protocol.json',BASE/'completed.json',BASE/'evidence.zip']
    for folder in [baseline]+[ROOT/c['folder'] for c in p['cases']]:
        files += [folder/n for n in ['input.in','pw.out','completed.json','scratch/reference.save/data-file-schema.xml']]
    for case in p['cases']:
        folder=ROOT/case['folder'];assert sha(folder/'input.in')==case['input_sha256']
        assert normalize((folder/'input.in').read_text())==normalize((baseline/'input.in').read_text())
        receipt=read(folder/'completed.json');actual=decode(folder)
        np.testing.assert_allclose(actual['cell'],reference['cell'],atol=0,rtol=0)
        np.testing.assert_allclose(actual['positions'],reference['positions'],atol=0,rtol=0)
        command=read(folder/'process.json')['command']
        assert int(command[command.index('-np')+1])==case['MPI_ranks']
        assert int(command[command.index('-nk')+1])==case['k_point_pools']
        raw=(folder/'pw.out').read_text()
        assert re.search(r'MPI processes:\s*'+str(case['MPI_ranks'])+r'\b',raw)
        assert re.search(r'Threads/MPI process:\s*1\b',raw)
        differences={k:max(abs(float(x)-float(y)) for x,y in zip(np.asarray(reference['prediction'][k]).ravel(),np.asarray(v).ravel())) for k,v in actual['prediction'].items()}
        for key,v in differences.items():assert abs(v-receipt['comparison']['differences'][key])<1e-14
        passed=all(v<=p['unchanged_absolute_EFS_and_moment_limit'] for v in differences.values())
        assert passed==receipt['comparison']['passed']
        rows.append(dict(name=case['name'],differences=differences,passed=passed,
            failed_observables=[k for k,v in differences.items() if v>p['unchanged_absolute_EFS_and_moment_limit']],
            residual_Ry=actual['residual_Ry'],iterations=receipt['iterations'],wall_seconds=receipt['elapsed_seconds']))
        files.append(folder/'process.json')
    OUT.mkdir()
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cases=rows,
        absolute_EFS_and_moment_limit=p['unchanged_absolute_EFS_and_moment_limit'],
        all_original_decisions_reproduced=True,all_three_XML_outputs_and_text_rounding_verified=True,
        scope='Native FFTW one-rank baseline versus four/eight-rank pool layouts on one nonstationary Sr10 fixture. All three SCFs converged; both parallel cases fail the unchanged stress parity gate. XML E/F/S and printed Hubbard moments independently decoded. No controlled speedup, production-adoption, physical-convergence or independent phonon-accuracy claim.')
    (OUT/'audit.json').write_text(json.dumps(result,indent=2));files.append(OUT/'audit.json')
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for path in dict.fromkeys(files):
            name=str(path.relative_to(ROOT));z.write(path,name);manifest[name]=sha(path)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    receipt=dict(sha256=sha(OUT/'evidence.zip'),files=len(manifest));(OUT/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(dict(cases=rows,receipt=receipt)))


if __name__=='__main__':main()
