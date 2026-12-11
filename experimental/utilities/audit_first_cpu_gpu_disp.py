"""Independently decode the first completed CPU/GPU displaced-structure pair."""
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
BASE=ROOT/'results/qe_force_column_diagnostic_20261118'
OUT=ROOT/'results/qe_first_displacement_pair_audit_20261118'
U=units.create_units('2006')
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert not OUT.exists()
    p=read(BASE/'protocol.json')
    for name,h in p['dependencies_sha256'].items():assert sha(ROOT/name)==h
    for name,h in p['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==h
    for value in p['binaries'].values():assert sha(Path(value['path']))==value['sha256']
    predictions={};moments={};audits={};inputs=[];files=[BASE/'protocol.json',Path(__file__)]
    for device in ['CPU','GPU']:
        c=next(c for c in p['cases'] if c['name']==device+'_h0.010_plus')
        folder=ROOT/c['folder'];done=read(folder/'completed.json')
        assert done['passed_decode'] and done['exit_code']==0
        assert sha(folder/'input.in')==c['input_sha256']
        for name,h in done['artifacts_sha256'].items():assert sha(folder/name)==h;files.append(folder/name)
        files.append(folder/'completed.json')
        inputs.append(re.sub(r"outdir\s*=\s*'[^']*'",'',(folder/'input.in').read_text()))
        xml=ET.parse(folder/'scratch/reference.save/data-file-schema.xml').getroot()
        assert xml.attrib['Units']=='Hartree atomic units'
        output=xml.find('output');conv=output.find('convergence_info/scf_conv')
        assert conv.find('convergence_achieved').text.strip()=='true'
        residual=2*float(conv.find('scf_error').text);assert residual<=1e-18
        structure=output.find('atomic_structure');assert int(structure.attrib['nat'])==10
        positions=np.array([np.fromstring(v.text,sep=' ') for v in structure.findall('atomic_positions/atom')])*.529177210903
        cell=np.array([np.fromstring(v.text,sep=' ') for v in structure.findall('cell/*')])*.529177210903
        np.testing.assert_allclose(positions,c['structure']['positions_A'],atol=1e-9,rtol=0)
        np.testing.assert_allclose(cell,c['structure']['cell_A'],atol=1e-9,rtol=0)
        pred=dict(energy_total_eV=float(output.find('total_energy/etot').text)*U.Hartree,
            forces_eV_per_A=(np.fromstring(output.find('forces').text,sep=' ').reshape(10,3)*U.Hartree/U.Bohr).tolist(),
            stress_tension_positive_GPa=(-np.fromstring(output.find('stress').text,sep=' ').reshape(3,3)*U.Hartree/U.Bohr**3/U.GPa).tolist())
        for key in pred:np.testing.assert_allclose(pred[key],done['decoded']['prediction'][key],atol=1e-12,rtol=0)
        raw=(folder/'pw.out').read_text()
        assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw
        assert ('GPU acceleration is ACTIVE.' in raw)==(device=='GPU')
        assert re.findall(r'Starting wfcs are\s+(\d+)\s+([^\n]+)',raw)==[('76','atomic wfcs')]
        signed={}
        for line in raw[raw.rfind('HUBBARD OCCUPATIONS'):].splitlines():
            if 'Tr[ns(' in line:
                atom=int(re.search(r'Tr\[ns\(\s*(\d+)\)',line).group(1))-1
                up,down,total=map(float,line.split('=')[1].split());assert abs(up+down-total)<=3e-5
                signed[atom]=up-down
        assert set(signed)=={1,6} and signed[1]*signed[6]<0 and min(abs(v) for v in signed.values())>.1
        totals=re.findall(r'^\s*total magnetization\s*=\s*([-+\d.Ee]+)',raw,re.M);assert totals
        moments[device]=dict(signed=signed,total=float(totals[-1]))
        predictions[device]=pred
        audits[device]=dict(residual_Ry=residual,iterations=int(conv.find('n_scf_steps').text),
            completion_sha256=sha(folder/'completed.json'),moments=moments[device])
    assert inputs[0]==inputs[1]
    differences={k:float(np.max(abs(np.asarray(predictions['CPU'][k])-np.asarray(predictions['GPU'][k])))) for k in predictions['CPU']}
    differences['hubbard_3d_moment_muB']=max(abs(moments['CPU']['signed'][i]-moments['GPU']['signed'][i]) for i in [1,6])
    differences['total_magnetization_muB']=abs(moments['CPU']['total']-moments['GPU']['total'])
    limit=p['unchanged_absolute_EFS_and_moment_limit'];assert limit==1e-7
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),decoded_cases=2,
        case='Sr10 O atom 2 Cartesian x +0.010 A',differences=differences,
        original_limit=limit,passed=all(v<=limit for v in differences.values()),
        failed_components=[k for k,v in differences.items() if v>limit],audits=audits,predictions=predictions,
        protocol_sha256=sha(BASE/'protocol.json'),
        scope='One matched displaced structure only. Native CPU/GPU binaries and original limits retained. Same physical input independently checked; E/F/S decoded from XML, geometry uses QE NIST2018 Bohr and E/F/S use the frozen ASE CODATA2006 convention. Magnetic moments use printed Hubbard occupation precision. This is not a completed finite-difference column, physical reference convergence or production GPU approval.')
    OUT.mkdir();(OUT/'audit.json').write_text(json.dumps(result,indent=2));files.append(OUT/'audit.json')
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):name=str(f.relative_to(ROOT));z.write(f,name);manifest[name]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    receipt=dict(archive_sha256=sha(OUT/'evidence.zip'),files=len(manifest),differences=differences,passed=result['passed'])
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))


if __name__=='__main__':main()
