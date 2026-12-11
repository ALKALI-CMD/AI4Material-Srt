"""Freeze the first completed strict SCF; independently decode XML E/F/S."""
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
BASE=ROOT/'results/qe_initializer_precision_20261118'
OLD=ROOT/'results/qe_io_atomic_start_20261118/SrMnO3/low'
OUT=ROOT/'results/qe_first_tight_scf_audit_20261118'
read=lambda path:json.loads(path.read_text())
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
# Match the explicitly registered reporting convention, not ASE's default.
# QE input/output geometry uses its separately recorded 2018 Bohr constant.
REPORT_UNITS=units.create_units('2006')


def decode_xml(path):
    root=ET.parse(path).getroot()
    assert root.attrib['Units']=='Hartree atomic units'
    def array(tag,shape):
        values=np.fromstring(root.find('output/'+tag).text,sep=' ').reshape(shape)
        assert np.isfinite(values).all()
        return values
    energy=float(root.find('output/total_energy/etot').text)*REPORT_UNITS.Hartree
    forces=array('forces',(10,3))*REPORT_UNITS.Hartree/REPORT_UNITS.Bohr
    stress=-array('stress',(3,3))*REPORT_UNITS.Hartree/REPORT_UNITS.Bohr**3/REPORT_UNITS.GPa
    convergence=root.find('output/convergence_info/scf_conv')
    assert convergence.find('convergence_achieved').text.strip()=='true'
    return dict(energy_total_eV=energy,forces_eV_per_A=forces.tolist(),
                stress_tension_positive_GPa=stress.tolist()),dict(
                iterations=int(convergence.find('n_scf_steps').text),
                scf_error_Ry=2*float(convergence.find('scf_error').text))


def main():
    assert not OUT.exists()
    current=BASE/'atomic_1e-12';completed=read(current/'completed.json')
    assert completed['exit_code']==0 and completed['passed_decode'] and not completed['missing_artifacts']
    for name,digest in completed['artifacts_sha256'].items():assert sha(current/name)==digest
    protocol=read(BASE/'protocol.json')
    case=next(c for c in protocol['cases'] if c['name']=='atomic_1e-12')
    assert sha(current/'input.in')==case['input_sha256']
    previous=read(ROOT/'results/qe_atomic_initializer_failure_audit_20261118/audit.json')['atomic_decoded']
    def normalized(text):
        text=re.sub(r"(?m)^(\s*outdir\s*=\s*)'[^']+'",r"\1'OUTDIR'",text)
        return re.sub(r'(?m)^(\s*conv_thr\s*=\s*)[^\n,]+',r'\1CONV_THR',text)
    assert normalized((OLD/'input.in').read_text())==normalized((current/'input.in').read_text())
    values={};solver={}
    for name,folder,expected in [('atomic_1e-10',OLD,previous),('atomic_1e-12',current,completed['decoded'])]:
        value,info=decode_xml(folder/'scratch/reference.save/data-file-schema.xml')
        for key,array in value.items():np.testing.assert_allclose(array,expected['prediction'][key],rtol=0,atol=1e-12)
        assert expected['magnetic_audit']['passed']
        raw=(folder/'pw.out').read_text()
        assert re.search(r'Starting wfcs are\s+76 atomic wfcs',raw)
        info['printed_SCF_force_correction_Ry_per_bohr']=float(re.findall(r'Total SCF correction\s*=\s*([\d.Ee+-]+)',raw)[-1])
        info['hubbard_3d_moments_muB']=expected['magnetic_audit']['hubbard_3d_moment_muB']
        values[name]=value;solver[name]=info
    assert solver['atomic_1e-12']['iterations']==96 and solver['atomic_1e-12']['scf_error_Ry']<=1e-12
    differences={key:float(np.max(abs(np.asarray(values['atomic_1e-12'][key])-np.asarray(values['atomic_1e-10'][key])))) for key in values['atomic_1e-12']}
    assert differences['forces_eV_per_A']>1e-7 and differences['stress_tension_positive_GPa']>1e-7
    OUT.mkdir()
    audit=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),independent_xml_decode_passed=True,
        normalized_inputs_equal=True,solver=solver,differences=differences,
        within_original_EFS_absolute_1e7_limits=all(x<=1e-7 for x in differences.values()),
        predictions=values,protocol_sha256=sha(BASE/'protocol.json'),case_completion_sha256=sha(current/'completed.json'),
        conversion=dict(reporting_convention='Registered ASE CODATA 2006 E/F/S; not an assertion that QE 7.5 uses 2006 constants internally',
                        Hartree_eV=REPORT_UNITS.Hartree,Bohr_A=REPORT_UNITS.Bohr,GPa_in_eV_per_A3=REPORT_UNITS.GPa,
                        stress_sign='Tension positive; minus QE XML stress'),
        scope='Partial result: only atomic 1e-12 SCF is complete. Other initializer and 1e-14 cases remain pending. A coarse/tight difference is not a measured error against exact DFT, a new electronic state, or a full I/O parity pass.')
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
    files=[OUT/'audit.json',BASE/'protocol.json',current/'completed.json',Path(__file__)]
    for folder in [OLD,current]:
        files.extend(folder/name for name in ['input.in','pw.out','process.json','scratch/reference.save/data-file-schema.xml'])
    with zipfile.ZipFile(OUT/'audit_evidence.zip','x',zipfile.ZIP_DEFLATED) as archive:
        manifest={}
        for path in files:
            relative=str(path.relative_to(ROOT));content=path.read_bytes()
            archive.writestr(relative,content);manifest[relative]=hashlib.sha256(content).hexdigest()
        archive.writestr('manifest.json',json.dumps(manifest,indent=2))
    print(json.dumps(dict(independent_xml_decode_passed=True,solver=solver,differences=differences,archive_sha256=sha(OUT/'audit_evidence.zip'))))


if __name__=='__main__':main()
