"""Independently decode eight completed Sr distortion sentinels; k4 remains live."""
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
BASE=ROOT/'results/qe_distortion_convergence_continuation_20261117'
OUT=ROOT/'results/sr_convergence8_audit_20261118'
U=units.create_units('2006')
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert not OUT.exists()
    p=read(BASE/'protocol.json')
    for name,digest in p['scripts_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==digest
    assert sha(ROOT/'.physics-packages/qe-7.5/bin/pw.x')==p['qe_binary_sha256']
    jobs={j['key']:j for j in p['jobs']['SrMnO3']}
    names=[level+'__'+sentinel for level in ['cut0_k2','cut1_k2','cut2_k2','cut2_k3'] for sentinel in ['cubic','coupled6']]
    values={};geometries={};files=[BASE/'protocol.json',Path(__file__)]
    for name in names:
        folder=BASE/'SrMnO3'/name;done=read(folder/'completed.json');job=jobs[name]
        assert done['passed'] and done['exit_code']==0 and done['magnetic_audit']['passed']
        output=ROOT/done['output_path']
        assert sha(output)==done['output_sha256'] and sha(folder/'input.in')==done['input_sha256']==job['input_sha256']
        xmls=list(output.parent.rglob('data-file-schema.xml'));assert len(xmls)==1
        root=ET.parse(xmls[0]).getroot();assert root.attrib['Units']=='Hartree atomic units'
        result=root.find('output');conv=result.find('convergence_info/scf_conv')
        assert conv.find('convergence_achieved').text.strip()=='true'
        residual=2*float(conv.find('scf_error').text);assert residual<=1e-9
        structure=result.find('atomic_structure');assert int(structure.attrib['nat'])==40
        key=name.split('__')[1];encoded=ET.tostring(structure,encoding='unicode')
        if key in geometries:assert geometries[key]==encoded
        else:geometries[key]=encoded
        prediction=dict(energy_total_eV=float(result.find('total_energy/etot').text)*U.Hartree,
                        forces_eV_per_A=(np.fromstring(result.find('forces').text,sep=' ').reshape(40,3)*U.Hartree/U.Bohr).tolist(),
                        stress_tension_positive_GPa=(-np.fromstring(result.find('stress').text,sep=' ').reshape(3,3)*U.Hartree/U.Bohr**3/U.GPa).tolist())
        raw=output.read_text();assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw
        energy=float(re.findall(r'^!\s+total energy\s*=\s*([-+\d.]+)\s+Ry',raw,re.M)[-1])*U.Ry
        force_section=raw[raw.rfind('Forces acting on atoms'):]
        rows=re.findall(r'^\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)',force_section,re.M)[:40]
        assert [int(r[0]) for r in rows]==list(range(1,41))
        force=np.array([[float(v) for v in r[1:]] for r in rows])*U.Ry/U.Bohr
        stress_rows=raw[raw.rfind('total   stress'):].splitlines()[1:4]
        stress=-np.array([[float(v) for v in r.split()[:3]] for r in stress_rows])*U.Ry/U.Bohr**3/U.GPa
        text_values=dict(energy_total_eV=energy,forces_eV_per_A=force,stress_tension_positive_GPa=stress)
        bounds=dict(energy_total_eV=.5e-8*U.Ry+2e-10,forces_eV_per_A=.5e-8*U.Ry/U.Bohr+1e-12,
                    stress_tension_positive_GPa=.5e-8*U.Ry/U.Bohr**3/U.GPa+1e-10)
        discrepancies={}
        for key in prediction:
            np.testing.assert_allclose(text_values[key],done['prediction'][key],atol=1e-12,rtol=0)
            difference=float(np.max(np.abs(np.asarray(prediction[key])-text_values[key])))
            assert difference<=bounds[key];discrepancies[key]=difference
        moments={}
        for line in raw[raw.rfind('HUBBARD OCCUPATIONS'):].splitlines():
            if 'Tr[ns(' not in line:continue
            atom=int(re.search(r'Tr\[ns\(\s*(\d+)\)',line).group(1))-1
            up,down,total=map(float,line.split('=')[1].split());assert abs(up+down-total)<=3e-5 and atom not in moments
            moments[atom]=up-down
        ii=np.flatnonzero(np.array(job['structure']['numbers'])==25);assert set(moments)==set(ii)
        actual=np.array([moments[i] for i in ii]);initial=np.array(job['initial_magnetic_moments_muB'])[ii]
        assert min(abs(actual))>.1 and (np.all(actual*initial>0) or np.all(actual*initial<0))
        np.testing.assert_allclose(actual,done['magnetic_audit']['hubbard_3d_moment_muB'],atol=1e-12,rtol=0)
        values[name]=dict(prediction=prediction,level=job['level'],moments_muB=actual.tolist(),scf_error_Ry=residual,
                          iterations=int(conv.find('n_scf_steps').text),XML_text_discrepancies=discrepancies,
                          text_quantization_bounds=bounds,completion_sha256=sha(folder/'completed.json'))
        files += [folder/'completed.json',folder/'input.in',output,xmls[0]]
    checks=[]
    for left,right in p['pair_checks'][:3]:
        sentinels={}
        for sentinel in ['cubic','coupled6']:
            a,b=values[left+'__'+sentinel]['prediction'],values[right+'__'+sentinel]['prediction']
            delta=dict(absolute_energy_eV_per_atom=abs(a['energy_total_eV']-b['energy_total_eV'])/40,
                       force_max_component_eV_per_A=float(np.max(abs(np.array(a['forces_eV_per_A'])-b['forces_eV_per_A']))),
                       stress_max_component_GPa=float(np.max(abs(np.array(a['stress_tension_positive_GPa'])-b['stress_tension_positive_GPa']))))
            sentinels[sentinel]=dict(differences=delta,checks={k:v<=p['thresholds'][k] for k,v in delta.items()})
        relative={level:(values[level+'__coupled6']['prediction']['energy_total_eV']-values[level+'__cubic']['prediction']['energy_total_eV'])/40 for level in [left,right]}
        change=abs(relative[left]-relative[right]);passed=all(all(v['checks'].values()) for v in sentinels.values()) and change<=p['thresholds']['relative_energy_eV_per_atom']
        checks.append(dict(left=left,right=right,sentinels=sentinels,relative_energy_eV_per_atom=relative,
                           relative_energy_change_eV_per_atom=change,passed=passed))
    OUT.mkdir()
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),XML_decoded_cases=8,
                cases=values,completed_pair_checks=checks,original_thresholds=p['thresholds'],
                protocol_sha256=sha(BASE/'protocol.json'),full_reference_accepted=False,
                scope='Eight of ten registered Sr40 sentinel calculations. Fixed-cutoff k2 to k3 '
                      'comparison is now complete; final k3 to k4 comparison remains unfinished. '
                      'Original physical thresholds unchanged. XML/text quantization checks are '
                      'serialization bounds, not relaxed physical thresholds. No full distortion '
                      'curve, converged reference, phonon accuracy or spin ground-state claim.')
    (OUT/'audit.json').write_text(json.dumps(result,indent=2));files.append(OUT/'audit.json')
    with zipfile.ZipFile(OUT/'audit_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for path in dict.fromkeys(files):name=str(path.relative_to(ROOT));z.write(path,name);manifest[name]=sha(path)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    print(json.dumps(dict(cases=8,checks=checks,archive_sha256=sha(OUT/'audit_evidence.zip'),files=len(manifest))))


if __name__=='__main__':main()
