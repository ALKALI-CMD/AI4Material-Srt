"""Independent XML audit of nine fixed CsPbI3 distortion sentinels."""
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
from ase.data import chemical_symbols

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
BASE=ROOT/'results/qe_distortion_convergence_continuation_20261117'
OUT=ROOT/'results/cs_convergence9_audit_20261118_v2'
U=units.create_units('2006')
QE_BOHR_A=0.529177210903
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def difference(a,b):
    return dict(absolute_energy_eV_per_atom=abs(a['energy_total_eV']-b['energy_total_eV'])/40,
                force_max_component_eV_per_A=float(np.max(abs(np.array(a['forces_eV_per_A'])-b['forces_eV_per_A']))),
                stress_max_component_GPa=float(np.max(abs(np.array(a['stress_tension_positive_GPa'])-b['stress_tension_positive_GPa']))))


def main():
    assert not OUT.exists()
    p=read(BASE/'protocol.json')
    for name,digest in p['scripts_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==digest
    assert sha(ROOT/'.physics-packages/qe-7.5/bin/pw.x')==p['qe_binary_sha256']
    paths=ROOT/'results/distortion_paths_20261116'
    for key,fn in [('path_protocol','protocol.json'),('path_structures','structures.json')]:
        assert sha(paths/fn)==p['source_hashes'][key]
    pseudo=ROOT/'data/external/sssp_1_3_0/prepared_manifest.json'
    assert sha(pseudo)==p['source_hashes']['pseudopotentials']
    constants=ROOT/'.physics-packages/qe_gpu_build_20261118_v2/source/q-e-qe-7.5/Modules/constants.f90'
    assert 'BOHR_RADIUS_SI   = 0.529177210903E-10_DP' in constants.read_text()
    failed=ROOT/'results/cs_convergence9_audit_20261118'
    assert read(failed/'failure.json')['source_sha256']==sha(ROOT/'experimental/dft/audit_cs_conv9.py')
    pm=read(pseudo)['selected']['PBE'];files=[BASE/'protocol.json',Path(__file__),pseudo,constants,
        ROOT/'experimental/dft/audit_cs_conv9.py',failed/'failure.json',failed/'failed_audit.log']
    for element in ['Cs','Pb','I']:
        path=ROOT/pm[element]['path'];assert sha(path)==pm[element]['sha256'];files.append(path)
    jobs={j['key']:j for j in p['jobs']['CsPbI3_black']}
    names=[level+'__'+s for level in ['cut0_k2','cut1_k2','cut2_k2','cut2_k3'] for s in ['cubic','coupled6']]+['cut2_k4__cubic']
    values={};geometries={}
    for name in names:
        folder=BASE/'CsPbI3_black'/name;done=read(folder/'completed.json');job=jobs[name]
        assert done['passed'] and done['exit_code']==0 and done['magnetic_audit']['passed'] and not done['magnetic_audit']['applicable']
        output=ROOT/done['output_path']
        assert sha(output)==done['output_sha256'] and sha(folder/'input.in')==done['input_sha256']==job['input_sha256']
        xmls=list(output.parent.rglob('data-file-schema.xml'));assert len(xmls)==1
        root=ET.parse(xmls[0]).getroot();assert root.attrib['Units']=='Hartree atomic units'
        for tag in ['lsda','noncolin','spinorbit']:assert root.find('input/spin/'+tag).text.strip()=='false'
        assert root.find('input/dft/functional').text.strip()=='PBE'
        species=root.findall('input/atomic_species/species')
        assert {s.attrib['name'] for s in species}=={'Cs','Pb','I'}
        for s in species:assert s.find('pseudo_file').text.strip()==pm[s.attrib['name']]['metadata']['filename']
        result=root.find('output');conv=result.find('convergence_info/scf_conv')
        assert conv.find('convergence_achieved').text.strip()=='true'
        residual=2*float(conv.find('scf_error').text);assert residual<=1e-9
        structure=result.find('atomic_structure');assert int(structure.attrib['nat'])==40
        key=name.split('__')[1];encoded=ET.tostring(structure,encoding='unicode')
        if key in geometries:assert geometries[key]==encoded
        else:geometries[key]=encoded
        atoms=structure.findall('atomic_positions/atom')
        assert [int(a.attrib['index']) for a in atoms]==list(range(1,41))
        assert [a.attrib['name'] for a in atoms]==[chemical_symbols[n] for n in job['structure']['numbers']]
        positions=np.array([np.fromstring(a.text,sep=' ') for a in atoms])*QE_BOHR_A
        cell=np.array([np.fromstring(structure.find('cell/a'+str(i)).text,sep=' ') for i in [1,2,3]])*QE_BOHR_A
        np.testing.assert_allclose(positions,job['structure']['positions_A'],atol=1e-9,rtol=0)
        np.testing.assert_allclose(cell,job['structure']['cell_A'],atol=1e-9,rtol=0)
        prediction=dict(energy_total_eV=float(result.find('total_energy/etot').text)*U.Hartree,
                        forces_eV_per_A=(np.fromstring(result.find('forces').text,sep=' ').reshape(40,3)*U.Hartree/U.Bohr).tolist(),
                        stress_tension_positive_GPa=(-np.fromstring(result.find('stress').text,sep=' ').reshape(3,3)*U.Hartree/U.Bohr**3/U.GPa).tolist())
        raw=output.read_text();assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw
        energy=float(re.findall(r'^!\s+total energy\s*=\s*([-+\d.]+)\s+Ry',raw,re.M)[-1])*U.Ry
        section=raw[raw.rfind('Forces acting on atoms'):]
        rows=re.findall(r'^\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)',section,re.M)[:40]
        assert [int(r[0]) for r in rows]==list(range(1,41))
        force=np.array([[float(v) for v in r[1:]] for r in rows])*U.Ry/U.Bohr
        stress_rows=raw[raw.rfind('total   stress'):].splitlines()[1:4]
        stress=-np.array([[float(v) for v in row.split()[:3]] for row in stress_rows])*U.Ry/U.Bohr**3/U.GPa
        text_values=dict(energy_total_eV=energy,forces_eV_per_A=force,stress_tension_positive_GPa=stress)
        bounds=dict(energy_total_eV=.5e-8*U.Ry+2e-10,forces_eV_per_A=.5e-8*U.Ry/U.Bohr+1e-12,
                    stress_tension_positive_GPa=.5e-8*U.Ry/U.Bohr**3/U.GPa+1e-10)
        discrepancies={}
        for key in prediction:
            np.testing.assert_allclose(text_values[key],done['prediction'][key],atol=1e-12,rtol=0)
            delta=float(np.max(np.abs(np.asarray(prediction[key])-text_values[key])))
            assert delta<=bounds[key];discrepancies[key]=delta
        geometry_check=dict(position_max_error_A=float(np.max(abs(positions-np.array(job['structure']['positions_A'])))),
                            cell_max_error_A=float(np.max(abs(cell-np.array(job['structure']['cell_A'])))),
                            position_error_with_legacy_Bohr_A=float(np.max(abs(positions*U.Bohr/QE_BOHR_A-np.array(job['structure']['positions_A'])))))
        values[name]=dict(prediction=prediction,level=job['level'],scf_error_Ry=residual,geometry_check=geometry_check,
                          iterations=int(conv.find('n_scf_steps').text),XML_text_discrepancies=discrepancies,
                          text_quantization_bounds=bounds,completion_sha256=sha(folder/'completed.json'))
        files += [folder/'completed.json',folder/'input.in',output,xmls[0]]
    checks=[]
    for left,right in p['pair_checks']:
        sentinels={}
        for s in ['cubic','coupled6']:
            if right+'__'+s not in values:continue
            delta=difference(values[left+'__'+s]['prediction'],values[right+'__'+s]['prediction'])
            sentinels[s]=dict(differences=delta,checks={k:v<=p['thresholds'][k] for k,v in delta.items()})
        complete=len(sentinels)==2
        relative={level:(values[level+'__coupled6']['prediction']['energy_total_eV']-values[level+'__cubic']['prediction']['energy_total_eV'])/40 for level in [left,right] if level+'__coupled6' in values}
        change=abs(relative[left]-relative[right]) if complete else None
        passed=all(all(v['checks'].values()) for v in sentinels.values()) and change<=p['thresholds']['relative_energy_eV_per_atom'] if complete else None
        checks.append(dict(left=left,right=right,sentinels=sentinels,complete=complete,relative_energy_eV_per_atom=relative,
                           relative_energy_change_eV_per_atom=change,passed=passed))
    OUT.mkdir()
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),XML_decoded_cases=9,
                cases=values,pair_checks=checks,original_thresholds=p['thresholds'],
                protocol_sha256=sha(BASE/'protocol.json'),full_reference_accepted=False,
                units=dict(geometry_Bohr_A=QE_BOHR_A,geometry_source='QE7.5 Modules/constants.f90, NIST2018',
                           geometry_representation_tolerance_A=1e-9,
                           prediction_convention='ASE CODATA2006, unchanged to reproduce the registered energy/force/stress records',
                           prior_audit_failure_retained=True,
                           documentation='https://raw.githubusercontent.com/QEF/q-e/qe-7.5/Modules/constants.f90'),
                scope='Fixed nine of ten Cs40 sentinel calculations. Final k3-to-k4 cubic comparison is available; '
                      'coupled6 and relative-energy comparison remain incomplete. Independent XML decoding, '
                      'registered geometry and actual pseudopotential hashes verified. PBE, nonspin, no SOC. '
                      'No full distortion curve, accepted physical reference, phonon accuracy or phase claim.')
    (OUT/'audit.json').write_text(json.dumps(result,indent=2));files.append(OUT/'audit.json')
    with zipfile.ZipFile(OUT/'audit_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for path in dict.fromkeys(files):
            name=str(path.relative_to(ROOT));z.write(path,name);manifest[name]=sha(path)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    print(json.dumps(dict(cases=9,checks=checks,archive_sha256=sha(OUT/'audit_evidence.zip'),files=len(manifest))))


if __name__=='__main__':main()
