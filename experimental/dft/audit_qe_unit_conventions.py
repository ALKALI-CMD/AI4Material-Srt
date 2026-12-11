"""Quantify historical ASE-2006 versus QE-7.5 native unit conversions.

Do not mutate registered predictions, physical gates, or input structures.
"""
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
OUT=ROOT/'results/qe_unit_convention_audit_20261118'
BASE=ROOT/'results/qe_distortion_convergence_continuation_20261117'
AUDITS={'SrMnO3':'sr_convergence8_audit_20261118','CsPbI3_black':'cs_convergence9_audit_20261118_v2'}
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert not OUT.exists()
    constants=ROOT/'.physics-packages/qe_gpu_build_20261118_v2/source/q-e-qe-7.5/Modules/constants.f90'
    text=constants.read_text()
    def value(name):return float(re.search(r'::\s*'+name+r'\s*=\s*([\d.E+-]+)_DP',text).group(1))
    bohr=value('BOHR_RADIUS_SI')*1e10;hartree=value('HARTREE_SI')/value('ELECTRONVOLT_SI')
    stress=value('HARTREE_SI')/(value('BOHR_RADIUS_SI')**3)/1e9
    old=units.create_units('2006')
    factors=dict(energy_total_eV=hartree/old.Hartree,
                 forces_eV_per_A=(hartree/bohr)/(old.Hartree/old.Bohr),
                 stress_tension_positive_GPa=stress/(old.Hartree/old.Bohr**3/old.GPa))
    p=read(BASE/'protocol.json');files=[Path(__file__),constants,BASE/'protocol.json'];cases={};comparisons=[]
    for system,name in AUDITS.items():
        f=ROOT/'results'/name/'audit.json';a=read(f);files.append(f);cases[system]={}
        assert a['protocol_sha256']==sha(BASE/'protocol.json')
        for key,row in a['cases'].items():
            done=read(BASE/system/key/'completed.json');output=ROOT/done['output_path']
            assert sha(output)==done['output_sha256']
            xmls=list(output.parent.rglob('data-file-schema.xml'));assert len(xmls)==1
            result=ET.parse(xmls[0]).getroot().find('output');assert result.find('convergence_info/scf_conv/convergence_achieved').text.strip()=='true'
            prediction=dict(energy_total_eV=float(result.find('total_energy/etot').text)*hartree,
                            forces_eV_per_A=(np.fromstring(result.find('forces').text,sep=' ').reshape(40,3)*hartree/bohr).tolist(),
                            stress_tension_positive_GPa=(-np.fromstring(result.find('stress').text,sep=' ').reshape(3,3)*stress).tolist())
            shifts={}
            for metric,factor in factors.items():
                np.testing.assert_allclose(np.array(row['prediction'][metric])*factor,prediction[metric],atol=1e-9 if metric=='energy_total_eV' else 1e-12,rtol=0)
                shifts[metric]=float(np.max(abs(np.array(row['prediction'][metric])-np.array(prediction[metric]))))
            cases[system][key]=dict(QE2018_prediction=prediction,legacy_to_native_absolute_shift=shifts,
                                    geometry_Bohr_ratio=bohr/old.Bohr,XML_sha256=sha(xmls[0]),source_audit_sha256=sha(f))
            files.append(xmls[0])
        records=a['completed_pair_checks'] if 'completed_pair_checks' in a else a['pair_checks']
        for pair in records:
            left,right=pair['left'],pair['right'];updated={}
            for sentinel,previous in pair['sentinels'].items():
                x=cases[system][left+'__'+sentinel]['QE2018_prediction'];y=cases[system][right+'__'+sentinel]['QE2018_prediction']
                delta=dict(absolute_energy_eV_per_atom=abs(x['energy_total_eV']-y['energy_total_eV'])/40,
                           force_max_component_eV_per_A=float(np.max(abs(np.array(x['forces_eV_per_A'])-np.array(y['forces_eV_per_A'])))),
                           stress_max_component_GPa=float(np.max(abs(np.array(x['stress_tension_positive_GPa'])-np.array(y['stress_tension_positive_GPa'])))))
                checks={k:v<=p['thresholds'][k] for k,v in delta.items()};assert checks==previous['checks']
                updated[sentinel]=dict(native_differences=delta,checks=checks)
            relative=None;relative_pass=None
            if len(updated)==2:
                x={level:(cases[system][level+'__coupled6']['QE2018_prediction']['energy_total_eV']-cases[system][level+'__cubic']['QE2018_prediction']['energy_total_eV'])/40 for level in [left,right]}
                relative=abs(x[left]-x[right]);relative_pass=relative<=p['thresholds']['relative_energy_eV_per_atom']
                assert relative_pass==(pair['relative_energy_change_eV_per_atom']<=p['thresholds']['relative_energy_eV_per_atom'])
            comparisons.append(dict(system=system,left=left,right=right,sentinels=updated,
                                    native_relative_energy_change_eV_per_atom=relative,relative_check=relative_pass))
    assert sum(len(v) for v in cases.values())==17 and len(comparisons)==7
    OUT.mkdir()
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cases=cases,comparisons=comparisons,
                native_QE75_constants=dict(Bohr_A=bohr,Hartree_eV=hartree,atomic_stress_GPa=stress),
                legacy_ASE2006_constants=dict(Bohr_A=old.Bohr,Hartree_eV=old.Hartree,atomic_stress_GPa=old.Hartree/old.Bohr**3/old.GPa),
                conversion_factors=factors,original_physical_thresholds=p['thresholds'],
                all_available_physical_decisions_unchanged=True,registered_outputs_mutated=False,
                source_constants_sha256=sha(constants),
                source_url='https://raw.githubusercontent.com/QEF/q-e/qe-7.5/Modules/constants.f90',
                scope='17 independently audited sentinel outputs. Native-unit values are a diagnostic export, not '
                      'accepted converged references. Original ASE2006 predictions remain intact. A future native-unit '
                      'production protocol must convert all energies, forces, stresses and decoding references consistently; '
                      'do not mix conventions inside an absolute 1e-7 serialization comparison.')
    (OUT/'audit.json').write_text(json.dumps(result,indent=2));files.append(OUT/'audit.json')
    with zipfile.ZipFile(OUT/'audit_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):n=str(f.relative_to(ROOT));z.write(f,n);manifest[n]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    print(json.dumps(dict(cases=17,comparisons=7,conversion_factors=factors,decisions_unchanged=True,
                         maximum_absolute_shifts={metric:max(c['legacy_to_native_absolute_shift'][metric] for s in cases.values() for c in s.values()) for metric in factors},
                         archive_sha256=sha(OUT/'audit_evidence.zip'),files=len(manifest))))


if __name__=='__main__':main()
