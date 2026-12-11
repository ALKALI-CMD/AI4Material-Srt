"""Re-read all eleven native-FFTW strict I/O outputs from the completed archive.

This verifier imports no job launcher, changes no thresholds, and preserves
the four failed I/O comparisons. It is not a production-runtime approval.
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
from ase.units import create_units

ROOT=Path(__file__).resolve().parents[2]
ARCHIVE=ROOT/'artifacts/physical-study-20261117/qe_io_strict_atomic_completed_20261119.zip'
DIGEST='83b31a68ce3dee86d6e7748654fb40eb7f5c09380918ad6bd43ad4c1e4d70bb3'
BASE='results/qe_io_strict_atomic_20261118'
DEST=ROOT/'releases/numerical_runtime_20261118'
U=create_units('2006')
GEOMETRY_BOHR_A=.529177210903
SYSTEMS=['CsPbI3_black','SrMnO3','LaMnO3']
EXPECTED={(s,m) for s in SYSTEMS for m in ['low','low_repeat','minimal']+(['random_control'] if s!='CsPbI3_black' else [])}


def diff(a,b):
    assert set(a)==set(b)
    result={}
    for k,v in a.items():
        x,y=np.asarray(v),np.asarray(b[k])
        assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        result[k]=float(abs(x-y).max())
    return result


def decode(inp,raw,xml,system,mode):
    magnetic=system!='CsPbI3_black';nat=10 if magnetic else 5
    threshold=1e-18 if magnetic else 1e-10
    assert int(re.search(r'(?m)^\s*nat\s*=\s*(\d+)',inp).group(1))==nat
    assert int(re.search(r'(?m)^\s*nspin\s*=\s*(\d+)',inp).group(1))==(2 if magnetic else 1)
    assert float(re.search(r'(?m)^\s*conv_thr\s*=\s*([0-9.Ee+\-]+)',inp).group(1))==threshold
    assert re.search(r"(?m)^\s*disk_io\s*=\s*'([^']+)'",inp).group(1)==('minimal' if mode=='minimal' else 'low')
    assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw and 'GPU acceleration is ACTIVE.' not in raw
    lines=inp.split('ATOMIC_POSITIONS angstrom\n')[1].splitlines()[:nat]
    labels=[line.split()[0] for line in lines]
    positions=np.array([[float(v) for v in line.split()[1:4]] for line in lines])
    cell=np.array([[float(v) for v in line.split()] for line in inp.split('CELL_PARAMETERS angstrom\n')[1].splitlines()[:3]])
    tree=ET.fromstring(xml);assert tree.attrib['Units']=='Hartree atomic units'
    out=tree.find('output');conv=out.find('convergence_info/scf_conv')
    assert conv.findtext('convergence_achieved').strip()=='true'
    residual=2*float(conv.findtext('scf_error'));assert np.isfinite(residual) and 0<=residual<=threshold
    structure=out.find('atomic_structure');nodes=structure.findall('atomic_positions/atom')
    assert int(structure.attrib['nat'])==nat and [n.attrib['name'] for n in nodes]==labels
    assert [int(n.attrib['index']) for n in nodes]==list(range(1,nat+1))
    actual=np.array([np.fromstring(n.text,sep=' ') for n in nodes])*GEOMETRY_BOHR_A
    actual_cell=np.array([np.fromstring(n.text,sep=' ') for n in structure.findall('cell/*')])*GEOMETRY_BOHR_A
    np.testing.assert_allclose(actual,positions,atol=1e-8,rtol=0)
    np.testing.assert_allclose(actual_cell,cell,atol=1e-8,rtol=0)
    pred=dict(energy_total_eV=float(out.findtext('total_energy/etot'))*U.Hartree,
              forces_eV_per_A=(np.fromstring(out.findtext('forces'),sep=' ').reshape(nat,3)*U.Hartree/U.Bohr).tolist(),
              stress_tension_positive_GPa=(-np.fromstring(out.findtext('stress'),sep=' ').reshape(3,3)*U.Hartree/U.Bohr**3/U.GPa).tolist())
    energy_text=float(re.findall(r'^!\s+total energy\s*=\s*([-+\d.]+)\s+Ry',raw,re.M)[-1])*U.Ry
    force_lines=re.findall(r'^\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)',raw[raw.rfind('Forces acting on atoms'):],re.M)[:nat]
    assert [int(line[0]) for line in force_lines]==list(range(1,nat+1))
    force_text=np.array([[float(v) for v in line[1:]] for line in force_lines])*U.Ry/U.Bohr
    stress_text=-np.array([[float(v) for v in line.split()[:3]] for line in raw[raw.rfind('total   stress'):].splitlines()[1:4]])*U.Ry/U.Bohr**3/U.GPa
    text_errors=dict(energy_total_eV=abs(energy_text-pred['energy_total_eV']),
                     forces_eV_per_A=float(abs(force_text-pred['forces_eV_per_A']).max()),
                     stress_tension_positive_GPa=float(abs(stress_text-pred['stress_tension_positive_GPa']).max()))
    rounding=dict(energy_total_eV=.5e-8*U.Ry+2e-10,forces_eV_per_A=.5e-8*U.Ry/U.Bohr+1e-12,
                  stress_tension_positive_GPa=.5e-8*U.Ry/U.Bohr**3/U.GPa+1e-10)
    assert all(text_errors[k]<=rounding[k] for k in rounding)
    initializer=re.findall(r'^\s*Starting wfcs are\s+(\d+)\s+([^\n]+)',raw,re.M);assert len(initializer)==1
    if magnetic:
        assert int(initializer[0][0])=={'SrMnO3':76,'LaMnO3':114}[system]
        assert int(initializer[0][0])>=int(re.findall(r'number of Kohn-Sham states\s*=\s*(\d+)',raw)[0])
        assert ('random' in initializer[0][1])==(mode=='random_control')
        assert re.search(r"(?m)^\s*startingwfc\s*=\s*'([^']+)'",inp).group(1)==('atomic+random' if mode=='random_control' else 'atomic')
        moments={}
        for line in raw[raw.rindex('HUBBARD OCCUPATIONS'):].splitlines():
            if 'Tr[ns(' not in line:continue
            i=int(re.search(r'Tr\[ns\(\s*(\d+)\)',line).group(1))-1
            assert i not in moments
            up,down,total=map(float,line.split('=')[1].split());assert abs(up+down-total)<=3e-5
            moments[i]=up-down
        assert set(moments)=={1,6} and labels[1]=='Mn' and labels[6]=='Mn1'
        assert moments[1]*moments[6]<0 and min(abs(v) for v in moments.values())>.1
        pred.update(hubbard_3d_moment_muB=[moments[1],moments[6]],
                    total_magnetization_muB=float(re.findall(r'^\s*total magnetization\s*=\s*([-+\d.Ee]+)',raw,re.M)[-1]))
    diff(pred,pred)
    return dict(prediction=pred,iterations=int(conv.findtext('n_scf_steps')),scf_error_Ry=residual,
                input_positions_A=positions.tolist(),input_cell_A=cell.tolist(),labels=labels,initializer=initializer,
                XML_text_differences=text_errors,XML_text_rounding_bounds=rounding,
                input_XML_geometry_max_error_A=float(max(abs(actual-positions).max(),abs(actual_cell-cell).max())))


def main():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()==DIGEST
    with zipfile.ZipFile(ARCHIVE) as z:
        names=z.namelist();assert len(names)==len(set(names)) and z.testzip() is None
        manifest=json.loads(z.read('manifest.json'));assert set(names)==set(manifest)|{'manifest.json'}
        for name,h in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
        j=lambda name:json.loads(z.read(name))
        protocol=j(BASE+'/protocol.json');completed=j(BASE+'/completed.json')
        assert completed['protocol_sha256']==hashlib.sha256(z.read(BASE+'/protocol.json')).hexdigest()
        assert len(protocol['cases'])==11 and {(c['system'],c['mode']) for c in protocol['cases']}==EXPECTED
        assert completed['cases']==completed['decoded_cases']==11
        assert protocol['absolute_IO_parity_limit']==1e-7
        assert protocol['initializer_branch_limits']==dict(energy_eV_per_atom=1e-6,forces_eV_per_A=1e-5,stress_GPa=1e-4)
        values={};normal={s:[] for s in SYSTEMS};rows=[]
        for case in protocol['cases']:
            system,mode=case['system'],case['mode'];folder=case['folder']
            receipt=j(BASE+'/'+system+'__'+mode+'_decoded.json')
            assert receipt['exit_code']==0 and receipt['passed_decode']
            assert receipt['case']==case
            assert hashlib.sha256(z.read(folder+'/input.in')).hexdigest()==case['input_sha256']
            for name,h in receipt['artifacts_sha256'].items():assert hashlib.sha256(z.read(folder+'/'+name)).hexdigest()==h
            inp=z.read(folder+'/input.in').decode();raw=z.read(folder+'/pw.out').decode()
            normal[system].append(re.sub(r'(?m)^\s*(?:outdir|disk_io|startingwfc)\s*=.*$','',inp))
            record=decode(inp,raw,z.read(folder+'/scratch/reference.save/data-file-schema.xml'),system,mode)
            pred=record['prediction'];expected=dict(receipt['decoded']['prediction'])
            if system!='CsPbI3_black':
                mag=receipt['decoded']['magnetic_audit'];assert mag['passed'] and mag['requested_pattern']=={'SrMnO3':'G-AFM','LaMnO3':'A-AFM-z'}[system]
                expected.update({k:mag[k] for k in ['hubbard_3d_moment_muB','total_magnetization_muB']})
                assert record['scf_error_Ry']==receipt['decoded']['strict_initializer_audit']['residual_Ry']
            assert all(v==0 for v in diff(pred,expected).values())
            values[(system,mode)]=pred;rows.append(dict(system=system,mode=mode,reused=case['reused'],**record))
        assert all(len(set(items))==1 for items in normal.values())
        comparisons=[];branches=[]
        for system in SYSTEMS:
            for mode in ['low_repeat','minimal']:
                delta=diff(values[(system,'low')],values[(system,mode)])
                comparisons.append(dict(system=system,left='low',right=mode,available=True,differences=delta,passed=all(v<=1e-7 for v in delta.values())))
            if system!='CsPbI3_black':
                delta=diff(values[(system,'low')],values[(system,'random_control')]);en=delta['energy_total_eV']/10
                branches.append(dict(system=system,available=True,differences=delta,energy_per_atom_eV=en,
                                     passed=en<=1e-6 and delta['forces_eV_per_A']<=1e-5 and delta['stress_tension_positive_GPa']<=1e-4))
        assert comparisons==completed['comparisons'] and branches==completed['initializer_branch_checks']
        assert completed['passed']==all(c['passed'] for c in comparisons+branches)
        result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),archive_sha256=DIGEST,
                    archive_members=len(names),all_11_raw_outputs_replayed=True,normalized_inputs_equal=True,
                    verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    protocol_sha256=completed['protocol_sha256'],cases=rows,comparisons=comparisons,initializer_branch_checks=branches,
                    original_decisions_preserved=True,passed=completed['passed'],production_authorized=False,
                    scientific_scope='Numerical repeatability on three small fixtures. Eight magnetic outputs reached 1e-18 Ry; Cs reuses three original 1e-10 Ry outputs. Not physical convergence or phonon accuracy.')
        DEST.mkdir(exist_ok=True)
        (DEST/'native_strict_full_completed.json').write_bytes(z.read(BASE+'/completed.json'))
        (DEST/'native_strict_full_verified.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(dict(cases=len(rows),members=len(names),IO_passed=sum(c['passed'] for c in comparisons),IO_failed=sum(not c['passed'] for c in comparisons),branches_passed=sum(c['passed'] for c in branches),solver=[{k:c[k] for k in ['system','mode','iterations','scf_error_Ry']} for c in rows])))


if __name__=='__main__':main()
