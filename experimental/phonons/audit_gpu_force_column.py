"""Independent five-output GPU derivative audit while the CPU panel continues."""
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
OUT=ROOT/'results/qe_gpu_force_column_audit_20261118'
U=units.create_units('2006')
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def derivative(plus,minus,zero,h):
    column=-(np.asarray(plus['forces_eV_per_A'])-np.asarray(minus['forces_eV_per_A']))/(2*h)
    energy=(plus['energy_total_eV']-2*zero['energy_total_eV']+minus['energy_total_eV'])/h**2
    return column,float(energy)


def polynomial_check():
    # Nonzero linear gradient and off-diagonal Hessian check sign, axis and factor.
    n=6;j=3;hessian=np.arange(n*n,dtype=float).reshape(n,n)
    hessian=(hessian+hessian.T)/20;g=np.arange(n)/8;quartic=3.
    def prediction(t):
        x=np.zeros(n);x[j]=t
        f=-g-hessian@x;f[j]-=quartic*t**3/6
        return dict(energy_total_eV=float(g@x+.5*x@hessian@x+quartic*t**4/24),forces_eV_per_A=f.reshape(2,3).tolist())
    columns=[];energies=[]
    for h in [.5,.25]:
        col,energy=derivative(prediction(h),prediction(-h),prediction(0),h)
        expected=hessian[:,j].copy();expected[j]+=quartic*h*h/6
        np.testing.assert_allclose(col.ravel(),expected,atol=1e-13,rtol=0)
        np.testing.assert_allclose(energy,hessian[j,j]+quartic*h*h/12,atol=1e-13,rtol=0)
        columns.append(col.ravel());energies.append(energy)
    np.testing.assert_allclose((4*columns[1]-columns[0])/3,hessian[:,j],atol=1e-13,rtol=0)
    np.testing.assert_allclose((4*energies[1]-energies[0])/3,hessian[j,j],atol=1e-13,rtol=0)
    return dict(nonstationary_quartic_polynomial=True,off_diagonal_sign_and_shape=True,Richardson_quartic_cancellation=True)


def main():
    assert not OUT.exists()
    component_checks=polynomial_check();p=read(BASE/'protocol.json');worker=read(BASE/'GPU_completed.json')
    assert worker['protocol_sha256']==sha(BASE/'protocol.json')
    assert set(worker['cases'])=={c['name'] for c in p['cases'] if c['device']=='GPU'}
    for name,h in p['dependencies_sha256'].items():assert sha(ROOT/name)==h
    for name,h in p['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==h
    for b in p['binaries'].values():assert sha(Path(b['path']))==b['sha256']
    cases=[dict(name='GPU_zero',folder=p['references']['GPU'],distance_A=0.,sign=0)]
    cases += [c for c in p['cases'] if c['device']=='GPU']
    predictions={};geometry={};audits={};files=[Path(__file__),BASE/'protocol.json',BASE/'GPU_completed.json']
    for case in cases:
        folder=ROOT/case['folder'];done=read(folder/'completed.json')
        assert done['passed_decode'] and done['exit_code']==0
        if case['name']!='GPU_zero':assert sha(folder/'completed.json')==worker['cases'][case['name']]
        for name,h in done['artifacts_sha256'].items():assert sha(folder/name)==h;files.append(folder/name)
        files.append(folder/'completed.json')
        xml=ET.parse(folder/'scratch/reference.save/data-file-schema.xml').getroot()
        assert xml.attrib['Units']=='Hartree atomic units'
        value=xml.find('output');conv=value.find('convergence_info/scf_conv')
        assert conv.find('convergence_achieved').text.strip()=='true'
        residual=2*float(conv.find('scf_error').text);assert residual<=1e-18
        structure=value.find('atomic_structure');assert int(structure.attrib['nat'])==10
        pos=np.array([np.fromstring(a.text,sep=' ') for a in structure.findall('atomic_positions/atom')])*.529177210903
        cell=np.array([np.fromstring(a.text,sep=' ') for a in structure.findall('cell/*')])*.529177210903
        geometry[case['name']]=dict(positions=pos,cell=cell)
        prediction=dict(energy_total_eV=float(value.find('total_energy/etot').text)*U.Hartree,
                        forces_eV_per_A=(np.fromstring(value.find('forces').text,sep=' ').reshape(10,3)*U.Hartree/U.Bohr).tolist(),
                        stress_tension_positive_GPa=(-np.fromstring(value.find('stress').text,sep=' ').reshape(3,3)*U.Hartree/U.Bohr**3/U.GPa).tolist())
        for key in prediction:np.testing.assert_allclose(prediction[key],done['decoded']['prediction'][key],atol=1e-12,rtol=0)
        raw=(folder/'pw.out').read_text();assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw
        assert re.search(r'GPU acceleration is ACTIVE\.\s+1 visible GPUs',raw)
        assert re.findall(r'Starting wfcs are\s+(\d+)\s+([^\n]+)',raw)==[('76','atomic wfcs')]
        text_energy=float(re.findall(r'^!\s+total energy\s*=\s*([-+\d.]+)\s+Ry',raw,re.M)[-1])*U.Ry
        rows=re.findall(r'^\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)',raw[raw.rfind('Forces acting on atoms'):],re.M)[:10]
        assert [int(x[0]) for x in rows]==list(range(1,11))
        text_force=np.array([[float(x) for x in row[1:]] for row in rows])*U.Ry/U.Bohr
        text_stress=-np.array([[float(x) for x in line.split()[:3]] for line in raw[raw.rfind('total   stress'):].splitlines()[1:4]])*U.Ry/U.Bohr**3/U.GPa
        delta=dict(energy_total_eV=abs(text_energy-prediction['energy_total_eV']),forces_eV_per_A=float(np.max(abs(text_force-prediction['forces_eV_per_A']))),stress_tension_positive_GPa=float(np.max(abs(text_stress-prediction['stress_tension_positive_GPa']))))
        bounds=dict(energy_total_eV=.5e-8*U.Ry+2e-10,forces_eV_per_A=.5e-8*U.Ry/U.Bohr+1e-12,stress_tension_positive_GPa=.5e-8*U.Ry/U.Bohr**3/U.GPa+1e-10)
        assert all(delta[k]<=bounds[k] for k in delta)
        moments={}
        for line in raw[raw.rfind('HUBBARD OCCUPATIONS'):].splitlines():
            if 'Tr[ns(' not in line:continue
            atom=int(re.search(r'Tr\[ns\(\s*(\d+)\)',line).group(1))-1
            up,down,total=map(float,line.split('=')[1].split());assert abs(up+down-total)<=3e-5
            moments[atom]=up-down
        assert set(moments)=={1,6} and moments[1]*moments[6]<0 and min(abs(x) for x in moments.values())>.1
        predictions[case['name']]=prediction
        audits[case['name']]=dict(residual_Ry=residual,iterations=int(conv.find('n_scf_steps').text),text_quantization_differences=delta,text_quantization_bounds=bounds,signed_Mn_moments_muB=moments,completion_sha256=sha(folder/'completed.json'))
    zero=geometry['GPU_zero']
    for case in cases[1:]:
        actual=geometry[case['name']];expected=np.zeros((10,3));expected[2,0]=case['sign']*case['distance_A']
        np.testing.assert_allclose(actual['positions']-zero['positions'],expected,atol=1e-9,rtol=0)
        np.testing.assert_allclose(actual['cell'],zero['cell'],atol=1e-12,rtol=0)
    columns={}
    for h in [.01,.005]:
        col,energy=derivative(predictions[f'GPU_h{h:.3f}_plus'],predictions[f'GPU_h{h:.3f}_minus'],predictions['GPU_zero'],h)
        columns[str(h)]=dict(h_A=h,column_eV_per_A2=col.tolist(),force_diagonal_eV_per_A2=float(col[2,0]),energy_diagonal_eV_per_A2=energy,difference_eV_per_A2=energy-float(col[2,0]))
    large,small=columns['0.01'],columns['0.005']
    richardson=dict(force_diagonal_eV_per_A2=(4*small['force_diagonal_eV_per_A2']-large['force_diagonal_eV_per_A2'])/3,
                    energy_diagonal_eV_per_A2=(4*small['energy_diagonal_eV_per_A2']-large['energy_diagonal_eV_per_A2'])/3)
    refinement=dict(max_column_change_eV_per_A2=float(np.max(abs(np.array(large['column_eV_per_A2'])-np.array(small['column_eV_per_A2'])))),
                    energy_force_discrepancy_ratio=abs(large['difference_eV_per_A2']/small['difference_eV_per_A2']),
                    Richardson_diagnostic=richardson,
                    Richardson_energy_force_difference_eV_per_A2=richardson['energy_diagonal_eV_per_A2']-richardson['force_diagonal_eV_per_A2'])
    OUT.mkdir()
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=sha(BASE/'protocol.json'),
                decoded_cases=5,component_checks=component_checks,audits=audits,predictions=predictions,columns=columns,refinement=refinement,
                scope='GPU-only diagnostic on one nonstationary ten-atom Sr fixture and one O/x displacement. '
                      'Four new SCFs and one reused zero-displacement baseline; all arrays decoded independently '
                      'from XML, with separate text quantization and geometry/magnetic checks. Two h values '
                      'do not establish an asymptotic error law. Richardson values are diagnostic only, with '
                      'no new pass/fail threshold. CPU counterpart, full-Hessian convergence, production GPU '
                      'approval, physical stability and independent phonon validation are not established.')
    (OUT/'audit.json').write_text(json.dumps(result,indent=2));files.append(OUT/'audit.json')
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):n=str(f.relative_to(ROOT));z.write(f,n);manifest[n]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    receipt=dict(archive_sha256=sha(OUT/'evidence.zip'),files=len(manifest),decoded_cases=5,columns={k:{n:v for n,v in c.items() if n!='column_eV_per_A2'} for k,c in columns.items()},refinement=refinement)
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
