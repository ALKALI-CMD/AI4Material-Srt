"""Full ten-output independent replay after both fixed force-column workers finish.

Reads two zero-displacement references and all eight displaced SCFs. Launches no
electronic calculation, changes no native source, and approves no production job.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
from ase import units

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
BASE=ROOT/'results/qe_force_column_diagnostic_20261118'
OUT=ROOT/'results/qe_force_column_full_audit_20261119'
PREFLIGHT=ROOT/'results/qe_force_column_full_audit_preflight_20261119.json'
U=units.create_units('2006')
DEVICES=['CPU','GPU'];STEPS=[.01,.005]
EXPECTED={d+'_zero' for d in DEVICES}|{f'{d}_h{h:.3f}_{s}' for d in DEVICES for h in STEPS for s in ['plus','minus']}
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def actual(receipt):
    f=Path('/proc')/str(receipt['pid'])
    try:
        cmd=[v.decode() for v in (f/'cmdline').read_bytes().split(b'\0') if v]
        stat=(f/'stat').read_text().split(') ',1)[1].split()
    except FileNotFoundError:return dict(live=False,reason='missing_handle')
    return dict(live=stat[0]!='Z' and cmd==receipt['command'] and
                ('start_ticks' not in receipt or int(stat[19])==receipt['start_ticks']),
                state=stat[0],command=cmd,start_ticks=int(stat[19]))


def decode(folder,device):
    """Parse XML without the experiment's decoder; compare printed serialization."""
    assert device in DEVICES
    inp=(folder/'input.in').read_text()
    assert int(re.search(r'(?m)^\s*nat\s*=\s*(\d+)',inp).group(1))==10
    lines=inp.split('ATOMIC_POSITIONS angstrom\n')[1].splitlines()[:10]
    labels=[s.split()[0] for s in lines]
    positions=np.array([[float(v) for v in s.split()[1:4]] for s in lines])
    cell=np.array([[float(v) for v in s.split()] for s in inp.split('CELL_PARAMETERS angstrom\n')[1].splitlines()[:3]])
    xml=ET.parse(folder/'scratch/reference.save/data-file-schema.xml').getroot()
    assert xml.attrib['Units']=='Hartree atomic units'
    out=xml.find('output');conv=out.find('convergence_info/scf_conv')
    assert conv.find('convergence_achieved').text.strip()=='true'
    residual=2*float(conv.find('scf_error').text);assert residual<=1e-18
    structure=out.find('atomic_structure');nodes=structure.findall('atomic_positions/atom')
    assert int(structure.attrib['nat'])==10 and [n.attrib['name'] for n in nodes]==labels
    assert [int(n.attrib['index']) for n in nodes]==list(range(1,11))
    pos=np.array([np.fromstring(n.text,sep=' ') for n in nodes])*.529177210903
    lattice=np.array([np.fromstring(n.text,sep=' ') for n in structure.findall('cell/*')])*.529177210903
    np.testing.assert_allclose(pos,positions,atol=1e-9,rtol=0)
    np.testing.assert_allclose(lattice,cell,atol=1e-9,rtol=0)
    pred=dict(energy_total_eV=float(out.find('total_energy/etot').text)*U.Hartree,
        forces_eV_per_A=(np.fromstring(out.find('forces').text,sep=' ').reshape(10,3)*U.Hartree/U.Bohr).tolist(),
        stress_tension_positive_GPa=(-np.fromstring(out.find('stress').text,sep=' ').reshape(3,3)*U.Hartree/U.Bohr**3/U.GPa).tolist())
    raw=(folder/'pw.out').read_text()
    assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw
    assert ('GPU acceleration is ACTIVE.' in raw)==(device=='GPU')
    assert re.findall(r'Starting wfcs are\s+(\d+)\s+([^\n]+)',raw)==[('76','atomic wfcs')]
    et=float(re.findall(r'^!\s+total energy\s*=\s*([-+\d.]+)\s+Ry',raw,re.M)[-1])*U.Ry
    lines=re.findall(r'^\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)',raw[raw.rfind('Forces acting on atoms'):],re.M)[:10]
    assert [int(r[0]) for r in lines]==list(range(1,11))
    ft=np.array([[float(v) for v in r[1:]] for r in lines])*U.Ry/U.Bohr
    st=-np.array([[float(v) for v in line.split()[:3]] for line in raw[raw.rfind('total   stress'):].splitlines()[1:4]])*U.Ry/U.Bohr**3/U.GPa
    errors=dict(energy_total_eV=abs(et-pred['energy_total_eV']),forces_eV_per_A=float(np.max(abs(ft-pred['forces_eV_per_A']))),stress_tension_positive_GPa=float(np.max(abs(st-pred['stress_tension_positive_GPa']))))
    bounds=dict(energy_total_eV=.5e-8*U.Ry+2e-10,forces_eV_per_A=.5e-8*U.Ry/U.Bohr+1e-12,stress_tension_positive_GPa=.5e-8*U.Ry/U.Bohr**3/U.GPa+1e-10)
    assert all(errors[k]<=bounds[k] for k in errors)
    moments={}
    for line in raw[raw.rfind('HUBBARD OCCUPATIONS'):].splitlines():
        if 'Tr[ns(' in line:
            i=int(re.search(r'Tr\[ns\(\s*(\d+)\)',line).group(1))-1
            up,down,total=map(float,line.split('=')[1].split());assert abs(up+down-total)<=3e-5
            moments[i]=up-down
    assert set(moments)=={1,6} and moments[1]*moments[6]<0 and min(abs(v) for v in moments.values())>.1
    pred['hubbard_3d_moment_muB']=[moments[i] for i in [1,6]]
    pred['total_magnetization_muB']=float(re.findall(r'^\s*total magnetization\s*=\s*([-+\d.Ee]+)',raw,re.M)[-1])
    return dict(prediction=pred,positions_A=pos.tolist(),cell_A=lattice.tolist(),labels=labels,
        scf_error_Ry=residual,iterations=int(conv.find('n_scf_steps').text),
        XML_text_differences=errors,XML_text_rounding_bounds=bounds,
        units='QE NIST2018 geometry; frozen ASE CODATA2006 E/F/S; printed Hubbard moment precision')


def compare(a,b):
    if set(a)!=set(b):raise ValueError('Different prediction fields')
    differences={}
    for k in a:
        x,y=np.asarray(a[k]),np.asarray(b[k])
        if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite or incompatible prediction')
        differences[k]=float(np.max(abs(x-y)))
    return dict(differences=differences,passed=all(v<=1e-7 for v in differences.values()),
        failed_components=[k for k,v in differences.items() if v>1e-7])


def reductions(values):
    if set(values)!=EXPECTED:raise ValueError('Require all ten outputs, including both zero references')
    for v in values.values():
        if np.asarray(v['forces_eV_per_A']).shape!=(10,3):raise ValueError('Expected full 10x3 force array')
        compare(v,v)
    comparisons=[];columns={};bounds=[];refinements=[]
    for h in STEPS:
        for sign in ['plus','minus']:
            a,b=[f'{d}_h{h:.3f}_{sign}' for d in DEVICES]
            comparisons.append(dict(h_A=h,sign=1 if sign=='plus' else -1,left=a,right=b,**compare(values[a],values[b])))
        for device in DEVICES:
            a,b=[values[f'{device}_h{h:.3f}_{s}'] for s in ['plus','minus']]
            zero=values[device+'_zero'];col=-(np.array(a['forces_eV_per_A'])-np.array(b['forces_eV_per_A']))/(2*h)
            curvature=(a['energy_total_eV']-2*zero['energy_total_eV']+b['energy_total_eV'])/h**2
            columns[f'{device}_{h}']=dict(device=device,h_A=h,force_constant_column_eV_per_A2=col.tolist(),
                diagonal_force_curvature_eV_per_A2=float(col[2,0]),diagonal_energy_curvature_eV_per_A2=float(curvature),
                energy_force_curvature_difference_eV_per_A2=float(curvature-col[2,0]))
        change=float(np.max(abs(np.array(columns[f'CPU_{h}']['force_constant_column_eV_per_A2'])-columns[f'GPU_{h}']['force_constant_column_eV_per_A2'])))
        bound=sum(c['differences']['forces_eV_per_A'] for c in comparisons if c['h_A']==h)/(2*h)
        assert change<=bound+1e-10
        bounds.append(dict(h_A=h,cross_device_column_max_difference_eV_per_A2=change,actual_force_difference_bound_eV_per_A2=bound))
    for d in DEVICES:
        a,b=[np.array(columns[f'{d}_{h}']['force_constant_column_eV_per_A2']) for h in STEPS]
        refinements.append(dict(device=d,max_column_change_eV_per_A2=float(np.max(abs(a-b)))))
    return dict(comparisons=comparisons,columns=columns,cross_device_bounds=bounds,displacement_refinement=refinements,
        zero_reference_comparison=compare(values['CPU_zero'],values['GPU_zero']),
        all_four_displaced_pairs_passed=all(c['passed'] for c in comparisons))


def source_cases(p):
    return [dict(name=d+'_zero',device=d,folder=p['references'][d],distance_A=0.,sign=0) for d in DEVICES]+p['cases']


def verify(p):
    for n,h in p['dependencies_sha256'].items():assert sha(ROOT/n)==h,n
    source=read(BASE/'protocol.json')
    for n,h in source['dependencies_sha256'].items():assert sha(ROOT/n)==h,n
    for n,h in source['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/n)==h,n
    for b in source['binaries'].values():assert sha(Path(b['path']))==b['sha256']
    for c in source['cases']:assert sha(ROOT/c['folder']/'input.in')==c['input_sha256']


def register():
    assert not OUT.exists()
    preflight=read(PREFLIGHT);assert preflight['exit_code']==0 and 'passed' in preflight['stdout']
    for n,h in preflight['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/n)==h
    for row in preflight['existing_output_replay']:
        assert sha(ROOT/row['completion_path'])==row['completion_sha256']
        for n,h in row['artifacts_sha256'].items():assert sha(ROOT/row['folder']/n)==h
    p=read(BASE/'protocol.json');assert p['unchanged_absolute_EFS_and_moment_limit']==1e-7
    assert p['conv_thr_Ry']==1e-18 and p['displaced_atom_zero_based']==2 and p['cartesian_axis_zero_based']==0
    assert len(source_cases(p))==10 and {c['name'] for c in source_cases(p)}==EXPECTED
    handles=read(BASE/'launch.json')['workers'];collector=read(BASE/'collector_launch.json');state=actual(collector)
    assert state['live'];collector['start_ticks']=state['start_ticks']
    for d,h in handles.items():
        state=actual(h)
        if state['live']:h['start_ticks']=state['start_ticks']
        else:assert (BASE/(d+'_completed.json')).exists()
    dependencies=[BASE/'protocol.json',BASE/'launch.json',BASE/'collector_launch.json',Path(__file__),
        ROOT/'experimental/phonons/test_qe_force_column_full_audit.py',PREFLIGHT]
    for d in DEVICES:
        f=ROOT/p['references'][d];r=read(f/'completed.json');assert r['passed_decode'] and r['exit_code']==0
        dependencies += [f/'completed.json']+[f/n for n in r['artifacts_sha256']]
    result=dict(at_utc=now(),expected_new_cases=8,expected_reference_cases=2,expected_outputs=10,
        workers=handles,collector=collector,dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in dependencies},
        original_absolute_EFS_and_moment_limit=1e-7,resources=dict(CPU_workers=1,CPU_threads=1,GPUs=0),
        scope='Wait for the existing workers and collector to terminate, then independently decode all ten raw XML/text outputs, verify original identities and paired geometry, and reconstruct all four comparisons and four force columns. Every missing/nonconverged/invalid result is retained as a failure. Curvature differences are descriptive with no invented pass threshold. No new SCF, runtime change, retry, production dispatch or physical-accuracy claim.')
    OUT.mkdir();dump(OUT/'protocol.json',result);verify(result)
    print(json.dumps(dict(registered=True,protocol_sha256=sha(OUT/'protocol.json'))))


def run():
    p=read(OUT/'protocol.json');verify(p)
    while True:
        states={d:actual(h) for d,h in p['workers'].items()};collector=actual(p['collector'])
        for d,state in states.items():
            if not state['live'] and not (BASE/(d+'_completed.json')).exists():raise RuntimeError(d+' worker ended without completion')
        if not collector['live']:
            if not (BASE/'completed.json').exists():raise RuntimeError('Collector ended without completion')
            if any(s['live'] for s in states.values()):raise RuntimeError('Collector completed before worker termination')
            break
        dump(OUT/'status.json',dict(at_utc=now(),phase='waiting_for_complete_fixed_panel',pid=os.getpid(),workers=states,collector=collector))
        time.sleep(30)
    source=read(BASE/'protocol.json');end=read(BASE/'completed.json')
    assert end['protocol_sha256']==sha(BASE/'protocol.json')
    files=[Path(__file__),OUT/'protocol.json',OUT/'launch.json',BASE/'protocol.json',BASE/'completed.json']
    values={};audits={};failures={};normalized={}
    for c in source_cases(source):
        folder=ROOT/c['folder'];rp=folder/'completed.json';r=read(rp)
        if c['distance_A']:
            worker=read(BASE/(c['device']+'_completed.json'))
            assert worker['protocol_sha256']==sha(BASE/'protocol.json') and worker['cases'][c['name']]==sha(rp)
        for n,h in r['artifacts_sha256'].items():assert sha(folder/n)==h;files.append(folder/n)
        files.append(rp)
        try:
            assert r['passed_decode'] and r['exit_code']==0
            val=decode(folder,c['device'])
            for k,v in val['prediction'].items():
                expected=r['decoded']['prediction'].get(k,r['decoded']['magnetic_audit'].get(k))
                np.testing.assert_allclose(v,expected,atol=1e-12,rtol=0)
            normalized[c['name']]=re.sub(r"(?m)^\s*outdir\s*=.*$",'',(folder/'input.in').read_text())
            audits[c['name']]=dict(completion_sha256=sha(rp),**val);values[c['name']]=val['prediction']
        except Exception as e:failures[c['name']]=repr(e)
    result=dict(at_utc=now(),audit_completed=True,expected_outputs=10,independently_decoded_outputs=len(values),
        all_outputs_independently_decoded=not failures,failures=failures,audits=audits,scope=p['scope'],protocol_sha256=sha(OUT/'protocol.json'))
    if not failures:
        for c in source_cases(source):
            d=c['device'];zero=audits[d+'_zero'];actual_case=audits[c['name']]
            expected=np.zeros((10,3));expected[2,0]=c['sign']*c['distance_A']
            np.testing.assert_allclose(np.array(actual_case['positions_A'])-zero['positions_A'],expected,atol=1e-9,rtol=0)
            np.testing.assert_allclose(actual_case['cell_A'],zero['cell_A'],atol=1e-12,rtol=0)
            assert actual_case['labels']==zero['labels']
        for suffix in ['zero']+[f'h{h:.3f}_{s}' for h in STEPS for s in ['plus','minus']]:assert normalized['CPU_'+suffix]==normalized['GPU_'+suffix]
        rebuilt=reductions(values)
        for key in ['comparisons','columns','cross_device_bounds','displacement_refinement']:
            # Collector comparisons omit failed_components; compare all its fields.
            if key=='comparisons':
                assert len(end[key])==4
                for a,b in zip(rebuilt[key],end[key]):
                    for k,v in b.items():assert a[k]==v,(key,k)
            else:assert rebuilt[key]==end[key],key
        result.update(rebuilt,original_collector_reductions_match=True)
    verify(p);dump(OUT/'completed.json',result);files.append(OUT/'completed.json')
    files += [ROOT/n for n in p['dependencies_sha256']]+[BASE/(d+'_completed.json') for d in DEVICES]
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):n=str(f.relative_to(ROOT));z.write(f,n);manifest[n]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    dump(OUT/'archive_receipt.json',dict(sha256=sha(OUT/'evidence.zip'),files=len(manifest)))
    dump(OUT/'status.json',dict(at_utc=now(),phase='audit_complete',pid=os.getpid(),independently_decoded_outputs=len(values),failed_outputs=list(failures)))


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    with (OUT/'worker.log').open('xb') as f:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    r=dict(pid=child.pid,command=command,at_utc=now());state=actual(r);assert state['live'];r['start_ticks']=state['start_ticks']
    dump(OUT/'launch.json',r);print(json.dumps(r))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for key in ['register','launch','run']:g.add_argument('--'+key,action='store_true')
    a=parser.parse_args()
    try:
        if a.register:register()
        elif a.launch:launch()
        else:run()
    except Exception as e:
        if OUT.exists():dump(OUT/'failure.json',dict(at_utc=now(),error=repr(e)))
        raise
