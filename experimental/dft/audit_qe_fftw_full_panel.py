"""Independently replay the fixed eleven-SCF FFTW I/O panel after completion.

No new SCF or production dispatch. Preserve original limits and failed cases.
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
BASE=ROOT/'results/qe_io_fftw_estimate_20261118'
OUT=ROOT/'results/qe_fftw_full_audit_20261119'
PREFLIGHT=ROOT/'results/qe_fftw_full_audit_preflight_20261119.json'
SYSTEMS=['CsPbI3_black','SrMnO3','LaMnO3']
EXPECTED={(s,m) for s in SYSTEMS for m in ['low','low_repeat','minimal']+(['random_control'] if s!='CsPbI3_black' else [])}
EFS=['energy_total_eV','forces_eV_per_A','stress_tension_positive_GPa']
U=units.create_units('2006')
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def actual(receipt):
    p=Path('/proc')/str(receipt['pid'])
    try:
        cmd=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v]
        stat=(p/'stat').read_text().split(') ',1)[1].split()
    except FileNotFoundError:return dict(live=False,reason='missing_handle')
    return dict(live=stat[0]!='Z' and cmd==receipt['command'] and ('start_ticks' not in receipt or int(stat[19])==receipt['start_ticks']),state=stat[0],command=cmd,start_ticks=int(stat[19]))


def normalized_input(text):
    # Only serialization destination/mode and the registered branch initializer vary.
    return re.sub(r'(?m)^\s*(?:outdir|disk_io|startingwfc)\s*=.*$', '',text)


def prediction_difference(a,b):
    if set(a)!=set(b):raise ValueError('Prediction fields differ')
    result={}
    for key in a:
        x,y=np.asarray(a[key]),np.asarray(b[key])
        if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Invalid prediction shape or value')
        result[key]=float(np.max(abs(x-y)))
    return result


def reduce_panel(values):
    if set(values)!=EXPECTED:raise ValueError('All eleven registered outputs are required')
    for (system,_),value in values.items():
        nat=5 if system=='CsPbI3_black' else 10
        if np.asarray(value['forces_eV_per_A']).shape!=(nat,3) or np.asarray(value['stress_tension_positive_GPa']).shape!=(3,3):raise ValueError('Invalid full force/stress array')
        expected=set(EFS)|({'hubbard_3d_moment_muB','total_magnetization_muB'} if nat==10 else set())
        if set(value)!=expected:raise ValueError('Missing or extra physical field')
        prediction_difference(value,value)
    comparisons=[];branches=[]
    for system in SYSTEMS:
        for mode in ['low_repeat','minimal']:
            d=prediction_difference(values[(system,'low')],values[(system,mode)])
            comparisons.append(dict(system=system,left='low',right=mode,available=True,differences=d,passed=all(v<=1e-7 for v in d.values())))
        if system!='CsPbI3_black':
            d=prediction_difference(values[(system,'low')],values[(system,'random_control')]);per_atom=d['energy_total_eV']/10
            branches.append(dict(system=system,available=True,differences=d,energy_per_atom_eV=per_atom,passed=per_atom<=1e-6 and d['forces_eV_per_A']<=1e-5 and d['stress_tension_positive_GPa']<=1e-4))
    return dict(comparisons=comparisons,initializer_branch_checks=branches,passed=all(v['passed'] for v in comparisons+branches))


def decode(folder,system,mode):
    """Independent XML, geometry, printed E/F/S, signed-spin and planner decoder."""
    magnetic=system!='CsPbI3_black';nat=10 if magnetic else 5
    inp=(folder/'input.in').read_text();raw=(folder/'pw.out').read_text()
    assert int(re.search(r'(?m)^\s*nat\s*=\s*(\d+)',inp).group(1))==nat
    assert int(re.search(r'(?m)^\s*nspin\s*=\s*(\d+)',inp).group(1))==(2 if magnetic else 1)
    threshold=float(re.search(r'(?m)^\s*conv_thr\s*=\s*([0-9.Ee+\-]+)',inp).group(1));assert threshold==(1e-18 if magnetic else 1e-10)
    lines=inp.split('ATOMIC_POSITIONS angstrom\n')[1].splitlines()[:nat]
    labels=[s.split()[0] for s in lines];positions=np.array([[float(v) for v in s.split()[1:4]] for s in lines])
    cell=np.array([[float(v) for v in s.split()] for s in inp.split('CELL_PARAMETERS angstrom\n')[1].splitlines()[:3]])
    root=ET.parse(folder/'scratch/reference.save/data-file-schema.xml').getroot();assert root.attrib['Units']=='Hartree atomic units'
    out=root.find('output');conv=out.find('convergence_info/scf_conv')
    assert conv.find('convergence_achieved').text.strip()=='true'
    residual=2*float(conv.find('scf_error').text);assert np.isfinite(residual) and 0<=residual<=threshold
    structure=out.find('atomic_structure');nodes=structure.findall('atomic_positions/atom')
    assert int(structure.attrib['nat'])==nat and [n.attrib['name'] for n in nodes]==labels
    assert [int(n.attrib['index']) for n in nodes]==list(range(1,nat+1))
    pos=np.array([np.fromstring(n.text,sep=' ') for n in nodes])*.529177210903
    lattice=np.array([np.fromstring(n.text,sep=' ') for n in structure.findall('cell/*')])*.529177210903
    np.testing.assert_allclose(pos,positions,atol=1e-9,rtol=0);np.testing.assert_allclose(lattice,cell,atol=1e-9,rtol=0)
    pred=dict(energy_total_eV=float(out.find('total_energy/etot').text)*U.Hartree,
        forces_eV_per_A=(np.fromstring(out.find('forces').text,sep=' ').reshape(nat,3)*U.Hartree/U.Bohr).tolist(),
        stress_tension_positive_GPa=(-np.fromstring(out.find('stress').text,sep=' ').reshape(3,3)*U.Hartree/U.Bohr**3/U.GPa).tolist())
    prediction_difference(pred,pred)
    assert 'JOB DONE.' in raw and 'convergence NOT achieved' not in raw and 'GPU acceleration is ACTIVE.' not in raw
    initializer=re.findall(r'Starting wfcs are\s+(\d+)\s+([^\n]+)',raw);assert len(initializer)==1
    if magnetic:
        assert int(initializer[0][0])=={'SrMnO3':76,'LaMnO3':114}[system]
        assert int(initializer[0][0])>=int(re.findall(r'number of Kohn-Sham states\s*=\s*(\d+)',raw)[0])
        assert ('random' in initializer[0][1])==(mode=='random_control')
        assert re.search(r"(?m)^\s*startingwfc\s*=\s*'([^']+)'",inp).group(1)==('atomic+random' if mode=='random_control' else 'atomic')
    et=float(re.findall(r'^!\s+total energy\s*=\s*([-+\d.]+)\s+Ry',raw,re.M)[-1])*U.Ry
    lines=re.findall(r'^\s*atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)',raw[raw.rfind('Forces acting on atoms'):],re.M)[:nat]
    assert [int(r[0]) for r in lines]==list(range(1,nat+1))
    ft=np.array([[float(v) for v in r[1:]] for r in lines])*U.Ry/U.Bohr
    st=-np.array([[float(v) for v in line.split()[:3]] for line in raw[raw.rfind('total   stress'):].splitlines()[1:4]])*U.Ry/U.Bohr**3/U.GPa
    errors=dict(energy_total_eV=abs(et-pred[EFS[0]]),forces_eV_per_A=float(np.max(abs(ft-pred[EFS[1]]))),stress_tension_positive_GPa=float(np.max(abs(st-pred[EFS[2]]))))
    bounds=dict(energy_total_eV=.5e-8*U.Ry+2e-10,forces_eV_per_A=.5e-8*U.Ry/U.Bohr+1e-12,stress_tension_positive_GPa=.5e-8*U.Ry/U.Bohr**3/U.GPa+1e-10)
    assert all(errors[k]<=bounds[k] for k in errors)
    if magnetic:
        moments={}
        for line in raw[raw.rfind('HUBBARD OCCUPATIONS'):].splitlines():
            if 'Tr[ns(' in line:
                i=int(re.search(r'Tr\[ns\(\s*(\d+)\)',line).group(1))-1
                up,down,total=map(float,line.split('=')[1].split());assert abs(up+down-total)<=3e-5;moments[i]=up-down
        assert set(moments)=={1,6} and labels[1]=='Mn' and labels[6]=='Mn1'
        assert moments[1]*moments[6]<0 and min(abs(v) for v in moments.values())>.1
        pred['hubbard_3d_moment_muB']=[moments[i] for i in [1,6]]
        pred['total_magnetization_muB']=float(re.findall(r'^\s*total magnetization\s*=\s*([-+\d.Ee]+)',raw,re.M)[-1])
    plans=[json.loads(line) for line in (folder/'plans.jsonl').read_text().splitlines()]
    assert plans and all(v['original_flags']==0 and v['used_flags']==64 for v in plans)
    canonical=[{k:v for k,v in row.items() if k not in ['in_alignment_mod64','out_alignment_mod64']} for row in plans]
    if mode=='minimal':assert not list((folder/'scratch').rglob('wfc*'))
    prediction_difference(pred,pred)
    return dict(prediction=pred,scf_error_Ry=residual,iterations=int(conv.find('n_scf_steps').text),positions_A=pos.tolist(),cell_A=lattice.tolist(),labels=labels,
        XML_text_differences=errors,XML_text_rounding_bounds=bounds,initializer=initializer,outer_plans=len(plans),trace_sha256=sha(folder/'plans.jsonl'),
        normalized_plan_sequence_sha256=hashlib.sha256(json.dumps(canonical,sort_keys=True).encode()).hexdigest(),
        units='QE NIST2018 geometry, frozen ASE CODATA2006 E/F/S, Hubbard moments at printed precision')


def verify(p):
    for n,h in p['dependencies_sha256'].items():assert sha(ROOT/n)==h,n
    source=read(BASE/'protocol.json')
    for n,h in source['dependencies_sha256'].items():assert sha(ROOT/n)==h,n
    for n,h in source['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/n)==h,n
    assert sha(Path(source['executable']))==source['executable_sha256']
    for c in source['cases']:assert sha(ROOT/c['folder']/'input.in')==c['input_sha256']


def register():
    assert not OUT.exists()
    pre=read(PREFLIGHT);assert pre['exit_code']==0 and 'passed' in pre['stdout']
    for n,h in pre['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/n)==h
    for v in pre['existing_output_replay']:
        assert sha(ROOT/v['receipt'])==v['receipt_sha256']
        for n,h in v['artifacts_sha256'].items():assert sha(ROOT/v['folder']/n)==h
    source=read(BASE/'protocol.json')
    assert len(source['cases'])==11 and {(c['system'],c['mode']) for c in source['cases']}==EXPECTED
    assert source['absolute_IO_parity_limit']==1e-7
    assert source['initializer_branch_limits']==dict(energy_eV_per_atom=1e-6,forces_eV_per_A=1e-5,stress_GPa=1e-4)
    workers=read(BASE/'launch.json')['workers'];collector=read(BASE/'collector_launch.json')
    state=actual(collector);assert state['live'];collector['start_ticks']=state['start_ticks']
    for s,h in workers.items():
        state=actual(h)
        if state['live']:h['start_ticks']=state['start_ticks']
        else:assert (BASE/(s+'_completed.json')).exists()
    deps=[Path(__file__),ROOT/'experimental/dft/test_qe_fftw_full_audit.py',PREFLIGHT,BASE/'protocol.json',BASE/'launch.json',BASE/'collector_launch.json']
    p=dict(at_utc=now(),workers=workers,collector=collector,expected_outputs=11,original_IO_comparisons=6,original_initializer_branch_checks=2,
        dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in deps},resources=dict(CPU_workers=1,CPU_threads=1,GPUs=0),
        scope='Full read-only independent raw XML/text/geometry/spin/FFTW replay of all eleven fixed-runtime SCFs. Recompute six original I/O and two initializer-branch decisions without changing limits. Plan sequence identity is descriptive, not an added acceptance gate. Every absent, unconverged or inconsistent case remains a failure. One-thread CPU small fixtures only: no production dispatch, eight-thread transfer, large-cell phonon accuracy or physical-parameter convergence claim.')
    OUT.mkdir();dump(OUT/'protocol.json',p);verify(p);print(json.dumps(dict(registered=True,protocol_sha256=sha(OUT/'protocol.json'))))


def run():
    import fcntl
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=read(OUT/'protocol.json');verify(p)
        while True:
            states={s:actual(h) for s,h in p['workers'].items()};collector=actual(p['collector'])
            for s,state in states.items():
                if not state['live'] and not (BASE/(s+'_completed.json')).exists():raise RuntimeError(s+' worker ended without completion')
            if not collector['live']:
                if not (BASE/'completed.json').exists() or not (BASE/'archive_receipt.json').exists():raise RuntimeError('Collector ended without complete evidence')
                if any(v['live'] for v in states.values()):raise RuntimeError('Collector exited before workers')
                break
            dump(OUT/'status.json',dict(at_utc=now(),phase='waiting_for_eleven_SCF_panel',pid=os.getpid(),workers=states,collector=collector));time.sleep(30)
        source=read(BASE/'protocol.json');end=read(BASE/'completed.json');assert end['protocol_sha256']==sha(BASE/'protocol.json')
        assert sha(BASE/'evidence.zip')==read(BASE/'archive_receipt.json')['sha256']
        files=[ROOT/n for n in p['dependencies_sha256']]+[BASE/'completed.json',OUT/'protocol.json',OUT/'launch.json',BASE/'archive_receipt.json']
        values={};audits={};failures={};inputs={};receipts={}
        for c in source['cases']:
            s,mode=c['system'],c['mode'];key=s+'__'+mode;folder=ROOT/c['folder'];rp=BASE/(key+'_decoded.json')
            finish=read(BASE/(s+'_completed.json'));assert finish['protocol_sha256']==sha(BASE/'protocol.json')
            assert finish['case_receipts_sha256'][rp.name]==sha(rp)
            r=read(rp);assert r['case']==c
            for n,h in r['artifacts_sha256'].items():assert sha(folder/n)==h;files.append(folder/n)
            files += [rp,BASE/(s+'_completed.json')]
            if (folder/'plans.jsonl').exists():files.append(folder/'plans.jsonl')
            receipts[key]=dict(path=str(rp.relative_to(ROOT)),sha256=sha(rp))
            try:
                assert r['exit_code']==0 and r['passed_decode']
                v=decode(folder,s,mode)
                for k,x in v['prediction'].items():np.testing.assert_allclose(x,r['decoded']['prediction'].get(k,r['decoded']['magnetic_audit'].get(k)),atol=1e-12,rtol=0)
                assert v['trace_sha256']==r['decoded']['FFTW_audit']['trace_sha256'] and v['outer_plans']==r['decoded']['FFTW_audit']['outer_plans']
                inputs[(s,mode)]=normalized_input((folder/'input.in').read_text());audits[key]=v;values[(s,mode)]=v['prediction']
            except Exception as error:failures[key]=repr(error)
        result=dict(at_utc=now(),audit_completed=True,expected_outputs=11,independently_decoded_outputs=len(values),failures=failures,audits=audits,source_receipts=receipts,
            original_collector_passed=end['passed'],protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope'],all_outputs_independently_decoded=not failures)
        if not failures:
            for s in SYSTEMS:assert len({v for (sys,_),v in inputs.items() if sys==s})==1
            rebuilt=reduce_panel(values)
            assert rebuilt['comparisons']==end['comparisons'] and rebuilt['initializer_branch_checks']==end['initializer_branch_checks'] and rebuilt['passed']==end['passed']
            result.update(rebuilt,original_decisions_independently_reproduced=True,
                distinct_normalized_plan_sequences_by_system={s:len({v['normalized_plan_sequence_sha256'] for k,v in audits.items() if k.startswith(s+'__')}) for s in SYSTEMS})
        else:result.update(passed=False,original_decisions_independently_reproduced=False)
        verify(p);dump(OUT/'completed.json',result);files.append(OUT/'completed.json')
        with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
            manifest={}
            for f in dict.fromkeys(files):n=str(f.relative_to(ROOT));z.write(f,n);manifest[n]=sha(f)
            z.writestr('manifest.json',json.dumps(manifest,indent=2))
        dump(OUT/'archive_receipt.json',dict(sha256=sha(OUT/'evidence.zip'),files=len(manifest)+1))
        dump(OUT/'status.json',dict(at_utc=now(),phase='audit_complete',pid=os.getpid(),passed=result['passed'],independently_decoded_outputs=len(values)))


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'--run'];env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    with (OUT/'worker.log').open('xb') as stream:child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    h=dict(at_utc=now(),pid=child.pid,command=command);state=actual(h);assert state['live'];h['start_ticks']=state['start_ticks'];dump(OUT/'launch.json',h);print(json.dumps(h))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for key in ['register','launch','run']:g.add_argument('--'+key,action='store_true')
    a=parser.parse_args()
    try:
        if a.register:register()
        elif a.launch:launch()
        else:run()
    except Exception as error:
        if OUT.exists():dump(OUT/'failure.json',dict(at_utc=now(),error=repr(error)))
        raise
