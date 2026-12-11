"""Eight bounded SCFs measuring one finite-difference force-constant column.

Unmodified CPU/GPU binaries, unchanged strict output limits. This is a numerical
diagnostic on the existing nonstationary Sr10 fixture, not a phonon reference.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import diagnose_qe_tight18_20261118 as strict

ROOT,BUILD,io,core=strict.ROOT,strict.BUILD,strict.io,strict.core
OUT=ROOT/'results/qe_force_column_diagnostic_20261118'
read,dump,sha,now=strict.read,strict.dump,strict.sha,strict.now
ATOM,AXIS=2,0


def inputs(folder,step):
    atoms,profile,text,identity,level=io.inputs('SrMnO3','low',folder)
    assert len(atoms)==10 and atoms.numbers[ATOM]==8
    text=strict.make_input(text,'atomic','1e-18')
    rows=text.splitlines(keepends=True)
    begin=rows.index('ATOMIC_POSITIONS angstrom\n')+1
    original=rows[begin+ATOM]
    words=original.split();assert words[0]=='O' and len(words)==4
    changed=words.copy();changed[AXIS+1]=f'{float(words[AXIS+1])+step:.10f}'
    rows[begin+ATOM]=' '.join(changed)+'\n'
    result=''.join(rows)
    assert result.replace(rows[begin+ATOM],original,1)==text
    original_positions=np.array([[float(v) for v in row.split()[1:4]] for row in text.splitlines()[begin:begin+10]])
    new_positions=np.array([[float(v) for v in row.split()[1:4]] for row in result.splitlines()[begin:begin+10]])
    expected=np.zeros((10,3));expected[ATOM,AXIS]=step
    np.testing.assert_allclose(new_positions-original_positions,expected,atol=5e-15,rtol=0)
    atoms.positions[ATOM,AXIS]+=step
    np.testing.assert_allclose(new_positions,atoms.positions,atol=6e-11,rtol=0)
    return atoms,profile,result,identity,level


def verify(p):
    for name,h in p['dependencies_sha256'].items():assert sha(ROOT/name)==h
    for name,h in p['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==h
    for b in p['binaries'].values():assert sha(Path(b['path']))==b['sha256']
    for c in p['cases']:assert sha(ROOT/c['folder']/'input.in')==c['input_sha256']


def register():
    assert not OUT.exists()
    parent=read(strict.OUT/'protocol.json');strict.verify(parent)
    assert read(strict.OUT/'completed.json')['decoded_new_cases']==4
    unit=ROOT/'results/qe_unit_convention_audit_20261118/audit.json'
    assert read(unit)['all_available_physical_decisions_unchanged']
    deps=[strict.OUT/'protocol.json',strict.OUT/'completed.json',unit,BUILD/'completed.json',BUILD/'runtime_environment.json']
    refs={}
    for device in ['CPU','GPU']:
        base=strict.OUT/(device+'_atomic_1e-18');done=read(base/'completed.json');assert done['passed_decode']
        deps.append(base/'completed.json')
        for name,h in done['artifacts_sha256'].items():assert sha(base/name)==h;deps.append(base/name)
        refs[device]=str(base.relative_to(ROOT))
    specs=[]
    for device in ['CPU','GPU']:
        for h in [.01,.005]:
            for sign in [1,-1]:
                name=f'{device}_h{h:.3f}_'+('plus' if sign==1 else 'minus');folder=OUT/name
                atoms,profile,text,identity,level=inputs(folder,h*sign)
                specs.append(dict(name=name,device=device,distance_A=h,sign=sign,folder=str(folder.relative_to(ROOT)),
                                  text=text,structure=dict(numbers=atoms.numbers.tolist(),positions_A=atoms.positions.tolist(),cell_A=atoms.cell.array.tolist()),
                                  identity=identity,level=level))
    for h in [.01,.005]:
        for sign in [1,-1]:
            pair=[c for c in specs if c['distance_A']==h and c['sign']==sign];assert len(pair)==2
            assert re.sub(r"outdir\s*=\s*'[^']*'",'',pair[0]['text'])==re.sub(r"outdir\s*=\s*'[^']*'",'',pair[1]['text'])
    OUT.mkdir()
    for case in specs:
        folder=ROOT/case['folder'];folder.mkdir()
        for name in ['scratch','tmp','cache']:(folder/name).mkdir()
        (folder/'input.in').write_text(case.pop('text'));case['input_sha256']=sha(folder/'input.in')
    sources=list(parent['source_sha256'])+[Path(__file__).name]
    p=dict(at_utc=now(),cases=specs,references=refs,binaries=parent['binaries'],
           dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in dict.fromkeys(deps)},
           sources_sha256={n:sha(ROOT/'experimental/.original'/n) for n in dict.fromkeys(sources)},
           resources=dict(CPU_workers=1,GPU_workers=1,GPUs_per_worker=1,OMP_NUM_THREADS_per_SCF=1,
                          GPU_uuid='GPU-94dc8bde-aa0c-b79f-cdc2-28a1bfa6385b',minimum_free_GPU_MiB=20000),
           displaced_atom_zero_based=ATOM,cartesian_axis_zero_based=AXIS,
           initializer='atomic',conv_thr_Ry=1e-18,electron_maxstep=600,maximum_seconds_per_case=86400,
           unchanged_absolute_EFS_and_moment_limit=1e-7,
           finite_difference='Phi[:,j]=-(F(+h)-F(-h))/(2h); selected diagonal compared with (E(+h)-2E(0)+E(-h))/h^2. No baseline subtraction is needed for the central force difference.',
           comparison='Compare complete E/F/S and applicable signed moments between CPU/GPU at each of four coordinates using the original 1e-7 limits. Also report force-column and diagonal energy-curvature differences across devices and displacement sizes. No new curvature pass/fail limit.',
           error_propagation='For each h, max|Phi_CPU-Phi_GPU| <= (max|F_CPU(+)-F_GPU(+)|+max|F_CPU(-)-F_GPU(-)|)/(2h); this is an identity-derived cross-device difference bound, not an error bound relative to exact DFT.',
           units='Preserve the registered ASE CODATA2006 E/F/S convention on both devices. Independently check XML geometry using QE7.5 NIST2018 Bohr radius.',
           scope='Eight new independent-start SCFs on one nonstationary 10-atom Sr fixture with one Cartesian O displacement. Original default Davidson, binaries and eigenvalue floor unchanged. Not a full Hessian, phonon spectrum, accepted physical reference, or production-GPU approval. All prior stress-parity failures remain failures; no downstream dispatch.',
           failure_policy='Retain each failed or nonconverged case and continue other independent registered cases. Never retry or overwrite a partial output.')
    dump(OUT/'protocol.json',p);verify(p)
    print(json.dumps(dict(registered=True,cases=len(specs),protocol_sha256=sha(OUT/'protocol.json'))))


def run(device):
    p=read(OUT/'protocol.json');verify(p)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    if device=='GPU':
        env.update(read(BUILD/'runtime_environment.json'));env.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    receipts={}
    for case in [c for c in p['cases'] if c['device']==device]:
        verify(p);folder=ROOT/case['folder'];assert not (folder/'pw.out').exists()
        atoms,profile,text,identity,_=inputs(folder,case['distance_A']*case['sign'])
        assert text==(folder/'input.in').read_text() and identity==case['identity']
        if device=='GPU':
            while True:
                hw=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip()
                uuid,free=[v.strip() for v in hw.split(',')];assert uuid==p['resources']['GPU_uuid']
                if int(free)>=p['resources']['minimum_free_GPU_MiB']:break
                dump(OUT/(device+'_status.json'),dict(at_utc=now(),phase='waiting_for_memory',pid=os.getpid(),hardware=hw));time.sleep(30)
        env.update(TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'),CUDA_CACHE_PATH=str(folder/'cache/cuda'))
        cmd=[p['binaries'][device]['path'],'-in',str(folder/'input.in')]
        dump(OUT/(device+'_status.json'),dict(at_utc=now(),phase='SCF',pid=os.getpid(),case=case['name']))
        start=time.monotonic()
        with (folder/'pw.out').open('xb') as stream:
            child=subprocess.Popen(cmd,cwd=folder,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            dump(folder/'process.json',dict(pid=child.pid,worker_pid=os.getpid(),command=cmd,at_utc=now()))
            code=child.wait()
        result=dict(at_utc=now(),exit_code=code,elapsed_seconds=time.monotonic()-start,
                    artifacts_sha256={n:sha(folder/n) for n in ['input.in','pw.out','scratch/reference.save/data-file-schema.xml'] if (folder/n).exists()})
        try:
            assert code==0
            raw=(folder/'pw.out').read_text()
            if device=='GPU':assert re.search(r'GPU acceleration is ACTIVE\.\s+1 visible GPUs',raw)
            decoded=io.decode(folder,atoms,profile,identity)
            starts=re.findall(r'^\s*Starting wfcs are\s+(\d+)\s+(.+)$',raw,re.M)
            assert len(starts)==1 and 'random' not in starts[0][1]
            assert int(starts[0][0])>=int(re.findall(r'number of Kohn-Sham states\s*=\s*(\d+)',raw)[0])
            tree=ET.parse(folder/'scratch/reference.save/data-file-schema.xml').getroot();conv=tree.find('output/convergence_info/scf_conv')
            assert conv.find('convergence_achieved').text.strip()=='true'
            residual=2*float(conv.find('scf_error').text);assert residual<=p['conv_thr_Ry']
            pos=np.array([np.fromstring(a.text,sep=' ') for a in tree.findall('output/atomic_structure/atomic_positions/atom')])*.529177210903
            np.testing.assert_allclose(pos,atoms.positions,atol=1e-9,rtol=0)
            result.update(passed_decode=True,decoded=decoded,residual_Ry=residual,iterations=int(conv.find('n_scf_steps').text))
        except Exception as exc:result.update(passed_decode=False,error=repr(exc))
        dump(folder/'completed.json',result);receipts[case['name']]=sha(folder/'completed.json')
    verify(p);dump(OUT/(device+'_completed.json'),dict(at_utc=now(),cases=receipts,protocol_sha256=sha(OUT/'protocol.json')))
    dump(OUT/(device+'_status.json'),dict(at_utc=now(),phase='complete',pid=os.getpid()))


def collect():
    p=read(OUT/'protocol.json');verify(p);launch=read(OUT/'launch.json')
    while True:
        states={d:core.process_state(r) for d,r in launch['workers'].items()}
        if not any(s['live'] for s in states.values()):break
        for d,s in states.items():
            if not s['live'] and not (OUT/(d+'_completed.json')).exists():raise RuntimeError(d+' exited without completion')
        dump(OUT/'status.json',dict(at_utc=now(),phase='collecting',pid=os.getpid(),actual=states));time.sleep(30)
    values={};files=[Path(__file__),OUT/'protocol.json',OUT/'launch.json']
    for case in p['cases']:
        folder=ROOT/case['folder'];done=read(folder/'completed.json')
        assert sha(folder/'completed.json')==read(OUT/(case['device']+'_completed.json'))['cases'][case['name']]
        for name,h in done['artifacts_sha256'].items():assert sha(folder/name)==h;files.append(folder/name)
        if done['passed_decode']:values[case['name']]=done['decoded']
        files.extend([folder/'completed.json',folder/'process.json'])
    comparisons=[];columns={}
    for h in [.01,.005]:
        for sign in [1,-1]:
            cs=[c for c in p['cases'] if c['distance_A']==h and c['sign']==sign]
            a,b=[c['name'] for c in cs]
            result=core.compare(values[a],values[b],p['unchanged_absolute_EFS_and_moment_limit']) if a in values and b in values else dict(available=False)
            comparisons.append(dict(h_A=h,sign=sign,left=a,right=b,**result))
        for device in ['CPU','GPU']:
            plus=next(c['name'] for c in p['cases'] if c['device']==device and c['distance_A']==h and c['sign']==1)
            minus=next(c['name'] for c in p['cases'] if c['device']==device and c['distance_A']==h and c['sign']==-1)
            if plus not in values or minus not in values:continue
            a,b=values[plus]['prediction'],values[minus]['prediction']
            baseline=read(ROOT/p['references'][device]/'completed.json')['decoded']['prediction']['energy_total_eV']
            column=-(np.array(a['forces_eV_per_A'])-np.array(b['forces_eV_per_A']))/(2*h)
            energy=(a['energy_total_eV']-2*baseline+b['energy_total_eV'])/h**2
            columns[f'{device}_{h}']=dict(device=device,h_A=h,force_constant_column_eV_per_A2=column.tolist(),
                                         diagonal_force_curvature_eV_per_A2=float(column[ATOM,AXIS]),diagonal_energy_curvature_eV_per_A2=energy,
                                         energy_force_curvature_difference_eV_per_A2=float(energy-column[ATOM,AXIS]))
    bounds=[]
    for h in [.01,.005]:
        if all(f'{d}_{h}' in columns for d in ['CPU','GPU']):
            delta=float(np.max(abs(np.array(columns[f'CPU_{h}']['force_constant_column_eV_per_A2'])-np.array(columns[f'GPU_{h}']['force_constant_column_eV_per_A2']))))
            force_differences=[c['differences']['forces_eV_per_A'] for c in comparisons if c['h_A']==h]
            bound=sum(force_differences)/(2*h);assert delta<=bound+1e-10
            bounds.append(dict(h_A=h,cross_device_column_max_difference_eV_per_A2=delta,actual_force_difference_bound_eV_per_A2=bound))
    refinements=[]
    for device in ['CPU','GPU']:
        if all(f'{device}_{h}' in columns for h in [.01,.005]):
            refinements.append(dict(device=device,max_column_change_eV_per_A2=float(np.max(abs(np.array(columns[f'{device}_0.01']['force_constant_column_eV_per_A2'])-np.array(columns[f'{device}_0.005']['force_constant_column_eV_per_A2']))))))
    verify(p)
    result=dict(at_utc=now(),cases=8,decoded_cases=len(values),comparisons=comparisons,columns=columns,
                cross_device_bounds=bounds,displacement_refinement=refinements,protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope'])
    dump(OUT/'completed.json',result);files.append(OUT/'completed.json')
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):n=str(f.relative_to(ROOT));z.write(f,n);manifest[n]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    dump(OUT/'status.json',dict(at_utc=now(),phase='complete',pid=os.getpid(),decoded_cases=len(values),archive_sha256=sha(OUT/'evidence.zip')))


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    workers={}
    for device in ['CPU','GPU']:
        cmd=[sys.executable,str(Path(__file__).resolve()),'--run',device]
        with (OUT/(device+'_worker.log')).open('xb') as stream:
            child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        workers[device]=dict(pid=child.pid,command=cmd,at_utc=now())
    dump(OUT/'launch.json',dict(workers=workers,at_utc=now()))
    cmd=[sys.executable,str(Path(__file__).resolve()),'--collect']
    with (OUT/'collector.log').open('xb') as stream:
        child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=child.pid,command=cmd,at_utc=now());dump(OUT/'collector_launch.json',receipt)
    print(json.dumps(dict(workers=workers,collector=receipt)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true');group.add_argument('--launch',action='store_true')
    group.add_argument('--run',choices=['CPU','GPU']);group.add_argument('--collect',action='store_true')
    args=parser.parse_args()
    try:
        if args.register:register()
        elif args.launch:launch()
        elif args.run:run(args.run)
        else:collect()
    except Exception as exc:
        if OUT.exists():dump(OUT/('failure_'+(args.run or 'control')+'.json'),dict(at_utc=now(),error=repr(exc)))
        raise
