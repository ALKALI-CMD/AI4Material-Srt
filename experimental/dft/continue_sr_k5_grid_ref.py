"""Full Sr grid/reference continuation after explicit twelve-case k5 acceptance.

Uses isolated process-local adapters for the frozen legacy workers. Historical
failures, sources, inputs and foreign live workers are never rewritten.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
from contextlib import contextmanager
import argparse
import copy
import datetime
import hashlib
import io
import json
import os
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SYSTEM='SrMnO3'
OLD_PARENT=ROOT/'results/qe_distortion_convergence_continuation_20261117'
OLD_GRID=ROOT/'results/qe_distortion_grid_20261117'
OLD_REFERENCE=ROOT/'results/qe_relaxed_references_20261117'
DEPENDENCY=ROOT/'results/qe_Sr_kmesh_extension_20261119'
GRID=ROOT/'results/qe_Sr_distortion_grid_k5_20261119'
REFERENCE=ROOT/'results/qe_Sr_relaxed_references_k5_20261119'
PREFLIGHT=ROOT/'results/qe_Sr_k5_downstream_preflight_20261119'
EXTENSION_SHA='2c1dc322223d8fd1767857e2c3519cdf6f81f7601c902b26e0daa04d29f16b4b'
SOURCES=['continue_sr_k5_grid_reference_20261119.py','test_sr_k5_grid_reference_20261119.py',
    'extend_sr_kmesh_20261119.py','test_sr_kmesh_extension_20261119.py',
    'audit_sr_final_kmesh_pair_20261119.py','verify_sr_extension_registration_20261119.py']
BASE=dict(name='cut2_k5',ecutwfc_Ry=95,ecutrho_Ry=1140,kmesh=[5,5,5])
FINAL_PAIRS=['cut1_k2__cut2_k2','cut2_k4__cut2_k5']
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def modules():
    import qe_distortion_grid as grid
    import qe_relaxed_references as reference
    import extend_sr_kmesh_20261119 as extension
    return grid,reference,extension


def bind():
    grid,reference,extension=modules()
    grid.DEPENDENCY,grid.OUT=DEPENDENCY,GRID
    reference.GRID,reference.OUT=GRID,REFERENCE
    return grid,reference,extension


def levels():
    return dict(base=copy.deepcopy(BASE),
        higher_cutoff=dict(name='cut_plus20pct_k5',ecutwfc_Ry=114.,ecutrho_Ry=1368.,kmesh=[5,5,5]),
        denser_kmesh=dict(name='cut2_k6',ecutwfc_Ry=95,ecutrho_Ry=1140,kmesh=[6,6,6]))


def templates():
    grid,reference,_=modules()
    grid.DEPENDENCY,grid.OUT=OLD_PARENT,OLD_GRID
    reference.GRID,reference.OUT=OLD_GRID,OLD_REFERENCE
    gp,rp=read(OLD_GRID/'protocol.json'),read(OLD_REFERENCE/'protocol.json')
    try:
        if set(gp['profiles'])!={'SrMnO3','LaMnO3','CsPbI3_black'} or set(rp['profiles'])!=set(gp['profiles']):
            raise ValueError('The original three-material templates must remain complete')
        grid.verify_registered(gp);reference.verify(rp)
    finally:
        bind()
    return gp,rp


def check_completion(record,checks,required):
    names=['cut0_k2','cut1_k2','cut2_k2','cut2_k3','cut2_k4','cut2_k5']
    if required!=FINAL_PAIRS or set(checks)!={a+'__'+b for a,b in zip(names[:-1],names[1:])}:
        raise ValueError('All five comparisons and both original final acceptance conditions are required')
    if (record.get('SCFs')!=12 or record.get('new_SCFs')!=2
            or record.get('protocol_sha256')!=EXTENSION_SHA
            or record.get('required_final_pairs')!=required
            or record.get('checks')!=checks):
        raise ValueError('Full twelve-case extension completion differs from replay')
    if (not all(checks[k]['passed'] for k in required)
            or not record.get('numerically_converged') or record.get('selected_level')!='cut2_k5'):
        raise ValueError('The k5 extension has not passed its original acceptance thresholds')
    if checks['cut2_k3__cut2_k4']['passed'] or record.get('original_numerically_converged') is not False:
        raise ValueError('The known historical k3/k4 failure must remain recorded')


def parent_gate():
    _,_,extension=bind()
    if sha(DEPENDENCY/'protocol.json')!=EXTENSION_SHA:
        raise ValueError('Explicit Sr extension protocol changed')
    protocol=read(DEPENDENCY/'protocol.json');extension.verify(protocol)
    if extension.actual(read(DEPENDENCY/'launch.json')) or extension.actual(protocol['parent_worker']):
        raise ValueError('Actual Sr convergence or extension producer is still live')
    old,evidence,parent=extension.original_results(protocol)
    new=extension.new_results(protocol);checks=extension.compare({**old,**new})
    completion=read(DEPENDENCY/'completed.json')
    check_completion(completion,checks,extension.REQUIRED)
    if (completion['original_summary_sha256']!=sha(OLD_PARENT/SYSTEM/'completed.json')
            or completion['original_case_evidence']!=evidence
            or completion['original_numerically_converged']!=parent['numerically_converged']):
        raise ValueError('Historical full-panel evidence changed')
    receipts={key:value['receipt_sha256'] for key,value in evidence.items()}
    for key in new:
        digest=sha(DEPENDENCY/SYSTEM/key/'completed.json')
        if completion['new_receipts_sha256'][key]!=digest:raise ValueError('New extension receipt changed')
        receipts[key]=digest
    if len(receipts)!=12:raise ValueError('Every original and new receipt is required')
    for folder,pid,ticks in [(OLD_GRID,4080280,3585749095),(OLD_REFERENCE,4084915,3586328023)]:
        launch=read(folder/'launch.json');handle=launch.get('workers',launch)[SYSTEM]
        if handle['pid']!=pid:raise ValueError('Original downstream worker identity changed')
        if extension.actual(dict(handle,start_ticks=ticks)):
            raise ValueError('An original Sr downstream worker is still live')
    return dict(checked_at_utc=now(),passed=True,dependency_summary_sha256=sha(DEPENDENCY/'completed.json'),
        dependency_receipts_sha256=receipts,checks=checks,required_final_pairs=extension.REQUIRED,
        original_failure_retained=True,reference_level=BASE,
        scope='All twelve raw SCFs, both sentinels and original thresholds; failed historical comparisons retained.')


def extension_dependency(system,protocol):
    if system!=SYSTEM or protocol['dependency_protocol_sha256']!=EXTENSION_SHA:
        raise ValueError('The explicit Sr adapter cannot handle another dependency')
    return parent_gate()


def receipt_bridge(original_load):
    def load(path):
        value=original_load(path);path=Path(path)
        if path==DEPENDENCY/'launch.json':
            if not all(k in value for k in ['pid','start_ticks','command']):raise ValueError('Missing actual extension identity')
            return {SYSTEM:value}
        for sentinel in ['cubic','coupled6']:
            base=DEPENDENCY/SYSTEM/('cut2_k5__'+sentinel)
            if path==base/'completed.json':
                if (not value.get('passed') or value.get('protocol_sha256')!=EXTENSION_SHA
                        or 'pw.out' not in value.get('artifacts_sha256',{})):
                    raise ValueError('A complete new sentinel receipt is required')
                return dict(value,output_path=str((base/'pw.out').relative_to(ROOT)),
                            output_sha256=value['artifacts_sha256']['pw.out'])
        return value
    return load


@contextmanager
def runtime_bindings():
    grid,reference,extension=modules()
    paths=grid.DEPENDENCY,grid.OUT,reference.GRID,reference.OUT
    load,live,audit=grid.core.load,grid.live_receipt,grid.audit_dependency
    try:
        bind()
        grid.core.load=receipt_bridge(load)
        grid.live_receipt=extension.actual
        grid.audit_dependency=extension_dependency
        yield grid,reference
    finally:
        grid.core.load,grid.live_receipt,grid.audit_dependency=load,live,audit
        grid.DEPENDENCY,grid.OUT,reference.GRID,reference.OUT=paths


def continuation_record():
    return dict(material=SYSTEM,convergence_route=str(DEPENDENCY.relative_to(ROOT)),
        extension_protocol_sha256=EXTENSION_SHA,original_grid=str(OLD_GRID.relative_to(ROOT)),
        original_reference=str(OLD_REFERENCE.relative_to(ROOT)),original_failure_retained=True,
        original_cases=10,new_convergence_cases=2,new_grid_SCFs=15,reference_calculations=6,
        physical_change='k4 to independently accepted k5; relaxed-reference denser probe moves from k5 to k6. Other physical choices and thresholds unchanged.')


def assert_contract(gp,rp,oldg,oldr):
    if set(gp['profiles'])!={SYSTEM} or set(gp['jobs'])!={SYSTEM} or set(rp['profiles'])!={SYSTEM}:
        raise ValueError('This extension covers exactly the Sr route')
    jobs=gp['jobs'][SYSTEM]
    if len(jobs)!=17 or len({j['key'] for j in jobs})!=17 or sum(len(j['aliases']) for j in jobs)!=20:
        raise ValueError('All seventeen geometries and twenty mode points are mandatory')
    for new,old in zip(jobs,oldg['jobs'][SYSTEM],strict=True):
        if new['level']!=BASE:raise ValueError('Every new grid input must use k5')
        a,b=copy.deepcopy(new),copy.deepcopy(old)
        a['level']=b['level']
        for item in [a,b]:item.pop('input_sha256');item['input_data']['control'].pop('outdir')
        if 'reuse_convergence_key' in a:
            if a['reuse_convergence_key'] not in ['cut2_k5__cubic','cut2_k5__coupled6']:
                raise ValueError('Only the two accepted k5 sentinels can be reused')
            a['reuse_convergence_key']=a['reuse_convergence_key'].replace('cut2_k5','cut2_k4')
        if a!=b:raise ValueError('Grid geometry, identity, aliases or other physical input changed')
    if (gp['profiles'][SYSTEM]!=oldg['profiles'][SYSTEM]
            or rp['profiles'][SYSTEM]!=oldr['profiles'][SYSTEM]
            or rp['levels']!={SYSTEM:levels()}):
        raise ValueError('Reference profile or stricter cutoff/k6 probes changed')
    allowedg={'registered_at_utc','profiles','jobs','dependency_protocol_sha256','scripts_sha256',
              'source_sha256','continuation','start_gate','reference_setting','scope'}
    allowedr={'registered_at_utc','profiles','levels','grid_protocol_sha256','scripts_sha256',
              'continuation','verification','scope'}
    if {k:v for k,v in gp.items() if k not in allowedg}!={k:v for k,v in oldg.items() if k not in allowedg}:
        raise ValueError('Original grid scientific contract changed')
    if {k:v for k,v in rp.items() if k not in allowedr}!={k:v for k,v in oldr.items() if k not in allowedr}:
        raise ValueError('Original reference starts, thresholds or optimization changed')
    if gp['dependency_protocol_sha256']!=EXTENSION_SHA:
        raise ValueError('Explicit registered extension dependency is required')
    for target,original in [(gp,oldg),(rp,oldr)]:
        expected=dict(original['scripts_sha256'])
        expected.update({name:sha(ROOT/'experimental/.original'/name) for name in SOURCES})
        if target['scripts_sha256']!=expected or target.get('continuation')!=continuation_record():
            raise ValueError('Complete source pins and explicit continuation provenance are required')
    expected=dict(oldg['source_sha256'])
    expected.update({str(path.relative_to(ROOT)):sha(path) for path in
        [OLD_GRID/'protocol.json',OLD_REFERENCE/'protocol.json',DEPENDENCY/'protocol.json']})
    if gp['source_sha256']!=expected:raise ValueError('Original inputs and all three source protocols must remain pinned')


def prepare_protocols(oldg,oldr):
    from ase.io import read as ase_read
    from verify_sr_extension_registration_20261119 import labelled_moments
    grid,reference,extension=bind()
    protocol=read(DEPENDENCY/'protocol.json')
    if sha(DEPENDENCY/'protocol.json')!=EXTENSION_SHA:raise ValueError('Extension protocol changed')
    extension.verify(protocol)
    gp,rp=copy.deepcopy(oldg),copy.deepcopy(oldr)
    gp.update(profiles={SYSTEM:oldg['profiles'][SYSTEM]},jobs={SYSTEM:copy.deepcopy(oldg['jobs'][SYSTEM])},
        registered_at_utc=now(),dependency_protocol_sha256=EXTENSION_SHA,
        start_gate='All twelve Sr SCFs replayed after actual original/extension producers exit. Final cutoff and k4/k5 E/F/S plus relative-energy checks must pass. Historical k3/k4 failure remains.',
        reference_setting='Explicitly extended cut2_k5; reuse only its cubic and coupled6 results after full replay.',
        scope='Sr route only, retaining all four original modes, twenty signed points and seventeen unique geometries. La/Cs continue on their own registered routes.')
    rp.update(profiles={SYSTEM:oldr['profiles'][SYSTEM]},levels={SYSTEM:levels()},
        registered_at_utc=now(),grid_protocol_sha256=None,
        verification='Both original relaxation starts, fresh SCFs and selected-reference probes retained. Base k5, +20 percent cutoffs at k5, and denser k6; original E/F/S, magnetic and stationarity thresholds.',
        scope='Sr independent zero-pressure local stationary reference on the original G-AFM surface. Two starts are not a global-minimum or magnetic-ground-state search. La/Cs routes remain unchanged.')
    continuation=continuation_record()
    gp['continuation']=rp['continuation']=continuation
    for target in [gp,rp]:target['scripts_sha256'].update({n:sha(ROOT/'experimental/.original'/n) for n in SOURCES})
    for path in [OLD_GRID/'protocol.json',OLD_REFERENCE/'protocol.json',DEPENDENCY/'protocol.json']:
        gp['source_sha256'][str(path.relative_to(ROOT))]=sha(path)
    pending=[];records=[]
    for job in gp['jobs'][SYSTEM]:
        source,target=OLD_GRID/SYSTEM/job['key'],GRID/SYSTEM/job['key']
        if sha(source/'input.in')!=job['input_sha256']:raise ValueError('Original grid input changed')
        text=extension.adapted_input((source/'input.in').read_text(),source,target)
        atoms=ase_read(io.StringIO(text),format='espresso-in')
        np.testing.assert_array_equal(atoms.numbers,job['structure']['numbers'])
        np.testing.assert_allclose(atoms.positions,job['structure']['positions_A'],rtol=0,atol=1e-9)
        np.testing.assert_allclose(atoms.cell.array,job['structure']['cell_A'],rtol=0,atol=1e-9)
        np.testing.assert_array_equal(labelled_moments(text)[0],job['initial_magnetic_moments_muB'])
        job['level']=copy.deepcopy(BASE);job['input_data']['control']['outdir']=str(target/'scratch')
        job['input_sha256']=hashlib.sha256(text.encode()).hexdigest()
        if 'reuse_convergence_key' in job:
            job['reuse_convergence_key']=job['reuse_convergence_key'].replace('cut2_k4','cut2_k5')
            source_input=(DEPENDENCY/SYSTEM/job['reuse_convergence_key']/'input.in').read_text()
            if grid.physical_lines(source_input)!=grid.physical_lines(text):raise ValueError('Reusable sentinel settings differ')
        pending.append((target,text));records.append(dict(key=job['key'],input_sha256=job['input_sha256'],
            nat=len(atoms),geometry_roundtrip=True,raw_magnetic_labels_match=True))
    metadata=read(grid.core.PSEUDO/f"SSSP_1.3.0_{gp['profiles'][SYSTEM]['functional']}_efficiency.json")
    candidates=[(job['key'],reference.ref.from_record(dict(job['structure'],
        initial_magnetic_moments_muB=job['initial_magnetic_moments_muB']))) for job in gp['jobs'][SYSTEM]]
    zero=[job for job in gp['jobs'][SYSTEM] if len(job['aliases'])==4 and all(a['amplitude']==0 for a in job['aliases'])]
    if len(zero)!=1:raise ValueError('Unique original cubic zero required')
    rattled=reference.ref.from_record(dict(zero[0]['structure'],initial_magnetic_moments_muB=zero[0]['initial_magnetic_moments_muB']))
    displacement=np.random.default_rng(rp['rattle_seed']).normal(0.,rp['rattle_sigma_A'],size=(len(rattled),3))
    rattled.positions+=displacement-displacement.mean(axis=0)
    candidates.append(('registered_cubic_rattle',rattled));rounds=[];reference_inputs=[]
    for key,atoms in candidates:
        for stage,level_name in [('vc-relax','base'),('scf','base'),('scf','higher_cutoff'),('scf','denser_kmesh')]:
            folder=REFERENCE/SYSTEM/'preflight'/key/(stage+'__'+level_name)
            text,identity,data=reference.ref.make_input(atoms,rp['profiles'][SYSTEM],rp['levels'][SYSTEM][level_name],folder,metadata,grid.core.PSEUDO,stage)
            np.testing.assert_array_equal(labelled_moments(text)[0],identity['initial_magnetic_moments_muB'])
            digest=hashlib.sha256(text.encode()).hexdigest()
            rounds.append(dict(key=key,stage=stage,level=level_name,kmesh=rp['levels'][SYSTEM][level_name]['kmesh'],
                input_sha256=digest,identity=identity,raw_magnetic_labels_match=True,passed=True))
            reference_inputs.append((key+'__'+stage+'__'+level_name+'.in',text))
    assert_contract(gp,rp,oldg,oldr)
    return gp,rp,pending,dict(grid_inputs=records,reference_roundtrips=rounds),reference_inputs


def verify_registered():
    oldg,oldr=templates();grid,reference,_=bind()
    gp,rp=read(GRID/'protocol.json'),read(REFERENCE/'protocol.json')
    assert_contract(gp,rp,oldg,oldr)
    grid.verify_registered(gp);reference.verify(rp)
    return gp,rp


def preflight():
    if PREFLIGHT.exists():raise FileExistsError('Input preflight already exists')
    oldg,oldr=templates();gp,rp,pending,records,reference_inputs=prepare_protocols(oldg,oldr)
    tests=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'experimental/.original'),
        '-p','test_sr_k5_grid_reference_20261119.py','-v'],cwd=ROOT,capture_output=True,text=True)
    if tests.returncode:raise RuntimeError(tests.stdout+tests.stderr)
    try:parent_gate();gate=dict(accepted=True)
    except (ValueError,FileNotFoundError) as exc:gate=dict(accepted=False,reason=str(exc))
    if GRID.exists() or REFERENCE.exists():raise ValueError('Preparation created a formal output directory')
    PREFLIGHT.mkdir();(PREFLIGHT/'grid_inputs').mkdir();(PREFLIGHT/'reference_inputs').mkdir()
    for folder,text in pending:(PREFLIGHT/'grid_inputs'/(folder.name+'.in')).write_text(text)
    for name,text in reference_inputs:(PREFLIGHT/'reference_inputs'/name).write_text(text)
    dump(PREFLIGHT/'input_audit.json',records)
    dump(PREFLIGHT/'prepared_protocols.json',dict(grid=gp,reference=rp))
    (PREFLIGHT/'test_log.txt').write_text(tests.stdout+tests.stderr)
    result=dict(at_utc=now(),passed=True,SCFs_launched=0,grid_inputs=17,reference_inputs=72,
        test_exit_code=tests.returncode,test_log_sha256=sha(PREFLIGHT/'test_log.txt'),
        input_audit_sha256=sha(PREFLIGHT/'input_audit.json'),prepared_protocols_sha256=sha(PREFLIGHT/'prepared_protocols.json'),
        sources_sha256={n:sha(ROOT/'experimental/.original'/n) for n in SOURCES},current_physical_gate=gate,
        scope='Input and process-gate preparation only. Seventy-two reference input checks do not represent seventy-two SCFs; the actual reference plan retains six calculations.')
    dump(PREFLIGHT/'completed.json',result)
    return result


def register():
    if GRID.exists() or REFERENCE.exists():raise FileExistsError('Sr downstream route already registered')
    proof=parent_gate()
    oldg,oldr=templates();gp,rp,pending,records,_=prepare_protocols(oldg,oldr)
    pre=read(PREFLIGHT/'completed.json')
    if not pre['passed'] or pre['test_exit_code']!=0 or pre['SCFs_launched']!=0 or pre['grid_inputs']!=17 or pre['reference_inputs']!=72:
        raise ValueError('Complete unchanged preparation required')
    for name,digest in pre['sources_sha256'].items():
        if sha(ROOT/'experimental/.original'/name)!=digest:raise ValueError('Prepared source changed')
    for name,field in [('test_log.txt','test_log_sha256'),('input_audit.json','input_audit_sha256'),('prepared_protocols.json','prepared_protocols_sha256')]:
        if sha(PREFLIGHT/name)!=pre[field]:raise ValueError('Preflight evidence changed')
    if records!=read(PREFLIGHT/'input_audit.json'):raise ValueError('Prepared input coverage or values changed')
    GRID.mkdir()
    for folder,text in pending:
        folder.mkdir(parents=True);(folder/'scratch').mkdir();(folder/'input.in').write_text(text)
    dump(GRID/'protocol.json',gp);dump(GRID/'registration_convergence_gate.json',proof)
    rp['grid_protocol_sha256']=sha(GRID/'protocol.json')
    REFERENCE.mkdir();(REFERENCE/SYSTEM).mkdir()
    dump(REFERENCE/'protocol.json',rp);dump(REFERENCE/'input_roundtrip_audit.json',records)
    verify_registered()
    return dict(registered=True,grid_geometries=17,mode_points=20,new_grid_SCFs=15,reference_calculations=6,phonons_launched=0)


def worker(stage):
    parent_gate();verify_registered()
    with runtime_bindings() as (grid,reference):
        if stage=='grid':grid.worker(SYSTEM)
        elif stage=='reference':reference.worker(SYSTEM)
        else:raise ValueError('Unknown downstream stage')


def launch():
    parent_gate();verify_registered()
    for folder in [GRID,REFERENCE]:
        if (folder/'launch.json').exists() or (folder/'worker.log').exists():raise FileExistsError('Already launched; inspect actual handles')
    handles={}
    for stage,folder in [('grid',GRID),('reference',REFERENCE)]:
        for name in ['tmp','cache']:(folder/name).mkdir(exist_ok=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='8',MKL_NUM_THREADS='1',
                 OPENBLAS_NUM_THREADS='1',TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'))
        command=[sys.executable,str(Path(__file__).resolve()),'--worker',stage]
        with (folder/'worker.log').open('xb') as log:
            p=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        extension=modules()[2];handle=extension.live_identity(p.pid,command)
        dump(folder/'launch.json',dict(workers={SYSTEM:handle},protocol_sha256=sha(folder/'protocol.json'),at_utc=now()))
        handles[stage]=handle
    return handles


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    for flag in ['preflight','register','launch']:group.add_argument('--'+flag,action='store_true')
    group.add_argument('--worker',choices=['grid','reference']);args=parser.parse_args()
    if args.preflight:result=preflight()
    elif args.register:result=register()
    elif args.launch:result=launch()
    else:result=worker(args.worker)
    print(json.dumps(result,allow_nan=False),flush=True)
