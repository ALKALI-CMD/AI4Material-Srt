"""Full matched-phonon executor with Sr k5 and actual-input memory screens.

Register only after all three actual relaxed references are independently
replayed. Explicit reference routes permit a documented continuation without
changing any historical source, output, threshold, or live worker.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import copy
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import qe_phonon_memory_screen_20261119 as memory_screen
from weakref import WeakKeyDictionary

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/qe_matched_phonons_fftw_20261119'
PANEL=ROOT/'results/qe_io_fftw_estimate_20261118'
AUDIT=ROOT/'results/qe_fftw_full_audit_20261119'
INPUT_PREFLIGHT=ROOT/'results/qe_phonon_fftw_input_preflight_20261119'
SYSTEMS=('SrMnO3','LaMnO3','CsPbI3_black')
ARTIFACTS={'input.in','input_manifest.json','pw.out','scratch/reference.save/data-file-schema.xml','plans.jsonl'}
RUNTIME=dict(MPI_ranks=1,OMP_threads=1,GPUs=0,maximum_concurrent_SCFs=1,FFTW='ESTIMATE',
             magnetic_conv_thr_Ry=1e-18,magnetic_maxsteps=600,magnetic_startingwfc='atomic',nonspin_conv_thr_Ry=1e-10,mixing_beta=.2)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
SR_ROUTE=dict(reference='results/qe_Sr_relaxed_references_k5_20261119',
              grid='results/qe_Sr_distortion_grid_k5_20261119',
              convergence='results/qe_Sr_kmesh_extension_20261119')
_NATIVE_AUDITS=WeakKeyDictionary()


def dump(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def inside(path,root=None):
    root=ROOT if root is None else Path(root).resolve()
    path=Path(path)
    if not path.is_absolute():path=root/path
    path=path.resolve()
    if path==root or not path.is_relative_to(root):raise ValueError('Reference and runtime paths must remain below project root')
    return path


def exact_routes(routes):
    if set(routes)!=set(SYSTEMS):raise ValueError('All three material reference routes are required')
    expected={'reference','grid','convergence'}
    for system,route in routes.items():
        if set(route)!=expected:raise ValueError('Each route must name reference, grid and convergence directories')
        if len({str(inside(v)) for v in route.values()})!=3:raise ValueError('Reference stages need distinct paths')
    normalized={s:{k:inside(v).relative_to(ROOT).as_posix() for k,v in routes[s].items()} for s in SYSTEMS}
    if normalized['SrMnO3']!=SR_ROUTE:
        raise ValueError('This executor requires the explicitly extended Sr k5 route')
    return normalized


def actual(receipt):
    proc=Path('/proc')/str(receipt['pid'])
    try:
        fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
        command=(proc/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    except FileNotFoundError:return False
    return fields[0]!='Z' and command==receipt['command'] and (
        'start_ticks' not in receipt or int(fields[19])==receipt['start_ticks'])


def source_modules():
    import qe_matched_phonons as old
    import qe_distortion_grid as grid
    import qe_relaxed_references as relaxed
    import qe_phonon_fftw_runtime_20261119 as runtime
    return old,grid,relaxed,runtime


def bind_route(route):
    old,grid,relaxed,runtime=source_modules()
    # A module is shared within one process: reset its callback before binding
    # each material, including when the previous Sr reference audit raised.
    if grid not in _NATIVE_AUDITS:_NATIVE_AUDITS[grid]=grid.audit_dependency
    grid.audit_dependency=_NATIVE_AUDITS[grid]
    old.DEPENDENCY=inside(route['reference'])
    relaxed.GRID=inside(route['grid']);relaxed.OUT=inside(route['reference'])
    grid.DEPENDENCY=inside(route['convergence']);grid.OUT=inside(route['grid'])
    is_sr_extension=grid.DEPENDENCY==inside(SR_ROUTE['convergence'])
    if is_sr_extension:
        normalized={k:inside(v).relative_to(ROOT).as_posix() for k,v in route.items()}
        if normalized!=SR_ROUTE:raise ValueError('Mixed original and extended Sr stages are not allowed')
        import continue_sr_k5_grid_reference_20261119 as sr
        if (sr.DEPENDENCY,sr.GRID,sr.REFERENCE)!=(grid.DEPENDENCY,grid.OUT,relaxed.OUT):
            raise ValueError('Sr gate module paths do not match the requested route')
        grid.audit_dependency=sr.extension_dependency
    return old,grid,relaxed,runtime


def verify_numeric_gate():
    _,_,_,runtime=source_modules()
    import audit_qe_fftw_full_panel_20261119 as audit
    protocol=read(AUDIT/'protocol.json');audit.verify(protocol)
    for handle in list(protocol['workers'].values())+[protocol['collector'],read(AUDIT/'launch.json')]:
        if actual(handle):raise ValueError('Numerical gate producer/auditor is still live')
    panel=read(PANEL/'completed.json');independent=read(AUDIT/'completed.json')
    if panel['protocol_sha256']!=sha(PANEL/'protocol.json') or independent['protocol_sha256']!=sha(AUDIT/'protocol.json'):
        raise ValueError('Numerical gate belongs to a different protocol')
    runtime.require_complete_io_gate(panel,independent)
    # Audit receipts and raw output hashes remain mandatory after collection.
    for case in read(PANEL/'protocol.json')['cases']:
        key=case['system']+'__'+case['mode'];receipt_path=PANEL/(key+'_decoded.json')
        expected=independent['source_receipts'][key]
        if sha(receipt_path)!=expected['sha256']:raise ValueError('Numerical source receipt changed')
        receipt=read(receipt_path);folder=inside(case['folder'])
        for name,digest in receipt['artifacts_sha256'].items():
            if sha(folder/name)!=digest:raise ValueError('Numerical raw output changed')
        if sha(folder/'plans.jsonl')!=independent['audits'][key]['trace_sha256']:
            raise ValueError('Numerical planning trace changed')
    return {str(p.relative_to(ROOT)):sha(p) for p in
            [PANEL/'protocol.json',PANEL/'completed.json',AUDIT/'protocol.json',AUDIT/'completed.json']}


def verify_reference(system,route):
    normalized={k:inside(v).relative_to(ROOT).as_posix() for k,v in route.items()}
    if (system=='SrMnO3')!=(normalized==SR_ROUTE):
        raise ValueError('The Sr k5 reference route cannot be assigned to another material')
    old,grid,relaxed,_=bind_route(route)
    base=inside(route['reference']);parent=read(base/'protocol.json')
    launch=read(base/'launch.json')
    handles=launch.get('workers',launch)
    handle=handles.get(system,launch if 'pid' in launch else None)
    if handle is None:raise ValueError('Missing recorded reference worker')
    if actual(handle):raise ValueError('Actual reference worker is still running: '+system)
    relaxed.verify(parent)
    _,grid_proof=relaxed.audit_grid(system)
    reference,proof=old.audit_reference(system,dict(reference_protocol_sha256=sha(base/'protocol.json')))
    if len(reference['structure']['numbers'])!=40:raise ValueError('The original forty-atom reference must be retained')
    selected=read(base/system/'selected_reference.json')
    if sha(base/system/'grid_gate.json')!=selected['grid_gate_sha256']:
        raise ValueError('Selected reference grid evidence changed')
    if read(base/system/'grid_gate.json')['grid_completion_sha256']!=grid_proof['grid_completion_sha256']:
        raise ValueError('Selected reference belongs to a different grid')
    proof.update(grid_replay=grid_proof,reference_route=route)
    return reference,proof,parent


def verify_legacy_preflight():
    old,_,_,_=source_modules();path=ROOT/'results'/old.PREFLIGHT;proof=read(path)
    if not proof['passed'] or proof['remote_test_exit_code']!=0 or not proof['analytic_phonon_validation']['passed']:
        raise ValueError('Original matched-phonon analytic/input preflight failed')
    rows=proof['actual_structure_input_roundtrips']
    expected={(s,c['name'],role) for s in SYSTEMS for c in old.CASES for role in ['baseline','positive_x','negative_x']}
    if len(rows)!=54 or {(r['system'],r['case'],r['role']) for r in rows}!=expected or not all(r['passed'] for r in rows):
        raise ValueError('Original matched-phonon preflight coverage changed')
    for name,digest in proof['scripts_sha256'].items():
        if sha(ROOT/'experimental/.original'/name)!=digest:raise ValueError('Original matched-phonon preflight source changed')
    return {str(path.relative_to(ROOT)):sha(path)},proof['scripts_sha256']


def enforce_matrix(protocol):
    old,_,_,_=source_modules()
    if protocol.get('executor_entrypoint')!=Path(__file__).name:
        raise ValueError('The registered Sr-aware executor entrypoint is required')
    exact_routes(protocol['reference_routes'])
    if protocol['cases']!=old.CASES or [tuple(x) for x in protocol['pairs']]!=old.PAIRS or protocol['required_pairs']!=old.REQUIRED_PAIRS:
        raise ValueError('Full original displacement/supercell comparison matrix changed')
    if protocol['counts']!=old.registered_counts(40) or protocol['expected_SCFs']!=4329:
        raise ValueError('Full 4329-SCF coverage is mandatory')
    if protocol['qpoints']!=old.harmonic.QPOINTS.tolist() or protocol['convergence']!=old.harmonic.LIMITS:
        raise ValueError('Original q grid or physical convergence thresholds changed')
    if protocol['runtime']!=RUNTIME:raise ValueError('Verified one-thread runtime contract changed')
    if protocol.get('memory_policy')!=memory_screen.POLICY:raise ValueError('Registered negative memory screen policy changed')


def verify(protocol,system):
    old,grid,relaxed,_=bind_route(protocol['reference_routes'][system])
    for name,digest in protocol['sources_sha256'].items():
        if sha(ROOT/'experimental/.original'/name)!=digest:raise ValueError('Registered source changed: '+name)
    for name,digest in protocol['dependencies_sha256'].items():
        if sha(inside(name))!=digest:raise ValueError('Registered dependency changed: '+name)
    if old.phonopy_hashes()!=protocol['phonopy_source_sha256']:raise ValueError('Phonopy implementation changed')
    import ase,numpy,phonopy
    if dict(ase=ase.__version__,numpy=numpy.__version__,phonopy=phonopy.__version__)!=protocol['versions']:
        raise ValueError('Registered numerical environment changed')
    enforce_matrix(protocol)
    relaxed.verify(read(inside(protocol['reference_routes'][system]['reference'])/'protocol.json'))
    old.OUT=OUT


def screen_new_input(system,atoms,level,data,profile,text):
    evidence=memory_screen.load_evidence(ROOT)
    estimate=memory_screen.estimate_input(system,atoms,level,data,profile,text,evidence)
    return memory_screen.screen(estimate)


def screen_full_matrix(references,base_levels,profiles):
    """All actual reference volumes, before formal output or workers are created."""
    import qe_distortion_convergence as core
    old,_,_,runtime=source_modules()
    evidence=memory_screen.load_evidence(ROOT);observed=memory_screen.visible_memory();rows=[]
    if set(references)!=set(SYSTEMS) or set(base_levels)!=set(SYSTEMS) or set(profiles)!=set(SYSTEMS):
        raise ValueError('All three actual references are required for the memory screen')
    for system in SYSTEMS:
        atoms=old.ref.from_record(references[system]['structure']);profile=profiles[system]
        metadata=read(core.PSEUDO/('SSSP_1.3.0_'+profile['functional']+'_efficiency.json'))
        for case in old.CASES:
            supercell=atoms.repeat(case['repeats']);level=old.settings_for(base_levels[system],case)
            # The writer is pure; this virtual path and OUT must not be created.
            text,_,data=old.make_force_input(supercell,profile,level,OUT/'memory_virtual'/system/case['name'],metadata,core.PSEUDO)
            text,data=runtime.adapt_input(text,data,profile['order']!='nonspin')
            row=memory_screen.screen(memory_screen.estimate_input(system,supercell,level,data,profile,text,evidence),observed)
            rows.append(dict(case=case['name'],**row))
    if len(rows)!=18 or len({(r['estimate']['system'],r['case']) for r in rows})!=18:
        raise ValueError('All eighteen memory panels are required')
    # Inspect the entire matrix before rejecting; a smaller subset is not registered.
    for row in rows:memory_screen.require_pass(row)
    return dict(panels=rows,scope=memory_screen.SCOPE),evidence['dependencies_sha256']


def register(route_path):
    import ase,numpy,phonopy
    routes=exact_routes(read(route_path))
    if OUT.exists():raise FileExistsError('Formal run already registered; inspect existing records')
    dependencies=verify_numeric_gate()
    pre=read(INPUT_PREFLIGHT/'completed.json')
    if not pre['passed'] or pre['inputs_checked']!=4329 or pre['SCFs_launched']!=0:
        raise ValueError('Full input-only preflight is required')
    for name,digest in pre['source_sha256'].items():
        if sha(ROOT/'experimental/.original'/name)!=digest:raise ValueError('Input preflight source changed')
    for name,field in [('protocol.json','protocol_sha256'),('input_records.json','input_records_sha256'),('fixtures.json','fixtures_sha256')]:
        if sha(INPUT_PREFLIGHT/name)!=pre[field]:raise ValueError('Input preflight evidence changed')
        dependencies[str((INPUT_PREFLIGHT/name).relative_to(ROOT))]=sha(INPUT_PREFLIGHT/name)
    dependencies[str((INPUT_PREFLIGHT/'completed.json').relative_to(ROOT))]=sha(INPUT_PREFLIGHT/'completed.json')
    legacy_dependencies,legacy_sources=verify_legacy_preflight();dependencies.update(legacy_dependencies)
    references={};proofs={};profiles={};base_levels={};sources=set(pre['source_sha256'])|set(legacy_sources)
    for system in SYSTEMS:
        value,proof,parent=verify_reference(system,routes[system])
        references[system]=value;proofs[system]=proof;profiles[system]=parent['profiles'][system]
        base_levels[system]=parent['levels'][system]['base']
        sources.update(parent['scripts_sha256'])
        for stage in routes[system].values():
            folder=inside(stage)
            dependencies[str((folder/'protocol.json').relative_to(ROOT))]=sha(folder/'protocol.json')
        base=inside(routes[system]['reference'])
        for name in ['completed.json','selected_reference.json','grid_gate.json','prepared_starts.json','reference_convergence.json']:
            path=base/system/name;dependencies[str(path.relative_to(ROOT))]=sha(path)
        for rel,digest in value.get('case_receipts_sha256',read(base/system/'selected_reference.json')['case_receipts_sha256']).items():
            path=base/system/rel;dependencies[str(path.relative_to(ROOT))]=digest
            for artifact,h in read(path)['artifacts_sha256'].items():
                dependencies[str((path.parent/artifact).relative_to(ROOT))]=h
    old,_,_,runtime=source_modules()
    memory_proof,memory_dependencies=screen_full_matrix(references,base_levels,profiles)
    dependencies.update(memory_dependencies)
    sources.update([Path(__file__).name,'test_qe_matched_phonons_fftw_executor_v3_20261119.py',
                    'qe_phonon_memory_screen_20261119.py','test_qe_phonon_memory_screen_20261119.py',
                    'audit_qe_phonon_capacity_20261119.py',
                    'qe_phonon_fftw_runtime_20261119.py','audit_qe_fftw_full_panel_20261119.py'])
    panel=read(PANEL/'protocol.json')
    dependencies.update(panel['dependencies_sha256'])
    dependencies[str(Path(panel['executable']).relative_to(ROOT))]=panel['executable_sha256']
    protocol=dict(registered_at_utc=now(),executor_entrypoint=Path(__file__).name,
        reference_routes=routes,profiles=profiles,base_levels=base_levels,
        memory_policy=copy.deepcopy(memory_screen.POLICY),registration_memory_screen=memory_proof,cases=copy.deepcopy(old.CASES),
        pairs=old.PAIRS,required_pairs=old.REQUIRED_PAIRS,counts=old.registered_counts(40),expected_SCFs=4329,
        qpoints=old.harmonic.QPOINTS.tolist(),convergence=old.harmonic.LIMITS,
        sources_sha256={n:sha(ROOT/'experimental/.original'/n) for n in sorted(sources)},dependencies_sha256=dependencies,
        phonopy_source_sha256=old.phonopy_hashes(),versions=dict(ase=ase.__version__,numpy=numpy.__version__,phonopy=phonopy.__version__),
        runtime=copy.deepcopy(RUNTIME),
        scope='Full original forty-atom reference cells; all six displacement/supercell panels, 240 signed Cartesian displacements per panel, three shared baselines per material, 64 q points and full complex eigenvectors. Original physical gates and no-NAC convention retained.',
        failure_policy='Retain failed or partial output. No automatic recovery, threshold relaxation, missing-material exclusion or geometry substitution.',
        matched_model_requirement='Evaluate every primary and locked follow-up model on these exact DFT reference geometries and full numerical settings after DFT gates pass; compare frequencies and degenerate eigenspaces.')
    enforce_matrix(protocol)
    OUT.mkdir()
    dump(OUT/'protocol.json',protocol)
    for system in SYSTEMS:
        folder=OUT/system;folder.mkdir();dump(folder/'reference_gate.json',proofs[system]);dump(folder/'reference.json',references[system])
    print(json.dumps(dict(registered=True,SCFs=4329,reference_materials=3,protocol_sha256=sha(OUT/'protocol.json'))),flush=True)


def validate_receipt(base,result,protocol_hash):
    if result.get('exit_code')!=0 or not result.get('passed') or result.get('protocol_sha256')!=protocol_hash or set(result.get('artifacts_sha256',{}))!=ARTIFACTS:
        raise ValueError('A complete five-artifact successful SCF receipt is required')
    for name,digest in result['artifacts_sha256'].items():
        if sha(base/name)!=digest:raise ValueError('SCF artifact changed: '+name)


def run_force(system,name,atoms,level,protocol,is_baseline):
    import fcntl
    import numpy as np
    import qe_distortion_convergence as core
    old,_,relaxed,runtime=source_modules();verify(protocol,system)
    folder=OUT/system/'scfs'/name;folder.mkdir(parents=True,exist_ok=True)
    if any((folder/n).exists() for n in ['pw.out','plans.jsonl']) and not (folder/'completed.json').exists():
        raise FileExistsError('Partial SCF retained; inspect actual process before recovery')
    metadata=read(core.PSEUDO/('SSSP_1.3.0_'+protocol['profiles'][system]['functional']+'_efficiency.json'))
    original,identity,data=old.make_force_input(atoms,protocol['profiles'][system],level,folder,metadata,core.PSEUDO)
    magnetic=protocol['profiles'][system]['order']!='nonspin'
    text,data=runtime.adapt_input(original,data,magnetic)
    manifest=dict(structure=old.ref.record(atoms),identity=identity,input_data=data,
        input_sha256=hashlib.sha256(text.encode()).hexdigest(),protocol_sha256=sha(OUT/'protocol.json'))
    if (folder/'input.in').exists():
        if (folder/'input.in').read_text()!=text or read(folder/'input_manifest.json')!=manifest:raise ValueError('Prepared SCF input changed')
    else:
        (folder/'input.in').write_text(text);(folder/'scratch').mkdir();dump(folder/'input_manifest.json',manifest)
    xml=folder/'scratch/reference.save/data-file-schema.xml'
    if (folder/'completed.json').exists():
        result=read(folder/'completed.json');validate_receipt(folder,result,sha(OUT/'protocol.json'))
        result.update(relaxed.decode_reference(folder/'pw.out',xml,identity,protocol['profiles'][system],atoms,False))
        result['runtime_audit']=runtime.validate_runtime_output(folder,magnetic)
    else:
        if (folder/'pw.out').exists():raise FileExistsError('Partial SCF retained; inspect actual process before recovery')
        dump(OUT/system/'status.json',dict(phase='waiting_for_CPU_slot',case=name,pid=os.getpid(),at_utc=now()))
        with (OUT/'cpu_scf.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);verify(protocol,system)
            # Re-read free memory only for a new SCF, while holding its CPU slot.
            memory_proof=screen_new_input(system,atoms,level,data,protocol['profiles'][system],text)
            dump(folder/'memory_screen.json',memory_proof)
            memory_screen.require_pass(memory_proof)
            for n in ['tmp','cache']:(folder/n).mkdir(exist_ok=True)
            env=runtime.runtime_environment(ROOT,folder)
            cmd=[str(core.QE/'bin/pw.x'),'-in',str(folder/'input.in')];start=time.monotonic()
            dump(OUT/system/'status.json',dict(phase='SCF',case=name,pid=os.getpid(),at_utc=now()))
            with (folder/'pw.out').open('xb') as log:
                child=subprocess.Popen(cmd,cwd=folder,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                ticks=int(Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19])
                dump(folder/'process.json',dict(pid=child.pid,start_ticks=ticks,worker_pid=os.getpid(),command=cmd,at_utc=now()))
                code=child.wait()
            result=dict(exit_code=code,seconds=time.monotonic()-start,protocol_sha256=sha(OUT/'protocol.json'),
                        artifacts_sha256={n:sha(folder/n) for n in sorted(ARTIFACTS) if (folder/n).exists()})
            try:
                if code!=0:raise RuntimeError('QE returned '+str(code))
                result.update(relaxed.decode_reference(folder/'pw.out',xml,identity,protocol['profiles'][system],atoms,False))
                result['runtime_audit']=runtime.validate_runtime_output(folder,magnetic)
                if set(result['artifacts_sha256'])!=ARTIFACTS:raise ValueError('Missing SCF evidence artifact')
                result['passed']=True
            except Exception as exc:
                result.update(passed=False,error=repr(exc));dump(folder/'completed.json',result);raise
            dump(folder/'completed.json',result)
    if is_baseline and not old.ref.stationary(result['prediction'])['passed']:
        raise ValueError('Supercell baseline failed original stationarity thresholds')
    return np.asarray(result['prediction']['forces_eV_per_A']),dict(path=str((folder/'completed.json').relative_to(ROOT)),sha256=sha(folder/'completed.json'))


def worker(system):
    import fcntl,resource
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    protocol=read(OUT/'protocol.json');folder=OUT/system
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            verify(protocol,system);verify_numeric_gate()
            reference,proof,_=verify_reference(system,protocol['reference_routes'][system])
            if reference!=read(folder/'reference.json') or proof['selected_reference_sha256']!=read(folder/'reference_gate.json')['selected_reference_sha256']:
                raise ValueError('Reference changed after registration')
            old,_,_,_=source_modules();old.OUT=OUT;old.run_force=run_force
            atoms=old.ref.from_record(reference['structure']);results={}
            for case in protocol['cases']:
                arrays,_=old.run_case(system,atoms,case,protocol);results[case['name']]=arrays
            comparisons=[old.harmonic.convergence(results[a]['frequencies_THz'],results[b]['frequencies_THz'],kind) for a,b,kind in protocol['pairs']]
            passed=all(comparisons[i]['passed'] for i in protocol['required_pairs'])
            result=dict(at_utc=now(),system=system,passed=passed,comparisons=comparisons,
                protocol_sha256=sha(OUT/'protocol.json'),reference_gate_sha256=sha(folder/'reference_gate.json'),
                case_receipts_sha256={c['name']:sha(folder/c['name']/'completed.json') for c in protocol['cases']},
                selected_case='sc3_d00125' if passed else None,scope=protocol['scope'])
            if (folder/'completed.json').exists():raise FileExistsError('Completed material already exists; no overwrite')
            dump(folder/'completed.json',result);dump(folder/'status.json',dict(phase='complete' if passed else 'numerical_convergence_failed',at_utc=now()))
        except Exception as exc:
            dump(folder/'status.json',dict(phase='needs_diagnosis',at_utc=now(),error=repr(exc)));raise


def launch():
    if (OUT/'launch.json').exists():raise FileExistsError('Already launched; inspect existing handles')
    protocol=read(OUT/'protocol.json');verify_numeric_gate()
    # Check every dependency before starting any material worker.
    for system in SYSTEMS:verify(protocol,system);verify_reference(system,protocol['reference_routes'][system])
    screen_full_matrix({s:read(OUT/s/'reference.json') for s in SYSTEMS},protocol['base_levels'],protocol['profiles'])
    handles={}
    for system in SYSTEMS:
        cmd=[sys.executable,str(Path(__file__).resolve()),'--system',system]
        with (OUT/(system+'_worker.log')).open('xb') as log:
            process=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        ticks=int(Path(f'/proc/{process.pid}/stat').read_text().rsplit(')',1)[1].split()[19])
        handles[system]=dict(pid=process.pid,start_ticks=ticks,command=cmd)
        dump(OUT/'launch.json',dict(at_utc=now(),workers=handles,protocol_sha256=sha(OUT/'protocol.json')))
    print(json.dumps(handles),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',metavar='REFERENCE_ROUTES_JSON')
    group.add_argument('--launch',action='store_true');group.add_argument('--system',choices=SYSTEMS)
    args=parser.parse_args()
    if args.register:register(args.register)
    elif args.launch:launch()
    else:worker(args.system)
