"""Full locked model panel against explicit, independently verified DFT routes.

Uses the original 36 precision/model variants, three materials and six cases.
DFT replay is strictly read-only and cannot launch a missing force calculation.
The current MD dispatcher must finish before the one-GPU model worker starts.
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

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/model_matched_phonons_fftw_20261119'
DFT = ROOT/'results/qe_matched_phonons_fftw_20261119'
MD = ROOT/'results/npt_parallel_dispatch_20261118'
TEMPLATE = ROOT/'results/model_matched_phonons_recovery_v2_20261118'
PREFLIGHT = ROOT/'results/model_matched_fftw_preflight_v4_20261119'
SYSTEMS = ['SrMnO3', 'LaMnO3', 'CsPbI3_black']
SOURCES = [Path(__file__).name, 'test_matched_models_fftw_v4_20261119.py']
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
SCIENTIFIC_KEYS = ['primary_runs','primary_registration','auxiliary_models','cohorts','systems',
    'cases','pairs','required_pairs','qpoints','expected_model_precision_variants',
    'expected_model_material_jobs','expected_cases','minimum_free_GPU_MiB',
    'cuda_visible_devices','workers','CHGNet','geometry','numerical_validation','model_selection','limits']


def dump(path, value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def libraries():
    import evaluate_matched_model_phonons as model
    import run_qe_matched_phonons_fftw_v3_20261119 as fftw
    import evaluate_auxiliary_selection as selected
    return model,fftw,selected


def live(handle):
    p=Path('/proc')/str(handle['pid'])
    try:
        state=(p/'stat').read_text().rsplit(')',1)[1].split()
        command=(p/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    except FileNotFoundError:return False
    return state[0] not in ['Z','X'] and command==handle['command'] and (
        'start_ticks' not in handle or int(state[19])==handle['start_ticks'])


def check_models(jobs):
    if len(jobs)!=36 or len({j['name'] for j in jobs})!=36:
        raise ValueError('All 36 model/precision variants are required')
    for cohort,expected_runs,expected_jobs in [('primary',20,24),('auxiliary_selection',9,12)]:
        rows=[j for j in jobs if j['cohort']==cohort]
        identities={json.dumps(j['run'],sort_keys=True) for j in rows}
        if len(rows)!=expected_jobs or len(identities)!=expected_runs:
            raise ValueError('Locked cohort coverage changed')
        for identity in identities:
            group=[j for j in rows if json.dumps(j['run'],sort_keys=True)==identity]
            required={'native32','promoted64'} if 'chgnet' in group[0]['run']['variant'] else {'native64'}
            if {j['precision'] for j in group}!=required:
                raise ValueError('Native and diagnostic precision paths must stay separate')


def plan():
    model,_,selected=libraries()
    if sha(TEMPLATE/'protocol.json')!=read(TEMPLATE/'recovery.json')['new_protocol_sha256']:
        raise ValueError('Historical model template differs from its recovery receipt')
    template=read(TEMPLATE/'protocol.json');model.verify(template)
    runs,registration=selected.selected_runs(ROOT)
    jobs=model.model_jobs(template['primary_runs'],'primary')+model.model_jobs(runs,'auxiliary_selection')
    check_models(jobs)
    if template['systems']!=SYSTEMS or len(template['cases'])!=6 or len(template['qpoints'])!=64:
        raise ValueError('Full three-material, six-case, 64-q-point scope required')
    return template,jobs,registration


def match_dft_scope(dft_protocol,model_protocol):
    for key in ['cases','pairs','required_pairs','qpoints']:
        if dft_protocol[key]!=model_protocol[key]:
            raise ValueError('Model and DFT numerical settings differ: '+key)
    if set(dft_protocol['profiles'])!=set(model_protocol['systems']) or model_protocol['systems']!=SYSTEMS:
        raise ValueError('Model and DFT material coverage differs')


def assert_contract(protocol,template,jobs):
    check_models(jobs)
    for key in SCIENTIFIC_KEYS:
        if protocol[key]!=template[key]:raise ValueError('Original scientific contract changed: '+key)
    if len(jobs)*len(protocol['systems'])!=108 or len(jobs)*len(protocol['systems'])*len(protocol['cases'])!=648:
        raise ValueError('Full 108-job/648-case coverage is mandatory')
    if protocol['DFT_route']!=str(DFT.relative_to(ROOT)) or protocol['MD_route']!=str(MD.relative_to(ROOT)):
        raise ValueError('Unexpected execution route')


def verify_empty_priors():
    records={}
    for name in ['model_matched_phonons_20261117','model_matched_phonons_recovery_20261117',TEMPLATE.name]:
        base=ROOT/'results'/name
        if (base/'launch.json').exists() and live(read(base/'launch.json')):
            raise ValueError('A historical model worker remains live')
        if any(base.glob('*/forces_completed.json')) or any(base.glob('*/*/progress.json')) or (base/'completed.json').exists():
            raise ValueError('Existing model computations cannot be silently migrated')
        records[name]={p.name:sha(p) for p in base.iterdir() if p.name in
                      ['protocol.json','launch.json','status.json','recovery.json','registration_hold.json']}
    return records


def dft_references():
    _,fftw,_=libraries()
    protocol=read(DFT/'protocol.json')  # Missing registration stops before any model output.
    fftw.enforce_matrix(protocol)
    if fftw.OUT!=DFT:raise ValueError('DFT executor route differs')
    launch=read(DFT/'launch.json')
    if set(launch['workers'])!=set(SYSTEMS) or launch['protocol_sha256']!=sha(DFT/'protocol.json'):
        raise ValueError('All three actual DFT worker registrations required')
    fftw.verify_numeric_gate();references={}
    for system in SYSTEMS:
        route=protocol['reference_routes'][system]
        fftw.verify(protocol,system)
        value,proof,_=fftw.verify_reference(system,route)
        saved=read(DFT/system/'reference_gate.json')
        if value!=read(DFT/system/'reference.json') or proof['selected_reference_sha256']!=saved['selected_reference_sha256']:
            raise ValueError('DFT reference differs from registered geometry')
        identity=dict(selected_reference_sha256=proof['selected_reference_sha256'],
            reference_completion_sha256=proof['reference_completion_sha256'],reference_route=route)
        references[system]=dict(value=value,identity=identity)
    return protocol,references


def md_gate():
    import dispatch_npt_parallel_20261118 as dispatch
    protocol=read(MD/'protocol.json');dispatch.verify(protocol)
    handles=[read(MD/'launch.json'),protocol['old_dispatcher'],*protocol['adopted_workers'].values()]
    handles.extend(read(p) for p in (MD/'workers').glob('*.json') if not p.name.endswith('_exit.json'))
    if any(live(h) for h in handles):raise ValueError('Current MD dispatcher or worker is still live')
    end=read(MD/'completed.json')
    if end['protocol_sha256']!=sha(MD/'protocol.json'):
        raise ValueError('Current MD completion belongs to another protocol')
    replay={g['key']:dispatch.base.verify_tier(ROOT,g['tier'],g['system']) for g in protocol['groups']}
    if replay!=end['results'] or sum(x['cycles'] for x in replay.values())!=91 or end['cycles']!=91:
        raise ValueError('Remaining MD cycle completion is incomplete or changed')
    # Also retain and verify all original pre-handoff GPU dependency outcomes.
    original=read(dispatch.OLD/'protocol.json')
    for dependency in original['dependencies']:
        state=dispatch.base.dependency_state(dependency)
        if state['live'] or not state['completed']:raise ValueError('Original GPU prerequisite remains incomplete')
    return dict(dispatch_completion_sha256=sha(MD/'completed.json'),cycles=91,
                failed_cycles=end['failed_cycles'],scope='Scheduling prerequisite, not thermodynamic convergence.')


def verify(protocol):
    model,_,selected=libraries()
    for name,digest in protocol['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Model-panel dependency changed: '+name)
    model.verify(protocol)
    template,jobs,registration=plan();assert_contract(protocol,template,jobs)
    if jobs!=protocol['locked_jobs'] or registration!=protocol['selected_registration']:
        raise ValueError('Selected checkpoints changed')
    if verify_empty_priors()!=protocol['historical_records']:
        raise ValueError('Historical model-panel evidence changed')
    return jobs


def register():
    if OUT.exists():raise FileExistsError('Model panel already exists; inspect it')
    dft_protocol,references=dft_references()
    template,jobs,registration=plan()
    match_dft_scope(dft_protocol,template)
    protocol=copy.deepcopy(template)
    protocol.update(at_utc=now(),DFT_route=str(DFT.relative_to(ROOT)),MD_route=str(MD.relative_to(ROOT)),
        DFT_protocol_sha256=sha(DFT/'protocol.json'),reference_routes=dft_protocol['reference_routes'],
        selected_registration=registration,locked_jobs=jobs,historical_records=verify_empty_priors(),
        DFT_dispatch_dependency=None,
        scheduling='Explicit FFTW DFT worker registrations and per-material reference routes. Actual current MD dispatcher and all its workers must finish before GPU launch. DFT comparison is read-only; missing force data never starts SCF.',
        reference_identities={s:v['identity'] for s,v in references.items()})
    for path in [DFT/'protocol.json',DFT/'launch.json',MD/'protocol.json',MD/'launch.json',TEMPLATE/'protocol.json']:
        protocol['source_sha256'][str(path.relative_to(ROOT))]=sha(path)
    for name in SOURCES+['run_qe_matched_phonons_fftw_v3_20261119.py','dispatch_npt_parallel_20261118.py']:
        protocol['source_sha256']['scripts/'+name]=sha(ROOT/'experimental/.original'/name)
    assert_contract(protocol,template,jobs)
    pre=read(PREFLIGHT/'completed.json')
    if (not pre['passed'] or pre['model_precision_variants']!=36 or pre['cases']!=648
            or pre['template_protocol_sha256']!=sha(TEMPLATE/'protocol.json')
            or set(pre['sources_sha256'])!=set(SOURCES)
            or sha(PREFLIGHT/'locked_model_plan.json')!=pre['locked_model_plan_sha256']
            or any(sha(ROOT/'experimental/.original'/n)!=h for n,h in pre['sources_sha256'].items())):
        raise ValueError('Complete unchanged preparation evidence required')
    if read(PREFLIGHT/'locked_model_plan.json')!=dict(jobs=jobs,selected_registration=registration):
        raise ValueError('Prepared model selection changed')
    OUT.mkdir();dump(OUT/'protocol.json',protocol);dump(OUT/'references.json',references)
    verify(protocol)
    return dict(registered=True,model_material_jobs=108,cases=648,models_launched=0,SCFs_launched=0)


def complete_case(folder,protocol_hash):
    row=read(folder/'completed.json')
    if not row['passed'] or row['protocol_sha256']!=protocol_hash:
        raise ValueError('Complete successful DFT reconstruction required')
    for name,field in [('phonons.npz','arrays_sha256'),('geometry.json','geometry_sha256'),('progress.json','progress_sha256')]:
        if sha(folder/name)!=row[field]:raise ValueError('DFT reconstruction artifact changed')
    return row


def read_only_force(system,name,atoms,level,protocol,is_baseline):
    import numpy as np
    import qe_distortion_convergence as core
    _,fftw,_=libraries();old,_,relaxed,runtime=fftw.bind_route(protocol['reference_routes'][system])
    folder=DFT/system/'scfs'/name
    # Intentionally no mkdir, dump, Popen, lock, input generation on disk or recovery.
    result=read(folder/'completed.json')
    fftw.validate_receipt(folder,result,sha(DFT/'protocol.json'))
    metadata=read(core.PSEUDO/('SSSP_1.3.0_'+protocol['profiles'][system]['functional']+'_efficiency.json'))
    original,identity,data=old.make_force_input(atoms,protocol['profiles'][system],level,folder,metadata,core.PSEUDO)
    magnetic=protocol['profiles'][system]['order']!='nonspin'
    text,data=runtime.adapt_input(original,data,magnetic)
    expected=dict(structure=old.ref.record(atoms),identity=identity,input_data=data,
        input_sha256=hashlib.sha256(text.encode()).hexdigest(),protocol_sha256=sha(DFT/'protocol.json'))
    if (folder/'input.in').read_text()!=text or read(folder/'input_manifest.json')!=expected:
        raise ValueError('DFT force input/geometry differs from the matched panel')
    actual=relaxed.decode_reference(folder/'pw.out',folder/'scratch/reference.save/data-file-schema.xml',
        identity,protocol['profiles'][system],atoms,False)
    runtime.validate_runtime_output(folder,magnetic)
    if is_baseline and not old.ref.stationary(actual['prediction'])['passed']:
        raise ValueError('Original supercell stationarity condition failed')
    return np.asarray(actual['prediction']['forces_eV_per_A']),dict(
        path=str((folder/'completed.json').relative_to(ROOT)),sha256=sha(folder/'completed.json'))


def replay_dft(system,atoms,protocol):
    model,fftw,_=libraries();folder=DFT/system
    handle=read(DFT/'launch.json')['workers'][system]
    if live(handle):raise ValueError('DFT material worker is still live')
    fftw.verify(protocol,system)
    end=read(folder/'completed.json');digest=sha(DFT/'protocol.json')
    if end['protocol_sha256']!=digest or set(end['case_receipts_sha256'])!={c['name'] for c in protocol['cases']}:
        raise ValueError('DFT completion coverage changed')
    for case in protocol['cases']:
        base=folder/case['name'];complete_case(base,digest)
        if sha(base/'completed.json')!=end['case_receipts_sha256'][case['name']]:
            raise ValueError('DFT case receipt changed')
    old,_,_,_=fftw.bind_route(protocol['reference_routes'][system]);old.OUT=DFT
    original_force,original_dump=old.run_force,old.dump
    def forbid_write(*args,**kwargs):raise ValueError('Read-only DFT replay attempted a write')
    try:
        old.run_force=read_only_force;old.dump=forbid_write
        arrays={c['name']:old.run_case(system,atoms,c,protocol)[0] for c in protocol['cases']}
    finally:old.run_force,old.dump=original_force,original_dump
    gate=model.numerical_gate(arrays)
    if gate['passed']!=end['passed']:raise ValueError('DFT numerical acceptance changed')
    return gate


def run():
    import fcntl
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise ValueError('Exactly one registered GPU required')
    protocol=read(OUT/'protocol.json');jobs=verify(protocol);md_proof=md_gate()
    if any(live(h) for h in protocol['gpu_dependencies']):raise ValueError('Original GPU dependency is still live')
    dft_protocol,references=dft_references()
    match_dft_scope(dft_protocol,protocol)
    if references!=read(OUT/'references.json'):raise ValueError('Registered references changed')
    model,_,selected=libraries();model.OUT=OUT
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dump(OUT/'MD_gate.json',md_proof)
        # Existing validation checks remain intact; write their new replay
        # receipts here instead of rewriting the historical evaluation folder.
        audits=OUT/'selected_stage_replays';audits.mkdir(exist_ok=True)
        original_dump=selected.dump
        def redirect(path,value):
            if Path(path).name not in {s+'_coverage_audit.json' for s in selected.STAGES}:
                raise ValueError('Unexpected selected-model audit output')
            dump(audits/Path(path).name,value)
        try:
            selected.dump=redirect
            for stage in selected.STAGES:selected.verify_stage(stage)
        finally:selected.dump=original_dump
        import torch
        torch.set_num_threads(2);summaries=[]
        for system in SYSTEMS:
            reference=references[system];atoms=model.dft.ref.from_record(reference['value']['structure'])
            for job in jobs:summaries.append(model.one_model(system,atoms,job,reference['identity'],protocol))
        handles=list(read(DFT/'launch.json')['workers'].values())
        model.wait_processes(handles,'waiting_for_explicit_DFT_force_panels')
        comparisons=[]
        for system in SYSTEMS:
            value=references[system];atoms=model.dft.ref.from_record(value['value']['structure'])
            gate=replay_dft(system,atoms,dft_protocol)
            for row in [x for x in summaries if x['system']==system]:
                base=OUT/(system+'__'+row['job']['name']);joint=gate['passed'] and row['numerical_gate']['passed']
                result=dict(system=system,job=row['job'],jointly_converged=joint,DFT_gate=gate,
                    model_gate=row['numerical_gate'],comparison=None,
                    model_force_completion_sha256=sha(base/'forces_completed.json'))
                if joint:result['comparison']=model.cases.compare_matched(base/'sc3_d00125',
                    DFT/system/'sc3_d00125',value['identity']['selected_reference_sha256'])
                target=base/'comparison.json'
                if target.exists() and read(target)!=result:raise ValueError('Existing comparison changed')
                if not target.exists():dump(target,result)
                comparisons.append(result)
        verify(protocol)
        if len(comparisons)!=108:raise ValueError('Full model/material matrix incomplete')
        if (OUT/'completed.json').exists():raise FileExistsError('Existing completed panel retained')
        dump(OUT/'completed.json',dict(at_utc=now(),model_material_jobs=108,cases=648,
            jointly_converged=sum(x['jointly_converged'] for x in comparisons),results=comparisons,
            protocol_sha256=sha(OUT/'protocol.json'),SCFs_launched_by_comparison=0))
        dump(OUT/'status.json',dict(at_utc=now(),phase='complete',pid=os.getpid()))


def launch():
    if (OUT/'launch.json').exists():raise FileExistsError('Already launched; inspect actual process')
    protocol=read(OUT/'protocol.json');verify(protocol);md_gate();dft_references()
    if any(live(h) for h in protocol['gpu_dependencies']):raise ValueError('Original GPU worker is still live')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',TMPDIR=str(OUT/'tmp'),XDG_CACHE_HOME=str(OUT/'cache'))
    for name in ['tmp','cache']:(OUT/name).mkdir(exist_ok=True)
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as log:
        p=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                           stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    state=Path(f'/proc/{p.pid}/stat').read_text().rsplit(')',1)[1].split()
    receipt=dict(pid=p.pid,start_ticks=int(state[19]),command=command,at_utc=now(),protocol_sha256=sha(OUT/'protocol.json'))
    dump(OUT/'launch.json',receipt);return receipt


def preflight():
    if PREFLIGHT.exists():raise FileExistsError('Preparation already recorded')
    template,jobs,registration=plan();history=verify_empty_priors()
    model,_,_=libraries()
    declared=json.loads(json.dumps(dict(cases=model.dft.CASES,pairs=model.dft.PAIRS,
        required_pairs=model.dft.REQUIRED_PAIRS,qpoints=model.dft.harmonic.QPOINTS.tolist(),
        profiles={s:{} for s in SYSTEMS})))
    match_dft_scope(declared,template)
    if OUT.exists():raise ValueError('Model output unexpectedly exists')
    try:register()
    except FileNotFoundError as error:
        if Path(error.filename)!=DFT/'protocol.json':raise
        rejected=dict(passed=True,reason='Formal DFT protocol absent; registration rejected before output creation')
    else:raise ValueError('Expected absent DFT registration for this preparation')
    if OUT.exists():raise ValueError('Negative gate test created model output')
    PREFLIGHT.mkdir()
    dump(PREFLIGHT/'locked_model_plan.json',dict(jobs=jobs,selected_registration=registration))
    result=dict(at_utc=now(),passed=True,model_precision_variants=36,model_material_jobs=108,cases=648,
        registered_case_and_q_grid_matches=True,
        SCFs_launched=0,models_launched=0,registration_gate=rejected,historical_records=history,
        template_protocol_sha256=sha(TEMPLATE/'protocol.json'),
        locked_model_plan_sha256=sha(PREFLIGHT/'locked_model_plan.json'),
        sources_sha256={n:sha(ROOT/'experimental/.original'/n) for n in SOURCES},
        scope='Routing and read-only replay preparation. Actual relaxed DFT references, complete force panels, current MD completion and target resource availability remain required.')
    dump(PREFLIGHT/'completed.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    for name in ['preflight','register','launch','run']:group.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.preflight:value=preflight()
    elif args.register:value=register()
    elif args.launch:value=launch()
    else:
        try:value=run()
        except Exception as error:
            if OUT.exists():dump(OUT/'status.json',dict(at_utc=now(),phase='needs_diagnosis',error=repr(error),pid=os.getpid()))
            raise
    print(json.dumps(value,allow_nan=False),flush=True)
