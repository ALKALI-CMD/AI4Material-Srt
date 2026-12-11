"""All locked models at identical independent DFT geometries and displacements.

Primary and post-selection cohorts remain distinct. CHGNet native float32
results are retained alongside separately identified float64 diagnostics.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import gc
import os
from pathlib import Path
import subprocess
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import qe_matched_phonons as dft
import matched_model_phonon_case as cases
from dispatch_npt_remaining import process_state
from evaluate_bounded_test import locked_runs,restore

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/model_matched_phonons_20261117'
SELECTED=ROOT/'results/auxiliary_selection_evaluation_20261117'
DISPATCH=ROOT/'results/qe_matched_phonon_dispatch_v2_20261117'
MD_DISPATCH=ROOT/'results/npt_remaining_dispatch_20261117'
SYSTEMS=['SrMnO3','LaMnO3','CsPbI3_black']
SOURCES=['evaluate_matched_model_phonons.py','test_evaluate_matched_model_phonons.py',
    'matched_model_phonon_case.py','test_matched_model_phonon_case.py','matched_phonon_core.py',
    'qe_matched_phonons.py','evaluate_auxiliary_selection.py','evaluate_bounded_test.py',
    'chgnet_force_precision.py','dispatch_npt_remaining.py']


def model_jobs(runs,cohort):
    if cohort not in ['primary','auxiliary_selection']:raise ValueError('Unknown cohort')
    names=[];jobs=[]
    for run in runs:
        name=run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
        if name in names:raise ValueError('Duplicate model/seed identity')
        names.append(name)
        precision=['native32','promoted64'] if 'chgnet' in run['variant'] else ['native64']
        for mode in precision:
            jobs.append(dict(name=cohort+'__'+name+'__'+mode,cohort=cohort,run=run,precision=mode))
    return jobs


def numerical_gate(arrays):
    checks=[dft.harmonic.convergence(arrays[a]['frequencies_THz'],arrays[b]['frequencies_THz'],kind)
            for a,b,kind in dft.PAIRS]
    return dict(comparisons=checks,passed=all(checks[i]['passed'] for i in dft.REQUIRED_PAIRS))


def register():
    if OUT.exists():raise FileExistsError('Model matched-phonon panel already exists')
    primary,registration=locked_runs(ROOT)
    primary+= [dict(variant='frozen_mace',seed=None),dict(variant='frozen_chgnet',seed=None)]
    if len(primary)!=20:raise ValueError('All twenty primary models required')
    imports=[ROOT/'experimental/.original'/n for n in SOURCES]
    imports.extend(ROOT/p for p in registration['source_sha256'])
    imports.extend([ROOT/'src/atomlens/models.py',DISPATCH/'protocol.json',DISPATCH/'launch.json',
        dft.DEPENDENCY/'protocol.json',dft.DEPENDENCY/'launch.json',
        SELECTED/'protocol.json',SELECTED/'launch.json',MD_DISPATCH/'protocol.json',MD_DISPATCH/'launch.json',
        ROOT/'results/bounded_test_20261116/protocol.json'])
    gpu=dft.read(MD_DISPATCH/'protocol.json')['dependencies']
    gpu += [dict(dft.read(p/'launch.json'),name=p.name) for p in [MD_DISPATCH,SELECTED]]
    protocol=dict(at_utc=dft.now(),primary_runs=primary,primary_registration=registration,
        auxiliary_models=9,cohorts=['primary','auxiliary_selection'],systems=SYSTEMS,
        cases=dft.CASES,pairs=dft.PAIRS,required_pairs=dft.REQUIRED_PAIRS,qpoints=dft.harmonic.QPOINTS.tolist(),
        expected_model_precision_variants=36,expected_model_material_jobs=108,expected_cases=648,
        source_sha256={str(p.relative_to(ROOT)):dft.sha(p) for p in sorted(set(imports))},
        gpu_dependencies=gpu,DFT_dispatch_dependency=dft.read(DISPATCH/'launch.json'),
        minimum_free_GPU_MiB=65536,cuda_visible_devices='0',workers=1,
        CHGNet='Native float32 is the primary implementation. All four primary and three selected CHGNet weights additionally get separate promoted64 diagnostics with unchanged stored weights; verify native/first-derivative float64 parity for baseline and first +/- displacement in every case.',
        geometry='Unchanged independently relaxed DFT reference; exact same original atom order, masses, explicit Cartesian displacements and q points. Do not relax a model here. Report residual model forces.',
        numerical_validation='All six cases per model/material/precision, original maximum and RMS size/displacement gates. Preserve failed numerical convergence and raw spectra; only jointly converged model/DFT results enter final frequency/mode comparisons.',
        model_selection='All original fixed-0.1 primary models plus all nine independently locked post-test weight-search models; no selection using phonons. Cohorts and precision paths stay separate.',
        scheduling='Wait for known GPU workers/controllers to actually exit and the remaining MD dispatcher to complete, then one GPU inference worker. Model forces may run while CPU DFT displacement calculations continue; comparisons wait for actual DFT worker exit and audit.',
        limits='Finite-q analytic harmonic spectra; no LO-TO correction, global magnetic-ground-state search, phase-transition temperature or whole-Brillouin-zone stability claim.')
    OUT.mkdir();dft.dump(OUT/'protocol.json',protocol)
    print(__import__('json').dumps(dict(registered=True,protocol_sha256=dft.sha(OUT/'protocol.json'),model_material_jobs=108,cases=648)))


def verify(protocol):
    for name,digest in protocol['source_sha256'].items():
        if dft.sha(ROOT/name)!=digest:raise ValueError('Model-panel source changed: '+name)
    current,registration=locked_runs(ROOT)
    if current!=protocol['primary_runs'][:-2] or registration!=protocol['primary_registration']:
        raise ValueError('Primary checkpoint selection changed')


def wait_processes(receipts,phase):
    while True:
        live=[r['pid'] for r in receipts if process_state(r)['live']]
        if not live:return
        dft.dump(OUT/'status.json',dict(phase=phase,pid=os.getpid(),live_dependencies=live,at_utc=dft.now()));time.sleep(30)


def headroom(protocol):
    import torch
    while True:
        free,_=torch.cuda.mem_get_info();reusable=torch.cuda.memory_reserved()-torch.cuda.memory_allocated()
        if (free+reusable)/2**20>=protocol['minimum_free_GPU_MiB']:return
        gc.collect();torch.cuda.empty_cache()
        dft.dump(OUT/'status.json',dict(phase='waiting_for_GPU_memory',pid=os.getpid(),free_MiB=free/2**20,at_utc=dft.now()));time.sleep(20)


def restore_exact(job,formula,foundations):
    import torch
    from chgnet_force_precision import canonical_hash,CHGNetFirstDerivativeCalculator
    torch.use_deterministic_algorithms(job['precision']=='promoted64')
    calc,model=restore(job['run'],ROOT,formula)
    family='chgnet' if 'chgnet' in job['run']['variant'] else 'mace'
    initial=canonical_hash(model)
    if not job['run'].get('output') and initial!=foundations[family]:raise ValueError('Frozen foundation weights changed')
    if job['run'].get('output') and dft.sha(ROOT/job['run']['output']/'best.pt')!=job['run']['best_checkpoint_sha256']:
        raise ValueError('Trained checkpoint changed')
    if job['precision']=='promoted64':
        calc=CHGNetFirstDerivativeCalculator(model,torch.float64)
        if canonical_hash(calc.model,torch.float32)!=initial:raise ValueError('Precision promotion changes checkpoint weights')
        model=calc.model
    elif job['precision']=='native64':
        if any(t.is_floating_point() and t.dtype!=torch.float64 for t in model.state_dict().values()):
            raise ValueError('Expected native float64 MACE')
    identity=dict(job=job,state_sha256=canonical_hash(model),original_state_sha256=initial)
    return calc,model,identity


def one_model(system,atoms,job,reference,protocol):
    import torch
    base=OUT/(system+'__'+job['name']);base.mkdir(exist_ok=True)
    headroom(protocol)
    foundations=dft.read(ROOT/'results/bounded_test_20261116/protocol.json')['foundation_state_dict_sha256']
    calc,model,identity=restore_exact(job,'CsPbI3' if system=='CsPbI3_black' else system,foundations)
    outputs={};receipts={}
    try:
        for case in protocol['cases']:
            headroom(protocol)
            if job['precision']=='promoted64':
                ph,_=dft.harmonic.build(atoms,case['repeats'],case['distance_A']);checks=[]
                for cell in [ph.supercell,*ph.supercells_with_displacements[:2]]:
                    a=dft.harmonic.ase_supercell(cell);_,fast=calc.evaluate(a);_,native=calc.evaluate(a,native_force_graph=True)
                    difference=float(abs(fast-native).max())
                    if difference>1e-10:raise ValueError('Promoted64 native force parity failed')
                    checks.append(difference)
                proof=base/(case['name']+'_native_parity.json')
                if not proof.exists():dft.dump(proof,dict(passed=True,maximum_force_differences_eV_per_A=checks,checkpoint=identity))
            arrays,row=cases.calculate_case(calc,atoms,case,base/case['name'],identity,reference,np.asarray(protocol['qpoints']))
            outputs[case['name']]=arrays;receipts[case['name']]=dft.sha(base/case['name']/'completed.json')
            dft.dump(OUT/'status.json',dict(phase='model_forces',pid=os.getpid(),system=system,model=job['name'],finished_case=case['name'],at_utc=dft.now()))
        result=dict(system=system,job=job,numerical_gate=numerical_gate(outputs),reference=reference,
            case_receipts_sha256=receipts,protocol_sha256=dft.sha(OUT/'protocol.json'))
        target=base/'forces_completed.json'
        if target.exists() and dft.read(target)!=result:raise ValueError('Model force assessment changed')
        if not target.exists():dft.dump(target,result)
    finally:
        del calc,model;gc.collect();torch.cuda.empty_cache()
    return result


def run():
    import fcntl
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise ValueError('Exactly GPU 0 required')
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=dft.read(OUT/'protocol.json');verify(protocol)
        try:
            wait_processes([protocol['DFT_dispatch_dependency']],'waiting_for_DFT_registration')
            dispatch=dft.read(DISPATCH/'completed.json')
            if not dispatch['passed']:raise ValueError('DFT dispatch did not complete')
            dft_protocol=dft.read(dft.OUT/'protocol.json');dft.verify(dft_protocol)
            if dft_protocol['cases']!=protocol['cases'] or dft_protocol['qpoints']!=protocol['qpoints']:
                raise ValueError('DFT displacement/grid protocol differs')
            wait_processes(list(dft.read(dft.DEPENDENCY/'launch.json')['workers'].values()),'waiting_for_DFT_references')
            references={s:dft.audit_reference(s,dft_protocol) for s in SYSTEMS}
            # Audit timestamps describe replay time, never geometry identity.
            references={s:(value,{k:v for k,v in proof.items() if k!='at_utc'}) for s,(value,proof) in references.items()}
            wait_processes(protocol['gpu_dependencies'],'waiting_for_existing_GPU_workers')
            if not (MD_DISPATCH/'completed.json').exists():raise ValueError('GPU dispatcher exited incompletely')
            import evaluate_auxiliary_selection as selected
            for stage in selected.STAGES:selected.verify_stage(stage)
            selected_runs,selected_registration=selected.selected_runs(ROOT)
            if len(selected_runs)!=9:raise ValueError('All nine auxiliary-selected models required')
            jobs=model_jobs(protocol['primary_runs'],'primary')+model_jobs(selected_runs,'auxiliary_selection')
            if len(jobs)!=36:raise ValueError('Missing model or precision path')
            locked=dict(jobs=jobs,selected_registration=selected_registration,reference_sha256={s:p['selected_reference_sha256'] for s,(_,p) in references.items()})
            if (OUT/'locked_models.json').exists() and dft.read(OUT/'locked_models.json')!=locked:raise ValueError('Model/reference lock changed')
            if not (OUT/'locked_models.json').exists():dft.dump(OUT/'locked_models.json',locked)
            import torch
            torch.set_num_threads(2)
            summaries=[]
            for system,(value,proof) in references.items():
                atoms=dft.ref.from_record(value['structure'])
                for job in jobs:summaries.append(one_model(system,atoms,job,proof,protocol))
            wait_processes(list(dft.read(dft.OUT/'launch.json')['workers'].values()),'waiting_for_DFT_force_panels')
            comparisons=[]
            for system,(value,proof) in references.items():
                atoms=dft.ref.from_record(value['structure']);folder=dft.OUT/system
                complete=dft.read(folder/'completed.json');raw={}
                if complete['protocol_sha256']!=dft.sha(dft.OUT/'protocol.json'):
                    raise ValueError('DFT completion belongs to a different protocol')
                if set(complete['case_receipts_sha256'])!={c['name'] for c in protocol['cases']}:
                    raise ValueError('DFT case coverage is incomplete')
                for case in protocol['cases']:
                    receipt=folder/case['name']/'completed.json'
                    if not receipt.exists() or dft.sha(receipt)!=complete['case_receipts_sha256'][case['name']]:
                        raise ValueError('DFT case missing or changed; do not start a new SCF here')
                # Read-only replay verifies every raw SCF, geometry and array.
                for case in protocol['cases']:
                    raw[case['name']],_=dft.run_case(system,atoms,case,dft_protocol)
                gate=numerical_gate(raw)
                if gate['passed']!=complete['passed']:raise ValueError('DFT numerical gate changed')
                for row in [s for s in summaries if s['system']==system]:
                    base=OUT/(system+'__'+row['job']['name']);joint=gate['passed'] and row['numerical_gate']['passed']
                    result=dict(system=system,job=row['job'],jointly_converged=joint,DFT_gate=gate,model_gate=row['numerical_gate'],comparison=None)
                    if joint:result['comparison']=cases.compare_matched(base/'sc3_d00125',folder/'sc3_d00125',proof['selected_reference_sha256'])
                    result['model_force_completion_sha256']=dft.sha(base/'forces_completed.json')
                    target=base/'comparison.json'
                    if target.exists() and dft.read(target)!=result:raise ValueError('Matched comparison changed')
                    if not target.exists():dft.dump(target,result)
                    comparisons.append(result)
            verify(protocol)
            if len(comparisons)!=108:raise ValueError('Model/material coverage incomplete')
            final=dict(model_material_jobs=108,cases=648,
                jointly_converged=sum(r['jointly_converged'] for r in comparisons),results=comparisons,
                protocol_sha256=dft.sha(OUT/'protocol.json'),locked_models_sha256=dft.sha(OUT/'locked_models.json'))
            if (OUT/'completed.json').exists():
                old=dft.read(OUT/'completed.json');old.pop('at_utc')
                if old!=final:raise ValueError('Completed panel changed')
            else:dft.dump(OUT/'completed.json',dict(at_utc=dft.now(),**final))
            dft.dump(OUT/'status.json',dict(phase='complete',pid=os.getpid(),at_utc=dft.now()))
        except Exception as exc:
            dft.dump(OUT/'status.json',dict(phase='needs_diagnosis',pid=os.getpid(),at_utc=dft.now(),error=repr(exc)));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true');group.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.register:register()
    else:run()
