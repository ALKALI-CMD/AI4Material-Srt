"""Exercise the new complete-matrix executors against actual current routes.

Only preparation evidence is written. No SCF, reference, phonon or model
evaluation may be started; an absent Sr reference must stop registration.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/qe_matched_sr_k5_routes_preflight_20261119'
CONFIG=ROOT/'configs/matched_reference_routes_sr_k5_20261119.json'
SOURCES=['run_qe_matched_phonons_fftw_v2_20261119.py',
    'test_qe_matched_phonons_fftw_executor_v2_20261119.py',
    'evaluate_matched_models_fftw_v3_20261119.py','test_matched_models_fftw_v3_20261119.py',
    'audit_matched_sr_k5_routes_20261119.py']
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    import run_qe_matched_phonons_fftw_v2_20261119 as executor
    import evaluate_matched_models_fftw_v3_20261119 as models
    import extend_sr_kmesh_20261119 as extension
    if OUT.exists():raise FileExistsError('Preserve the existing preparation')
    if executor.OUT.exists() or models.OUT.exists():raise ValueError('Inspect existing formal outputs first')
    raw=read(CONFIG);routes=executor.exact_routes(raw)
    if routes!=raw:raise ValueError('Normalized three-material routes required')
    historical=read(ROOT/'configs/matched_reference_routes_20261119.json')
    for s in ['LaMnO3','CsPbI3_black']:
        if routes[s]!=historical[s]:raise ValueError('Existing La/Cs routes must stay unchanged')
    if (ROOT/routes['SrMnO3']['reference']).exists():
        raise ValueError('Sr reference state changed; inspect it before capturing a missing-reference test')
    tests=subprocess.run([sys.executable,'-m','pytest','-q',
        str(ROOT/'experimental/.original'/SOURCES[1]),str(ROOT/'experimental/.original'/SOURCES[3])],
        cwd=ROOT,capture_output=True,text=True)
    if tests.returncode or '66 passed' not in tests.stdout:
        raise ValueError(tests.stdout+tests.stderr)
    route_checks=[]
    for system in ['SrMnO3','CsPbI3_black','LaMnO3','SrMnO3','LaMnO3']:
        route=routes[system];_,grid,reference,_=executor.bind_route(route)
        callback_module=grid.audit_dependency.__module__
        if system=='SrMnO3':
            expected='continue_sr_k5_grid_reference_20261119'
            protocol={'dependency_protocol_sha256':extension.sha(extension.OUT/'protocol.json')}
            handle=read(extension.OUT/'launch.json')
            if not extension.actual(handle):raise ValueError('Actual extension producer changed state')
            try:grid.audit_dependency(system,protocol)
            except ValueError as exc:
                if str(exc)!='Actual Sr convergence or extension producer is still live':raise
                gate=dict(accepted=False,reason=str(exc),actual_live_handle=handle)
            else:raise AssertionError('Live Sr producer was accepted')
        elif system=='CsPbI3_black':
            expected='qe_distortion_grid'
            protocol=read(grid.OUT/'protocol.json');grid.verify_registered(protocol);reference.verify(read(reference.OUT/'protocol.json'))
            proof=grid.audit_dependency(system,protocol)
            if not proof['passed'] or len(proof['dependency_receipts_sha256'])!=10:
                raise ValueError('Full Cs convergence replay failed')
            gate=dict(accepted=True,completed_raw_SCFs_replayed=10,proof=proof)
        else:
            expected='qe_distortion_grid'
            protocol=read(grid.OUT/'protocol.json');grid.verify_registered(protocol);reference.verify(read(reference.OUT/'protocol.json'))
            handle=read(grid.DEPENDENCY/'launch.json')[system]
            handle=dict(handle,start_ticks=3584680717)
            if not extension.actual(handle):raise ValueError('Actual La convergence producer changed state')
            try:grid.audit_dependency(system,protocol)
            except ValueError as exc:
                if str(exc)!='Parent exited without a complete convergence panel; retain for diagnosis':raise
                gate=dict(accepted=False,reason='No complete convergence panel; actual producer remains live',actual_live_handle=handle)
            else:raise AssertionError('Incomplete La panel was accepted')
        if callback_module!=expected:raise ValueError('An unrelated material inherited the Sr callback')
        route_checks.append(dict(system=system,route=route,callback_module=callback_module,convergence_gate=gate))
    reference_gates={}
    for system in executor.SYSTEMS:
        route=routes[system]
        try:executor.verify_reference(system,route)
        except FileNotFoundError as exc:
            if system!='SrMnO3' or Path(exc.filename)!=ROOT/route['reference']/'protocol.json':raise
            reference_gates[system]=dict(accepted=False,reason='Actual extended Sr reference is not registered')
        except ValueError as exc:
            if str(exc)!='Actual reference worker is still running: '+system:raise
            handle=read(ROOT/route['reference']/'launch.json')['workers'][system]
            if 'start_ticks' not in handle:
                if system!='LaMnO3':raise ValueError('Unrecognized legacy reference handle')
                handle=dict(handle,start_ticks=3586328023)
            if not extension.actual(handle):raise ValueError('Reference producer is not actually live')
            reference_gates[system]=dict(accepted=False,reason=str(exc),actual_live_handle=handle)
        else:raise AssertionError('An unfinished reference was accepted')
    try:executor.register(CONFIG)
    except FileNotFoundError as exc:
        if Path(exc.filename)!=ROOT/routes['SrMnO3']['reference']/'protocol.json':raise
        formal_gate=dict(rejected=True,reason='Actual Sr reference protocol absent after numerical and input prerequisites were checked')
    else:raise AssertionError('Formal registration unexpectedly succeeded')
    if executor.OUT.exists() or models.OUT.exists():raise AssertionError('Preparation created formal outputs')
    model_pre=read(models.PREFLIGHT/'completed.json')
    for name,digest in model_pre['sources_sha256'].items():
        if sha(ROOT/'experimental/.original'/name)!=digest:raise ValueError('Model preparation source changed')
    if (not model_pre['passed'] or model_pre['cases']!=648 or model_pre['model_precision_variants']!=36
            or model_pre['SCFs_launched']!=0 or model_pre['models_launched']!=0):
        raise ValueError('Full model preparation is required')
    old,_,_,_=executor.source_modules()
    if old.registered_counts(40)['SCFs_per_material']!=1443 or len(old.CASES)!=6 or len(old.harmonic.QPOINTS)!=64:
        raise ValueError('Original phonon matrix changed')
    OUT.mkdir();(OUT/'test_log.txt').write_text(tests.stdout+tests.stderr)
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),passed=True,
        configuration=str(CONFIG.relative_to(ROOT)),configuration_sha256=sha(CONFIG),
        sources_sha256={n:sha(ROOT/'experimental/.original'/n) for n in SOURCES},
        tests=66,test_log_sha256=sha(OUT/'test_log.txt'),route_checks=route_checks,
        reference_gates=reference_gates,formal_registration_gate=formal_gate,
        model_preflight_path=str(models.PREFLIGHT.relative_to(ROOT)),model_preflight_sha256=sha(models.PREFLIGHT/'completed.json'),
        full_matrix=dict(materials=3,DFT_SCFs=4329,cases_per_material=6,qpoints=64,
                         model_precision_variants=36,model_material_jobs=108,model_cases=648),
        formal_registration_created=False,SCFs_launched=0,models_launched=0,
        scope='Actual route switching, ten completed Cs SCFs replayed, and rejection of unfinished references. Sr convergence and all relaxed references remain incomplete; full phonons still require verified resources.')
    (OUT/'completed.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['at_utc','passed','tests','full_matrix','formal_registration_created','SCFs_launched','models_launched']}))


if __name__=='__main__':main()
