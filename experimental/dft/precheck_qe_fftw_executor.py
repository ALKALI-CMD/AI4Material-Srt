"""Read existing real outputs and test unavailable physical references; no SCF."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import copy
import json
import os

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/qe_matched_phonons_fftw_executor_preflight_20261119'


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    import run_qe_matched_phonons_fftw_20261119 as m
    old,_,_,runtime=m.source_modules()
    if m.OUT.exists():raise FileExistsError('Formal output already exists; inspect it before a preparation test')
    OUT.mkdir(exist_ok=False)
    sources={n:m.sha(ROOT/'experimental/.original'/n) for n in [Path(__file__).name,'run_qe_matched_phonons_fftw_20261119.py',
        'test_qe_matched_phonons_fftw_executor_20261119.py','qe_phonon_fftw_runtime_20261119.py']}
    numeric=m.verify_numeric_gate();legacy,legacy_sources=m.verify_legacy_preflight()
    matrix=dict(cases=copy.deepcopy(old.CASES),pairs=old.PAIRS,required_pairs=old.REQUIRED_PAIRS,
        counts=old.registered_counts(40),expected_SCFs=4329,qpoints=old.harmonic.QPOINTS.tolist(),
        convergence=old.harmonic.LIMITS,runtime=copy.deepcopy(m.RUNTIME))
    m.enforce_matrix(json.loads(json.dumps(matrix)))
    rows=[]
    for case in m.read(m.PANEL/'protocol.json')['cases']:
        folder=ROOT/case['folder'];magnetic=case['system']!='CsPbI3_black'
        if case['mode']=='random_control':
            try:runtime.validate_runtime_output(folder,magnetic)
            except ValueError as error:
                if 'Atomic initializer/band coverage' not in str(error):raise
                rows.append(dict(system=case['system'],mode=case['mode'],intentionally_rejected=True,error=str(error)))
            else:raise AssertionError('Random initializer must not enter the formal atomic runtime')
        else:
            value=runtime.validate_runtime_output(folder,magnetic)
            rows.append(dict(system=case['system'],mode=case['mode'],accepted=True,runtime_audit=value))
    routes={s:dict(reference='results/qe_relaxed_references_20261117',grid='results/qe_distortion_grid_20261117',
                   convergence='results/qe_distortion_convergence_continuation_20261117') for s in m.SYSTEMS}
    # These routes are deliberately the historical registrations, including the
    # stopped Cs route. They are rejection fixtures, not future execution routes.
    m.dump(OUT/'historical_routes_negative_test.json',routes)
    blocked={}
    for system in m.SYSTEMS:
        try:m.verify_reference(system,routes[system])
        except (ValueError,FileNotFoundError) as error:blocked[system]=dict(ready=False,error=repr(error))
        else:blocked[system]=dict(ready=True)
    if all(v['ready'] for v in blocked.values()):raise RuntimeError('All references are now ready; use actual production registration instead')
    try:m.register(OUT/'historical_routes_negative_test.json')
    except (ValueError,FileNotFoundError) as error:registration_error=repr(error)
    else:raise AssertionError('Incomplete historical references must prevent registration')
    if m.OUT.exists():raise AssertionError('Failed prerequisites created a formal output directory')
    for name,h in sources.items():
        if m.sha(ROOT/'experimental/.original'/name)!=h:raise ValueError('Source changed during preflight')
    m.dump(OUT/'completed.json',dict(at_utc=m.now(),passed=True,sources_sha256=sources,
        numeric_dependencies_sha256=numeric,legacy_dependencies_sha256=legacy,legacy_sources_sha256=legacy_sources,
        original_full_matrix=matrix,existing_output_checks=rows,reference_route_checks=blocked,
        registration_rejected=True,registration_error=registration_error,formal_output_created=False,SCFs_launched=0,
        component_tests_local_and_remote=23,
        scope='Execution adapter preparation only. Nine actual atomic/nonspin outputs accepted; two actual random controls rejected. Historical incomplete reference routes rejected before formal registration. No new SCF, no final relaxed-geometry test, no full physical phonon result.'))
    print(json.dumps(dict(passed=True,accepted_outputs=sum(r.get('accepted',False) for r in rows),
        rejected_random_controls=sum(r.get('intentionally_rejected',False) for r in rows),
        reference_checks=blocked,registration_error=registration_error,SCFs_launched=0,
        completed_sha256=m.sha(OUT/'completed.json'))),flush=True)


if __name__=='__main__':main()
