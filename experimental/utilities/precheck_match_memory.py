"""Input-only negative memory check; no formal phonon registration or SCF."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import copy
import json
import subprocess
import sys
from unittest.mock import patch
import run_qe_matched_phonons_fftw_v3_20261119 as executor
import qe_phonon_memory_screen_20261119 as memory

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/qe_matched_memory_preflight_20261119'


def main():
    import qe_distortion_convergence as core
    if OUT.exists():raise FileExistsError('Preflight already recorded')
    model_out=ROOT/'results/model_matched_phonons_fftw_20261119'
    if executor.OUT.exists() or model_out.exists():raise ValueError('Expected no formal DFT/model output')
    evidence=memory.load_evidence(ROOT);old,_,_,runtime=executor.source_modules()
    # h5py/platform may query `uname` on first import; finish library discovery
    # before prohibiting every subprocess in the numerical preflight itself.
    import phonopy
    references={s:dict(structure=evidence['fixtures'][s]['record']) for s in executor.SYSTEMS}
    levels={s:evidence['parent']['levels'][s]['base'] for s in executor.SYSTEMS}
    profiles=evidence['parent']['profiles'];rows=[];observed=memory.visible_memory()
    for system in executor.SYSTEMS:
        atoms=old.ref.from_record(references[system]['structure']);profile=profiles[system]
        metadata=executor.read(core.PSEUDO/('SSSP_1.3.0_'+profile['functional']+'_efficiency.json'))
        for case in old.CASES:
            supercell=atoms.repeat(case['repeats']);level=old.settings_for(levels[system],case)
            text,_,data=old.make_force_input(supercell,profile,level,OUT/'virtual'/system/case['name'],metadata,core.PSEUDO)
            text,data=runtime.adapt_input(text,data,profile['order']!='nonspin')
            rows.append(dict(case=case['name'],**memory.screen(memory.estimate_input(system,supercell,level,data,profile,text,evidence),observed)))
    if len(rows)!=18 or sum(not r['passed_negative_screen'] for r in rows)<12:
        raise ValueError('Expected known oversized registered fixture matrix')
    with patch.object(subprocess,'Popen',side_effect=AssertionError('This preflight cannot launch any process')):
        try:executor.screen_full_matrix(references,levels,profiles)
        except MemoryError as exc:capacity_rejection=repr(exc)
        else:raise ValueError('Known oversized input matrix unexpectedly admitted')
        routes=ROOT/'configs/matched_reference_routes_sr_k5_20261119.json'
        reference_results={}
        for system,route in executor.exact_routes(executor.read(routes)).items():
            try:executor.verify_reference(system,route)
            except (ValueError,FileNotFoundError) as exc:reference_results[system]=dict(ready=False,error=repr(exc))
            else:reference_results[system]=dict(ready=True)
        try:executor.register(routes)
        except (ValueError,FileNotFoundError,MemoryError) as exc:registration_rejection=repr(exc)
        else:raise ValueError('Incomplete production plan unexpectedly registered')
    if executor.OUT.exists() or model_out.exists() or OUT.exists():raise ValueError('Negative preflight created a formal/virtual output directory')
    result=dict(at_utc=executor.now(),passed=True,SCFs_launched=0,models_launched=0,
        expected_production_SCFs=4329,panels=rows,
        geometry_scope='Original cubic input fixtures only; actual relaxed references are not yet available. The production executor recomputes all estimates from its verified actual reference cells.',
        capacity_rejection=capacity_rejection,reference_results=reference_results,
        registration_rejection=registration_rejection,formal_outputs_absent=True,
        source_sha256={n:executor.sha(ROOT/'experimental/.original'/n) for n in [Path(__file__).name,
            'qe_phonon_memory_screen_20261119.py','test_qe_phonon_memory_screen_20261119.py',
            'run_qe_matched_phonons_fftw_v3_20261119.py','test_qe_matched_phonons_fftw_executor_v3_20261119.py',
            'evaluate_matched_models_fftw_v4_20261119.py','test_matched_models_fftw_v4_20261119.py']},
        dependencies_sha256=evidence['dependencies_sha256'],memory_policy=copy.deepcopy(memory.POLICY),
        scope=memory.SCOPE)
    OUT.mkdir();executor.dump(OUT/'completed.json',result)
    print(json.dumps(dict(passed=True,panels=len(rows),rejected_panels=sum(not r['passed_negative_screen'] for r in rows),
        references=reference_results,formal_outputs_absent=True,SCFs_launched=0,completed_sha256=executor.sha(OUT/'completed.json'))),flush=True)


if __name__=='__main__':main()
