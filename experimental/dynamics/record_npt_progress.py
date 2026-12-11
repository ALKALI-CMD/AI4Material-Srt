"""Update the research checkpoint and first-plateau figure from actual outputs."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import datetime
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from evaluate_bounded_test import read,sha,dump
from record_physics_progress_20261117 import main as physics_progress,process

ROOT=Path(__file__).resolve().parents[2]
MD=ROOT/'results/npt_heating_cooling_20261117'
OBS=ROOT/'results/npt_observables_20261117'
EVIDENCE=ROOT/'results/bounded_evidence_20261116'
PRECISION=ROOT/'results/chgnet_phonon_precision_diagnostic_20261117'
AUXILIARY=ROOT/'results/auxiliary_weight_study_20261117'
LARGE_PRECISION=ROOT/'results/chgnet_large_cell_float64_20261117'
DFT_GRID=ROOT/'results/qe_distortion_grid_20261117'
EXTERNAL_ATTR=ROOT/'results/attribution_external_panel_20261117'
NPT_DISPATCH=ROOT/'results/npt_remaining_dispatch_20261117'
AUXILIARY_EVAL=ROOT/'results/auxiliary_selection_evaluation_20261117'
DFT_RELAX=ROOT/'results/qe_relaxed_references_20261117'
FULL_PRECISION=ROOT/'results/chgnet_precision_full_snapshot_20261117'
MATCHED_PHONONS=ROOT/'results/qe_matched_phonons_20261117'
PHONON_IO=ROOT/'results/qe_phonon_io_preflight_20261117'
PHONON_DISPATCH=ROOT/'results/qe_matched_phonon_dispatch_20261117'
PHONON_IO_LEGACY=PHONON_IO
PHONON_DISPATCH_LEGACY=PHONON_DISPATCH
if (ROOT/'results/qe_matched_phonon_dispatch_v2_20261117').exists():
    PHONON_IO=ROOT/'results/qe_phonon_io_preflight_v2_20261117'
    PHONON_DISPATCH=ROOT/'results/qe_matched_phonon_dispatch_v2_20261117'
MODEL_MATCHED=ROOT/'results/model_matched_phonons_20261117'
PHONON_IO_REPEAT=ROOT/'results/qe_phonon_io_preflight_v3_20261117'


def main():
    physics_progress()
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    protocol=read(MD/'protocol.json')
    jobs=[]
    for receipt_file in sorted(MD.glob('*launch*.json')):
        receipt=read(receipt_file)
        for worker in receipt['workers']:
            command=worker['command'];tier=command[command.index('--tier')+1]
            state=MD/(tier+'__'+worker['system']+'_status.json')
            jobs.append(dict(experiment='NPT heating/cooling',tier=tier,system=worker['system'],
                             **process(worker),status=read(state) if state.exists() else None))
    completed_stages=[]
    for path in MD.glob('*/stage_*/completed.json'):
        row=read(path)
        if sha(path.parent/'manifest.json')!=row['manifest_sha256']:raise ValueError('Stage manifest changed')
        completed_stages.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),
                                      numerical_check=row['numerical_energy_check_passed']))
    completed_cycles=list(MD.glob('*/completed.json'))
    failed=list(MD.glob('*/failed.json'))
    observed=list(OBS.glob('*/stage_*/completed.json'))
    audit=read(MD/'independent_trajectory_audit.json')
    dtype_audit_path=MD/'independent_trajectory_dtype_audit.json'
    dtype_audit=read(dtype_audit_path) if dtype_audit_path.exists() else None
    if dtype_audit is not None:
        if dtype_audit['protocol_sha256']!=sha(MD/'protocol.json'):
            raise ValueError('Dtype-aware audit used a different NPT protocol')
        for field,source in [('script_sha256','experimental/dynamics/audit_npt_dtype_aware.py'),
                             ('stress_arithmetic_sha256','experimental/dynamics/npt_stress_arithmetic.py'),
                             ('original_failure_sha256','results/npt_heating_cooling_20261117/independent_trajectory_audit_float32_failure_20261117.json')]:
            if dtype_audit[field]!=sha(ROOT/source):raise ValueError('Dtype audit source changed: '+source)
        for row in dtype_audit['results']:
            stages=list((MD/row['job']).glob(f"stage_{row['stage']:02d}_*/completed.json"))
            if len(stages)!=1 or sha(stages[0])!=row['source_completion_sha256']:
                raise ValueError('Dtype audit completion receipt changed')
    progress=dict(updated_at_utc=now,goal_complete=False,registered_cycles=len(protocol['jobs']),
       registered_stages=sum(len(j['stages']) for j in protocol['jobs']),registered_tiers=protocol['tiers'],
       completed_cycles=len(completed_cycles),completed_stages=len(completed_stages),
       numerical_checks_passed=sum(v['numerical_check'] for v in completed_stages),
       failed_cycles=[str(p.relative_to(ROOT)) for p in failed],
       analyzed_stages=len(observed),independently_audited_stages=audit['stages_audited'],
       independent_audit_failures=audit['failures'],observed_jobs=jobs,
       completed_stage_receipts=completed_stages,protocol_sha256=sha(MD/'protocol.json'),
       notes=['Full-cell MTK NPT at zero external pressure; time step 1 fs; no symmetry constraints.',
              'Initial 5 ps dwell: first 2 ps excluded, then 3 ps sampled. Registered 10 ps dwell and even-size comparisons are separate trajectories.',
              'All 20 models in the initial three-material panel; three velocity seeds for frozen/EFS/auxiliary/fusion comparisons. No trained weights or selection changed.',
              'Completed numerical integration is not proof of equilibrium, size convergence, a phase transition, or Tc.'])
    if dtype_audit is not None:
        progress['dtype_aware_audit']=dict(path=str(dtype_audit_path.relative_to(ROOT)),
            sha256=sha(dtype_audit_path),checked_at_utc=dtype_audit['checked_at_utc'],
            attempted_stages=dtype_audit['attempted_stages'],passed=dtype_audit['passed'],
            failures=dtype_audit['failures'],all_present_stages_passed=dtype_audit['all_present_stages_passed'])
        progress['notes'].append('The original strict-float64 audit and its float32 failures remain preserved. The separate dtype-aware audit verifies exact admissible float32 arithmetic without changing trajectories or float64 tolerances; its coverage is its recorded snapshot, not every subsequently completed stage.')
    dump(ROOT/'results/npt_progress_20261117.json',progress)
    cp=ROOT/'results/project_checkpoint_20261116.json';checkpoint=read(cp)
    checkpoint.update(updated_at_utc=now,goal_complete=False,npt_progress_path='results/npt_progress_20261117.json')
    checkpoint['active_jobs']=[v for v in checkpoint['active_jobs'] if v['experiment']!='NPT heating/cooling']+[j for j in jobs if j['live']]
    checkpoint['completed'].update(NPT_completed_stages=len(completed_stages),NPT_completed_cycles=len(completed_cycles),
                                  NPT_analyzed_stages=len(observed),NPT_audited_stages=audit['stages_audited'])
    if dtype_audit is not None:
        checkpoint['completed']['NPT_dtype_audited_stages']=dtype_audit['passed']
        checkpoint['NPT_dtype_aware_audit']=progress['dtype_aware_audit']
        checkpoint['runtime_notes']['NPT_stress_audit']='Original 1e-10 float64 stress reconstruction failures are preserved. Separate IEEE dtype-aware reconstruction checks the actual float32 divide/add/divide and pressure trace exactly, keeping every other original audit and the float64 tolerance unchanged. Three tests cover actual ASE arithmetic and reject wrong sign, units, stress and pressure. No sampling or DFT validation is implied.'
    if (PRECISION/'launch.json').exists():
        precision_job=dict(experiment='CHGNet phonon precision diagnosis',
            **process(read(PRECISION/'launch.json')),status=read(PRECISION/'status.json'))
        if precision_job['live']:checkpoint['active_jobs'].append(precision_job)
        checkpoint['completed']['CHGNet_precision_diagnostic_cases']=len(list(PRECISION.glob('*/*/completed.json')))
        preflight=read(ROOT/'results/chgnet_float64_preflight_20261117/completed.json')
        checkpoint['completed']['CHGNet_float64_preflight_passed']=preflight['passed']
        checkpoint['runtime_notes']['CHGNet_precision']='Native float32 default/deterministic, validated float64 first-derivative forces, and native float64 spectral control. 32 registered small-cell cases; not a substitute for large-cell or independent DFT convergence. Initial float32 adapter preflight failure retained.'
    follow=ROOT/'results/equilibrium_phonon_convergence_followup_20261117'
    checkpoint['phonon_followup_model_checks']=[dict(job=v.parent.name,passed=read(v)['passed'],source_sha256=sha(v))
                                               for v in sorted(follow.glob('*/completed.json'))]
    auxiliary_gap='Complete a separately registered validation-only auxiliary-loss-weight comparison; primary magnetic weight was fixed at 0.1. Preserve the original tested study and disclose that follow-up is after the original test was observed.'
    if auxiliary_gap not in checkpoint['remaining']:checkpoint['remaining'].append(auxiliary_gap)
    if (AUXILIARY/'launch.json').exists():
        aux_job=dict(experiment='Validation-only auxiliary weight study',
            **process(read(AUXILIARY/'launch.json')),status=read(AUXILIARY/'status.json'))
        if aux_job['live']:checkpoint['active_jobs'].append(aux_job)
        verified=[read(p) for p in (AUXILIARY/'verified').glob('*.json')]
        children=[]
        for path in sorted((AUXILIARY/'jobs').glob('*.json')):
            row=read(path)
            if 'command' in row:
                children.append(dict(key=row['key'],**process(row)))
        checkpoint['auxiliary_weight_followup']=dict(protocol_sha256=sha(AUXILIARY/'protocol.json'),
            status=aux_job['status'],verified_records=len(verified),
            verified_new_runs=sum(not v['reused_primary'] for v in verified),
            verified_reused_runs=sum(v['reused_primary'] for v in verified),children=children,
            original_primary_test_already_observed=True,test_predictions_made=False)
        if (AUXILIARY/'zero_weight_equivalence_audit.json').exists():
            zero=read(AUXILIARY/'zero_weight_equivalence_audit.json')
            checkpoint['auxiliary_weight_followup']['zero_weight_audit']=dict(
                sha256=sha(AUXILIARY/'zero_weight_equivalence_audit.json'),comparisons=len(zero['comparisons']),
                maximum_epoch20_backbone_difference=max(v['maximum_backbone_tensor_difference'] for v in zero['comparisons']))
        checkpoint['runtime_notes']['auxiliary_weight']='results/auxiliary_weight_study_20261117/: five weights (0/.001/.01/.1/1), two LRs, three variants, fixed 20 epochs/5200 updates. Six exact prior grid points reused after checkpoint/provenance audit. Complete grid required before validation-only selection and seeds 29/43. Expanded tuning budget disclosed separately from the primary study.'
        evaluation_gap='After the auxiliary-weight selection is locked, independently replay and evaluate any newly selected configurations and extend relevant attribution/physical comparisons; old 0.1-weight results do not validate different new weights.'
        if evaluation_gap not in checkpoint['remaining']:checkpoint['remaining'].append(evaluation_gap)
    if (LARGE_PRECISION/'launch.json').exists():
        large_job=dict(experiment='CHGNet large-cell float64 follow-up',
            **process(read(LARGE_PRECISION/'launch.json')),status=read(LARGE_PRECISION/'status.json'))
        if large_job['live']:checkpoint['active_jobs'].append(large_job)
        checkpoint['large_cell_precision']=dict(protocol_sha256=sha(LARGE_PRECISION/'protocol.json'),
            registered_cases=40,completed_cases=len(list(LARGE_PRECISION.glob('*/*/completed.json'))),
            status=large_job['status'])
        checkpoint['runtime_notes']['large_cell_precision']='40 separate float64 cases for all eight primary CHGNet failures. Same weights and relaxed cells, 3^3/4^3/5^3 repeats, 0.0003125/0.00015625 A at largest size, unchanged thresholds. Requires full native-double force-array parity for both oxides, complete 32-case diagnosis and exited 49-case legacy worker before large allocation. Original failures retained.'
    if (DFT_GRID/'launch.json').exists():
        grid_protocol=read(DFT_GRID/'protocol.json')
        grid_workers=[]
        for system,receipt in read(DFT_GRID/'launch.json')['workers'].items():
            status_path=DFT_GRID/system/'status.json'
            worker=dict(experiment='Independent DFT distortion grid',system=system,
                **process(receipt),status=read(status_path) if status_path.exists() else None)
            grid_workers.append(worker)
            if worker['live']:checkpoint['active_jobs'].append(worker)
        checkpoint['independent_DFT_grid']=dict(protocol_sha256=sha(DFT_GRID/'protocol.json'),
            unique_structures=sum(len(jobs) for jobs in grid_protocol['jobs'].values()),
            mode_points=sum(len(j['aliases']) for jobs in grid_protocol['jobs'].values() for j in jobs),
            reusable_sentinels=sum('reuse_convergence_key' in j for jobs in grid_protocol['jobs'].values() for j in jobs),
            completed_structures=len(list(DFT_GRID.glob('*/*/completed.json'))),workers=grid_workers)
        checkpoint['runtime_notes']['independent_DFT_grid']='All four previously registered modes and five signed amplitudes for all three materials: 60 points, 51 exact unique structures, six highest-setting sentinels reused only after independent replay. Each material waits for its actual convergence worker to exit and independently audits all ten SCFs and final cutoff/kmesh E/F/S plus relative-energy gates. Four grid-coverage, convergence and actual-process tests passed. No threshold changes, new SCF starts before the gate, model selection, or symmetry reduction of nonzero amplitudes.'
    sampling_snapshots=sorted((ROOT/'results').glob('npt_sampling_snapshot_*/manifest.json'))
    if sampling_snapshots:
        latest=sampling_snapshots[-1].parent;sampling=read(latest/'summary.json')
        checkpoint['NPT_sampling_snapshot']=dict(path=str(latest.relative_to(ROOT)),
            manifest_sha256=sha(latest/'manifest.json'),archive_sha256=sha(latest.with_suffix('.zip')),
            analyzed_stages=sampling['analyzed_stages'],preliminary_passed_stages=sampling['preliminary_passed_stages'],
            numerically_audited_stages=sampling['numerically_audited_stages'],
            scope=sampling['interpretation'])
    if (DFT_RELAX/'launch.json').exists():
        relaxed_protocol=read(DFT_RELAX/'protocol.json');relaxed_workers=[]
        for system,receipt in read(DFT_RELAX/'launch.json')['workers'].items():
            status_path=DFT_RELAX/system/'status.json'
            worker=dict(experiment='Independent DFT relaxed references',system=system,
                **process(receipt),status=read(status_path) if status_path.exists() else None)
            relaxed_workers.append(worker)
            if worker['live']:checkpoint['active_jobs'].append(worker)
        checkpoint['independent_DFT_relaxed_references']=dict(protocol_sha256=sha(DFT_RELAX/'protocol.json'),
            registered_materials=len(relaxed_protocol['profiles']),registered_starts=6,
            input_roundtrip_cases=len(read(DFT_RELAX/'input_roundtrip_audit.json')['cases']),
            actual_SCF_replay_materials=len(read(ROOT/'results/qe_relaxed_reference_preflight_20261117.json')['actual_SCF_replays']),
            completed_materials=[p.parent.name for p in DFT_RELAX.glob('*/completed.json')],workers=relaxed_workers,
            phonon_route=relaxed_protocol['phonon_route'],scope=relaxed_protocol['scope'])
        checkpoint['runtime_notes']['independent_DFT_relaxation']='Three material workers await their actual complete signed-grid dependencies. Six BFGS starts: minimum grid energy and fixed rattled cubic per material. Full cell at zero pressure; atom/spin identities persist through motion. Explicit BFGS plus XML ionic/electronic convergence and fresh XML/text/ASE E/F/S audits required. Both starts must pass before selection; selected reference additionally checked at +20% cutoffs and 5x5x5 k mesh. Physical force/stress limits remain 0.002 eV/A and 0.02 GPa. Failed starts are retained, never dropped.'
        gap='Finish independent DFT relaxed references and finite-displacement phonons with unchanged ortho-atomic Hubbard projectors, matched geometry/settings, displacement and supercell convergence, and mode/eigenvector comparisons. QE 7.5 PH rejects these projectors; do not switch them silently.'
        if gap not in checkpoint['remaining']:checkpoint['remaining'].append(gap)
    if (PHONON_DISPATCH/'launch.json').exists():
        dispatch=read(PHONON_DISPATCH/'protocol.json');queue_jobs=[]
        for name,folder,receipt_name in [('DFT phonon output validation',PHONON_IO,'launch.json' if PHONON_IO!=PHONON_IO_LEGACY else 'schema_fix_resume_launch.json'),
                                        ('DFT matched phonon dispatch',PHONON_DISPATCH,'launch.json')]:
            job=dict(experiment=name,**process(read(folder/receipt_name)),status=read(folder/'status.json') if (folder/'status.json').exists() else None)
            queue_jobs.append(job)
            if job['live']:checkpoint['active_jobs'].append(job)
        checkpoint['matched_phonon_dispatch']=dict(protocol_sha256=sha(PHONON_DISPATCH/'protocol.json'),
            workers=queue_jobs,action=dispatch['action'],actual_IO_completed=(PHONON_IO/'completed.json').exists(),
            phonon_panel_registered=(MATCHED_PHONONS/'protocol.json').exists(),
            model_matched_case_core='experimental/phonons/match_model_phonon_case.py: three CPU fixture tests pass for interrupted force recovery, source/mass/hash rejection and complex mode-subspace parity. Full primary/selected-model inference dispatch is still required.')
    if (MODEL_MATCHED/'launch.json').exists():
        model_protocol=read(MODEL_MATCHED/'protocol.json')
        model_job=dict(experiment='Models matched to independent DFT phonons',**process(read(MODEL_MATCHED/'launch.json')),
            status=read(MODEL_MATCHED/'status.json') if (MODEL_MATCHED/'status.json').exists() else None)
        if model_job['live']:checkpoint['active_jobs'].append(model_job)
        checkpoint['model_matched_phonons']=dict(protocol_sha256=sha(MODEL_MATCHED/'protocol.json'),
            registered_cases=model_protocol['expected_cases'],model_material_jobs=model_protocol['expected_model_material_jobs'],
            completed_force_panels=len(list(MODEL_MATCHED.glob('*/forces_completed.json'))),
            completed_comparisons=len(list(MODEL_MATCHED.glob('*/comparison.json'))),worker=model_job,
            actual_GPU_preflight=read(ROOT/'results/model_runtime_interface_equivalence_20261117.json'),
            scope=model_protocol['limits'])
        checkpoint['matched_phonon_dispatch']['model_matched_case_core']='Full 648-case model panel is registered separately; all 20 primary and nine locked-selected models plus seven CHGNet float64 diagnostics, with unchanged DFT geometry/masses/displacements/q points. No model phonon results yet implied by registration.'
        checkpoint['matched_phonon_dispatch']['legacy_IO_failure']=dict(path=str(PHONON_IO_LEGACY.relative_to(ROOT)),
            cause='Ten-atom Sr fixture used translations incompatible with G-AFM; electronically converged but total moment -2 muB failed unchanged magnetic gate. Raw failure and stopped dispatcher retained. New v2 uses a commensurate FCC magnetic cell and translationally paired oxygen displacements; actual v2 SCFs pending.')
    if (PHONON_IO_REPEAT/'launch.json').exists():
        repeat_job=dict(experiment='Single-thread DFT output-mode repeat control',
            **process(read(PHONON_IO_REPEAT/'launch.json')),
            status=read(PHONON_IO_REPEAT/'status.json') if (PHONON_IO_REPEAT/'status.json').exists() else None)
        if repeat_job['live']:checkpoint['active_jobs'].append(repeat_job)
        checkpoint['matched_phonon_dispatch']['IO_repeat_control']=dict(worker=repeat_job,
            completed_SCFS=len(list(PHONON_IO_REPEAT.glob('*/*/completed.json'))),
            total_SCFS=9,unchanged_absolute_limit=1e-7,
            prior_failure=read(PHONON_IO/'failure_diagnosis.json') if (PHONON_IO/'failure_diagnosis.json').exists() else None,
            scope='One-thread low/low-repeat/minimal controls; earlier v2 output-mode and model dispatch workers exited before any production phonon result. Explicit recovery/versioning required after this diagnostic passes.')
    if (MATCHED_PHONONS/'launch.json').exists():
        matched=read(MATCHED_PHONONS/'protocol.json');workers=[]
        for system,receipt in read(MATCHED_PHONONS/'launch.json')['workers'].items():
            status_path=MATCHED_PHONONS/system/'status.json'
            worker=dict(experiment='Matched independent DFT phonons',system=system,
                **process(receipt),status=read(status_path) if status_path.exists() else None)
            workers.append(worker)
            if worker['live']:checkpoint['active_jobs'].append(worker)
        checkpoint['matched_DFT_phonons']=dict(protocol_sha256=sha(MATCHED_PHONONS/'protocol.json'),
            registered_counts=matched['counts'],workers=workers,
            completed_SCFs=len(list(MATCHED_PHONONS.glob('*/scfs/*/completed.json'))),
            completed_cases=len(list(MATCHED_PHONONS.glob('*/sc*/completed.json'))),
            completed_materials=[dict(system=p.parent.name,passed=read(p)['passed']) for p in MATCHED_PHONONS.glob('*/completed.json')],
            source_preflight_sha256=matched['preflight_sha256'],scope=matched['scope'])
        if (PHONON_IO/'completed.json').exists():
            checkpoint['matched_DFT_phonons']['actual_IO_validation']=dict(path=str(PHONON_IO.relative_to(ROOT)),
                sha256=sha(PHONON_IO/'completed.json'),passed=read(PHONON_IO/'completed.json')['passed'])
        checkpoint['runtime_notes']['matched_DFT_phonons']='Three independently gated material workers; six size/displacement cases per material, 240 signed Cartesian displacements per case and three shared baselines: 4329 unique SCFs total. Original 40-atom magnetic reference, no spatial-symmetry reduction, identical masses and 64 q points. Supercell repeats 1/2/3 pair with k meshes 6/3/2. All reference workers must actually exit; fresh reference audits and stationary supercell baselines required. At most one 8-thread CPU SCF, no GPU. Model evaluations at the same DFT geometries remain separately required.'
    if (FULL_PRECISION/'manifest.json').exists() and FULL_PRECISION.with_suffix('.zip').exists():
        full=read(FULL_PRECISION/'summary.json')
        checkpoint['CHGNet_full_precision_delivery']=dict(path=str(FULL_PRECISION.relative_to(ROOT)),
            manifest_sha256=sha(FULL_PRECISION/'manifest.json'),archive_sha256=sha(FULL_PRECISION.with_suffix('.zip')),
            completed_cases=len(full['cases']),checked_force_arrays=full['checked_force_arrays'],
            final_displacement_comparisons=[r for r in full['displacement_comparisons'] if r['right_A']==.0003125],
            native_force_array_parity=full['full_native_force_array_parity'],scope=full['scope'])
        checkpoint['runtime_notes']['CHGNet_precision_complete']='All 32 small-cell cases completed, with 7712 raw force arrays audited and archived. Full 241-array native/optimized float64 controls pass for each oxide (maximum differences Sr 1.84e-14, La 8.03e-14 eV/A). At the finest displacement halving, float64 Sr passes 0.02/0.005 THz limits; La remains at 0.06575/0.01986 THz and fails. Do not generalize the Sr result to La or to large supercells.'
    if (EXTERNAL_ATTR/'launch.json').exists():
        attr_protocol=read(EXTERNAL_ATTR/'protocol.json')
        attr_job=dict(experiment='External-geometry attribution panel',
            **process(read(EXTERNAL_ATTR/'launch.json')),status=read(EXTERNAL_ATTR/'status.json'))
        if attr_job['live']:checkpoint['active_jobs'].append(attr_job)
        attr_cases=[read(p) for p in sorted((EXTERNAL_ATTR/'cases').glob('*.json'))]
        if any(v['protocol_sha256']!=sha(EXTERNAL_ATTR/'protocol.json') for v in attr_cases):
            raise ValueError('External attribution results have a different protocol')
        checkpoint['external_attribution_panel']=dict(protocol_sha256=sha(EXTERNAL_ATTR/'protocol.json'),
            source_structures=len(attr_protocol['panel']),models=len(attr_protocol['runs']),
            registered_cases=len(attr_protocol['panel'])*len(attr_protocol['runs']),completed_cases=len(attr_cases),
            integral_passed=sum(v['integral_pass'] for v in attr_cases),
            channel_sum_passed=sum(v['channel_sum_pass'] for v in attr_cases),
            derivatives_passed=sum(v['derivatives']['passed'] for v in attr_cases),
            symmetry_passed=sum(v['symmetry']['passed'] for v in attr_cases),
            status=attr_job['status'],scientific_limit=attr_protocol['scientific_limit'])
        checkpoint['runtime_notes']['external_attribution']='Separate 672-case follow-up on 42 external source structures and all 16 locked primary MACE weights. Metadata/volume selection only; 12 Sr, 12 La, 18 Cs. Adds every-edge rotation/translation/permutation checks with periodic identity alignment. Original integration/channel/derivative/random/nearest/bottom controls retained. Source frames and model combinations are not independent statistical samples; fixed-0.1 weights only; prior external prediction results already observed.'
        attr_gap='Finish the registered external-geometry attribution matrix and report structure/material/stratum-level comparisons and numerical/symmetry failures without treating model combinations as independent samples.'
        if attr_gap not in checkpoint['remaining']:checkpoint['remaining'].append(attr_gap)
    if (NPT_DISPATCH/'launch.json').exists():
        dispatch_protocol=read(NPT_DISPATCH/'protocol.json')
        dispatch_job=dict(experiment='Remaining registered NPT tiers',
            **process(read(NPT_DISPATCH/'launch.json')),status=read(NPT_DISPATCH/'status.json'))
        if dispatch_job['live']:checkpoint['active_jobs'].append(dispatch_job)
        checkpoint['NPT_remaining_dispatch']=dict(protocol_sha256=sha(NPT_DISPATCH/'protocol.json'),
            groups=len(dispatch_protocol['groups']),cycles=sum(len(g['job_keys']) for g in dispatch_protocol['groups']),
            stages=sum(g['stages'] for g in dispatch_protocol['groups']),status=dispatch_job['status'],
            scope=dispatch_protocol['scope'])
        checkpoint['runtime_notes']['NPT_remaining_dispatch']='All 91 previously unlaunched cycles (637 plateaus) are scheduled in eight tier/system groups. One new GPU worker at a time after all nine current GPU worker handles exit with complete registered coverage; native large-cell MD requires 68000 MiB free before launch. Only scheduling changes. Cycle failures remain explicit terminal records; interrupted workers are never automatically restarted.'
    if (AUXILIARY_EVAL/'launch.json').exists():
        evaluation_protocol=read(AUXILIARY_EVAL/'protocol.json')
        evaluation_job=dict(experiment='Post-selection auxiliary-weight evaluation',
            **process(read(AUXILIARY_EVAL/'launch.json')),status=read(AUXILIARY_EVAL/'status.json'))
        if evaluation_job['live']:checkpoint['active_jobs'].append(evaluation_job)
        checkpoint['auxiliary_selection_evaluation']=dict(protocol_sha256=sha(AUXILIARY_EVAL/'protocol.json'),
            selected_models=evaluation_protocol['selected_models'],external_frozen_controls=evaluation_protocol['external_frozen_controls'],
            source_structures_per_model=evaluation_protocol['expected_structures_per_model'],
            selection_locked=(AUXILIARY_EVAL/'selected_runs.json').exists(),
            completed_stages=[n for n in evaluation_protocol['stages'] if (AUXILIARY_EVAL/n/'completed.json').exists()],
            status=evaluation_job['status'],interpretation=evaluation_protocol['interpretation'],
            remaining_physical_scope=evaluation_protocol['remaining_physical_scope'])
        checkpoint['runtime_notes']['auxiliary_selection_evaluation']='Registered before auxiliary-weight selection finishes. Wait for the actual training worker to exit with all 30 candidates and six replications, freeze all nine selected checkpoints, replay 51 validation frames with original tolerances, then evaluate 30 test frames and all 529 Cs/4914 La/66 Sr external frames. Reuse unchanged primary evaluators with an explicit selected-model provider; add frozen controls, preserve failures and exact coverage. No test-based reselection; new configurations still require separate attribution and physical validation.'
    sr_snapshot=ROOT/'results/chgnet_precision_sr_snapshot_20261117'
    if (sr_snapshot/'manifest.json').exists():
        checkpoint['Sr_precision_delivery']=dict(path=str(sr_snapshot.relative_to(ROOT)),
            manifest_sha256=sha(sr_snapshot/'manifest.json'),archive_sha256=sha(sr_snapshot.with_suffix('.tar.gz')),
            complete_Sr_cases=16,large_cell_convergence_complete=False)
    report=ROOT/'report/archive/atomlens_stage_report_20261117/report_manifest.json'
    if report.exists():
        checkpoint['interim_report']=dict(path=str(report.parent.relative_to(ROOT)),manifest_sha256=sha(report),final_report=False)
    checkpoint['next_action']='Finish the actual single-thread low/low-repeat/minimal SCF control with unchanged parity limits, then explicitly recover/version the stopped DFT dispatch and 648-case model panel against the successful evidence; do not restart dead original handles or replace failed comparisons. Continue registered NPT cycles and seed/size/dwell comparisons, audit newly completed stages and geometry preserving original failures. Continue the independent DFT signed grid and six queued relaxed-reference starts without changing Hubbard projectors. Finish large-cell precision checks and validation-only auxiliary-weight training; evaluate changed selected configurations separately after selection is locked. The interim report does not complete final validation.'
    checkpoint['runtime_notes']['NPT']='results/npt_heating_cooling_20261117/protocol.json; 156 registered cycles, 1092 plateaus. Exact MTK checkpoint recovery. Analysis and numeric integration have separate completion/adequacy flags.'
    dump(cp,checkpoint)
    physical=ROOT/'results/physical_progress_20261117.json';p=read(physical)
    p['notes'][0]='All 180 NVE checks passed; NPT is now running. See results/npt_progress_20261117.json for live jobs and completed/adequate sampling separately.'
    p['npt_progress_path']='results/npt_progress_20261117.json';p['remaining']=checkpoint['remaining'];dump(physical,p)

    initial=[]
    fig,axes=plt.subplots(2,3,figsize=(12,6.3),sharex=True)
    for column,system in enumerate(['SrMnO3','LaMnO3','CsPbI3_black']):
        key='pilot__'+system+'__frozen_mace__v37';folder=MD/key/'stage_00_heating_300K';geo=OBS/key/folder.name
        if not (folder/'completed.json').exists() or not (geo/'completed.json').exists():continue
        result=read(folder/'completed.json');geometry=read(geo/'completed.json');manifest=read(folder/'manifest.json')
        t=[];temperature=[]
        for entry in manifest['chunks']:
            with np.load(folder/entry['file'],allow_pickle=False) as chunk:
                t.extend(chunk['time_ps'].tolist());temperature.extend(chunk['temperature_K_dof3N'].tolist())
        rows=[json.loads(line) for line in (geo/'geometry.jsonl').read_text().splitlines()]
        axes[0,column].plot(t,temperature,lw=.8,color='#336f9c')
        axes[0,column].axhline(300,color='#9c4e25',lw=1,ls='--')
        axes[0,column].set_title(system.replace('_black',' (black)'),fontsize=12)
        axes[1,column].plot([v['time_ps'] for v in rows],[v.get('mean_rotation_magnitude_degrees',np.nan) for v in rows],lw=.9,color='#287c66')
        n=geometry['series']['mean_rotation_magnitude_degrees'].get('effective_samples')
        text='n_eff unavailable' if n is None else f'Production rotation n_eff = {n:.1f}'
        axes[1,column].text(.04,.04,text,transform=axes[1,column].transAxes,fontsize=9)
        for row in range(2):
            axes[row,column].axvspan(0,2,color='#666666',alpha=.13)
            axes[row,column].grid(alpha=.2);axes[row,column].spines[['top','right']].set_visible(False)
        axes[1,column].set_xlabel('Time in first plateau (ps)')
        initial.append(dict(system=system,model='frozen_mace',velocity_seed=37,
              mean_temperature_K=result['statistics']['temperature_K_dof3N']['mean'],
              extended_energy_range_meV_per_atom=1000*result['extended_energy_range_eV_per_atom'],
              rotation_effective_samples=n,preliminary_sampling_checks=geometry['preliminary_sampling_checks_passed'],
              failed_sampling_checks=[k for k,v in geometry['checks'].items() if not v],
              source_completion_sha256=sha(folder/'completed.json'),geometry_completion_sha256=sha(geo/'completed.json')))
    axes[0,0].set_ylabel('Temperature (K; ASE 3N DOF)')
    axes[1,0].set_ylabel('Mean local octahedron rotation (degrees)')
    fig.suptitle('Initial 300 K NPT diagnostics | frozen MACE | 2 x 2 x 2 repeats',fontsize=14)
    fig.text(.5,.01,'Shaded: excluded 2 ps. Production: 3 ps. Local rotation magnitude is not a phase label; size and duration checks remain.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.94));fig.savefig(EVIDENCE/'npt_initial_300K.png',dpi=180);plt.close(fig)
    dump(EVIDENCE/'npt_initial_300K_summary.json',dict(cases=initial,created_at_utc=now,
        protocol_sha256=sha(MD/'protocol.json'),independent_audit_sha256=sha(MD/'independent_trajectory_audit.json'),
        interpretation='First frozen-MACE plateau only. Means are descriptive, sampling checks are preliminary, and no phase-transition or Tc claim is made.'))
    doc=ROOT/'report/notes/训练与归因阶段记录_20261116.md';text=doc.read_text()
    marker='## 2026-11-17：升降温 NPT 首段与采样诊断'
    if len(initial)==3 and marker not in text:
        text+='\n\n'+marker+'\n\n'
        text+='在任何 NPT 结构结果分析前固定 156 条升降温轨迹、1092 个恒温段。初始面板覆盖全部 20 个模型和三种材料；冻结基线以及 EFS、标量输入、完整融合的三个训练种子另补速度种子 73、109。尺寸与停留时间对照固定两个冻结基线及 EFS/标量/融合 seed17，不依据后续 MD 表现挑选。\n\n'
        text+='采用 ASE 3.29 全晶胞 MTK NPT，外压零、1 fs 时间步、100 fs 控温时间、1000 fs 控压时间、各三节链。Sr/La 温度为 300/600/900/1200 K；黑相 CsPbI3 为 300/450/600/750 K，随后沿相同网格降温。初始每温度停留 5 ps，排除前 2 ps；另登记 10 ps 停留对照。2×2×2 与 4×4×4 偶数重复都容纳 M/R 倾斜模式，尚不代表尺寸收敛。初始动量按 3N−3 自由度生成并去除总动量，未修改 ASE 的 3N 控温约定；同时保存两种温度口径。\n\n'
        text+='每次换温继承原子位置、动量和晶胞，重新初始化控温/控压链，不重新缩放速度；每个温度段内保存完整 MTK 状态以精确续算。4 项积分/压力/续算检查和 3 项时间/空间相关诊断测试均通过。已完成首段的实际轨迹另独立重算动能、温度、含动能压力以及扩展能量，并核对采样覆盖。\n\n'
        text+='三种材料首个 300 K 恒温段均完成并通过扩展能量检查；以下仅为冻结 MACE、速度种子 37 的初步结果。\n\n'
        text+='| 体系 | 采样平均温度/K | 扩展能量范围/(meV/atom) | 倾斜角有效样本数 | 本段初步采样检查 |\n|---|---:|---:|---:|---|\n'
        for v in initial:
            text+=f"| {v['system']} | {v['mean_temperature_K']:.3f} | {v['extended_energy_range_meV_per_atom']:.6f} | {v['rotation_effective_samples']:.2f} | {'通过' if v['preliminary_sampling_checks'] else '未通过'} |\n"
        text+='\n有效样本数由时间相关估计，不能把 150 个生产帧算成 150 个独立样本。空间诊断保留周期镜像、固定 B 格点标签和局域配位质量检查，报告连通相关及有限 q 的 Lorentzian 长度估计；后者是带假设的诊断，不是已经收敛的热力学相关长度。所有失败、无效几何和不足统计均保留。尚未完成全温程、多速度种子、大超胞、时长及独立物理参照，不能据此给出 Tc。\n\n'
        text+='运行与证据：`results/npt_progress_20261117.json`、`results/npt_heating_cooling_20261117/`、`results/npt_observables_20261117/`、`results/bounded_evidence_20261116/npt_initial_300K.png`。\n'
        doc.write_text(text)
    marker='## 2026-11-17：辅助权重补充实验与 CHGNet 精度诊断'
    if (AUXILIARY/'protocol.json').exists() and (sr_snapshot/'summary.json').exists() and marker not in text:
        text+='\n\n'+marker+'\n\n'
        text+='原计划要求辅助损失权重由验证集选择，而已完成主实验的磁矩权重固定为 0.1。现另行登记五档权重 0/0.001/0.01/0.1/1 与两档学习率 1e-5/1e-4，覆盖磁矩头、完整融合和原生 CHGNet；每次保持 20 轮、5200 次更新，先用种子 17 完整比较 30 个候选，再以种子 29/43 复验选定配置。六个完全相同的已有 0.1 权重候选经数据、源码、优化步数、检查点及验证选择审计后复用，最多新增 30 次训练。每个进程使用一张 GPU，至多并行两个新训练进程。\n\n'
        text+='选择只使用已保存的验证 E/F/S 分数，1e-6 内按较小磁矩权重、较小学习率破同分。四项选择规则检查通过；不生成新的测试或外部预测。必须披露主测试结果已被观察，新增搜索预算也更大，因此它是独立的后续敏感性实验，不覆盖原主实验或替代原同预算比较。若选出新配置，其物理与归因评测必须另行完成，不能套用旧 0.1 权重结果。\n\n'
        text+='首批两个零权重对照完成 20 轮后，与对应普通 E/F/S 及仅标量输入控制逐轮比较；验证分数最大差异约 4.03e-16，实际第 20 轮能量主干张量的最大差异约 3.84e-15。此检查支持零辅助权重确实退化为对应控制，不表示正权重有泛化增益。\n\n'
        text+='SrMnO3 的完整 16 组小超胞精度实验已完成并独立归档。固定 320 原子、相同权重和几何，在 0.000625→0.0003125 Å 位移对上，双精度最大/RMS 频差约 0.01404/0.003662 THz，通过原 0.02/0.005 THz 门槛；两种单精度模式仍未通过。较大位移下双精度也未收敛，不能把全部误差归于舍入。原生与简化双精度接口在全部 240 个位移及基线的最大力差约 1.84e-14 eV/Å，最大频差约 1.88e-7 THz。\n\n'
        text+='已另登记全部八个原始 CHGNet 失败项的大超胞双精度检查，共 40 组，包含 3³/4³/5³ 超胞及最大尺寸上的两档小位移，保持原收敛阈值。排队进程核对实际依赖进程，等待 32 组精度诊断及现有 49 组大显存细化完成后才分配大超胞显存。当前的小超胞结果不证明大超胞收敛、独立 DFT 一致性或材料相稳定性。\n\n'
        text+='证据：`results/auxiliary_weight_study_20261117/`、`results/chgnet_precision_sr_snapshot_20261117/`、`results/chgnet_large_cell_float64_20261117/`。Sr 归档含全部原始力、声子数组、源码和哈希清单；本地下载已逐文件核验。\n'
        doc.write_text(text)
    marker='## 2026-11-17：NPT 应力精度审计修正'
    if dtype_audit is not None and marker not in text:
        text+='\n\n'+marker+'\n\n'
        text+='原审计将所有应力视为双精度，在 CHGNet 的三个恒温段发现约 1e-8 GPa 差异。已保留失败 JSON 及其哈希。核查实际 ASE 和 NumPy 运算后，确认 CHGNet 应力为 float32，动能应力原位相加和 GPa 换算均产生 float32 舍入；原审计的 double 重算恒等式与保存数据的运算顺序不同。\n\n'
        text+='单独的 dtype 审计从保存的维里应力反推能精确产生该值的 float32 候选，要求总应力精确匹配相加及换算结果，并要求压力精确匹配原精度张量迹。float64 的 1e-10 门槛及全部原有文件哈希、动能、温度、扩展能量、步数覆盖和换温连续性检查保持不变。三个测试通过，含实际 ASE float32/float64 运算及错误符号、单位、应力和压力的拒绝检查。\n\n'
        text+=f"独立复核快照 {dtype_audit['checked_at_utc']} 共尝试 {dtype_audit['attempted_stages']} 个恒温段，通过 {dtype_audit['passed']} 个，失败 {len(dtype_audit['failures'])} 个。原严格审计结果仍保留，后续新增轨迹需要继续复核。此修正只涉及记账一致性，不更改轨迹，也不证明采样充分或材料相变。\n\n"
        text+='证据：`results/npt_heating_cooling_20261117/independent_trajectory_audit_float32_failure_20261117.json`、`independent_trajectory_dtype_audit.json`；代码 `experimental/dynamics/npt_stress_arithmetic.py` 与 `experimental/dynamics/audit_npt_dtype_aware.py`。\n'
        doc.write_text(text)
    marker='## 2026-11-17：独立 DFT 完整畸变网格与 NPT 采样快照'
    if (DFT_GRID/'protocol.json').exists() and sampling_snapshots and marker not in text:
        text+='\n\n'+marker+'\n\n'
        text+='已登记三种材料的 M_z、R_z、R_xy_M_z、Q2_xy 四类畸变，每类沿用此前五个幅度；旋转参数为 -12/-6/0/6/12 度，Q2 为 -0.4/-0.2/0/0.2/0.4 Å。60 个模式点只合并完全相同的零幅度结构，保留全部正负幅度，得到 51 个不同结构；其中六个最高设置哨兵点须经独立重算解析后复用，新增 45 次 SCF。三个等待进程分别核验对应收敛任务的实际进程；只有该进程退出、十次 SCF 与最终磁序复核通过、最后截断能和 k 网格的绝对/相对能量、力、应力检查都通过后，才开始该材料的网格。四项覆盖完整性、各收敛门槛及实际进程验证测试通过。\n\n'
        text+=f"NPT 结构分析快照 {sampling['source_analysis_snapshot_time_utc']} 完成 {sampling['analyzed_stages']} 段，全部已有独立数值审计；其中 {sampling['preliminary_passed_stages']} 段通过全部初步采样检查。快照保留各帧几何数据、原数组、完成记录、MD 清单和哈希。原始 MD 坐标与状态块继续保存在原项目路径；此包是紧凑证据快照，不能称为完整轨迹归档。\n\n"
        text+='冻结 MACE 的 CsPbI3 首个 300 K 段由 5 ps 延长至 10 ps 后，倾斜角有效样本数由约 9.50 增至 12.94，仍低于 20。冻结 CHGNet 的 CsPbI3 首个 300 K 段仅 68/150 个生产帧通过完整 BX6 几何判据，随后已分析的若干温段全部未通过。图中有效样本数仅在全部生产帧通过几何检查时展示；不将失效的局域几何描述符解释为熔化、相变或真实软模。延长时间、尺寸和多速度种子以及独立物理参考仍需完成。\n\n'
        text+='证据：`results/qe_distortion_grid_20261117/`，以及 `'+str(latest.relative_to(ROOT))+'/summary.json`、`sampling_diagnostics.png`。\n'
        doc.write_text(text)
    marker='## 2026-11-17：外部几何归因扩展与对称性检查'
    if (EXTERNAL_ATTR/'protocol.json').exists() and marker not in text:
        text+='\n\n'+marker+'\n\n'
        text+='原主实验只有五个几何结构，现单独登记 42 个外部来源结构样本：SrMnO3 的 PBEsol/GGA+eU AFM 弛豫与 QHA 两组各六个，LaMnO3 的 U=3.5 eV AFM 组十二个，以及 CsPbI3 已有 d>=2 Å 报告分组中十八个相/来源分层各一个。Sr/La 按体积排序等距取秩并覆盖两端，Cs 按每个分层的中位体积取样；同体积按来源 ID 排序。选择读取结构和来源，不读取 E/F/S/M 标签或预测误差。四项选择规则、周期镜像方向、原子置换和缺失边拒绝检查通过。\n\n'
        text+='对原主实验的全部十六个 MACE 权重执行，共 672 个组合。保留原 33/65/129 积分阶数、1e-3 相对残差、1e-8 eV 通道加和门槛、能量导数以及 top/bottom/最近距离/随机屏蔽对照。新增全部有符号边归因在旋转加平移和原子重排后的逐边检查，按原子身份与周期镜像位移对齐，阈值为 1e-7 eV 加 1e-6 相对容差。离散 top-k 对称并列不要求任意打破并列后的集合不变。\n\n'
        text+='这是已经观察主实验和外部预测结果后的独立后续诊断，不用于修改训练或模型选择。不同来源帧可相关、不同晶胞可物理等价，672 个模型—结构组合不能被当作 672 个独立样本。只覆盖原固定 0.1 辅助权重；若后续验证选择了新配置，其归因需要另算。当前归因与屏蔽量仍是模型内部计算响应，不是实际键能或 DFT 因果贡献。\n\n'
        text+=f"首次更新快照 {now} 已保存 {len(attr_cases)} 个组合，完整矩阵仍在执行。实际计数和失败项以 `results/project_checkpoint_20261116.json` 的 `external_attribution_panel` 及实验逐案 JSON 为准。\n\n"
        text+='证据：`results/attribution_external_panel_20261117/`，代码 `experimental/attribution/external_attr_panel.py` 与 `experimental/attribution/test_external_attr_panel.py`。\n'
        doc.write_text(text)
    marker='## 2026-11-17：剩余 NPT 多种子、时长与尺寸实验执行队列'
    if (NPT_DISPATCH/'protocol.json').exists() and marker not in text:
        text+='\n\n'+marker+'\n\n'
        text+='原登记共有 156 个升降温循环、1092 个温度阶段。当前三个 pilot 进程覆盖 60 个循环，CsPbI3 的加长时长进程覆盖五个循环；剩余 91 个循环、637 个温度阶段现已全部接入顺序执行队列，共八组：三体系速度种子复验（66 个）、Sr/La 加长时长（10 个）、三体系 4³ 超胞（15 个）。\n\n'
        text+='调度器必须核验现有九个 GPU 任务的实际 PID 和完整命令，确认它们退出且登记覆盖全部有完成记录后再启动，每次只运行一组。常规任务要求至少 18000 MiB 可用显存，大超胞要求 68000 MiB。进程缺失而记录不完整时停止并保留现场，不自动重跑。原轨迹、权重、温程、速度种子、超胞尺寸、积分参数和采样判据全部保持不变。五项测试覆盖 156 个循环的完整不重复划分、真实进程识别、死亡/不完整任务拒绝、失败记录保留和清单篡改拒绝，本地及远端均通过。\n\n'
        text+='完成记录可以包含已明确失败的循环，调度结束不等于全部数值或采样检查通过；仍需独立轨迹审计、几何分析、相关时间和尺寸/时长比较。新辅助权重若选择不同模型，其后续验证也不由此队列替代。\n\n'
        text+='证据：`results/npt_remaining_dispatch_20261117/`；代码 `experimental/dynamics/dispatch_npt_remaining.py` 与 `experimental/dynamics/test_dispatch_npt_remaining.py`。\n'
        doc.write_text(text)
    marker='## 2026-11-17：辅助权重选定后的独立重载与外部评估'
    if (AUXILIARY_EVAL/'protocol.json').exists() and marker not in text:
        text+='\n\n'+marker+'\n\n'
        text+='在权重搜索结束前登记独立评测流程，先等待实际训练进程退出，并核对全部 30 个候选、验证选择规则与六个复验种子的完整记录。随后固定磁矩头、融合和原生 CHGNet 三类模型各三个种子的九个检查点，逐一重载并复算 51 帧验证分数，沿用 MACE 1e-9、CHGNet 1e-5 的原核对容差。若不一致则停止，不按新结果重新选模型。\n\n'
        text+='通过重载核对后，计算 30 帧留出测试的 E/F/S/M，并完整评估 CsPbI3 529 帧、LaMnO3 六组共 4914 帧、SrMnO3 七组共 66 帧；外部评估加入两个冻结基线。原评测源码保持原样，独立包装器只提供新的锁定模型列表，沿用来源审计、训练集归一化尺度、分组相对能量锚点、缺失标签掩码、距离/来源分层、失败记录与共同成功覆盖。每个阶段结束后再次核对所有来源 ID 恰好出现一次，失败不会被当作成功或静默丢弃。\n\n'
        text+='六项选择与覆盖测试在本地和远端通过。三个原外部评估器的数据接口检查也通过：使用原先检查点只检查数据和模型列表兼容性，没有提前选择新权重或计算新测试预测。该研究明确发生在原测试与外部结果已被观察之后，搜索总预算也更大，不能称为新的盲测或替换原同预算主实验。零磁矩权重的输出头是否受到监督单独标记。新模型的归因、结构、声子及 MD 仍须独立验证。\n\n'
        text+='证据：`results/auxiliary_selection_evaluation_20261117/`；代码 `experimental/training/evaluate_auxiliary_selection.py` 与 `experimental/training/test_evaluate_auxiliary_selection.py`。\n'
        doc.write_text(text)
    marker='## 2026-11-17：独立 DFT 弛豫参照与完整双精度诊断'
    if (DFT_RELAX/'protocol.json').exists() and (FULL_PRECISION/'manifest.json').exists() and marker not in text:
        text+='\n\n'+marker+'\n\n'
        text+='三种材料各登记两个独立 DFT 弛豫起点：全部 17 个有符号畸变点完成并独立复核后选最低能点，以及固定种子 74291、标准差 0.01 Å 的立方扰动起点。每种材料的进程等待其真实网格进程退出且完整收敛门槛通过。采用零外压、全晶胞 BFGS，关闭空间群和反演约化；电子阈值 1e-10 Ry、离子力阈值 2e-5 Ry/Bohr、压力阈值 0.1 kbar，最多 200 个离子步。\n\n'
        text+='必须同时确认明确的 BFGS 成功记录、XML 中电子与离子收敛，以及最终文本/XML 坐标一致；随后从头重算 SCF，按 XML、文本和 ASE 三路核对 E/F/S。新鲜 SCF 的最大原子力范数不超过 0.002 eV/Å，完整应力张量最大分量不超过 0.02 GPa。两个起点均通过后才选择较低能者，并额外检查提高 20% 截断能及 5×5×5 k 点的 E/F/S 收敛、磁序和驻点条件。两起点不构成全局最低能或磁性基态搜索，失败起点不被静默删除。\n\n'
        text+='磁性子晶格由原子编号及原始 Mn/Mn1 标签持续跟踪，不再从弛豫后的分数坐标推断。真实输出核验发现 ASE 输入读取会将同元素的 Mn/Mn1 磁矩合并，因此独立按 QE 物种标签与 namelist 索引复核初始化。XML 几何使用 QE 7.5 的 Bohr 换算常数 0.529177210903 Å；E/F/S 沿用已有 ASE CODATA-2006 报告口径。文本应力与 XML 的差异按实际打印末位推导量化误差界，不修改物理接受阈值。十项失败保护测试在本地与远端通过，三种材料已有真实 SCF 的 XML/文本/ASE 交叉解析通过，102 组可能输入的写入/读回检查通过。这些是执行前验证，登记时尚无新的 DFT 弛豫完成结果。\n\n'
        text+='QE 7.5 的 PH 代码明确拒绝非 atomic 的 Hubbard 投影，本项目使用 ortho-atomic，因此后续匹配声子采用有限位移，保留相同泛函、U、投影、赝势与磁序。有限位移计算及模式/本征矢比较仍需实际完成。依据：[QE 7.5 phq_readin](https://github.com/QEF/q-e/blob/qe-7.5/PHonon/PH/phq_readin.f90#L760-L778)。\n\n'
        text+='CHGNet 的 32 组小超胞精度诊断现已全部完成并归档。7712 个原始力数组和全部声子数组、完成记录及哈希经复核；两种双精度接口对每种氧化物的 241 个力数组均一致，最大差为 Sr 1.84e-14、La 8.03e-14 eV/Å。最小位移对 0.000625→0.0003125 Å 上，Sr 双精度最大/RMS 频差为 0.01404/0.003662 THz，通过原阈值；La 为 0.06575/0.01986 THz，仍未通过。这个失败完整保留，不把双精度当作所有收敛问题的解决方案。大超胞及独立 DFT 比较仍未完成。\n\n'
        text+='证据：`results/qe_relaxed_references_20261117/`、`results/qe_relaxed_reference_preflight_20261117.json`、`results/chgnet_precision_full_snapshot_20261117/` 及其 ZIP 归档。\n'
        doc.write_text(text)
    marker='## 2026-11-17：匹配独立 DFT 声子执行协议'
    if (MATCHED_PHONONS/'launch.json').exists() and marker not in text:
        text+='\n\n'+marker+'\n\n'
        text+='三体系各登记六组计算：1³ 超胞的 0.01/0.005 Å 位移、2³ 的 0.005 Å、3³ 的 0.005/0.0025/0.00125 Å。完整保留原 40 原子磁性晶胞，逐原子取笛卡尔正负三个方向，不做空间对称性约化。每组 240 个位移，另按尺寸共享三个未位移单点，合计 4329 次独立 SCF。超胞对应的 k 网格为 6³/3³/2³，保持等价采样密度；全部原子身份、Mn 子晶格、质量、位移和 64 个 q 点写入证据。\n\n'
        text+='三个工作进程等待实际 DFT 弛豫进程全部退出，再分别复核各自的双起点、鲜算 SCF、截断能和 k 点证据。每个超胞未位移基线还需通过原力/应力驻点门槛。跨材料 CPU 锁确保同时最多一个八线程、单 MPI 进程的 SCF，不申请 GPU。位移、尺寸检查沿用最大/RMS 双阈值；只有全部必需检查通过后才给出可比较的最终 DFT 声子。失败和原始文件保留，不自动改变阈值或重跑。\n\n'
        text+='共享声子模块通过 27 项检查与 54 个真实结构输入读回检查；独立 FCC 最近邻弹簧解析参照使用 SI 单位转换，中心差分位移减半时最大频差由约 5.24e-6 降到 1.16e-6 THz。简并模式用复数子空间主夹角比较，并限制每组总频率跨度，避免相邻小间隙串联为过宽简并组。\n\n'
        text+='有限位移单点使用 QE disk_io=minimal，保留最终 XML、能量/力/应力文本和磁性投影记录，避免为数千个独立点保存波函数；该模式不承诺中断续算。另用三体系缩小晶胞 Gamma 点夹具进行 low/minimal 实算对照，原始波函数模式的输入与输出也保留。此对照只验证输出与解析链，不代替正式超胞、磁序、截断能或 k 点收敛。[QE 输出设置](https://www.quantum-espresso.org/Doc/INPUT_PW.html)。\n\n'
        text+='全部原主实验模型和新辅助权重选定后的模型仍须在这些相同 DFT 几何、质量、位移及 q 点重新计算。模型在 DFT 几何上的残余力单独报告，不把这里的 Hessian 称为模型平衡声子。当前登记与预检不代表任何材料声子结果已经完成。证据：`results/qe_matched_phonons_20261117/`、`results/matched_phonon_preflight_v2_20261117.json` 与 `results/qe_phonon_io_preflight_20261117/`。\n'
        doc.write_text(text)
    marker='## 2026-11-17：全部模型的匹配声子面板及磁周期预检修正'
    if (MODEL_MATCHED/'launch.json').exists() and marker not in text:
        text+='\n\n'+marker+'\n\n'
        text+='模型侧登记完整 20 个原主实验权重和辅助权重搜索后锁定的九个权重。原主实验的四个 CHGNet 权重及后续三个 CHGNet 权重，各增加独立双精度诊断，保留原生单精度结果。合计 36 个模型/精度路径、三体系 108 个组合、六种尺寸/位移设置共 648 组。仅一个 GPU 工作进程，先等待现有 GPU 工作进程与 MD 调度器实际结束，再使用至少 65536 MiB 显存余量执行。\n\n'
        text+='在独立 DFT 弛豫参照的原始几何、质量、原子顺序、笛卡尔位移及 64 个 q 点上计算；报告模型残余力，不再为每个模型重新弛豫这些参照。原主实验与后续选定模型分组保存，后者必须先完成原登记的独立重载、测试和外部评估。只有 DFT 和模型均通过原尺寸与位移双阈值，才生成最终频率与复数简并子空间比较；数值失败的原始频谱仍完整保留。\n\n'
        text+='三体系、全部六类训练架构的 seed17 与两个冻结基线完成 30 次实际 GPU 力接口检查，包含 CHGNet 原生单精度和双精度路径。双精度优化/原生力图最大差 1.98e-14 eV/Å。六项模型覆盖、门槛、等待、断点恢复、身份与质量变更拒绝测试通过。该检查使用 40 原子立方夹具，不能代替后续 DFT 弛豫几何及完整声子计算。预检后只改变等待依赖与去除缓存身份中的复核时间戳，实际加载/力计算函数的 AST 一致性另有记录，原执行源码保留。\n\n'
        text+='旧 DFT 输出模式预检中，CsPbI3 两种模式完成；SrMnO3 的十原子夹具电子收敛后总磁矩为 -2 muB，磁序门槛失败。该夹具的横向一个化学晶胞周期不能容纳 G 型反铁磁序，原始输出与停止的调度器全部保留，不降低磁序阈值。独立 v2 夹具对 Sr 使用满足 G 型反铁磁周期的十原子 FCC 磁性晶胞，对 La 保留沿 z 加倍的 A 型反铁磁晶胞，并对等价氧位点施加相同位移。三项周期最近邻磁序与位移配对测试通过；六次真实 SCF 对照仍需完成。\n\n'
        text+='证据：`results/model_matched_phonons_20261117/`、`results/matched_model_runtime_preflight_20261117/`、`results/model_runtime_interface_equivalence_20261117.json`、`results/qe_phonon_io_preflight_v2_20261117/` 和 `results/qe_matched_phonon_dispatch_v2_20261117/`。注册与预检不代表材料声子或相变结论已经成立。\n'
        doc.write_text(text)
    marker='## 2026-11-17：输出模式对照的并行数值差异待查'
    if (PHONON_IO_REPEAT/'launch.json').exists() and marker not in text:
        text+='\n\n'+marker+'\n\n'
        text+='v2 的 CsPbI3 low/minimal 两次独立 SCF 均通过电子收敛与 XML/文本解析，但力最大差 6.93e-7 eV/Å、应力最大差 6.74e-6 GPa，超过原 1e-7 一致性门槛；能量差仅 2.18e-11 eV。两次 SCF 最终估计误差分别为 7.9e-11 和 7.2e-11 Ry。仅凭这一对结果不能区分输出模式影响和迭代/并行归约波动。原失败保留，v2 调度器及模型声子进程因依赖未通过而退出，尚未开展正式声子计算。\n\n'
        text+='另设 v3 单线程 low、相同 low 模式重复、minimal 三组对照，三体系共九个单点。仍用已检查的磁周期夹具，物理输入和 1e-7 对照门槛不变，不根据已观察差异放宽阈值。通过后还需显式建立带新依赖的恢复记录，当前不会将旧失败标记为通过。证据：`results/qe_phonon_io_preflight_v2_20261117/failure_diagnosis.json`、`results/qe_phonon_io_preflight_v3_20261117/`。\n'
        doc.write_text(text)
    print(json.dumps(dict(updated_at_utc=now,completed_stages=len(completed_stages),analyzed_stages=len(observed),
                         audited_stages=audit['stages_audited'],live_npt_workers=sum(j['live'] for j in jobs),initial_plateaus=initial)))


if __name__=='__main__':main()
