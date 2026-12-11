"""Explain existing sampling failures without changing criteria or trajectories.

Re-evaluates flags from the stored, previously audited statistics. It does not
re-estimate autocorrelation or infer phase stability or a causal training gain.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import math
import zipfile
import verify_npt_progress_20261119 as verifier

SYSTEMS=['SrMnO3','LaMnO3']
MODELS=['frozen_mace','frozen_chgnet','efs_seed17','efs_seed29','efs_seed43']
FIELDS=verifier.frozen.FIELDS
MODES=[f'{p}_{i}_degrees' for p in ['R','M'] for i in range(3)]
THERMO_GEOMETRIC=['temperature_K_dof3N','volume_A3_per_atom','mean_JT_amplitude_A','mean_rotation_magnitude_degrees']
CATEGORIES=['unavailable','constant','low_neff_and_no_ci','low_neff','no_ci','passed']


def classify(stat):
    if not stat['available']:
        assert not stat.get('adequate_effective_samples',False)
        return 'unavailable'
    if stat.get('constant_series',False):
        assert stat['effective_samples'] is None and stat['block_confidence_interval_95'] is None
        assert stat['adequate_effective_samples'] is False
        return 'constant'
    n=stat['effective_samples'];ci=stat['block_confidence_interval_95']
    assert math.isfinite(n) and n>0
    blocks=stat['complete_blocks'];assert type(blocks) is int and blocks>=0
    assert (ci is not None)==(blocks>=4), 'Original four-complete-block criterion'
    if ci is not None:
        assert len(ci)==2 and all(math.isfinite(v) for v in ci) and ci[0]<=ci[1]
    expected=n>=20 and ci is not None
    assert stat['adequate_effective_samples']==expected
    if expected:return 'passed'
    return 'low_neff_and_no_ci' if n<20 and ci is None else 'low_neff' if n<20 else 'no_ci'


def verify_checks(row,classes):
    stats=row['statistics'];stage=row['case']['stage'];checks={}
    for field in THERMO_GEOMETRIC:
        stat=stats[field];checks[field+'_effective_samples']=classes[field]=='passed'
        if stat['available'] and not stat.get('constant_series',False):
            threshold={'temperature_K_dof3N':.05*stage['temperature_K'],
                       'volume_A3_per_atom':.005*abs(stat['mean']),
                       'mean_JT_amplitude_A':.02,'mean_rotation_magnitude_degrees':1.}[field]
            checks[field+'_half_window_agreement']=abs(stat['first_half_mean']-stat['second_half_mean'])<=threshold
        else:checks[field+'_half_window_agreement']=False
    checks['mean_temperature_within_5_percent']=abs(stats['temperature_K_dof3N']['mean']/stage['temperature_K']-1)<=.05
    assert 0<=row['fully_valid_production_frames']<=row['production_frames'] and row['production_frames']>0
    checks['all_production_geometry_valid']=row['fully_valid_production_frames']==row['production_frames']
    assert checks==row['checks']
    preliminary=all(checks.values());modes=all(classes[k]=='passed' for k in MODES)
    assert preliminary==row['preliminary_passed'] and modes==row['all_six_mode_checks']
    assert (preliminary and modes)==row['both_passed']
    return checks


def summarize(rows):
    assert rows and len({r['case']['relative_folder'] for r in rows})==len(rows)
    by_field={f:Counter({c:0 for c in CATEGORIES}) for f in FIELDS}
    checks=Counter();joint=Counter({k:0 for k in ['both_passed','preliminary_only','modes_only','neither']})
    modes=Counter({k:0 for k in ['all_passed','available_but_failed','one_or_more_unavailable']})
    partitions=[]
    for row in rows:
        assert set(row['statistics'])==set(FIELDS)
        categories={f:classify(row['statistics'][f]) for f in FIELDS}
        checks.update({k:int(v) for k,v in verify_checks(row,categories).items()})
        for f,c in categories.items():by_field[f][c]+=1
        p=row['preliminary_passed'];m=row['all_six_mode_checks']
        joint['both_passed' if p and m else 'preliminary_only' if p else 'modes_only' if m else 'neither']+=1
        mode_kind='all_passed' if m else 'one_or_more_unavailable' if any(categories[f]=='unavailable' for f in MODES) else 'available_but_failed'
        modes[mode_kind]+=1
        partitions.append(dict(relative_folder=row['case']['relative_folder'],system=row['case']['system'],
            model=row['model'],velocity_seed=row['velocity_seed'],stage=row['case']['stage'],
            classification_by_field=categories,mode_status=mode_kind,
            geometry_fully_valid=row['checks']['all_production_geometry_valid']))
    n=len(rows)
    assert all(sum(v.values())==n for v in by_field.values())
    assert sum(joint.values())==sum(modes.values())==n
    assert joint['both_passed']+joint['modes_only']==modes['all_passed']
    return dict(stages=n,field_categories={k:dict(v) for k,v in by_field.items()},
                preliminary_check_pass_counts=dict(checks),joint_partition=dict(joint),mode_partition=dict(modes),rows=partitions)


def diagnose(archive,digest):
    verified=verifier.verify(archive,digest,SYSTEMS,MODELS)
    with zipfile.ZipFile(archive) as z:
        data={n:json.loads(z.read(n)) for n in z.namelist() if n.endswith('.json')}
    coverage=data[verifier.frozen.PANEL+'/coverage.json'];groups=[];all_rows=[]
    for system in SYSTEMS:
        for model in MODELS:
            key=f'velocity_replicates__{system}__{model}'
            rows=data[coverage['groups'][key]['path']]['rows'];assert len(rows)==21
            groups.append(dict(system=system,model=model,**summarize(rows)));all_rows.extend(rows)
    summary=summarize(all_rows);assert summary['stages']==210
    systems={s:summarize([r for r in all_rows if r['case']['system']==s]) for s in SYSTEMS}
    return dict(passed=True,source_archive_sha256=digest,capture=verified['capture'],
        source_groups_verified=verified['independently_checked_groups'],
        source_comparison_scalar_checks=verified['independent_scalar_checks'],
        focused_groups=10,focused_stages=210,statistical_flags_recomputed=210*len(FIELDS),
        check_flags_recomputed=sum(len(r['checks']) for r in all_rows),fields=FIELDS,categories=CATEGORIES,
        groups=groups,systems=systems,summary=summary,
        verifier_sha256=hashlib.sha256(Path(verifier.__file__).read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Descriptive decomposition of stored audited sampling checks, with every selected stage retained. '
              'Unavailable statistics are separate from available series failing Neff/CI checks. '
              'All original 63 comparison groups remain in the underlying snapshot. '
              'Stages and models share trajectories/initialization and are not independent material samples. '
              'No autocorrelation re-estimation, causal training effect, physical instability or equilibrium claim.')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('archive',type=Path);ap.add_argument('--sha256',required=True)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    result=diagnose(args.archive,args.sha256)
    with args.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({s:{k:r[k] for k in ['stages','joint_partition','mode_partition']} for s,r in result['systems'].items()}))
