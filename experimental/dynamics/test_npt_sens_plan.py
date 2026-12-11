import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import numpy as np
import pytest
import analyze_npt_sensitivity_plan_20261119 as a


def jobs():
    stages=[dict(index=i,direction='heating' if i<4 else 'cooling',temperature_K=t,duration_ps=5.,equilibration_ps=2.) for i,t in enumerate([300,600,900,1200,900,600,300])]
    base=dict(key='pilot',tier='pilot',system='S',name='M',run='unchanged_weights',velocity_seed=37,repeat=[2,2,2],n_atoms=320,initial_volume_A3=4000.,stages=stages,
        geometry_reference=dict(b_basis_A=np.eye(3).tolist(),definitions={'axis':'fixed'},R_compatible=True,M_compatible=[True]*3,regular_B_grid=True,b_symbol='Mn',x_symbol='O'))
    result=[base]
    for s in [73,109]:v=copy.deepcopy(base);v.update(key='v'+str(s),tier='velocity_replicates',velocity_seed=s);result.append(v)
    v=copy.deepcopy(base);v.update(key='dwell',tier='dwell_check')
    for stage in v['stages']:stage.update(duration_ps=10.,equilibration_ps=4.)
    result.append(v)
    v=copy.deepcopy(base);v.update(key='size',tier='size_check',repeat=[4,4,4],n_atoms=2560,initial_volume_A3=32000.);result.append(v)
    return result


def rows(js):
    result={}
    for j in js:
        offset={37:0,73:1,109:2}[j['velocity_seed']]+(3 if j['tier']=='dwell_check' else 0)
        for stage in j['stages']:
            values={f:dict(available=True,mean=float(10+offset+stage['index']),adequate_effective_samples=not(offset==1)) for f in a.FIELDS}
            result[j['key']+'/'+str(stage['index'])]=dict(case=dict(job=j['key'],stage=stage),statistics=values,
                preliminary_passed=True,all_six_mode_checks=not(offset==1),both_passed=not(offset==1),production_frames=150,fully_valid_production_frames=149)
    return result


def test_full_group_selection_and_descriptive_statistics():
    js=jobs();groups=a.make_groups(js);assert len(groups)==3
    r=a.summarize(groups[0],{j['key']:j for j in js},rows(js))
    f=r['stage_comparisons'][0]['fields']['volume_A3_per_atom']
    assert f['mean_of_three_means']==11 and f['sample_SD_of_three_means']==1
    assert f['range_percent_of_pilot_mean']==20 and not r['stage_comparisons'][0]['all_members_both_passed']
    assert len(r['within_cycle_heating_cooling'])==9


@pytest.mark.parametrize('fault',['weight_changed','missing_seed','size_axes_changed'])
def test_confounding_or_incomplete_plan_is_rejected(fault):
    js=jobs()
    if fault=='weight_changed':js[1]['run']='other_weights'
    elif fault=='missing_seed':js.pop(2)
    else:js[-1]['geometry_reference']['b_basis_A'][0][0]=2
    with pytest.raises((AssertionError,ValueError)):a.make_groups(js)


def test_incomplete_cycle_is_not_compared():
    js=jobs();g=a.make_groups(js)[0];r=rows(js);del r['v109/6']
    with pytest.raises(ValueError):a.summarize(g,{j['key']:j for j in js},r)


def test_unavailable_observable_is_not_filled_with_a_mean():
    js=jobs();g=a.make_groups(js)[0];r=rows(js);r['v109/0']['statistics']['R_0_degrees']=dict(available=False)
    value=a.summarize(g,{j['key']:j for j in js},r)['stage_comparisons'][0]['fields']['R_0_degrees']
    assert not value['all_means_available'] and 'mean_of_three_means' not in value and 'means_by_job' not in value
