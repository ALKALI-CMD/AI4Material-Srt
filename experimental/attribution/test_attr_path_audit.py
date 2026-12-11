"""Analytic cross-path interaction, corruption and failure-retention tests."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import numpy as np
import pytest
import audit_attribution_paths_20261119 as audit
import refine_attribution_paths_20261119 as producer


def energy_gradient(g):
    w=-np.arange(1,13,dtype=float)
    energy=w@g+.7*g[0]*g[11]+.3*g[2]**2*g[3]
    gradient=w.copy();gradient[0]+=.7*g[11];gradient[11]+=.7*g[0]
    gradient[2]+=.6*g[2]*g[3];gradient[3]+=.3*g[2]**2
    return energy,gradient


def fixture(same=False):
    grid=np.linspace(0,1,33);grad=np.asarray([energy_gradient(np.full(12,t))[1] for t in grid])
    trap=getattr(np,'trapezoid',None) or np.trapz
    row=dict(model_name='analytic',sample=0,formula='analytic',attribution=trap(grad,x=grid,axis=0).tolist(),
             distances_A=list(range(12,0,-1)) if same else list(range(1,13)),keys=list(range(12)),integration_points=33,
             energy_full=energy_gradient(np.ones(12))[0],energy_closed=energy_gradient(np.zeros(12))[0])
    sets=audit.stable_sets(row);response={}
    for name,ids in sets.items():
        gate=np.ones(12);gate[ids]=0;response[name]=abs(row['energy_full']-energy_gradient(gate)[0])
    row['interventions']=dict(rows=[dict(k=10,delta_top=response['top'],delta_nearest=response['nearest'])])
    nodes=producer.sample_paths(energy_gradient,12,sets)
    new=dict(nodes=nodes,**producer.reduce_nodes(row,nodes))
    return row,new


def test_analytic_cross_path_gap_and_original_decisions():
    old,new=fixture();result=audit.audit_case(old,new)
    assert result['original_replay_passed'] and result['finest_path_closures_passed']
    # Both selected sets contain exactly one member of the 0/11 interaction.
    # B-D=-0.35, plus the known quadratic-gradient trapezoid error.
    expected=-.35+.9/(6*128**2)
    for name in ['top','nearest']:
        assert abs(result['selected'][name]['global_minus_endpoint_129_eV']-expected)<1e-12
        assert result['selected'][name]['signed_endpoint_response_eV']<0
    assert result['maximum_scalar_reduction_difference']<1e-12
    assert not result['integration_error_bound_established']


def test_same_set_alias_and_identical_deletion_diagnostics():
    old,new=fixture(True);result=audit.audit_case(old,new)
    assert result['same_selected_sets'] and result['selected']['top']==result['selected']['nearest']
    assert result['interval_trapezoid_defects']['delete_top']==result['interval_trapezoid_defects']['delete_nearest']


@pytest.mark.parametrize('kind',['missing_path','missing_node','nonfinite','different_set_alias','changed_saved_integral','changed_selection','invented_error_bound'])
def test_corrupt_or_incomplete_records_rejected(kind):
    old,new=fixture()
    if kind=='missing_path':new['nodes'].pop('delete_nearest')
    elif kind=='missing_node':new['nodes']['global']['energies_eV'].pop()
    elif kind=='nonfinite':new['nodes']['global']['projected_derivatives_eV'][0][0]=float('nan')
    elif kind=='different_set_alias':new['nodes']['delete_nearest']=dict(alias='delete_top')
    elif kind=='changed_saved_integral':new['levels'][-1]['top']['global_attribution_sum_eV']+=1e-4
    elif kind=='changed_selection':new['prior']['sets']['top'][0]=0
    else:new['integration_error_bound_established']=True
    with pytest.raises(ValueError):audit.audit_case(old,new)


def test_actual_replay_failure_retained_without_exclusion():
    old,new=fixture();old['energy_full']+=1e-4
    new.update(producer.reduce_nodes(old,new['nodes']))
    result=audit.audit_case(old,new)
    assert not result['original_replay_passed'] and result['original_replay_max_eV']>1e-8


def test_actual_closure_failure_retained_without_relaxation():
    old,new=fixture()
    for v in new['nodes']['global']['projected_derivatives_eV']:v[2]+=1
    new.update(producer.reduce_nodes(old,new['nodes']))
    result=audit.audit_case(old,new)
    assert not result['finest_path_closures_passed'] and not result['original_replay_passed']


def test_stable_ties_and_signed_trapezoid():
    row=dict(attribution=[-1.]*12,distances_A=[2.]*12,keys=list(range(12)))
    assert audit.stable_sets(row)==dict(top=list(range(10)),nearest=list(range(10)))
    values=[-3+2*i/128 for i in range(129)]
    for n in [33,65,129]:assert audit.trapezoid(values,n)==(-2.,2.)


def test_no_independent_sample_claim_from_model_replicates():
    old,new=fixture();row=audit.audit_case(old,new);row['formula']='SrMnO3'
    result=audit.aggregate([row,copy.deepcopy(row)])
    assert result['SrMnO3']['cases']==2 and result['LaMnO3']['cases']==0
    assert result['SrMnO3']['top']['endpoint_negative']==2
    assert result['LaMnO3']['top']['absolute_gap_129_eV']==dict(n=0)
