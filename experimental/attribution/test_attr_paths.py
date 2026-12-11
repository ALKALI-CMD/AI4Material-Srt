"""Analytic and failure-case checks; no GPU/model dependency."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import numpy as np
import pytest
import refine_attribution_paths_20261119 as m


def polynomial(g):
    weights=-np.arange(1,13,dtype=float)
    e=weights@g+.7*g[0]*g[1]+.3*g[2]**2*g[3]
    grad=weights.copy();grad[0]+=.7*g[1];grad[1]+=.7*g[0]
    grad[2]+=.6*g[2]*g[3];grad[3]+=.3*g[2]**2
    return e,grad


def fixture():
    points=np.linspace(0,1,33)
    gradients=np.array([polynomial(np.full(12,t))[1] for t in points])
    trap=getattr(np,'trapezoid',None) or np.trapz
    a=trap(gradients,x=points,axis=0).tolist()
    row=dict(model_name='analytic',sample=0,formula='analytic',attribution=a,distances_A=list(range(1,13)),
             keys=[[i,i,[1,0,0]] for i in range(12)],integration_points=33,
             energy_full=polynomial(np.ones(12))[0],energy_closed=polynomial(np.zeros(12))[0])
    sets=m.selections(row);responses={}
    for name,ids in sets.items():
        gates=np.ones(12);gates[ids]=0
        responses[name]=abs(row['energy_full']-polynomial(gates)[0])
    row['interventions']={'rows':[dict(k=10,delta_top=responses['top'],delta_nearest=responses['nearest'])]}
    return row


def test_global_and_deletion_path_signs_and_refinement():
    row=fixture();nodes=m.sample_paths(polynomial,12,m.selections(row));r=m.reduce_nodes(row,nodes)
    assert r['original_replay_passed'] and r['finest_path_closures_passed']
    assert [v['points'] for v in r['levels']]==[33,65,129]
    for name in ['top','nearest']:
        assert r['levels'][-1][name]['signed_endpoint_response_eV']<0
        assert abs(r['levels'][-1][name]['deletion_path_integral_eV']-r['levels'][-1][name]['signed_endpoint_response_eV'])<1e-4
    assert not r['integration_error_bound_established']


def test_same_set_alias_is_exact_and_avoids_duplicate_evaluation():
    count=[0]
    def evaluate(g):count[0]+=1;return polynomial(g)
    nodes=m.sample_paths(evaluate,12,dict(top=list(range(10)),nearest=list(reversed(range(10)))))
    assert count[0]==258 and nodes['delete_nearest']=={'alias':'delete_top'}
    assert m.resolve(nodes,'delete_top') is m.resolve(nodes,'delete_nearest')


def test_selection_preserves_original_stable_ties():
    row=fixture();row['attribution']=[-1.]*12;row['distances_A']=[2.]*12
    assert m.selections(row)==dict(top=list(range(10)),nearest=list(range(10)))


def test_changed_original_endpoint_is_retained_as_replay_failure():
    row=fixture();nodes=m.sample_paths(polynomial,12,m.selections(row));row['energy_full']+=1e-4
    r=m.reduce_nodes(row,nodes)
    assert not r['original_replay_passed']
    assert r['replay_differences']['full_energy_eV']>1e-8


def test_nonfinite_gradient_rejected_before_integration():
    with pytest.raises(AssertionError):
        m.sample_paths(lambda g:(0.,np.full(12,np.nan)),12,dict(top=list(range(10)),nearest=list(range(10))))


def test_wrong_gradient_shape_rejected():
    with pytest.raises(AssertionError):
        m.sample_paths(lambda g:(0.,np.zeros(11)),12,dict(top=list(range(10)),nearest=list(range(10))))


def test_incomplete_path_is_not_complete_result():
    row=fixture();nodes=m.sample_paths(polynomial,12,m.selections(row))
    nodes['delete_top']['energies_eV'].pop()
    with pytest.raises(AssertionError):m.reduce_nodes(row,nodes)


def test_stored_sign_cancellation_distinguishes_mixed_from_one_sign():
    row=fixture();p=m.prior_record(row)
    assert p['top']['negative']==10 and p['top']['cancellation_fraction']==0
    row['attribution']=[10.,-9.,8.]+[0.]*9
    p=m.prior_record(row)
    assert p['top']['cancellation_fraction']>0 and p['top']['positive']==2 and p['top']['negative']==1
