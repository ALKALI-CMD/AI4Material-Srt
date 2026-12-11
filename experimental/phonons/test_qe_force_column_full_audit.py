import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import numpy as np
import pytest
import audit_qe_force_column_panel_20261119 as audit


def polynomial_panel():
    H=np.arange(900,dtype=float).reshape(30,30);H=(H+H.T)/900
    g=np.arange(30)/20;quartic=3.;j=6
    def pred(t,device):
        x=np.zeros(30);x[j]=t
        force=-g-H@x;force[j]-=quartic*t**3/6
        # A known device force perturbation exercises the cross-device bound.
        if device=='GPU':force[4]+=2e-9*(1+t)
        return dict(energy_total_eV=float(g@x+.5*x@H@x+quartic*t**4/24),
            forces_eV_per_A=force.reshape(10,3).tolist(),stress_tension_positive_GPa=np.zeros((3,3)).tolist(),
            hubbard_3d_moment_muB=[3.,-3.],total_magnetization_muB=0.)
    values={}
    for device in audit.DEVICES:
        values[device+'_zero']=pred(0,device)
        for h in audit.STEPS:
            for sign,t in [('plus',h),('minus',-h)]:values[f'{device}_h{h:.3f}_{sign}']=pred(t,device)
    return values,H,quartic


def test_full_nonstationary_column_and_energy_sign_factor():
    values,H,q=polynomial_panel();r=audit.reductions(values)
    assert len(r['comparisons'])==len(r['columns'])==4
    for h in audit.STEPS:
        c=r['columns'][f'CPU_{h}'];expected=H[:,6].copy();expected[6]+=q*h*h/6
        np.testing.assert_allclose(np.asarray(c['force_constant_column_eV_per_A2']).ravel(),expected,rtol=0,atol=1e-12)
        np.testing.assert_allclose(c['diagonal_energy_curvature_eV_per_A2'],H[6,6]+q*h*h/12,rtol=0,atol=1e-12)
        b=next(b for b in r['cross_device_bounds'] if b['h_A']==h)
        assert b['cross_device_column_max_difference_eV_per_A2']<=b['actual_force_difference_bound_eV_per_A2']+1e-10


@pytest.mark.parametrize('fault',['missing_minus','missing_zero','wrong_shape','nan'])
def test_partial_or_invalid_panel_cannot_be_a_full_replay(fault):
    values,_,_=polynomial_panel()
    if fault=='missing_minus':del values['CPU_h0.005_minus']
    elif fault=='missing_zero':del values['GPU_zero']
    elif fault=='wrong_shape':values['CPU_h0.010_plus']['forces_eV_per_A']=[[0,0,0]]
    else:values['CPU_h0.010_plus']['energy_total_eV']=float('nan')
    with pytest.raises(ValueError):audit.reductions(values)


def test_stress_failure_retained_despite_identical_energy_and_force():
    values,_,_=polynomial_panel();values['GPU_h0.010_minus']['stress_tension_positive_GPa'][1][1]=2e-7
    r=audit.reductions(values);fail=[c for c in r['comparisons'] if not c['passed']]
    assert len(fail)==1 and fail[0]['sign']==-1 and fail[0]['failed_components']==['stress_tension_positive_GPa']
    assert not r['all_four_displaced_pairs_passed']
