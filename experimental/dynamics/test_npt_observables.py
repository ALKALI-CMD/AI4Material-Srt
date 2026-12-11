"""Known stochastic correlation and analytic spatial spectrum checks."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
from analyze_npt_heating_cooling import series_statistics,spatial_diagnostics


def test_correlated_samples_not_counted_as_independent():
    rng=np.random.default_rng(20261117)
    independent=rng.normal(size=20000)
    ar=np.zeros(22000)
    noise=rng.normal(size=len(ar))
    for i in range(1,len(ar)):ar[i]=.8*ar[i-1]+noise[i]
    iid=series_statistics(independent,.02);correlated=series_statistics(ar[2000:],.02)
    assert iid['effective_samples']>12000
    assert .07<correlated['effective_samples']/20000<.17
    assert correlated['block_confidence_interval_95'] is not None
    assert correlated['autocorrelation_time_ps']>iid['autocorrelation_time_ps']


def test_lorentzian_diagnostic_has_exact_wavevector_units():
    grid=np.stack(np.meshgrid(*[np.arange(4)/4]*3,indexing='ij'),axis=-1).reshape(-1,3)
    t=2*np.pi*np.arange(128)/128
    field=np.sin(t)[:,None]+np.cos(t)[:,None]*np.cos(2*np.pi*grid[:,0])[None,:]
    result=spatial_diagnostics(field[:,:,None],grid,np.eye(3)*16)
    x=result['finite_q_lengths'][0]
    np.testing.assert_allclose(x['S0_over_Sq'],4.,rtol=1e-12)
    np.testing.assert_allclose(x['xi_OZ_A'],np.sqrt(3)/(2*np.pi/16),rtol=1e-12)
    assert x['reaches_quarter_box']
    assert result['finite_q_lengths'][1]['xi_OZ_A'] is None


def test_negative_ratio_is_unavailable_and_invalid_time_samples_not_dropped():
    grid=np.stack(np.meshgrid(*[np.arange(4)/4]*3,indexing='ij'),axis=-1).reshape(-1,3)
    signal=np.sin(np.linspace(0,8*np.pi,200))[:,None]*np.cos(2*np.pi*grid[:,0])[None,:]
    result=spatial_diagnostics(signal[:,:,None],grid,np.eye(3)*16)
    assert result['finite_q_lengths'][0]['xi_OZ_A'] is None
    values=np.arange(50,dtype=float);values[3]=np.nan
    assert not series_statistics(values,.02)['available']
