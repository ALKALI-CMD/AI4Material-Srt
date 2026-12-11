import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
import pytest
import diagnose_qe_la_strict_gpu_20261119 as a


def values():
    return {k:dict(energy_total_eV=-1.,forces_eV_per_A=np.zeros((10,3)).tolist(),stress_tension_positive_GPa=np.zeros((3,3)).tolist(),hubbard_3d_moment_muB=[3.,-3.],total_magnetization_muB=0.) for k in a.KEYS}


def test_complete_pairs_and_known_reference_failure_are_retained():
    v=values();v['CPU_native_repeat']['stress_tension_positive_GPa'][0][0]=3e-7
    c=a.comparisons(v);assert len(c)==10
    assert sum(not x['passed'] for x in c)==4
    assert all(x['failed_components']==['stress_tension_positive_GPa'] for x in c if not x['passed'])


def test_failed_gpu_is_unavailable_in_all_four_affected_pairs():
    v=values();del v['GPU_1'];c=a.comparisons(v)
    unavailable=[x for x in c if not x['available']]
    assert len(unavailable)==4 and all(not x['passed'] and 'differences' not in x for x in unavailable)


@pytest.mark.parametrize('fault',['nan','shape'])
def test_invalid_prediction_cannot_pass(fault):
    v=values()
    if fault=='nan':v['GPU_0']['energy_total_eV']=float('nan')
    else:v['GPU_0']['forces_eV_per_A'].pop()
    with pytest.raises(ValueError):a.comparisons(v)
