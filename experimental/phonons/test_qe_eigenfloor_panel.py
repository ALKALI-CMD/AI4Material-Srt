import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import collections
import numpy as np
import pytest
import diagnose_qe_eigenfloor_panel_20261119 as a


def predictions():
    return {name:dict(energy_total_eV=-10.,forces_eV_per_A=np.zeros((10,3)).tolist(),stress_tension_positive_GPa=np.zeros((3,3)).tolist(),hubbard_3d_moment_muB=[3.,-3.],total_magnetization_muB=0.) for name in [c['name'] for c in a.case_specs()]+['legacy_CPU','legacy_GPU']}


def test_full_factorial_default_and_pair_coverage():
    c=a.case_specs();assert len(c)==12 and len({v['name'] for v in c})==12
    assert sum(v['floor_option'] is None for v in c)==2
    assert all(v['floor_Ry']==1e-13 and v['repeat']==0 for v in c if v['floor_option'] is None)
    r=a.reductions(predictions());assert len(r)==24 and all(v['passed'] for v in r)
    assert collections.Counter(v['kind'] for v in r)==dict(repeat=6,cross_device=6,adjacent_floor=8,legacy_default=4)


def test_missing_case_stays_unavailable_in_every_affected_comparison():
    v=predictions();del v['CPU_1e-13_r0'];r=a.reductions(v)
    unavailable=[x for x in r if not x['available']]
    assert len(unavailable)==4 and all(not x['passed'] for x in unavailable)
    assert all('differences' not in x for x in unavailable)


def test_stress_failure_keeps_other_components_visible():
    v=predictions();v['GPU_1e-15_r1']['stress_tension_positive_GPa'][2][2]=2e-7
    r=a.reductions(v);bad=[x for x in r if not x['passed']]
    assert len(bad)==3 and all(x['failed_components']==['stress_tension_positive_GPa'] for x in bad)
    assert all(x['differences']['energy_total_eV']==0 and x['differences']['forces_eV_per_A']==0 for x in bad)


@pytest.mark.parametrize('fault',['shape','nonfinite'])
def test_invalid_array_never_counts_as_a_pass(fault):
    v=predictions()
    if fault=='shape':v['CPU_1e-14_r0']['forces_eV_per_A'].pop()
    else:v['CPU_1e-14_r0']['energy_total_eV']=float('nan')
    with pytest.raises(ValueError):a.reductions(v)


def test_input_clone_changes_only_output_directory():
    text="outdir = '/old/scratch'\nconv_thr = 1e-18\nelectron_maxstep = 600\nHUBBARD (ortho-atomic)\nU Mn-3d 3.0\n"
    new=a.make_input(text,Path('/project/new'))
    assert a.normalized(new)==a.normalized(text) and "'"+str(Path('/project/new')/'scratch')+"'" in new
    with pytest.raises(ValueError):a.make_input(text+text,Path('/project/new'))
