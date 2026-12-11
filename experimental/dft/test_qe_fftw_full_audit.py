import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import json
import numpy as np
import pytest
import audit_qe_fftw_full_panel_20261119 as a


def values():
    result={}
    for s,m in a.EXPECTED:
        n=5 if s=='CsPbI3_black' else 10
        v=dict(energy_total_eV=-10.,forces_eV_per_A=np.zeros((n,3)).tolist(),stress_tension_positive_GPa=np.zeros((3,3)).tolist())
        if n==10:v.update(hubbard_3d_moment_muB=[3.,-3.],total_magnetization_muB=0.)
        result[(s,m)]=v
    return result


def test_full_panel_and_original_different_energy_scales():
    v=values();v[('SrMnO3','random_control')]['energy_total_eV']+=9e-6
    r=a.reduce_panel(v)
    assert len(r['comparisons'])==6 and len(r['initializer_branch_checks'])==2 and r['passed']
    v[('SrMnO3','random_control')]['energy_total_eV']+=2e-6
    assert not a.reduce_panel(v)['passed']


def test_stress_failure_is_not_hidden_by_energy_force_agreement():
    v=values();v[('LaMnO3','low_repeat')]['stress_tension_positive_GPa'][1][2]=2e-7
    r=a.reduce_panel(v);assert not r['passed']
    bad=[c for c in r['comparisons'] if not c['passed']]
    assert len(bad)==1 and bad[0]['system']=='LaMnO3'


@pytest.mark.parametrize('fault',['missing_case','short_force','nonfinite'])
def test_partial_or_invalid_predictions_cannot_pass(fault):
    v=values();k=('CsPbI3_black','minimal')
    if fault=='missing_case':del v[k]
    elif fault=='short_force':v[k]['forces_eV_per_A'].pop()
    else:v[k]['energy_total_eV']=float('nan')
    with pytest.raises(ValueError):a.reduce_panel(v)


def test_input_normalization_retains_physical_changes():
    x="outdir = 'a'\ndisk_io = 'low'\nstartingwfc = 'atomic'\necutwfc = 65\n"
    y="outdir = 'b'\ndisk_io = 'minimal'\nstartingwfc = 'atomic+random'\necutwfc = 65\n"
    assert a.normalized_input(x)==a.normalized_input(y)
    assert a.normalized_input(x)!=a.normalized_input(y.replace('65','80'))


@pytest.mark.parametrize('fault',['nonconverged','swapped_identity','changed_cell'])
def test_raw_xml_false_completion_or_geometry_change_is_rejected(tmp_path,fault):
    p=tmp_path/'scratch/reference.save';p.mkdir(parents=True)
    atoms=['Cs','Pb','I','I','I'];nodes=''.join(f'<atom name="{s}" index="{i+1}">0 0 0</atom>' for i,s in enumerate(atoms))
    if fault=='swapped_identity':nodes=nodes.replace('name="Cs"','name="X"')
    scale=2 if fault=='changed_cell' else 1
    b=1/.529177210903
    xml=f'<root Units="Hartree atomic units"><output><convergence_info><scf_conv><convergence_achieved>{"false" if fault=="nonconverged" else "true"}</convergence_achieved><scf_error>1e-12</scf_error></scf_conv></convergence_info><atomic_structure nat="5"><atomic_positions>{nodes}</atomic_positions><cell><a1>{scale*b} 0 0</a1><a2>0 {b} 0</a2><a3>0 0 {b}</a3></cell></atomic_structure></output></root>'
    (p/'data-file-schema.xml').write_text(xml)
    (tmp_path/'input.in').write_text('nat = 5\nnspin = 1\nconv_thr = 1e-10\nCELL_PARAMETERS angstrom\n1 0 0\n0 1 0\n0 0 1\nATOMIC_POSITIONS angstrom\n'+'\n'.join(s+' 0 0 0' for s in atoms)+'\n')
    (tmp_path/'pw.out').write_text('JOB DONE.\n')
    with pytest.raises(AssertionError):a.decode(tmp_path,'CsPbI3_black','low')
