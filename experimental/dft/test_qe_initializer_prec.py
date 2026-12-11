import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
import numpy as np
import pytest
from diagnose_qe_initializer_precision import change_input,compare

def example():
 return dict(prediction=dict(energy_total_eV=-1.,forces_eV_per_A=[[0.,0.,0.]],stress_tension_positive_GPa=np.eye(3).tolist()),
             magnetic_audit=dict(passed=True,hubbard_3d_moment_muB=[2.8,-2.8],total_magnetization_muB=0.))

def test_force_and_stress_cannot_hide_behind_energy_agreement():
 a=example();b=copy.deepcopy(a);b['prediction']['stress_tension_positive_GPa'][0][0]+=1e-6
 assert not compare(a,b)['within_original_absolute_1e7_limits']
 b=copy.deepcopy(a);b['prediction']['forces_eV_per_A'][0][0]=1e-6
 assert not compare(a,b)['within_original_absolute_1e7_limits']

def test_nonfinite_and_lost_magnetic_identity_rejected():
 a=example();b=copy.deepcopy(a);b['prediction']['energy_total_eV']=float('nan')
 with pytest.raises(ValueError):compare(a,b)
 b=copy.deepcopy(a);b['magnetic_audit']['passed']=False
 with pytest.raises(ValueError):compare(a,b)

def test_input_changes_are_restricted_to_registered_electronic_controls():
 text="&CONTROL\n restart_mode='from_scratch'\n/\n&ELECTRONS\n   conv_thr         = 1e-10\n/\nK_POINTS automatic\n2 2 2 0 0 0\n"
 out=change_input(text,'atomic','1e-12')
 assert "restart_mode='from_scratch'" in out and out.endswith('2 2 2 0 0 0\n')
 with pytest.raises(ValueError):change_input(text,'atomic','1e-8')
 with pytest.raises(ValueError):change_input(text.replace('1e-10','1e-8'),'atomic','1e-12')
