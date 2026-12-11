import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import pytest
from evaluate_external_srmno3 import compare, summarize


def test_qha_missing_targets_remain_unscored():
    row=dict(source_id='GGA:0',evaluation_group='qha/GGA',volume_per_atom_A3=10.,raw_energy_per_atom_eV=-100.)
    prediction=dict(energy_eV_per_atom=-2.,forces_eV_per_A=[[9.,9.,9.]],stress_GPa=[[3.]*3]*3,magnetic_magnitude_muB=[4.])
    result=compare(prediction,row,prediction,row)
    metrics=summarize([result])['metrics']
    assert metrics['relative_energy_eV_per_atom']['structure_macro_MAE']==0.
    assert all(metrics[k] is None for k in ['forces_eV_per_A','stress_GPa','magnetic_projection_muB'])


def test_cross_condition_reference_is_rejected():
    row=dict(evaluation_group='relaxation/AFM_GGA')
    with pytest.raises(ValueError,match='different reference condition'):
        compare({},row,{},dict(evaluation_group='relaxation/FM_GGA'))
