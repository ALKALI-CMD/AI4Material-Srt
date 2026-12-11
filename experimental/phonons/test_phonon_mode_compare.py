import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
import pytest
from evaluate_external_phonons import mode_comparison


def test_degenerate_mode_rotation_preserves_subspace():
    frequencies=np.array([[0.,0.,1.]])
    reference=np.eye(3,dtype=complex)[None,:,:]
    rotated=np.array([[1,1j,0],[1j,1,0],[0,0,2**.5]],complex)/2**.5
    rotated[:,2]*=np.exp(.7j)
    result=mode_comparison(frequencies,rotated[None,:,:],frequencies,reference)
    assert result['mean_degenerate_subspace_squared_overlap']==pytest.approx(1.)
    assert result['overlap_matched_frequency_RMSE_THz']==0.
    assert result['mean_matched_mode_squared_overlap']<1.


def test_frequency_error_and_imaginary_mode_mismatch():
    reference=np.array([[0.,1.,2.]])
    predicted=np.array([[-.2,1.,2.]])
    vectors=np.eye(3)[None,:,:]
    result=mode_comparison(predicted,vectors,reference,vectors)
    assert result['sorted_frequency_RMSE_THz']==pytest.approx(.2/3**.5)
    assert result['model_modes_below_minus_0p1_THz']==1
    assert result['reference_modes_below_minus_0p1_THz']==0
    assert result['imaginary_mode_agreement_fraction']==pytest.approx(2/3)
