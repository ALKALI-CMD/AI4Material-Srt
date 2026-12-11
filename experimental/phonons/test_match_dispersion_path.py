import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
import pytest
from matched_dispersion_path import reciprocal_path,require_matching_paths,NODES

def test_reciprocal_units_nodes_and_rotation():
    cell=np.array([[4,.2,.3],[.1,5,.4],[.2,.3,6.]])
    path=reciprocal_path(cell)
    assert path['q_fractional'].shape==(201,3)
    np.testing.assert_allclose(cell@path['reciprocal_rows_inverse_A'].T,2*np.pi*np.eye(3),atol=1e-14)
    np.testing.assert_array_equal(path['q_fractional'][path['node_indices']],NODES)
    assert np.all(np.diff(path['distance_inverse_A'])>0)
    rot=np.array([[0,-1,0],[1,0,0],[0,0,1]])
    rotated=reciprocal_path(cell@rot.T)
    np.testing.assert_allclose(path['distance_inverse_A'],rotated['distance_inverse_A'],atol=1e-13)
    require_matching_paths(path,reciprocal_path(cell))
    with pytest.raises(ValueError):require_matching_paths(path,reciprocal_path(cell*1.01))

def test_reject_invalid_reference_and_resolution():
    for cell in [np.zeros((3,3)),np.eye(2),np.full((3,3),np.nan)]:
        with pytest.raises(ValueError):reciprocal_path(cell)
    for n in [0,-1,True,1.5]:
        with pytest.raises(ValueError):reciprocal_path(np.eye(3),n)
