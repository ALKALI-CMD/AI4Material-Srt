"""Representation checks for periodic edges, including skew cells/self images."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import math
import pytest
from build_attribution_viewer_20261119 import periodic_vector


def test_nonorthogonal_image_uses_lattice_rows():
    cell = [[2., .3, .1], [.2, 3., .4], [.5, .6, 4.]]
    positions = [[.2, .1, .3], [1.8, .4, .2]]
    vector = periodic_vector(positions, cell, [0, 1, [-1, 1, 0]])
    assert vector == pytest.approx([-.2, 3., .2])
    reverse = periodic_vector(positions, cell, [1, 0, [1, -1, 0]])
    assert reverse == pytest.approx([-v for v in vector])


def test_self_image_is_nonzero_edge():
    v = periodic_vector([[.4, .2, .7]], [[2., 0., 0.], [0., 3., 0.], [0., 0., 4.]], [0, 0, [0, -1, 1]])
    assert math.hypot(*v) == 5.


def test_integer_cell_relabel_preserves_physical_edge():
    cell = [[2., .3, .1], [.2, 3., .4], [.5, .6, 4.]]
    p = [[.2, .1, .3], [1.8, .4, .2]]
    old = periodic_vector(p, cell, [0, 1, [-1, 1, 0]])
    q = [p[0], [p[1][a]+cell[2][a] for a in range(3)]]
    assert periodic_vector(q, cell, [0, 1, [-1, 1, -1]]) == pytest.approx(old)


@pytest.mark.parametrize('key', [[0, 2, [0, 0, 0]], [-1, 0, [0, 0, 0]], [0, 1, [.5, 0, 0]], [0, 1, [0, 0]]])
def test_invalid_identity_or_image_rejected(key):
    with pytest.raises(ValueError):
        periodic_vector([[0., 0., 0.], [1., 0., 0.]], [[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]], key)
