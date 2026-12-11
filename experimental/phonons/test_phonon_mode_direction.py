import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'.physics-packages/phonopy-4.10'))
import numpy as np
import phonopy
from phonopy.structure.atoms import PhonopyAtoms
from phonon_mode_direction import mode_direction
import pytest


def chain():
    atom = PhonopyAtoms(symbols=['Ar'], cell=np.diag([3.,4.,5.]), scaled_positions=[[.173,.1,.23]], masses=[40.])
    ph = phonopy.Phonopy(atom, np.diag([3,1,1]), primitive_matrix=np.eye(3), is_symmetry=False)
    fc = np.zeros((1,3,3,3)); spring = np.diag([-4.,1.,1.])
    mapping = ph.supercell.s2u_map
    origin = ph.primitive.p2s_map[0]
    assert origin == 0 and len(mapping) == 3
    fc[0,0] = 2*spring; fc[0,1] = -spring; fc[0,2] = -spring
    ph.force_constants = fc
    return ph


def test_nonzero_basis_phase_mass_and_negative_curvature():
    ph = chain()
    cell, direction, proof = mode_direction(ph, [.5,0,0], 0, [2,1,1])
    assert len(cell) == 2
    np.testing.assert_allclose(direction[:,1:], 0., atol=1e-12)
    np.testing.assert_allclose(direction[0], -direction[1], atol=1e-12)
    assert proof['frequency_THz'] < 0
    np.testing.assert_allclose(proof['effective_mass_amu'], 80., atol=1e-10)
    # Two periodic bonds of spring constant -4, with displacements +/-Q:
    # E(Q)=(-4)*(2Q)^2, so d2E/dQ2=-32 eV/A^2.
    np.testing.assert_allclose(proof['predicted_curvature_eV_per_A2'], -32., atol=1e-10)


def test_incommensurate_cell_is_rejected():
    with pytest.raises(ValueError, match='commensurate'):
        mode_direction(chain(), [.5,0,0], 0, [3,1,1])
