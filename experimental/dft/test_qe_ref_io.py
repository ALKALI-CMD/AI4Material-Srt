import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import pytest
from ase import units
from qe_reference_io import parse_total_output


OUTPUT='''convergence has been achieved in 10 iterations
! total energy = -1.0 Ry
Forces acting on atoms (cartesian axes, Ry/au):
atom 1 type 1 force = 1.0 0.0 0.0
The non-local contrib. to forces
atom 1 type 1 force = 99.0 0.0 0.0
Total force = 1.0
total stress (Ry/bohr**3) (kbar) P=0.0
0 0 0 0 0 0
0 0 0 0 0 0
0 0 0 0 0 0
JOB DONE.
'''


def test_total_force_is_not_replaced_by_verbose_component():
    value=parse_total_output(OUTPUT,1)
    u=units.create_units('2006')
    assert value['forces_eV_per_A'][0][0]==pytest.approx(u.Ry/u.Bohr)
    assert value['energy_total_eV']==pytest.approx(-u.Ry)


def test_incomplete_run_is_not_accepted():
    with pytest.raises(ValueError,match='SCF did not finish'):
        parse_total_output(OUTPUT.replace('JOB DONE.',''),1)
