import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
import pytest
from distortion_paths import make_path
from qe_distortion_convergence import PROFILES,starting_spins
from qe_hubbard_audit import audit_hubbard_spin


def example():
    atoms,_=make_path('LaMnO3',64.,'Q2_xy',.2);profile=PROFILES['LaMnO3'];spins=starting_spins(atoms,profile)
    lines=['iteration # 12','===== HUBBARD OCCUPATIONS =====']
    for i in np.where(atoms.numbers==25)[0]:
        moment=spins[i]*.8;up=(4.8+moment)/2;down=(4.8-moment)/2
        lines.extend([f'Tr[ns({i+1})] (up, down, total) = {up:.5f} {down:.5f} 4.80000',f'Atomic magnetic moment for atom {i+1} = {moment:.5f}'])
    lines+=['total magnetization = 0.00 Bohr mag/cell','convergence has been achieved in 12 iterations','JOB DONE.']
    return atoms,profile,'\n'.join(lines)


def test_final_traces_match_printed_moments_and_afm():
    atoms,profile,text=example();result=audit_hubbard_spin(text,atoms,profile)
    assert result['passed'];np.testing.assert_allclose(abs(np.array(result['hubbard_3d_moment_muB'])),3.2)
    with pytest.raises(ValueError,match='disagree'):
        audit_hubbard_spin(text.replace('= 3.20000','= 0.00000',1),atoms,profile)


def test_initial_or_unfinished_occupations_are_not_final_state():
    atoms,profile,text=example()
    with pytest.raises(ValueError,match='unfinished'):
        audit_hubbard_spin(text.replace('JOB DONE.',''),atoms,profile)
    with pytest.raises(ValueError,match='final SCF iteration'):
        audit_hubbard_spin(text+'\niteration # 13\n',atoms,profile)
