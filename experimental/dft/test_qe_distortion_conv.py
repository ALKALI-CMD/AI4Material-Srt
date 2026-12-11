"""Check AFM geometry, input roundtrip, and final-spin acceptance independently."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import io
import numpy as np
from ase.io import read
from distortion_paths import make_path
from qe_distortion_convergence import PROFILES,starting_spins,make_input,magnetic_audit


def test_afm_parities_and_roundtrip(tmp_path):
    for formula,order in [('SrMnO3','G-AFM'),('LaMnO3','A-AFM-z')]:
        atoms,_=make_path(formula,64.,'R_xy_M_z',6.)
        profile=PROFILES[formula];spins=starting_spins(atoms,profile)
        at_grid={tuple(np.rint(atoms.positions[i]/4).astype(int)):spins[i] for i in np.where(atoms.numbers==25)[0]}
        assert at_grid[(0,0,0)]==-at_grid[(0,0,1)]
        assert (at_grid[(0,0,0)]==-at_grid[(1,0,0)])==(order=='G-AFM')
        record=dict(numbers=atoms.numbers.tolist(),cell_A=atoms.cell.array.tolist(),positions_A=atoms.positions.tolist())
        text,_,_=make_input(record,profile,dict(ecutwfc_Ry=80,ecutrho_Ry=960,kmesh=[3]*3),tmp_path,{e:dict(filename=e+'.UPF') for e in set(atoms.get_chemical_symbols())})
        reconstructed=read(io.StringIO(text),format='espresso-in')
        np.testing.assert_allclose(reconstructed.positions,atoms.positions,rtol=0,atol=1e-9)
        np.testing.assert_array_equal(reconstructed.numbers,atoms.numbers)
        assert 'U Mn-3d' in text and 'U Mn1-3d' in text and 'tot_magnetization' not in text
        assert f"= {profile['initial_Mn_muB']}" in text and f"= {-profile['initial_Mn_muB']}" in text


def test_final_magnetism_needs_actual_nonzero_afm_sites():
    atoms,_=make_path('LaMnO3',64.,'Q2_xy',.2);profile=PROFILES['LaMnO3']
    expected=starting_spins(atoms,profile)
    def output(values):return '\n'.join(f' atom: {i+1} charge: 5.0 magn: {v:.8f} constr: 0.0' for i,v in enumerate(values))+'\n total magnetization = 0.0 Bohr mag/cell\n'
    assert magnetic_audit(output(expected*.8),atoms,profile)['passed']
    assert magnetic_audit(output(-expected*.8),atoms,profile)['passed']
    assert not magnetic_audit(output(abs(expected)),atoms,profile)['passed']
    assert not magnetic_audit(output(expected*0),atoms,profile)['passed']
    assert not magnetic_audit('SCF converged',atoms,profile)['passed']
