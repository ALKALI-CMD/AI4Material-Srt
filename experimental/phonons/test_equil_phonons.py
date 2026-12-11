"""Independent analytic spring test, plus compact/full reconstruction agreement."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import itertools
import numpy as np
from ase.build import bulk
from ase.calculators.lj import LennardJones
from equilibrium_phonons import build,calculate_forces,reconstruct


def test_compact_no_symmetry_dispersion_matches_analytic_fcc():
    epsilon,sigma=.01,3.4;radius=2**(1/6)*sigma
    atoms=bulk('Ar','fcc',a=radius*2**.5)
    case=dict(supercell=[3,3,3],distance_A=.001)
    ph=build(atoms,case);calc=LennardJones(epsilon=epsilon,sigma=sigma,rc=4.5)
    baseline=calculate_forces(calc,ph.supercell)
    forces=[calculate_forces(calc,s) for s in ph.supercells_with_displacements]
    raw,compact=reconstruct(ph,forces,baseline)
    assert compact.shape==(1,27,3,3)
    q=np.array([[0,0,0],[.2,.1,.3],[.5,0,0],[.5,.5,0],[.25,.25,.25]])
    actual=ph.run_qpoints(q).frequencies.copy();neighbours=[]
    for offset in itertools.product([-1,0,1],repeat=3):
        vector=np.array(offset)@atoms.cell.array
        if abs(np.linalg.norm(vector)-radius)<1e-9:neighbours.append((np.array(offset),vector/radius))
    assert len(neighbours)==12
    expected=[]
    for point in q:
        matrix=sum(72*epsilon/radius**2*np.outer(v,v)*(1-np.cos(2*np.pi*np.dot(point,t))) for t,v in neighbours)/atoms.get_masses()[0]
        expected.append(np.sqrt(np.maximum(np.linalg.eigvalsh(matrix),0))*ph.unit_conversion_factor)
    np.testing.assert_allclose(actual,expected,atol=2e-5,rtol=0)
    full_ph=build(atoms,case);reconstruct(full_ph,forces,baseline,full=True)
    np.testing.assert_allclose(actual,full_ph.run_qpoints(q).frequencies,atol=2e-6,rtol=0)


def test_actual_multisite_cell_not_reduced_and_baseline_cancels():
    atoms=bulk('Ar','fcc',a=2**(1/6)*3.4*2**.5).repeat((2,1,1))
    atoms.positions[1]+=[.014,-.007,.003]
    case=dict(supercell=[3,3,3],distance_A=.001)
    ph=build(atoms,case);assert len(ph.primitive)==2
    calc=LennardJones(epsilon=.01,sigma=3.4,rc=4.5)
    baseline=calculate_forces(calc,ph.supercell)
    assert np.linalg.norm(baseline)>1e-5
    forces=np.array([calculate_forces(calc,s) for s in ph.supercells_with_displacements])
    _,compact=reconstruct(ph,forces,baseline);assert compact.shape==(2,54,3,3)
    q=np.array([[0,0,0],[.2,.1,.3],[.5,0,0]])
    a=ph.run_qpoints(q).frequencies.copy()
    full_ph=build(atoms,case);reconstruct(full_ph,forces,baseline,full=True)
    np.testing.assert_allclose(a,full_ph.run_qpoints(q).frequencies,atol=2e-6,rtol=0)
    shifted=build(atoms,case);offset=np.array([.03,-.02,.01])
    _,fc=reconstruct(shifted,forces+offset,baseline+offset)
    np.testing.assert_allclose(fc,compact,atol=1e-12,rtol=0)
