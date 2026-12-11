"""Identity, central differences, analytic dispersion and degenerate-mode guards."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import itertools
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.lj import LennardJones

import matched_phonon_core as core


def perovskite(system):
    species={'SrMnO3':'SrMnO3','LaMnO3':'LaMnO3','CsPbI3_black':'CsPbI3'}[system]
    atoms=Atoms(species,cell=np.eye(3)*4.,pbc=True,scaled_positions=[[.5,.5,.5],[0,0,0],[.5,0,0],[0,.5,0],[0,0,.5]]).repeat((2,2,2))
    spins=np.zeros(len(atoms));idx=np.where(atoms.numbers==25)[0]
    grid=np.rint(atoms.get_scaled_positions()[idx]*2).astype(int)
    if len(idx):
        parity=grid.sum(axis=1) if system=='SrMnO3' else grid[:,2]
        spins[idx]=np.where(parity%2,-1.,1.)*(3. if system=='SrMnO3' else 4.)
    atoms.set_initial_magnetic_moments(spins)
    atoms.positions+=np.random.default_rng(73).normal(0,.013,atoms.positions.shape)
    atoms.set_cell(atoms.cell.array@np.array([[1.02,.02,-.01],[0,.98,.03],[0,0,1.01]]),scale_atoms=True)
    return atoms


@pytest.mark.parametrize('system',['SrMnO3','LaMnO3','CsPbI3_black'])
@pytest.mark.parametrize('repeat',[1,2,3])
def test_distorted_magnetic_atom_identity_survives_supercell_and_displacements(system,repeat):
    pytest.importorskip('phonopy')
    atoms=perovskite(system);ph,mapping=core.build(atoms,[repeat]*3,.005)
    core.assert_displacement_panel(ph)
    assert len(ph.supercell)==40*repeat**3 and len(ph.dataset['first_atoms'])==240
    source=np.asarray(mapping['unit_atom_for_supercell'])
    sc=core.ase_supercell(ph.supercell)
    np.testing.assert_array_equal(sc.numbers,atoms.numbers[source])
    np.testing.assert_array_equal(sc.get_initial_magnetic_moments(),atoms.get_initial_magnetic_moments()[source])
    for i in [0,1,119,239]:
        displaced=core.ase_supercell(ph.supercells_with_displacements[i]);row=ph.dataset['first_atoms'][i]
        expected=np.zeros((len(sc),3));expected[row['number']]=row['displacement']
        np.testing.assert_allclose(displaced.positions-sc.positions,expected,rtol=0,atol=1e-11)
        np.testing.assert_array_equal(displaced.get_initial_magnetic_moments(),sc.get_initial_magnetic_moments())
    # Cartesian displacement orthogonality is distinct from the sheared cell axes.
    positive=[r['displacement'] for r in ph.dataset['first_atoms'][:6:2]]
    np.testing.assert_allclose(positive,np.eye(3)*.005,rtol=0,atol=1e-14)


def test_incomplete_duplicated_or_unequal_displacements_are_rejected():
    pytest.importorskip('phonopy');atoms=perovskite('LaMnO3')
    for kind in ['missing','duplicate','unequal']:
        ph,_=core.build(atoms,[1]*3,.005);dataset=ph.dataset
        if kind=='missing':dataset['first_atoms'].pop()
        elif kind=='duplicate':dataset['first_atoms'][-1]=dataset['first_atoms'][0]
        else:dataset['first_atoms'][1]['displacement']*=2
        ph.dataset=dataset
        with pytest.raises(ValueError):core.assert_displacement_panel(ph)


def test_cartesian_central_forces_recover_independent_fcc_spring_dispersion():
    pytest.importorskip('phonopy')
    epsilon,sigma=.01,3.4;radius=2**(1/6)*sigma;unit=bulk('Ar','fcc',a=radius*2**.5)
    unit.set_initial_magnetic_moments([0.]);translations=[]
    for offset in itertools.product([-1,0,1],repeat=3):
        vec=np.asarray(offset)@unit.cell.array
        if abs(np.linalg.norm(vec)-radius)<1e-9:translations.append((np.asarray(offset),vec/radius))
    assert len(translations)==12
    qpoints=np.asarray([[0,0,0],[.2,.1,.3],[.5,0,0],[.5,.5,0],[.25,.25,.25]])
    errors=[]
    for distance in [.002,.001]:
        ph,_=core.build(unit,[3]*3,distance)
        def forces(cell):
            atoms=core.ase_supercell(cell);atoms.calc=LennardJones(epsilon=epsilon,sigma=sigma,rc=4.5)
            return atoms.get_forces()
        data,metrics=core.reconstruct(ph,[forces(c) for c in ph.supercells_with_displacements],forces(ph.supercell),qpoints)
        analytic=[]
        for q in qpoints:
            matrix=sum(72*epsilon/radius**2*np.outer(v,v)*(1-np.cos(2*np.pi*np.dot(q,t))) for t,v in translations)/unit.get_masses()[0]
            SI_factor=np.sqrt(1.602176634e-19/(1e-20*1.66053906660e-27))/(2*np.pi*1e12)
            assert ph.unit_conversion_factor==pytest.approx(SI_factor,rel=2e-6)
            analytic.append(np.sqrt(np.maximum(np.linalg.eigvalsh(matrix),0))*SI_factor)
        error=float(abs(data['frequencies_THz']-analytic).max());errors.append(error)
        assert error<2e-5 and metrics['corrected_ASR_residual_eV_per_A2']<1e-10
    assert errors[1]<errors[0]


def test_degenerate_rotation_and_complex_phase_preserve_mode_subspace():
    f=np.asarray([[0.,0.,1.]])
    identity=np.eye(3,dtype=complex)[None,:,:]
    rotated=np.array([[1,1j,0],[1j,1,0],[0,0,2**.5]],complex)/2**.5;rotated[:,2]*=np.exp(.73j)
    result=core.mode_comparison(f,rotated[None,:,:],f,identity)
    assert result['mean_degenerate_subspace_squared_overlap']==pytest.approx(1.)
    assert result['mean_matched_mode_squared_overlap']<1.
    assert result['overlap_matched_frequency_RMSE_THz']==0.


def test_degeneracy_does_not_chain_into_a_wide_frequency_band():
    f=np.asarray([[0.,.04,.08,.12]]);v=np.eye(4)[None,:,:]
    result=core.mode_comparison(f,v,f,v)
    assert [r['reference_modes'] for r in result['per_q'][0]['subspaces']]==[[0,1],[2,3]]
    assert all(r['reference_frequency_span_THz']<=.05 for r in result['per_q'][0]['subspaces'])


def test_mode_shape_normalization_and_frequency_order_are_required():
    f=np.array([[0.,1.,2.]]);v=np.eye(3)[None,:,:]
    with pytest.raises(ValueError):core.mode_comparison(f,v,f[:,:2],v)
    with pytest.raises(AssertionError):core.mode_comparison(f,2*v,f,v)
    with pytest.raises(ValueError):core.mode_comparison(f[:,::-1],v,f,v)
    result=core.mode_comparison(f-.2,v,f,v)
    assert result['sorted_frequency_RMSE_THz']==pytest.approx(.2)


def test_numerical_convergence_requires_maximum_and_rms_on_same_grid():
    f=np.zeros((64,120));g=f.copy();g[0,0]=.021
    assert not core.convergence(f,g,'displacement')['passed']
    assert core.convergence(f,f,'supercell')['passed']
    with pytest.raises(ValueError):core.convergence(f,g[:,:119],'supercell')
