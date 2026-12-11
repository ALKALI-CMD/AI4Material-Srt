import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
import pytest
from ase import Atoms
from scipy.spatial.transform import Rotation
from perovskite_geometry import analyze,make_reference


def cubic(n=1, mode=None, amplitude=.06):
    a=4.
    symbols=[];positions=[]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                cell=np.array([i,j,k]);base=a*cell
                symbols.extend(['Sr','Mn']);positions.extend([base+a/2,base])
                for axis in np.eye(3):
                    v=a/2*axis
                    parity = (-1)**(i+j+(k if mode=='R' else 0))
                    displacement=np.cross([0,0,parity*amplitude],v) if mode else np.zeros(3)
                    symbols.append('O');positions.append(base+v+displacement)
    return Atoms(symbols,positions=positions,cell=np.eye(3)*n*a,pbc=True)


def test_primitive_cell_has_six_periodic_neighbours_and_zero_distortion():
    atoms=cubic()
    result=analyze(atoms,make_reference(atoms,'Mn','O'))
    assert result['corner_sharing_topology']
    assert result['local_octahedron_quality']
    site=result['sites'][0]
    assert len(site['neighbour_atom_indices'])==6
    assert len(set(site['neighbour_atom_indices']))==3
    assert site['bond_lengths_A']==pytest.approx([2.]*6)
    assert result['mean_BXB_angle_degrees']==pytest.approx(180.)
    assert result['mean_rotation_magnitude_degrees']<1e-9
    assert result['mean_JT_amplitude_A']<1e-12
    assert result['R_vector_degrees'] is None  # odd cell cannot host R order


@pytest.mark.parametrize('mode',['M','R'])
def test_known_inphase_and_antiphase_patterns(mode):
    reference=make_reference(cubic(2),'Mn','O')
    result=analyze(cubic(2,mode),reference)
    angle=np.degrees(np.arctan(.06))
    assert result['corner_sharing_topology'] and result['local_octahedron_quality']
    assert result['mean_rotation_magnitude_degrees']==pytest.approx(angle)
    np.testing.assert_allclose(result['M_components_degrees'],[0,0,angle if mode=='M' else 0],atol=1e-10)
    np.testing.assert_allclose(result['R_vector_degrees'],[0,0,angle if mode=='R' else 0],atol=1e-10)


def test_periodic_wrapping_and_rigid_rotation_preserve_observables():
    reference_atoms=cubic(2)
    atoms=cubic(2,'R')
    expected=analyze(atoms,make_reference(reference_atoms,'Mn','O'))
    rotation=Rotation.from_rotvec([.13,-.6,.21]).as_matrix()
    for obj in [atoms,reference_atoms]:
        obj.positions=obj.positions@rotation.T+[2.3,-.2,.9]
        obj.set_cell(obj.cell.array@rotation.T)
    atoms.positions+=np.random.default_rng(91).integers(-2,3,size=(len(atoms),3))@atoms.cell.array
    result=analyze(atoms,make_reference(reference_atoms,'Mn','O'))
    assert result['corner_sharing_topology'] and result['local_octahedron_quality']
    np.testing.assert_allclose(result['R_vector_degrees'],expected['R_vector_degrees'],atol=1e-9)
    assert result['mean_JT_amplitude_A']==pytest.approx(expected['mean_JT_amplitude_A'],abs=1e-10)
    assert result['mean_BXB_angle_degrees']==pytest.approx(expected['mean_BXB_angle_degrees'])


def test_repeat_cell_and_known_orthorhombic_bond_lengths():
    atoms=cubic(2)
    atoms.set_cell(atoms.cell*np.array([1.1, .95, 1.]),scale_atoms=True)
    result=analyze(atoms,make_reference(atoms,'Mn','O'))
    q2=np.sqrt(2)*(.3)
    q3=np.sqrt(2/3)*(-.1)
    assert result['mean_JT_amplitude_A']==pytest.approx(np.hypot(q2,q3))
    assert result['sites'][0]['sorted_Q2_A']==pytest.approx(q2)
    bigger=atoms.repeat((2,1,1))
    repeated=analyze(bigger,make_reference(bigger,'Mn','O'))
    assert repeated['mean_JT_amplitude_A']==pytest.approx(result['mean_JT_amplitude_A'])
    assert repeated['mean_BXB_angle_degrees']==pytest.approx(180.)


def test_chain_B_topology_does_not_get_perovskite_order_parameters():
    atoms=Atoms(['Sr','Mn','O','O','O'],positions=[[10,10,2],[0,0,0],[2,0,0],[0,2,0],[-2,0,0]],
                cell=[20,20,4],pbc=True)
    reference=make_reference(atoms,'Mn','O')
    assert not reference['regular_B_grid']
    assert 'fallback' in reference['axis_basis_origin']
    result=analyze(atoms,reference)
    assert result['R_vector_degrees'] is None
    assert result['M_components_degrees']==[None,None,None]
