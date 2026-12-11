import importlib.util
from pathlib import Path
import numpy as np
import pytest
from ase import Atoms
from ase.io import write

spec = importlib.util.spec_from_file_location('file_entry', Path(__file__).with_name('attribute_structure.py'))
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


def test_skew_cell_periodic_edge_and_self_image():
    atoms = Atoms('HO', positions=[[.1,.2,.3],[1.2,1.1,.9]], cell=[[2,0,0],[.5,2,0],[.3,.2,2]], pbc=True)
    ends, distances = entry.edge_geometry(atoms, [(0,1,(0,1,-1)),(0,0,(1,0,0))])
    expected = atoms.positions[1] + atoms.cell[1]-atoms.cell[2]
    assert ends[0][1] == pytest.approx(expected)
    assert distances == pytest.approx([np.linalg.norm(expected-atoms.positions[0]),2])
    assert entry.allocate_endpoints([(0,1,(0,1,-1)),(0,0,(1,0,0))],[-4,3],2) == pytest.approx([1,-2])


@pytest.mark.parametrize('keys', [[(0,1,(1,0,0)),(1,0,(-1,0,0))],[(0,2,(0,0,0))],[(0,1,(.5,0,0))]])
def test_reject_invalid_or_duplicate_edges(keys):
    atoms=Atoms('H2',positions=[[0,0,0],[1,0,0]],cell=[3,3,3],pbc=True)
    with pytest.raises(ValueError): entry.edge_geometry(atoms,keys)


def test_nonperiodic_image_is_not_silently_displayed():
    atoms=Atoms('H2',positions=[[0,0,0],[1,0,0]])
    with pytest.raises(ValueError,match='nonperiodic'):entry.edge_geometry(atoms,[(0,1,(1,0,0))])


def test_multiframe_input_requires_selection(tmp_path):
    a=Atoms('H2',positions=[[0,0,0],[1,0,0]],cell=[3,3,3],pbc=True)
    b=a.copy();b.positions[1,0]=1.2
    path=tmp_path/'trajectory.extxyz';write(path,[a,b])
    with pytest.raises(ValueError,match='Multiple'):entry.load_structure(path)
    assert entry.load_structure(path,1).positions==pytest.approx(b.positions)


def test_order_and_skew_cell_survive_file_loading(tmp_path):
    a=Atoms('HOH',positions=[[0,0,0],[1,0,0],[0,1,0]],cell=[[3,0,0],[1,3,0],[.1,.2,3]],pbc=True)
    path=tmp_path/'input.extxyz';write(path,a)
    b=entry.load_structure(path)
    assert b.get_chemical_symbols()==['H','O','H']
    assert b.cell.array==pytest.approx(a.cell.array)


def test_empty_graph_rejected():
    with pytest.raises(ValueError,match='no edges'):entry.edge_geometry(Atoms('H'),[])


@pytest.mark.parametrize('format,name',[('cif','input.cif'),('vasp','POSCAR')])
def test_cif_and_poscar_preserve_structure(tmp_path,format,name):
    a=Atoms('SrMnO3',positions=[[0,0,0],[1.9,1.9,1.9],[1.9,1.9,0],[1.9,0,1.9],[0,1.9,1.9]],cell=[3.8]*3,pbc=True)
    path=tmp_path/name;write(path,a,format=format)
    b=entry.load_structure(path)
    assert b.get_chemical_symbols()==a.get_chemical_symbols()
    assert b.cell.array==pytest.approx(a.cell.array,abs=1e-12)
    assert b.positions==pytest.approx(a.positions,abs=1e-12)


def test_partial_cif_occupancy_rejected(tmp_path):
    path=tmp_path/'partial.cif'
    path.write_text('''data_partial
_cell_length_a 4
_cell_length_b 4
_cell_length_c 4
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
H1 H 0 0 0 0.5
''')
    with pytest.raises(ValueError,match='occupied'):entry.load_structure(path)
