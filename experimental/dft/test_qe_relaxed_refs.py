"""Scientific failure guards for independent relaxed DFT references."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import copy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from ase import Atoms

import qe_identity_reference as ref
from qe_relaxed_references import plan_starts, select_reference, compare_convergence


def fixture():
    atoms = Atoms('LaMnO3', cell=np.eye(3)*4., pbc=True,
        scaled_positions=[[.5,.5,.5],[0,0,0],[.5,0,0],[0,.5,0],[0,0,.5]]).repeat((2,2,2))
    mn = np.where(atoms.numbers == 25)[0]
    spins = np.zeros(len(atoms)); spins[mn] = np.where(np.rint(atoms.get_scaled_positions()[mn,2]*2).astype(int)%2, -4., 4.)
    atoms.set_initial_magnetic_moments(spins)
    labels = [s if m >= 0 else s+'1' for s,m in zip(atoms.get_chemical_symbols(), spins)]
    identity = dict(numbers=atoms.numbers.tolist(), labels=labels, initial_magnetic_moments_muB=spins.tolist())
    profile = dict(functional='PBE', U_eV=3.5, order='A-AFM-z', initial_Mn_muB=4.)
    return atoms, identity, profile


def xml_fixture(path, atoms, identity, opt=True, scf=True):
    root = ET.Element('espresso'); output = ET.SubElement(root, 'output')
    info = ET.SubElement(output, 'convergence_info')
    for name, flag in [('scf_conv', scf), ('opt_conv', opt)]:
        ET.SubElement(ET.SubElement(info, name), 'convergence_achieved').text = str(flag).lower()
    structure = ET.SubElement(output, 'atomic_structure', nat=str(len(atoms)))
    positions = ET.SubElement(structure, 'atomic_positions')
    for i, (label, p) in enumerate(zip(identity['labels'], atoms.positions/ref.QE_BOHR_A)):
        ET.SubElement(positions, 'atom', index=str(i+1), name=label).text = ' '.join(map(str,p))
    cell = ET.SubElement(structure, 'cell')
    for i,p in enumerate(atoms.cell.array/ref.QE_BOHR_A): ET.SubElement(cell, 'a'+str(i+1)).text = ' '.join(map(str,p))
    ET.SubElement(ET.SubElement(output, 'total_energy'), 'etot').text = '-10'
    ET.SubElement(output, 'forces').text = ' '.join(['0']*(3*len(atoms)))
    ET.SubElement(output, 'stress').text = ' '.join(['0']*9)
    ET.ElementTree(root).write(path)
    return root


def magnetic_text(identity):
    lines = ['iteration # 12', '===== HUBBARD OCCUPATIONS =====']
    for i, m in enumerate(identity['initial_magnetic_moments_muB']):
        if m:
            value = m*.8; up, down = (4.8+value)/2, (4.8-value)/2
            lines += [f'Tr[ns({i+1})] (up, down, total) = {up:.5f} {down:.5f} 4.80000',
                      f'Atomic magnetic moment for atom {i+1} = {value:.5f}']
    return '\n'.join(lines+['total magnetization = 0.00 Bohr mag/cell',
        'convergence has been achieved in 12 iterations', 'JOB DONE.'])


def final_text(atoms, identity):
    lines = ['iteration # 12', 'convergence has been achieved in 12 iterations',
        'bfgs converged in 16 scf cycles and 14 bfgs steps', 'End of BFGS Geometry Optimization',
        'Begin final coordinates', 'CELL_PARAMETERS (angstrom)']
    lines += [' '.join(map(str,p)) for p in atoms.cell.array]
    lines += ['ATOMIC_POSITIONS (crystal)']
    lines += [label+' '+' '.join(map(str,p)) for label,p in zip(identity['labels'], atoms.get_scaled_positions(wrap=False))]
    return '\n'.join(lines+['End final coordinates', 'JOB DONE.'])


def test_input_preserves_magnetic_species_after_arbitrary_motion_and_cell_change(tmp_path):
    atoms, identity, profile = fixture()
    atoms.positions += np.random.default_rng(3).normal(0,.02,atoms.positions.shape)
    atoms.set_cell(atoms.cell.array @ np.array([[1.02,.01,0],[0,.99,.02],[0,0,1.01]]), scale_atoms=True)
    level = dict(ecutwfc_Ry=95, ecutrho_Ry=1140, kmesh=[4]*3)
    metadata = {s:dict(filename=s+'.UPF') for s in set(atoms.get_chemical_symbols())}
    for stage in ['vc-relax','scf']:
        text, actual, data = ref.make_input(atoms,profile,level,tmp_path,metadata,tmp_path,stage)
        assert actual == identity
        assert 'HUBBARD (ortho-atomic)' in text and 'U Mn1-3d 3.5' in text
        assert data['system']['nosym'] and data['system']['noinv']
        if stage == 'vc-relax': assert data['cell']['cell_dofree'] == 'all'


def test_final_geometry_requires_bfgs_and_both_xml_convergences(tmp_path):
    atoms, identity, _ = fixture(); path = tmp_path/'reference.xml'
    atoms.positions += np.random.default_rng(9).normal(0,.01,atoms.positions.shape)
    xml_fixture(path,atoms,identity); text = final_text(atoms,identity)
    recovered, _ = ref.final_geometry(text,path,identity)
    np.testing.assert_allclose(recovered.positions,atoms.positions,atol=1e-12)
    bad_texts = [text.replace('bfgs converged','bfgs failed'),
        text.replace('bfgs converged in 16 scf cycles and 14 bfgs steps','The maximum number of steps has been reached.'),
        text.replace('JOB DONE.',''), text+'\niteration # 13',
        text.replace('End final coordinates',''), text+'\nMaximum CPU time exceeded']
    for bad in bad_texts:
        with pytest.raises(ValueError): ref.final_geometry(bad,path,identity)
    for opt,scf in [(False,True),(True,False)]:
        xml_fixture(path,atoms,identity,opt,scf)
        with pytest.raises(ValueError): ref.final_geometry(text,path,identity)


def test_final_geometry_rejects_identity_and_xml_coordinate_mismatch(tmp_path):
    atoms, identity, _ = fixture(); path = tmp_path/'reference.xml'; text = final_text(atoms,identity)
    xml_fixture(path,atoms,identity)
    changed = copy.deepcopy(identity); changed['labels'][1] = 'Mn1'
    with pytest.raises(ValueError,match='identity'): ref.final_geometry(text,path,changed)
    atoms.positions[4,0] += .001; xml_fixture(path,atoms,identity)
    with pytest.raises(AssertionError): ref.final_geometry(text,path,identity)


def test_xml_units_atom_order_and_optimization_are_checked(tmp_path):
    atoms, identity, _ = fixture(); path=tmp_path/'reference.xml'
    root=xml_fixture(path,atoms,identity)
    force=np.zeros((40,3));force[1,2]=1e-5;stress=np.eye(3)*1e-6
    root.find('output/forces').text=' '.join(map(str,force.ravel()))
    root.find('output/stress').text=' '.join(map(str,stress.ravel()))
    ET.ElementTree(root).write(path)
    _,_,p=ref.parse_xml(path,require_optimization=True)
    assert p['energy_total_eV'] == pytest.approx(-272.113839206753)
    assert p['forces_eV_per_A'][1][2] == pytest.approx(1e-5*ref.U.Hartree/ref.U.Bohr)
    assert p['stress_tension_positive_GPa'][0][0] < 0
    root.find('output/atomic_structure/atomic_positions/atom').set('index','2')
    ET.ElementTree(root).write(path)
    with pytest.raises(ValueError,match='indices'): ref.parse_xml(path)


def test_spin_audit_follows_identity_and_rejects_changed_pattern_or_stale_iterations():
    atoms,identity,profile=fixture(); text=magnetic_text(identity)
    assert ref.audit_spin(text,identity,profile)['passed']
    flipped=copy.deepcopy(identity);flipped['initial_magnetic_moments_muB']=(-np.asarray(identity['initial_magnetic_moments_muB'])).tolist()
    assert ref.audit_spin(magnetic_text(flipped),identity,profile)['passed']
    wrong=copy.deepcopy(identity); indices=np.where(atoms.numbers==25)[0]
    wrong['initial_magnetic_moments_muB'][indices[0]]*=-1
    wrong['initial_magnetic_moments_muB'][indices[1]]*=-1
    assert not ref.audit_spin(magnetic_text(wrong),identity,profile)['passed']
    with pytest.raises(ValueError): ref.audit_spin(text+'\niteration # 13',identity,profile)
    with pytest.raises(ValueError,match='moment disagree'):
        ref.audit_spin(text.replace('= 3.20000','= 0.00000',1),identity,profile)


def test_stationarity_checks_force_norm_and_shear_not_only_components_or_pressure():
    p=dict(forces_eV_per_A=np.zeros((40,3)).tolist(),stress_tension_positive_GPa=np.zeros((3,3)).tolist())
    assert ref.stationary(p)['passed']
    p['forces_eV_per_A'][0]=[.0013]*3
    assert not ref.stationary(p)['passed']
    p['forces_eV_per_A'][0]=[0]*3;p['stress_tension_positive_GPa'][0][1]=.0201
    assert not ref.stationary(p)['passed']


def test_both_declared_starts_preserve_grid_coverage_and_atom_spin_identities():
    atoms,identity,_=fixture();jobs=[];predictions={}
    for i in range(17):
        a=atoms.copy();a.positions[2,0]+=.01*i
        jobs.append(dict(key=f'job{i:02d}',structure=ref.record(a),
            initial_magnetic_moments_muB=identity['initial_magnetic_moments_muB'],
            aliases=[dict(amplitude=0)]*4 if i==0 else [dict(amplitude=i)]))
        predictions[f'job{i:02d}']=dict(energy_total_eV=-float(i))
    starts=plan_starts(jobs,predictions,74291,.01)
    assert starts[0]['source_grid_key']=='job16'
    assert starts[1]['source_grid_key']=='job00'
    for s in starts: assert s['structure']['initial_magnetic_moments_muB']==identity['initial_magnetic_moments_muB']
    displacement=np.asarray(starts[1]['structure']['positions_A'])-atoms.positions
    assert np.linalg.norm(displacement)>0
    np.testing.assert_allclose(displacement.mean(axis=0),0.,atol=1e-14)
    assert starts==plan_starts(jobs,predictions,74291,.01)
    with pytest.raises(ValueError):plan_starts(jobs[:-1],predictions,74291,.01)
    bad=copy.deepcopy(jobs);bad[-1]=bad[0]
    with pytest.raises(ValueError):plan_starts(bad,predictions,74291,.01)


def test_reference_choice_does_not_drop_failed_or_missing_branch():
    a=dict(branch='grid_minimum',passed=True,magnetic_audit=dict(passed=True),
        stationarity=dict(passed=True),prediction=dict(energy_total_eV=-10.))
    b=dict(copy.deepcopy(a),branch='cubic_rattle');b['prediction']['energy_total_eV']=-11.
    assert select_reference([a,b])['branch']=='cubic_rattle'
    for field in ['magnetic_audit','stationarity']:
        bad=copy.deepcopy(b);bad[field]['passed']=False
        with pytest.raises(ValueError):select_reference([a,bad])
    with pytest.raises(ValueError):select_reference([a])


def test_refined_reference_checks_energy_force_and_stress():
    limits=dict(absolute_energy_eV_per_atom=.001,force_max_component_eV_per_A=.01,stress_max_component_GPa=.05)
    base=dict(energy_total_eV=-100.,forces_eV_per_A=np.zeros((40,3)).tolist(),stress_tension_positive_GPa=np.zeros((3,3)).tolist())
    assert compare_convergence(base,base,40,limits)['passed']
    for field in ['energy','force','stress']:
        probe=copy.deepcopy(base)
        if field=='energy':probe['energy_total_eV']+=.041
        elif field=='force':probe['forces_eV_per_A'][3][1]=.0101
        else:probe['stress_tension_positive_GPa'][2][0]=.0501
        assert not compare_convergence(base,probe,40,limits)['passed']


def test_xml_text_comparison_uses_reported_precision_not_physical_gate():
    text='''! total energy = -100.12345678 Ry
Forces acting on atoms
atom 1 type 1 force = 0.00000000 0.00000000 0.00000001
Total force = 0.0
total stress (Ry/bohr**3) (kbar)
-0.00011624 0.00000000 0.00000000 -17.10 0.00 0.00
0.00000000 -0.00011624 0.00000000 0.00 -17.10 0.00
0.00000000 0.00000000 -0.00011624 0.00 0.00 -17.10
'''
    limits=ref.printed_tolerances(text,1)
    assert 7e-5 < limits['stress_tension_positive_GPa'] < 8e-5
    assert limits['forces_eV_per_A'] < 1.4e-7
    assert limits['energy_total_eV'] < 7.1e-8
    finer=text.replace('-0.00011624','-0.000116240000')
    # All stress components must have the finer precision, including zeros.
    finer=finer.replace('0.00000000','0.000000000000')
    assert ref.printed_tolerances(finer,1)['stress_tension_positive_GPa'] < 1e-8
