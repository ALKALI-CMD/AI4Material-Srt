"""QE reference IO with immutable atom/spin identities across ionic motion.

No magnetic sublattice is inferred from relaxed or displaced coordinates.
XML values use Hartree/Bohr; printed PW values use Rydberg/Bohr.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import io
import re
import xml.etree.ElementTree as ET

import numpy as np
from ase import Atoms, units
from ase.io import read as ase_read, write as ase_write
import ase.io.espresso as espresso

U = units.create_units('2006')
# QE 7.5 Modules/constants.f90 converts input angstrom coordinates with this
# value. ASE's CODATA 2006 Bohr differs by 4.8e-9 relative: using it for XML
# geometry would introduce a deterministic coordinate mismatch. E/F/S retain
# the established ASE-2006 reporting convention shared with the original grid.
QE_BOHR_A = .529177210903
NUMBER = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?'
LIMITS = dict(maximum_force_eV_per_A=.002, maximum_stress_component_GPa=.02)


def floats(text):
    return np.asarray([float(v.replace('D', 'E').replace('d', 'e')) for v in text.split()])


def record(atoms):
    return dict(numbers=atoms.numbers.tolist(), cell_A=atoms.cell.array.tolist(),
                positions_A=atoms.positions.tolist(),
                initial_magnetic_moments_muB=atoms.get_initial_magnetic_moments().tolist())


def from_record(value):
    atoms = Atoms(numbers=value['numbers'], cell=value['cell_A'],
                  positions=value['positions_A'], pbc=True)
    atoms.set_initial_magnetic_moments(value['initial_magnetic_moments_muB'])
    return atoms


def validate_spins(numbers, spins, profile):
    numbers, spins = np.asarray(numbers), np.asarray(spins, dtype=float)
    if spins.shape != numbers.shape or not np.isfinite(spins).all():
        raise ValueError('Missing or invalid per-atom spin identity')
    mn = numbers == 25
    if profile['order'] == 'nonspin':
        if np.any(spins != 0): raise ValueError('Nonspin profile has magnetic initialization')
    elif (not mn.any() or np.any(spins[~mn] != 0)
          or not np.allclose(abs(spins[mn]), profile['initial_Mn_muB'], rtol=0, atol=1e-12)
          or abs(spins.sum()) > 1e-10):
        raise ValueError('Invalid balanced Mn sublattice identities')


def make_input(atoms, profile, level, directory, metadata, pseudo_root, calculation='scf'):
    if calculation not in ['scf', 'vc-relax']: raise ValueError('Unsupported reference stage')
    spins = atoms.get_initial_magnetic_moments()
    validate_spins(atoms.numbers, spins, profile)
    system = dict(ibrav=0, input_dft=profile['functional'], ecutwfc=level['ecutwfc_Ry'],
                  ecutrho=level['ecutrho_Ry'], nosym=True, noinv=True)
    if profile['order'] == 'nonspin':
        system.update(nspin=1, occupations='fixed')
    else:
        system.update(nspin=2, occupations='smearing', smearing='gaussian', degauss=.05/U.Ry)
    data = dict(control=dict(calculation=calculation, restart_mode='from_scratch',
        prefix='reference', pseudo_dir=str(pseudo_root/profile['functional']),
        outdir=str(directory/'scratch'), tstress=True, tprnfor=True,
        verbosity='high', disk_io='low', max_seconds=86400), system=system,
        electrons=dict(conv_thr=1e-10, electron_maxstep=200, mixing_beta=.2, diagonalization='david'))
    if calculation == 'vc-relax':
        data['control'].update(nstep=200, etot_conv_thr=1e-8, forc_conv_thr=2e-5)
        data['ions'] = dict(ion_dynamics='bfgs')
        data['cell'] = dict(cell_dynamics='bfgs', cell_dofree='all', press=0., press_conv_thr=.1)
    pseudo = {e: metadata[e]['filename'] for e in set(atoms.get_chemical_symbols())}
    stream = io.StringIO()
    ase_write(stream, atoms, format='espresso-in', input_data=data, pseudopotentials=pseudo,
              kpts=tuple(level['kmesh']), koffset=(0, 0, 0), rescale_magmom_fac=1.)
    text = stream.getvalue()
    labels = [p[0] for p in espresso.get_atomic_positions(text.splitlines(), len(atoms), cell=atoms.cell.array)]
    if profile['order'] != 'nonspin':
        mn_labels = sorted({labels[i] for i in np.where(atoms.numbers == 25)[0]})
        if len(mn_labels) != 2: raise ValueError('Expected two signed Mn species')
        text += '\nHUBBARD (ortho-atomic)\n' + ''.join(f"U {label}-3d {profile['U_eV']}\n" for label in mn_labels)
    recovered = ase_read(io.StringIO(text), format='espresso-in')
    np.testing.assert_array_equal(recovered.numbers, atoms.numbers)
    np.testing.assert_allclose(recovered.positions, atoms.positions, rtol=0, atol=1e-9)
    np.testing.assert_allclose(recovered.cell.array, atoms.cell.array, rtol=0, atol=1e-9)
    # ASE read_espresso_in keys magnetic species by element, collapsing Mn/Mn1.
    # Independently replay the actual QE species labels and namelist indices.
    namelist, cards = espresso.read_fortran_namelist(io.StringIO(text))
    species = espresso.get_atomic_species(cards, n_species=namelist['system']['ntyp'])
    moments_by_label = {item[0]: namelist['system'].get(f'starting_magnetization({i+1})', 0.)
                        for i,item in enumerate(species)}
    if len(moments_by_label) != len(species): raise ValueError('Duplicate QE species labels')
    np.testing.assert_allclose([moments_by_label[label] for label in labels], spins, rtol=0, atol=1e-12)
    return text, dict(numbers=atoms.numbers.tolist(), labels=labels,
                      initial_magnetic_moments_muB=spins.tolist()), data


def assert_scf_finished(text):
    iterations = list(re.finditer(r'iteration #\s+\d+', text))
    converged = list(re.finditer(r'convergence has been achieved', text))
    if (not iterations or not converged or converged[-1].start() < iterations[-1].start()
            or text.rfind('JOB DONE.') < converged[-1].start()):
        raise ValueError('Final electronic iteration is not confirmed converged')
    if re.search(r'convergence NOT achieved|Maximum CPU time exceeded|Error in routine', text, re.I):
        raise ValueError('QE output contains an incomplete or failed calculation')


def printed_tolerances(text, n_atoms):
    """Half a printed last digit, converted in the actual reporting units.

    PW prints stress in Ry/Bohr^3 with fewer significant digits than XML.
    Comparing them at an arbitrary tighter tolerance would reject correct SCFs.
    This is a serialization bound, independent of the physical acceptance gates.
    """
    def half_digit(token):
        mantissa, *exponent = re.split('[EeDd]', token)
        digits = len(mantissa.split('.', 1)[1]) if '.' in mantissa else 0
        return .5*10.**((int(exponent[0]) if exponent else 0)-digits)
    energies = re.findall(r'!\s+total energy\s*=\s*('+NUMBER+r')\s+Ry', text)
    block = text[text.rfind('Forces acting on atoms'):]
    force_rows = re.findall(r'atom\s+\d+\s+type\s+\d+\s+force\s*=\s*('+NUMBER+r')\s+('+NUMBER+r')\s+('+NUMBER+r')', block)[:n_atoms]
    markers = list(re.finditer(r'total\s+stress.*\(kbar\).*\n', text))
    if not energies or len(force_rows) != n_atoms or not markers:
        raise ValueError('Printed E/F/S precision cannot be determined')
    stress_rows = [re.findall(NUMBER, line)[:3] for line in text[markers[-1].end():].splitlines()[:3]]
    if any(len(row) != 3 for row in stress_rows): raise ValueError('Incomplete printed stress')
    return dict(energy_total_eV=half_digit(energies[-1])*U.Ry*1.01+1e-9,
        forces_eV_per_A=max(half_digit(x) for row in force_rows for x in row)*U.Ry/U.Bohr*1.01+1e-12,
        stress_tension_positive_GPa=max(half_digit(x) for row in stress_rows for x in row)*U.Ry/U.Bohr**3/U.GPa*1.01+1e-10)


def parse_xml(path, require_optimization=False):
    root = ET.parse(path).getroot()
    for element in root.iter(): element.tag = element.tag.split('}')[-1]
    output = root.find('output')
    if output is None: raise ValueError('QE XML has no final output')
    for section in ['scf_conv'] + (['opt_conv'] if require_optimization else []):
        flag = output.findtext('convergence_info/' + section + '/convergence_achieved')
        if flag is None or flag.strip().lower() != 'true':
            raise ValueError('QE XML does not confirm ' + section)
    structure = output.find('atomic_structure')
    if structure is None: raise ValueError('Missing final XML structure')
    n = int(structure.attrib['nat']); sites = structure.findall('atomic_positions/atom')
    if len(sites) != n or [int(a.attrib['index']) for a in sites] != list(range(1, n+1)):
        raise ValueError('XML atom indices missing, duplicated or reordered')
    labels = [a.attrib['name'] for a in sites]
    atoms = Atoms(symbols=[espresso.label_to_symbol(s) for s in labels], pbc=True,
        cell=np.asarray([floats(structure.findtext('cell/a'+str(i))) for i in [1, 2, 3]])*QE_BOHR_A,
        positions=np.asarray([floats(a.text) for a in sites])*QE_BOHR_A)
    energy = float(output.findtext('total_energy/etot'))*U.Hartree
    forces = floats(output.findtext('forces')).reshape(n, 3)*U.Hartree/U.Bohr
    stress = -floats(output.findtext('stress')).reshape(3, 3)*U.Hartree/U.Bohr**3/U.GPa
    if (not np.isfinite(np.r_[energy, atoms.positions.ravel(), atoms.cell.array.ravel(), forces.ravel(), stress.ravel()]).all()
            or np.linalg.det(atoms.cell.array) <= 0):
        raise ValueError('Nonfinite or invalid XML physical values')
    return atoms, labels, dict(energy_total_eV=energy, forces_eV_per_A=forces.tolist(),
                              stress_tension_positive_GPa=stress.tolist())


def assert_identity(atoms, labels, identity):
    if list(labels) != identity['labels'] or atoms.numbers.tolist() != identity['numbers']:
        raise ValueError('Atom or magnetic-species identity changed')
    atoms.set_initial_magnetic_moments(identity['initial_magnetic_moments_muB'])


def audit_spin(text, identity, profile):
    assert_scf_finished(text)
    spins = np.asarray(identity['initial_magnetic_moments_muB'])
    validate_spins(identity['numbers'], spins, profile)
    if profile['order'] == 'nonspin': return dict(applicable=False, passed=True)
    indices = np.where(np.asarray(identity['numbers']) == 25)[0]
    blocks = list(re.finditer(r'^.*HUBBARD OCCUPATIONS.*$', text, re.M))
    iterations = list(re.finditer(r'iteration #\s+\d+', text))
    if not blocks or blocks[-1].start() < iterations[-1].start():
        raise ValueError('No final-iteration Hubbard occupations')
    block = text[blocks[-1].end():]
    traces = re.findall(r'Tr\[ns\(\s*(\d+)\)\]\s*\(up, down, total\)\s*=\s*('+NUMBER+r')\s+('+NUMBER+r')\s+('+NUMBER+r')', block)
    moments = re.findall(r'Atomic magnetic moment for atom\s+(\d+)\s*=\s*('+NUMBER+r')', block)
    expected = {int(i)+1 for i in indices}
    if (len(traces) != len(indices) or {int(v[0]) for v in traces} != expected
            or len(moments) != len(indices) or {int(v[0]) for v in moments} != expected):
        raise ValueError('Hubbard sites missing, duplicated or relabelled')
    reported = {int(i):float(v.replace('D', 'E')) for i,v in moments}; derived = {}
    for index, up, down, total in traces:
        up, down, total = floats(' '.join([up, down, total])); index = int(index)
        if abs(up+down-total) > 3e-5 or abs(up-down-reported[index]) > 3e-5:
            raise ValueError('Hubbard trace and moment disagree')
        derived[index] = up-down
    actual = np.asarray([derived[int(i)+1] for i in indices])
    net = re.findall(r'^\s*total magnetization\s*=\s*('+NUMBER+r')', text, re.M)
    if not net: raise ValueError('Final total magnetization missing')
    net = float(net[-1].replace('D', 'E')); products = actual*spins[indices]
    passed = (np.all(products > 0) or np.all(products < 0)) and min(abs(actual)) > .1 and abs(net) < .1
    return dict(applicable=True, passed=bool(passed), atom_indices_zero_based=indices.tolist(),
        hubbard_3d_moment_muB=actual.tolist(), total_magnetization_muB=net, requested_pattern=profile['order'],
        identity_rule='Original atom indices and initialized sublattice labels, independent of current positions. A global reversal is allowed.',
        convention='QE ortho-atomic Mn 3d occupation trace; not a VASP magnetic projection.')


def final_geometry(text, xml_path, identity):
    assert_scf_finished(text)
    success = re.search(r'bfgs converged in\s+\d+\s+scf cycles and\s+\d+\s+bfgs steps', text, re.I)
    if (not success or re.search(r'bfgs failed|maximum number of steps has been reached', text, re.I)):
        raise ValueError('Ionic BFGS convergence not established')
    blocks = re.findall(r'Begin final coordinates(.*?)End final coordinates', text, re.S)
    if len(blocks) != 1 or text.find('Begin final coordinates') < success.end():
        raise ValueError('Final geometry missing, ambiguous or before BFGS convergence')
    lines = blocks[0].splitlines(); cell, alat = espresso.get_cell_parameters(lines)
    if cell is None: raise ValueError('Missing final relaxed cell')
    cell_header = next(line for line in lines if line.strip().startswith('CELL_PARAMETERS'))
    if 'angstrom' not in cell_header.lower(): cell *= QE_BOHR_A/U.Bohr
    if alat is not None: alat *= QE_BOHR_A/U.Bohr
    positions = espresso.get_atomic_positions(lines, len(identity['numbers']), cell=cell, alat=alat)
    if positions is None: raise ValueError('Missing final ionic coordinates')
    position_header = next(line for line in lines if line.strip().startswith('ATOMIC_POSITIONS'))
    if 'bohr' in position_header.lower():
        positions = [(label, np.asarray(p)*QE_BOHR_A/U.Bohr, flags) for label,p,flags in positions]
    atoms, labels, prediction = parse_xml(xml_path, require_optimization=True)
    assert_identity(atoms, labels, identity)
    if [r[0] for r in positions] != labels: raise ValueError('Printed and XML magnetic species differ')
    np.testing.assert_allclose(cell, atoms.cell.array, rtol=0, atol=1e-7)
    np.testing.assert_allclose([r[1] for r in positions], atoms.positions, rtol=0, atol=1e-7)
    return atoms, prediction


def stationary(prediction, limits=None):
    limits = LIMITS if limits is None else limits
    forces = np.asarray(prediction['forces_eV_per_A']); stress = np.asarray(prediction['stress_tension_positive_GPa'])
    if (forces.ndim != 2 or forces.shape[1] != 3 or not len(forces) or stress.shape != (3, 3)
            or not np.isfinite(np.r_[forces.ravel(), stress.ravel()]).all()):
        raise ValueError('Malformed force/stress arrays')
    fmax, smax = float(np.linalg.norm(forces, axis=1).max()), float(abs(stress).max())
    return dict(passed=fmax <= limits['maximum_force_eV_per_A'] and smax <= limits['maximum_stress_component_GPa'],
                maximum_force_eV_per_A=fmax, maximum_stress_component_GPa=smax, thresholds=limits)
