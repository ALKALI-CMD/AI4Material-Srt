"""Shared geometries, magnetic identities and mode analysis for matched phonons."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from ase import Atoms

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.physics-packages/phonopy-4.10'))
QPOINTS=np.asarray(list(itertools.product([-.5,-.25,0.,.25],repeat=3)))
LIMITS=dict(supercell_max_THz=.05,supercell_RMS_THz=.01,displacement_max_THz=.02,displacement_RMS_THz=.005)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def build(atoms,repeats,distance):
    import phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    repeats=np.asarray(repeats)
    if repeats.shape!=(3,) or np.any(repeats<1) or not np.array_equal(repeats,repeats.astype(int)):
        raise ValueError('Supercell repeats must be three positive integers')
    if not np.isfinite(distance) or distance<=0:raise ValueError('Invalid displacement')
    cell=PhonopyAtoms(symbols=atoms.get_chemical_symbols(),cell=atoms.cell.array,
        scaled_positions=atoms.get_scaled_positions(wrap=False),masses=atoms.get_masses(),
        magnetic_moments=atoms.get_initial_magnetic_moments())
    ph=phonopy.Phonopy(cell,np.diag(repeats.astype(int)),primitive_matrix=np.eye(3),is_symmetry=False)
    sc=ph.supercell
    mapping=np.asarray([sc.u2u_map[int(i)] for i in sc.s2u_map],dtype=int)
    if len(ph.primitive)!=len(atoms) or not np.array_equal(ph.primitive.numbers,atoms.numbers):
        raise ValueError('Unexpected primitive reduction or atom order')
    np.testing.assert_allclose(ph.primitive.cell,atoms.cell.array,rtol=0,atol=1e-10)
    df=ph.primitive.scaled_positions-atoms.get_scaled_positions(wrap=False)
    np.testing.assert_allclose(df,np.rint(df),rtol=0,atol=1e-10)
    np.testing.assert_allclose(ph.primitive.masses,atoms.get_masses(),rtol=0,atol=1e-12)
    np.testing.assert_allclose(ph.primitive.magnetic_moments,atoms.get_initial_magnetic_moments(),rtol=0,atol=1e-12)
    if not np.array_equal(np.bincount(mapping,minlength=len(atoms)),np.full(len(atoms),np.prod(repeats))):
        raise ValueError('Supercell does not cover every source atom equally')
    np.testing.assert_array_equal(sc.numbers,atoms.numbers[mapping])
    np.testing.assert_allclose(sc.magnetic_moments,atoms.get_initial_magnetic_moments()[mapping],rtol=0,atol=1e-12)
    sc_in_unit=np.asarray(sc.positions)@np.linalg.inv(atoms.cell.array)
    translations=sc_in_unit-atoms.get_scaled_positions(wrap=False)[mapping]
    np.testing.assert_allclose(translations,np.rint(translations),rtol=0,atol=1e-9)
    # Explicit Cartesian directions. Phonopy is_diagonal=False alone generates
    # lattice-basis directions, which need not be Cartesian for a sheared cell.
    records=[]
    for number in sc.u2s_map:
        for axis in range(3):
            for sign in [1.,-1.]:
                displacement=np.zeros(3);displacement[axis]=sign*distance
                records.append(dict(number=int(number),displacement=displacement))
    ph.dataset=dict(natom=len(sc),first_atoms=records)
    mapping_info=dict(unit_atom_for_supercell=mapping.tolist(),unit_translation=np.rint(translations).astype(int).tolist(),
        representative_supercell_indices=sc.u2s_map.tolist(),supercell_initial_moments_muB=np.asarray(sc.magnetic_moments).tolist(),
        primitive_order='Identity, no spatial symmetry or primitive reduction',
        unit_numbers=atoms.numbers.tolist(),unit_masses_amu=atoms.get_masses().tolist(),
        unit_cell_A=atoms.cell.array.tolist(),unit_fractional_positions=atoms.get_scaled_positions(wrap=False).tolist())
    mapping_info['sha256']=digest(mapping_info)
    return ph,mapping_info


def ase_supercell(cell):
    atoms=Atoms(numbers=cell.numbers,cell=cell.cell,positions=cell.positions,masses=cell.masses,pbc=True)
    atoms.set_initial_magnetic_moments(cell.magnetic_moments)
    return atoms


def assert_displacement_panel(ph):
    records=ph.dataset['first_atoms'];n=len(ph.primitive)
    if len(records)!=6*n:raise ValueError('Missing Cartesian displacement samples')
    representatives=set(ph.supercell.u2s_map.tolist())
    keys=set();distances=[]
    for row in records:
        vector=np.asarray(row['displacement']);nonzero=np.flatnonzero(abs(vector)>1e-14)
        if row['number'] not in representatives or len(nonzero)!=1 or not np.isfinite(vector).all():raise ValueError('Invalid displaced atom or Cartesian direction')
        distances.append(float(np.linalg.norm(vector)))
        axis=int(nonzero[0]);key=(row['number'],axis,int(np.sign(vector[axis])))
        if key in keys:raise ValueError('Duplicate displaced atom/direction')
        keys.add(key)
    if keys!={(i,a,s) for i in representatives for a in range(3) for s in [-1,1]}:
        raise ValueError('Missing opposite displacement or source atom')
    if not np.allclose(distances,distances[0],rtol=0,atol=1e-12):raise ValueError('Unequal positive/negative displacement amplitudes')


def reconstruct(ph,forces,baseline,qpoints=QPOINTS):
    assert_displacement_panel(ph)
    forces=np.asarray(forces);baseline=np.asarray(baseline)
    expected=(6*len(ph.primitive),len(ph.supercell),3)
    if forces.shape!=expected or baseline.shape!=expected[1:] or not np.isfinite(forces).all() or not np.isfinite(baseline).all():
        raise ValueError('Incomplete or invalid force panel')
    ph.forces=forces-baseline[None,:,:]
    ph.produce_force_constants(calculate_full_force_constants=False,fc_calculator='traditional',show_drift=False)
    raw=ph.force_constants.copy()
    ph.symmetrize_force_constants(level=10,show_drift=False,use_symfc_projector=False)
    corrected=ph.force_constants.copy();residual=float(abs(corrected.sum(axis=1)).max())
    if residual>1e-8:raise ValueError('ASR residual exceeds 1e-8 eV/A^2')
    modes=ph.run_qpoints(qpoints,with_eigenvectors=True)
    frequencies=modes.frequencies.copy();vectors=modes.eigenvectors.copy()
    if not np.isfinite(frequencies).all() or not np.isfinite(vectors).all():raise ValueError('Nonfinite spectrum')
    return dict(qpoints=np.asarray(qpoints),frequencies_THz=frequencies,eigenvectors=vectors,
        raw_compact_force_constants=raw,asr_compact_force_constants=corrected,
        undisplaced_forces=baseline,displaced_forces=forces,
        displacements_atom_index=np.asarray([r['number'] for r in ph.dataset['first_atoms']]),
        displacements_A=np.asarray([r['displacement'] for r in ph.dataset['first_atoms']])),dict(
        raw_ASR_residual_eV_per_A2=float(abs(raw.sum(axis=1)).max()),corrected_ASR_residual_eV_per_A2=residual,
        maximum_ASR_correction_eV_per_A2=float(abs(corrected-raw).max()),
        minimum_frequency_THz=float(frequencies.min()),minimum_qpoint_fractional=np.asarray(qpoints)[np.unravel_index(frequencies.argmin(),frequencies.shape)[0]].tolist(),
        undisplaced_max_force_eV_per_A=float(np.linalg.norm(baseline,axis=1).max()),
        scope='Analytic force-constant spectrum on the stated q grid, no nonanalytic dipole correction. Imaginary modes alone do not establish a phase or ground state.')


def convergence(left,right,kind):
    if kind not in ['supercell','displacement']:raise ValueError('Unknown convergence comparison')
    left,right=np.asarray(left),np.asarray(right)
    if left.shape!=right.shape or left.ndim!=2 or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('Different mode/grid coverage')
    difference=left-right;maximum=float(abs(difference).max());rms=float(np.sqrt(np.mean(difference**2)))
    return dict(kind=kind,max_THz=maximum,RMS_THz=rms,
        passed=maximum<=LIMITS[kind+'_max_THz'] and rms<=LIMITS[kind+'_RMS_THz'])


def mode_comparison(frequencies,vectors,reference_frequencies,reference_vectors,degeneracy_width=.05):
    from scipy.optimize import linear_sum_assignment
    f,v,rf,rv=map(np.asarray,[frequencies,vectors,reference_frequencies,reference_vectors])
    if f.ndim!=2 or rf.shape!=f.shape or v.shape!=rv.shape or v.shape!=(f.shape[0],f.shape[1],f.shape[1]):
        raise ValueError('Mode coverage or basis dimension differs')
    if not all(np.isfinite(a).all() for a in [f,v,rf,rv]):raise ValueError('Nonfinite modes')
    if np.any(np.diff(f,axis=1)<-1e-10) or np.any(np.diff(rf,axis=1)<-1e-10):raise ValueError('Frequency order is not ascending')
    per_q=[];matched_errors=[];individual=[];subspaces=[]
    for index,(freq,vec,ref_freq,ref_vec) in enumerate(zip(f,v,rf,rv)):
        for basis in [vec,ref_vec]:np.testing.assert_allclose(basis.conj().T@basis,np.eye(len(freq)),rtol=0,atol=1e-8)
        overlap=abs(ref_vec.conj().T@vec)**2;rows,cols=linear_sum_assignment(-overlap)
        if not np.array_equal(rows,np.arange(len(freq))):raise ValueError('Incomplete mode assignment')
        groups=[];start=0
        for end in range(1,len(freq)):
            if ref_freq[end]-ref_freq[start]>degeneracy_width:
                groups.append(np.arange(start,end));start=end
        groups.append(np.arange(start,len(freq)))
        diagnostics=[]
        for group in groups:
            singular=np.linalg.svd(ref_vec[:,group].conj().T@vec[:,cols[group]],compute_uv=False)
            subspaces.extend((singular**2).tolist())
            diagnostics.append(dict(reference_modes=group.tolist(),assigned_model_modes=cols[group].tolist(),
                reference_frequency_span_THz=float(np.ptp(ref_freq[group])),principal_squared_overlaps=(singular**2).tolist()))
        error=freq[cols]-ref_freq;matched_errors.extend(error.tolist());individual.extend(overlap[rows,cols].tolist())
        per_q.append(dict(q_index=index,assigned_model_modes=cols.tolist(),matched_frequency_errors_THz=error.tolist(),subspaces=diagnostics))
    delta=f-rf
    return dict(sorted_frequency_MAE_THz=float(abs(delta).mean()),sorted_frequency_RMSE_THz=float(np.sqrt(np.mean(delta**2))),
        sorted_frequency_max_error_THz=float(abs(delta).max()),overlap_matched_frequency_RMSE_THz=float(np.sqrt(np.mean(np.asarray(matched_errors)**2))),
        mean_matched_mode_squared_overlap=float(np.mean(individual)),mean_degenerate_subspace_squared_overlap=float(np.mean(subspaces)),
        reference_degeneracy_maximum_span_THz=degeneracy_width,per_q=per_q,
        interpretation='Same atom order, masses, primitive cell and q points required. Complex phases and rotations within a degenerate subspace do not change its principal overlaps. Groups use bounded total span, not transitive adjacent-gap chaining.')
