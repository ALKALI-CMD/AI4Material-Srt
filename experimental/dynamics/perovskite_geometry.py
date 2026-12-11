"""Periodic BX6 geometry, with explicit reference axes and validity checks.

All six neighbours include their lattice images, including repeated atom IDs
in primitive cells. Octahedral orientation is a least-squares geometric fit,
not an electronic observable or a rigid-octahedron assumption. M/R amplitudes
are only returned when the B lattice and corner-sharing topology permit them.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import collections
import itertools
import numpy as np
from ase.neighborlist import neighbor_list
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation


DEFINITIONS = dict(
    bond_distortion='mean(((d-mean(d))/mean(d))**2) over six B-X bonds',
    axis_Q2_A='sqrt(2)*(dx-dy), with d_alpha the mean of an opposite bond pair',
    axis_Q3_A='sqrt(2/3)*(2*dz-dx-dy)',
    sorted_Q2_A='sqrt(2)*(long-short), after sorting three opposite-pair mean lengths',
    sorted_Q3_A='sqrt(2/3)*(2*middle-long-short)',
    literature='https://doi.org/10.1103/PhysRevB.57.R3189 ; https://doi.org/10.1103/PhysRevB.108.104103',
    axes='Pseudocubic B-B frame from reference geometry; mapped affinely with cell and orthonormalized by polar decomposition',
    rotation='Rotation vector in degrees from proper Kabsch fit of normalized six bonds to +/- reference axes',
    R='mean((-1)**(nx+ny+nz) * rotation_vector)',
    M='component alpha: mean((-1)**sum(n_beta for beta != alpha) * rotation_component_alpha)',
    reference_indices='Integer B lattice indices are fixed from initial geometry; no per-frame relabeling',
    invalid_modes='M/R unavailable for non-corner-sharing topology, irregular B grid or incompatible cell parity',
    caveat='Geometric order parameters only; sorted bond modes lose orbital orientation. No thermodynamic phase identification from a single frame.')


def proper_polar(rows):
    u, _, vh = np.linalg.svd(rows)
    correction = np.eye(3)
    correction[-1,-1] = np.linalg.det(u@vh)
    return u@correction@vh


def pairings(ids):
    if not ids:
        yield []
        return
    for index in range(1,len(ids)):
        for rest in pairings(ids[1:index]+ids[index+1:]):
            yield [(ids[0],ids[index])]+rest


def opposite_pairs(vectors):
    normalized = vectors/np.linalg.norm(vectors,axis=1)[:,None]
    return min(pairings(list(range(6))),
               key=lambda pairs:sum(1+normalized[a]@normalized[b] for a,b in pairs))


def ordered_axes(vectors, reference_axes):
    pairs = opposite_pairs(vectors)
    axes = np.array([vectors[a]-vectors[b] for a,b in pairs])
    unit = axes/np.linalg.norm(axes,axis=1)[:,None]
    rows, cols = linear_sum_assignment(-(unit@reference_axes.T)**2)
    ordered = [None]*3
    for row,col in zip(rows,cols):
        a,b = pairs[row]
        if (vectors[a]-vectors[b])@reference_axes[col]<0:
            a,b = b,a
        ordered[col] = (a,b)
    return ordered


def neighbour_records(atoms, central_symbol, neighbour_symbol, cutoff):
    symbols = np.array(atoms.get_chemical_symbols())
    ii,jj,ss,vv,dd = neighbor_list('ijSDd',atoms,cutoff,self_interaction=False)
    selected = (symbols[ii]==central_symbol)&(symbols[jj]==neighbour_symbol)
    records = collections.defaultdict(list)
    for i,j,s,v,d in zip(ii[selected],jj[selected],ss[selected],vv[selected],dd[selected]):
        records[int(i)].append(dict(index=int(j),shift=s,vector=v,distance=float(d)))
    for values in records.values():
        values.sort(key=lambda x:(round(x['distance'],8),x['index'],tuple(x['shift'])))
    return records


def make_reference(atoms, b_symbol, x_symbol):
    symbols = np.array(atoms.get_chemical_symbols())
    b_ids = np.where(symbols==b_symbol)[0]
    if not len(b_ids):
        raise ValueError('No B atoms')
    spacing_guess = (atoms.get_volume()/len(b_ids))**(1/3)
    records = neighbour_records(atoms,b_symbol,b_symbol,1.6*spacing_guess)
    first = records[int(b_ids[0])]
    if len(first)<6:
        raise ValueError('Insufficient periodic B neighbours')
    vectors = np.array([r['vector'] for r in first[:6]])
    ordered = ordered_axes(vectors,proper_polar(atoms.cell.array))
    basis = np.array([(vectors[a]-vectors[b])/2 for a,b in ordered])
    if np.linalg.det(basis)<0:
        basis[-1] *= -1
    regular_basis = bool(abs(np.linalg.det(basis))>1e-8 and np.linalg.cond(basis)<20.)
    if not regular_basis:
        # Chain/layer structures need not have a three-dimensional perovskite
        # B grid. Keep a geometric frame, but never assign M/R order to it.
        basis = proper_polar(atoms.cell.array)*spacing_guess
    fractional_b = (atoms.positions[b_ids]-atoms.positions[b_ids[0]])@np.linalg.inv(basis)
    integer_b = np.rint(fractional_b).astype(int)
    cell_grid = atoms.cell.array@np.linalg.inv(basis)
    integer_cell = np.rint(cell_grid).astype(int)
    site_error = float(abs(fractional_b-integer_b).max())
    cell_error = float(abs(cell_grid-integer_cell).max())
    # Also require the integer cell to contain precisely all B lattice sites.
    determinant = int(round(abs(np.linalg.det(integer_cell))))
    regular = regular_basis and site_error<=.15 and cell_error<=.15 and determinant==len(b_ids)
    r_periodic = regular and bool(np.all(np.sum(integer_cell,axis=1)%2==0))
    m_periodic = [regular and bool(np.all((np.sum(integer_cell,axis=1)-integer_cell[:,axis])%2==0)) for axis in range(3)]
    return dict(b_symbol=b_symbol,x_symbol=x_symbol,numbers=atoms.numbers.tolist(),
        b_atom_indices=b_ids.tolist(),b_site_indices=integer_b.tolist(),
        cell_A=atoms.cell.array.tolist(),b_basis_A=basis.tolist(),
        B_grid_site_max_error=site_error,B_grid_cell_max_error=cell_error,
        integer_cell_in_B_basis=integer_cell.tolist(),regular_B_grid=regular,
        axis_basis_origin='six nearest B neighbours' if regular_basis else 'cell-frame fallback for nonperovskite B topology',
        R_compatible=r_periodic,M_compatible=m_periodic,
        neighbour_cutoff_A=1.3*spacing_guess,definitions=DEFINITIONS)


def analyze(atoms, reference):
    if atoms.numbers.tolist()!=reference['numbers']:
        raise ValueError('Atom order/composition differs from the registered reference')
    b_symbol,x_symbol = reference['b_symbol'],reference['x_symbol']
    affine = np.linalg.solve(np.array(reference['cell_A']), atoms.cell.array)
    basis = np.array(reference['b_basis_A'])@affine
    axes = proper_polar(basis)
    cutoff = reference['neighbour_cutoff_A']*np.linalg.svd(affine,compute_uv=False).max()
    shells = neighbour_records(atoms,b_symbol,x_symbol,cutoff)
    symbols = np.array(atoms.get_chemical_symbols())
    x_ids = np.where(symbols==x_symbol)[0]
    inverse = collections.defaultdict(list)
    sites = []
    for atom in reference['b_atom_indices']:
        candidates = shells[atom]
        if len(candidates)<7:
            raise ValueError('Fewer than seven X candidates; first-shell separation cannot be checked')
        neighbours = candidates[:6]
        vectors = np.array([v['vector'] for v in neighbours])
        lengths = np.linalg.norm(vectors,axis=1)
        ordered = ordered_axes(vectors,axes)
        ordered_ids = list(itertools.chain.from_iterable(ordered))
        observed = (vectors/lengths[:,None])[ordered_ids]@axes.T
        ideal = np.repeat(np.eye(3),2,axis=0)*np.tile([1,-1],3)[:,None]
        row_rotation = proper_polar(ideal.T@observed)
        rotvec = Rotation.from_matrix(row_rotation.T).as_rotvec(degrees=True)
        residual = float(np.sqrt(np.mean(np.sum((observed-ideal@row_rotation)**2,axis=1))))
        pair_lengths = np.array([(lengths[a]+lengths[b])/2 for a,b in ordered])
        dx,dy,dz = pair_lengths
        short,middle,long = np.sort(pair_lengths)
        q2,q3 = np.sqrt(2)*(dx-dy),np.sqrt(2/3)*(2*dz-dx-dy)
        opposite_angles = [np.degrees(np.arccos(np.clip(vectors[a]@vectors[b]/lengths[a]/lengths[b],-1,1))) for a,b in ordered]
        sites.append(dict(atom_index=atom,bond_lengths_A=lengths.tolist(),
            opposite_pair_mean_lengths_A=pair_lengths.tolist(),
            neighbour_atom_indices=[r['index'] for r in neighbours],
            neighbour_image_shifts=[r['shift'].tolist() for r in neighbours],
            seventh_to_sixth_distance_ratio=candidates[6]['distance']/lengths.max(),
            minimum_opposite_angle_degrees=float(min(opposite_angles)),
            bond_distortion=float(np.mean(((lengths-lengths.mean())/lengths.mean())**2)),
            rotation_vector_degrees=rotvec.tolist(),orientation_fit_RMS=residual,
            axis_Q2_A=float(q2),axis_Q3_A=float(q3),JT_amplitude_A=float(np.hypot(q2,q3)),
            sorted_Q2_A=float(np.sqrt(2)*(long-short)),
            sorted_Q3_A=float(np.sqrt(2/3)*(2*middle-long-short))))
        for row in neighbours:
            inverse[row['index']].append(dict(atom=atom,shift=-row['shift'],vector=-row['vector']))
    bridges = []
    shared = collections.Counter()
    for x in x_ids:
        neighbours = inverse[int(x)]
        if len(neighbours)!=2:
            continue
        left,right = neighbours
        vector1,vector2 = left['vector'],right['vector']
        angle = np.degrees(np.arccos(np.clip(vector1@vector2/np.linalg.norm(vector1)/np.linalg.norm(vector2),-1,1)))
        shift = right['shift']-left['shift']
        key = min((left['atom'],right['atom'],*shift),(right['atom'],left['atom'],*-shift))
        shared[key] += 1
        bridges.append(dict(x_atom_index=int(x),b_atoms=[left['atom'],right['atom']],
                            b_image_delta=shift.tolist(),angle_degrees=float(angle)))
    counts = {str(int(x)):len(inverse[int(x)]) for x in x_ids}
    corner = all(value==2 for value in counts.values()) and max(shared.values(),default=0)==1
    quality = all(s['seventh_to_sixth_distance_ratio']>=1.15 and s['minimum_opposite_angle_degrees']>=140 and s['orientation_fit_RMS']<=.25 for s in sites)
    rotations = np.array([s['rotation_vector_degrees'] for s in sites])
    indices = np.array(reference['b_site_indices'])
    r = np.mean((-1.)**indices.sum(axis=1)[:,None]*rotations,axis=0).tolist() if corner and quality and reference['R_compatible'] else None
    m = [float(np.mean((-1.)**(indices.sum(axis=1)-indices[:,axis])*rotations[:,axis]))
         if corner and quality and reference['M_compatible'][axis] else None for axis in range(3)]
    return dict(sites=sites,bridges=bridges,corner_sharing_topology=corner,
        local_octahedron_quality=quality,x_coordination=counts,
        maximum_anions_shared_by_a_B_pair=max(shared.values(),default=0),
        reference_axes=axes.tolist(),regular_B_grid=reference['regular_B_grid'],
        R_vector_degrees=r,M_components_degrees=m,
        mean_rotation_magnitude_degrees=float(np.mean(np.linalg.norm(rotations,axis=1))),
        mean_JT_amplitude_A=float(np.mean([s['JT_amplitude_A'] for s in sites])),
        mean_bond_distortion=float(np.mean([s['bond_distortion'] for s in sites])),
        mean_BXB_angle_degrees=float(np.mean([b['angle_degrees'] for b in bridges])) if bridges else None)
