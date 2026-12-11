"""Independent nearest-neighbour LJ spring dispersion validates phonon units/signs."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import itertools
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.physics-packages/phonopy-4.10'))


def main():
    import numpy as np
    from ase import Atoms
    from ase.build import bulk
    from ase.calculators.lj import LennardJones
    import phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    epsilon,sigma=.01,3.4
    radius=2**(1/6)*sigma
    unit=bulk('Ar','fcc',a=radius*2**.5)
    # Only the 12 nearest neighbours interact. At r=2^(1/6)*sigma, V'=0
    # and V''=72*epsilon/r^2. This supplies an analytic 3x3 dynamical matrix.
    translations=[]
    for offset in itertools.product([-1,0,1],repeat=3):
        vector=np.array(offset)@unit.cell.array
        if abs(np.linalg.norm(vector)-radius)<1e-9:
            translations.append((np.array(offset),vector/radius))
    if len(translations)!=12:raise AssertionError('FCC neighbour enumeration failed')
    qpoints=np.array([[0,0,0],[.2,.1,.3],[.5,0,0],[.5,.5,0],[.25,.25,.25]])
    cell=PhonopyAtoms(symbols=unit.get_chemical_symbols(),cell=unit.cell.array,scaled_positions=unit.get_scaled_positions(),masses=unit.get_masses())
    trials=[]
    for distance in [.002,.001]:
        ph=phonopy.Phonopy(cell,np.diag([3,3,3]),primitive_matrix=np.eye(3))
        ph.generate_displacements(distance=distance,is_plusminus=True,is_diagonal=False)
        forces=[]
        for sc in ph.supercells_with_displacements:
            atoms=Atoms(symbols=sc.symbols,cell=sc.cell,scaled_positions=sc.scaled_positions,pbc=True)
            atoms.calc=LennardJones(epsilon=epsilon,sigma=sigma,rc=4.5)
            forces.append(atoms.get_forces())
        ph.produce_force_constants(forces=forces,fc_calculator='traditional',show_drift=False)
        before=ph.force_constants.copy()
        ph.symmetrize_force_constants(show_drift=False)
        frequencies=ph.run_qpoints(qpoints,with_eigenvectors=True).frequencies
        expected=[]
        for q in qpoints:
            matrix=sum(72*epsilon/radius**2*np.outer(v,v)*(1-np.cos(2*np.pi*np.dot(q,t))) for t,v in translations)/unit.get_masses()[0]
            values=np.linalg.eigvalsh(matrix)
            expected.append(np.sqrt(np.maximum(values,0))*ph.unit_conversion_factor)
        expected=np.array(expected)
        error=float(np.max(abs(frequencies-expected)))
        residual=float(np.max(abs(ph.force_constants.sum(axis=1))))
        if error>2e-5 or residual>1e-10:raise AssertionError('Analytic dispersion/translation check failed')
        trials.append(dict(distance_A=distance,supercell_atoms=len(ph.supercell),displacements=len(forces),
            max_frequency_error_THz=error,asr_row_sum_max_eV_per_A2=residual,
            max_asr_change_eV_per_A2=float(np.max(abs(before-ph.force_constants))),
            frequencies_THz=frequencies.tolist(),analytic_frequencies_THz=expected.tolist()))
    # Halving the central-difference displacement should reduce the non-Gamma error.
    if trials[1]['max_frequency_error_THz']>trials[0]['max_frequency_error_THz']:
        raise AssertionError('Displacement refinement did not converge')
    output=ROOT/'results/phonon_pipeline_validation_20261116';output.mkdir(exist_ok=True)
    result=dict(passed=True,phonopy_version=phonopy.__version__,qpoints=qpoints.tolist(),trials=trials,
        model='FCC Ar nearest-neighbour Lennard-Jones at pair equilibrium; analytic central-spring dynamical matrix',
        units='Forces eV/Angstrom, force constants eV/Angstrom^2, masses amu, frequencies THz',
        scope='Validates conversion, force-constant sign, lattice phase and acoustic sum rule; not validation of material predictions')
    (output/'completed.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
