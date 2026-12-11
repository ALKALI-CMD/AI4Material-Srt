"""Check trained energy derivatives and geometric symmetry against direct evaluations."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
import argparse
from pathlib import Path
import numpy as np
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from atomlens.training.checkpoint import load_trained_calculator


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capacity-only',action='store_true')
    args = parser.parse_args()
    data = [json.loads(line) for line in Path('data/mptrj/prepared/validation.jsonl').read_text().splitlines()]
    # Reuse the metric-independent fixed panel from attribution.
    manifest = json.loads(Path('results/interpretability_posttraining_pilot_20261116/manifest.json').read_text())
    selected = [next(r for r in data if r['material_id']==s['material_id'] and r['frame_id']==s['frame_id'])
                for s in manifest['samples']]
    results = []
    q,_ = np.linalg.qr(np.random.default_rng(734).normal(size=(3,3)))
    if np.linalg.det(q)<0:q[:,0]*=-1
    for variant in (['capacity'] if args.capacity_only else ['efs','fusion']):
        for row in selected:
            path = Path('results/training_capacity_20261116/seed17/best.pt') if args.capacity_only else Path(f'results/training_pilot_20261116/{variant}_seed17/best.pt')
            calc = load_trained_calculator(path,row['formula'])
            atoms = AseAtomsAdaptor.get_atoms(Structure.from_dict(row['structure']))
            def predict(a):
                a.calc = calc
                return float(a.get_potential_energy()),a.get_forces(),a.get_stress(voigt=False)
            energy,forces,stress = predict(atoms.copy())
            index = np.unravel_index(np.argmax(abs(forces)),forces.shape)
            force_errors = []
            for h in [1e-3,1e-4]:
                plus,minus = atoms.copy(),atoms.copy()
                plus.positions[index] += h;minus.positions[index] -= h
                derivative = -(predict(plus)[0]-predict(minus)[0])/(2*h)
                force_errors.append(abs(derivative-forces[index]))
            h = 1e-5
            plus,minus = atoms.copy(),atoms.copy()
            for a,delta in [(plus,h),(minus,-h)]:
                deformation = np.diag([1+delta,1,1])
                a.set_cell(atoms.cell.array@deformation,scale_atoms=True)
            numerical_stress = (predict(plus)[0]-predict(minus)[0])/(2*h*atoms.get_volume())
            stress_error = abs(numerical_stress-stress[0,0])
            rotated = atoms.copy()
            rotated.positions = atoms.positions@q.T
            rotated.set_cell(atoms.cell.array@q.T)
            er,fr,sr = predict(rotated)
            translated = atoms.copy();translated.translate([.17,-.31,.24])
            et,ft,_ = predict(translated)
            errors = dict(force_finite_difference_eV_per_A=force_errors[-1],
                stress_finite_difference_eV_per_A3=stress_error,rotation_energy_eV=abs(er-energy),
                rotation_force_eV_per_A=float(np.max(abs(fr-forces@q.T))),
                rotation_stress_eV_per_A3=float(np.max(abs(sr-q@stress@q.T))),
                translation_energy_eV=abs(et-energy),translation_force_eV_per_A=float(np.max(abs(ft-forces))))
            limits = {k:1e-8 for k in errors}
            limits['force_finite_difference_eV_per_A']=1e-5
            limits['stress_finite_difference_eV_per_A3']=1e-6
            passed = all(np.isfinite(v) and v<=limits[k] for k,v in errors.items())
            results.append(dict(variant=variant,formula=row['formula'],material_id=row['material_id'],
                frame_id=row['frame_id'],checked_force_component=list(map(int,index)),
                force_steps_A=[1e-3,1e-4],force_fd_errors=force_errors,
                errors=errors,limits=limits,passed=passed))
            print(variant,row['formula'],passed,flush=True)
    destination = Path('results/capacity_derivative_checks_20261116.json' if args.capacity_only else 'results/trained_derivative_checks_20261116.json')
    destination.write_text(json.dumps(dict(scope='Internal energy/force/stress consistency and geometric symmetry; not DFT accuracy',
        passed=all(r['passed'] for r in results),rows=results),indent=2)+'\n')
    if not all(r['passed'] for r in results):
        raise RuntimeError('Derivative/symmetry checks failed; inspect saved evidence')


if __name__=='__main__':run()
