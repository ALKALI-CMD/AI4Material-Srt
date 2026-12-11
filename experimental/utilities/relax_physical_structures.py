"""Registered zero-pressure relaxations of all locked models and source cells.

Independent DFT geometries are common starting points, not model equilibria.
Both deterministic starts are retained. No training, checkpoint selection,
symmetry constraint, reference magnetic moment input, or hidden restart occurs.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = dict(optimizer='BFGS', optimizer_fmax_eV_per_A=.001,
                max_steps=600, maxstep_A=.05, atomic_force_limit_eV_per_A=.002,
                stress_component_limit_GPa=.02, pressure_GPa=0.,
                volume_ratio_limits=[.5, 1.8], minimum_distance_A=.7,
                maximum_cell_condition_number=20., rattle_sigma_A=.01,
                rattle_seed=73019, branches=['published', 'rattled'])


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_sources(root):
    from pymatgen.core import Structure
    paths = dict(sr='data/external/materialscloud_2019_0054/prepared/relaxation_records.jsonl',
                 la='data/external/4tu_428049a0/prepared/U-3p5_AFM.jsonl',
                 cs='data/external/zenodo_8014365/prepared/records.jsonl',
                 delta='data/external/mdr_89f94646_cspbi3_phonon/prepared/structure.json')
    rows = {key: [json.loads(line) for line in (root/name).read_text().splitlines()]
            for key, name in paths.items() if key != 'delta'}
    sr = max((r for r in rows['sr'] if r['source_group']=='AFM_GGA+eU'), key=lambda r:r['frame_index'])
    la = next(r for r in rows['la'] if r['configuration_number']==1)
    cs = next(r for r in rows['cs'] if r['source_id']==3)
    specifications = [
        ('SrMnO3', 'sr', sr, 'PBEsol/QE, AFM, U=3 eV; final published relaxation frame'),
        ('LaMnO3', 'la', la, 'PBE/VASP, U=3.5 eV AFM dataset, configuration 1; starting reference, not assumed fully relaxed'),
        ('CsPbI3_black', 'cs', cs, 'PBE/VASP, published orthorhombic-Pnma black perovskite'),
        ('CsPbI3_delta', 'delta', dict(formula='CsPbI3', source_id='mdr:89f94646',
           structure=json.loads((root/paths['delta']).read_text())),
         'PBEsol/VASP delta-Pnma nonperovskite; separate phonon-reference control')]
    sources = {}
    for name, key, row, description in specifications:
        structure = Structure.from_dict(row['structure'])
        sources[name] = dict(formula=row['formula'], source_file=paths[key],
            source_file_sha256=sha(root/paths[key]),
            source_id=row.get('source_id', row.get('frame_id')),
            description=description, numbers=[site.specie.Z for site in structure],
            scaled_positions=structure.frac_coords.tolist(), cell_A=structure.lattice.matrix.tolist(),
            reference_forces_eV_per_A=row.get('forces_eV_per_A'),
            reference_stress_GPa=row.get('stress_GPa'), reference_energy_total_eV=row.get('raw_energy_total_eV'))
    return sources


def initial_atoms(source, branch, settings):
    import numpy as np
    from ase import Atoms
    atoms = Atoms(numbers=source['numbers'], cell=source['cell_A'],
                  scaled_positions=source['scaled_positions'], pbc=True)
    if branch == 'rattled':
        displacement = np.random.default_rng(settings['rattle_seed']).normal(
            scale=settings['rattle_sigma_A'], size=(len(atoms),3))
        displacement -= displacement.mean(axis=0)
        atoms.positions += displacement
    elif branch != 'published':
        raise ValueError('Unknown starting branch')
    return atoms


def symmetry(atoms):
    import spglib
    result = {}
    for tolerance in [.001, .01, .05]:
        dataset = spglib.get_symmetry_dataset(
            (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers), symprec=tolerance)
        result[str(tolerance)] = None if dataset is None else dict(number=int(dataset.number), international=dataset.international)
    return result


def assess(atoms, settings):
    import numpy as np
    from ase import units
    forces = atoms.get_forces()
    stress = atoms.get_stress(voigt=False)/units.GPa
    energy = float(atoms.get_potential_energy())
    if not all(np.isfinite(v).all() for v in [forces, stress, energy, atoms.cell.array, atoms.positions]):
        raise FloatingPointError('Nonfinite structure or model output')
    fmax = float(np.linalg.norm(forces,axis=1).max())
    smax = float(abs(stress).max())
    return dict(energy_total_eV=energy, energy_eV_per_atom=energy/len(atoms),
                force_max_eV_per_A=fmax, force_RMS_eV_per_A=float(np.sqrt(np.mean(forces**2))),
                stress_GPa=stress.tolist(), stress_max_component_GPa=smax,
                hydrostatic_pressure_GPa=float(-np.trace(stress)/3),
                volume_A3=float(atoms.get_volume()), volume_per_atom_A3=float(atoms.get_volume()/len(atoms)),
                cell_lengths_A=atoms.cell.lengths().tolist(), cell_angles_degrees=atoms.cell.angles().tolist(),
                thresholds_passed=fmax<=settings['atomic_force_limit_eV_per_A'] and smax<=settings['stress_component_limit_GPa'])


def guard_geometry(atoms, reference_volume, settings):
    import numpy as np
    from ase.neighborlist import neighbor_list
    ratio = atoms.get_volume()/reference_volume
    low, high = settings['volume_ratio_limits']
    if np.linalg.det(atoms.cell.array)<=0 or not low<=ratio<=high:
        raise ValueError('Geometry guard: cell orientation/volume outside registered bounds')
    if np.linalg.cond(atoms.cell.array)>settings['maximum_cell_condition_number']:
        raise ValueError('Geometry guard: near-singular cell')
    distances = neighbor_list('d', atoms, settings['minimum_distance_A'], self_interaction=False)
    if len(distances) and min(distances)<settings['minimum_distance_A']:
        raise ValueError('Geometry guard: periodic atom separation below registered bound')


def relax_one(atoms, directory, settings):
    """Run one new attempt; never overwrite or implicitly restart a partial case."""
    import numpy as np
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS
    from ase.geometry import find_mic
    from ase.io import write
    if directory.exists():
        raise FileExistsError('Partial/existing attempt requires explicit recovery: '+str(directory))
    directory.mkdir(parents=True)
    reference = atoms.copy()
    start = time.time()
    initial = assess(atoms, settings)
    dump(directory/'initial_structure.json', dict(numbers=atoms.numbers.tolist(),
        cell_A=atoms.cell.array.tolist(), scaled_positions=atoms.get_scaled_positions(wrap=False).tolist()))
    filtered = FrechetCellFilter(atoms, scalar_pressure=0., exp_cell_factor=float(len(atoms)))
    optimizer = BFGS(filtered, logfile=str(directory/'optimizer.log'),
                     trajectory=str(directory/'optimization.traj'), maxstep=settings['maxstep_A'])
    error = None
    optimizer_converged = False
    with (directory/'history.jsonl').open('x') as history:
        def observe():
            guard_geometry(atoms, reference.get_volume(), settings)
            metrics = assess(atoms, settings)
            history.write(json.dumps(dict(step=optimizer.nsteps, seconds=time.time()-start, **metrics), allow_nan=False)+'\n')
            history.flush()
        optimizer.attach(observe, interval=1)
        try:
            optimizer_converged = bool(optimizer.run(fmax=settings['optimizer_fmax_eV_per_A'], steps=settings['max_steps']))
        except Exception as exc:
            error = repr(exc)
    optimizer.close()
    final = assess(atoms, settings)
    displacement = (atoms.get_scaled_positions(wrap=False)-reference.get_scaled_positions(wrap=False))@atoms.cell.array
    displacement = find_mic(displacement, atoms.cell, pbc=True)[0]
    displacement -= displacement.mean(axis=0)
    result = dict(initial=initial, final=final, steps=optimizer.nsteps, seconds=time.time()-start,
        optimizer_converged=optimizer_converged, error=error,
        accepted=optimizer_converged and final['thresholds_passed'] and error is None,
        energy_change_eV_per_atom=final['energy_eV_per_atom']-initial['energy_eV_per_atom'],
        volume_change_fraction=final['volume_A3']/initial['volume_A3']-1.,
        affine_reference_displacement_RMS_A=float(np.sqrt(np.mean(np.sum(displacement**2,axis=1)))),
        initial_symmetry=symmetry(reference), final_symmetry=symmetry(atoms))
    dump(directory/'final_structure.json', dict(numbers=atoms.numbers.tolist(),
        cell_A=atoms.cell.array.tolist(), scaled_positions=atoms.get_scaled_positions(wrap=False).tolist()))
    write(directory/'final.cif', atoms)
    result['artifacts_sha256'] = {p.name:sha(p) for p in directory.iterdir() if p.is_file()}
    return result


def main():
    from evaluate_bounded_test import locked_runs, read, restore
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'results/structural_relaxation_20261116')
    parser.add_argument('--register-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    selected, registration = locked_runs(ROOT)
    runs = [dict(variant='frozen_mace',seed=None), dict(variant='frozen_chgnet',seed=None)]+selected
    initial_hashes = {}
    for family in ['mace','chgnet']:
        values = {read(ROOT/r['output']/'manifest.json')['initialization_state_dict_sha256']
                  for r in selected if ('chgnet' in r['variant'])==(family=='chgnet')}
        if len(values)!=1:
            raise ValueError('Inconsistent foundation initialization')
        initial_hashes[family] = values.pop()
    sources = load_sources(ROOT)
    import ase
    import numpy as np
    import spglib
    protocol = dict(runs=runs, source_structures=sources, settings=SETTINGS, training_registration=registration,
        initialization_state_dict_sha256=initial_hashes,
        software=dict(ase=ase.__version__,numpy=np.__version__,spglib=spglib.__version__),
        scripts_sha256={name:sha(Path(__file__).with_name(name)) for name in ['relax_physical_structures.py','evaluate_bounded_test.py']},
        downstream_structure_rule='For each model/system, choose the lowest model energy among accepted starts; retain both results. If neither accepts, no equilibrium result. This is not proof of the global minimum.',
        geometry='Full cell and atom relaxation at zero applied stress; no symmetry constraint. No source magnetic moments are passed to the calculator.',
        cell_filter='ASE FrechetCellFilter, exp_cell_factor=N_atoms, pressure=0; six cell strain degrees and all positions.',
        source_scope='Same published starting structures for all models. Functionals/U/spin differ from training; these settings are not model inputs. Delta CsPbI3 is a separate nonperovskite control.',
        limits='Convergence of forces/stress establishes a stationary structure, not positive Hessian, thermodynamic stability, or ground state.',
        no_training_or_checkpoint_selection=True)
    if args.output.exists():
        if not args.resume or read(args.output/'protocol.json')!=protocol:
            raise ValueError('Existing experiment requires identical protocol and --resume')
    else:
        if args.resume:
            raise ValueError('No experiment to resume')
        args.output.mkdir(parents=True)
        dump(args.output/'protocol.json', protocol)
    if args.register_only:
        print(json.dumps(dict(registered=True, models=len(runs), systems=list(sources), attempts=len(runs)*len(sources)*2)))
        return
    if not 1<=len([x for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x.strip()])<=2:
        raise ValueError('Explicit one/two GPU limit required')
    import torch
    completed = {}
    for system, source in sources.items():
        for run in runs:
            name = run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
            model = calc = atoms = None
            for branch in SETTINGS['branches']:
                key = system+'__'+name+'__'+branch
                case = args.output/key
                finish = args.output/(key+'.json')
                if finish.exists():
                    saved = read(finish)
                    if saved['run']!=run or saved['system']!=system or saved['branch']!=branch:
                        raise ValueError('Completed case identity changed')
                    for filename, digest in saved.get('artifacts_sha256',{}).items():
                        if sha(case/filename)!=digest:
                            raise ValueError('Completed artifact changed')
                    completed[key] = saved
                    continue
                if case.exists():
                    raise FileExistsError('Unfinished case retained; explicit recovery required: '+str(case))
                if model is None:
                    calc, model = restore(run, ROOT, source['formula'])
                    if not run.get('output'):
                        h = hashlib.sha256()
                        for k,v in sorted(model.state_dict().items()):
                            h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
                        if h.hexdigest()!=initial_hashes['chgnet' if 'chgnet' in run['variant'] else 'mace']:
                            raise ValueError('Foundation state changed')
                dump(args.output/'status.json', dict(phase='relaxing', pid=os.getpid(), case=key,
                    completed_attempts=len(completed), planned_attempts=len(runs)*len(sources)*2))
                atoms = initial_atoms(source, branch, SETTINGS)
                atoms.calc = calc
                calc.reset()
                torch.cuda.reset_peak_memory_stats()
                try:
                    result = relax_one(atoms, case, SETTINGS)
                except Exception as exc:
                    result = dict(accepted=False, error=repr(exc), artifacts_sha256={p.name:sha(p) for p in case.glob('*') if p.is_file()})
                saved = dict(run=run, system=system, branch=branch,
                    cuda_peak_bytes=torch.cuda.max_memory_allocated(), **result)
                dump(finish, saved)
                completed[key] = saved
                print(json.dumps(dict(case=key, accepted=saved['accepted'], error=saved.get('error'),
                    steps=saved.get('steps'), final=saved.get('final')), allow_nan=False), flush=True)
            del atoms,calc,model
            gc.collect(); torch.cuda.empty_cache()
    downstream = {}
    for system in sources:
        downstream[system] = {}
        for run in runs:
            name = run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
            cases = [system+'__'+name+'__'+branch for branch in SETTINGS['branches']]
            accepted = [key for key in cases if completed[key]['accepted']]
            chosen = min(accepted,key=lambda k:completed[k]['final']['energy_eV_per_atom']) if accepted else None
            downstream[system][name] = dict(accepted_starts=len(accepted), chosen_case=chosen,
                selection='lowest energy among converged starts, within the same model only')
    locked_runs(ROOT)
    if load_sources(ROOT)!=sources:
        raise ValueError('Source changed during run')
    dump(args.output/'completed.json', dict(attempts=len(completed),
        accepted=sum(v['accepted'] for v in completed.values()),
        not_accepted=[k for k,v in completed.items() if not v['accepted']],
        downstream_structures=downstream, result_sha256={k:sha(args.output/(k+'.json')) for k in completed},
        protocol_sha256=sha(args.output/'protocol.json'), no_training_updates=True))
    dump(args.output/'status.json', dict(phase='complete', pid=os.getpid(), attempts=len(completed)))


if __name__=='__main__':
    main()
