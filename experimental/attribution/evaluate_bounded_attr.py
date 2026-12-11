"""Fixed validation-panel attribution and energy-derivative checks of locked MACE runs."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time

from evaluate_bounded_test import ROOT, dump, locked_runs, read, restore, sha


def derivative_checks(calc, atoms):
    import numpy as np
    def predict(a):
        a.calc = calc
        return float(a.get_potential_energy()), a.get_forces(), a.get_stress(voigt=False)
    energy, forces, stress = predict(atoms.copy())
    atom_index = int(np.argmax(np.linalg.norm(forces, axis=1)))
    force_errors = {}
    for h in [1e-3, 1e-4]:
        errors = []
        for axis in range(3):
            plus, minus = atoms.copy(), atoms.copy()
            plus.positions[atom_index, axis] += h; minus.positions[atom_index, axis] -= h
            numerical = -(predict(plus)[0]-predict(minus)[0])/(2*h)
            errors.append(float(abs(numerical-forces[atom_index, axis])))
        force_errors[str(h)] = errors
    stress_errors = {}
    h = 1e-5
    for i, j in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]:
        direction = np.zeros((3, 3)); direction[i, j] = 1.
        if i != j:
            direction[j, i] = 1.
            direction *= .5
        plus, minus = atoms.copy(), atoms.copy()
        plus.set_cell(atoms.cell.array@(np.eye(3)+h*direction), scale_atoms=True)
        minus.set_cell(atoms.cell.array@(np.eye(3)-h*direction), scale_atoms=True)
        numerical = (predict(plus)[0]-predict(minus)[0])/(2*h*atoms.get_volume())
        stress_errors[f'{i}{j}'] = float(abs(numerical-stress[i, j]))
    rotation, _ = np.linalg.qr(np.random.default_rng(734).normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    rotated = atoms.copy(); rotated.positions = atoms.positions@rotation.T
    rotated.set_cell(atoms.cell.array@rotation.T)
    er, fr, sr = predict(rotated)
    translated = atoms.copy(); translated.translate([.17, -.31, .24])
    et, ft, st = predict(translated)
    errors = dict(force_finite_difference_eV_per_A=max(force_errors['0.0001']),
        stress_finite_difference_eV_per_A3=max(stress_errors.values()),
        rotation_energy_eV=abs(er-energy), rotation_force_eV_per_A=float(np.max(abs(fr-forces@rotation.T))),
        rotation_stress_eV_per_A3=float(np.max(abs(sr-rotation@stress@rotation.T))),
        translation_energy_eV=abs(et-energy), translation_force_eV_per_A=float(np.max(abs(ft-forces))),
        translation_stress_eV_per_A3=float(np.max(abs(st-stress))))
    limits = {key:1e-8 for key in errors}
    limits.update(force_finite_difference_eV_per_A=1e-5, stress_finite_difference_eV_per_A3=1e-6)
    return dict(passed=all(math.isfinite(value) and value <= limits[key] for key,value in errors.items()),
        force_atom_index=atom_index, force_steps_A=[1e-3, 1e-4], force_axis_errors=force_errors,
        stress_symmetric_strain_step=h, stress_component_errors=stress_errors, errors=errors, limits=limits)


def interventions(calc, atoms, scores, distances):
    import numpy as np
    from atomlens.gating import EdgeGater, mace_gated_energy
    count = len(scores)
    order = np.argsort(-abs(scores), kind='stable')
    nearest = np.argsort(distances, kind='stable')
    rng = np.random.default_rng(17)
    gater = EdgeGater(calc); gater.install()
    try:
        full = mace_gated_energy(calc, atoms, gater, None)
        def change(indices):
            gates = np.ones(count); gates[indices] = 0.
            return float(abs(full-mace_gated_energy(calc, atoms, gater, gates)))
        rows = []
        for k in sorted({min(count, k) for k in [1, 5, 10]}):
            random = [change(rng.choice(count, size=k, replace=False)) for _ in range(30)]
            rows.append(dict(k=k, delta_top=change(order[:k]), delta_bottom=change(order[-k:]),
                delta_nearest=change(nearest[:k]), random_deltas=random,
                random_mean=float(np.mean(random)), random_std=float(np.std(random)),
                tie_policy='Stable index ordering for equal scores; no perturbation of symmetric ties'))
        return dict(energy_full=float(full), n_pairs=count, rows=rows)
    finally:
        gater.remove()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'results/interpretability_bounded_20261116')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    os.chdir(ROOT)
    runs, registration = locked_runs(ROOT)
    runs = [r for r in runs if 'chgnet' not in r['variant']]+[dict(variant='frozen_mace', seed=None)]
    validation = [json.loads(line) for line in (ROOT/'data/mptrj/prepared/validation.jsonl').read_text().splitlines()]
    panel_path = ROOT/'results/interpretability_posttraining_pilot_20261116/manifest.json'
    panel = read(panel_path)
    if panel['dataset_sha256'] != registration['data_sha256']['validation']:
        raise ValueError('Fixed validation panel refers to different data')
    selected = [next(r for r in validation if all(r[key] == sample[key] for key in
                ['formula', 'material_id', 'frame_id'])) for sample in panel['samples']]
    protocol = dict(runs=runs, registration=registration, panel=panel['samples'], panel_manifest_sha256=sha(panel_path),
        script_sha256=sha(Path(__file__)), helper_sha256=sha(Path(__file__).with_name('evaluate_bounded_test.py')),
        integral_steps=[33, 65, 129], relative_residual_limit=1e-3, channel_sum_limit_eV=1e-8,
        interventions=dict(ks=[1, 5, 10], random_repeats=30, random_seed=17, controls=['bottom', 'nearest', 'random']),
        derivatives='Three force components at the largest-force atom; six independent symmetric strains; rigid rotation and translation',
        scope='All three seeds for five MACE variants plus frozen MACE on the pre-existing five-structure validation panel; internal interventions, not real bond energies',
        selection='No changes to model/data selection based on attribution outcomes')
    if args.check_only:
        print(json.dumps(dict(ready=True, models=len(runs), structures=len(selected), cases=len(runs)*len(selected))))
        return
    visible = [v for v in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if v.strip()]
    if not visible or len(visible) > 2:
        raise ValueError('Explicit one/two GPU limit required')
    import numpy as np
    import torch
    from scipy.stats import spearmanr
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    from atomlens.gating import (edge_gate_integrated_gradients, _batch_and_pair_info,
                                canonical_pair_keys, edge_index_shifts, pair_distances)
    from atomlens.channel_gating import channel_integrated_gradients
    if args.output.exists():
        if not args.resume or read(args.output/'protocol.json') != protocol:
            raise ValueError('Resume requires an identical protocol')
    else:
        if args.resume:
            raise ValueError('No evaluation to resume')
        args.output.mkdir(parents=True); dump(args.output/'protocol.json', protocol)
    outputs = {}
    for run in runs:
        name = run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
        calc = model = None
        for index, row in enumerate(selected):
            filename = f'{name}_sample{index}.json'
            finish = args.output/filename
            if finish.exists():
                saved = read(finish)
                if saved['run'] != run or saved['frame_id'] != row['frame_id']:
                    raise ValueError('Saved attribution identity changed')
                outputs[name, index] = saved
                continue
            dump(args.output/'status.json', dict(phase='evaluating', pid=os.getpid(), model=name,
                                                sample=index, completed_cases=len(outputs)))
            started = time.time()
            if model is None:
                calc, model = restore(run, ROOT, row['formula'])
                if not run.get('output'):
                    expected = read(ROOT/runs[0]['output']/'manifest.json')['initialization_state_dict_sha256']
                    checksum = hashlib.sha256()
                    for key,value in sorted(model.state_dict().items()):
                        checksum.update(key.encode()); checksum.update(value.detach().cpu().numpy().tobytes())
                    if checksum.hexdigest() != expected:
                        raise ValueError('Frozen baseline differs from training initialization')
            if hasattr(model, 'formula'):
                model.formula = row['formula']
            calc.reset()
            atoms = AseAtomsAdaptor.get_atoms(Structure.from_dict(row['structure']))
            derivatives = derivative_checks(calc, atoms)
            for points in protocol['integral_steps']:
                edge = edge_gate_integrated_gradients(calc, atoms, n_steps=points)
                residual = abs(float(edge['completeness_residual']))/max(abs(float(edge['energy_full']-edge['energy_closed'])), 1e-12)
                if residual <= protocol['relative_residual_limit']:
                    break
            data, pids = _batch_and_pair_info(calc, atoms)
            keys = canonical_pair_keys(pids, *edge_index_shifts(data))
            _, _, distances = pair_distances(calc, atoms, pids)
            channels = channel_integrated_gradients(calc, atoms, n_steps=points)
            sum_error = float(np.max(abs(channels['attribution_total']-edge['attribution'])))
            share = np.abs(channels['attribution_per_layer_channel']).sum(axis=0)
            share = share/share.sum() if share.sum() else share
            result = dict(run=run, sample=index, formula=row['formula'], material_id=row['material_id'], frame_id=row['frame_id'],
                keys=[list(key) for key in keys], attribution=edge['attribution'].tolist(), distances_A=distances.tolist(),
                integration_points=points, relative_residual=residual, integral_pass=residual <= protocol['relative_residual_limit'],
                channel_sum_max_error_eV=sum_error, channel_sum_pass=sum_error <= protocol['channel_sum_limit_eV'],
                channel_names=channels['channels'], channel_absolute_share=share.tolist(),
                energy_full=float(edge['energy_full']), energy_closed=float(edge['energy_closed']),
                derivatives=derivatives, interventions=interventions(calc, atoms, edge['attribution'], distances),
                seconds=time.time()-started)
            dump(finish, result); outputs[name, index] = result
            print(json.dumps(dict(model=name, sample=index, integral_pass=result['integral_pass'],
                derivative_pass=derivatives['passed'], seconds=result['seconds'])), flush=True)
        del calc, model
        gc.collect(); torch.cuda.empty_cache()
    comparisons = []
    for (name, index), result in outputs.items():
        if name == 'frozen_mace':
            continue
        reference = outputs['frozen_mace', index]
        if result['keys'] != reference['keys']:
            raise ValueError('Periodic pair identities differ across models')
        a, b = np.abs(reference['attribution']), np.abs(result['attribution'])
        rho = float(spearmanr(a, b).statistic)
        k = min(10, len(a))
        def tops(values, ties=False):
            if ties:
                return set(np.flatnonzero(values >= np.sort(values)[-k]-1e-8*max(float(values.max()), 1.)))
            return set(np.argsort(-values, kind='stable')[:k])
        def jaccard(left, right): return len(left & right)/len(left | right)
        comparisons.append(dict(model=name, sample=index, spearman_absolute=rho if math.isfinite(rho) else None,
            top10_jaccard=jaccard(tops(a), tops(b)),
            boundary_tie_expanded_jaccard=jaccard(tops(a, True), tops(b, True))))
    locked_runs(ROOT)
    dump(args.output/'completed.json', dict(cases=len(outputs), comparisons=comparisons,
        all_integrals_pass=all(r['integral_pass'] for r in outputs.values()),
        all_channel_sums_pass=all(r['channel_sum_pass'] for r in outputs.values()),
        all_derivatives_pass=all(r['derivatives']['passed'] for r in outputs.values()),
        max_relative_residual=max(r['relative_residual'] for r in outputs.values()),
        max_channel_sum_error_eV=max(r['channel_sum_max_error_eV'] for r in outputs.values())))
    dump(args.output/'status.json', dict(phase='complete', pid=os.getpid(), cases=len(outputs)))


if __name__ == '__main__':
    main()
