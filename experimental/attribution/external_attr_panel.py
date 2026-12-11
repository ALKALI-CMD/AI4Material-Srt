"""External-geometry attribution with locked primary weights and symmetry checks.

This is a separately registered follow-up after primary and external prediction
results were observed. Panel selection reads only source metadata and geometry;
it never selects checkpoints or changes the original attribution experiment.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import collections
import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import subprocess

import numpy as np
from evaluate_bounded_test import ROOT, dump, read, sha, locked_runs, restore
from evaluate_bounded_attribution import derivative_checks, interventions

OUT = ROOT / 'results/attribution_external_panel_20261117'
EXTERNAL = ROOT / 'data/external'
FILES = dict(sr_relax=EXTERNAL / 'materialscloud_2019_0054/prepared/relaxation_records.jsonl',
             sr_qha=EXTERNAL / 'materialscloud_2019_0054/prepared/qha_records.jsonl',
             la=EXTERNAL / '4tu_428049a0/prepared/U-3p5_AFM.jsonl',
             cs=EXTERNAL / 'zenodo_8014365/prepared/records.jsonl')
SOURCES = ['experimental/attribution/external_attr_panel.py', 'experimental/attribution/evaluate_bounded_attr.py',
           'experimental/training/evaluate_bounded_test.py', 'src/atomlens/training/magnetic_mace.py',
           'src/atomlens/training/capacity_mace.py', 'src/atomlens/training/checkpoint.py',
           'src/atomlens/training/data_loss.py', 'src/atomlens/models.py',
           'src/atomlens/gating.py', 'src/atomlens/channel_gating.py']


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def identifier(row):
    return str(row.get('frame_id', row.get('source_id')))


def volume_quantiles(rows, count, median_only=False):
    """Stable, outcome-free selection; ties use the published record identity."""
    if len(rows) < count or len({identifier(r) for r in rows}) != len(rows):
        raise ValueError('Insufficient records or repeated source identities')
    if not all(np.isfinite(r['volume_per_atom_A3']) and r['volume_per_atom_A3'] > 0 for r in rows):
        raise ValueError('Invalid geometry volume')
    ordered = sorted(rows, key=lambda r: (r['volume_per_atom_A3'], identifier(r)))
    indices = [len(rows) // 2] if median_only else np.rint(np.linspace(0, len(rows) - 1, count)).astype(int).tolist()
    if len(set(indices)) != count:
        raise ValueError('Selection would repeat a record')
    return [ordered[i] for i in indices]


def canonical_key(i, j, shift):
    shift = tuple(int(x) for x in shift)
    if i > j or (i == j and shift < (0, 0, 0)):
        i, j, shift = j, i, tuple(-x for x in shift)
    return int(i), int(j), shift


def align_scores(reference_keys, changed_keys, changed_scores, new_to_old=None):
    if len(changed_keys) != len(changed_scores):
        raise ValueError('Pair identities and scores have different lengths')
    mapped = {}
    for (i, j, shift), value in zip(changed_keys, changed_scores):
        if new_to_old is not None:
            i, j = int(new_to_old[i]), int(new_to_old[j])
        key = canonical_key(i, j, shift)
        if key in mapped:
            raise ValueError('Repeated periodic pair identity after alignment')
        mapped[key] = float(value)
    expected = [canonical_key(i, j, s) for i, j, s in reference_keys]
    if set(expected) != set(mapped) or len(expected) != len(mapped):
        raise ValueError('Transformed graph has different periodic pair identities')
    return np.asarray([mapped[k] for k in expected])


def register():
    if OUT.exists(): raise FileExistsError('External panel already registered; retain it')
    primary, registration = locked_runs(ROOT)
    runs = [dict(variant='frozen_mace', seed=None)] + [r for r in primary if 'chgnet' not in r['variant']]
    original = read(ROOT / 'results/interpretability_bounded_20261116/protocol.json')
    if len(runs) != 16 or {(r['variant'], r.get('seed')) for r in runs} != {(r['variant'], r.get('seed')) for r in original['runs']}:
        raise ValueError('Primary MACE model panel changed')
    sr = read(FILES['sr_relax'].parent / 'manifest.json')
    la = read(FILES['la'].parent / 'manifest.json')
    cs = read(FILES['cs'].parent / 'manifest.json')
    expected = dict(sr_relax=sr['records_sha256']['relaxation_records'], sr_qha=sr['records_sha256']['qha_records'],
                    la=la['groups']['U-3p5_AFM']['records_sha256'], cs=cs['records_sha256'])
    for name, file in FILES.items():
        if sha(file) != expected[name]: raise ValueError('External records changed: ' + name)
    raw = {name: [json.loads(x) for x in p.read_text().splitlines()] for name, p in FILES.items()}
    strata = [dict(key='SrMnO3:AFM_GGA+eU:relaxation', source='sr_relax', count=6,
                   rows=[r for r in raw['sr_relax'] if r['source_group'] == 'AFM_GGA+eU']),
              dict(key='SrMnO3:GGA+eU:QHA', source='sr_qha', count=6,
                   rows=[r for r in raw['sr_qha'] if r['source_group'] == 'GGA+eU']),
              dict(key='LaMnO3:U-3p5_AFM', source='la', count=12, rows=raw['la'])]
    cs_rows = [r for r in raw['cs'] if r['distance_regime'] == 'd_ge_2A']
    for phase, provenance in sorted({(r['phase'], r['provenance_group']) for r in cs_rows}):
        strata.append(dict(key='CsPbI3:' + phase + ':' + provenance, source='cs', count=1,
            rows=[r for r in cs_rows if r['phase'] == phase and r['provenance_group'] == provenance], median_only=True))
    panel, strata_records = [], []
    for stratum in strata:
        selected = volume_quantiles(stratum['rows'], stratum['count'], stratum.get('median_only', False))
        strata_records.append(dict(key=stratum['key'], candidate_records=len(stratum['rows']), selected_records=len(selected),
            source_file=str(FILES[stratum['source']].relative_to(ROOT)), selected_source_ids=[identifier(r) for r in selected]))
        for row in selected:
            panel.append(dict(index=len(panel), formula=row['formula'], source_id=identifier(row), stratum=stratum['key'],
                source_file=str(FILES[stratum['source']].relative_to(ROOT)), n_atoms=row['n_atoms'],
                volume_per_atom_A3=row['volume_per_atom_A3'], structure=row['structure'],
                structure_sha256=hashlib.sha256(json.dumps(row['structure'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()))
    if len(panel) != 42:
        raise ValueError('Expected 12 Sr, 12 La and 18 Cs source structures')
    counts = collections.Counter(r['formula'] for r in panel)
    if counts != {'SrMnO3': 12, 'LaMnO3': 12, 'CsPbI3': 18}:
        raise ValueError('Panel formula coverage changed')
    initial = {read(ROOT / r['output'] / 'manifest.json')['initialization_state_dict_sha256'] for r in primary if 'chgnet' not in r['variant']}
    if len(initial) != 1: raise ValueError('MACE initialization is inconsistent')
    source_paths = list(FILES.values()) + [p.parent / 'manifest.json' for p in FILES.values()]
    source_paths += [ROOT / p for p in SOURCES]
    protocol = dict(registered_at_utc=now(), runs=runs, checkpoint_registration=registration,
        foundation_state_dict_sha256=initial.pop(), panel=panel, strata=strata_records,
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in set(source_paths)},
        primary_attribution_protocol_sha256=sha(ROOT / 'results/interpretability_bounded_20261116/protocol.json'),
        integral_steps=original['integral_steps'], relative_residual_limit=original['relative_residual_limit'],
        channel_sum_limit_eV=original['channel_sum_limit_eV'], interventions=original['interventions'],
        symmetry=dict(rotation_seed=734, permutation_seed=1701, translation_A=[.17, -.31, .24], score_atol_eV=1e-7, score_rtol=1e-6,
            scope='Compare every signed edge score at the same integration resolution after rotation plus translation and atom permutation, aligned by original atom indices and periodic image shifts. Discrete top-k ties need not preserve an arbitrary selected set.'),
        minimum_free_GPU_MiB=12000, gpu_devices_per_process=1,
        selection='Within each Sr source group select six equally spaced volume-order ranks including endpoints; La selects twelve. Cs selects the median-volume record of each of 18 existing phase/provenance strata, retaining the pre-existing d>=2 A reporting stratum. Volume ties use source identity. No E/F/S/M target or model prediction used.',
        scope='42 external source structures times 16 fixed primary MACE weights: 672 combinations. Source frames can be correlated or physically equivalent across cells; do not treat 672 combinations as independent samples. Compare by structure, material and source stratum.',
        scientific_limit='Model-computation attribution and internal masking responses, not real bond energies or DFT causal effects. External geometries were not used for fine-tuning, but foundation-pretraining exclusion is not established.',
        primary_and_external_prediction_results_already_observed=True, test_or_model_selection_changed=False,
        auxiliary_weight_followup_status='Only the original fixed-0.1 primary weights. Later validation-selected configurations require separate attribution evaluation.')
    OUT.mkdir(); (OUT / 'cases').mkdir(); dump(OUT / 'protocol.json', protocol)
    print(json.dumps(dict(registered=True, structures=len(panel), models=len(runs), cases=len(panel) * len(runs), formula_counts=counts)))


def verify(protocol):
    _, current = locked_runs(ROOT)
    if current != protocol['checkpoint_registration']: raise ValueError('Primary selection changed')
    for path, digest in protocol['source_sha256'].items():
        if sha(ROOT / path) != digest: raise ValueError('Panel source changed: ' + path)


def wait_for_memory(protocol):
    while True:
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '--id=0'], text=True)
        free = float(out.strip())
        if free >= protocol['minimum_free_GPU_MiB']: return
        dump(OUT / 'resource_status.json', dict(at_utc=now(), phase='waiting_for_GPU_memory', pid=os.getpid(), free_MiB=free, required_MiB=protocol['minimum_free_GPU_MiB']))
        time.sleep(15)


def pair_keys(calc, atoms):
    from atomlens.gating import _batch_and_pair_info, canonical_pair_keys, edge_index_shifts
    data, ids = _batch_and_pair_info(calc, atoms)
    return canonical_pair_keys(ids, *edge_index_shifts(data)), ids


def symmetry_checks(calc, atoms, keys, reference, points, settings):
    from atomlens.gating import edge_gate_integrated_gradients
    rotation, _ = np.linalg.qr(np.random.default_rng(settings['rotation_seed']).normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0: rotation[:, 0] *= -1
    rigid = atoms.copy(); rigid.positions = atoms.positions @ rotation.T + settings['translation_A']
    rigid.set_cell(atoms.cell.array @ rotation.T)
    permutation = np.random.default_rng(settings['permutation_seed']).permutation(len(atoms))
    permuted = atoms[permutation]
    result = {}
    for name, changed, order in [('rotation_translation', rigid, None), ('atom_permutation', permuted, permutation)]:
        try:
            value = edge_gate_integrated_gradients(calc, changed, n_steps=points)
            changed_keys, _ = pair_keys(calc, changed)
            aligned = align_scores(keys, changed_keys, value['attribution'], order)
            delta = np.abs(aligned - reference)
            scaled = delta / (settings['score_atol_eV'] + settings['score_rtol'] * np.abs(reference))
            result[name] = dict(passed=bool(np.isfinite(aligned).all() and np.max(scaled) <= 1),
                maximum_score_difference_eV=float(np.max(delta)), maximum_normalized_error=float(np.max(scaled)), pairs=len(keys))
        except ValueError as exc:
            result[name] = dict(passed=False, error=repr(exc))
    return dict(passed=all(r['passed'] for r in result.values()), checks=result)


def summarize(protocol):
    cases = []
    for file in sorted((OUT / 'cases').glob('*.json')):
        row = read(file); cases.append(row)
    def group_summary(rows):
        wins = ties = losses = random_wins = 0
        for row in rows:
            ten = next(x for x in row['interventions']['rows'] if x['k'] == min(10, row['interventions']['n_pairs']))
            delta = ten['delta_top'] - ten['delta_nearest']
            tolerance = 1e-8 * max(ten['delta_top'], ten['delta_nearest'], 1.)
            wins += delta > tolerance; losses += delta < -tolerance; ties += abs(delta) <= tolerance
            random_wins += ten['delta_top'] > ten['random_mean']
        return dict(cases=len(rows), source_structures=len({r['sample'] for r in rows}),
            integral_passed=sum(r['integral_pass'] for r in rows), channel_sum_passed=sum(r['channel_sum_pass'] for r in rows),
            derivative_passed=sum(r['derivatives']['passed'] for r in rows), symmetry_passed=sum(r['symmetry']['passed'] for r in rows),
            top10_vs_nearest=dict(wins=int(wins), ties=int(ties), losses=int(losses)), top10_above_random_mean=int(random_wins))
    summary = dict(at_utc=now(), protocol_sha256=sha(OUT / 'protocol.json'), expected_cases=len(protocol['runs']) * len(protocol['panel']),
        overall=group_summary(cases), by_formula={f: group_summary([r for r in cases if r['formula'] == f]) for f in sorted({r['formula'] for r in cases})},
        by_model={m: group_summary([r for r in cases if r['model_name'] == m]) for m in sorted({r['model_name'] for r in cases})},
        by_structure={str(i): group_summary([r for r in cases if r['sample'] == i]) for i in sorted({r['sample'] for r in cases})},
        scope=protocol['scope'], scientific_limit=protocol['scientific_limit'])
    dump(OUT / 'summary.json', summary)
    return summary


def resume():
    import fcntl
    import torch
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    from atomlens.gating import edge_gate_integrated_gradients, pair_distances
    from atomlens.channel_gating import channel_integrated_gradients
    visible = [x for x in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if x.strip()]
    if visible != ['0']: raise ValueError('This registered evaluator uses exactly GPU 0')
    torch.set_num_threads(2); protocol = read(OUT / 'protocol.json')
    with (OUT / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify(protocol)
        if (OUT / 'completed.json').exists(): return
        try:
            for run in protocol['runs']:
                verify(protocol)
                name = run['variant'] + (f"_seed{run['seed']}" if run['seed'] is not None else '')
                calc = model = None
                for sample in protocol['panel']:
                    target = OUT / 'cases' / f"{name}_sample{sample['index']:02d}.json"
                    if target.exists():
                        old = read(target)
                        if old['run'] != run or old['source_id'] != sample['source_id'] or old['protocol_sha256'] != sha(OUT / 'protocol.json'):
                            raise ValueError('Saved case identity changed')
                        continue
                    wait_for_memory(protocol); started = time.time()
                    dump(OUT / 'status.json', dict(at_utc=now(), phase='attribution', pid=os.getpid(), model=name, sample=sample['index'], formula=sample['formula']))
                    if model is None:
                        calc, model = restore(run, ROOT, sample['formula'])
                        if not run.get('output'):
                            h = hashlib.sha256()
                            for key, value in sorted(model.state_dict().items()):
                                h.update(key.encode()); h.update(value.detach().cpu().numpy().tobytes())
                            if h.hexdigest() != protocol['foundation_state_dict_sha256']: raise ValueError('Frozen initialization changed')
                    if hasattr(model, 'formula'): model.formula = sample['formula']
                    calc.reset(); atoms = AseAtomsAdaptor.get_atoms(Structure.from_dict(sample['structure']))
                    derivatives = derivative_checks(calc, atoms)
                    for points in protocol['integral_steps']:
                        edge = edge_gate_integrated_gradients(calc, atoms, n_steps=points)
                        residual = abs(float(edge['completeness_residual'])) / max(abs(float(edge['energy_full'] - edge['energy_closed'])), 1e-12)
                        if residual <= protocol['relative_residual_limit']: break
                    keys, ids = pair_keys(calc, atoms); _, _, distances = pair_distances(calc, atoms, ids)
                    channels = channel_integrated_gradients(calc, atoms, n_steps=points)
                    error = float(np.max(np.abs(channels['attribution_total'] - edge['attribution'])))
                    shares = np.abs(channels['attribution_per_layer_channel']).sum(axis=0)
                    shares = shares / shares.sum() if shares.sum() else shares
                    intervention = interventions(calc, atoms, edge['attribution'], distances)
                    symmetry = symmetry_checks(calc, atoms, keys, edge['attribution'], points, protocol['symmetry'])
                    row = dict(run=run, model_name=name, sample=sample['index'], formula=sample['formula'], source_id=sample['source_id'], stratum=sample['stratum'],
                        n_atoms=len(atoms), keys=keys, distances_A=distances.tolist(), attribution=edge['attribution'].tolist(),
                        energy_full=float(edge['energy_full']), energy_closed=float(edge['energy_closed']), integration_points=points,
                        relative_residual=residual, integral_pass=bool(np.isfinite(residual) and residual <= protocol['relative_residual_limit']),
                        channel_sum_max_error_eV=error, channel_sum_pass=bool(np.isfinite(error) and error <= protocol['channel_sum_limit_eV']),
                        channel_names=channels['channels'], channel_absolute_share=shares.tolist(), derivatives=derivatives,
                        interventions=intervention, symmetry=symmetry, seconds=time.time() - started, protocol_sha256=sha(OUT / 'protocol.json'))
                    dump(target, row)
                    print(json.dumps(dict(model=name, sample=sample['index'], seconds=row['seconds'], integral=row['integral_pass'], symmetry=symmetry['passed'])), flush=True)
                del model, calc; gc.collect(); torch.cuda.empty_cache(); summarize(protocol)
            verify(protocol); summary = summarize(protocol)
            if summary['overall']['cases'] != summary['expected_cases']: raise ValueError('Matrix incomplete')
            dump(OUT / 'completed.json', dict(at_utc=now(), cases=summary['expected_cases'], summary_sha256=sha(OUT / 'summary.json'),
                protocol_sha256=sha(OUT / 'protocol.json'), results_sha256={p.name: sha(p) for p in sorted((OUT / 'cases').glob('*.json'))},
                scope='All registered cases computed; numerical or intervention failures remain in the summary and are not silently discarded.'))
            dump(OUT / 'status.json', dict(at_utc=now(), phase='complete', pid=os.getpid()))
        except Exception as exc:
            dump(OUT / 'status.json', dict(at_utc=now(), phase='needs_diagnosis', pid=os.getpid(), error=repr(exc)))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register', action='store_true'); group.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.register: register()
    else: resume()
