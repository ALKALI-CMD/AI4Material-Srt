"""Validate MPtrj labels and split connected material/task/geometry groups."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import collections
import hashlib
import json
import math
import random
from pathlib import Path


def finite_array(value, shape):
    if not shape:
        return isinstance(value, (float, int)) and math.isfinite(value)
    return isinstance(value, list) and len(value) == shape[0] and all(
        finite_array(x, shape[1:]) for x in value)


def normalize(record):
    raw = record['raw']
    structure = raw['structure']
    n = len(structure['sites'])
    energy = raw.get('energy_per_atom')
    if not n or not finite_array(energy, ()):
        raise ValueError('Missing/nonfinite corrected energy')
    raw_total = raw.get('uncorrected_total_energy')
    corrected_total = raw.get('corrected_total_energy')
    if not finite_array(raw_total, ()) or not finite_array(corrected_total, ()):
        raise ValueError('Both native raw and corrected total energies are required')
    if abs(corrected_total/n-energy)>1e-6:
        raise ValueError('Corrected total/per-atom energies disagree')
    forces = raw.get('force')
    if not finite_array(forces, (n, 3)):
        raise ValueError('Missing/malformed forces')
    stress = raw.get('stress')
    if stress is not None and not finite_array(stress, (3, 3)):
        raise ValueError('Malformed stress')
    moments = raw.get('magmom')
    if moments is None:
        moments = [None] * n
    if not isinstance(moments, list) or len(moments) != n:
        raise ValueError('Malformed site magnetic moments')
    mask = [v is not None for v in moments]
    if any(known and not finite_array(v, ()) for v, known in zip(moments, mask)):
        raise ValueError('Nonfinite magnetic label')
    # Ignore serialized cartesian coordinates and derived lattice lengths.
    geometry = dict(lattice=structure['lattice']['matrix'],
                    sites=[dict(species=s['species'], abc=s['abc']) for s in structure['sites']])
    geometry_id = hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()
    return dict(formula=record['formula'], material_id=record['material_id'],
                frame_id=record['frame_id'], task_id=record['task_id'], structure=structure,
                geometry_id=geometry_id, n_atoms=n, energy_per_atom_eV=energy,
                raw_energy_per_atom_eV=raw_total/n, raw_energy_total_eV=raw_total,
                mp2020_correction_per_atom_eV=(corrected_total-raw_total)/n,
                energy_total_eV=energy*n, forces_eV_per_A=forces,
                stress_GPa=None if stress is None else [[-0.1*v for v in row] for row in stress],
                stress_mask=stress is not None,
                magnetic_magnitude_muB=[abs(v) if known else None for v, known in zip(moments, mask)],
                magnetic_mask=mask)


def grouped_split(rows, seed=17):
    parent = list(range(len(rows)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owners = {}
    for i, row in enumerate(rows):
        for field in ['material_id', 'task_id', 'geometry_id']:
            key = field, row[field]
            if key in owners:
                parent[root(i)] = root(owners[key])
            owners[key] = i
    groups = collections.defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    by_formula = collections.defaultdict(list)
    for members in groups.values():
        formulas = {rows[i]['formula'] for i in members}
        if len(formulas) != 1:
            raise ValueError('An identity joins different compositions')
        by_formula[next(iter(formulas))].append(members)
    assignment, coverage = {}, {}
    for formula, members in sorted(by_formula.items()):
        members.sort(key=lambda group: min(rows[i]['material_id'] for i in group))
        random.Random(seed).shuffle(members)
        count = len(members)
        # Never break a connected group to manufacture a test set.
        if count < 3:
            coverage[formula] = dict(groups=count, independent_split_available=False)
            for group in members:
                for i in group:
                    assignment[i] = 'train_only'
            continue
        val = max(1, round(count*.15))
        test = max(1, round(count*.15))
        for index, group in enumerate(members):
            split = 'validation' if index < val else 'test' if index < val+test else 'train'
            for i in group:
                assignment[i] = split
        coverage[formula] = dict(groups=count, independent_split_available=True)
    for field in ['material_id', 'task_id', 'geometry_id']:
        observed = {}
        for i, row in enumerate(rows):
            previous = observed.setdefault(row[field], assignment[i])
            assert previous == assignment[i], f'{field} leaks across splits'
    return assignment, coverage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path('data/mptrj/three_materials.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('data/mptrj/prepared'))
    args = parser.parse_args()
    rows, rejected = [], []
    for line in args.input.read_text().splitlines():
        record = json.loads(line)
        try:
            rows.append(normalize(record))
        except ValueError as error:
            rejected.append(dict(material_id=record['material_id'], frame_id=record['frame_id'],
                                 reason=str(error)))
    if not rows:
        raise ValueError('No valid structures; do not start training')
    assignment, coverage = grouped_split(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    for split in ['train', 'validation', 'test', 'train_only']:
        content = ''.join(json.dumps(row, allow_nan=False)+'\n' for i, row in enumerate(rows)
                          if assignment[i] == split)
        (args.output/f'{split}.jsonl').write_text(content)
    counts = collections.Counter((r['formula'], assignment[i]) for i, r in enumerate(rows))
    report = dict(source_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                  seed=17, group_fields=['material_id', 'task_id', 'geometry_id'],
                  formula_coverage=coverage, accepted=len(rows), rejected=rejected,
                  counts={f'{formula}/{split}': n for (formula, split), n in sorted(counts.items())},
                  leakage_checks_passed=True,
                  scope='Grouped MPtrj fine-tuning split, not unseen-pretraining/independent DFT evaluation')
    (args.output/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
