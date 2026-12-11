"""Descriptive, geometry-only cross-split audit at looser matching tolerances.

This audit does not change the registered split or select models using test labels.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import itertools
import json
import os
from pathlib import Path
import time

from evaluate_bounded_test import ROOT, dump, read, sha


def main():
    from pymatgen.core import Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher, ElementComparator
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    output = ROOT/'results/near_duplicate_audit_20261116'
    paths = {name:ROOT/f'data/mptrj/prepared/{name}.jsonl' for name in ['train', 'validation', 'test']}
    settings = dict(ltol=.05, stol=.10, angle_tol=2., primitive_cell=True,
                    scale=False, attempt_supercell=True, allow_subset=False)
    protocol = dict(split_sha256={name:sha(path) for name,path in paths.items()}, settings=settings,
        symmetric_relative_volume_limit=.05, script_sha256=sha(Path(__file__)),
        purpose='Descriptive near-geometry sensitivity audit; labels unused; fixed model selection and splits unchanged',
        tolerances='5% lattice-length tolerance, 0.10 normalized site-distance tolerance, 2 degree angle tolerance; no volume rescaling')
    if output.exists():
        if not args.resume or read(output/'protocol.json') != protocol:
            raise ValueError('Existing audit requires identical --resume protocol')
        if (output/'completed.json').exists():
            raise ValueError('Audit already complete')
    else:
        if args.resume:
            raise ValueError('No audit to resume')
        output.mkdir(); dump(output/'protocol.json', protocol)
    entries = {}
    for name,path in paths.items():
        entries[name] = []
        for line in path.read_text().splitlines():
            row = json.loads(line); structure = Structure.from_dict(row['structure'])
            entries[name].append(dict(identity={k:row[k] for k in ['formula', 'material_id', 'task_id', 'frame_id']},
                                      structure=structure, volume=structure.volume/len(structure)))
    journal = output/'pairs.jsonl'
    previous = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    seen = {tuple(row['pair_index']) for row in previous}
    if len(seen) != len(previous):
        raise ValueError('Duplicate candidate identifiers in audit journal')
    matcher = StructureMatcher(**settings, comparator=ElementComparator())
    started = time.time(); counts = {}
    with journal.open('a') as stream:
        for pair_number,(left_name,right_name) in enumerate(itertools.combinations(entries, 2)):
            total = candidates = 0
            for i,left in enumerate(entries[left_name]):
                for j,right in enumerate(entries[right_name]):
                    if left['identity']['formula'] != right['identity']['formula']:
                        continue
                    total += 1
                    if abs(left['volume']-right['volume'])/max(left['volume'],right['volume']) > .05:
                        continue
                    candidates += 1
                    key = (pair_number, i, j)
                    if key in seen:
                        continue
                    value = dict(pair_index=list(key), left_split=left_name, right_split=right_name,
                                 left=left['identity'], right=right['identity'])
                    try:
                        value['near_match'] = bool(matcher.fit(left['structure'], right['structure'], symmetric=True))
                    except Exception as exc:
                        value.update(near_match=None, error=repr(exc))
                    stream.write(json.dumps(value)+'\n'); stream.flush()
                    seen.add(key); previous.append(value)
                    if len(seen) % 100 == 0:
                        status = dict(phase='auditing', pid=os.getpid(), evaluated_pairs=len(seen),
                                      split_pair=f'{left_name}/{right_name}', seconds=time.time()-started)
                        dump(output/'status.json', status); print(json.dumps(status), flush=True)
            counts[f'{left_name}/{right_name}'] = dict(same_formula_pairs=total, candidates=candidates)
    for name,path in paths.items():
        if sha(path) != protocol['split_sha256'][name]:
            raise ValueError('Split changed during audit')
    matches = [row for row in previous if row['near_match'] is True]
    errors = [row for row in previous if row['near_match'] is None]
    touched = {name:sorted({row[side]['frame_id'] for row in matches for side in ['left', 'right']
                           if row[side+'_split'] == name}) for name in entries}
    dump(output/'completed.json', dict(protocol=protocol, counts=counts, near_pairs=matches, errors=errors,
        matched_frames=touched, evaluated_candidates=len(previous), journal_sha256=sha(journal),
        seconds_this_invocation=time.time()-started,
        interpretation='Similarity flags are tolerance-dependent. This does not establish pretraining independence or alter the test split.'))
    dump(output/'status.json', dict(phase='complete', pid=os.getpid(), near_pairs=len(matches), errors=len(errors)))
    print(json.dumps(dict(complete=True, near_pairs=len(matches), errors=len(errors),
                         matched_frames={k:len(v) for k,v in touched.items()})), flush=True)


if __name__ == '__main__':
    main()
