"""Read-only, tight geometry overlap audit; no test energy/force prediction."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import itertools
import json
import time
from pathlib import Path

from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher, ElementComparator


def main():
    start = time.time()
    folder = Path('data/mptrj/prepared')
    entries = {}
    for split in ['train','validation','test']:
        # Only identities and geometry enter this audit; labels are not used.
        entries[split] = []
        for line in (folder/f'{split}.jsonl').read_text().splitlines():
            row = json.loads(line)
            structure = Structure.from_dict(row['structure'])
            entries[split].append(dict(id={key:row[key] for key in ['formula','material_id','task_id','frame_id']},
                                       structure=structure,volume_per_atom=structure.volume/len(structure)))
    settings = dict(ltol=1e-5,stol=1e-4,angle_tol=.01,primitive_cell=True,
                    scale=False,attempt_supercell=True,allow_subset=False)
    matcher = StructureMatcher(**settings,comparator=ElementComparator())
    matches,errors,counts = [],[],{}
    for left_name,right_name in itertools.combinations(entries,2):
        total = candidate_count = 0
        for left in entries[left_name]:
            for right in entries[right_name]:
                if left['id']['formula']!=right['id']['formula']:continue
                total += 1
                if abs(left['volume_per_atom']/right['volume_per_atom']-1)>1e-3:continue
                candidate_count += 1
                try:
                    match = matcher.fit(left['structure'],right['structure'],symmetric=True)
                except Exception as exc:
                    errors.append(dict(left=left['id'],right=right['id'],error=repr(exc)))
                    continue
                if match:
                    matches.append(dict(left_split=left_name,right_split=right_name,
                                        left=left['id'],right=right['id']))
        counts[f'{left_name}/{right_name}'] = dict(same_formula_pairs=total,volume_filtered_candidates=candidate_count)
        print(left_name,right_name,'candidates',candidate_count,'matches so far',len(matches),flush=True)
    result = dict(settings=settings,volume_per_atom_relative_prefilter=1e-3,counts=counts,
        geometry_equivalent_cross_split_pairs=matches,matcher_errors=errors,
        passed=not matches and not errors,seconds=time.time()-start,
        scope='Tight element/geometry overlap check, including atom-order/cell equivalence; no claim about looser near duplicates or pretraining independence')
    destination = Path('results/structural_overlap_audit_20261116.json')
    destination.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],matches=len(matches),errors=len(errors),seconds=result['seconds'])),flush=True)


if __name__=='__main__':main()
