"""Strict geometry overlap audit of all external LaMnO3 groups against this study."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import bisect
import hashlib
import json
from pathlib import Path
import time
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import ElementComparator,StructureMatcher

ROOT=Path(__file__).resolve().parents[2]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started=time.time()
    folder=ROOT/'data/external/4tu_428049a0/prepared'
    manifest=json.loads((folder/'manifest.json').read_text())
    datasets={name:ROOT/f'data/mptrj/prepared/{name}.jsonl' for name in ['train','validation','test']}
    source_hashes={name:sha(path) for name,path in datasets.items()}
    mp=[]
    for split,path in datasets.items():
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row['formula']=='LaMnO3':
                structure=Structure.from_dict(row['structure'])
                mp.append(dict(structure=structure,volume=structure.volume/len(structure),
                    split=split,frame_id=row['frame_id'],material_id=row['material_id']))
    mp.sort(key=lambda r:r['volume']);volumes=[r['volume'] for r in mp]
    settings=dict(ltol=1e-5,stol=1e-4,angle_tol=.01,primitive_cell=True,scale=False,
                  attempt_supercell=True,allow_subset=False)
    matcher=StructureMatcher(comparator=ElementComparator(),**settings)
    summaries={};matches=[];errors=[]
    for name,details in manifest['groups'].items():
        path=folder/f'{name}.jsonl'
        if sha(path)!=details['records_sha256']:raise ValueError('Prepared group changed: '+name)
        candidates=0;processed=0
        for line in path.read_text().splitlines():
            row=json.loads(line);structure=Structure.from_dict(row['structure']);volume=structure.volume/len(structure)
            lower=bisect.bisect_left(volumes,volume/1.001)
            upper=bisect.bisect_right(volumes,volume/.999)
            for reference in mp[lower:upper]:
                candidates+=1
                try:equivalent=matcher.fit(structure,reference['structure'],symmetric=True)
                except Exception as exc:
                    errors.append(dict(group=name,frame_id=row['frame_id'],mp_frame_id=reference['frame_id'],error=repr(exc)));continue
                if equivalent:
                    matches.append(dict(group=name,frame_id=row['frame_id'],mp_split=reference['split'],
                                        mp_frame_id=reference['frame_id'],mp_material_id=reference['material_id']))
            processed+=1
        summaries[name]=dict(structures=processed,volume_filtered_candidates=candidates)
        print(json.dumps(dict(group=name,**summaries[name],matches_so_far=len(matches),errors=len(errors))),flush=True)
    for name,path in datasets.items():
        if sha(path)!=source_hashes[name]:raise ValueError('MPtrj split changed')
    result=dict(settings=settings,volume_relative_filter=1e-3,groups=summaries,mptrj_structures=len(mp),
        exact_equivalent_pairs=matches,errors=errors,mptrj_split_sha256=source_hashes,
        external_manifest_sha256=sha(folder/'manifest.json'),seconds=time.time()-started,
        scope='Strict equivalence against the 261 selected MPtrj LaMnO3 frames only; no global pretraining independence or looser-neighbor claim')
    (folder/'overlap_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(matches=len(matches),errors=len(errors),seconds=result['seconds'])),flush=True)


if __name__=='__main__':main()
