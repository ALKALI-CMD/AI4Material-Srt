"""Explain existing geometry masks without changing registered thresholds."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import collections
import datetime
import hashlib
import json
import os
import subprocess
import sys
import numpy as np
from ase import Atoms
from perovskite_geometry import analyze

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
MD=ROOT/'results/npt_heating_cooling_20261117'
GEOMETRY=ROOT/'results/npt_observables_20261117'
OUT=ROOT/'results/cspbi3_geometry_failure_diagnostic_20261118'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()


def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False)


def case_folder(job,stage):
    return MD/job['key']/f"stage_{stage['index']:02d}_{stage['direction']}_{stage['temperature_K']}K"


def register():
    parent=read(MD/'protocol.json')
    jobs={j['key']:j for j in parent['jobs']}
    cases=[]
    for tier in ['pilot','dwell_check']:
        for model in ['frozen_mace','fusion_seed17']:
            key=f'{tier}__CsPbI3_black__{model}__v37';job=jobs[key]
            for index in [0,3]:
                stage=next(s for s in job['stages'] if s['index']==index)
                base=case_folder(job,stage)
                completed=read(base/'completed.json')
                assert completed['manifest_sha256']==sha(base/'manifest.json')
                cases.append(dict(job_key=key,stage_index=index,stage=stage,base=str(base.relative_to(ROOT)),
                                  completion_sha256=sha(base/'completed.json'),manifest_sha256=sha(base/'manifest.json')))
    OUT.mkdir(exist_ok=False)
    # Freeze a census of all already committed Cs geometry records, independently
    # of the fixed eight-case raw-frame panel.
    census=[]
    for path in sorted(GEOMETRY.glob('*CsPbI3_black*/stage_*/completed.json')):
        old=read(path); source=MD/path.parent.parent.name/path.parent.name/'completed.json'
        assert old['source_completion_sha256']==sha(source)
        assert sha(path.parent/'geometry.jsonl')==old['artifact_sha256']['geometry.jsonl']
        rows=[json.loads(line) for line in (path.parent/'geometry.jsonl').read_text().splitlines()]
        production=[r for r in rows if r['production']]
        assert len(production)==old['production_frames']
        count=lambda predicate:sum(bool(predicate(r)) for r in production)
        census.append(dict(job=path.parent.parent.name,stage=old['stage'],frames=len(production),
              fully_valid=count(lambda r:r['fully_valid']),exceptions=count(lambda r:'error' in r),
              topology_invalid=count(lambda r:'error' not in r and not r['corner_sharing_topology']),
              any_local_invalid=count(lambda r:'error' not in r and r['local_valid_fraction']<1),
              mean_local_valid_fraction=float(np.mean([r['local_valid_fraction'] for r in production])),
              minimum_local_valid_fraction=float(min(r['local_valid_fraction'] for r in production)),
              source_completion_sha256=sha(source),geometry_completion_sha256=sha(path),
              geometry_rows_sha256=sha(path.parent/'geometry.jsonl')))
    write(OUT/'existing_geometry_census.json',dict(at_utc=now(),stages=census,
          scope='All completed Cs geometry records available at this snapshot. Frame counts are correlated observations, not independent samples.'))
    write(OUT/'protocol.json',dict(at_utc=now(),parent_protocol_sha256=sha(MD/'protocol.json'),cases=cases,
          source_sha256=sha(Path(__file__)),geometry_source_sha256=sha(Path(__file__).with_name('perovskite_geometry.py')),
          census_sha256=sha(OUT/'existing_geometry_census.json'),frames_per_case=16,
          selection='16 uniformly spaced production-frame indices, including first and last, chosen only by time; two fixed models, 300/750 K heating, and 5/10 ps dwell. No selection by failure severity.',
          thresholds=dict(seventh_to_sixth_min=1.15,opposite_angle_min_degrees=140.,orientation_fit_max=.25),
          scope='Diagnose causes of existing geometry masks. Preserve every original threshold and result. No phase or temperature-transition assignment; detailed sample is not a full-trajectory rate estimator.'))
    print(json.dumps(dict(registered=True,existing_census_stages=len(census),detailed_cases=len(cases),selected_frames=16*len(cases))))


def run():
    protocol=read(OUT/'protocol.json')
    assert sha(Path(__file__))==protocol['source_sha256']
    assert sha(Path(__file__).with_name('perovskite_geometry.py'))==protocol['geometry_source_sha256']
    assert sha(MD/'protocol.json')==protocol['parent_protocol_sha256']
    jobs={j['key']:j for j in read(MD/'protocol.json')['jobs']};results=[]
    for case in protocol['cases']:
        base=ROOT/case['base'];job=jobs[case['job_key']];reference=job['geometry_reference']
        assert sha(base/'completed.json')==case['completion_sha256']
        assert sha(base/'manifest.json')==case['manifest_sha256']
        manifest=read(base/'manifest.json');available=[];chunk_hashes={}
        for chunk in manifest['chunks']:
            path=base/chunk['file'];assert sha(path)==chunk['sha256'];chunk_hashes[chunk['file']]=chunk['sha256']
            with np.load(path,allow_pickle=False) as data:
                for index,t in enumerate(data['time_ps']):
                    if t>case['stage']['equilibration_ps']:available.append((chunk['file'],index,float(t)))
        selected=np.linspace(0,len(available)-1,protocol['frames_per_case'],dtype=int)
        assert len(set(selected))==protocol['frames_per_case']
        frames=[];atoms=Atoms(numbers=reference['numbers'],pbc=True)
        for index in selected:
            filename,within,t=available[index]
            with np.load(base/filename,allow_pickle=False) as data:
                atoms.set_cell(data['cell_A'][within]);atoms.set_positions(data['positions_A'][within])
            detail=analyze(atoms,reference)
            sites=detail['sites'];n=len(sites)
            causes={
                'shell_gap':[s['atom_index'] for s in sites if s['seventh_to_sixth_distance_ratio']<1.15],
                'opposite_angle':[s['atom_index'] for s in sites if s['minimum_opposite_angle_degrees']<140],
                'orientation_fit':[s['atom_index'] for s in sites if s['orientation_fit_RMS']>.25]}
            any_bad=set().union(*[set(v) for v in causes.values()])
            quality=not any_bad
            assert quality==detail['local_octahedron_quality']
            bad_coord={k:v for k,v in detail['x_coordination'].items() if v!=2}
            frames.append(dict(time_ps=t,chunk=filename,chunk_frame=within,sites=n,
                 fully_valid=bool(quality and detail['corner_sharing_topology']),
                 corner_sharing=detail['corner_sharing_topology'],bad_x_coordination=bad_coord,
                 maximum_anions_shared_by_B_pair=detail['maximum_anions_shared_by_a_B_pair'],
                 failed_site_indices_by_cause=causes,local_invalid_sites=len(any_bad),
                 minimum_shell_gap_ratio=min(s['seventh_to_sixth_distance_ratio'] for s in sites),
                 minimum_opposite_angle_degrees=min(s['minimum_opposite_angle_degrees'] for s in sites),
                 maximum_orientation_fit_RMS=max(s['orientation_fit_RMS'] for s in sites)))
        summary=dict(selected_frames=len(frames),fully_valid_frames=sum(f['fully_valid'] for f in frames),
                     topology_invalid_frames=sum(not f['corner_sharing'] for f in frames),
                     cause_frames={cause:sum(bool(f['failed_site_indices_by_cause'][cause]) for f in frames) for cause in ['shell_gap','opposite_angle','orientation_fit']},
                     local_invalid_site_fraction=sum(f['local_invalid_sites'] for f in frames)/sum(f['sites'] for f in frames))
        row=dict(case=case,frames=frames,summary=summary,trajectory_chunks_sha256=chunk_hashes)
        write(OUT/(case['job_key']+f"__stage{case['stage_index']}.json"),row);results.append(row)
    write(OUT/'completed.json',dict(at_utc=now(),protocol_sha256=sha(OUT/'protocol.json'),cases=results,
                                   scope=protocol['scope']))
    print(json.dumps([dict(job=r['case']['job_key'],stage=r['case']['stage_index'],**r['summary']) for r in results]),flush=True)


def launch():
    if (OUT/'launch.json').exists():raise FileExistsError('Already launched')
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    environment=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (OUT/'worker.log').open('xb') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=child.pid,command=command,at_utc=now(),protocol_sha256=sha(OUT/'protocol.json'))
    write(OUT/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true');group.add_argument('--launch',action='store_true');group.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.register:register()
    elif args.launch:launch()
    else:run()
