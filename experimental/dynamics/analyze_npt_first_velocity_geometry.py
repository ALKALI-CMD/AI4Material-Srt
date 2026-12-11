"""Complete the first velocity-pair geometry/time/space checks with frozen methods."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
import numpy as np
import analyze_npt_first_velocity_pair_20261118 as parent
import analyze_npt_heating_cooling as geometry
import audit_npt_geometry403_20261118 as statistics
import audit_npt_spatial440_20261118 as spatial
import audit_periodic_neighbours_20261118 as neighbours

ROOT, MD = parent.ROOT,parent.MD
OUT=ROOT/'results/npt_first_velocity_geometry_20261118'
OLD_GEOMETRY=geometry.OUT
OLD_SPATIAL=spatial.OUT
OLD_NEIGHBOURS=neighbours.OUT
read,dump,sha,now=parent.read,parent.dump,parent.sha,parent.now


def verify(p):
    for name,digest in p['dependencies_sha256'].items():assert sha(ROOT/name)==digest


def register():
    assert not OUT.exists()
    result=read(parent.OUT/'completed.json');assert result['stages']==result['numeric_passed_stages']==14
    parent.verify(read(parent.OUT/'protocol.json'))
    jobs=read(parent.OUT/'protocol.json')['jobs']
    old={c['relative_folder']:c for c in read(OLD_SPATIAL/'protocol.json')['cases']}
    deps=[parent.OUT/'protocol.json',parent.OUT/'completed.json',parent.OUT/'evidence.zip',MD/'protocol.json',
        OLD_GEOMETRY/'protocol.json',OLD_SPATIAL/'protocol.json',OLD_NEIGHBOURS/'protocol.json',Path(__file__)]
    deps += [Path(m.__file__) for m in [parent,geometry,statistics,spatial,neighbours,neighbours.geometry]]
    cases=[]
    for job in jobs:
        for stage in job['stages']:
            relative=job['key']+'/'+parent.stage_name(stage);folder=MD/relative
            case=dict(job=job['key'],system=job['system'],stage=stage,relative_folder=relative,
                source_completion_sha256=sha(folder/'completed.json'),source_manifest_sha256=sha(folder/'manifest.json'))
            deps += [folder/'completed.json',folder/'manifest.json']
            if job['velocity_seed']==37:
                assert old[relative]['geometry_completion_sha256']==sha(OLD_GEOMETRY/relative/'completed.json')
                c=read(OLD_GEOMETRY/relative/'completed.json')
                assert c['source_completion_sha256']==case['source_completion_sha256'] and c['source_manifest_sha256']==case['source_manifest_sha256']
                for name,h in c['artifact_sha256'].items():assert sha(OLD_GEOMETRY/relative/name)==h
                deps += [OLD_GEOMETRY/relative/n for n in ['completed.json',*c['artifact_sha256']]]
            cases.append(case)
    for module,base in [(spatial,OLD_SPATIAL),(neighbours,OLD_NEIGHBOURS)]:module.verify(read(base/'protocol.json'))
    OUT.mkdir()
    for name in ['geometry','statistics','spatial','neighbours']:(OUT/name).mkdir()
    for name in ['statistics','spatial','neighbours']:(OUT/name/'cases').mkdir()
    scope='Same complete 14 stages from the first frozen-MACE Sr seed37/73 pair. Carry seven previously verified seed37 geometry records and calculate all saved frames for seven seed73 stages with the unchanged geometry library. Independently check all 13 temporal series, four spatial observables and three deterministic production neighbour frames per stage using the existing registered methods/tolerances. Orientation/Q2 themselves remain same-library replay. No new acceptance gate, equilibrium, size or phase claim.'
    p=dict(at_utc=now(),jobs=jobs,cases=cases,dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in dict.fromkeys(deps)},scope=scope)
    dump(OUT/'protocol.json',p);print(json.dumps(dict(registered=True,protocol_sha256=sha(OUT/'protocol.json'))))


def run():
    p=read(OUT/'protocol.json');verify(p);geometry.OUT=OUT/'geometry'
    for job in p['jobs']:
        for stage in job['stages']:
            relative=job['key']+'/'+parent.stage_name(stage)
            if job['velocity_seed']==37:
                target=geometry.OUT/relative;target.mkdir(parents=True)
                for name in ['completed.json','geometry.jsonl','geometry_arrays.npz']:
                    shutil.copyfile(OLD_GEOMETRY/relative/name,target/name)
            else:
                dump(OUT/'status.json',dict(at_utc=now(),phase='geometry',pid=os.getpid(),stage=stage['index']))
            result=geometry.analyze_stage(job,stage);assert result is not None
    cases=[]
    for c in p['cases']:
        cases.append(dict(c,geometry_completion_sha256=sha(geometry.OUT/c['relative_folder']/'completed.json')))
    statistics.OUT=OUT/'statistics';statistics.OBS=geometry.OUT
    jobs={j['key']:j for j in p['jobs']};stat_rows=[]
    for index,c in enumerate(cases):
        dump(OUT/'status.json',dict(at_utc=now(),phase='temporal_audit',pid=os.getpid(),stage=index))
        stat_rows.append(statistics.audit_stage(c,jobs[c['job']],index))
    dump(OUT/'statistics/completed.json',dict(at_utc=now(),stages=14,series=182,rows=stat_rows))
    for module,label,old_base in [(spatial,'spatial',OLD_SPATIAL),(neighbours,'neighbours',OLD_NEIGHBOURS)]:
        chosen=cases
        if label=='neighbours':
            chosen=[]
            for c in cases:
                with np.load(geometry.OUT/c['relative_folder']/'geometry_arrays.npz',allow_pickle=False) as z:times=z['time_ps'].copy()
                production=np.flatnonzero(times>c['stage']['equilibration_ps'])
                indices=production[np.linspace(0,len(production)-1,3).round().astype(int)]
                chosen.append(dict(c,frame_indices=indices.tolist(),frame_times_ps=times[indices].tolist()))
        protocol=dict(read(old_base/'protocol.json'),at_utc=now(),cases=chosen,scope=p['scope'])
        protocol['dependencies_sha256']=dict(protocol['dependencies_sha256'],**{str(OUT.relative_to(ROOT)/'protocol.json'):sha(OUT/'protocol.json')})
        if label=='neighbours':protocol.update(stages=14,frames=42)
        module.OUT=OUT/label;module.OBS=geometry.OUT
        dump(module.OUT/'protocol.json',protocol);dump(module.OUT/'launch.json',read(OUT/'launch.json'))
        dump(OUT/'status.json',dict(at_utc=now(),phase=label,pid=os.getpid()))
        module.run()
    summaries={}
    for seed in [37,73]:
        rows=[r for r in stat_rows if jobs[r['case']['job']]['velocity_seed']==seed]
        summaries[str(seed)]=dict(stages=len(rows),preliminary_passed=sum(r['preliminary_passed'] for r in rows),
            all_six_modes_passed=sum(r['all_six_mode_checks'] for r in rows),
            both_passed=sum(r['preliminary_passed'] and r['all_six_mode_checks'] for r in rows),
            production_frames=sum(r['production_frames'] for r in rows),fully_valid_production_frames=sum(r['fully_valid_production_frames'] for r in rows))
    verify(p)
    result=dict(at_utc=now(),stages=14,carried_geometry_stages=7,new_geometry_stages=7,temporal_series_checked=182,
        spatial=read(OUT/'spatial/completed.json'),neighbours=read(OUT/'neighbours/completed.json'),
        by_velocity_seed=summaries,protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope'])
    dump(OUT/'completed.json',result)
    files=[OUT/'protocol.json',OUT/'launch.json',OUT/'completed.json',OUT/'statistics/completed.json',Path(__file__)]
    files+=list((OUT/'statistics/cases').glob('*/*'))
    files+=[OUT/label/name for label in ['spatial','neighbours'] for name in ['protocol.json','completed.json','archive_receipt.json','audit_evidence.zip']]
    files += [f for f in (OUT/'geometry').rglob('*') if f.is_file() and f.name in ['completed.json','geometry_arrays.npz','geometry.jsonl']]
    files += [ROOT/n for n in p['dependencies_sha256'] if not n.endswith('.zip')]
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):name=str(f.relative_to(ROOT));z.write(f,name);manifest[name]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    dump(OUT/'archive_receipt.json',dict(sha256=sha(OUT/'evidence.zip'),files=len(manifest),parent_thermodynamic_archive_sha256=sha(parent.OUT/'evidence.zip')))
    dump(OUT/'status.json',dict(at_utc=now(),phase='complete',pid=os.getpid()))


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    with (OUT/'worker.log').open('xb') as f:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    result=dict(at_utc=now(),pid=child.pid,command=command);dump(OUT/'launch.json',result);print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for name in ['register','launch','run']:g.add_argument('--'+name,action='store_true')
    a=parser.parse_args()
    if a.register:register()
    elif a.launch:launch()
    else:
        try:run()
        except Exception as error:dump(OUT/'failure.json',dict(at_utc=now(),error=repr(error)));raise
