"""Carry verified 440-stage evidence forward; audit only the missing 15 stages."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys
import zipfile
import numpy as np
import audit_npt_spatial440_20261118 as spatial
import audit_periodic_neighbours_20261118 as neighbours

ROOT=spatial.ROOT
OUT=ROOT/'results/npt_initial455_spatial_neighbour_extension_20261118'
TARGET=ROOT/'results/npt_initial_batch455_audit_20261118'
TEMPORAL=ROOT/'results/npt_initial_batch455_summary_20261118'
OLD_SPATIAL=spatial.OUT
OLD_NEIGHBOURS=neighbours.OUT
read,dump,sha,now=spatial.read,spatial.dump,spatial.sha,spatial.now


def prior_rows(folder,expected_hash):
    assert sha(folder/'audit_evidence.zip')==expected_hash
    rows={}
    with zipfile.ZipFile(folder/'audit_evidence.zip') as z:
        manifest=json.loads(z.read('manifest.json'))
        assert len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(manifest)|{'manifest.json'}
        for f in (folder/'cases').glob('*/audit.json'):
            assert sha(f)==manifest[str(f.relative_to(ROOT))]
            row=read(f);key=row['case']['relative_folder'];assert key not in rows;rows[key]=row
    assert len(rows)==440
    return rows


def identity(row,case):
    for key in ['job','system','stage','relative_folder','source_completion_sha256','source_manifest_sha256']:
        assert row['case'][key]==case[key]
    assert sha(spatial.OBS/case['relative_folder']/'completed.json')==row['case']['geometry_completion_sha256']


def register():
    assert not OUT.exists()
    end=read(TARGET/'completed.json');target=read(TARGET/'protocol.json')
    assert end['selected_stages']==455 and end['all_selected_numerical_checks_passed']
    old_s=prior_rows(OLD_SPATIAL,'3e294d3365e6fb49ef04abd9dc3f318626c8dd033b39372bf1b1b09bd9e4501d')
    old_n=prior_rows(OLD_NEIGHBOURS,'4b8187e5321592b1746d5ec03ebae70346cf95baf4145359a6244f320481cb90')
    assert set(old_s)==set(old_n)
    selected=[]
    for case in target['cases']:
        if case['relative_folder'] in old_s:
            identity(old_s[case['relative_folder']],case);identity(old_n[case['relative_folder']],case)
            continue
        folder=spatial.OBS/case['relative_folder'];completion=read(folder/'completed.json')
        assert completion['source_completion_sha256']==case['source_completion_sha256']
        assert completion['source_manifest_sha256']==case['source_manifest_sha256']
        for name,h in completion['artifact_sha256'].items():assert sha(folder/name)==h
        selected.append(dict(case,geometry_completion_sha256=sha(folder/'completed.json')))
    assert len(selected)==15 and len(target['cases'])==455
    assert {c['relative_folder'] for c in selected}|set(old_s)=={c['relative_folder'] for c in target['cases']}
    for module,folder in [(spatial,OLD_SPATIAL),(neighbours,OLD_NEIGHBOURS)]:
        module.verify(read(folder/'protocol.json'))
    dependencies=[TARGET/'protocol.json',TARGET/'completed.json',TEMPORAL/'summary.json',
        OLD_SPATIAL/'protocol.json',OLD_SPATIAL/'completed.json',OLD_SPATIAL/'audit_evidence.zip',
        OLD_NEIGHBOURS/'protocol.json',OLD_NEIGHBOURS/'completed.json',OLD_NEIGHBOURS/'audit_evidence.zip',
        spatial.MD/'protocol.json',spatial.OBS/'protocol.json',Path(spatial.__file__),Path(neighbours.__file__),Path(neighbours.geometry.__file__),Path(__file__)]
    OUT.mkdir()
    scope='Fixed initial 455 stages: carry 440 existing audits after immutable archive/geometry/trajectory identity checks; independently evaluate only 15 new stages. No changed numerical/geometry tolerances. Spatial audit uses all eligible production fields; independent neighbours use first/middle/last production frames only. Orientation/Q2 remain a same-library replay, not an independent orientation algorithm. No equilibrium, size convergence or transition-temperature claim.'
    protocol=dict(at_utc=now(),selected_stages=455,carried_stages=440,new_stages=15,new_cases=selected,
        dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in dependencies},scope=scope)
    dump(OUT/'protocol.json',protocol)
    common={str(OUT.relative_to(ROOT)/Path('protocol.json')):sha(OUT/'protocol.json')}
    for module,label,old in [(spatial,'spatial',OLD_SPATIAL),(neighbours,'neighbours',OLD_NEIGHBOURS)]:
        folder=OUT/label;folder.mkdir();(folder/'cases').mkdir()
        original=read(old/'protocol.json');cases=selected
        if label=='neighbours':
            cases=[]
            for case in selected:
                with np.load(spatial.OBS/case['relative_folder']/'geometry_arrays.npz',allow_pickle=False) as z:times=z['time_ps'].copy()
                production=np.flatnonzero(times>case['stage']['equilibration_ps'])
                indices=production[np.linspace(0,len(production)-1,3).round().astype(int)]
                assert len(set(indices))==3
                cases.append(dict(case,frame_indices=indices.tolist(),frame_times_ps=times[indices].tolist()))
        p=dict(original,cases=cases,at_utc=now(),dependencies_sha256=dict(original['dependencies_sha256'],**common),scope=scope)
        if label=='neighbours':p.update(stages=15,frames=45)
        dump(folder/'protocol.json',p)
    print(json.dumps(dict(registered=True,new_stages=15,old_stages=440,protocol_sha256=sha(OUT/'protocol.json'))))


def verify():
    p=read(OUT/'protocol.json')
    for name,h in p['dependencies_sha256'].items():assert sha(ROOT/name)==h
    return p


def launch():
    verify();assert not (OUT/'launch.json').exists()
    cmd=[sys.executable,str(Path(__file__).resolve()),'--run']
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    with (OUT/'worker.log').open('xb') as f:
        child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=child.pid,command=cmd,at_utc=now());dump(OUT/'launch.json',receipt);print(json.dumps(receipt))


def run():
    p=verify()
    # Only the progress denominator is adapted; the frozen math/check routines run unchanged.
    native_dump=spatial.dump
    def metadata_dump(path,value):
        if value.get('phase')=='spatial_audit':value=dict(value,total=15)
        native_dump(path,value)
    spatial.dump=metadata_dump
    for module,label in [(spatial,'spatial'),(neighbours,'neighbours')]:
        dump(OUT/'status.json',dict(at_utc=now(),phase=label,pid=os.getpid()))
        module.OUT=OUT/label
        dump(module.OUT/'launch.json',read(OUT/'launch.json'))
        module.run()
    spatial_rows=prior_rows(OLD_SPATIAL,'3e294d3365e6fb49ef04abd9dc3f318626c8dd033b39372bf1b1b09bd9e4501d')
    neighbour_rows=prior_rows(OLD_NEIGHBOURS,'4b8187e5321592b1746d5ec03ebae70346cf95baf4145359a6244f320481cb90')
    for label,rows in [('spatial',spatial_rows),('neighbours',neighbour_rows)]:
        for file in (OUT/label/'cases').glob('*/audit.json'):
            row=read(file);key=row['case']['relative_folder'];assert key not in rows;rows[key]=row
    target=read(TARGET/'protocol.json')['cases'];assert len(spatial_rows)==len(neighbour_rows)==455
    temporal={r['relative_folder']:r for r in read(TEMPORAL/'summary.json')['cases']}
    assert set(spatial_rows)==set(neighbour_rows)==set(temporal)=={c['relative_folder'] for c in target}
    joint=[]
    for case in target:
        key=case['relative_folder'];s=spatial_rows[key];n=neighbour_rows[key];t=temporal[key]
        identity(s,case);identity(n,case)
        assert t['geometry_completion_sha256']==s['case']['geometry_completion_sha256']
        fields={}
        for field,stat_key in [('Q2','mean_Q2_A'),('Q2_staggered_xy','mean_Q2_staggered_xy_A')]:
            st=t['statistics'][stat_key];value=s['spatial'][field]['recomputed'];lengths=value.get('finite_q_lengths',[])
            own=bool(st.get('adequate_effective_samples',False))
            if own:assert st['effective_samples']>=20 and st['complete_blocks']>=4
            finite=[x['xi_OZ_A']/x['periodic_height_A'] for x in lengths if x['xi_OZ_A'] is not None]
            fields[field]=dict(own_time_condition=own,finite_length_axes=len(finite),
                max_xi_over_periodic_height=max(finite) if finite else None,
                any_quarter_box_warning=any(x['reaches_quarter_box'] is True for x in lengths))
        joint.append(dict(case=key,system=case['system'],tier=t['tier'],temperature_K=case['stage']['temperature_K'],
            preliminary_passed=t['preliminary_passed'],temporal_RM_screen=t['both_passed'],fields=fields))
    by_system={}
    for system in ['SrMnO3','LaMnO3','CsPbI3_black']:
        rows=[r for r in joint if r['system']==system];rm=[r for r in rows if r['temporal_RM_screen']]
        fields={}
        for field in ['Q2','Q2_staggered_xy']:
            own=[r for r in rm if r['fields'][field]['own_time_condition']]
            fields[field]=dict(with_own_time_condition=len(own),
                with_any_quarter_box_warning=sum(r['fields'][field]['any_quarter_box_warning'] for r in own),
                with_incomplete_finite_axes=sum(r['fields'][field]['finite_length_axes']<3 for r in own),
                by_temperature=dict(collections.Counter(str(r['temperature_K']) for r in own)))
        by_system[system]=dict(stages=len(rows),preliminary_passed=sum(r['preliminary_passed'] for r in rows),temporal_RM_screen=len(rm),fields=fields)
    verify()
    result=dict(at_utc=now(),stages=455,carried_stages=440,new_stages=15,
        spatial=dict(observables=1820,passed_stages=sum(r['passed'] for r in spatial_rows.values()),failed_cases=[k for k,r in spatial_rows.items() if not r['passed']]),
        neighbours=dict(sampled_frames=sum(len(r['frames']) for r in neighbour_rows.values()),
            passed_frames=sum(f['passed'] for r in neighbour_rows.values() for f in r['frames']),
            failed_cases=[k for k,r in neighbour_rows.items() if not r['passed']]),
        joint_posthoc=dict(by_system=by_system,rows=joint,interpretation='Intersection of existing time/space diagnostics, not a new acceptance gate. Finite-q Lorentzian length and quarter-box flags are conditional diagnostics; no thermodynamic critical-point inference.'),
        protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope'])
    dump(OUT/'completed.json',result)
    files=[Path(__file__),OUT/'protocol.json',OUT/'launch.json',OUT/'completed.json']
    files += [OUT/label/name for label in ['spatial','neighbours'] for name in ['protocol.json','completed.json','archive_receipt.json','audit_evidence.zip']]
    with zipfile.ZipFile(OUT/'incremental_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for file in dict.fromkeys(files):name=str(file.relative_to(ROOT));z.write(file,name);manifest[name]=sha(file)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    dump(OUT/'archive_receipt.json',dict(sha256=sha(OUT/'incremental_evidence.zip'),files=len(manifest),
        prior_archives_required=[str(OLD_SPATIAL/'audit_evidence.zip'),str(OLD_NEIGHBOURS/'audit_evidence.zip')]))
    dump(OUT/'status.json',dict(at_utc=now(),phase='complete',pid=os.getpid(),stages=455))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for name in ['register','launch','run']:g.add_argument('--'+name,action='store_true')
    a=parser.parse_args()
    if a.register:register()
    elif a.launch:launch()
    else:
        try:run()
        except Exception as error:dump(OUT/'failure.json',dict(at_utc=now(),error=repr(error)));raise
