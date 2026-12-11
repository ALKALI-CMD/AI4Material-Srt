"""Fixed 403-stage sampling audit; direct autocovariances check FFT estimates.

Audit statistical reductions, masks and fixed-grid field construction. This
does not independently reassign chemical neighbours or infer phase stability.
"""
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
import time
import zipfile

import numpy as np
from scipy.special import stdtrit

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
MD=ROOT/'results/npt_heating_cooling_20261117'
OBS=ROOT/'results/npt_observables_20261117'
FROZEN=ROOT/'results/npt_numeric_audit403_20261118/audit_evidence.zip'
OUT=ROOT/'results/npt_geometry403_audit_20261118'
GEOMETRIC=['mean_JT_amplitude_A','mean_rotation_magnitude_degrees','mean_BXB_angle_degrees','mean_Q2_A','mean_Q2_staggered_xy_A']
THERMO=['temperature_K_dof3N','volume_A3_per_atom']
MODES=[f'{p}_{i}_degrees' for p in ['R','M'] for i in range(3)]
read=lambda p:json.loads(p.read_text())
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def dump(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def direct_statistics(values,dt=.02):
    x=np.asarray(values,dtype=float);n=len(x)
    if n<8 or not np.isfinite(x).all():return dict(available=False)
    mean=float(np.mean(x));y=x-mean;variance=float(y@y/n)
    if variance<1e-24:
        return dict(available=True,mean=mean,constant_series=True,effective_samples=None,
                    block_confidence_interval_95=None,adequate_effective_samples=False)
    rho=np.array([(y[:-lag]@y[lag:])/(n-lag)/variance for lag in range(1,n//2)])
    total=0.;previous=float('inf');last_lag=0
    for lag in range(1,n//2-1,2):
        pair=float(rho[lag-1]+rho[lag])
        if pair<=0:break
        pair=min(previous,pair);total+=pair;previous=pair;last_lag=lag+1
    inefficiency=max(1.,1+2*total);tau=.5*inefficiency*dt
    block_size=max(1,int(np.ceil(max(.5,5*tau)/dt)));blocks=n//block_size;ci=None
    if blocks>=4:
        block_means=np.array([np.mean(x[j*block_size:(j+1)*block_size]) for j in range(blocks)])
        radius=float(stdtrit(blocks-1,.975)*np.std(block_means,ddof=1)/np.sqrt(blocks))
        ci=[float(block_means.mean()-radius),float(block_means.mean()+radius)]
    return dict(available=True,mean=mean,standard_deviation=float(np.std(x,ddof=1)),
        autocorrelation_time_ps=tau,effective_samples=n/inefficiency,autocorrelation_last_lag_ps=last_lag*dt,
        block_duration_ps=block_size*dt,complete_blocks=blocks,block_confidence_interval_95=ci,
        first_half_mean=float(x[:n//2].mean()),second_half_mean=float(x[n//2:].mean()),
        adequate_effective_samples=bool(n/inefficiency>=20 and ci is not None))


def verify_statistics(actual,expected):
    assert actual['available']==expected['available']
    if not actual['available']:return
    for key,value in actual.items():
        if value is None or isinstance(value,bool):assert expected[key] is value,(key,value,expected[key])
        else:np.testing.assert_allclose(value,expected[key],rtol=1e-9,atol=1e-10,err_msg=key)


def process_state(receipt):
    proc=Path('/proc')/str(receipt['pid'])
    try:
        command=[v.decode() for v in (proc/'cmdline').read_bytes().split(b'\0') if v]
        state=(proc/'stat').read_text().split(') ',1)[1].split()[0]
    except FileNotFoundError:return dict(live=False,reason='missing_handle')
    return dict(live=state!='Z' and command==receipt['command'],state=state,command=command)


def load_population():
    with zipfile.ZipFile(FROZEN) as z:
        manifest=json.loads(z.read('manifest.json'))
        result=[]
        for name in ['results/npt_heating_cooling_20261117/protocol.json',
                     'results/npt_heating_cooling_20261117/independent_trajectory_dtype_audit.json']:
            data=z.read(name);assert hashlib.sha256(data).hexdigest()==manifest[name];result.append(json.loads(data))
    return result


def register():
    md,audit=load_population();assert audit['stages_audited']==audit['passed']==403 and not audit['failures']
    assert audit['protocol_sha256']==sha(MD/'protocol.json')
    jobs={j['key']:j for j in md['jobs']};cases=[]
    for row in audit['results']:
        job=jobs[row['job']];stage=next(s for s in job['stages'] if s['index']==row['stage'])
        assert job['geometry_reference']['R_compatible'] and all(job['geometry_reference']['M_compatible'])
        name=f"stage_{stage['index']:02d}_{stage['direction']}_{stage['temperature_K']}K"
        source=MD/job['key']/name
        assert sha(source/'completed.json')==row['source_completion_sha256']
        cases.append(dict(job=job['key'],system=job['system'],stage=stage,relative_folder=str(source.relative_to(MD)),
                          source_completion_sha256=sha(source/'completed.json')))
    assert len({c['relative_folder'] for c in cases})==403
    launch=read(ROOT/'results/npt_analysis_refresh_20261118T015400Z/launch.json')
    analyzer=next(v for v in launch['launches'] if v['command'][-1].endswith('/analyze_npt_heating_cooling.py'))
    obs_protocol=read(OBS/'protocol.json')
    for name,digest in obs_protocol['scripts_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==digest
    OUT.mkdir(exist_ok=False);(OUT/'cases').mkdir()
    p=dict(at_utc=now(),cases=cases,frozen_numeric_archive_sha256=sha(FROZEN),
        numeric_audit_sha256=hashlib.sha256(json.dumps(audit,sort_keys=True).encode()).hexdigest(),
        MD_protocol_sha256=sha(MD/'protocol.json'),geometry_protocol_sha256=sha(OBS/'protocol.json'),
        source_sha256=sha(Path(__file__)),analyzer_launch=analyzer,
        resources=dict(CPU_threads=1,GPU_required=False),
        numerical_checks='Recompute all 13 series with direct dot-product autocovariances instead of FFT. Reconstruct fixed-grid R/M/Q2 fields, validity masks, frame counts and all original preliminary checks. Read and verify raw chunk hashes for thermodynamic series.',
        comparison_tolerances=dict(statistical_reduction_rtol=1e-9,statistical_reduction_atol=1e-10),
        additional_diagnostic='Count the existing adequate_effective_samples condition separately for each of the six R/M components and for all six together. This does not change any original pass/fail classification.',
        scope='Only the already frozen 403-stage numeric population. Statistical reduction and field-construction audit; chemical neighbour assignment and spatial-correlation calculations are not independently repeated. No equilibrium, phase, Tc or size/time/seed convergence claim. Full raw trajectories and geometry arrays remain at their hashed remote paths.')
    dump(OUT/'protocol.json',p);print(json.dumps(dict(registered=True,cases=403,protocol_sha256=sha(OUT/'protocol.json'))))


def verify(p):
    assert sha(Path(__file__))==p['source_sha256']
    assert sha(FROZEN)==p['frozen_numeric_archive_sha256']
    assert sha(MD/'protocol.json')==p['MD_protocol_sha256']
    assert sha(OBS/'protocol.json')==p['geometry_protocol_sha256']
    for name,digest in read(OBS/'protocol.json')['scripts_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==digest


def audit_stage(case,job,index):
    source=MD/case['relative_folder'];folder=OBS/case['relative_folder'];stage=case['stage']
    expected=read(folder/'completed.json');manifest=read(source/'manifest.json')
    assert sha(source/'completed.json')==case['source_completion_sha256']==expected['source_completion_sha256']
    assert sha(source/'manifest.json')==expected['source_manifest_sha256']==read(source/'completed.json')['manifest_sha256']
    assert expected['stage']==stage and expected['job_key']==case['job']
    for name,digest in expected['artifact_sha256'].items():assert sha(folder/name)==digest
    rows=[json.loads(line) for line in (folder/'geometry.jsonl').read_text().splitlines()]
    with np.load(folder/'geometry_arrays.npz',allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    times=arrays['time_ps'];valid=arrays['fully_valid'];local=arrays['local_valid'];fields=arrays['site_fields']
    grid=np.asarray(job['geometry_reference']['b_site_indices']);rotation=arrays['site_rotation_degrees']
    q2=arrays['site_Q2_A'];q3=arrays['site_Q3_A'];n=len(times);production=times>stage['equilibration_ps']
    assert n==len(rows)==expected['frames'] and n==round(stage['duration_ps']/.02)+1
    np.testing.assert_allclose(np.diff(times),.02,atol=1e-10,rtol=0)
    np.testing.assert_array_equal(times,np.array([row['time_ps'] for row in rows]))
    np.testing.assert_array_equal(valid,np.array([row['fully_valid'] for row in rows]))
    np.testing.assert_array_equal(production,np.array([row['production'] for row in rows]))
    assert int(production.sum())==expected['production_frames']
    assert int(np.sum(production&valid))==expected['fully_valid_production_frames']
    assert local.shape==(n,len(grid)) and fields.shape==(n,len(grid),8)
    reconstructed=np.empty_like(fields)
    reconstructed[:,:,:3]=rotation*((-1.)**grid.sum(axis=1))[None,:,None]
    reconstructed[:,:,3:6]=rotation*((-1.)**(grid.sum(axis=1)[:,None]-grid))[None,:,:]
    reconstructed[:,:,6]=q2
    reconstructed[:,:,7]=q2*((-1.)**grid[:,:2].sum(axis=1))[None,:]
    np.testing.assert_allclose(fields,reconstructed,rtol=0,atol=1e-11,equal_nan=True)
    for i,row in enumerate(rows):
        assert row['fully_valid']==bool(row.get('corner_sharing_topology',False) and local[i].all())
        np.testing.assert_allclose(row['local_valid_fraction'],local[i].mean(),rtol=0,atol=1e-12)
        if 'error' not in row:
            for key,value in [('mean_JT_amplitude_A',np.hypot(q2[i],q3[i]).mean()),
                              ('mean_rotation_magnitude_degrees',np.linalg.norm(rotation[i],axis=1).mean()),
                              ('mean_Q2_A',q2[i].mean()),('mean_Q2_staggered_xy_A',fields[i,:,7].mean())]:
                np.testing.assert_allclose(value,row[key],rtol=0,atol=1e-11)
            if valid[i] and job['geometry_reference']['R_compatible']:
                np.testing.assert_allclose(fields[i,:,:3].mean(axis=0),row['R_vector_degrees'],rtol=0,atol=1e-11)
            else:assert row['R_vector_degrees'] is None
            for axis in range(3):
                if valid[i] and job['geometry_reference']['M_compatible'][axis]:
                    np.testing.assert_allclose(fields[i,:,3+axis].mean(),row['M_components_degrees'][axis],rtol=0,atol=1e-11)
                else:assert row['M_components_degrees'][axis] is None
    values={key:np.array([row.get(key) if row.get(key) is not None else np.nan for row in rows],dtype=float) for key in GEOMETRIC}
    thermo={key:[] for key in ['time_ps']+THERMO}
    for chunk in manifest['chunks']:
        path=source/chunk['file'];assert sha(path)==chunk['sha256']
        with np.load(path,allow_pickle=False) as z:
            for key in thermo:thermo[key].extend(z[key].tolist())
    np.testing.assert_array_equal(thermo.pop('time_ps'),times)
    values.update({k:np.array(v) for k,v in thermo.items()})
    for prefix,offset in [('R',0),('M',3)]:
        vector=fields[:,:,offset:offset+3].mean(axis=1);vector[~valid]=np.nan
        for axis in range(3):values[f'{prefix}_{axis}_degrees']=vector[:,axis]
    statistics={key:direct_statistics(value[production]) for key,value in values.items()}
    assert set(statistics)==set(expected['series'])
    for key,value in statistics.items():verify_statistics(value,expected['series'][key])
    checks={}
    selected=THERMO+GEOMETRIC[:2]
    for key in selected:
        stat=statistics[key];checks[key+'_effective_samples']=stat.get('adequate_effective_samples',False)
        if stat['available'] and not stat.get('constant_series',False):
            threshold={'temperature_K_dof3N':.05*stage['temperature_K'],'volume_A3_per_atom':.005*abs(stat['mean']),
                       'mean_JT_amplitude_A':.02,'mean_rotation_magnitude_degrees':1.}[key]
            checks[key+'_half_window_agreement']=bool(abs(stat['first_half_mean']-stat['second_half_mean'])<=threshold)
        else:checks[key+'_half_window_agreement']=False
    checks['mean_temperature_within_5_percent']=bool(abs(statistics['temperature_K_dof3N']['mean']/stage['temperature_K']-1)<=.05)
    checks['all_production_geometry_valid']=bool(valid[production].all())
    assert checks==expected['checks']
    preliminary=all(checks.values());assert preliminary==expected['preliminary_sampling_checks_passed']
    extra={key:statistics[key].get('adequate_effective_samples',False) for key in MODES}
    output=OUT/'cases'/f'{index:03d}';output.mkdir(exist_ok=False)
    np.savez_compressed(output/'series.npz',time_ps=times,production=production,fully_valid=valid,**values)
    receipt=dict(case=case,statistics=statistics,checks=checks,preliminary_passed=preliminary,
        mode_effective_sample_checks=extra,all_six_mode_checks=all(extra.values()),
        production_frames=int(production.sum()),fully_valid_production_frames=int(np.sum(production&valid)),
        topology_invalid_production_frames=sum(not row.get('corner_sharing_topology',False) for row in rows if row['production']),
        local_invalid_production_frames=int(np.sum(production&~local.all(axis=1))),
        parse_error_production_frames=sum('error' in row for row in rows if row['production']),
        source_geometry_completion_sha256=sha(folder/'completed.json'),source_geometry_artifact_sha256=expected['artifact_sha256'],
        source_manifest_sha256=sha(source/'manifest.json'),series_sha256=sha(output/'series.npz'),
        series_independently_recomputed=13,raw_chunks_verified=len(manifest['chunks']))
    dump(output/'audit.json',receipt)
    return receipt


def run():
    p=read(OUT/'protocol.json');verify(p)
    def status(phase,**extra):dump(OUT/'status.json',dict(phase=phase,pid=os.getpid(),at_utc=now(),**extra))
    try:
        while True:
            missing=[c['relative_folder'] for c in p['cases'] if not (OBS/c['relative_folder']/'completed.json').exists()]
            if not missing:break
            actual=process_state(p['analyzer_launch'])
            if not actual['live']:raise RuntimeError('Analyzer terminated with missing fixed-population cases: '+str(missing))
            status('waiting_for_geometry',missing_cases=missing,actual=actual);time.sleep(30)
        md,_=load_population();jobs={j['key']:j for j in md['jobs']};receipts=[]
        for i,case in enumerate(p['cases']):
            status('audit',done=i,total=403,case=case['relative_folder'])
            receipts.append(audit_stage(case,jobs[case['job']],i))
        verify(p);by_system={}
        for system in ['SrMnO3','LaMnO3','CsPbI3_black']:
            rows=[x for x in receipts if x['case']['system']==system]
            by_system[system]=dict(stages=len(rows),preliminary_passed=sum(x['preliminary_passed'] for x in rows),
                all_six_mode_checks=sum(x['all_six_mode_checks'] for x in rows),
                preliminary_and_all_modes=sum(x['preliminary_passed'] and x['all_six_mode_checks'] for x in rows),
                production_frames=sum(x['production_frames'] for x in rows),
                fully_valid_production_frames=sum(x['fully_valid_production_frames'] for x in rows),
                mode_checks_passed={k:sum(x['mode_effective_sample_checks'][k] for x in rows) for k in MODES},
                original_failed_check_counts=dict(collections.Counter(k for x in rows for k,v in x['checks'].items() if not v)))
        result=dict(at_utc=now(),stages_audited=len(receipts),series_recomputed=13*len(receipts),
            raw_chunks_verified=sum(x['raw_chunks_verified'] for x in receipts),by_system=by_system,
            protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope'])
        dump(OUT/'completed.json',result);status('complete',stages=403)
        with zipfile.ZipFile(OUT/'audit_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
            files=[OUT/'protocol.json',OUT/'completed.json',OUT/'launch.json',Path(__file__)]
            files+=list((OUT/'cases').glob('*/*'))
            manifest={}
            for f in files:
                name=str(f.relative_to(ROOT));z.write(f,name);manifest[name]=sha(f)
            z.writestr('manifest.json',json.dumps(manifest,indent=2))
        dump(OUT/'archive_receipt.json',dict(sha256=sha(OUT/'audit_evidence.zip'),bytes=(OUT/'audit_evidence.zip').stat().st_size,files=len(manifest)))
    except Exception as exc:status('needs_diagnosis',error=repr(exc));raise


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (OUT/'worker.log').open('xb') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=child.pid,command=command,at_utc=now());dump(OUT/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    for name in ['register','launch','run']:group.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.register:register()
    elif args.launch:launch()
    else:run()
