"""First scheduled Sr velocity pair: full-cycle thermodynamic sensitivity.

Keep the two velocity seeds separate. This descriptive comparison does not
establish equilibrium, infer a transition, or replace geometric diagnostics.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
import zipfile
import numpy as np
import audit_npt_geometry403_20261118 as stats
import audit_npt_dtype_aware as numeric
import analyze_npt_heating_cooling as original

ROOT, MD = stats.ROOT, stats.MD
OUT = ROOT / 'results/npt_first_velocity_pair_20261118'
KEYS = ['pilot__SrMnO3__frozen_mace__v37', 'velocity_replicates__SrMnO3__frozen_mace__v73']
FIELDS = ['temperature_K_dof3N', 'volume_A3_per_atom', 'pressure_with_kinetic_GPa', 'potential_eV_per_atom']
read, dump, sha, now = stats.read, stats.dump, stats.sha, stats.now


def live(receipt):
    p = Path('/proc') / str(receipt['pid'])
    try:
        args = p.joinpath('cmdline').read_bytes().decode().strip('\0').split('\0')
        state = p.joinpath('stat').read_text().split(') ', 1)[1].split()
    except FileNotFoundError:
        return False
    return state[0] != 'Z' and args == receipt['command'] and int(state[19]) == receipt['start_ticks']


def stage_name(stage):
    return f"stage_{stage['index']:02d}_{stage['direction']}_{stage['temperature_K']}K"


def verify(p):
    for name, digest in p['dependencies_sha256'].items():
        assert sha(ROOT / name) == digest


def register():
    assert not OUT.exists()
    md = read(MD / 'protocol.json')
    jobs = [next(j for j in md['jobs'] if j['key'] == key) for key in KEYS]
    ignored = {'key', 'tier', 'velocity_seed'}
    assert {k:v for k,v in jobs[0].items() if k not in ignored} == {k:v for k,v in jobs[1].items() if k not in ignored}
    assert [j['velocity_seed'] for j in jobs] == [37, 73]
    assert all(len(j['stages']) == 7 and j['n_atoms'] == 320 for j in jobs)
    dispatcher = read(ROOT / 'results/npt_parallel_dispatch_20261118/status.json')
    handle = dispatcher['actual']['velocity_replicates__SrMnO3']
    receipt = dict(pid=read(MD/'velocity_replicates__SrMnO3_status.json')['pid'],
        command=handle['actual_command'], start_ticks=handle['start_ticks'])
    assert live(receipt)
    deps = [MD/'protocol.json', original.OUT/'protocol.json', Path(__file__),
        ROOT/'experimental/dynamics/audit_npt_geometry403.py', ROOT/'experimental/dynamics/audit_npt_dtype_aware.py',
        ROOT/'experimental/dynamics/npt_stress_arithmetic.py', ROOT/'experimental/dynamics/analyze_npt_thermal_cycle.py',
        ROOT/'experimental/dynamics/npt_thermal_cycle.py', ROOT/'experimental/training/evaluate_bounded_test.py',
        ROOT/'experimental/dynamics/perovskite_geometry.py']
    for job in jobs:
        assert sha(ROOT/job['structure']) == job['structure_sha256']
        deps.append(ROOT/job['structure'])
    for name,digest in read(original.OUT/'protocol.json')['scripts_sha256'].items():
        assert sha(ROOT/'experimental/.original'/name) == digest
    OUT.mkdir(); (OUT/'cases').mkdir()
    p = dict(at_utc=now(), jobs=jobs, expected_stages=14, dependency_worker=receipt,
        dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in deps},
        fields=FIELDS, production_interval_ps=[2,5], frame_interval_ps=.02,
        selection='First scheduled frozen-MACE SrMnO3 320-atom repeat: complete seed37 and seed73 cycles, all seven plateaus. No choice based on outcome. Some seed73 stages existed before this analysis was specified; this is a posthoc diagnostic, not a preregistered inferential test.',
        comparison='Per-stage production means and autocorrelation/block diagnostics, signed seed73 minus seed37 differences, and descriptive heating/cooling differences within each seed. No new statistical pass threshold or p-value.',
        scope='Two velocity seeds, one frozen model, one size, 5 ps per plateau with last 3 ps summarized. Stages within each cycle are dependent. Per-series effective samples do not prove equilibration. New seed73 geometric validity, spatial size convergence and phase classification are not established here. Original trajectories, failures and criteria are unchanged.',
        resources=dict(CPU_workers=1,CPU_threads=1,GPUs=0))
    dump(OUT/'protocol.json',p); print(json.dumps(dict(registered=True, protocol_sha256=sha(OUT/'protocol.json'))))


def run():
    p=read(OUT/'protocol.json'); verify(p)
    while not all((MD/j['key']/'completed.json').exists() for j in p['jobs']):
        if any((MD/j['key']/'failed.json').exists() for j in p['jobs']):
            raise RuntimeError('A selected cycle failed; retain it and stop this analysis')
        if not live(p['dependency_worker']):
            if all((MD/j['key']/'completed.json').exists() for j in p['jobs']): break
            raise RuntimeError('Selected MD handle ended with an incomplete cycle')
        dump(OUT/'status.json',dict(at_utc=now(),phase='waiting_for_complete_cycle',pid=os.getpid(),dependency=p['dependency_worker']))
        time.sleep(20)
    md=read(MD/'protocol.json'); rows=[]; artifacts=[]
    first=[]
    for job in p['jobs']:
        base=MD/job['key']; cycle=read(base/'completed.json')
        assert len(cycle['stages'])==7 and cycle['protocol_sha256']==sha(MD/'protocol.json')
        for item in cycle['stages']: assert sha(ROOT/item['path'])==item['sha256']
        artifacts.append(base/'completed.json')
        with np.load(base/stage_name(job['stages'][0])/'initial_state.npz',allow_pickle=False) as z:
            first.append({k:z[k].copy() for k in z.files})
        artifacts.append(base/stage_name(job['stages'][0])/'initial_state.npz')
        previous=None
        for stage in job['stages']:
            folder=base/stage_name(stage); saved=read(folder/'completed.json'); manifest=read(folder/'manifest.json')
            assert len(manifest['chunks'])==20
            dump(OUT/'status.json',dict(at_utc=now(),phase='audit',pid=os.getpid(),job=job['key'],stage=stage['index']))
            audit=numeric.audit_stage(folder,job,stage,md['settings'],previous); assert audit['passed']
            assert manifest['specification']['stage']==stage and manifest['specification']['settings']==md['settings']
            assert manifest['specification']['identity']==dict(job_key=job['key'],protocol_sha256=sha(MD/'protocol.json'))
            data={k:[] for k in ['time_ps']+FIELDS}
            for path in original.checked_chunks(folder,manifest):
                with np.load(path,allow_pickle=False) as z:
                    for key in data: data[key].extend(z[key].tolist())
            arrays={k:np.asarray(v) for k,v in data.items()}; production=arrays['time_ps']>stage['equilibration_ps']
            assert len(arrays['time_ps'])==251 and production.sum()==150
            np.testing.assert_allclose(np.diff(arrays['time_ps']),.02,rtol=0,atol=1e-10)
            statistics={}
            for key in FIELDS:
                values=arrays[key][production]
                value=stats.direct_statistics(values)
                stats.verify_statistics(value,original.series_statistics(values,.02))
                if key in saved['statistics']:
                    for metric in ['mean','standard_deviation','first_half_mean','second_half_mean']:
                        np.testing.assert_allclose(value[metric],saved['statistics'][key][metric],rtol=1e-12,atol=1e-12)
                statistics[key]=value
            stem=f"v{job['velocity_seed']}_stage{stage['index']}"
            np.savez_compressed(OUT/'cases'/(stem+'.npz'),**arrays)
            row=dict(velocity_seed=job['velocity_seed'],stage=stage,statistics=statistics,numeric_audit=audit,
                source_completion_sha256=sha(folder/'completed.json'),source_manifest_sha256=sha(folder/'manifest.json'),
                compact_series_sha256=sha(OUT/'cases'/(stem+'.npz')))
            dump(OUT/'cases'/(stem+'.json'),row); rows.append(row)
            artifacts += [folder/'completed.json',folder/'manifest.json',OUT/'cases'/(stem+'.json'),OUT/'cases'/(stem+'.npz')]
            previous=folder
    for key in ['numbers','state_q','state_h']: np.testing.assert_array_equal(first[0][key],first[1][key])
    assert not np.array_equal(first[0]['state_p'],first[1]['state_p'])
    differences=[]
    for index in range(7):
        left=next(r for r in rows if r['velocity_seed']==37 and r['stage']['index']==index)
        right=next(r for r in rows if r['velocity_seed']==73 and r['stage']['index']==index)
        delta={k:right['statistics'][k]['mean']-left['statistics'][k]['mean'] for k in FIELDS}
        differences.append(dict(stage=left['stage'],seed73_minus_seed37=delta,
            relative_volume_difference_percent=100*delta['volume_A3_per_atom']/left['statistics']['volume_A3_per_atom']['mean']))
    heating_cooling=[]
    for seed in [37,73]:
        for temp in [300,600,900]:
            pair=[next(r for r in rows if r['velocity_seed']==seed and r['stage']['temperature_K']==temp and r['stage']['direction']==d) for d in ['heating','cooling']]
            heating_cooling.append(dict(velocity_seed=seed,temperature_K=temp,
                cooling_minus_heating={k:pair[1]['statistics'][k]['mean']-pair[0]['statistics'][k]['mean'] for k in FIELDS}))
    verify(p)
    result=dict(at_utc=now(),stages=len(rows),numeric_passed_stages=sum(r['numeric_audit']['passed'] for r in rows),
        verified_series=4*len(rows),raw_chunks_verified=20*len(rows),initial_positions_and_cells_identical=True,initial_momenta_different=True,
        rows=rows,seed_differences=differences,heating_cooling=heating_cooling,
        maximum_absolute_relative_volume_difference_percent=max(abs(r['relative_volume_difference_percent']) for r in differences),
        adequate_time_series_by_seed={str(seed):{k:sum(r['statistics'][k]['adequate_effective_samples'] for r in rows if r['velocity_seed']==seed) for k in FIELDS} for seed in [37,73]},
        protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope'])
    dump(OUT/'completed.json',result)
    artifacts += [OUT/'protocol.json',OUT/'launch.json',OUT/'completed.json']+[ROOT/n for n in p['dependencies_sha256']]
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(artifacts):
            name=str(f.relative_to(ROOT));z.write(f,name);manifest[name]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    dump(OUT/'archive_receipt.json',dict(sha256=sha(OUT/'evidence.zip'),files=len(manifest),
        scope='Compact thermodynamic series, raw trajectory manifests, numerical/statistical audit results and sources. Full raw positions/momenta trajectories remain at hashed project paths.'))
    dump(OUT/'status.json',dict(at_utc=now(),phase='complete',pid=os.getpid()))


def launch():
    verify(read(OUT/'protocol.json')); assert not (OUT/'launch.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    with (OUT/'worker.log').open('xb') as f:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    value=dict(at_utc=now(),pid=child.pid,command=command);dump(OUT/'launch.json',value);print(json.dumps(value))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); g=parser.add_mutually_exclusive_group(required=True)
    for name in ['register','launch','run']:g.add_argument('--'+name,action='store_true')
    args=parser.parse_args()
    if args.register:register()
    elif args.launch:launch()
    else:
        try:run()
        except Exception as error:dump(OUT/'failure.json',dict(at_utc=now(),error=repr(error)));raise
