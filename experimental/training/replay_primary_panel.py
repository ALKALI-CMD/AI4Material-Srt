"""Reconstruct the delivered primary panel and replay every fixed test frame."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path, PurePosixPath
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
ENV=ROOT/'.reproduction/clean_20261118'
OUT=ROOT/'results/primary_panel_replay_20261118'
ARCHIVE=ROOT/'results/primary_model_panel_delivery_20261118/primary_models.zip'
EXPECTED='cbc5bcc37904f8c2ebeab7187b25cb77717b54ad433f789552e56db03c513b9c'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False));temp.replace(path)


def register():
    assert not OUT.exists() and sha(ARCHIVE)==EXPECTED
    earlier=read(ROOT/'results/clean_checkpoint_replay_20261118/protocol.json')
    environment=read(ENV/'completed.json');assert environment['protocol_sha256']==sha(ENV/'protocol.json')
    assert sha(ENV/'import_audit.json')==environment['import_audit_sha256']
    with zipfile.ZipFile(ARCHIVE) as z:
        members=z.namelist();assert len(members)==len(set(members))
        hashes=json.loads(z.read('manifest.json'));assert set(members)==set(hashes)|{'manifest.json'}
        assert len(hashes)==309
        for name,h in hashes.items():
            path=PurePosixPath(name)
            assert not path.is_absolute() and '..' not in path.parts and '\\' not in name and ':' not in name
            assert hashlib.sha256(z.read(name)).hexdigest()==h
        OUT.mkdir();root=OUT/'data_root';root.mkdir()
        for name in members:
            target=root.joinpath(*PurePosixPath(name).parts);target.resolve().relative_to(root.resolve())
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as source,target.open('xb') as dest:shutil.copyfileobj(source,dest)
        for name,h in hashes.items():assert sha(root/name)==h
    test=read(root/'results/bounded_test_20261116/protocol.json')
    assert len(test['runs'])==20 and len([r for r in test['runs'] if 'chgnet' in r['variant']])==4
    for name,h in test['training_registration']['source_sha256'].items():assert sha(root/name)==h
    p=dict(at_utc=now(),runs=test['runs'],scales=test['scales'],archive_sha256=EXPECTED,
           extracted_sha256=hashes,source_sha256=sha(Path(__file__)),
           clean_environment_protocol_sha256=sha(ENV/'protocol.json'),
           clean_environment_completion_sha256=sha(ENV/'completed.json'),
           comparison_tolerances=earlier['comparison_tolerances'],
           score_absolute_tolerances=earlier['score_absolute_tolerances'],
           conditions=dict(default=dict(models=20,repeats=1,predictions=600),deterministic_chgnet=dict(models=4,repeats=2,predictions=240)),
           resources=dict(cuda_visible_devices='0',torch_cpu_threads=2,min_free_gpu_MiB=24000),
           policy='Default outputs compared with all historical primary-panel test predictions using unchanged earlier tolerances. '
                  'Deterministic CHGNet repeated twice; require exact component and score equality between those repeats, '
                  'while also reporting unchanged-tolerance differences from historical default outputs. No retroactive pass.',
           scope='Offline asset reconstruction from the delivered twenty-model archive, then same-server saved-weight inference '
                 'in the previously isolated 84-package environment. 600 default and 240 deterministic CHGNet predictions. '
                 'No new training, independent hardware, external dataset coverage or independent physical validation. '
                 'Only foundation asset lookup is redirected to packaged files; evaluator and installed project sources are hash-checked.')
    dump(OUT/'protocol.json',p);verify(p)
    print(json.dumps(dict(registered=True,predictions=840,protocol_sha256=sha(OUT/'protocol.json'))))


def verify(p):
    assert sha(Path(__file__))==p['source_sha256']
    assert sha(ENV/'protocol.json')==p['clean_environment_protocol_sha256']
    assert sha(ENV/'completed.json')==p['clean_environment_completion_sha256']
    for name,h in p['extracted_sha256'].items():assert sha(OUT/'data_root'/name)==h


def condition(mode):
    import gc,random,site,importlib.metadata
    import numpy as np
    import torch,atomlens.models
    import mace.calculators.foundations_models as foundation
    from chgnet.model.model import CHGNet
    from chgnet.model.dynamics import CHGNetCalculator
    p=read(OUT/'protocol.json');verify(p);root=OUT/'data_root'
    assert Path(sys.prefix)==ENV/'venv' and site.ENABLE_USER_SITE is False
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    assert Path(atomlens.models.__file__).resolve().is_relative_to(ENV/'venv')
    environment=read(ENV/'protocol.json')
    for name,h in environment['project_source_sha256'].items():
        if name.startswith('src/'):
            installed=ENV/'venv/lib/python3.12/site-packages'/name[4:]
            assert sha(installed)==h
            assert sha(installed)==p['extracted_sha256'][name]
    versions={name:importlib.metadata.version(name) for name in environment['installed_versions']}
    assert versions==environment['installed_versions']
    sys.path.insert(0,str(root/'experimental/.imports'))
    import evaluate_bounded_test as evaluator
    assert sha(Path(evaluator.__file__))==read(root/'results/bounded_test_20261116/protocol.json')['script_sha256']
    def local_mace(model=None):
        if model!='small':raise ValueError('Only packaged small MACE is registered')
        return str(root/'assets/mace_mp_small.model')
    def local_chgnet(device='cuda',**kwargs):
        model=CHGNet.from_file(str(root/'assets/chgnet_0.3.0_e29f68s314m37.pth.tar'))
        return CHGNetCalculator(model=model,use_device=device,**kwargs)
    foundation.download_mace_mp_checkpoint=local_mace
    atomlens.models.chgnet_calculator=local_chgnet
    deterministic=mode=='deterministic_chgnet'
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==(':4096:8' if deterministic else None)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(deterministic)
    folder=OUT/mode;folder.mkdir(exist_ok=False)
    dump(folder/'runtime.json',dict(at_utc=now(),prefix=sys.prefix,package_versions=versions,
         torch_threads=torch.get_num_threads(),cuda_build=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
         deterministic=torch.are_deterministic_algorithms_enabled(),cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
         matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
         atomlens_file=str(Path(atomlens.models.__file__).resolve()),evaluator_file=str(Path(evaluator.__file__).resolve())))
    rows=[json.loads(x) for x in (root/'data/mptrj/prepared/test.jsonl').read_text().splitlines() if x.strip()]
    assert len(rows)==30
    selected=[r for r in p['runs'] if not deterministic or 'chgnet' in r['variant']]
    outcomes=[]
    for repeat in range(p['conditions'][mode]['repeats']):
        for run in selected:
            key=run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
            name=key+f'__repeat{repeat}'
            while True:
                memory=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
                if int(memory.strip())>=p['resources']['min_free_gpu_MiB']:break
                dump(folder/'status.json',dict(at_utc=now(),phase='waiting_for_GPU_headroom',pid=os.getpid(),model=name));time.sleep(30)
            if deterministic:random.seed(1729);np.random.seed(1729);torch.manual_seed(1729)
            old=[json.loads(x) for x in (root/'results/bounded_test_20261116'/(key+'.predictions.jsonl')).read_text().splitlines() if x.strip()]
            exact_reference=None
            if deterministic and repeat==1:
                exact_reference=[json.loads(x) for x in (folder/(key+'__repeat0.jsonl')).read_text().splitlines()]
            calc,model=evaluator.restore(run,root,rows[0]['formula'])
            family='chgnet' if 'chgnet' in run['variant'] else 'mace';tol=p['comparison_tolerances'][family]
            predictions=[];checks=[]
            for index,(row,reference) in enumerate(zip(rows,old,strict=True)):
                dump(folder/'status.json',dict(at_utc=now(),phase='predicting',pid=os.getpid(),model=name,frame=index,total=30))
                result=evaluator.predict(run,calc,model,row,p['scales']);predictions.append(result)
                for field in ['frame_id','formula','material_id','n_atoms','labeled_magnetic_atom_indices']:assert result[field]==reference[field]
                deltas={};passed=True;exact=True if exact_reference is not None else None
                for task,a in result['predicted'].items():
                    b=reference['predicted'][task];assert (a is None)==(b is None)
                    if a is None:continue
                    x,y=np.asarray(a),np.asarray(b);assert x.shape==y.shape and np.isfinite(x).all()
                    np.testing.assert_array_equal(result['target'][task],reference['target'][task])
                    deltas[task]=float(np.max(abs(x-y)))
                    passed=passed and bool(np.allclose(x,y,atol=tol['atol'],rtol=tol['rtol']))
                    if exact_reference is not None:exact=exact and bool(np.array_equal(x,np.asarray(exact_reference[index]['predicted'][task])))
                score=abs(result['normalized_efs_score']-reference['normalized_efs_score'])
                passed=passed and score<=p['score_absolute_tolerances'][family]
                if exact_reference is not None:exact=exact and result['normalized_efs_score']==exact_reference[index]['normalized_efs_score']
                checks.append(dict(frame_id=row['frame_id'],maximum_absolute_differences=deltas,score_difference=score,
                                   historical_default_parity_passed=passed,deterministic_repeat_exact=exact))
            file=folder/(name+'.jsonl')
            with file.open('x') as stream:
                for result in predictions:stream.write(json.dumps(result,allow_nan=False)+'\n')
            result=dict(run=run,repeat=repeat,frames=30,predictions_sha256=sha(file),checks=checks,
                        historical_default_parity_passed=all(c['historical_default_parity_passed'] for c in checks),
                        deterministic_repeat_exact=all(c['deterministic_repeat_exact'] for c in checks) if exact_reference is not None else None)
            dump(folder/(name+'.json'),result);outcomes.append(name)
            del calc,model;gc.collect();torch.cuda.empty_cache()
    verify(p)
    dump(folder/'completed.json',dict(at_utc=now(),predictions=len(outcomes)*30,
         receipts_sha256={name:sha(folder/(name+'.json')) for name in outcomes},runtime_sha256=sha(folder/'runtime.json')))
    dump(folder/'status.json',dict(at_utc=now(),phase='complete',pid=os.getpid()))


def run():
    p=read(OUT/'protocol.json');verify(p);conditions=[]
    for mode in ['default','deterministic_chgnet']:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
                 TORCH_HOME=str(ENV/'cache/torch'),XDG_CACHE_HOME=str(ENV/'cache'))
        env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None);env.pop('CUBLAS_WORKSPACE_CONFIG',None)
        if mode=='deterministic_chgnet':env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        cmd=[str(ENV/'venv/bin/python'),'-I',str(Path(__file__).resolve()),'--condition',mode]
        with (OUT/(mode+'.log')).open('xb') as log:
            child=subprocess.Popen(cmd,cwd=OUT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            dump(OUT/(mode+'_launch.json'),dict(at_utc=now(),pid=child.pid,command=cmd))
            code=child.wait()
        conditions.append(dict(mode=mode,exit_code=code))
        if code:raise RuntimeError('Replay condition failed: '+mode)
    verify(p)
    dump(OUT/'completed.json',dict(at_utc=now(),predictions=840,conditions=conditions,
         protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope'],note='Prediction execution finished; comparison summaries require an independent audit.'))


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as stream:
        child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(at_utc=now(),pid=child.pid,command=command);dump(OUT/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--register',action='store_true');g.add_argument('--launch',action='store_true');g.add_argument('--run',action='store_true');g.add_argument('--condition',choices=['default','deterministic_chgnet'])
    args=parser.parse_args()
    try:
        if args.register:register()
        elif args.launch:launch()
        elif args.condition:condition(args.condition)
        else:run()
    except Exception as exc:
        if OUT.exists():dump(OUT/('failure_'+(args.condition or 'control')+'.json'),dict(at_utc=now(),error=repr(exc)))
        raise
