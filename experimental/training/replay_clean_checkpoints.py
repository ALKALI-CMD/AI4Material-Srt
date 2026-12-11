"""Replay every selected checkpoint on the entire fixed 30-frame test split.

Run only with the new isolated interpreter after its installation audit passes.
Dependency relocation changes file lookup only; original model/evaluator source
and numerical acceptance tolerances are frozen before any new predictions.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse,datetime,hashlib,importlib.metadata as md,json,os,shutil,subprocess,sys,time
ROOT=Path('/GenSIvePFS/users/yzhding/srt')
ENV=ROOT/'.reproduction/clean_20261118'
OUT=ROOT/'results/clean_checkpoint_replay_20261118'
OLD=ROOT/'results/auxiliary_selection_evaluation_20261117'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(p,x):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)

def register():
 locked=read(OLD/'selected_runs.json');done=read(OLD/'completed.json');test=read(OLD/'test/protocol.json')
 assert done['selected_runs_sha256']==sha(OLD/'selected_runs.json')
 assert done['stages']['test']['completion_sha256']==sha(OLD/'test/completed.json')
 assert locked['runs']==test['runs'] and len(test['runs'])==9
 assert sha(ENV/'evaluation/test.jsonl')==test['checkpoint_registration']['data_sha256']['test']
 OUT.mkdir(exist_ok=False)
 for n in ['assets','reference','data_root','evaluation','predictions']:(OUT/n).mkdir()
 copied={};source_origin={}
 def copy(source,target):
  target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
  copied[str(target.relative_to(OUT))]=sha(target);source_origin[str(target.relative_to(OUT))]=str(source)
 copy(ENV/'evaluation/test.jsonl',OUT/'reference/test.jsonl')
 copy(ENV/'evaluation/evaluate_bounded_test.py',OUT/'evaluation/evaluate_bounded_test.py')
 copy(OLD/'test/protocol.json',OUT/'reference/test_protocol.json')
 copy(OLD/'test/completed.json',OUT/'reference/test_completed.json')
 copy(OLD/'selected_runs.json',OUT/'reference/selected_runs.json')
 for run in locked['runs']:
  source=ROOT/run['output']/'best.pt';assert sha(source)==run['best_checkpoint_sha256']
  copy(source,OUT/'data_root'/run['output']/'best.pt')
  name=run['variant']+'_seed'+str(run['seed']);receipt=read(OLD/'test'/(name+'.json'))
  filename=name+'.test.predictions.jsonl';source=OLD/'test'/filename
  assert receipt['run']==run and receipt['predictions_sha256'][filename]==sha(source)
  copy(source,OUT/'reference'/filename);copy(OLD/'test'/(name+'.json'),OUT/'reference'/(name+'.json'))
 filename='20231210mace128L0_energy_epoch249model'
 copy(Path.home()/'.cache/mace'/filename,OUT/'assets/mace_mp_small.model')
 # Read the already-installed trusted checkpoint, then relocate it under the
 # project. Subsequent inference never uses or downloads into the old cache.
 module_files={}
 for package,rel in [('mace-torch','mace/calculators/foundations_models.py'),('chgnet','chgnet/model/model.py')]:
  module_files[rel]=sha(Path(md.distribution(package).locate_file(rel)))
 protocol=dict(at_utc=now(),runs=locked['runs'],scales=test['scales'],expected_frames_per_model=30,expected_predictions=270,
  copied_sha256=copied,source_origins=source_origin,source_sha256=sha(Path(__file__)),
  clean_environment_protocol_sha256=sha(ENV/'protocol.json'),reference_completion_sha256=sha(OLD/'completed.json'),
  upstream_module_sha256=module_files,
  comparison_tolerances={'mace':dict(atol=1e-8,rtol=1e-8),'chgnet':dict(atol=1e-5,rtol=1e-5)},
  score_absolute_tolerances={'mace':1e-9,'chgnet':1e-5},
  resources=dict(cuda_visible_devices='0',torch_cpu_threads=2,min_free_gpu_MiB=24000),
  scope='Full fixed test-split prediction reproducibility for nine selected checkpoints in a clean package environment. All E/F/S/M outputs and label masks are compared, not only aggregate scores. This is neither new training nor independent physical validation, and does not cover all external datasets or primary-control checkpoints.')
 dump(OUT/'protocol.json',protocol);print(json.dumps(dict(registered=True,predictions=270,protocol_sha256=sha(OUT/'protocol.json'))))

def verify(protocol):
 assert sha(Path(__file__))==protocol['source_sha256']
 assert sha(ENV/'protocol.json')==protocol['clean_environment_protocol_sha256']
 for n,h in protocol['copied_sha256'].items():assert sha(OUT/n)==h

def ready():
 p=read(ENV/'completed.json');assert p['protocol_sha256']==sha(ENV/'protocol.json')
 assert sha(ENV/'import_audit.json')==p['import_audit_sha256']
 assert read(ENV/'import_audit.json')['cuda_available']
 return dict(protocol_sha256=sha(ENV/'protocol.json'),completion_sha256=sha(ENV/'completed.json'),import_audit_sha256=sha(ENV/'import_audit.json'))

def run():
 import numpy as np
 import torch,atomlens.models,mace.calculators.foundations_models as foundation
 import site,gc
 p=read(OUT/'protocol.json');verify(p);env=ready()
 assert Path(sys.prefix)==ENV/'venv' and site.ENABLE_USER_SITE is False
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
 assert Path(atomlens.models.__file__).resolve().is_relative_to(ENV/'venv')
 assert sha(Path(foundation.__file__))==p['upstream_module_sha256']['mace/calculators/foundations_models.py']
 import chgnet.model.model as chg
 assert sha(Path(chg.__file__))==p['upstream_module_sha256']['chgnet/model/model.py']
 for rel,h in read(ENV/'protocol.json')['project_source_sha256'].items():
  if rel.startswith('src/'):
   installed=ENV/'venv/lib/python3.12/site-packages'/rel[4:]
   assert sha(installed)==h
 sys.path.insert(0,str(OUT/'evaluation'))
 import evaluate_bounded_test as evaluator
 def local_foundation(model=None):
  if model!='small':raise ValueError('Only the captured small foundation is registered')
  return str(OUT/'assets/mace_mp_small.model')
 foundation.download_mace_mp_checkpoint=local_foundation
 torch.set_num_threads(2)
 rows=[json.loads(line) for line in (OUT/'reference/test.jsonl').read_text().splitlines() if line.strip()]
 assert len(rows)==30 and {r['formula'] for r in rows}=={'CsPbI3','SrMnO3','LaMnO3'}
 outcomes=[]
 try:
  for run in p['runs']:
   name=run['variant']+'_seed'+str(run['seed'])
   while True:
    memory=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
    if int(memory.strip().splitlines()[0])>=p['resources']['min_free_gpu_MiB']:break
    dump(OUT/'status.json',dict(phase='waiting_for_GPU_headroom',model=name,pid=os.getpid(),at_utc=now()));time.sleep(30)
   verify(p)
   old=[json.loads(line) for line in (OUT/'reference'/(name+'.test.predictions.jsonl')).read_text().splitlines() if line.strip()]
   assert len(old)==30
   calc,model=evaluator.restore(run,OUT/'data_root',rows[0]['formula']);new=[];checks=[]
   family='chgnet' if 'chgnet' in run['variant'] else 'mace';tol=p['comparison_tolerances'][family]
   for index,(row,expected) in enumerate(zip(rows,old)):
    dump(OUT/'status.json',dict(phase='predicting',model=name,done=index,total=30,pid=os.getpid(),at_utc=now()))
    result=evaluator.predict(run,calc,model,row,p['scales']);new.append(result)
    for key in ['frame_id','formula','material_id','n_atoms','labeled_magnetic_atom_indices']:
     assert result[key]==expected[key],(name,index,key)
    delta={};passed=True
    for task,a in result['predicted'].items():
     b=expected['predicted'][task]
     if (a is None)!=(b is None):raise ValueError('Changed task/label availability')
     if a is None:continue
     x,y=np.asarray(a),np.asarray(b)
     if x.shape!=y.shape or not np.isfinite(x).all():raise ValueError('Invalid prediction')
     delta[task]=float(np.max(abs(x-y)))
     passed=passed and bool(np.allclose(x,y,atol=tol['atol'],rtol=tol['rtol']))
     np.testing.assert_array_equal(result['target'][task],expected['target'][task])
    score_diff=abs(result['normalized_efs_score']-expected['normalized_efs_score'])
    passed=passed and score_diff<=p['score_absolute_tolerances'][family]
    checks.append(dict(index=index,frame_id=row['frame_id'],maximum_absolute_differences=delta,score_difference=score_diff,passed=passed))
   path=OUT/'predictions'/(name+'.jsonl')
   with path.open('x') as stream:
    for row in new:stream.write(json.dumps(row,allow_nan=False)+'\n')
   outcome=dict(model=name,run=run,cases=30,checks=checks,passed=all(c['passed'] for c in checks),
     predictions_sha256=sha(path),aggregate=evaluator.aggregate(new))
   dump(OUT/(name+'.json'),outcome);outcomes.append(outcome)
   del calc,model;gc.collect();torch.cuda.empty_cache()
  verify(p)
  dump(OUT/'completed.json',dict(at_utc=now(),models=9,predictions=270,passed=all(o['passed'] for o in outcomes),
    model_receipts_sha256={o['model']:sha(OUT/(o['model']+'.json')) for o in outcomes},environment=env,
    protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope']))
  dump(OUT/'status.json',dict(phase='complete',passed=all(o['passed'] for o in outcomes),at_utc=now()))
 except Exception as exc:
  dump(OUT/'status.json',dict(phase='needs_diagnosis',error=repr(exc),at_utc=now()));raise

def launch():
 ready();verify(read(OUT/'protocol.json'))
 if (OUT/'launch.json').exists():raise FileExistsError('Already launched')
 cmd=[str(ENV/'venv/bin/python'),'-I',str(Path(__file__).resolve()),'--run']
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='2',
          MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',TORCH_HOME=str(ENV/'cache/torch'),XDG_CACHE_HOME=str(ENV/'cache'))
 env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None)
 with (OUT/'worker.log').open('xb') as log:
  child=subprocess.Popen(cmd,cwd=OUT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 receipt=dict(pid=child.pid,command=cmd,at_utc=now());dump(OUT/'launch.json',receipt);print(json.dumps(receipt))

if __name__=='__main__':
 parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
 g.add_argument('--register',action='store_true');g.add_argument('--launch',action='store_true');g.add_argument('--run',action='store_true')
 args=parser.parse_args()
 if args.register:register()
 elif args.launch:launch()
 else:run()
