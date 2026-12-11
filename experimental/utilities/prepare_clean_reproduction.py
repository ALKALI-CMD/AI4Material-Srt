"""Build an isolated interpreter from a recorded dependency closure.

No system site-packages, editable imports, or changes to the active GPU venv.
Installation is an environment preparation, not prediction reproducibility.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse,datetime,hashlib,importlib.metadata as md,json,os,shutil,subprocess,sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'.reproduction/clean_20261118'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(p,d):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)

def register():
 from packaging.requirements import Requirement
 from packaging.markers import default_environment
 from packaging.utils import canonicalize_name
 queue=['atomlens','mace-torch','chgnet','pytest','wheel'];seen={};edges=[]
 env=default_environment();env['extra']=''
 while queue:
  name=canonicalize_name(queue.pop())
  if name in seen:continue
  dist=md.distribution(name);seen[name]=dist.version
  for raw in dist.requires or []:
   req=Requirement(raw)
   if req.marker and not req.marker.evaluate(env):continue
   version=md.version(req.name)
   if not req.specifier.contains(version,prereleases=True):raise ValueError('Installed dependency conflict: '+raw)
   edges.append(dict(parent=name,requirement=raw,resolved_version=version));queue.append(req.name)
 if seen['torch']!='2.5.1+cu121':raise ValueError('Unexpected working torch')
 OUT.mkdir(parents=True,exist_ok=False)
 for name in ['wheelhouse','cache','tmp','source','evaluation']:(OUT/name).mkdir()
 source={}
 for p in sorted((ROOT/'src').rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts and p.suffix in ['.py','.json','.yaml','.yml','.toml']:
   rel=p.relative_to(ROOT);target=OUT/'source'/rel;target.parent.mkdir(parents=True,exist_ok=True)
   shutil.copy2(p,target);source[str(rel)]=sha(p)
 for name in ['pyproject.toml','README.md']:
  shutil.copy2(ROOT/name,OUT/'source'/name);source[name]=sha(ROOT/name)
 shutil.copy2(ROOT/'experimental/training/evaluate_bounded_test.py',OUT/'evaluation/evaluate_bounded_test.py')
 # These are immutable selection/data records for a subsequent prediction replay.
 references=[ROOT/'results/auxiliary_selection_evaluation_20261117/selected_runs.json',
             ROOT/'results/auxiliary_selection_evaluation_20261117/completed.json',
             ROOT/'data/mptrj/prepared/test.jsonl']
 for p in references:shutil.copy2(p,OUT/'evaluation'/p.name)
 requirements='\n'.join(n+'=='+v for n,v in sorted(seen.items()) if n not in ['torch','atomlens'])+'\n'
 (OUT/'requirements.non_torch.lock').write_text(requirements)
 (OUT/'requirements.torch.lock').write_text('torch==2.5.1+cu121\n')
 protocol=dict(at_utc=now(),working_python=sys.version,base_python=sys.executable,
  working_venv_cfg=(ROOT/'.venv-gpu/pyvenv.cfg').read_text(),installed_versions=seen,dependency_edges=edges,
  project_source_sha256=source,evaluator_sha256=sha(OUT/'evaluation/evaluate_bounded_test.py'),
  references_sha256={str(p.relative_to(ROOT)):sha(p) for p in references},
  requirements_sha256={n:sha(OUT/n) for n in ['requirements.non_torch.lock','requirements.torch.lock']},
  installer_source_sha256=sha(Path(__file__)),
  isolation='New venv without --system-site-packages, no user site or PYTHONPATH, non-editable project wheel from frozen source. Cache/build scratch under this project.',
  scope='Dependency installation/import audit only. Saved-weight prediction replay and training reproduction are separate unfinished requirements.')
 dump(OUT/'protocol.json',protocol)
 print(json.dumps(dict(registered=True,packages=len(seen),protocol_sha256=sha(OUT/'protocol.json'))))

def verify(p):
 assert sha(Path(__file__))==p['installer_source_sha256']
 for n,h in p['project_source_sha256'].items():assert sha(OUT/'source'/n)==h
 for n,h in p['requirements_sha256'].items():assert sha(OUT/n)==h

def run():
 p=json.loads((OUT/'protocol.json').read_text());verify(p)
 env=dict(os.environ,PIP_CACHE_DIR=str(OUT/'cache'),TMPDIR=str(OUT/'tmp'),
          PYTHONNOUSERSITE='1',PIP_DISABLE_PIP_VERSION_CHECK='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None)
 def step(name,command):
  dump(OUT/'status.json',dict(phase=name,pid=os.getpid(),at_utc=now()))
  with (OUT/(name+'.log')).open('xb') as log:
   child=subprocess.Popen(command,cwd=OUT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
   dump(OUT/(name+'_process.json'),dict(pid=child.pid,worker_pid=os.getpid(),command=command,at_utc=now()))
   code=child.wait()
  if code:raise RuntimeError(name+' exited '+str(code))
 try:
  step('create_venv',[sys.executable,'-m','venv',str(OUT/'venv')])
  py=str(OUT/'venv/bin/python')
  step('torch_download',[py,'-m','pip','download','--no-deps','--dest',str(OUT/'wheelhouse'),
       '--index-url','https://download.pytorch.org/whl/cu121','--timeout','30','--retries','2','-r',str(OUT/'requirements.torch.lock')])
  step('dependency_wheels',[py,'-m','pip','wheel','--no-deps','--wheel-dir',str(OUT/'wheelhouse'),
       '--index-url','https://pypi.org/simple','--timeout','30','--retries','2','-r',str(OUT/'requirements.non_torch.lock')])
  step('install_dependencies',[py,'-m','pip','install','--no-index','--find-links',str(OUT/'wheelhouse'),
       '-r',str(OUT/'requirements.non_torch.lock'),'-r',str(OUT/'requirements.torch.lock')])
  step('project_wheel',[py,'-m','pip','wheel','--no-deps','--no-build-isolation','--wheel-dir',str(OUT/'wheelhouse'),str(OUT/'source')])
  step('install_project',[py,'-m','pip','install','--no-deps','--no-index','--find-links',str(OUT/'wheelhouse'),'atomlens==0.1.0'])
  step('pip_check',[py,'-m','pip','check'])
  verification=r'''import sys,site,json,importlib.metadata as md
from pathlib import Path
out=Path.cwd();p=json.loads((out/'protocol.json').read_text())
assert 'include-system-site-packages = false' in (out/'venv/pyvenv.cfg').read_text()
assert site.ENABLE_USER_SITE is False
for n,v in p['installed_versions'].items():assert md.version(n)==v,(n,md.version(n),v)
import atomlens.models,torch,mace,chgnet
paths={n: str(Path(m.__file__).resolve()) for n,m in [('atomlens',atomlens.models),('torch',torch),('mace',mace),('chgnet',chgnet)]}
assert all(Path(x).is_relative_to(out/'venv') for x in paths.values()),paths
assert all(not ('site-packages' in x and not Path(x).is_relative_to(out/'venv')) for x in sys.path)
assert torch.__version__=='2.5.1+cu121'
r=dict(imports=paths,python=sys.version,sys_path=sys.path,cuda_build=torch.version.cuda,cuda_available=torch.cuda.is_available(),packages=len(p['installed_versions']),prediction_replay_completed=False)
(out/'import_audit.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
'''
  (OUT/'verify_imports.py').write_text(verification)
  step('import_check',[py,'-I',str(OUT/'verify_imports.py')])
  verify(p)
  dump(OUT/'completed.json',dict(at_utc=now(),protocol_sha256=sha(OUT/'protocol.json'),import_audit_sha256=sha(OUT/'import_audit.json'),
   wheel_sha256={f.name:sha(f) for f in sorted((OUT/'wheelhouse').glob('*.whl'))},scope=p['scope']))
  dump(OUT/'status.json',dict(phase='complete',at_utc=now()))
 except Exception as exc:
  dump(OUT/'status.json',dict(phase='needs_diagnosis',at_utc=now(),error=repr(exc)));raise

def launch():
 verify(json.loads((OUT/'protocol.json').read_text()))
 if (OUT/'launch.json').exists():raise FileExistsError('Already launched')
 cmd=[sys.executable,str(Path(__file__).resolve()),'--run']
 with (OUT/'worker.log').open('xb') as log:
  worker=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 rec=dict(pid=worker.pid,command=cmd,at_utc=now());dump(OUT/'launch.json',rec);print(json.dumps(rec))

if __name__=='__main__':
 parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
 g.add_argument('--register',action='store_true');g.add_argument('--launch',action='store_true');g.add_argument('--run',action='store_true')
 args=parser.parse_args()
 if args.register:register()
 elif args.launch:launch()
 else:run()
