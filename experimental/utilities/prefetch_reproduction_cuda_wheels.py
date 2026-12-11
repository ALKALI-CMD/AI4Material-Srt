"""Fetch large immutable CUDA wheels from the official PyTorch index.

Publish into the active pip wheel directory only after matching the exact
filename+SHA-256 in PyPI release metadata. Never overwrite an existing wheel.
This changes transport, not the dependency lock or installed package bytes.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime,hashlib,json,os,subprocess,sys,urllib.request
ROOT=Path('/GenSIvePFS/users/yzhding/srt');ENV=ROOT/'.reproduction/clean_20261118';OUT=ENV/'cuda_prefetch'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,data):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(data,indent=2));q.replace(p)

def run():
 p=json.loads((OUT/'protocol.json').read_text());assert sha(Path(__file__))==p['source_sha256'];results=[]
 env=dict(os.environ,PIP_CACHE_DIR=str(ENV/'cache'),TMPDIR=str(ENV/'tmp'),PIP_DISABLE_PIP_VERSION_CHECK='1',PYTHONNOUSERSITE='1')
 env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None)
 for name,version in p['packages'].items():
  directory=OUT/name;directory.mkdir()
  command=[str(ENV/'venv/bin/python'),'-m','pip','download','--no-deps','--dest',str(directory),
           '--index-url','https://download.pytorch.org/whl/cu121','--timeout','30','--retries','1',name+'=='+version]
  write(OUT/'status.json',dict(phase='downloading',package=name,at_utc=now(),pid=os.getpid()))
  with (directory/'download.log').open('xb') as log:
   child=subprocess.Popen(command,cwd=ENV,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
   write(directory/'process.json',dict(pid=child.pid,command=command,worker_pid=os.getpid(),at_utc=now()));code=child.wait()
  result=dict(package=name,version=version,exit_code=code,published=False)
  try:
   if code:raise RuntimeError('Official mirror does not provide a usable download')
   wheels=list(directory.glob('*.whl'))
   if len(wheels)!=1:raise ValueError('Expected one compatible wheel')
   wheel=wheels[0]
   url='https://pypi.org/pypi/'+name+'/'+version+'/json'
   with urllib.request.urlopen(url,timeout=60) as response:metadata=response.read()
   (directory/'pypi_release.json').write_bytes(metadata)
   release=json.loads(metadata);entry=next(x for x in release['urls'] if x['filename']==wheel.name)
   digest=sha(wheel)
   if digest!=entry['digests']['sha256']:raise ValueError('Bytes differ from exact PyPI wheel')
   target=ENV/'wheelhouse'/wheel.name
   try:os.link(wheel,target);result['published']=True
   except FileExistsError:
    if sha(target)!=digest:raise ValueError('An existing wheel has different bytes')
    result['already_present']=True
   result.update(wheel=wheel.name,sha256=digest,bytes=wheel.stat().st_size,
                 pypi_release_sha256=sha(directory/'pypi_release.json'))
  except Exception as exc:result['error']=repr(exc)
  write(directory/'receipt.json',result);results.append(result)
 write(OUT/'completed.json',dict(results=results,at_utc=now(),scope='Transport cache only; installer/import/replay gates remain unchanged. Failed prefetches do not publish wheels.'))
 write(OUT/'status.json',dict(phase='complete',at_utc=now()))

if __name__=='__main__':
 if sys.argv[1:]==['--run']:run()
 else:
  assert not sys.argv[1:];OUT.mkdir(exist_ok=False)
  lock=json.loads((ENV/'protocol.json').read_text())['installed_versions']
  packages={n:v for n,v in lock.items() if n.startswith('nvidia-') and n not in ['nvidia-ml-py3','nvidia-nvjitlink-cu12']}
  packages['triton']=lock['triton']
  write(OUT/'protocol.json',dict(at_utc=now(),packages=packages,source_sha256=sha(Path(__file__)),dependency_protocol_sha256=sha(ENV/'protocol.json')))
  cmd=[sys.executable,str(Path(__file__).resolve()),'--run']
  with (OUT/'worker.log').open('xb') as log:
   worker=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  receipt=dict(pid=worker.pid,command=cmd,at_utc=now());write(OUT/'launch.json',receipt);print(json.dumps(receipt))
