"""Run the registered replay once its actual installer has passed import audit."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse,fcntl,json,os,subprocess,sys,time
import replay_clean_checkpoints as replay
ROOT=replay.ROOT;OUT=ROOT/'results/clean_replay_dispatch_20261118'
read=replay.read;sha=replay.sha;dump=replay.dump;now=replay.now

def actual(receipt):
 p=Path('/proc')/str(receipt['pid'])
 if not p.exists():return dict(live=False,reason='PID absent')
 cmd=(p/'cmdline').read_bytes().decode(errors='replace').split('\0');cmd=[s for s in cmd if s]
 state=(p/'stat').read_text().split(') ',1)[1].split()[0]
 if state=='Z' or not cmd:return dict(live=False,reason='terminal process',state=state)
 if cmd!=receipt['command']:raise RuntimeError('PID command identity differs; do not assume death or restart')
 return dict(live=True,state=state,pid=receipt['pid'],command=cmd)

def register():
 assert not (replay.OUT/'launch.json').exists()
 installer=read(replay.ENV/'launch.json')
 state=actual(installer)
 if not state['live'] and not (replay.ENV/'completed.json').exists():raise RuntimeError('Installer exited without completion')
 OUT.mkdir(exist_ok=False)
 p=dict(at_utc=now(),installer=installer,installer_protocol_sha256=sha(replay.ENV/'protocol.json'),
  replay_protocol_sha256=sha(replay.OUT/'protocol.json'),replay_source_sha256=sha(Path(replay.__file__)),source_sha256=sha(Path(__file__)),
  behavior='Poll the verified installer PID every 30 seconds. Launch exactly the frozen 270-prediction test replay only after completed/import audits pass. Never restart a failed or missing installer or replay process.')
 dump(OUT/'protocol.json',p);print(json.dumps(dict(registered=True,protocol_sha256=sha(OUT/'protocol.json'))))

def verify(p):
 assert sha(Path(__file__))==p['source_sha256'] and sha(Path(replay.__file__))==p['replay_source_sha256']
 assert sha(replay.ENV/'protocol.json')==p['installer_protocol_sha256']
 assert sha(replay.OUT/'protocol.json')==p['replay_protocol_sha256']

def run():
 p=read(OUT/'protocol.json');verify(p)
 with (OUT/'worker.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   while not (replay.ENV/'completed.json').exists():
    state=actual(p['installer'])
    if not state['live']:raise RuntimeError('Installer stopped without a passed environment completion')
    dump(OUT/'status.json',dict(phase='waiting_for_installer',actual=state,at_utc=now(),pid=os.getpid()));time.sleep(30)
   verify(p);replay.ready();replay.launch()
   receipt=read(replay.OUT/'launch.json');dump(OUT/'dispatched.json',dict(at_utc=now(),replay=receipt,environment=replay.ready()))
   while not (replay.OUT/'completed.json').exists():
    state=actual(receipt)
    if not state['live']:raise RuntimeError('Replay stopped without completion')
    dump(OUT/'status.json',dict(phase='waiting_for_replay',actual=state,at_utc=now(),pid=os.getpid()));time.sleep(30)
   end=read(replay.OUT/'completed.json');verify(p)
   dump(OUT/'completed.json',dict(at_utc=now(),passed=end['passed'],replay_completion_sha256=sha(replay.OUT/'completed.json')))
   dump(OUT/'status.json',dict(phase='complete',passed=end['passed'],at_utc=now()))
  except Exception as exc:
   dump(OUT/'status.json',dict(phase='needs_diagnosis',error=repr(exc),at_utc=now()));raise

def launch():
 verify(read(OUT/'protocol.json'))
 if (OUT/'launch.json').exists():raise FileExistsError('Already launched')
 cmd=[sys.executable,str(Path(__file__).resolve()),'--run']
 with (OUT/'worker.log').open('xb') as log:
  worker=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 receipt=dict(pid=worker.pid,command=cmd,at_utc=now());dump(OUT/'launch.json',receipt);print(json.dumps(receipt))

if __name__=='__main__':
 parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
 g.add_argument('--register',action='store_true');g.add_argument('--launch',action='store_true');g.add_argument('--run',action='store_true')
 args=parser.parse_args()
 if args.register:register()
 elif args.launch:launch()
 else:run()
