"""Four immutable Sr SCFs: two initializers at two stricter SCF thresholds.

This diagnoses a failed control and does not authorize production or replace
the original parity limits. All cases run from scratch with one CPU thread.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse,datetime,hashlib,json,os,re,subprocess,sys
import numpy as np
import validate_qe_phonon_io_v4 as io
ROOT=io.ROOT
OUT=ROOT/'results/qe_initializer_precision_20261118'
AUDIT=ROOT/'results/qe_atomic_initializer_failure_audit_20261118/audit.json'
PARENT=ROOT/'results/qe_io_atomic_start_20261118'
read=io.workflow.read;dump=io.workflow.dump;sha=io.workflow.sha;now=io.workflow.now

def change_input(text,initializer,threshold):
 if initializer not in ['atomic','atomic+random'] or threshold not in ['1e-12','1e-14']:
  raise ValueError('Unregistered initializer or threshold')
 marker='&ELECTRONS\n';addition="   startingwfc      = '"+initializer+"'\n"
 if text.count('conv_thr         = 1e-10')!=1 or 'startingwfc' in text or text.count(marker)!=1:
  raise ValueError('Unexpected starting input')
 changed=text.replace(marker,marker+addition).replace('conv_thr         = 1e-10','conv_thr         = '+threshold)
 assert changed.replace(addition,'').replace('conv_thr         = '+threshold,'conv_thr         = 1e-10')==text
 return changed

def compare(a,b):
 diffs={}
 for key in ['energy_total_eV','forces_eV_per_A','stress_tension_positive_GPa']:
  x,y=np.asarray(a['prediction'][key]),np.asarray(b['prediction'][key])
  if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Invalid prediction')
  diffs[key]=float(np.max(abs(x-y)))
 if not a['magnetic_audit']['passed'] or not b['magnetic_audit']['passed']:raise ValueError('Magnetic identity failed')
 for key in ['hubbard_3d_moment_muB','total_magnetization_muB']:
  x,y=np.asarray(a['magnetic_audit'][key]),np.asarray(b['magnetic_audit'][key])
  if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Invalid magnetic value')
  diffs[key]=float(np.max(abs(x-y)))
 return dict(differences=diffs,within_original_absolute_1e7_limits=all(v<=1e-7 for v in diffs.values()))

def verify(p):
 assert sha(AUDIT)==p['failure_audit_sha256']
 assert sha(PARENT/'protocol.json')==p['atomic_protocol_sha256']
 assert sha(io.OUT/'protocol.json')==p['v4_protocol_sha256']
 for n,v in p['source_sha256'].items():assert sha(Path(__file__).with_name(n))==v
 for c in p['cases']:
  b=ROOT/c['base'];assert sha(b/'input.in')==c['input_sha256']

def register():
 failure=read(AUDIT);assert not failure['initializer_comparison_passed'] and failure['process_exit_verified']
 for receipt in [PARENT/'launch.json',PARENT/'SrMnO3/low/process.json']:
  p=Path('/proc')/str(read(receipt)['pid'])
  if p.exists() and (p/'cmdline').read_bytes():raise RuntimeError('Prior process exists')
 OUT.mkdir(exist_ok=False);cases=[]
 for threshold in ['1e-12','1e-14']:
  for initializer in ['atomic','atomic+random']:
   name=initializer.replace('+','_')+'_'+threshold;b=OUT/name;b.mkdir();(b/'scratch').mkdir()
   atoms,profile,text,identity,level=io.inputs('SrMnO3','low',b)
   text=change_input(text,initializer,threshold);(b/'input.in').write_text(text)
   cases.append(dict(name=name,base=str(b.relative_to(ROOT)),initializer=initializer,conv_thr_Ry=threshold,
                     input_sha256=sha(b/'input.in')))
 sources=list(read(io.OUT/'protocol.json')['source_sha256'])+[Path(__file__).name]
 protocol=dict(at_utc=now(),cases=cases,source_sha256={n:sha(Path(__file__).with_name(n)) for n in sources},
  failure_audit_sha256=sha(AUDIT),atomic_protocol_sha256=sha(PARENT/'protocol.json'),v4_protocol_sha256=sha(io.OUT/'protocol.json'),
  change='Only explicit atomic/atomic+random initial wavefunctions and SCF threshold 1e-12/1e-14 Ry. All other Sr k2/mixing0.05/600-step/physical settings match the prior controls. Independent from-scratch serial runs.',
  comparisons='All cross-initializer pairs at fixed threshold; consecutive threshold pairs at fixed initializer; also compare each with corresponding original 1e-10 run. Preserve original 1e-7 limits for E/F/S/M. No claimed full I/O parity without a separately completed low/repeat/minimal panel.',
  resources=dict(mpi_ranks=1,OMP_NUM_THREADS=1),
  rationale='Original SCFs converge in energy, yet force/stress differences and printed force SCF corrections remain. Tighten the energy residual to test this numerical-error hypothesis; a failed comparison does not prove distinct physical states.',
  documentation='https://www.quantum-espresso.org/Doc/INPUT_PW.html#conv_thr',
  scope='Diagnostic only. No threshold relaxation, original overwrite, production dispatch, or physical accuracy claim.')
 dump(OUT/'protocol.json',protocol);verify(protocol)
 print(json.dumps(dict(registered=True,new_SCFs=4,protocol_sha256=sha(OUT/'protocol.json'))))

def run():
 p=read(OUT/'protocol.json');verify(p);receipts={};decoded={}
 try:
  for c in p['cases']:
   b=ROOT/c['base'];name=c['name']
   if (b/'pw.out').exists():raise FileExistsError('Previous output retained; no automatic rerun')
   atoms,profile,text,identity,_=io.inputs('SrMnO3','low',b)
   assert change_input(text,c['initializer'],c['conv_thr_Ry'])==(b/'input.in').read_text()
   command=[str(io.original.QE/'bin/pw.x'),'-in',str(b/'input.in')]
   dump(OUT/'status.json',dict(phase='running',case=name,pid=os.getpid(),at_utc=now()))
   env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
   with (b/'pw.out').open('xb') as log:
    child=subprocess.Popen(command,cwd=b,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    dump(b/'process.json',dict(pid=child.pid,worker_pid=os.getpid(),command=command,at_utc=now()))
    code=child.wait()
   raw=(b/'pw.out').read_text(errors='replace')
   names=['input.in','pw.out','scratch/reference.save/data-file-schema.xml']
   outcome=dict(exit_code=code,artifacts_sha256={n:sha(b/n) for n in names if (b/n).exists()},
                missing_artifacts=[n for n in names if not (b/n).exists()])
   try:
    if code!=0:raise ValueError('QE exit code '+str(code))
    d=io.decode(b,atoms,profile,identity)
    init=re.findall(r'^\s*Starting wfcs are\s+(\d+)\s+(.+)$',raw,re.M)
    if len(init)!=1 or (c['initializer']=='atomic')==('random' in init[0][1]):raise ValueError('Unexpected printed initializer')
    if c['initializer']=='atomic':
     bands=int(re.findall(r'number of Kohn-Sham states\s*=\s*(\d+)',raw)[0])
     if int(init[0][0])<bands:raise ValueError('Insufficient deterministic atomic starting orbitals')
    accuracy=re.findall(r'estimated scf accuracy\s*<\s*([-+\d.Ee]+)',raw)
    outcome.update(decoded=d,passed_decode=True,last_accuracy_Ry=float(accuracy[-1]),
                   force_correction_lines=re.findall(r'.*Total force.*',raw)[-1:],initializer_lines=init)
    decoded[name]=d
   except Exception as exc:outcome.update(passed_decode=False,error=repr(exc))
   dump(b/'completed.json',outcome);receipts[name]=sha(b/'completed.json')
  comparisons=[]
  pairs=[('atomic_1e-12','atomic_random_1e-12'),('atomic_1e-14','atomic_random_1e-14'),
         ('atomic_1e-12','atomic_1e-14'),('atomic_random_1e-12','atomic_random_1e-14')]
  originals={'atomic':read(AUDIT)['atomic_decoded'],
             'atomic_random':read(io.OUT/'SrMnO3__low_decoded.json')['decoded']}
  for tag,d in originals.items():
   decoded[tag+'_1e-10']=d
   pairs += [(tag+'_1e-10',tag+'_'+thr) for thr in ['1e-12','1e-14']]
  for left,right in pairs:
   if left in decoded and right in decoded:comparisons.append(dict(left=left,right=right,**compare(decoded[left],decoded[right])))
   else:comparisons.append(dict(left=left,right=right,not_comparable='At least one SCF/decode failed'))
  verify(p);result=dict(cases=4,case_receipts_sha256=receipts,comparisons=comparisons,
    all_new_cases_decoded=all(name in decoded for name in receipts),protocol_sha256=sha(OUT/'protocol.json'),
    scope=p['scope'],at_utc=now())
  dump(OUT/'completed.json',result);dump(OUT/'status.json',dict(phase='complete',at_utc=now()))
 except Exception as exc:
  dump(OUT/'status.json',dict(phase='needs_diagnosis',at_utc=now(),error=repr(exc)));raise

def launch():
 verify(read(OUT/'protocol.json'))
 if (OUT/'launch.json').exists():raise FileExistsError('Already launched')
 command=[sys.executable,str(Path(__file__).resolve()),'--run']
 with (OUT/'worker.log').open('xb') as log:
  child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 receipt=dict(pid=child.pid,command=command,at_utc=now(),protocol_sha256=sha(OUT/'protocol.json'))
 dump(OUT/'launch.json',receipt);print(json.dumps(receipt))

if __name__=='__main__':
 parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
 g.add_argument('--register',action='store_true');g.add_argument('--launch',action='store_true');g.add_argument('--run',action='store_true')
 args=parser.parse_args()
 if args.register:register()
 elif args.launch:launch()
 else:run()
