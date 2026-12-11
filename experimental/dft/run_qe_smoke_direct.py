"""Preserved follow-up to MPI-launch failure: direct QE, eight OMP threads."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
import os
from pathlib import Path
import subprocess
import time
import resource
from run_qe_smoke import ROOT,QE,OUT as PARENT,parse_output,sha

OUT=ROOT/'results/qe_smoke_direct_20261116'


def main():
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    parent=json.loads((PARENT/'completed.json').read_text())
    if parent['passed'] or parent['exit_code']!=-11:raise ValueError('Expected preserved MPI-launch failure')
    if OUT.exists():raise FileExistsError('Existing direct attempt: inspect first')
    OUT.mkdir();(OUT/'scratch').mkdir()
    text=(PARENT/'input.in').read_text().replace(str(PARENT/'scratch'),str(OUT/'scratch'))
    (OUT/'input.in').write_text(text)
    protocol=dict(parent_protocol_sha256=sha(PARENT/'protocol.json'),parent_failure_sha256=sha(PARENT/'completed.json'),
        input_sha256=sha(OUT/'input.in'),script_sha256=sha(Path(__file__)),parser_script_sha256=sha(Path(__file__).with_name('run_qe_smoke.py')),
        mpi_ranks=1,OMP_threads=8,reason='mpiexec -np 2 hostname also segfaults; pw.x itself starts. Only launch mechanism changed; same physical input.',
        diagnostic_sha256=sha(ROOT/'results/qe_environment_20261116/mpi_launch_diagnostic.json'))
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    env=os.environ.copy();env.update(OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');env['PATH']=str(QE/'bin')+os.pathsep+env['PATH']
    start=time.time()
    with (OUT/'pw.out').open('xb') as log:
        process=subprocess.Popen([str(QE/'bin/pw.x'),'-in',str(OUT/'input.in')],cwd=OUT,env=env,stdout=log,stderr=subprocess.STDOUT)
        (OUT/'process.json').write_text(json.dumps(dict(pid=process.pid,worker_pid=os.getpid()),indent=2)+'\n');code=process.wait()
    result=dict(exit_code=code,seconds=time.time()-start,output_sha256=sha(OUT/'pw.out'),protocol_sha256=sha(OUT/'protocol.json'))
    try:
        if code!=0:raise RuntimeError('QE returned nonzero status')
        result['prediction']=parse_output((OUT/'pw.out').read_text(),5);result['passed']=True
    except Exception as exc:result.update(passed=False,error=repr(exc))
    (OUT/'completed.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
