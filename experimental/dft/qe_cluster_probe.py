"""Two-rank runtime and communication probe inside the existing project mount.

Use system python3 (stdlib only): the existing venv points into its developer
container's /root/miniconda3, which is not a portable interpreter dependency.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
BASE=ROOT/'results/qe_cluster_probe_20261119'
QE=ROOT/'.physics-packages/qe-7.5'
BIN=BASE/'mpi_collective_probe'
MANIFEST=BASE/'input_manifest.json'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(p,v):
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False)
def require(c,msg):
    if not c:raise ValueError(msg)


def verify_sources():
    record=json.loads(MANIFEST.read_text())
    for rel,digest in record['source_sha256'].items():
        p=ROOT/rel
        require(p.resolve().is_relative_to(ROOT.resolve()),'Source outside project')
        require(sha(p)==digest,'Source mismatch: '+rel)
    return record


def runtime_env(folder):
    env=dict(os.environ)
    for k in ['LD_PRELOAD','ATOMLENS_FFTW_LOG','ATOMLENS_FFTW_MODE','ATOMLENS_QE_EIGEN_FLOOR']:
        env.pop(k,None)
    env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        OMPI_ALLOW_RUN_AS_ROOT='1',OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1',
        PRTE_ALLOW_RUN_AS_ROOT='1',PRTE_ALLOW_RUN_AS_ROOT_CONFIRM='1',HWLOC_COMPONENTS='x86,stop',
        PATH=str(QE/'bin')+os.pathsep+env.get('PATH',''),
        LD_LIBRARY_PATH=str(QE/'lib')+os.pathsep+env.get('LD_LIBRARY_PATH',''),
        TMPDIR=str(folder/'tmp'),XDG_CACHE_HOME=str(folder/'cache'),PYTHONDONTWRITEBYTECODE='1')
    return env


def memory_observation():
    fields={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith(('MemTotal:','MemAvailable:')):
            fields[line.split(':')[0]+'_bytes']=int(line.split()[1])*1024
    candidates=['/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory.current',
        '/sys/fs/cgroup/memory/memory.limit_in_bytes','/sys/fs/cgroup/memory/memory.usage_in_bytes',
        '/sys/fs/cgroup/cpu.max','/sys/fs/cgroup/cpu/cpu.cfs_quota_us','/sys/fs/cgroup/cpu/cpu.cfs_period_us']
    fields['cgroup_files']={str(p):p.read_text().strip() for p in map(Path,candidates) if p.is_file()}
    fields['proc_self_cgroup']=Path('/proc/self/cgroup').read_text()
    fields['CPU_affinity_count']=len(os.sched_getaffinity(0))
    return fields


def rank_main(folder):
    verify_sources();rank=int(os.environ['OMPI_COMM_WORLD_RANK']);size=int(os.environ['OMPI_COMM_WORLD_SIZE'])
    require(size==2 and rank in [0,1],'Unexpected world size or rank')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','GPU visibility must be empty')
    physical=None
    for name in ['/sys/class/dmi/id/product_uuid','/sys/devices/virtual/dmi/id/product_uuid']:
        try:
            value=Path(name).read_text().strip()
            if value:physical=hashlib.sha256(value.encode()).hexdigest();break
        except (OSError,PermissionError):pass
    ldd=subprocess.run(['ldd',str(QE/'bin/pw.x')],capture_output=True,text=True,timeout=20)
    dependencies=dict(exit_code=ldd.returncode,stdout=ldd.stdout,stderr=ldd.stderr,
        no_missing_libraries=ldd.returncode==0 and 'not found' not in ldd.stdout)
    record=dict(at_utc=now(),rank=rank,size=size,pid=os.getpid(),hostname=socket.gethostname(),
        physical_host_fingerprint_sha256=physical,python_executable=sys.executable,
        project_path=str(ROOT),source_manifest_sha256=sha(MANIFEST),memory=memory_observation(),
        qe_dependencies=dependencies,CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
        collective_binary_sha256=sha(BIN),SCFs_launched=0)
    dump(folder/f'rank_{rank:02d}.json',record)
    require(dependencies['no_missing_libraries'],'QE has unavailable runtime libraries')
    os.execve(str(BIN),[str(BIN)],dict(os.environ))


def summarize(folder,output,code,local):
    rows=[]
    for line in output.splitlines():
        # This Open MPI build can prefix its first stdout record with NUL.
        # Preserve the raw log and report the count; remove only leading NULs.
        line=line.lstrip('\x00')
        if line.startswith('{'):
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            if r.get('kind')=='mpi_collective':rows.append(r)
    ranks=[json.loads(p.read_text()) for p in sorted(folder.glob('rank_*.json'))]
    errors=[]
    if code!=0:errors.append('launcher_exit_not_zero')
    if len(rows)!=2 or {r.get('rank') for r in rows}!={0,1}:errors.append('missing_or_duplicate_collective_rank')
    if any(r.get('size')!=2 or r.get('sum')!=3 or r.get('rounds')!=16 or r.get('elements_per_round')!=131072 or r.get('errors')!=0 or r.get('total_errors')!=0 for r in rows):errors.append('collective_check_failed')
    if len(ranks)!=2 or {r.get('rank') for r in ranks}!={0,1}:errors.append('rank_receipt_coverage_failed')
    if any(not r['qe_dependencies']['no_missing_libraries'] or r['CUDA_VISIBLE_DEVICES']!='' for r in ranks):errors.append('runtime_precondition_failed')
    hostnames={r['hostname'] for r in ranks}
    distinct_physical={r['physical_host_fingerprint_sha256'] for r in ranks if r['physical_host_fingerprint_sha256'] is not None}
    if not local and len(hostnames)!=2:errors.append('distinct_worker_hostnames_not_observed')
    return dict(at_utc=now(),passed=not errors,errors=errors,local_preflight=local,
        leading_nul_prefix_bytes=sum(len(line)-len(line.lstrip('\x00')) for line in output.splitlines()),
        launcher_exit_code=code,collective_rows=rows,runtime_receipts=ranks,
        distinct_worker_hostnames_observed=len(hostnames)==2,
        distinct_physical_host_fingerprints_observed=len(distinct_physical)==2,
        physical_node_separation_required_for_production=True,
        production_QE_numerical_validation_performed=False,SCFs_launched=0,GPUs_requested=0)


def main(run_id,local):
    require(re.fullmatch(r'[a-z][a-z0-9_]{0,50}',run_id) is not None,'Invalid run id')
    verify_sources();folder=BASE/run_id;folder.mkdir(exist_ok=False)
    (folder/'tmp').mkdir();(folder/'cache').mkdir()
    env=runtime_env(folder)
    command=[str(QE/'bin/mpirun'),'--bind-to','none','-np','2']
    platform={k:os.environ.get(k) for k in ['MLP_WORKER_NUM','MLP_WORKER_GPU','MLP_MPI_HOSTS','MLP_MPI_HOSTFILE','MLP_MPI_NP']}
    if not local:
        require(platform['MLP_WORKER_NUM']=='2','Platform worker count must be two')
        require(platform['MLP_WORKER_GPU'] in [None,'','0'],'Unexpected GPU allocation')
        path=Path(platform['MLP_MPI_HOSTFILE'] or '')
        require(path.is_file(),'Platform MPI hostfile missing')
        hosts=path.read_text();(folder/'hostfile_snapshot.txt').write_text(hosts)
        command+=['--hostfile',str(path),'--map-by','ppr:1:node']
    else:command+=['--map-by','slot']
    for key in ['PATH','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','HWLOC_COMPONENTS','TMPDIR','XDG_CACHE_HOME','PYTHONDONTWRITEBYTECODE']:
        command+=['-x',key]
    command+=['python3',str(ROOT/'experimental/dft/qe_cluster_probe.py'),'--rank-folder',str(folder)]
    dump(folder/'launch.json',dict(at_utc=now(),command=command,source_manifest_sha256=sha(MANIFEST),platform_environment=platform,timeout_seconds=180,local_preflight=local))
    child=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
    try:
        stdout,stderr=child.communicate(timeout=180)
        output=stdout+'\n'+stderr;code=child.returncode
    except subprocess.TimeoutExpired as exc:
        # Only the newly launched probe process group is terminated.
        os.killpg(child.pid,signal.SIGTERM)
        try:stdout,stderr=child.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGKILL);stdout,stderr=child.communicate()
        output=stdout+'\n'+stderr;code=124
    (folder/'mpi_output.txt').write_text(output)
    result=summarize(folder,output,code,local);dump(folder/'completed.json',result)
    print(json.dumps({k:result[k] for k in ['passed','errors','distinct_worker_hostnames_observed','distinct_physical_host_fingerprints_observed','local_preflight','SCFs_launched']}),flush=True)
    raise SystemExit(0 if result['passed'] else 1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-id');p.add_argument('--local-preflight',action='store_true');p.add_argument('--rank-folder',type=Path);a=p.parse_args()
    if a.rank_folder:
        require(a.rank_folder.resolve().is_relative_to(BASE.resolve()),'Rank output outside probe directory');rank_main(a.rank_folder)
    else:main(a.run_id,a.local_preflight)
