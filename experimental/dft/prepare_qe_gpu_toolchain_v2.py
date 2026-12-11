"""Project-local QE 7.5 GPU build prerequisites; never change the live CPU QE.

Download official source and NVIDIA HPC SDK 25.7, verify published SDK MD5,
record SHA-256, install under this project, and run one tiny CUDA Fortran test.
This does not build/validate QE or dispatch production DFT calculations.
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
import shutil
import subprocess
import sys
import tarfile
import time

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
OUT=ROOT/'.physics-packages/qe_gpu_toolchain_20261118_v2'
SDK_NAME='nvhpc_2025_257_Linux_x86_64_cuda_multi'
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()


def hashes(path):
    digests={name:hashlib.new(name) for name in ['md5','sha256']}
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024**2),b''):
            for digest in digests.values():digest.update(chunk)
    return {name:digest.hexdigest() for name,digest in digests.items()}


def dump(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)


def register():
    OUT.mkdir(exist_ok=False)
    for name in ['downloads','unpacked','sdk','tmp','cache','logs','smoke']:(OUT/name).mkdir()
    protocol=dict(at_utc=now(),source_sha256=hashes(Path(__file__))['sha256'],
        existing_cpu_binary=str(ROOT/'.physics-packages/qe-7.5/bin/pw.x'),
        existing_cpu_binary_sha256=hashes(ROOT/'.physics-packages/qe-7.5/bin/pw.x')['sha256'],
        downloads=[dict(name='q-e-qe-7.5.tar.gz',url='https://gitlab.com/QEF/q-e/-/archive/qe-7.5/q-e-qe-7.5.tar.gz',top_directory='q-e-qe-7.5'),
          dict(name='nvhpc_25.7_published_md5.txt',url='https://developer.download.nvidia.com/hpc-sdk/25.7/md5sum.txt'),
          dict(name=SDK_NAME+'.tar.gz',url='https://developer.download.nvidia.com/hpc-sdk/25.7/'+SDK_NAME+'.tar.gz',
               expected_bytes=13497811659,expected_md5='696b2fad5fe12d897323c65ab71f8fc2',top_directory=SDK_NAME)],
        sdk_version='25.7',selected_cuda='11.8',compute_capability='80',installation_type='single',
        resources=dict(downloads_parallel=1,compilation_processes=1,cuda_visible_devices='0',smoke_min_free_MiB=2000),
        documentation=['https://www.quantum-espresso.org/Doc/user_guide/node11.html',
          'https://developer.nvidia.com/nvidia-hpc-sdk-257-downloads',
          'https://docs.nvidia.com/hpc-sdk/archive/25.7/hpc-sdk-install-guide/index.html'],
        scope='Build prerequisites and CUDA compiler smoke only. Same QE 7.5 source version is retained; no live CPU job, binary, physical input, or protocol is changed. QE GPU build, numerical CPU/GPU parity and timing are separate required work before any production adoption.')
    dump(OUT/'protocol.json',protocol)
    print(json.dumps(dict(registered=True,protocol_sha256=hashes(OUT/'protocol.json')['sha256'],sdk_download_bytes=13497811659)))


def verify(protocol):
    assert hashes(Path(__file__))['sha256']==protocol['source_sha256']
    assert hashes(Path(protocol['existing_cpu_binary']))['sha256']==protocol['existing_cpu_binary_sha256']


def run():
    protocol=json.loads((OUT/'protocol.json').read_text());verify(protocol)
    env=dict(os.environ,TMPDIR=str(OUT/'tmp'),XDG_CACHE_HOME=str(OUT/'cache'),CUDA_CACHE_PATH=str(OUT/'cache/cuda'),
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0')
    def phase(phase_name,**extra):dump(OUT/'status.json',dict(phase=phase_name,pid=os.getpid(),at_utc=now(),**extra))
    def command(name,args,cwd):
        phase(name,command=args)
        with (OUT/'logs'/(name+'.log')).open('xb') as log:
            child=subprocess.Popen(args,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            dump(OUT/(name+'_process.json'),dict(pid=child.pid,command=args,worker_pid=os.getpid(),at_utc=now()))
            code=child.wait()
        if code:raise RuntimeError(name+' exited '+str(code)+'; preserve log and partial artifacts')
    try:
        assert shutil.disk_usage(OUT).free > 60*1024**3
        downloads={}
        for item in protocol['downloads']:
            target=OUT/'downloads'/item['name'];partial=target.with_name(target.name+'.partial')
            assert not target.exists() and not partial.exists()
            command('download_'+str(len(downloads)),['curl','--disable','--fail','--location','--silent','--show-error',
                '--retry','3','--retry-delay','2','--connect-timeout','30','--max-time','10800','--output',str(partial),item['url']],OUT)
            phase('hashing_download',name=item['name'],bytes=partial.stat().st_size)
            digest=hashes(partial)
            if 'expected_bytes' in item:assert partial.stat().st_size==item['expected_bytes']
            if 'expected_md5' in item:
                assert digest['md5']==item['expected_md5']
                published=(OUT/'downloads/nvhpc_25.7_published_md5.txt').read_text()
                assert any(line.split()==[item['expected_md5'],item['name']] for line in published.splitlines())
            partial.rename(target)
            downloads[item['name']]=dict(**digest,bytes=target.stat().st_size,url=item['url'])
            dump(OUT/'downloads_receipt.json',downloads)
        for item in protocol['downloads']:
            if 'top_directory' not in item:continue
            phase('extracting',archive=item['name'])
            destination=OUT/'unpacked'/item['top_directory'];assert not destination.exists()
            with tarfile.open(OUT/'downloads'/item['name'],mode='r|gz') as archive:
                def checked(member,path):
                    if member.name.split('/')[0]!=item['top_directory']:
                        raise ValueError('Unexpected archive root: '+member.name)
                    return tarfile.data_filter(member,path)
                archive.extractall(OUT/'unpacked',filter=checked)
            assert destination.is_dir()
        env.update(NVHPC_SILENT='true',NVHPC_INSTALL_DIR=str(OUT/'sdk'),NVHPC_INSTALL_TYPE='single',NVHPC_DEFAULT_CUDA='11.8')
        command('install_sdk',[str(OUT/'unpacked'/SDK_NAME/'install')],OUT/'unpacked'/SDK_NAME)
        toolchain=OUT/'sdk/Linux_x86_64/25.7';compiler=toolchain/'compilers/bin/nvfortran'
        assert compiler.is_file() and (toolchain/'cuda/11.8').is_dir()
        env.update(PATH=str(toolchain/'compilers/bin')+os.pathsep+env['PATH'],
                   NVHPC_CUDA_HOME=str(toolchain/'cuda/11.8'),
                   LD_LIBRARY_PATH=os.pathsep.join([str(toolchain/'compilers/lib'),str(toolchain/'cuda/11.8/lib64'),
                       str(toolchain/'math_libs/11.8/lib64'),env.get('LD_LIBRARY_PATH','')]))
        command('compiler_version',[str(compiler),'--version'],OUT)
        source=OUT/'smoke/vector_twice.cuf'
        source.write_text('''module kernels
contains
attributes(global) subroutine twice(x,n)
  real, device :: x(*)
  integer, value :: n
  integer :: i
  i=(blockIdx%x-1)*blockDim%x+threadIdx%x
  if(i<=n) x(i)=2*x(i)
end subroutine
end module
program smoke
  use cudafor
  use kernels
  implicit none
  real, device :: d(4)
  real :: h(4)
  integer :: status
  h=[1.,2.,3.,4.]
  d=h
  call twice<<<1,32>>>(d,4)
  status=cudaDeviceSynchronize()
  if(status/=0) stop 1
  h=d
  if(any(h/=[2.,4.,6.,8.])) stop 2
  print *, 'CUDA_FORTRAN_VECTOR_SMOKE_PASS',h
end program
''')
        executable=OUT/'smoke/vector_twice'
        command('compile_cuda_smoke',[str(compiler),'-cuda','-gpu=cc80,cuda11.8','-O2',str(source),'-o',str(executable)],OUT/'smoke')
        while True:
            free=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
            if int(free.strip().splitlines()[0])>=2000:break
            phase('waiting_for_GPU_headroom');time.sleep(30)
        command('run_cuda_smoke',[str(executable)],OUT/'smoke')
        assert 'CUDA_FORTRAN_VECTOR_SMOKE_PASS' in (OUT/'logs/run_cuda_smoke.log').read_text()
        verify(protocol)
        dump(OUT/'completed.json',dict(at_utc=now(),cuda_compiler_smoke_passed=True,
            protocol_sha256=hashes(OUT/'protocol.json')['sha256'],downloads=downloads,
            compiler_sha256=hashes(compiler)['sha256'],smoke_binary_sha256=hashes(executable)['sha256'],
            scope=protocol['scope']))
        phase('complete')
    except Exception as exc:
        phase('needs_diagnosis',error=repr(exc));raise


def launch():
    protocol=json.loads((OUT/'protocol.json').read_text());verify(protocol)
    assert not (OUT/'launch.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as log:
        worker=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=worker.pid,command=command,at_utc=now());dump(OUT/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true');group.add_argument('--launch',action='store_true');group.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.register:register()
    elif args.launch:launch()
    else:run()
