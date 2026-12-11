"""Isolated QE 7.5 GPU build after a verified CUDA compiler smoke.

Populate exact release-recorded external revisions while the SDK downloads.
The build never changes the current CPU binary and never launches DFT jobs.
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
import subprocess
import sys
import tarfile
import time

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
TOOLCHAIN=ROOT/'.physics-packages/qe_gpu_toolchain_20261118_v2'
OUT=ROOT/'.physics-packages/qe_gpu_build_20261118'
SOURCE=OUT/'source/q-e-qe-7.5'
read=lambda p:json.loads(p.read_text())
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def dump(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)


def register():
    archive=TOOLCHAIN/'downloads/q-e-qe-7.5.tar.gz'
    assert sha(archive)==read(TOOLCHAIN/'downloads_receipt.json')[archive.name]['sha256']
    with tarfile.open(archive) as source:
        text=source.extractfile('q-e-qe-7.5/external/submodule_commit_hash_records').read().decode()
        versions={line.split()[1]:line.split()[0] for line in text.splitlines()}
        assert 'VERSION 7.5' in source.extractfile('q-e-qe-7.5/CMakeLists.txt').read().decode()
    urls={'wannier90':'https://github.com/wannier-developers/wannier90.git',
          'mbd':'https://github.com/libmbd/libmbd.git','devxlib':'https://gitlab.com/max-centre/components/devicexlib.git'}
    OUT.mkdir(exist_ok=False)
    for name in ['source','build','logs','tmp','cache']:(OUT/name).mkdir()
    flags=['-DCMAKE_BUILD_TYPE=Release','-DQE_ENABLE_CUDA=ON','-DQE_ENABLE_OPENACC=ON','-DQE_ENABLE_OPENMP=ON',
           '-DQE_ENABLE_MPI=OFF','-DQE_ENABLE_MPI_GPU_AWARE=OFF','-DNVFORTRAN_CUDA_CC=80','-DNVFORTRAN_CUDA_VERSION=11.8',
           '-DQE_ENABLE_SCALAPACK=OFF','-DQE_ENABLE_ELPA=OFF','-DQE_ENABLE_LIBXC=OFF','-DQE_ENABLE_HDF5=OFF',
           '-DQE_ENABLE_FOX=OFF','-DQE_FFTW_VENDOR=Internal','-DQE_ENABLE_TEST=ON','-DBLA_VENDOR=NVHPC',
           '-DQE_WANNIER90_INTERNAL=ON','-DQE_MBD_INTERNAL=ON','-DQE_DEVICEXLIB_INTERNAL=ON']
    parent=read(TOOLCHAIN/'protocol.json')
    protocol=dict(at_utc=now(),source_sha256=sha(Path(__file__)),qe_source_archive=str(archive),qe_source_archive_sha256=sha(archive),
        toolchain_protocol_sha256=sha(TOOLCHAIN/'protocol.json'),toolchain_launch=read(TOOLCHAIN/'launch.json'),
        old_cpu_binary=parent['existing_cpu_binary'],old_cpu_binary_sha256=parent['existing_cpu_binary_sha256'],
        external_revisions={name:dict(url=url,commit=versions[name]) for name,url in urls.items()},cmake_flags=flags,
        cmake_path='/usr/bin/cmake',build_target='qe_pw_exe',build_parallelism=2,
        scope='QE 7.5 GPU compilation only, using original release code and pinned external revisions. No production dispatch or numerical correctness claim. A separate CPU/GPU E/F/S/magnetic parity and timing panel is required.')
    dump(OUT/'protocol.json',protocol);print(json.dumps(dict(registered=True,protocol_sha256=sha(OUT/'protocol.json'))))


def verify(protocol):
    assert sha(Path(__file__))==protocol['source_sha256']
    assert sha(Path(protocol['qe_source_archive']))==protocol['qe_source_archive_sha256']
    assert sha(TOOLCHAIN/'protocol.json')==protocol['toolchain_protocol_sha256']
    assert sha(Path(protocol['old_cpu_binary']))==protocol['old_cpu_binary_sha256']


def actual(receipt):
    process=Path('/proc')/str(receipt['pid'])
    if not process.exists():return dict(live=False,reason='missing_handle')
    command=[v.decode() for v in (process/'cmdline').read_bytes().split(b'\0') if v]
    state=(process/'stat').read_text().split(') ',1)[1].split()[0]
    return dict(live=state!='Z' and command==receipt['command'],state=state,command=command)


def run():
    protocol=read(OUT/'protocol.json');verify(protocol)
    env=dict(os.environ,TMPDIR=str(OUT/'tmp'),XDG_CACHE_HOME=str(OUT/'cache'),CUDA_CACHE_PATH=str(OUT/'cache/cuda'),
             CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def status(phase,**extra):dump(OUT/'status.json',dict(phase=phase,pid=os.getpid(),at_utc=now(),**extra))
    def command(label,args,cwd):
        status(label,command=args)
        with (OUT/'logs'/(label+'.log')).open('xb') as log:
            child=subprocess.Popen(args,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            dump(OUT/(label+'_process.json'),dict(pid=child.pid,command=args,at_utc=now()))
            code=child.wait()
        if code:raise RuntimeError(label+' exited '+str(code)+'; preserve artifacts')
    try:
        status('extracting_source')
        assert not SOURCE.exists()
        with tarfile.open(protocol['qe_source_archive'],mode='r|gz') as archive:
            def checked(member,path):
                if member.name.split('/')[0]!='q-e-qe-7.5':raise ValueError('Unexpected QE archive root')
                return tarfile.data_filter(member,path)
            archive.extractall(OUT/'source',filter=checked)
        assert not (SOURCE/'.git').exists()
        original={str(p.relative_to(SOURCE)):sha(p) for p in sorted(SOURCE.rglob('*')) if p.is_file() and not p.is_symlink()}
        dump(OUT/'original_source_sha256.json',original)
        for name,spec in protocol['external_revisions'].items():
            directory=SOURCE/'external'/name
            directory.mkdir(exist_ok=True)
            assert not list(directory.iterdir()),'Expected an empty release submodule directory'
            command(name+'_git_init',['git','init','--quiet',str(directory)],SOURCE)
            command(name+'_git_remote',['git','-C',str(directory),'remote','add','origin',spec['url']],SOURCE)
            command(name+'_git_fetch',['git','-C',str(directory),'fetch','--depth','1','origin',spec['commit']],SOURCE)
            command(name+'_git_checkout',['git','-C',str(directory),'checkout','--detach','FETCH_HEAD'],SOURCE)
            head=subprocess.check_output(['git','-C',str(directory),'rev-parse','HEAD'],text=True).strip()
            assert head==spec['commit']
        dump(OUT/'external_revisions_ready.json',dict(at_utc=now(),revisions=protocol['external_revisions']))
        while not (TOOLCHAIN/'completed.json').exists():
            running=actual(protocol['toolchain_launch'])
            if not running['live']:
                if (TOOLCHAIN/'completed.json').exists():break
                raise RuntimeError('Toolchain worker terminated without validated completion')
            status('waiting_for_validated_toolchain',actual=running);time.sleep(30)
        completed=read(TOOLCHAIN/'completed.json')
        assert completed['cuda_compiler_smoke_passed'] and completed['protocol_sha256']==sha(TOOLCHAIN/'protocol.json')
        sdk=TOOLCHAIN/'sdk/Linux_x86_64/25.7';compiler=sdk/'compilers/bin/nvfortran'
        assert sha(compiler)==completed['compiler_sha256']
        env.update(PATH=str(sdk/'compilers/bin')+os.pathsep+env['PATH'],NVHPC_CUDA_HOME=str(sdk/'cuda/11.8'),
                   LD_LIBRARY_PATH=os.pathsep.join([str(sdk/'compilers/lib'),str(sdk/'cuda/11.8/lib64'),str(sdk/'math_libs/11.8/lib64'),env.get('LD_LIBRARY_PATH','')]))
        args=[protocol['cmake_path'],'-S',str(SOURCE),'-B',str(OUT/'build'),
              '-DCMAKE_Fortran_COMPILER='+str(compiler),'-DCMAKE_C_COMPILER='+str(sdk/'compilers/bin/nvc'),
              '-DCMAKE_LIBRARY_PATH='+str(sdk/'compilers/lib')]+protocol['cmake_flags']
        command('configure',args,OUT)
        command('build_pw',[protocol['cmake_path'],'--build',str(OUT/'build'),'--target',protocol['build_target'],
                            '--parallel',str(protocol['build_parallelism'])],OUT)
        executable=OUT/'build/bin/pw.x';assert executable.is_file()
        command('linked_libraries',['ldd',str(executable)],OUT)
        assert 'not found' not in (OUT/'logs/linked_libraries.log').read_text()
        for relative,digest in original.items():assert sha(SOURCE/relative)==digest,relative
        for name,spec in protocol['external_revisions'].items():
            subprocess.run(['git','-C',str(SOURCE/'external'/name),'diff','--exit-code'],check=True,stdout=subprocess.DEVNULL)
        verify(protocol)
        dump(OUT/'runtime_environment.json',{key:env[key] for key in ['PATH','NVHPC_CUDA_HOME','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','CUDA_CACHE_PATH','TMPDIR']})
        dump(OUT/'completed.json',dict(at_utc=now(),compiled=True,executable=str(executable),executable_sha256=sha(executable),
            protocol_sha256=sha(OUT/'protocol.json'),toolchain_completion_sha256=sha(TOOLCHAIN/'completed.json'),
            source_manifest_sha256=sha(OUT/'original_source_sha256.json'),runtime_environment_sha256=sha(OUT/'runtime_environment.json'),
            cmake_cache_sha256=sha(OUT/'build/CMakeCache.txt'),numerical_parity_completed=False,scope=protocol['scope']))
        status('complete')
    except Exception as exc:
        status('needs_diagnosis',error=repr(exc));raise


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    args=[sys.executable,str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as log:
        child=subprocess.Popen(args,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=child.pid,command=args,at_utc=now());dump(OUT/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true');group.add_argument('--launch',action='store_true');group.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.register:register()
    elif args.launch:launch()
    else:run()
