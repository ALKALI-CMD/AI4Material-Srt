"""Build isolated CPU/GPU diagnostic binaries with explicit eigenvalue floors.

The default retains QE's 1e-13 floor. Two stricter levels are experimental;
they can be numerically unstable and never authorize production automatically.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
ORIGINAL=ROOT/'.physics-packages/qe_gpu_build_20261118_v2'
ORIGINAL_SOURCE=ORIGINAL/'source/q-e-qe-7.5'
OUT=ROOT/'.physics-packages/qe_eigenfloor_diagnostic_20261119'
SOURCE=OUT/'source/q-e-qe-7.5'
PREFLIGHT=ROOT/'results/qe_eigenfloor_build_preflight_20261119.json'
read=lambda p:json.loads(p.read_text())
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()

DECLARATIONS='''  ! AtomLens diagnostic-only floor selection; default equals upstream QE.
  REAL(DP) :: atomlens_diago_floor
  CHARACTER(LEN=32) :: atomlens_floor_option
  INTEGER :: atomlens_floor_status
'''
SELECTOR='''  atomlens_diago_floor = 1.D-13
  CALL get_environment_variable('ATOMLENS_QE_EIGEN_FLOOR', &
       VALUE=atomlens_floor_option, STATUS=atomlens_floor_status)
  IF ( atomlens_floor_status == 0 ) THEN
     SELECT CASE (TRIM(atomlens_floor_option))
     CASE ('1e-13')
        atomlens_diago_floor = 1.D-13
     CASE ('1e-14')
        atomlens_diago_floor = 1.D-14
     CASE ('1e-15')
        atomlens_diago_floor = 1.D-15
     CASE DEFAULT
        CALL errore('electrons_scf', 'Invalid ATOMLENS_QE_EIGEN_FLOOR', 1)
     END SELECT
  ELSE IF ( atomlens_floor_status /= 1 ) THEN
     CALL errore('electrons_scf', 'Cannot read ATOMLENS_QE_EIGEN_FLOOR', 1)
  ENDIF
  IF (ionode) WRITE(stdout,'(5X,A,ES12.4,A)') &
       'ATOMLENS EXPERIMENTAL eigenvalue floor: ', atomlens_diago_floor, ' Ry'
'''


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def dump(p,v):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');t.replace(p)


def patched(text):
    replacements=[('        ethr = MAX( ethr, 1.D-13 )','        ethr = MAX( ethr, atomlens_diago_floor )'),
                  ('              ethr = MAX( 0.1D0*dr2 / MAX( 1.D0, nelec ), 1.D-13 )','              ethr = MAX( 0.1D0*dr2 / MAX( 1.D0, nelec ), atomlens_diago_floor )')]
    for old,new in replacements:
        if text.count(old)!=1:raise ValueError('Unexpected original eigenvalue-floor site')
        text=text.replace(old,new)
    if text.count('  LOGICAL :: lhb\n')!=1 or text.count('  lhb = .FALSE.\n')!=1:raise ValueError('Unexpected SCF declaration or executable scope')
    text=text.replace('  LOGICAL :: lhb\n',DECLARATIONS+'  LOGICAL :: lhb\n')
    text=text.replace('  lhb = .FALSE.\n',SELECTOR+'  lhb = .FALSE.\n')
    return text


def harness():
    return '''program floor_selection
  implicit none
  integer, parameter :: DP=kind(1.0d0)
  integer, parameter :: stdout=6
  logical, parameter :: ionode=.true.
'''+DECLARATIONS+SELECTOR+'''end program floor_selection
subroutine errore(routine,message,code)
  implicit none
  character(*), intent(in) :: routine,message
  integer, intent(in) :: code
  write(*,*) routine,message
  stop 1
end subroutine errore
'''


def actual(h):
    p=Path('/proc')/str(h['pid'])
    try:
        cmd=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v];st=(p/'stat').read_text().split(') ',1)[1].split()
    except FileNotFoundError:return dict(live=False)
    return dict(live=st[0]!='Z' and cmd==h['command'] and ('start_ticks' not in h or int(st[19])==h['start_ticks']),state=st[0],start_ticks=int(st[19]),command=cmd)


def source_manifests():
    files=read(ORIGINAL/'original_source_sha256.json');links={}
    for name in read(ORIGINAL/'external_archives_receipt.json'):
        for n,v in read(ORIGINAL/(name+'_archive_content.json')).items():
            key='external/'+name+'/'+n
            if 'symlink' in v:links[key]=v['symlink']
            else:files[key]=v['sha256']
    return files,links


def check_original():
    done=read(ORIGINAL/'completed.json');assert done['compiled']
    assert sha(ORIGINAL/'protocol.json')==done['protocol_sha256']
    assert sha(ORIGINAL/'original_source_sha256.json')==done['source_manifest_sha256']
    assert sha(ORIGINAL/'external_archives_receipt.json')==done['external_archives_receipt_sha256']
    assert sha(Path(done['executable']))==done['executable_sha256']
    for n,h in source_manifests()[0].items():assert sha(ORIGINAL_SOURCE/n)==h,n
    for n,target in source_manifests()[1].items():assert (ORIGINAL_SOURCE/n).is_symlink() and os.readlink(ORIGINAL_SOURCE/n)==target,n
    return done


def verify(p):
    for n,h in p['dependencies_sha256'].items():assert sha(ROOT/n)==h,n
    for n,h in p['toolchain_sha256'].items():assert sha(Path(n))==h,n


def register():
    assert not OUT.exists();done=check_original();pre=read(PREFLIGHT)
    assert pre['exit_code']==0 and pre['fortran_harness_passed']
    for n,h in pre['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/n)==h
    assert pre['original_electrons_sha256']==sha(ORIGINAL_SOURCE/'PW/src/electrons.f90')
    assert pre['patched_electrons_sha256']==hashlib.sha256(patched((ORIGINAL_SOURCE/'PW/src/electrons.f90').read_text()).encode()).hexdigest()
    config=read(ORIGINAL/'configure_process.json')['command'];fcompiler=next(x.split('=',1)[1] for x in config if x.startswith('-DCMAKE_Fortran_COMPILER='));ccompiler=next(x.split('=',1)[1] for x in config if x.startswith('-DCMAKE_C_COMPILER='))
    flags=read(ORIGINAL/'protocol.json')['cmake_flags'];cpu=[v.replace('QE_ENABLE_CUDA=ON','QE_ENABLE_CUDA=OFF').replace('QE_ENABLE_OPENACC=ON','QE_ENABLE_OPENACC=OFF') for v in flags if not v.startswith(('-DNVFORTRAN_CUDA_CC=','-DNVFORTRAN_CUDA_VERSION='))]
    names=[ORIGINAL/n for n in ['protocol.json','completed.json','original_source_sha256.json','external_archives_receipt.json','configure_process.json','runtime_environment.json']]
    names += [ORIGINAL/(n+'_archive_content.json') for n in read(ORIGINAL/'external_archives_receipt.json')]
    names += [Path(__file__),ROOT/'experimental/phonons/test_qe_eigenfloor_patch.py',PREFLIGHT,ROOT/'.physics-packages/qe-7.5/bin/pw.x']
    p=dict(at_utc=now(),dependencies_sha256={str(f.relative_to(ROOT)):sha(f) for f in names},
        toolchain_sha256={f:sha(Path(f)) for f in [fcompiler,ccompiler]},fortran_compiler=fcompiler,c_compiler=ccompiler,
        library_path=str(Path(fcompiler).parents[1]/'lib'),flags={'CPU':cpu,'GPU':flags},parallel_compile_jobs=2,
        original_gpu_sha256=done['executable_sha256'],original_electrons_sha256=pre['original_electrons_sha256'],patched_electrons_sha256=pre['patched_electrons_sha256'],
        levels_Ry=[1e-13,1e-14,1e-15],default_floor_Ry=1e-13,
        scope='Isolated diagnostic CPU/GPU builds from the verified QE 7.5 release and identical pinned external sources. Only two eigenvalue threshold clamps in electrons_scf become a controlled three-level environment selection; unset retains 1e-13. Experimental tighter floors may be unstable. Build success is not numerical validation. Existing binaries, source, live jobs, Hamiltonians, SCF budgets and acceptance limits remain intact. No SCF or production launch occurs in this builder; explicit default-regression, floor-convergence and cross-device checks are required next.')
    OUT.mkdir();
    for n in ['source','build_CPU','build_GPU','logs','tmp','cache']:(OUT/n).mkdir()
    dump(OUT/'protocol.json',p);verify(p);print(json.dumps(dict(registered=True,protocol_sha256=sha(OUT/'protocol.json'))))


def run():
    import fcntl
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=read(OUT/'protocol.json');verify(p);check_original();assert not SOURCE.exists()
        dump(OUT/'status.json',dict(at_utc=now(),phase='copying_verified_source',pid=os.getpid()))
        shutil.copytree(ORIGINAL_SOURCE,SOURCE,symlinks=True)
        files,links=source_manifests()
        for n,h in files.items():assert sha(SOURCE/n)==h,n
        for n,target in links.items():assert (SOURCE/n).is_symlink() and os.readlink(SOURCE/n)==target,n
        path=SOURCE/'PW/src/electrons.f90';old=path.read_text();new=patched(old);path.write_text(new);assert sha(path)==p['patched_electrons_sha256']
        (OUT/'eigenfloor.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='upstream/PW/src/electrons.f90',tofile='diagnostic/PW/src/electrons.f90')))
        files['PW/src/electrons.f90']=sha(path);dump(OUT/'diagnostic_source_sha256.json',files);dump(OUT/'source_symlinks.json',links)
        env=dict(os.environ,**read(ORIGINAL/'runtime_environment.json'));env.update(TMPDIR=str(OUT/'tmp'),XDG_CACHE_HOME=str(OUT/'cache'),CUDA_CACHE_PATH=str(OUT/'cache/cuda'),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        env.pop('LD_PRELOAD',None);env.pop('ATOMLENS_QE_EIGEN_FLOOR',None)
        dump(OUT/'build_environment.json',{k:env[k] for k in ['PATH','NVHPC_CUDA_HOME','LD_LIBRARY_PATH','TMPDIR','XDG_CACHE_HOME','CUDA_CACHE_PATH','CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
        def call(label,cmd):
            dump(OUT/'status.json',dict(at_utc=now(),phase=label,pid=os.getpid(),command=cmd))
            with (OUT/'logs'/(label+'.log')).open('xb') as log:
                c=subprocess.Popen(cmd,cwd=OUT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                h=dict(at_utc=now(),pid=c.pid,command=cmd);st=actual(h);h['start_ticks']=st.get('start_ticks');dump(OUT/(label+'_process.json'),h);code=c.wait()
            if code:raise RuntimeError(label+' returned '+str(code))
        results={}
        for device in ['CPU','GPU']:
            folder=OUT/('build_'+device)
            cmd=['/usr/bin/cmake','-S',str(SOURCE),'-B',str(folder),'-DCMAKE_Fortran_COMPILER='+p['fortran_compiler'],'-DCMAKE_C_COMPILER='+p['c_compiler'],'-DCMAKE_LIBRARY_PATH='+p['library_path']]+p['flags'][device]
            call('configure_'+device,cmd);call('compile_'+device,['/usr/bin/cmake','--build',str(folder),'--target','qe_pw_exe','--parallel',str(p['parallel_compile_jobs'])])
            binary=folder/'bin/pw.x';assert binary.is_file();call('libraries_'+device,['ldd',str(binary)])
            assert 'not found' not in (OUT/'logs'/('libraries_'+device+'.log')).read_text()
            results[device]=dict(path=str(binary),sha256=sha(binary),cmake_cache_sha256=sha(folder/'CMakeCache.txt'))
            dump(OUT/(device+'_compiled.json'),dict(at_utc=now(),**results[device],numerical_validation=False))
        for n,h in files.items():assert sha(SOURCE/n)==h,n
        for n,target in links.items():assert (SOURCE/n).is_symlink() and os.readlink(SOURCE/n)==target,n
        check_original();verify(p)
        dump(OUT/'completed.json',dict(at_utc=now(),compiled=True,binaries=results,protocol_sha256=sha(OUT/'protocol.json'),source_manifest_sha256=sha(OUT/'diagnostic_source_sha256.json'),patch_sha256=sha(OUT/'eigenfloor.patch'),numerical_validation=False,scope=p['scope']))
        dump(OUT/'status.json',dict(at_utc=now(),phase='compiled_awaiting_numerical_validation',pid=os.getpid()))


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as log:c=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    h=dict(at_utc=now(),pid=c.pid,command=command);st=actual(h);assert st['live'];h['start_ticks']=st['start_ticks'];dump(OUT/'launch.json',h);print(json.dumps(h))


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True)
    for key in ['register','launch','run']:g.add_argument('--'+key,action='store_true')
    a=parser.parse_args()
    try:
        if a.register:register()
        elif a.launch:launch()
        else:run()
    except Exception as error:
        if OUT.exists():dump(OUT/'failure.json',dict(at_utc=now(),error=repr(error)))
        raise
