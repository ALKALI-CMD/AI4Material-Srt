"""Two new Sr k5 SCFs, retaining all ten original cases and their failures.

The new independent SCFs may run alongside the unfinished original panel.
Acceptance waits for that actual producer to stop and replays all twelve
outputs. No old file, downstream grid, reference, or phonon route is modified.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import copy
import datetime
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / 'results/qe_distortion_convergence_continuation_20261117'
PREP = ROOT / 'results/qe_Sr_k5_input_preflight_20261119'
PREFLIGHT = ROOT / 'results/qe_Sr_kmesh_extension_preflight_20261119'
OUT = ROOT / 'results/qe_Sr_kmesh_extension_20261119'
SYSTEM = 'SrMnO3'
PARENT_SHA = '310c8c88ffcb6563d98deba6b8d57582a7771f920af056c617fa1d7d1051460c'
PREP_SHA = '7bc625974fec106ebe282ec85c06518a6b76d090d3e58cb4d14bff7c4adc7205'
PARTIAL_SHA = '82ae1285080f035dc23cc557b123b8b882f9bdb7211b45449910db2d7bc9c1f8'
LIMITS = dict(absolute_energy_eV_per_atom=.001, relative_energy_eV_per_atom=.0005,
              force_max_component_eV_per_A=.01, stress_max_component_GPa=.05)
LEVELS = ['cut0_k2', 'cut1_k2', 'cut2_k2', 'cut2_k3', 'cut2_k4', 'cut2_k5']
SENTINELS = ['cubic', 'coupled6']
KEYS = [level + '__' + s for level in LEVELS for s in SENTINELS]
PAIRS = [[LEVELS[i], LEVELS[i+1]] for i in range(5)]
REQUIRED = ['cut1_k2__cut2_k2', 'cut2_k4__cut2_k5']
RUNTIME = dict(MPI_ranks=1, OMP_threads=8, GPUs=0, maximum_concurrent_new_SCFs=1,
               minimum_available_RAM_GiB=64, automatic_restart=False)
SOURCES = ['extend_sr_kmesh_20261119.py', 'test_sr_kmesh_extension_20261119.py',
           'audit_sr_final_kmesh_pair_20261119.py']
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def actual(handle):
    proc = Path('/proc') / str(handle['pid'])
    try:
        fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        command = (proc / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    except FileNotFoundError:
        return False
    return (fields[0] not in ['Z', 'X'] and int(fields[19]) == handle['start_ticks']
            and command == handle['command'])


def live_identity(pid, expected_command):
    p = Path('/proc') / str(pid)
    a = (p / 'stat').read_text().rsplit(')', 1)[1].split()
    command = (p / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    if a[0] in ['Z', 'X'] or command != expected_command:
        raise ValueError('Expected process identity does not match')
    return dict(pid=pid, start_ticks=int(a[19]), command=command)


def adapted_input(text, source, destination):
    old, new = str(source / 'scratch'), str(destination / 'scratch')
    outdirs = re.findall(r"(?m)^\s*outdir\s*=\s*'([^']+)'", text)
    if outdirs != [old] or text.count(old) != 1:
        raise ValueError('Ambiguous original output directory')
    if not re.search(r"(?m)^\s*restart_mode\s*=\s*'from_scratch'\s*$", text):
        raise ValueError('New k mesh must start from scratch')
    result = text.replace(old, new)
    result, n = re.subn(r'(?m)^(K_POINTS automatic\n)4 4 4  0 0 0$',
                       r'\g<1>5 5 5  0 0 0', result)
    if n != 1:
        raise ValueError('Expected exactly one original k4 card')
    back = result.replace(new, old).replace('K_POINTS automatic\n5 5 5  0 0 0',
                                           'K_POINTS automatic\n4 4 4  0 0 0')
    if back != text:
        raise ValueError('Unexpected physical input change')
    return result


def compare(results, levels=LEVELS):
    expected = {level + '__' + s for level in levels for s in SENTINELS}
    if set(results) != expected:
        raise ValueError('All original and newly required cases must be present')
    for key, row in results.items():
        if not row.get('passed') or not row.get('magnetic_audit', {}).get('passed'):
            raise ValueError('Failed SCF or magnetic pattern: ' + key)
        p = row['prediction']
        for name, shape in [('energy_total_eV', ()), ('forces_eV_per_A', (40, 3)),
                            ('stress_tension_positive_GPa', (3, 3))]:
            a = np.asarray(p[name])
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError('Invalid E/F/S array: ' + key)
    checks = {}
    for left, right in zip(levels[:-1], levels[1:]):
        values, relative = {}, {}
        for s in SENTINELS:
            a, b = [results[level + '__' + s]['prediction'] for level in [left, right]]
            values[s] = dict(absolute_energy_eV_per_atom=abs(a['energy_total_eV']-b['energy_total_eV'])/40,
                force_max_component_eV_per_A=float(np.abs(np.asarray(a['forces_eV_per_A'])-b['forces_eV_per_A']).max()),
                stress_max_component_GPa=float(np.abs(np.asarray(a['stress_tension_positive_GPa'])-b['stress_tension_positive_GPa']).max()))
        for level in [left, right]:
            relative[level] = (results[level+'__coupled6']['prediction']['energy_total_eV']
                               - results[level+'__cubic']['prediction']['energy_total_eV']) / 40
        delta = abs(relative[left]-relative[right])
        checks[left+'__'+right] = dict(sentinels=values, relative_energy_eV_per_atom=relative,
            relative_energy_change_eV_per_atom=delta,
            passed=all(value <= LIMITS[field] for row in values.values() for field, value in row.items())
                   and delta <= LIMITS['relative_energy_eV_per_atom'])
    return checks


def contract(protocol):
    if (protocol['parent_job_keys'] != KEYS[:10]
            or [j['key'] for j in protocol['jobs']] != KEYS[10:]
            or protocol['pair_checks'] != PAIRS or protocol['required_final_pairs'] != REQUIRED):
        raise ValueError('Original ten plus two new cases and all comparisons are mandatory')
    if protocol['thresholds'] != LIMITS or protocol['runtime'] != RUNTIME:
        raise ValueError('Original thresholds or registered runtime changed')
    for job in protocol['jobs']:
        if job['level'] != dict(name='cut2_k5', ecutwfc_Ry=95, ecutrho_Ry=1140, kmesh=[5,5,5]):
            raise ValueError('Only the explicit k5 extension is registered')


def libraries():
    import qe_distortion_convergence as core
    import continue_qe_distortion_convergence as original
    return core, original


def parent_sources():
    core, _ = libraries()
    if sha(PARENT/'protocol.json') != PARENT_SHA:
        raise ValueError('Original convergence protocol changed')
    p = read(PARENT/'protocol.json')
    if [j['key'] for j in p['jobs'][SYSTEM]] != KEYS[:10] or p['thresholds'] != LIMITS:
        raise ValueError('Original Sr scope changed')
    for name, digest in p['scripts_sha256'].items():
        if sha(ROOT/'experimental/.original'/name) != digest: raise ValueError('Original source changed: '+name)
    for name, filename in [('path_protocol','protocol.json'), ('path_structures','structures.json')]:
        if sha(core.PATHS/filename) != p['source_hashes'][name]: raise ValueError('Distortion source changed')
    if sha(core.QE/'bin/pw.x') != p['qe_binary_sha256']: raise ValueError('QE executable changed')
    if sha(core.PSEUDO/'prepared_manifest.json') != p['source_hashes']['pseudopotentials']:
        raise ValueError('Pseudopotential manifest changed')
    for row in read(core.PSEUDO/'prepared_manifest.json')['selected']['PBEsol'].values():
        if sha(ROOT/row['path']) != row['sha256']: raise ValueError('PBEsol pseudopotential changed')
    return p


def prepared_inputs():
    from ase.io import read as ase_read
    p = parent_sources()
    if sha(PREP/'prepared.json') != PREP_SHA: raise ValueError('Input preflight changed')
    prepared = read(PREP/'prepared.json'); jobs = {j['key']:j for j in p['jobs'][SYSTEM]}
    checked = []
    for row in prepared['inputs']:
        job = row['job']; source = PARENT/SYSTEM/row['parent_case']; dest = OUT/SYSTEM/job['key']
        old = (source/'input.in').read_text(); path = PREP/(job['key']+'.in')
        if sha(source/'input.in') != jobs[row['parent_case']]['input_sha256']:
            raise ValueError('Original input changed')
        text = adapted_input(old, source, dest)
        if text != path.read_text() or sha(path) != row['input_sha256'] or sha(path) != job['input_sha256']:
            raise ValueError('Prepared extension input differs')
        a, b = [ase_read(io.StringIO(t), format='espresso-in') for t in [old, text]]
        for x, y in [(a.numbers,b.numbers),(a.positions,b.positions),(a.cell.array,b.cell.array),
                     (a.get_initial_magnetic_moments(),b.get_initial_magnetic_moments())]:
            np.testing.assert_array_equal(x,y)
        if len(b) != 40: raise ValueError('Full forty-atom reference required')
        checked.append(dict(key=job['key'], input_sha256=sha(path), nat=40,
                            identical_geometry_and_initial_moments=True))
    return prepared, checked


def memory_available_GiB():
    values = dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    return int(values['MemAvailable'].split()[0]) / 1024**2


def verify(protocol):
    contract(protocol); parent_sources()
    if sha(PREP/'prepared.json') != protocol['prepared_sha256'] or sha(PREFLIGHT/'completed.json') != protocol['preflight_sha256']:
        raise ValueError('Preflight evidence changed')
    for name, digest in protocol['sources_sha256'].items():
        if sha(ROOT/'experimental/.original'/name) != digest: raise ValueError('Extension source changed: '+name)
    for job in protocol['jobs']:
        if sha(OUT/SYSTEM/job['key']/'input.in') != job['input_sha256']:
            raise ValueError('Registered extension input changed')


def preflight():
    import audit_sr_final_kmesh_pair_20261119 as partial
    if PREFLIGHT.exists(): raise FileExistsError('Preflight already exists')
    prepared, inputs = prepared_inputs()
    archive = ROOT/'results/qe_Sr_final_kmesh_partial_audit_20261119.zip'
    if sha(archive) != PARTIAL_SHA: raise ValueError('Original failed-pair archive changed')
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read('manifest.json')); raw = {n:z.read(n) for n in manifest}
        if z.testzip() is not None or any(hashlib.sha256(raw[n]).hexdigest()!=h for n,h in manifest.items()):
            raise ValueError('Partial-pair archive changed')
    partial_result = partial.verify(raw)
    process = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(ROOT/'experimental/.original'),
                              '-p', 'test_sr_kmesh_extension_20261119.py', '-v'], cwd=ROOT, capture_output=True, text=True)
    if process.returncode: raise RuntimeError(process.stdout+process.stderr)
    PREFLIGHT.mkdir()
    (PREFLIGHT/'test_log.txt').write_text(process.stdout+process.stderr)
    dump(PREFLIGHT/'completed.json', dict(at_utc=now(), passed=True, SCFs_launched=0,
        tests_returncode=process.returncode, tests_log_sha256=sha(PREFLIGHT/'test_log.txt'),
        sources_sha256={n:sha(ROOT/'experimental/.original'/n) for n in SOURCES}, prepared_sha256=PREP_SHA,
        input_checks=inputs, original_partial_failure=partial_result,
        scope='Real input roundtrip, raw XML failure replay and synthetic acceptance/process/input tests only.'))
    print(json.dumps(dict(passed=True, inputs=2, SCFs_launched=0, receipt_sha256=sha(PREFLIGHT/'completed.json'))))


def register():
    if OUT.exists(): raise FileExistsError('Extension already registered')
    prepared, _ = prepared_inputs(); evidence = read(PREFLIGHT/'completed.json')
    if not evidence['passed'] or evidence['tests_returncode'] != 0 or evidence['SCFs_launched'] != 0:
        raise ValueError('Successful input and gate preflight required')
    for name, digest in evidence['sources_sha256'].items():
        if sha(ROOT/'experimental/.original'/name) != digest: raise ValueError('Preflight source changed')
    if sha(PREFLIGHT/'test_log.txt') != evidence['tests_log_sha256']: raise ValueError('Test evidence changed')
    launch = read(PARENT/'launch.json'); raw_handle = launch.get('workers',launch)[SYSTEM]
    parent_handle = live_identity(raw_handle['pid'], raw_handle['command'])
    # Registration is intentionally explicit about the still-running original producer.
    p = parent_sources()
    protocol = dict(at_utc=now(), system=SYSTEM, parent=str(PARENT.relative_to(ROOT)),
        parent_protocol_sha256=PARENT_SHA, parent_job_keys=KEYS[:10], parent_worker=parent_handle,
        jobs=[row['job'] for row in prepared['inputs']], profile=p['profiles'][SYSTEM],
        pair_checks=PAIRS, required_final_pairs=REQUIRED, thresholds=LIMITS, runtime=RUNTIME,
        prepared_sha256=PREP_SHA, preflight_sha256=sha(PREFLIGHT/'completed.json'),
        sources_sha256=evidence['sources_sha256'], original_failed_pair_archive_sha256=PARTIAL_SHA,
        scope='All ten original Sr SCFs plus two k5 SCFs; original failed comparisons retained. New SCFs are independent and may run while the original producer finishes. Final acceptance requires all twelve outputs, both sentinels, relative energy, and original magnetic checks.',
        downstream='No automatic distortion-grid, relaxed-reference, or phonon launch. A verified extension requires explicit downstream adaptation.',
        failure_policy='Retain incomplete and failed attempts. No automatic restart, omitted case, relaxed threshold or missing-case acceptance.')
    contract(protocol); OUT.mkdir(); (OUT/SYSTEM).mkdir()
    for job in protocol['jobs']:
        dest = OUT/SYSTEM/job['key']; dest.mkdir(); (dest/'scratch').mkdir()
        (dest/'input.in').write_bytes((PREP/(job['key']+'.in')).read_bytes())
    dump(OUT/'protocol.json',protocol)
    print(json.dumps(dict(registered=True, original_cases=10, new_cases=2, protocol_sha256=sha(OUT/'protocol.json'))))


def decode_case(path, job):
    from ase.units import create_units
    _, original = libraries(); decoded = original.decode(path,job,SYSTEM)
    if not decoded['magnetic_audit']['passed']: raise ValueError('Converged magnetic pattern failed')
    text = path.read_text()
    if ('GPU acceleration is ACTIVE.' in text or not re.search(r'Number of MPI processes:\s+1\b',text)
            or not re.search(r'Threads/MPI process:\s+8\b',text)):
        raise ValueError('Original one-rank/eight-thread CPU layout changed')
    xml = path.parent/'scratch/reference.save/data-file-schema.xml'
    tree = ET.parse(xml).getroot(); out = tree.find('output'); conv = out.find('convergence_info/scf_conv')
    error = 2*float(conv.findtext('scf_error'))
    if tree.attrib.get('Units')!='Hartree atomic units' or conv.findtext('convergence_achieved').strip()!='true' or not np.isfinite(error) or not 0<=error<=1e-9:
        raise ValueError('XML does not meet the original SCF criterion')
    structure = out.find('atomic_structure'); atoms = structure.findall('atomic_positions/atom')
    if int(structure.attrib['nat'])!=40 or [int(a.attrib['index']) for a in atoms]!=list(range(1,41)):
        raise ValueError('XML atom identity changed')
    labels = (path.parent/'input.in').read_text().split('ATOMIC_POSITIONS angstrom\n')[1].splitlines()[:40]
    if [a.attrib['name'] for a in atoms]!=[line.split()[0] for line in labels]: raise ValueError('XML species order changed')
    np.testing.assert_allclose(np.array([np.fromstring(a.text,sep=' ') for a in atoms])*.529177210903,job['structure']['positions_A'],rtol=0,atol=1e-9)
    np.testing.assert_allclose(np.array([np.fromstring(a.text,sep=' ') for a in structure.findall('cell/*')])*.529177210903,job['structure']['cell_A'],rtol=0,atol=1e-9)
    u=create_units('2006')
    values=dict(energy_total_eV=float(out.findtext('total_energy/etot'))*u.Hartree,
        forces_eV_per_A=np.fromstring(out.findtext('forces'),sep=' ').reshape(40,3)*u.Hartree/u.Bohr,
        stress_tension_positive_GPa=-np.fromstring(out.findtext('stress'),sep=' ').reshape(3,3)*u.Hartree/u.Bohr**3/u.GPa)
    bounds=dict(energy_total_eV=.5e-8*u.Ry+2e-10,forces_eV_per_A=.5e-8*u.Ry/u.Bohr+1e-12,
                stress_tension_positive_GPa=.5e-8*u.Ry/u.Bohr**3/u.GPa+1e-10)
    for name,value in values.items():
        if not np.isfinite(value).all(): raise ValueError('Nonfinite XML E/F/S')
        np.testing.assert_allclose(value,decoded['prediction'][name],rtol=0,atol=bounds[name])
    decoded['XML_scf_error_Ry']=error
    decoded['XML_sha256']=sha(xml)
    return decoded


def original_results(protocol):
    if actual(protocol['parent_worker']): raise ValueError('Original producer is still live')
    p=parent_sources(); summary=read(PARENT/SYSTEM/'completed.json')
    if summary['protocol_sha256']!=PARENT_SHA or summary['SCFs']!=10:
        raise ValueError('Original ten-case completion missing or inconsistent')
    results={}; evidence={}
    for job in p['jobs'][SYSTEM]:
        key=job['key'];base=PARENT/SYSTEM/key; receipt=read(base/'completed.json')
        if (not receipt['passed'] or receipt['exit_code']!=0 or not receipt['magnetic_audit']['passed']
                or sha(base/'completed.json')!=summary['results_sha256'][key]
                or sha(base/'input.in')!=job['input_sha256']):
            raise ValueError('An original SCF failed or changed')
        path=(ROOT/receipt['output_path']).resolve()
        if not path.is_relative_to(ROOT) or sha(path)!=receipt['output_sha256']:
            raise ValueError('Original raw output changed')
        decoded=decode_case(path,job)
        if decoded['prediction']!=receipt['prediction']:
            raise ValueError('Original decoded E/F/S differs from its receipt')
        results[key]=dict(passed=True,**decoded)
        evidence[key]=dict(receipt=str((base/'completed.json').relative_to(ROOT)),
            receipt_sha256=sha(base/'completed.json'),output_path=receipt['output_path'],
            output_sha256=sha(path),XML_sha256=decoded['XML_sha256'])
    checks=compare(results,LEVELS[:5])
    if checks!=summary['checks'] or summary['numerically_converged']!=all(checks[k]['passed'] for k in ['cut1_k2__cut2_k2','cut2_k3__cut2_k4']):
        raise ValueError('Original full comparison result differs on replay')
    return results,evidence,summary


def new_results(protocol):
    results={}
    required={'input.in','pw.out','process.json','scratch/reference.save/data-file-schema.xml'}
    for job in protocol['jobs']:
        base=OUT/SYSTEM/job['key'];receipt=read(base/'completed.json')
        if (not receipt.get('passed') or receipt.get('exit_code')!=0
                or receipt.get('protocol_sha256')!=sha(OUT/'protocol.json')
                or set(receipt.get('artifacts_sha256',{}))!=required):
            raise ValueError('Complete successful new SCF evidence is required')
        if actual(read(base/'process.json')): raise ValueError('A new SCF producer is still live')
        for name,digest in receipt['artifacts_sha256'].items():
            if sha(base/name)!=digest: raise ValueError('New raw SCF evidence changed')
        decoded=decode_case(base/'pw.out',job)
        if decoded['prediction']!=receipt['prediction'] or decoded['magnetic_audit']!=receipt['magnetic_audit']:
            raise ValueError('New output differs on final replay')
        results[job['key']]=dict(passed=True,**decoded)
    return results


def worker():
    import fcntl,resource
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'completed.json').exists(): raise FileExistsError('Completed extension retained')
        protocol=read(OUT/'protocol.json'); verify(protocol); core,_=libraries()
        try:
            fresh={}
            for job in protocol['jobs']:
                verify(protocol);base=OUT/SYSTEM/job['key']
                if any((base/name).exists() for name in ['pw.out','completed.json','process.json']):
                    raise FileExistsError('Existing attempt retained; inspect actual process before recovery')
                while memory_available_GiB()<RUNTIME['minimum_available_RAM_GiB']:
                    dump(OUT/'status.json',dict(at_utc=now(),phase='waiting_for_available_memory',pid=os.getpid(),case=job['key']))
                    time.sleep(45)
                if os.environ.get('LD_PRELOAD'): raise ValueError('Unregistered preload environment')
                env=os.environ.copy();env.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
                env['PATH']=str(core.QE/'bin')+os.pathsep+env['PATH']
                command=[str(core.QE/'bin/pw.x'),'-in',str(base/'input.in')]; start=time.monotonic()
                dump(OUT/'status.json',dict(at_utc=now(),phase='SCF',pid=os.getpid(),case=job['key']))
                with (base/'pw.out').open('xb') as log:
                    child=subprocess.Popen(command,cwd=base,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                    handle=live_identity(child.pid,command);dump(base/'process.json',dict(**handle,worker_pid=os.getpid(),at_utc=now()))
                    code=child.wait()
                result=dict(exit_code=code,seconds=time.monotonic()-start,protocol_sha256=sha(OUT/'protocol.json'))
                try:
                    if code!=0: raise RuntimeError('QE returned '+str(code))
                    result.update(decode_case(base/'pw.out',job));result['passed']=True
                except Exception as exc:
                    result.update(passed=False,error=repr(exc))
                result['artifacts_sha256']={name:sha(base/name) for name in ['input.in','pw.out','process.json','scratch/reference.save/data-file-schema.xml'] if (base/name).exists()}
                dump(base/'completed.json',result)
                if not result['passed']: raise ValueError('New SCF failed; original attempt retained')
                fresh[job['key']]=result
            while actual(protocol['parent_worker']):
                dump(OUT/'status.json',dict(at_utc=now(),phase='waiting_for_original_ten_cases',pid=os.getpid()))
                time.sleep(45)
            verify(protocol);old,evidence,parent=original_results(protocol)
            fresh=new_results(protocol)
            results={**old,**fresh};checks=compare(results)
            accepted=all(checks[key]['passed'] for key in REQUIRED)
            dump(OUT/'completed.json',dict(at_utc=now(),system=SYSTEM,SCFs=12,new_SCFs=2,
                numerically_converged=accepted,checks=checks,required_final_pairs=REQUIRED,
                original_numerically_converged=parent['numerically_converged'],
                original_summary_sha256=sha(PARENT/SYSTEM/'completed.json'),original_case_evidence=evidence,
                new_receipts_sha256={key:sha(OUT/SYSTEM/key/'completed.json') for key in fresh},
                protocol_sha256=sha(OUT/'protocol.json'),
                selected_level='cut2_k5' if accepted else None,
                scope=protocol['scope'],downstream_started=False))
            dump(OUT/'status.json',dict(at_utc=now(),phase='complete' if accepted else 'parameter_convergence_failed',pid=os.getpid()))
        except Exception as exc:
            dump(OUT/'status.json',dict(at_utc=now(),phase='needs_diagnosis',pid=os.getpid(),error=repr(exc)))
            raise


def launch():
    if (OUT/'launch.json').exists(): raise FileExistsError('Already launched; inspect actual handle')
    protocol=read(OUT/'protocol.json');verify(protocol)
    if memory_available_GiB()<64 or len(os.sched_getaffinity(0))<8:
        raise ValueError('Insufficient visible resources for the one-worker extension')
    command=[sys.executable,str(Path(__file__).resolve()),'--worker']
    with (OUT/'worker.log').open('xb') as log:
        child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    handle=live_identity(child.pid,command)
    dump(OUT/'launch.json',dict(**handle,at_utc=now(),protocol_sha256=sha(OUT/'protocol.json')))
    print(json.dumps(handle))


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    for flag in ['preflight','register','launch','worker']:group.add_argument('--'+flag,action='store_true')
    args=parser.parse_args()
    if args.preflight:preflight()
    elif args.register:register()
    elif args.launch:launch()
    else:worker()
