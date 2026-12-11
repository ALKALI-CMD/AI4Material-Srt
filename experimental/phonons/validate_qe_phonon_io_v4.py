"""Separate I/O validation using converged denser magnetic fixtures.

Reuse immutable successful low/repeat/minimal Cs calculations and the successful
Sr k2 low-mode diagnostic. Run the missing parity controls from scratch.
Never dispatch production or rewrite the failed v1-v3 protocols.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import numpy as np
import qe_matched_phonons as workflow
import qe_identity_reference as ref
import qe_relaxed_references as relaxed
import qe_distortion_convergence as original
from validate_qe_phonon_io_v3 import magnetic_fixture

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/qe_phonon_io_preflight_v4_20261118'
GRID = ROOT/'results/qe_distortion_grid_20261117/protocol.json'
SR = ROOT/'results/sr_io_kmesh_diagnostic_20261118'
MODES = ['low','low_repeat','minimal']


def inputs(system, mode, base):
    grid = workflow.read(GRID)
    job = next(j for j in grid['jobs'][system] if len(j['aliases']) == 4)
    full = ref.from_record(dict(job['structure'],initial_magnetic_moments_muB=job['initial_magnetic_moments_muB']))
    atoms = magnetic_fixture(full, system); profile = grid['profiles'][system]
    metadata = workflow.read(original.PSEUDO/f"SSSP_1.3.0_{profile['functional']}_efficiency.json")
    magnetic = system != 'CsPbI3_black'
    level = dict(ecutwfc_Ry=65 if magnetic else 40, ecutrho_Ry=780 if magnetic else 320, kmesh=[2 if magnetic else 1]*3)
    if mode == 'minimal':
        text, identity, _ = workflow.make_force_input(atoms,profile,level,base,metadata,original.PSEUDO)
    else:
        text, identity, _ = ref.make_input(atoms,profile,level,base,metadata,original.PSEUDO,'scf')
    if magnetic:
        previous = text
        assert text.count('electron_maxstep = 200') == 1 and text.count('mixing_beta      = 0.2') == 1
        text = text.replace('electron_maxstep = 200','electron_maxstep = 600').replace('mixing_beta      = 0.2','mixing_beta      = 0.05')
        assert text.replace('electron_maxstep = 600','electron_maxstep = 200').replace('mixing_beta      = 0.05','mixing_beta      = 0.2') == previous
    return atoms, profile, text, identity, level


def decode(base, atoms, profile, identity):
    return relaxed.decode_reference(base/'pw.out',base/'scratch/reference.save/data-file-schema.xml',identity,profile,atoms,False)


def artifacts(base):
    return {name:workflow.sha(base/name) for name in ['input.in','pw.out','scratch/reference.save/data-file-schema.xml']}


def require_sr_success():
    result = workflow.read(SR/'solver_outcome.json')
    assert result['exit_code'] == 0 and result['electronic_convergence_reported']
    assert result['output_sha256'] == workflow.sha(SR/'pw.out')
    process = workflow.read(SR/'process.json')
    proc = Path('/proc')/str(process['pid'])
    if proc.exists() and (proc/'cmdline').read_bytes(): raise RuntimeError('Diagnostic PID is still live')
    atoms, profile, text, identity, _ = inputs('SrMnO3','low',SR)
    assert (SR/'input.in').read_text() == text
    return decode(SR,atoms,profile,identity)


def register():
    sr = require_sr_success()
    OUT.mkdir(exist_ok=False)
    workflow.dump(OUT/'sr_diagnostic_decode.json',dict(decoded=sr,artifacts_sha256=artifacts(SR),solver_outcome_sha256=workflow.sha(SR/'solver_outcome.json')))
    cases = []
    for system in ['CsPbI3_black','SrMnO3','LaMnO3']:
        for mode in MODES:
            reuse = system == 'CsPbI3_black' or (system == 'SrMnO3' and mode == 'low')
            if system == 'CsPbI3_black': base = ROOT/'results/qe_phonon_io_preflight_v3_20261117'/system/mode
            elif reuse: base = SR
            else: base = OUT/system/mode
            atoms, profile, text, identity, level = inputs(system,mode,base)
            if reuse:
                assert (base/'input.in').read_text() == text
                if system == 'CsPbI3_black':
                    saved = workflow.read(base/'completed.json'); assert saved['passed']
                    assert saved['artifacts_sha256'] == artifacts(base)
                decoded = decode(base,atoms,profile,identity)
                evidence = artifacts(base)
            else:
                base.mkdir(parents=True,exist_ok=False);(base/'scratch').mkdir();(base/'input.in').write_text(text)
                evidence = None
            cases.append(dict(system=system,mode=mode,base=str(base.relative_to(ROOT)),reuse=reuse,
                              input_sha256=workflow.sha(base/'input.in'),reused_artifacts_sha256=evidence,level=level))
    sources = ['validate_qe_phonon_io_v4.py','validate_qe_phonon_io_v3.py','qe_matched_phonons.py',
               'qe_identity_reference.py','qe_relaxed_references.py','qe_reference_io.py','qe_distortion_convergence.py']
    workflow.dump(OUT/'protocol.json',dict(at_utc=workflow.now(),cases=cases,grid_protocol_sha256=workflow.sha(GRID),
          source_sha256={name:workflow.sha(Path(__file__).with_name(name)) for name in sources},
          sr_diagnostic_decode_sha256=workflow.sha(OUT/'sr_diagnostic_decode.json'),
          absolute_parity_limit=1e-7,threads=1,mpi_ranks=1,
          changes_from_v3='Magnetic I/O fixtures use k2, mixing_beta0.05 and 600 electronic iterations. conv_thr remains 1e-10 Ry. Cs fixture unchanged.',
          purpose='Serialization test only. Independent decode requires electronic convergence, expected spin identity, and XML/text/ASE E/F/S agreement. Same-mode and cross-I/O magnetic/E/F/S differences must all be <=1e-7.',
          scope='No production input replacement, geometry/cutoff/kmesh convergence, independent equilibrium, or phonon claim. Prior failures retained. No automatic production dispatch.'))
    print(json.dumps(dict(registered=True,new_SCFs=sum(not c['reuse'] for c in cases),
                         sr_magnetic_audit=sr['magnetic_audit'],protocol_sha256=workflow.sha(OUT/'protocol.json'))))


def verify(protocol):
    assert workflow.sha(GRID) == protocol['grid_protocol_sha256']
    for name,digest in protocol['source_sha256'].items(): assert workflow.sha(Path(__file__).with_name(name)) == digest
    assert workflow.sha(OUT/'sr_diagnostic_decode.json') == protocol['sr_diagnostic_decode_sha256']
    for case in protocol['cases']:
        base = ROOT/case['base']; assert workflow.sha(base/'input.in') == case['input_sha256']
        if case['reuse']: assert artifacts(base) == case['reused_artifacts_sha256']


def run():
    protocol = workflow.read(OUT/'protocol.json');verify(protocol)
    decoded = {}; receipts = {}
    for case in protocol['cases']:
        base = ROOT/case['base']; system,mode = case['system'],case['mode']
        atoms,profile,text,identity,_ = inputs(system,mode,base)
        assert (base/'input.in').read_text() == text
        if not case['reuse']:
            if (base/'pw.out').exists(): raise FileExistsError('Existing partial case retained; no implicit restart')
            command = [str(original.QE/'bin/pw.x'),'-in',str(base/'input.in')]
            env = dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            workflow.dump(OUT/'status.json',dict(phase='running',system=system,mode=mode,pid=os.getpid(),at_utc=workflow.now()))
            with (base/'pw.out').open('xb') as log:
                child = subprocess.Popen(command,cwd=base,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                workflow.dump(base/'process.json',dict(pid=child.pid,command=command,worker_pid=os.getpid(),at_utc=workflow.now()))
                code = child.wait()
            assert code == 0, 'QE exited with '+str(code)
        result = decode(base,atoms,profile,identity)
        if mode == 'minimal' and list((base/'scratch').rglob('wfc*')): raise ValueError('Minimal mode saved wavefunctions')
        receipt = OUT/(system+'__'+mode+'_decoded.json')
        workflow.dump(receipt,dict(passed=True,reused=case['reuse'],base=case['base'],decoded=result,artifacts_sha256=artifacts(base)))
        decoded.setdefault(system,{})[mode]=result
        receipts[receipt.name]=workflow.sha(receipt)
    comparisons=[]
    for system,predictions in decoded.items():
        for right in ['low_repeat','minimal']:
            a,b=predictions['low'],predictions[right];differences={}
            for key in ['energy_total_eV','forces_eV_per_A','stress_tension_positive_GPa']:
                differences[key]=float(abs(np.asarray(a['prediction'][key])-np.asarray(b['prediction'][key])).max())
            if a['magnetic_audit']['applicable']:
                for key in ['hubbard_3d_moment_muB','total_magnetization_muB']:
                    differences[key]=float(abs(np.asarray(a['magnetic_audit'][key])-np.asarray(b['magnetic_audit'][key])).max())
            comparisons.append(dict(system=system,left='low',right=right,differences=differences,
                                    passed=all(x<=protocol['absolute_parity_limit'] for x in differences.values())))
    verify(protocol)
    result=dict(passed=all(c['passed'] for c in comparisons),comparisons=comparisons,case_receipts_sha256=receipts,
                protocol_sha256=workflow.sha(OUT/'protocol.json'),at_utc=workflow.now(),scope=protocol['scope'])
    workflow.dump(OUT/'completed.json',result)
    workflow.dump(OUT/'status.json',dict(phase='complete',passed=result['passed'],at_utc=workflow.now()))
    print(json.dumps(result),flush=True)


def launch():
    protocol=workflow.read(OUT/'protocol.json');verify(protocol)
    if (OUT/'launch.json').exists():raise FileExistsError('Already launched')
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as log:
        child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=child.pid,command=command,at_utc=workflow.now(),protocol_sha256=workflow.sha(OUT/'protocol.json'))
    workflow.dump(OUT/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true');group.add_argument('--run',action='store_true');group.add_argument('--launch',action='store_true')
    args=parser.parse_args()
    if args.register:register()
    elif args.launch:launch()
    else:run()
