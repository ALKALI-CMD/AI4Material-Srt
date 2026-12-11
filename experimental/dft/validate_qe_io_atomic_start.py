"""Separate fresh-start I/O control with deterministic atomic orbitals.

The v4 failure and its random-initialization variability remain preserved.
Reuse its unchanged decoder, triple comparisons and strict 1e-7 limits.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse,json,os,re,subprocess,sys
import numpy as np
import validate_qe_phonon_io_v4 as base

ROOT=base.ROOT
PREVIOUS=base.OUT
base.OUT=ROOT/'results/qe_io_atomic_start_20261118'
original_inputs=base.inputs
original_decode=base.decode


def inputs(system,mode,directory):
    atoms,profile,text,identity,level=original_inputs(system,mode,directory)
    if system!='CsPbI3_black':
        marker='&ELECTRONS\n';addition="   startingwfc      = 'atomic'\n"
        if text.count(marker)!=1 or 'startingwfc' in text:raise ValueError('Unexpected initializer field')
        old=text;text=text.replace(marker,marker+addition)
        assert text.replace(addition,'')==old
    return atoms,profile,text,identity,level


def decode(directory,atoms,profile,identity):
    result=original_decode(directory,atoms,profile,identity)
    if not result['magnetic_audit']['applicable']:return result
    text=(directory/'pw.out').read_text()
    starts=re.findall(r'^\s*Starting wfcs are\s+(\d+)\s+(.+)$',text,re.M)
    bands=re.findall(r'number of Kohn-Sham states\s*=\s*(\d+)',text)
    if len(starts)!=1 or not bands or 'random' in starts[0][1] or int(starts[0][0])<int(bands[0]):
        raise ValueError('Deterministic atomic starting-orbital condition not established')
    system='SrMnO3' if 38 in atoms.numbers else 'LaMnO3'
    prior=base.workflow.read(PREVIOUS/(system+'__low_decoded.json'))['decoded']
    differences={key:float(np.max(abs(np.asarray(result['prediction'][key])-np.asarray(prior['prediction'][key]))))
                 for key in ['energy_total_eV','forces_eV_per_A','stress_tension_positive_GPa']}
    # This additional initializer-branch check is distinct from (and looser than)
    # the unchanged 1e-7 same-initializer I/O parity test.
    if (differences['energy_total_eV']/len(atoms)>1e-6 or differences['forces_eV_per_A']>1e-5
            or differences['stress_tension_positive_GPa']>1e-4):
        raise ValueError('Atomic initialization reached a different E/F/S branch: '+str(differences))
    result['initializer_audit']=dict(starting_atomic_orbitals=int(starts[0][0]),bands=int(bands[0]),
                                    reported_start=starts[0][1],differences_from_prior_random_initializer=differences)
    return result


base.inputs=inputs
base.decode=decode


def register():
    end=base.workflow.read(PREVIOUS/'completed.json')
    assert not end['passed']
    oldlaunch=base.workflow.read(PREVIOUS/'launch.json')
    if (Path('/proc')/str(oldlaunch['pid'])/'cmdline').exists():raise RuntimeError('Inspect prior actual process before replacement')
    base.OUT.mkdir(exist_ok=False)
    proof=base.workflow.read(PREVIOUS/'sr_diagnostic_decode.json')
    base.workflow.dump(base.OUT/'sr_diagnostic_decode.json',proof)
    cases=[]
    for system in ['CsPbI3_black','SrMnO3','LaMnO3']:
        for mode in base.MODES:
            reuse=system=='CsPbI3_black'
            directory=ROOT/'results/qe_phonon_io_preflight_v3_20261117'/system/mode if reuse else base.OUT/system/mode
            atoms,profile,text,identity,level=inputs(system,mode,directory)
            if reuse:
                assert text==(directory/'input.in').read_text()
                original_decode(directory,atoms,profile,identity)
                evidence=base.artifacts(directory)
            else:
                directory.mkdir(parents=True,exist_ok=False);(directory/'scratch').mkdir()
                (directory/'input.in').write_text(text);evidence=None
            cases.append(dict(system=system,mode=mode,base=str(directory.relative_to(ROOT)),reuse=reuse,
                input_sha256=base.workflow.sha(directory/'input.in'),reused_artifacts_sha256=evidence,level=level))
    prior_protocol=base.workflow.read(PREVIOUS/'protocol.json')
    names=list(prior_protocol['source_sha256'])+[Path(__file__).name]
    base.workflow.dump(base.OUT/'protocol.json',dict(at_utc=base.workflow.now(),cases=cases,
        grid_protocol_sha256=base.workflow.sha(base.GRID),source_sha256={n:base.workflow.sha(Path(__file__).with_name(n)) for n in names},
        sr_diagnostic_decode_sha256=base.workflow.sha(base.OUT/'sr_diagnostic_decode.json'),
        prior_failed_completion_sha256=base.workflow.sha(PREVIOUS/'completed.json'),
        prior_decoded_sha256={s:base.workflow.sha(PREVIOUS/(s+'__low_decoded.json')) for s in ['SrMnO3','LaMnO3']},
        absolute_parity_limit=1e-7,threads=1,mpi_ranks=1,
        change='Only explicit startingwfc=atomic for the two magnetic fixtures; same atomic potential, from-scratch runs, geometry, k2, mixing0.05, 600 steps, SCF1e-10 and parity1e-7. No random augmentation permitted in printed initial-orbital record.',
        additional_branch_check='Relative to the prior random-start low run: E/atom<=1e-6 eV, max F<=1e-5 eV/A, max stress<=1e-4 GPa, plus unchanged signed magnetic identity checks. These are not replacements for I/O parity thresholds.',
        scope='Diagnose initializer variability separately from serialization. Preserve prior failure. No production dispatch or physical-accuracy claim.',
        documentation='https://www.quantum-espresso.org/Doc/INPUT_PW.html#startingwfc'))
    print(json.dumps(dict(registered=True,new_SCFs=6,protocol_sha256=base.workflow.sha(base.OUT/'protocol.json'))))


def verify_extra():
    protocol=base.workflow.read(base.OUT/'protocol.json');base.verify(protocol)
    assert base.workflow.sha(PREVIOUS/'completed.json')==protocol['prior_failed_completion_sha256']
    for system,digest in protocol['prior_decoded_sha256'].items():assert base.workflow.sha(PREVIOUS/(system+'__low_decoded.json'))==digest


def launch():
    verify_extra()
    if (base.OUT/'launch.json').exists():raise FileExistsError('Already launched')
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    with (base.OUT/'worker.log').open('xb') as log:
        child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=child.pid,command=command,at_utc=base.workflow.now(),protocol_sha256=base.workflow.sha(base.OUT/'protocol.json'))
    base.workflow.dump(base.OUT/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true');group.add_argument('--launch',action='store_true');group.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.register:register()
    elif args.launch:launch()
    else:verify_extra();base.run();verify_extra()
