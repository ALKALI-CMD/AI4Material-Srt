"""Read-only replay of the nine SCFs behind the v4 I/O gate."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import numpy as np
import validate_qe_phonon_io_v4 as io

SYSTEMS={'CsPbI3_black','SrMnO3','LaMnO3'}


def compare_controls(decoded, limit=1e-7):
    if set(decoded)!=SYSTEMS:raise ValueError('All three materials are required')
    results=[]
    for system in ['CsPbI3_black','SrMnO3','LaMnO3']:
        modes=decoded[system]
        if set(modes)!=set(io.MODES):raise ValueError('Missing low/repeat/minimal triple')
        for right in ['low_repeat','minimal']:
            a,b=modes['low'],modes[right];differences={}
            if a['magnetic_audit']['applicable']!=b['magnetic_audit']['applicable']:raise ValueError('Magnetic applicability changed')
            for key in ['energy_total_eV','forces_eV_per_A','stress_tension_positive_GPa']:
                x,y=np.asarray(a['prediction'][key]),np.asarray(b['prediction'][key])
                if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite or inconsistent prediction')
                differences[key]=float(abs(x-y).max())
            if a['magnetic_audit']['applicable']:
                if not a['magnetic_audit']['passed'] or not b['magnetic_audit']['passed']:raise ValueError('Magnetic identity gate failed')
                for key in ['hubbard_3d_moment_muB','total_magnetization_muB']:
                    x,y=np.asarray(a['magnetic_audit'][key]),np.asarray(b['magnetic_audit'][key])
                    if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Invalid magnetic record')
                    differences[key]=float(abs(x-y).max())
            results.append(dict(system=system,left='low',right=right,differences=differences,passed=all(v<=limit for v in differences.values())))
    return results


def replay():
    protocol=io.workflow.read(io.OUT/'protocol.json');io.verify(protocol)
    if protocol['absolute_parity_limit']!=1e-7 or protocol['threads']!=1 or protocol['mpi_ranks']!=1:
        raise ValueError('Registered I/O gate changed')
    end=io.workflow.read(io.OUT/'completed.json')
    if not end['passed'] or end['protocol_sha256']!=io.workflow.sha(io.OUT/'protocol.json'):
        raise ValueError('I/O gate did not pass')
    expected={(s,m) for s in SYSTEMS for m in io.MODES}
    if len(protocol['cases'])!=9 or {(c['system'],c['mode']) for c in protocol['cases']}!=expected:
        raise ValueError('I/O input coverage incomplete')
    names={s+'__'+m+'_decoded.json' for s,m in expected}
    if set(end['case_receipts_sha256'])!=names:raise ValueError('Nine decoded case receipts required')
    decoded={};evidence={}
    for case in protocol['cases']:
        system,mode=case['system'],case['mode'];base=io.ROOT/case['base']
        receipt_path=io.OUT/(system+'__'+mode+'_decoded.json')
        if io.workflow.sha(receipt_path)!=end['case_receipts_sha256'][receipt_path.name]:raise ValueError('Receipt changed')
        old=io.workflow.read(receipt_path)
        if not old['passed'] or old['base']!=case['base'] or old['artifacts_sha256']!=io.artifacts(base):raise ValueError('Raw I/O evidence changed')
        atoms,profile,text,identity,_=io.inputs(system,mode,base)
        if text!=(base/'input.in').read_text():raise ValueError('Input no longer matches registered settings')
        current=io.decode(base,atoms,profile,identity)
        if current!=old['decoded']:raise ValueError('Independent decode changed')
        decoded.setdefault(system,{})[mode]=current
        evidence[case['base']]=dict(receipt_sha256=io.workflow.sha(receipt_path),artifacts_sha256=io.artifacts(base))
    comparisons=compare_controls(decoded)
    if comparisons!=end['comparisons'] or not all(c['passed'] for c in comparisons):raise ValueError('Parity replay failed')
    return dict(passed=True,comparisons=comparisons,evidence=evidence,
                completion_sha256=io.workflow.sha(io.OUT/'completed.json'),protocol_sha256=io.workflow.sha(io.OUT/'protocol.json'),
                scope='Read-only raw input/XML/text/ASE and magnetic replay. Starts no SCF and changes no result file.')
