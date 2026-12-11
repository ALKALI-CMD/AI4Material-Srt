"""Independently replay all 11 fixed-FFTW outputs from both completed archives.

No launcher is imported. Original failed native results remain unchanged.
The reusable XML/text/geometry decoder reads raw arrays, not success flags.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import re
import zipfile

from verify_native_strict_io_20261119 import decode, diff, SYSTEMS, EXPECTED
from qe_phonon_fftw_runtime_20261119 import require_complete_io_gate

ROOT=Path(__file__).resolve().parents[2]
BASE='results/qe_io_fftw_estimate_20261118'
AUDIT='results/qe_fftw_full_audit_20261119'
DEST=ROOT/'releases/numerical_runtime_20261118'
ARCHIVES={
    'qe_io_fftw_estimate_completed_20261119.zip':'230e49e8f940e4118ed26c2666bfc5df15f2a8fc0b2b75c810a552a84dfe6a78',
    'qe_fftw_full_audit_completed_20261119.zip':'8f7516d1b6459c9ad46450a490de6018988f530b2a3054a5411f99cf0302c606',
}
sha=lambda value:hashlib.sha256(value).hexdigest()


def main():
    content={};archives=[]
    for name,digest in ARCHIVES.items():
        path=ROOT/'artifacts/physical-study-20261117'/name
        assert sha(path.read_bytes())==digest
        with zipfile.ZipFile(path) as z:
            names=z.namelist();assert len(names)==len(set(names)) and z.testzip() is None
            manifest=json.loads(z.read('manifest.json'));assert set(names)==set(manifest)|{'manifest.json'}
            for member,h in manifest.items():
                data=z.read(member);assert sha(data)==h
                if member in content:assert content[member]==data
                content[member]=data
            archives.append(dict(path=str(path.relative_to(ROOT)),sha256=digest,members=len(names),manifest_members=len(manifest)))
    j=lambda n:json.loads(content[n])
    protocol=j(BASE+'/protocol.json');completed=j(BASE+'/completed.json');audit=j(AUDIT+'/completed.json')
    assert completed['protocol_sha256']==sha(content[BASE+'/protocol.json'])=='cf4990bb4b9c709bf8d6ffe4b115a8ccff18473342063a8c0f1a52a39fca6d16'
    assert audit['protocol_sha256']==sha(content[AUDIT+'/protocol.json'])=='50cc5b18cbc669fae214406954cbaf8fe783da03f4eb3ec73b94fe2db619be6e'
    assert len(protocol['cases'])==11 and {(c['system'],c['mode']) for c in protocol['cases']}==EXPECTED
    assert completed['cases']==completed['decoded_cases']==11
    assert protocol['absolute_IO_parity_limit']==1e-7
    assert protocol['initializer_branch_limits']==dict(energy_eV_per_atom=1e-6,forces_eV_per_A=1e-5,stress_GPa=1e-4)
    assert protocol['resources']==dict(CPU_workers=3,OMP_NUM_THREADS_per_SCF=1,MPI_ranks=1,GPUs=0)
    interposer='results/qe_fftw_plan_diagnostic_20261118_v2/trace.so'
    assert sha(content[interposer])=='0244b78be6b7d824929dc4e0c8a2ebc70b5dab5c97013089079b75a73bfbfbac'
    values={};normal={s:[] for s in SYSTEMS};rows=[]
    for case in protocol['cases']:
        system,mode=case['system'],case['mode'];folder=case['folder'];key=system+'__'+mode
        receipt_path=BASE+'/'+key+'_decoded.json';receipt=j(receipt_path)
        assert receipt['exit_code']==0 and receipt['passed_decode'] and not case['reused']
        assert receipt['case']==case
        assert sha(content[folder+'/input.in'])==case['input_sha256']
        for name,h in receipt['artifacts_sha256'].items():assert sha(content[folder+'/'+name])==h
        assert audit['source_receipts'][key]==dict(path=receipt_path,sha256=sha(content[receipt_path]))
        inp=content[folder+'/input.in'].decode();raw=content[folder+'/pw.out'].decode()
        normal[system].append(re.sub(r'(?m)^\s*(?:outdir|disk_io|startingwfc)\s*=.*$','',inp))
        record=decode(inp,raw,content[folder+'/scratch/reference.save/data-file-schema.xml'],system,mode)
        pred=record['prediction'];expected=dict(receipt['decoded']['prediction'])
        if system!='CsPbI3_black':
            mag=receipt['decoded']['magnetic_audit'];assert mag['passed'] and mag['requested_pattern']=={'SrMnO3':'G-AFM','LaMnO3':'A-AFM-z'}[system]
            expected.update({k:mag[k] for k in ['hubbard_3d_moment_muB','total_magnetization_muB']})
            assert record['scf_error_Ry']==receipt['decoded']['strict_initializer_audit']['residual_Ry']
        assert all(v==0 for v in diff(pred,expected).values())
        independently=audit['audits'][key]
        assert all(v==0 for v in diff(pred,independently['prediction']).values())
        assert record['iterations']==independently['iterations'] and record['scf_error_Ry']==independently['scf_error_Ry']
        plans=[json.loads(line) for line in content[folder+'/plans.jsonl'].decode().splitlines()]
        assert plans and all(v['original_flags']==0 and v['used_flags']==64 for v in plans)
        canonical=[{k:v for k,v in row.items() if k not in ['in_alignment_mod64','out_alignment_mod64']} for row in plans]
        plan_sha=sha(json.dumps(canonical,sort_keys=True).encode())
        assert plan_sha==independently['normalized_plan_sequence_sha256']
        assert sha(content[folder+'/plans.jsonl'])==independently['trace_sha256']
        assert len(plans)==independently['outer_plans']
        values[(system,mode)]=pred;rows.append(dict(system=system,mode=mode,**record,outer_plans=len(plans),normalized_plan_sequence_sha256=plan_sha))
    assert all(len(set(items))==1 for items in normal.values())
    comparisons=[];branches=[]
    for system in SYSTEMS:
        for mode in ['low_repeat','minimal']:
            delta=diff(values[(system,'low')],values[(system,mode)])
            comparisons.append(dict(system=system,left='low',right=mode,available=True,differences=delta,passed=all(v<=1e-7 for v in delta.values())))
        if system!='CsPbI3_black':
            delta=diff(values[(system,'low')],values[(system,'random_control')]);en=delta['energy_total_eV']/10
            branches.append(dict(system=system,available=True,differences=delta,energy_per_atom_eV=en,
                                 passed=en<=1e-6 and delta['forces_eV_per_A']<=1e-5 and delta['stress_tension_positive_GPa']<=1e-4))
    assert comparisons==completed['comparisons']==audit['comparisons']
    assert branches==completed['initializer_branch_checks']==audit['initializer_branch_checks']
    assert all(c['passed'] for c in comparisons+branches) and require_complete_io_gate(completed,audit)
    sequences={s:len({row['normalized_plan_sequence_sha256'] for row in rows if row['system']==s}) for s in SYSTEMS}
    assert sequences==audit['distinct_normalized_plan_sequences_by_system']
    terminal=json.loads((DEST/'FFTW_full_terminal_verified.json').read_text())
    assert not any(s['live'] for s in terminal['states'].values())
    assert terminal['panel_completed_sha256']==sha(content[BASE+'/completed.json'])
    assert terminal['audit_completed_sha256']==sha(content[AUDIT+'/completed.json'])
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),archives=archives,all_11_raw_outputs_replayed=True,
        normalized_inputs_equal=True,protocol_sha256=completed['protocol_sha256'],audit_protocol_sha256=audit['protocol_sha256'],
        verifier_sha256=sha(Path(__file__).read_bytes()),decoder_sha256=sha((ROOT/'experimental/utilities/verify_native_strict_io.py').read_bytes()),
        cases=rows,comparisons=comparisons,initializer_branch_checks=branches,distinct_plan_sequences=sequences,
        complete_numerical_io_gate_passed=True,production_dispatched=False,physical_convergence_completed=False,
        scope='All eleven new one-thread CPU fixture SCFs independently replayed. Six same-initializer I/O pairs have exact stored E/F/S equality. Two random controls pass separately specified branch thresholds. No large-cell phonon, parallel-runtime transfer, cross-hardware or physical convergence claim.')
    for output,source in [('FFTW_full_completed.json',BASE+'/completed.json'),('FFTW_full_audit_completed.json',AUDIT+'/completed.json')]:
        (DEST/output).write_bytes(content[source])
    (DEST/'FFTW_full_verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(cases=len(rows),archives=archives,IO_passed=6,branches_passed=2,numerical_gate_passed=True,
        solver=[{k:c[k] for k in ['system','mode','iterations','scf_error_Ry']} for c in rows])))


if __name__=='__main__':main()
