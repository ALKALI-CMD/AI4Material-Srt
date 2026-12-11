"""Audit completed strict CPU/GPU and eigensolver panels, retaining CG failures."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import diagnose_qe_tight18_20261118 as strict
import diagnose_qe_eigensolver_20261118_v2 as experiment
import audit_qe_first_tight_scf as xml
import audit_qe_initializer_pair_20261118 as traces

ROOT= strict.ROOT
OUT=ROOT/'results/qe_strict_solver_audit_20261118'
read,dump,sha,now=strict.read,strict.dump,strict.sha,strict.now


def main():
    assert not OUT.exists()
    a,b=read(strict.OUT/'completed.json'),read(experiment.OUT/'completed.json')
    strict.verify(read(strict.OUT/'protocol.json'));experiment.verify(read(experiment.OUT/'protocol.json'))
    assert a['decoded_new_cases']==4 and b['decoded_cases']==2
    values,failures={},{}
    files=[Path(__file__),Path(xml.__file__),Path(traces.__file__)]
    for base,end in [(strict.OUT,a),(experiment.OUT,b)]:
        files += [base/'protocol.json',base/'completed.json',base/'launch.json']
        assert end['protocol_sha256']==sha(base/'protocol.json')
        for name,digest in end['case_completion_sha256'].items():
            folder=base/name;done=read(folder/'completed.json')
            assert sha(folder/'completed.json')==digest
            for member,h in done['artifacts_sha256'].items():assert sha(folder/member)==h
            raw=(folder/'pw.out').read_text()
            assert 'JOB DONE.' in raw
            files += [folder/n for n in ['input.in','pw.out','process.json','completed.json','scratch/reference.save/data-file-schema.xml']]
            conv=ET.parse(folder/'scratch/reference.save/data-file-schema.xml').getroot().find('output/convergence_info/scf_conv')
            state=conv.find('convergence_achieved').text.strip()
            count=int(conv.find('n_scf_steps').text)
            if not done['passed_decode']:
                assert name in ['cg_atomic','cg_atomic_random'] and state=='false' and count==600
                assert 'convergence NOT achieved' in raw
                failures[name]=dict(electronic_convergence=False,iterations=count,exit_code=done['exit_code'],
                    residual_Ry=2*float(conv.find('scf_error').text),source_completion_sha256=digest,
                    accepted_for_comparisons=False)
                continue
            assert state=='true' and done['exit_code']==0
            prediction,solver=xml.decode_xml(folder/'scratch/reference.save/data-file-schema.xml')
            magnetic=traces.parse_magnetic_traces(raw)
            for group,expected in [(prediction,done['decoded']['prediction']),(magnetic,done['decoded']['magnetic_audit'])]:
                for key,value in group.items():np.testing.assert_allclose(value,expected[key],atol=1e-12,rtol=0)
            threshold=1e-16 if name=='CPU_atomic_1e-16' else 1e-18
            assert solver['scf_error_Ry']<=threshold and done['decoded']['magnetic_audit']['passed']
            initial=re.findall(r'^\s*Starting wfcs are\s+(\d+)\s+(.+)$',raw,re.M)
            assert len(initial)==1 and ('random' in initial[0][1])==('random' in name)
            values[name]=dict(prediction=prediction,magnetic=magnetic,solver=solver,initializer=initial,
                              source_completion_sha256=digest)
    references=read(strict.OUT/'protocol.json')['references']
    for name,relative in references.items():
        folder=ROOT/relative;done=read(folder/'completed.json')
        for member,h in done['artifacts_sha256'].items():assert sha(folder/member)==h
        prediction,solver=xml.decode_xml(folder/'scratch/reference.save/data-file-schema.xml')
        magnetic=traces.parse_magnetic_traces((folder/'pw.out').read_text())
        values[name]=dict(prediction=prediction,magnetic=magnetic,solver=solver)
        files += [folder/n for n in ['completed.json','pw.out','scratch/reference.save/data-file-schema.xml']]
    checks=[]
    for panel,end in [('strict',a),('eigensolver',b)]:
        for original in end['comparisons']:
            left,right=original['left'],original['right']
            if not original.get('available',True):
                assert left in failures or right in failures
                checks.append(dict(panel=panel,left=left,right=right,available=False));continue
            delta={key:float(np.max(np.abs(np.asarray(values[left][group][key])-np.asarray(values[right][group][key]))))
                   for group in ['prediction','magnetic'] for key in values[left][group]}
            for key,value in delta.items():np.testing.assert_allclose(value,original['differences'][key],atol=1e-12,rtol=0)
            passed=all(v<=1e-7 for v in delta.values());assert passed==original['passed']
            checks.append(dict(panel=panel,left=left,right=right,available=True,differences=delta,passed=passed))
    cross=[]
    for right in ['david4_atomic','david4_atomic_random']:
        left='CPU_atomic_1e-18'
        delta={key:float(np.max(np.abs(np.asarray(values[left][group][key])-np.asarray(values[right][group][key]))))
               for group in ['prediction','magnetic'] for key in values[left][group]}
        cross.append(dict(left=left,right=right,differences=delta,passed=all(v<=1e-7 for v in delta.values()),
                           selection='Post hoc diagnostic; not an additional preregistered acceptance gate'))
    OUT.mkdir()
    result=dict(at_utc=now(),new_cases=8,converged_new_cases=6,nonconverged_new_cases=2,failures=failures,
                comparisons=checks,post_hoc_CPU_david4_comparisons=cross,cases=values,
                original_absolute_limit=1e-7,scope='Independent XML and Hubbard-trace audit. '
                'CG nonconvergence after 600 iterations is retained. No parity threshold changes, '
                'production adoption, exact-DFT error or complete three-material I/O validation claim.')
    dump(OUT/'audit.json',result);files.append(OUT/'audit.json')
    with zipfile.ZipFile(OUT/'audit_evidence.zip','x',zipfile.ZIP_DEFLATED) as archive:
        manifest={}
        for path in dict.fromkeys(files):
            name=str(path.relative_to(ROOT));archive.write(path,name);manifest[name]=sha(path)
        archive.writestr('manifest.json',json.dumps(manifest,indent=2))
    print(json.dumps(dict(new_cases=8,converged=6,nonconverged=2,
                         passed_preregistered_comparisons=sum(c.get('passed',False) for c in checks),
                         CPU_david4=cross,archive_sha256=sha(OUT/'audit_evidence.zip'),files=len(manifest))))


if __name__=='__main__':main()
