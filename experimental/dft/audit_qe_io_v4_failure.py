"""Independently replay the failed gate without weakening its verdict."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import hashlib,json,zipfile
import validate_qe_phonon_io_v4 as io
from qe_io_v4_replay import compare_controls
ROOT=io.ROOT;BASE=io.OUT;OUT=ROOT/'results/qe_io_v4_failure_audit_20261118'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
protocol=io.workflow.read(BASE/'protocol.json');end=io.workflow.read(BASE/'completed.json')
io.verify(protocol)
assert not end['passed'] and end['protocol_sha256']==sha(BASE/'protocol.json')
decoded={};files=[BASE/'protocol.json',BASE/'completed.json',BASE/'launch.json'];starts={}
for case in protocol['cases']:
    system,mode=case['system'],case['mode'];base=ROOT/case['base']
    receipt=BASE/(system+'__'+mode+'_decoded.json');old=io.workflow.read(receipt)
    assert sha(receipt)==end['case_receipts_sha256'][receipt.name]
    assert old['passed'] and old['artifacts_sha256']==io.artifacts(base)
    atoms,profile,text,identity,_=io.inputs(system,mode,base)
    assert text==(base/'input.in').read_text()
    current=io.decode(base,atoms,profile,identity);assert current==old['decoded']
    decoded.setdefault(system,{})[mode]=current
    starts[system+'__'+mode]=[line.strip() for line in (base/'pw.out').read_text().splitlines() if 'Starting wfcs' in line]
    files += [receipt]+[base/name for name in old['artifacts_sha256']]
comparisons=compare_controls(decoded)
assert comparisons==end['comparisons'] and not all(c['passed'] for c in comparisons)
OUT.mkdir(exist_ok=False)
result=dict(completion_sha256=sha(BASE/'completed.json'),replayed_cases=9,comparisons=comparisons,initialization_lines=starts,
            finding='Same-mode repeat also fails for magnetic fixtures, so cross-mode discrepancy alone does not isolate an I/O effect. Randomized atomic starting orbitals are reported in those raw outputs; causal attribution requires the separate controlled initializer study.',
            unchanged_parity_limit=1e-7,scope='All SCFs independently converged and passed magnetic/XML/text/ASE decode, but full parity remains failed. No production dispatch authorized by this result.')
(OUT/'audit.json').write_text(json.dumps(result,indent=2));files.append(OUT/'audit.json')
files=list(dict.fromkeys(files))
with zipfile.ZipFile(OUT/'failure_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
    for path in files:z.write(path,str(path.relative_to(ROOT)))
    z.writestr('manifest.json',json.dumps({str(p.relative_to(ROOT)):sha(p) for p in files},indent=2))
pending=ROOT/'results/model_matched_phonons_recovery_v2_20261118'
assert not (pending/'launch.json').exists() and not (pending/'completed.json').exists()
hold=dict(state='registered_but_not_launched',reason='Bound DFT dispatch v4 exited after failed I/O parity. No model GPU worker was launched.',
          failed_dispatch_status_sha256=sha(ROOT/'results/qe_matched_phonon_dispatch_v4_20261118/status.json'),
          source_protocol_sha256=sha(pending/'protocol.json'))
with (pending/'registration_hold.json').open('x') as stream:json.dump(hold,stream,indent=2)
print(json.dumps(dict(replayed_cases=9,parity_passed=False,archive_sha256=sha(OUT/'failure_evidence.zip'),model_panel=hold['state'])))
