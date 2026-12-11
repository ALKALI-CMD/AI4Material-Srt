"""Freeze registered recovery, completed SCF audit and observed live handles."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import zipfile

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
stamp=datetime.datetime.now(datetime.timezone.utc)
OUT=ROOT/'results'/('gpu_recovery_checkpoint_'+stamp.strftime('%Y%m%dT%H%M%SZ'))
OUT.mkdir(exist_ok=False)
sha=lambda data:hashlib.sha256(data).hexdigest()
files={}
def add(path):
    if path.is_file():files[str(path.relative_to(ROOT))]=path.read_bytes()

folders=[
 '.physics-packages/qe_gpu_toolchain_20261118_v2',
 '.physics-packages/qe_gpu_build_20261118',
 '.physics-packages/qe_gpu_build_20261118_v2',
 'results/qe_gpu_parity_20261118',
 'results/qe_gpu_parity_20261118_v2',
 'results/qe_initializer_precision_20261118',
 'results/lamno3_chgnet_double_refinement_20261118',
 'results/npt_observables_20261117',
]
observations=[]
for relative in folders:
    folder=ROOT/relative
    for name in ['protocol.json','launch.json','status.json','completed.json','downloads_receipt.json',
                 'external_archives_receipt.json','external_revisions_ready.json','original_source_sha256.json']:
        add(folder/name)
    add(folder/'logs/wannier90_git_fetch.log')
    for receipt in folder.glob('*_process.json'):add(receipt)
    if (folder/'launch.json').exists():
        receipt=json.loads((folder/'launch.json').read_text());pid=receipt['pid'];proc=Path('/proc')/str(pid)
        try:
            command=[v.decode() for v in (proc/'cmdline').read_bytes().split(b'\0') if v]
            state=(proc/'stat').read_text().split(') ',1)[1].split()[0]
            actual=dict(pid=pid,state=state,command=command,live=state!='Z' and command==receipt['command'])
        except FileNotFoundError:actual=dict(pid=pid,live=False,reason='missing_handle')
        observations.append(dict(folder=relative,actual=actual))
    for dirname in ['archives','downloads']:
        sub=folder/dirname
        if sub.exists():
            observations.append(dict(folder=str(sub.relative_to(ROOT)),files=[dict(name=f.name,bytes=f.stat().st_size)
                for f in sub.iterdir() if f.is_file()]))
    if 'qe_gpu_parity' in relative:
        for input_file in folder.glob('*/gpu_repeat*/input.in'):add(input_file)
    if relative.endswith('qe_initializer_precision_20261118'):
        for receipt in folder.glob('*/completed.json'):add(receipt)
    if relative.endswith('lamno3_chgnet_double_refinement_20261118'):
        for receipt in folder.glob('*/completed.json'):add(receipt)

for name in ['build_qe_gpu_75.py','build_qe_gpu_75_v2.py','prepare_qe_gpu_toolchain_v2.py',
             'validate_qe_gpu_parity_20261118.py','validate_qe_gpu_parity_20261118_v2.py',
             'audit_qe_initializer_pair_20261118.py',Path(__file__).name]:add(ROOT/'experimental/.original'/name)
for name in ['audit.json','audit_evidence.zip']:add(ROOT/'results/qe_initializer_pair_audit_20261118'/name)
for pid in [4120426,4067209,4067210,4082167,4064297,4064298,4064299]:
    proc=Path('/proc')/str(pid)
    try:
        actual=dict(pid=pid,state=(proc/'stat').read_text().split(') ',1)[1].split()[0],
                    command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode())
    except FileNotFoundError:actual=dict(pid=pid,reason='missing_handle')
    observations.append(actual)
snapshot=dict(at_utc=stamp.isoformat(),observations=observations,
    geometry_arrays_present=len(list((ROOT/'results/npt_observables_20261117').rglob('geometry_arrays.npz'))),
    scope='Live progress snapshot and immutable registrations, not a claim of completed GPU compilation, GPU parity, full DFT convergence, or NPT equilibration.')
(OUT/'snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n');add(OUT/'snapshot.json')
with zipfile.ZipFile(OUT/'checkpoint.zip','x',zipfile.ZIP_DEFLATED) as archive:
    for name,data in files.items():archive.writestr(name,data)
    archive.writestr('manifest.json',json.dumps({name:sha(data) for name,data in files.items()},indent=2))
print(json.dumps(dict(archive=str(OUT/'checkpoint.zip'),sha256=sha((OUT/'checkpoint.zip').read_bytes()),
                     members=len(files),observations=observations)))
