"""Run the complete two-model / three-material file-interface validation."""
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np
from ase.io import read

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'results/structure_file_cli_validation_20261119'
read_json=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def dump(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
    OUT.mkdir(exist_ok=False)
    sources={str(p.relative_to(HERE)):sha(p) for p in HERE.rglob('*')
             if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts}
    with zipfile.ZipFile(OUT/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in sources:z.write(HERE/name,name)
    models={'mace-mp':ROOT/'.model-assets/attribution_mace_mp0_20231210.model',
            'chgnet':ROOT/'.venv-gpu/lib/python3.12/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar'}
    plan=[dict(model=model,material=material) for model in models for material in ['SrMnO3','LaMnO3','CsPbI3']]
    dump(OUT/'protocol.json',dict(registered_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
          sources=sources,checkpoints={k:dict(path=str(v),sha256=sha(v)) for k,v in models.items()},
          cases=plan,levels=[33,65],original_MACE_replay_max_abs_eV=1e-8,
          scope='File-interface validation only; no training or physical-reference approval.'))
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                                     OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                                     MPLCONFIGDIR=str(ROOT/'.cache/structure_file_tool/matplotlib'),
                                     XDG_CACHE_HOME=str(ROOT/'.cache/structure_file_tool'),
                                     TMPDIR=str(ROOT/'tmp/structure_file_tool'))
    Path(env['TMPDIR']).mkdir(parents=True,exist_ok=True)
    reference=read_json(HERE/'examples/original_mace_reference.json')
    rows=[]
    for item in plan:
        name=item['model']+'__'+item['material'];dest=OUT/name
        while True:
            free=float(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
            big=[]
            for proc in Path('/proc').iterdir():
                if not proc.name.isdigit():continue
                try:cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
                except (OSError,UnicodeError):continue
                if 'npt_heating_cooling.py' in cmd and '--tier size_check' in cmd:big.append(int(proc.name))
            if free>=60000 and not big:break
            dump(OUT/'status.json',dict(phase='waiting_for_memory',case=name,free_MiB=free,large_MD_pids=big))
            time.sleep(20)
        argv=[sys.executable,str(HERE/'attribute_structure.py'),'--structure',str(HERE/'examples'/(item['material']+'.extxyz')),
              '--model',item['model'],'--checkpoint',str(models[item['model']]),'--device','cuda',
              '--steps','33','65','--out',str(dest)]
        with (OUT/(name+'.log')).open('w') as log:
            proc=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,env=env)
            stat=Path(f'/proc/{proc.pid}/stat').read_text().rsplit(')',1)[1].split()
            dump(OUT/'status.json',dict(phase='running',case=name,pid=proc.pid,start_ticks=int(stat[19]),argv=argv))
            code=proc.wait()
        row=dict(**item,return_code=code)
        if code in [0,3] and (dest/'completed.json').exists():
            data=read_json(dest/'result.json');r=data['result']
            exported=read(dest/'attributed_structure.extxyz')
            allocation=exported.arrays['message_endpoint_allocation_eV']
            # extxyz's default decimal text formatting is assessed at its printed precision.
            row['export_allocation_max_rounding_eV']=float(np.max(abs(allocation-r['endpoint_allocation_eV'])))
            row['allocation_sum_minus_edge_sum_eV']=float(np.sum(r['endpoint_allocation_eV'])-np.sum(r['attribution_eV']))
            with (dest/'edges.csv').open(encoding='utf-8-sig') as f:table=list(csv.DictReader(f))
            assert len(table)==len(r['keys'])
            for i,t in enumerate(table):
                edge=r['ranking_edge_ids'][i]
                assert int(t['edge_id'])==edge
                assert float(t['signed_attribution_eV'])==r['attribution_eV'][edge]
                assert float(t['distance_A'])==r['distances_A'][edge]
            row['CSV_full_roundtrip_passed']=True
            row['numerical_check']=r['numerical_check']
            if item['model']=='mace-mp':
                old=reference[item['material']];level=r['levels'][0]
                assert r['keys']==old['keys']
                differences=dict(attribution=float(np.max(abs(np.asarray(level['attribution_eV'])-old['attribution']))),
                                 full_energy=abs(level['energy_full_eV']-old['energy_full']),
                                 closed_energy=abs(level['energy_closed_eV']-old['energy_closed']))
                row['original_33_point_replay_differences_eV']=differences
                row['original_replay_passed']=all(v<=1e-8 for v in differences.values())
        rows.append(row);dump(OUT/'partial.json',rows)
    dump(OUT/'completed.json',dict(cases=rows,source_snapshot_sha256=sha(OUT/'source_snapshot.zip'),
                                  protocol_sha256=sha(OUT/'protocol.json'),
                                  finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))


if __name__=='__main__':main()
