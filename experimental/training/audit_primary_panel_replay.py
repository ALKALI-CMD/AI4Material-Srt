"""Independently check every archived primary-panel prediction and repeat."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import collections
import datetime
import hashlib
import json
import math
import struct
import zipfile

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
BASE=ROOT/'results/primary_panel_replay_20261118'
OUT=ROOT/'results/primary_panel_replay_audit_20261118'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
jsonl=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
TASKS=['energy_eV_per_atom','forces_eV_per_A','stress_GPa','magnetic_muB']


def independent_score(row,scales):
    values=[]
    for task,scale in zip(TASKS[:3],['energy','forces','stress']):
        x,y=row['predicted'][task],row['target'][task]
        if x is None:assert y is None;continue
        assert len(x)==len(y)>0 and all(math.isfinite(v) for v in x+y)
        values.append(math.fsum((a-b)**2 for a,b in zip(x,y,strict=True))/len(x)/scales[scale]**2)
    result=math.fsum(values)
    assert math.isclose(result,row['normalized_efs_score'],rel_tol=1e-12,abs_tol=1e-12)
    return result


def compare(new,old,tol,score_tol):
    for name in ['frame_id','formula','material_id','n_atoms','labeled_magnetic_atom_indices','target']:
        assert new[name]==old[name],name
    differences={};passed=True;exact=True;bit_exact=True
    for task in TASKS:
        x,y=new['predicted'][task],old['predicted'][task]
        assert (x is None)==(y is None)
        if x is None:continue
        assert len(x)==len(y)>0 and all(math.isfinite(v) for v in x+y)
        differences[task]=max(abs(a-b) for a,b in zip(x,y,strict=True))
        passed=passed and all(abs(a-b)<=tol['atol']+tol['rtol']*abs(b) for a,b in zip(x,y,strict=True))
        exact=exact and x==y
        bit_exact=bit_exact and all(struct.pack('!d',a)==struct.pack('!d',b) for a,b in zip(x,y,strict=True))
    delta=abs(new['normalized_efs_score']-old['normalized_efs_score'])
    return dict(maximum_absolute_differences=differences,score_difference=delta,passed=passed and delta<=score_tol,
                components_and_score_exact=exact and new['normalized_efs_score']==old['normalized_efs_score'],
                serialized_component_bits_exact=bit_exact)


def main():
    assert not OUT.exists()
    p=read(BASE/'protocol.json');complete=read(BASE/'completed.json');root=BASE/'data_root'
    assert complete['protocol_sha256']==sha(BASE/'protocol.json') and complete['predictions']==840
    assert all(x['exit_code']==0 for x in complete['conditions'])
    assert sha(ROOT/'experimental/training/replay_primary_panel.py')==p['source_sha256']
    for n,h in p['extracted_sha256'].items():assert sha(root/n)==h
    references={};models={}
    for run in p['runs']:
        key=run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
        models[key]=run;path=root/'results/bounded_test_20261116'/(key+'.predictions.jsonl')
        d=read(root/'results/bounded_test_20261116'/(key+'.json'));assert sha(path)==d['predictions_sha256']
        references[key]=jsonl(path);assert len(references[key])==30
    assert len(models)==20
    expected_frames=[r['frame_id'] for r in jsonl(root/'data/mptrj/prepared/test.jsonl')]
    assert len(expected_frames)==len(set(expected_frames))==30
    files=[Path(__file__),ROOT/'experimental/training/replay_primary_panel.py',BASE/'protocol.json',BASE/'completed.json',BASE/'launch.json',root/'delivery.json',root/'manifest.json']
    results=[];series={};summary={}
    for mode in ['default','deterministic_chgnet']:
        folder=BASE/mode;done=read(folder/'completed.json');runtime=read(folder/'runtime.json')
        assert sha(folder/'runtime.json')==done['runtime_sha256']
        assert runtime['deterministic']==(mode=='deterministic_chgnet')
        assert done['predictions']==p['conditions'][mode]['predictions']
        wanted={key+f'__repeat{rep}' for key in models if mode=='default' or 'chgnet' in key for rep in range(p['conditions'][mode]['repeats'])}
        assert set(done['receipts_sha256'])==wanted
        files += [folder/'completed.json',folder/'runtime.json',BASE/(mode+'_launch.json')]
        for name in sorted(wanted):
            receipt=read(folder/(name+'.json'));assert sha(folder/(name+'.json'))==done['receipts_sha256'][name]
            path=folder/(name+'.jsonl');assert sha(path)==receipt['predictions_sha256']
            rows=jsonl(path);assert len(rows)==30 and [r['frame_id'] for r in rows]==expected_frames
            key=name.rsplit('__repeat',1)[0];assert receipt['run']==models[key]
            family='chgnet' if 'chgnet' in key else 'mace';tol=p['comparison_tolerances'][family]
            original=references[key];assert [r['frame_id'] for r in original]==expected_frames
            cases=[]
            for i,(new,old) in enumerate(zip(rows,original,strict=True)):
                independent_score(new,p['scales']);independent_score(old,p['scales'])
                check=compare(new,old,tol,p['score_absolute_tolerances'][family])
                declared=receipt['checks'][i]
                assert check['passed']==declared['historical_default_parity_passed']
                assert check['maximum_absolute_differences']==declared['maximum_absolute_differences']
                assert check['score_difference']==declared['score_difference']
                cases.append(dict(frame_id=new['frame_id'],**check))
            series[(mode,key,receipt['repeat'])]=rows
            results.append(dict(condition=mode,model=key,family=family,repeat=receipt['repeat'],cases=cases,
                                historical_parity_passed_frames=sum(c['passed'] for c in cases)))
            files += [path,folder/(name+'.json')]
    repeats=[]
    for key in models:
        if 'chgnet' not in key:continue
        first,second=series[('deterministic_chgnet',key,0)],series[('deterministic_chgnet',key,1)]
        receipt=read(BASE/'deterministic_chgnet'/(key+'__repeat1.json'))
        checks=[]
        for i,(a,b) in enumerate(zip(second,first,strict=True)):
            value=compare(a,b,p['comparison_tolerances']['chgnet'],p['score_absolute_tolerances']['chgnet'])
            assert value['components_and_score_exact']==receipt['checks'][i]['deterministic_repeat_exact']
            checks.append(dict(frame_id=a['frame_id'],**value))
        repeats.append(dict(model=key,cases=checks,all_exact=all(c['components_and_score_exact'] for c in checks),all_component_bits_exact=all(c['serialized_component_bits_exact'] for c in checks)))
    for mode in ['default','deterministic_chgnet']:
        summary[mode]={}
        for family in ['mace','chgnet']:
            rows=[c for result in results if result['condition']==mode and result['family']==family for c in result['cases']]
            if not rows:continue
            summary[mode][family]=dict(predictions=len(rows),historical_parity_passed=sum(r['passed'] for r in rows),historical_parity_failed=sum(not r['passed'] for r in rows),
                 maximum_absolute_differences={task:max((c['maximum_absolute_differences'].get(task,0.) for c in rows),default=0.) for task in TASKS},maximum_score_difference=max(c['score_difference'] for c in rows))
    assert sum(v['predictions'] for s in summary.values() for v in s.values())==840 and len(repeats)==4
    for key in models:files += [root/'results/bounded_test_20261116'/(key+'.json'),root/'results/bounded_test_20261116'/(key+'.predictions.jsonl')]
    files += [root/'results/bounded_test_20261116/protocol.json',root/'data/mptrj/prepared/test.jsonl']
    OUT.mkdir()
    audit=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=sha(BASE/'protocol.json'),summary=summary,
               model_results=results,deterministic_repeat_checks=repeats,deterministic_pairs=120,
               all_deterministic_pairs_exact=all(r['all_exact'] for r in repeats),all_deterministic_component_bits_exact=all(r['all_component_bits_exact'] for r in repeats),
               scope=p['scope'],interpretation='All 840 outputs are audited, including failures. Default comparisons and deterministic repeat checks answer different questions; a deterministic repeat pass does not reclassify historical-parity failures. All comparisons use the same 30 fixed structures, not 840 independent samples.')
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False));files.append(OUT/'audit.json')
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):n=str(f.relative_to(ROOT));z.write(f,n);manifest[n]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    receipt=dict(archive_sha256=sha(OUT/'evidence.zip'),files=len(manifest),summary=summary,deterministic_pairs=120,all_deterministic_pairs_exact=audit['all_deterministic_pairs_exact'])
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
