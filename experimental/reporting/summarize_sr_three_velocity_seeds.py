"""Describe all three frozen-MACE Sr velocity cycles, without inferring convergence."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import datetime
import hashlib
import json
import zipfile
import numpy as np

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
MD=ROOT/'results/npt_heating_cooling_20261117'
AUDIT=ROOT/'results/npt_full_plan_audit_20261119'
OUT=ROOT/'results/npt_sr_three_velocity_summary_20261119'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
SEEDS=[37,73,109]


def summarize(rows):
    lookup={(r['velocity_seed'],r['case']['stage']['index']):r for r in rows}
    assert len(rows)==len(lookup)==21
    assert set(lookup)=={(s,i) for s in SEEDS for i in range(7)}
    counts={str(s):{k:sum(bool(lookup[s,i][k]) for i in range(7)) for k in ['numerical_audit_passed','preliminary_passed','all_six_mode_checks','both_passed']} for s in SEEDS}
    for s in SEEDS:
        counts[str(s)].update(production_frames=sum(lookup[s,i]['production_frames'] for i in range(7)),
            fully_valid_production_frames=sum(lookup[s,i]['fully_valid_production_frames'] for i in range(7)))
    stages=[]
    for i in range(7):
        selected=[lookup[s,i] for s in SEEDS];stage=selected[0]['case']['stage']
        assert all(r['case']['stage']==stage for r in selected)
        fields={}
        for field in selected[0]['statistics']:
            vals=[r['statistics'][field] for r in selected]
            if not all(v.get('available',False) for v in vals):
                fields[field]=dict(available_all_seeds=False);continue
            m=np.array([v['mean'] for v in vals])
            fields[field]=dict(available_all_seeds=True,means_by_seed=dict(zip(map(str,SEEDS),m.tolist())),
                mean_of_three_means=float(m.mean()),sample_SD_of_three_means=float(m.std(ddof=1)),
                maximum_pairwise_absolute_difference=float(m.max()-m.min()),
                adequate_time_conditions_by_seed={str(s):bool(v['adequate_effective_samples']) for s,v in zip(SEEDS,vals)})
        volume=fields['volume_A3_per_atom'];volume['range_percent_of_seed37_mean']=100*volume['maximum_pairwise_absolute_difference']/volume['means_by_seed']['37']
        stages.append(dict(stage=stage,fields=fields))
    return dict(seed_counts=counts,stage_comparisons=stages,
        maximum_volume_range_percent_of_seed37_mean=max(s['fields']['volume_A3_per_atom']['range_percent_of_seed37_mean'] for s in stages))


def main():
    assert not OUT.exists()
    protocol=read(AUDIT/'protocol.json');assert sha(AUDIT/'carried_rows.json')==protocol['carried_rows_sha256']
    md=read(MD/'protocol.json');assert sha(MD/'protocol.json')==protocol['dependencies_sha256'][str((MD/'protocol.json').relative_to(ROOT))]
    keys=['pilot__SrMnO3__frozen_mace__v37','velocity_replicates__SrMnO3__frozen_mace__v73','velocity_replicates__SrMnO3__frozen_mace__v109']
    jobs=[next(j for j in md['jobs'] if j['key']==k) for k in keys]
    ignore={'key','tier','velocity_seed'}
    assert all({k:v for k,v in j.items() if k not in ignore}=={k:v for k,v in jobs[0].items() if k not in ignore} for j in jobs)
    assert [j['velocity_seed'] for j in jobs]==SEEDS and all(j['n_atoms']==320 and len(j['stages'])==7 for j in jobs)
    batch=AUDIT/'cycles'/keys[-1];done=read(batch/'completed.json')
    assert done['parent_protocol_sha256']==sha(AUDIT/'protocol.json')
    assert sha(batch/'evidence.zip')==read(batch/'archive_receipt.json')['sha256']
    with zipfile.ZipFile(batch/'evidence.zip') as z:
        manifest=read_archive=json.loads(z.read('manifest.json'))
        assert len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(manifest)|{'manifest.json'}
        for n,h in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==h
        assert manifest[str((batch/'completed.json').relative_to(ROOT))]==sha(batch/'completed.json')
    allrows=read(AUDIT/'carried_rows.json')+done['rows']
    rows=[r for r in allrows if r['case']['job'] in keys]
    files=[Path(__file__),AUDIT/'protocol.json',MD/'protocol.json',batch/'completed.json',batch/'archive_receipt.json']
    initial=[]
    for job in jobs:
        f=MD/job['key'];complete=read(f/'completed.json')
        assert complete['protocol_sha256']==sha(MD/'protocol.json') and len(complete['stages'])==7
        for s in complete['stages']:assert sha(ROOT/s['path'])==s['sha256']
        state=f/'stage_00_heating_300K/initial_state.npz'
        with np.load(state,allow_pickle=False) as z:initial.append({k:z[k].copy() for k in z.files})
        files += [f/'completed.json',state]
    for state in initial[1:]:
        for k in ['numbers','state_q','state_h']:np.testing.assert_array_equal(state[k],initial[0][k])
    assert all(not np.array_equal(initial[i]['state_p'],initial[j]['state_p']) for i in range(3) for j in range(i))
    for r in rows:
        source=MD/r['case']['relative_folder'];g=ROOT/r['geometry_folder'];v=read(g/'completed.json')
        assert sha(source/'completed.json')==r['case']['source_completion_sha256']==v['source_completion_sha256']
        assert sha(source/'manifest.json')==r['case']['source_manifest_sha256']==v['source_manifest_sha256']
        assert sha(g/'completed.json')==r['geometry_completion_sha256']
        for n,h in v['artifact_sha256'].items():assert sha(g/n)==h
        assert r['numerical_audit_passed'] and r['neighbour_sampled_frames']==r['neighbour_passed_frames']==3
        assert r['preliminary_passed']==v['preliminary_sampling_checks_passed']
        assert r['both_passed']==(r['preliminary_passed'] and r['all_six_mode_checks'])
        for k,x in r['statistics'].items():
            assert x.get('available',False)==v['series'][k].get('available',False)
            if x.get('available',False):np.testing.assert_allclose(x['mean'],v['series'][k]['mean'],rtol=1e-9,atol=1e-10)
        files += [g/'completed.json',source/'completed.json',source/'manifest.json']
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),system='SrMnO3',model='frozen_mace',
        velocity_seeds=SEEDS,atoms=320,cycles=3,stages=21,rows=rows,**summarize(rows),
        initial_positions_and_cells_identical=True,all_three_initial_momenta_different=True,
        new_cycle_archive_sha256=sha(batch/'evidence.zip'),parent_protocol_sha256=sha(AUDIT/'protocol.json'),
        scope='Posthoc descriptive summary of all three originally scheduled frozen-MACE Sr velocity seeds. Twenty-one stages share one size and model; stages within a cycle are dependent. Mean and sample SD summarize three velocity-trajectory means, not trained-model seeds or confidence intervals. Existing numerical/time/space audits are reused after source identity checks; no new trajectory, criteria, phase or equilibrium/seed-convergence claim. New seed109 full-cycle evidence is archived separately.')
    OUT.mkdir();(OUT/'summary.json').write_text(json.dumps(result,indent=2));files.append(OUT/'summary.json')
    with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
        manifest={}
        for f in dict.fromkeys(files):n=str(f.relative_to(ROOT));z.write(f,n);manifest[n]=sha(f)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    receipt=dict(sha256=sha(OUT/'evidence.zip'),files=len(manifest),new_cycle_archive_sha256=result['new_cycle_archive_sha256'])
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(dict(receipt=receipt,seed_counts=result['seed_counts'],maximum_volume_range_percent_of_seed37_mean=result['maximum_volume_range_percent_of_seed37_mean'])))


if __name__=='__main__':main()
