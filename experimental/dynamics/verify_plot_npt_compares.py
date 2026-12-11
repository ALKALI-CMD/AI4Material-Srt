"""Independent scalar replay of all complete groups in the frozen snapshot.

Uses Python statistics rather than the producer's NumPy summarizer. Existing
audited trajectory statistics remain inputs; no raw-trajectory or equilibrium
claim is made by this arithmetic/provenance check.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path, PurePosixPath
from collections import Counter
import datetime
import hashlib
import json
import math
import statistics
import zipfile

ROOT=Path(__file__).resolve().parents[2]
STAMP='20261119T0024'
ZIP=ROOT/f'artifacts/physical-study-20261117/npt_comparison_snapshot_{STAMP}.zip'
OUT=ROOT/f'releases/npt_comparison_snapshot_{STAMP}'
FIG=ROOT/f'report/output/figures/npt_comparisons_{STAMP}'
PANEL='results/npt_sensitivity_comparisons_20261119'
AUDIT='results/npt_full_plan_audit_20261119'
FIELDS=['mean_JT_amplitude_A','mean_rotation_magnitude_degrees','mean_BXB_angle_degrees',
    'mean_Q2_A','mean_Q2_staggered_xy_A','temperature_K_dof3N','volume_A3_per_atom']+[f'{a}_{i}_degrees' for a in ['R','M'] for i in range(3)]
sha=lambda b:hashlib.sha256(b).hexdigest()


def verify():
    receipt=json.loads((OUT/'archive_receipt.json').read_text())
    assert sha(ZIP.read_bytes())==receipt['sha256']
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        names=z.namelist();assert len(names)==len(set(names))==receipt['files']
        assert all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts for n in names)
        manifest=json.loads(z.read('manifest.json'))
        assert set(names)==set(manifest)|{'manifest.json'}
        for n,h in manifest.items():assert sha(z.read(n))==h
        data={n:json.loads(z.read(n)) for n in manifest if n.endswith('.json')}
    protocol=data[PANEL+'/protocol.json'];coverage=data[PANEL+'/coverage.json']
    declared={g['key']:g for g in protocol['groups']}
    assert len(declared)==protocol['expected_groups']==coverage['expected_groups']==63
    assert Counter(g['kind'] for g in declared.values())=={'velocity_replicates':33,'dwell_check':15,'size_check':15}
    assert set(coverage['groups']).isdisjoint(coverage['pending_groups'])
    assert set(coverage['groups'])|set(coverage['pending_groups'])|set(coverage['failures'])==set(declared)
    assert coverage['unavailable_groups']==len(coverage['failures'])==0
    assert coverage['completed_groups']==len(coverage['groups'])==9
    audit=data[AUDIT+'/protocol.json'];carried=data[AUDIT+'/carried_rows.json']
    assert manifest[AUDIT+'/carried_rows.json']==audit['carried_rows_sha256']
    source_rows={r['case']['relative_folder']:r for r in carried}
    assert len(source_rows)==len(carried)
    for name,value in data.items():
        if name.startswith(AUDIT+'/cycles/') and name.endswith('/completed.json'):
            assert value['parent_protocol_sha256']==manifest[AUDIT+'/protocol.json']
            for row in value['rows']:
                key=row['case']['relative_folder'];assert key not in source_rows;source_rows[key]=row
    assert len(source_rows)==coverage['source_audited_stages_loaded']==518
    jobs={j['key']:j for j in data['results/npt_heating_cooling_20261117/protocol.json']['jobs']}
    checks=0;rows_used=set();summaries=[]
    def close(actual,expected):
        nonlocal checks
        # Serialization/arithmetic agreement only; never a physical threshold.
        assert math.isfinite(actual) and math.isfinite(expected)
        assert math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-12),(actual,expected)
        checks+=1
    for key,item in coverage['groups'].items():
        assert manifest[item['path']]==item['sha256']
        value=data[item['path']];group=declared[key];members=group['jobs']
        assert value['group']==group and value['protocol_sha256']==manifest[PANEL+'/protocol.json']
        assert len(members)==(3 if group['kind']=='velocity_replicates' else 2)
        assert len(value['rows'])==len(members)*7
        by_job={job:[] for job in members}
        for row in value['rows']:
            rel=row['case']['relative_folder'];assert row==source_rows[rel];rows_used.add(rel)
            assert row['case']['job'] in by_job
            assert set(row['statistics'])==set(FIELDS)
            assert row['both_passed']==bool(row['preliminary_passed'] and row['all_six_mode_checks'])
            by_job[row['case']['job']].append(row)
        for job,rows in by_job.items():
            rows.sort(key=lambda r:r['case']['stage']['index'])
            assert [r['case']['stage'] for r in rows]==jobs[job]['stages']
            expected={k:sum(r[k] for r in rows) for k in ['preliminary_passed','all_six_mode_checks',
                'both_passed','production_frames','fully_valid_production_frames']}
            assert value['sampling_counts_by_job'][job]==expected
        sufficient=[]
        assert len(value['stage_comparisons'])==7
        for i,stage in enumerate(value['stage_comparisons']):
            rows=[by_job[job][i] for job in members]
            assert stage['index']==i and stage['direction']==rows[0]['case']['stage']['direction']
            assert stage['temperature_K']==rows[0]['case']['stage']['temperature_K']
            assert stage['stages_by_job']=={job:row['case']['stage'] for job,row in zip(members,rows)}
            assert stage['all_members_both_passed']==all(r['both_passed'] for r in rows)
            sufficient.append(sum(r['both_passed'] for r in rows))
            assert set(stage['fields'])==set(FIELDS)
            for field in FIELDS:
                stats=[r['statistics'][field] for r in rows];stored=stage['fields'][field]
                available=all(x.get('available',False) and 'mean' in x and math.isfinite(x['mean']) for x in stats)
                assert stored['all_means_available']==available
                assert stored['time_condition_by_job']=={job:bool(x.get('adequate_effective_samples',False)) for job,x in zip(members,stats)}
                if not available:
                    assert 'means_by_job' not in stored;continue
                means=[x['mean'] for x in stats]
                assert stored['means_by_job']==dict(zip(members,means))
                if group['kind']=='velocity_replicates':
                    close(stored['mean_of_three_means'],statistics.fmean(means))
                    close(stored['sample_SD_of_three_means'],statistics.stdev(means))
                    close(stored['maximum_pairwise_absolute_difference'],max(abs(x-y) for x in means for y in means))
                else:close(stored['variant_minus_pilot'],means[1]-means[0])
                if field=='volume_A3_per_atom':close(stored['range_percent_of_pilot_mean'],100*(max(means)-min(means))/means[0])
        expected_keys=set()
        for job,rows in by_job.items():
            for t in {r['case']['stage']['temperature_K'] for r in rows}:
                pair={r['case']['stage']['direction']:r for r in rows if r['case']['stage']['temperature_K']==t}
                if set(pair)=={'heating','cooling'}:expected_keys.add((job,t))
        actual={(r['job'],r['temperature_K']) for r in value['within_cycle_heating_cooling']}
        assert actual==expected_keys and len(actual)==len(value['within_cycle_heating_cooling'])
        for row in value['within_cycle_heating_cooling']:
            pair={r['case']['stage']['direction']:r for r in by_job[row['job']] if r['case']['stage']['temperature_K']==row['temperature_K']}
            assert set(row['cooling_minus_heating'])==set(FIELDS)
            for field in FIELDS:
                a,b=pair['heating']['statistics'][field],pair['cooling']['statistics'][field]
                available=all(x.get('available',False) and 'mean' in x and math.isfinite(x['mean']) for x in [a,b])
                if available:close(row['cooling_minus_heating'][field],b['mean']-a['mean'])
                else:assert row['cooling_minus_heating'][field] is None
        summaries.append(dict(key=key,kind=group['kind'],system=group['system'],model=group['model'],
            members=len(members),sampling_counts_by_job=value['sampling_counts_by_job'],
            sufficient_members_by_stage=sufficient,all_members_sufficient_stages=sum(n==len(members) for n in sufficient)))
    assert len(rows_used)==154
    result=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),passed=True,
        archive_sha256=receipt['sha256'],archive_members=receipt['files'],expected_groups=63,
        completed_groups=9,pending_groups=coverage['pending_groups'],unavailable_groups=0,
        audited_source_stages=518,compared_stages=154,independent_scalar_checks=checks,
        summaries=summaries,scope='Exact provenance and original boolean flags retained; means, sample SD, ranges, pair differences and heating/cooling differences independently recomputed from audited stage statistics. Raw trajectory statistics are reused, not independently re-estimated here.')
    (OUT/'verified.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return result


def plot(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle,Patch
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'font.size':11,'axes.unicode_minus':False,'pdf.fonttype':42})
    FIG.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(14.8,8.2),facecolor='white')
    left=fig.add_axes([.065,.53,.21,.30]);right=fig.add_axes([.49,.23,.46,.60])
    totals=[33,15,15];done=[4,5,0];labels=['初速度比较','时长比较','尺寸比较']
    for i,(n,total) in enumerate(zip(done,totals)):
        left.barh(i,total,color='#eceff2',height=.48)
        left.barh(i,n,color='#537a98',height=.48)
        left.text(total+.6,i,f'{n}/{total}',va='center',fontsize=12)
    left.set_yticks(range(3),labels);left.invert_yaxis();left.set_xlim(0,39);left.set_xticks([])
    for spine in left.spines.values():spine.set_visible(False)
    left.tick_params(axis='y',length=0,pad=8)
    left.set_title('完整比较组覆盖',loc='left',fontsize=14,pad=20)
    left.text(0,3.0,'9 组已完成比较\n54 组仍待完成\n0 组因失败不可用',fontsize=13,linespacing=1.7)
    left.text(0,5.2,'已审计轨迹：518 / 1092 段\n本图比较涉及：154 段',fontsize=10.5,linespacing=1.6,color='#505b65')
    order={'SrMnO3':0,'LaMnO3':1,'CsPbI3_black':2}
    rows=sorted(result['summaries'],key=lambda r:(r['kind']!='velocity_replicates',order[r['system']],r['model']))
    aliases={'frozen_chgnet':'CHGNet','frozen_mace':'MACE','auxiliary_seed17':'辅助 s17','efs_seed17':'E/F/S s17','fusion_seed17':'融合 s17'}
    labels=[]
    for i,row in enumerate(rows):
        system={'SrMnO3':r'$\mathrm{SrMnO_3}$','LaMnO3':r'$\mathrm{LaMnO_3}$','CsPbI3_black':r'$\mathrm{CsPbI_3}$'}[row['system']]
        kind='三速度' if row['kind']=='velocity_replicates' else '5/10 ps'
        labels.append(f'{system} · {aliases[row["model"]]} · {kind}')
        for j,n in enumerate(row['sufficient_members_by_stage']):
            color='#3d8068' if n==row['members'] else '#bdcddd' if n else '#edf0f3'
            right.add_patch(Rectangle((j-.48,i-.44),.96,.88,facecolor=color,edgecolor='white'))
            right.text(j,i,f'{n}/{row["members"]}',ha='center',va='center',fontsize=12,
                       color='white' if n==row['members'] else '#283642')
    right.set_xlim(-.5,6.5);right.set_ylim(8.5,-.5)
    right.set_yticks(range(9),labels);right.tick_params(axis='y',length=0,pad=9,labelsize=10.5)
    right.set_xticks(range(7),['升温\n300 K','升温\n600 K','升温\n900 K','升温\n1200 K','降温\n900 K','降温\n600 K','降温\n300 K'])
    right.tick_params(axis='x',length=0,pad=10)
    for spine in right.spines.values():spine.set_visible(False)
    right.set_title('满足原联合采样条件的成员数 / 组内成员数',loc='left',fontsize=14,pad=20)
    fig.legend(handles=[Patch(color='#3d8068',label='全部成员满足'),Patch(color='#bdcddd',label='部分成员满足'),Patch(color='#edf0f3',label='均未满足')],
               loc='lower center',bbox_to_anchor=(.69,.105),ncol=3,frameon=False,fontsize=11)
    fig.text(.065,.94,'NPT 采样检查：9 个已完整产出的比较组',fontsize=21,weight='bold')
    fig.text(.065,.895,'原 63 组计划保持不变；完整运行与统计条件满足分别记录。',fontsize=12,color='#505b65')
    fig.text(.065,.058,'快照：2026-11-19 09:25 JST。联合条件沿用原协议，不等于全部 13 项观测量都充分采样或体系已达平衡。',fontsize=10.5,color='#505b65')
    fig.text(.065,.025,'时长比较还伴随累计历程与升降温速率变化；本图不据此判断相变温度、尺寸收敛或 DFT 准确度。',fontsize=10.5,color='#505b65')
    fig.savefig(FIG/'sampling_conditions.png',dpi=180)
    fig.savefig(FIG/'sampling_conditions.pdf')
    plt.close(fig)
    (FIG/'source_data.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    result=verify();plot(result)
    print(json.dumps({k:result[k] for k in ['passed','completed_groups','expected_groups','compared_stages','independent_scalar_checks']}))
    for row in result['summaries']:
        print(row['key'],[r['both_passed'] for r in row['sampling_counts_by_job'].values()],row['all_members_sufficient_stages'])
