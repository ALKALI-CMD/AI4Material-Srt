"""Descriptive, complete-case reanalysis; no model evaluation or new thresholds."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
from collections import Counter
import csv
import datetime
import hashlib
import json
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = 'results/attribution_external_panel_20261117/'
SHA = 'c6511618c841ce13191a63b51c9751638cb125d3850577fbb8f5991f59dd91e4'
MATERIALS = ['SrMnO3', 'LaMnO3', 'CsPbI3']


def digest(data):
    return hashlib.sha256(data).hexdigest()


def counts(rows):
    c = Counter(r['outcome'] for r in rows)
    return dict(wins=c['win'], ties=c['tie'], losses=c['loss'])


def aggregate(rows):
    species = {}
    for field in ['top_pair_species','nearest_pair_species']:
        c = Counter()
        for r in rows: c.update(r[field])
        species[field] = dict(sorted(c.items()))
    return dict(cases=len(rows), source_structures=len({r['sample'] for r in rows}),
                outcomes=counts(rows),
                identical_top_nearest_sets=sum(r['same_set'] for r in rows),
                ties_with_identical_sets=sum(r['same_set'] and r['outcome']=='tie' for r in rows),
                ties_with_different_sets=sum(not r['same_set'] and r['outcome']=='tie' for r in rows),
                overlap_histogram={str(k): sum(r['intersection_size']==k for r in rows) for k in range(11)},
                selected_edge_occurrences_by_species=species)


def read_all(path):
    assert digest(path.read_bytes()) == SHA
    rows=[]
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read('manifest.json'))
        assert len(z.namelist())==len(set(z.namelist()))==680
        assert set(z.namelist())==set(manifest)|{'manifest.json'} and z.testzip() is None
        for n,h in manifest.items():
            assert digest(z.read(n))==h,n
        p=json.loads(z.read(BASE+'protocol.json'))
        end=json.loads(z.read(BASE+'completed.json'))
        original=json.loads(z.read(BASE+'summary.json'))
        assert digest(z.read(BASE+'protocol.json'))==end['protocol_sha256']
        assert digest(z.read(BASE+'summary.json'))==end['summary_sha256']
        runs={r['variant']+(f"_seed{r['seed']}" if r.get('seed') is not None else ''):r for r in p['runs']}
        samples={s['index']:s for s in p['panel']}
        expected={f'{name}_sample{i:02d}.json' for name in runs for i in samples}
        assert set(end['results_sha256'])==expected and end['cases']==672
        assert {n.removeprefix(BASE+'cases/') for n in manifest if n.startswith(BASE+'cases/')}==expected
        for name in sorted(expected):
            data=z.read(BASE+'cases/'+name)
            assert digest(data)==end['results_sha256'][name]
            r=json.loads(data); s=samples[r['sample']]
            assert r['run']==runs[r['model_name']] and r['protocol_sha256']==end['protocol_sha256']
            for key in ['formula','source_id','stratum','n_atoms']:
                assert r[key]==s[key]
            scores=np.asarray(r['attribution']); distances=np.asarray(r['distances_A'])
            n=len(r['keys']); k=min(10,n)
            assert n==len(scores)==len(distances)==r['interventions']['n_pairs'] and k==10
            keys=[(int(a),int(b),tuple(int(x) for x in shift)) for a,b,shift in r['keys']]
            assert len(set(keys))==n and np.isfinite(scores).all() and np.isfinite(distances).all()
            top=np.argsort(-abs(scores),kind='stable')[:k].tolist()
            near=np.argsort(distances,kind='stable')[:k].tolist()
            topkeys={keys[i] for i in top}; nearkeys={keys[i] for i in near}
            sites=s['structure']['sites']
            assert len(sites)==r['n_atoms']
            assert all(len(site['species'])==1 and site['species'][0]['occu']==1 for site in sites)
            elements=[site['species'][0]['element'] for site in sites]
            def species_count(indices):
                return dict(Counter('-'.join(sorted([elements[keys[i][0]],elements[keys[i][1]]])) for i in indices))
            ten=next(t for t in r['interventions']['rows'] if t['k']==k)
            a,b=ten['delta_top'],ten['delta_nearest']; diff=a-b
            tol=1e-8*max(a,b,1.)
            outcome='win' if diff>tol else 'loss' if diff < -tol else 'tie'
            assert r['integral_pass'] and r['channel_sum_pass'] and r['derivatives']['passed'] and r['symmetry']['passed']
            assert a>ten['random_mean'] and len(ten['random_deltas'])==30
            assert ten['random_mean']==float(np.mean(ten['random_deltas']))
            rows.append(dict(model=r['model_name'],variant=r['run']['variant'],seed=r['run']['seed'],
                             sample=r['sample'],formula=r['formula'],stratum=r['stratum'],source_id=r['source_id'],
                             volume_per_atom_A3=s['volume_per_atom_A3'],source_structure_sha256=s['structure_sha256'],
                             source_result_sha256=digest(data),n_pairs=n,k=k,
                             top_response_eV=a,nearest_response_eV=b,original_tolerance_eV=tol,outcome=outcome,
                             normalized_margin=diff/max(a,b,1e-12),
                             intersection_size=len(topkeys&nearkeys),same_set=topkeys==nearkeys,
                             top_pair_species=species_count(top),nearest_pair_species=species_count(near),
                             top_indices=top,nearest_indices=near,
                             top_keys=[r['keys'][i] for i in top],nearest_keys=[r['keys'][i] for i in near]))
        assert len({(r['model'],r['sample']) for r in rows})==672
        assert counts(rows)==original['overall']['top10_vs_nearest']
        for field,group in [('formula','by_formula'),('model','by_model'),('sample','by_structure')]:
            for key,old in original[group].items():
                selected=[r for r in rows if str(r[field])==str(key)]
                assert len(selected)==old['cases'] and counts(selected)==old['top10_vs_nearest']
        provenance=dict(archive_sha256=SHA,archive_members=680,protocol_sha256=end['protocol_sha256'],
                        completion_sha256=digest(z.read(BASE+'completed.json')),
                        original_summary_sha256=end['summary_sha256'])
    return p,rows,provenance


def summarize(p,rows):
    by_structure={str(s['index']):dict(aggregate([r for r in rows if r['sample']==s['index']]),
                    formula=s['formula'],source_id=s['source_id'],stratum=s['stratum'],
                    volume_per_atom_A3=s['volume_per_atom_A3']) for s in p['panel']}
    by_material={f:aggregate([r for r in rows if r['formula']==f]) for f in MATERIALS}
    for f in MATERIALS:
        selected=[r for r in by_structure.values() if r['formula']==f]
        by_material[f]['structures_all_16_same_outcome']=sum(max(r['outcomes'].values())==16 for r in selected)
        by_material[f]['structures_mixed_outcomes']=sum(max(r['outcomes'].values())<16 for r in selected)
    variants=list(dict.fromkeys(r['variant'] for r in p['runs']))
    return dict(by_material=by_material,by_structure=by_structure,
                by_material_variant={f:{v:aggregate([r for r in rows if r['formula']==f and r['variant']==v]) for v in variants} for f in MATERIALS},
                by_material_model={f:{m:aggregate([r for r in rows if r['formula']==f and r['model']==m]) for m in dict.fromkeys(r['model'] for r in rows)} for f in MATERIALS},
                by_stratum={s['key']:aggregate([r for r in rows if r['stratum']==s['key']]) for s in p['strata']})


def plot(p,rows,summary,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    models=[r['variant']+(f"_seed{r['seed']}" if r.get('seed') is not None else '') for r in p['runs']]
    lookup={(r['model'],r['sample']):r for r in rows}
    fig,axes=plt.subplots(1,3,figsize=(14.2,7.1),width_ratios=[12,12,18],layout='constrained')
    for ax,f in zip(axes,MATERIALS):
        ids=[s['index'] for s in p['panel'] if s['formula']==f]
        a=np.array([[lookup[m,i]['normalized_margin'] for i in ids] for m in models])
        im=ax.imshow(a,cmap='RdBu',norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=1),aspect='auto')
        for y,m in enumerate(models):
            for x,i in enumerate(ids):
                r=lookup[m,i]
                ax.text(x,y,{'win':'+','tie':'=','loss':'-'}[r['outcome']],ha='center',va='center',fontsize=9,
                        color='white' if abs(a[y,x])>.65 else 'black')
        ax.set(xticks=np.arange(len(ids)),xticklabels=[f'S{i:02}' for i in ids],
               yticks=np.arange(16),yticklabels=[m.replace('_seed',' / ').replace('frozen_mace','frozen MACE') for m in models] if ax is axes[0] else [],
               xlabel='Registered source structure',title=f'{f}: {len(ids)} structures x 16 weights')
        ax.tick_params(axis='x',rotation=90,labelsize=9)
        for y in [.5,3.5,6.5,9.5,12.5]: ax.axhline(y,color='0.7',lw=.5)
    c=fig.colorbar(im,ax=axes,orientation='horizontal',fraction=.06,pad=.05,shrink=.6)
    c.set_label('Descriptive margin (I_top - I_nearest) / max(I_top, I_nearest, 1e-12)')
    fig.suptitle('Does attribution beat shortest-distance masking? All 672 registered combinations',fontsize=15)
    fig.supxlabel('Symbols preserve the ORIGINAL tolerance: + win, = tie, - loss. Colors do not change these decisions.\n'
                  'Source frames and model weights are correlated; these are not 672 independent samples.',fontsize=10)
    for ext in ['pdf','png']: fig.savefig(out/f'attribution_structure_heatmap.{ext}',dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(13.8,8.8),height_ratios=[1.15,1],layout='constrained')
    x=np.arange(42); bottom=np.zeros(42)
    for key,label,color in [('wins','Attribution larger','#287a90'),('ties','Tie within original tolerance','#c8cbd0'),('losses','Nearest-distance larger','#bc6550')]:
        y=np.array([summary['by_structure'][str(i)]['outcomes'][key] for i in x])
        axes[0].bar(x,y,bottom=bottom,color=color,label=label,width=.84); bottom+=y
    axes[0].set(xticks=x,xticklabels=[f'S{i:02}' for i in x],ylim=(0,20),yticks=[0,4,8,12,16],ylabel='Count among 16 weights',title='a  Structure-wise outcomes, retaining every registered source')
    axes[0].tick_params(axis='x',rotation=90,labelsize=8)
    for boundary in [11.5,23.5]: axes[0].axvline(boundary,color='0.4',lw=.7)
    for xpos,label in [(5.5,'SrMnO3'),(17.5,'LaMnO3'),(32.5,'CsPbI3')]: axes[0].text(xpos,18,label,ha='center')
    axes[0].legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False)
    for i,f in enumerate(MATERIALS):
        hist=summary['by_material'][f]['overlap_histogram']
        axes[1].bar(np.arange(11)+(i-1)*.25,[hist[str(j)] for j in range(11)],width=.25,label=f)
    axes[1].set(xticks=np.arange(11),xlabel='Number of common periodic edges in the two top-10 selections',
                ylabel='Registered combinations',title='b  Selection overlap: identical response need not mean identical edge set')
    axes[1].legend(frameon=False)
    fig.suptitle('Separate model response from selected-edge identity',fontsize=15)
    fig.supxlabel('Stable index ordering exactly as registered. Each periodic edge includes its cell translation.\n'
                  'Full source IDs, strata, volumes, selections and hashes are supplied in the accompanying JSON/CSV.',fontsize=10)
    for ext in ['pdf','png']: fig.savefig(out/f'attribution_outcomes_overlap.{ext}',dpi=170)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('archive',type=Path)
    ap.add_argument('--output',type=Path,default=ROOT/'report/output/figures/attribution_strata_20261119')
    a=ap.parse_args();p,rows,provenance=read_all(a.archive);s=summarize(p,rows)
    a.output.mkdir(parents=True,exist_ok=False)
    meta=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**provenance,
              script_sha256=digest(Path(__file__).read_bytes()),**s,
              scope='Post hoc descriptive stratification of all original 672 combinations. No new inference, training, cutoff, independent-sample significance or DFT causal claim.')
    (a.output/'summary.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    (a.output/'case_records.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
    fields=[k for k in rows[0] if k not in ['top_indices','nearest_indices','top_keys','nearest_keys','top_pair_species','nearest_pair_species']]
    with (a.output/'case_records.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    (a.output/'source_structures.json').write_text(json.dumps(p['panel'],indent=2)+'\n',encoding='utf-8')
    plot(p,rows,s,a.output)
    lines=['672 组归因：结构分组与所选边重叠分析','',
           '范围：原 42 个外部来源结构 × 16 份 MACE 权重，保留全部记录；没有新增模型预测或训练。',
           '三种材料的来源选择不对等，结构帧和权重之间相关。以下均为所选面板的描述性统计，不作总体显著性推断。',
           '各权重包括冻结 MACE 和原五类方法各三个种子；不含 CHGNet，也不替换为后续辅助权重选择实验。','']
    for f,g in s['by_material'].items():
        c=g['outcomes'];lines.append(f"{f}: {g['source_structures']} 个来源结构；胜/平/负={c['wins']}/{c['ties']}/{c['losses']}；{g['structures_all_16_same_outcome']} 个结构在 16 份权重上判定一致，{g['structures_mixed_outcomes']} 个结构判定混合。")
        lines.append(f"  平局中选边集合完全相同 {g['ties_with_identical_sets']} 组、不同 {g['ties_with_different_sets']} 组；不同集合的近似等响应不证明物理等价或对称性。")
        species=g['selected_edge_occurrences_by_species']
        lines.append('  所选边的元素对累计出现次数（包括跨权重重复）：归因 '+json.dumps(species['top_pair_species'],ensure_ascii=False)+'；最短距离 '+json.dumps(species['nearest_pair_species'],ensure_ascii=False)+'。')
    lines+=['','原判定：Δ=I_top−I_nearest；tol=1e−8 max(I_top,I_nearest,1 eV)。Δ>tol 为胜，Δ<−tol 为负，其余为平。',
            'I(S)=|E(所有门开启)−E(集合 S 的门关闭)|，只衡量内部屏蔽干预响应。',
            '热图颜色另用 Δ/max(I_top,I_nearest,1e−12 eV) 展示幅度；每格符号仍按原判据，没有重设阈值。',
            'top/nearest 均使用原实现的稳定排序；周期边身份包含原子编号和晶格平移。相等分数的排序仍可能依赖原索引。',
            '所有材料/模型/结构的原胜平负汇总已逐项复算一致；672 组原数值检查均通过，top10 响应均高于各自 30 组随机屏蔽的均值。',
            '超过随机均值不是显著性检验，内部屏蔽也不等于真实键的断裂。预训练数据排除尚未证实。',
            '', 'source_structures.json 包含完整结构来源映射；case_records.json 含每组两种选边集合；summary.json 含材料×模型与材料×方法分组。',
            '两张图的 PDF 为矢量格式，PNG 为预览。源归档 SHA-256：'+SHA]
    (a.output/'图表说明.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest={f.name:digest(f.read_bytes()) for f in a.output.iterdir() if f.is_file()}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(a.output),provenance=provenance,by_material=s['by_material']),ensure_ascii=False))


if __name__=='__main__': main()
