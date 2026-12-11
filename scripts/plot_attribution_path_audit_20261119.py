"""Plot the complete independently audited 672-case path experiment only."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import statistics
import zipfile
import audit_attribution_paths_20261119 as audit

ROOT=Path(__file__).resolve().parents[1]
AUDIT='results/attribution_path_full_audit_20261119/'
PANEL='results/attribution_path_refinement_20261119/'
OLD='results/attribution_external_panel_20261117/'
COLORS={'SrMnO3':'#247687','LaMnO3':'#ba593b','CsPbI3':'#7764a6'}
sha=lambda b:hashlib.sha256(b).hexdigest()


def load_complete(archive,digest):
    audit.require(sha(archive.read_bytes())==digest,'Whole archive hash mismatch')
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('manifest.json'))
        audit.require(len(z.namelist())==len(set(z.namelist())) and z.testzip() is None,'Archive CRC/duplicate failure')
        audit.require(set(z.namelist())==set(manifest)|{'manifest.json'},'Archive member mismatch')
        for name,value in manifest.items():audit.require(sha(z.read(name))==value,'Member hash mismatch '+name)
        read=lambda name:json.loads(z.read(name))
        end=read(AUDIT+'completed.json');p=read(PANEL+'protocol.json');pe=read(PANEL+'completed.json');ap=read(AUDIT+'protocol.json')
        audit.require(end['audit_completed'] and end['all_cases_independently_reduced'] and not end['failures'],'Full independent audit incomplete')
        audit.require(end['expected_cases']==end['audited_cases']==p['cases']==pe['cases']==672,'Incomplete 672 matrix')
        audit.require(end['protocol_sha256']==sha(z.read(AUDIT+'protocol.json')) and end['source_completion_sha256']==sha(z.read(PANEL+'completed.json')),'Audit provenance mismatch')
        audit.require(sha(Path(audit.__file__).read_bytes())==ap['source_sha256']['scripts/audit_attribution_paths_20261119.py'],'Local audit implementation differs from registered version')
        previous={r['file']:r for r in read(AUDIT+'case_audits.json')}
        names=set(pe['results_sha256'])
        audit.require(len(previous)==672 and names==set(previous)==set(p['original_result_hashes']),'Incomplete result identity set')
        rows=[]
        for name in sorted(names):
            audit.require(sha(z.read(PANEL+'cases/'+name))==pe['results_sha256'][name]==previous[name]['source_result_sha256'],'Changed node output')
            audit.require(sha(z.read(OLD+'cases/'+name))==p['original_result_hashes'][name],'Changed original output')
            old=read(OLD+'cases/'+name);new=read(PANEL+'cases/'+name)
            result=audit.audit_case(old,new)
            audit.require(result['original_replay_passed']==previous[name]['original_replay_passed'] and result['finest_path_closures_passed']==previous[name]['finest_path_closures_passed'],'Local replay changed a decision')
            rows.append(dict(file=name,model=new['model'],sample=new['sample'],formula=new['formula'],**result))
        models=[r['variant']+(f"_seed{r['seed']}" if r['seed'] is not None else '') for r in p['runs']]
        samples=[s['index'] for s in p['samples']]
        audit.require(len(models)==16 and samples==list(range(42)),'Expected original model/sample order')
        audit.require({(r['model'],r['sample']) for r in rows}=={(m,s) for m in models for s in samples},'Missing combination')
    return rows,models,dict(archive_sha256=digest,archive_members=len(manifest)+1,audit_protocol_sha256=end['protocol_sha256'],
                           locally_reduced_cases=672,original_replay_failures=sum(not r['original_replay_passed'] for r in rows),
                           finest_closure_failures=sum(not r['finest_path_closures_passed'] for r in rows),
                           integration_error_bound_established=False,independent_sample_inference=False,physical_validation_complete=False)


def plot(rows,models,out,evidence):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    fig,axes=plt.subplots(2,2,figsize=(12.8,7.0),layout='constrained')
    for column,name in enumerate(['top','nearest']):
        axis=axes[0,column];all_values=[]
        for material,color in COLORS.items():
            group=[r for r in rows if r['formula']==material]
            x=[r['selected'][name]['signed_endpoint_response_eV'] for r in group]
            y=[r['selected'][name]['global_sum_129_eV'] for r in group]
            all_values+=x+y
            axis.scatter(x,y,s=13,alpha=.42,color=color,label=f'{material} ({len(group)} cases)',linewidths=0)
            failed=[r for r in group if not (r['original_replay_passed'] and r['finest_path_closures_passed'])]
            if failed:axis.scatter([r['selected'][name]['signed_endpoint_response_eV'] for r in failed],[r['selected'][name]['global_sum_129_eV'] for r in failed],marker='x',color='black',s=30)
        low,high=min(all_values),max(all_values);pad=max(.1,(high-low)*.04)
        axis.plot([low-pad,high+pad],[low-pad,high+pad],color='.5',lw=.9,ls='--',label='Equal signed values')
        axis.set(xlim=(low-pad,high+pad),ylim=(low-pad,high+pad),xlabel=r'Signed deletion response $D_S$ (eV)',
                 ylabel=r'Global-path sum $B_S^{(129)}$ (eV)',title=('a  Original attribution top 10' if column==0 else 'b  Original shortest-distance 10'))
        if column==0:axis.legend(fontsize=9,loc='upper left')
        axis.set_aspect('equal',adjustable='box')
    axis=axes[1,0];values=[];observed_x=[];observed_y=[]
    for material,color in COLORS.items():
        group=[r for r in rows if r['formula']==material]
        for name,marker in [('top','o'),('nearest','^')]:
            x=[abs(r['selected'][name]['global_minus_endpoint_129_eV']) for r in group]
            y=[r['selected'][name]['global_change_65_to_129_eV'] for r in group]
            values+=x+y
            observed_x+=x;observed_y+=y
            axis.scatter(x,y,s=12,alpha=.4,color=color,marker=marker,linewidths=0)
    # The reference line must not force the x-axis twelve decades below the data.
    low_x=min(observed_x)*.7;high_x=max(observed_x)*1.4
    line=np.geomspace(max(low_x,1e-12),max(high_x,1e-11),100)
    axis.plot(line,line,color='.5',lw=.8,ls='--')
    axis.set_xscale('symlog',linthresh=1e-12);axis.set_yscale('symlog',linthresh=1e-12)
    axis.set_xlim(low_x,high_x)
    axis.set(xlabel=r'$|B_S^{(129)}-D_S|$ (eV)',ylabel=r'$|B_S^{(129)}-B_S^{(65)}|$ (eV)',
             title='c  Empirical grid change versus observed gap')
    axis.text(.03,.97,'Circles: top 10; triangles: nearest 10\nColors: same as above; zeros retained\nLinear scale below 1e-12 eV',transform=axis.transAxes,va='top',fontsize=9)
    axis=axes[1,1]
    medians={}
    for material,color in COLORS.items():
        for name,style in [('top','-'),('nearest','--')]:
            group=[r['selected'][name] for r in rows if r['formula']==material]
            values=[statistics.median(abs(r[f'global_sum_{n}_eV']-r['signed_endpoint_response_eV']) for r in group) for n in [33,65,129]]
            medians[material+'__'+name]=values
            axis.plot([33,65,129],values,color=color,ls=style,marker='o',markersize=4,label=f'{material}, {name}')
    axis.set(xlabel='Nested trapezoid nodes',ylabel=r'Median $|B_S^{(n)}-D_S|$ (eV)',title='d  Gap under grid refinement',xticks=[33,65,129])
    axis.legend(fontsize=9,ncol=2)
    failures=evidence['original_replay_failures']+evidence['finest_closure_failures']
    fig.suptitle('Global attribution and signed deletion: all 16 weights x 42 structures',fontsize=14)
    fig.supxlabel(f"Repeated weights share structures. Grid changes are not rigorous error bounds. Failure flags (replay + closure): {failures}.",fontsize=9)
    fig.savefig(out/'signed_paths_and_refinement.pdf');fig.savefig(out/'signed_paths_and_refinement.png',dpi=190);plt.close(fig)
    lookup={(r['model'],r['sample']):r for r in rows}
    arrays={name:np.asarray([[lookup[(m,s)]['selected'][name]['global_minus_endpoint_129_eV'] for s in range(42)] for m in models]) for name in ['top','nearest']}
    limit=max(float(abs(v).max()) for v in arrays.values());limit=max(limit,1e-15)
    fig,axes=plt.subplots(2,1,figsize=(13.4,7.8),layout='constrained',sharex=True)
    for index,(name,matrix) in enumerate(arrays.items()):
        axis=axes[index];im=axis.imshow(matrix,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit))
        axis.set_yticks(range(16),models,fontsize=10)
        axis.set_xticks(range(0,42,2),[f'S{i:02}' for i in range(0,42,2)],fontsize=10)
        axis.set_title(('a  Attribution top 10' if name=='top' else 'b  Shortest-distance 10')+r': signed gap $B_S^{(129)}-D_S$')
        for x in [11.5,23.5]:axis.axvline(x,color='white',lw=1.5)
        for y in [.5,3.5,6.5,9.5,12.5]:axis.axhline(y,color='white',lw=.6)
        for mi,model in enumerate(models):
            for sample in range(42):
                row=lookup[(model,sample)]
                if row['same_selected_sets']:axis.plot(sample,mi,'o',ms=1.5,color='black',alpha=.65)
                if not (row['original_replay_passed'] and row['finest_path_closures_passed']):axis.plot(sample,mi,'x',ms=5,color='black')
    axes[-1].set_xlabel('Original source structure: SrMnO3 S00-11 | LaMnO3 S12-23 | CsPbI3 S24-41')
    fig.colorbar(im,ax=axes,label='Signed global-path minus deletion-endpoint gap (eV)',shrink=.8,pad=.015)
    fig.suptitle('Complete structural and weight dependence of the path gap',fontsize=14)
    fig.supxlabel('Dots mark identical selected edge sets; crosses mark failed numerical checks. Cases are correlated; no physical bond-energy interpretation.',fontsize=9)
    fig.savefig(out/'signed_gap_full_matrix.pdf');fig.savefig(out/'signed_gap_full_matrix.png',dpi=190);plt.close(fig)
    # Analytic gate-space diagram, explicitly separate from measured material data.
    from matplotlib.patches import Polygon
    fig,axis=plt.subplots(figsize=(6.8,5.0),layout='constrained')
    axis.add_patch(Polygon([(0,0),(1,1),(0,1)],facecolor='#e7edf3',edgecolor='none'))
    axis.plot([0,1],[0,1],color='#247687',lw=2)
    axis.annotate('',xy=(.75,.75),xytext=(.45,.45),arrowprops=dict(arrowstyle='->',color='#247687',lw=2))
    axis.plot([0,1],[1,1],color='#ba593b',lw=2)
    axis.annotate('',xy=(.75,1),xytext=(.4,1),arrowprops=dict(arrowstyle='->',color='#ba593b',lw=2))
    axis.plot([0,0],[0,1],color='.55',lw=1,ls='--')
    axis.scatter([0,0,1],[0,1,1],color='#243547',zorder=5,s=30)
    axis.text(.52,.37,r'$B_S=\int_0^1 h_x(t,t)\,dt$',color='#247687',fontsize=12)
    axis.text(.21,1.08,r'$D_S=\int_0^1 h_x(x,1)\,dx$',color='#ba593b',fontsize=12)
    axis.text(.08,.8,r'$B_S-D_S=-\int_0^1\int_x^1 h_{xy}(x,y)\,dy\,dx$',fontsize=10.5)
    axis.text(.12,.03,'All gates closed',fontsize=10)
    axis.text(.02,.91,'Selected gates closed',fontsize=10)
    axis.annotate('Full graph',xy=(1,1),xytext=(1.05,.9),fontsize=10)
    axis.set(xlim=(-.03,1.3),ylim=(-.03,1.2),xlabel=r'Selected gates: $x$',ylabel=r'Other gates: $y$',xticks=[0,1],yticks=[0,1],aspect='equal')
    axis.set_title('Analytic gate-space geometry; not material measurements',fontsize=12)
    fig.savefig(out/'gate_space_triangle.pdf');fig.savefig(out/'gate_space_triangle.png',dpi=190);plt.close(fig)
    return dict(median_gap_by_grid=medians,heatmap_values_eV={k:v.tolist() for k,v in arrays.items()},heatmap_models=models,heatmap_samples=list(range(42)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--archive',type=Path,required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args();rows,models,evidence=load_complete(args.archive,args.sha256)
    out=ROOT/'output/figures/attribution_path_audit_20261119';out.mkdir(parents=True,exist_ok=False)
    data=plot(rows,models,out,evidence)
    data.update(evidence=evidence,case_records=rows,summary=audit.aggregate(rows),source_sha256=sha(Path(__file__).read_bytes()),at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (out/'plotted_data.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    (out/'阅读说明.txt').write_text('两张图均使用完整 672 组，经归档逐成员核验及本地原节点重算。所有原数值失败保留并标注。\nB 为原选边沿全图门控路径的归因加和，D 为相同选边从完整图屏蔽后的带符号能量差。图中比较的是模型计算量。\n33/65/129 点变化只是经验收敛诊断，不能用作严格积分误差界。删边闭合通过也不能保证全图任意子集积分误差有界。\n热图黑点标明两套选边相同，叉号标明数值检查失败；所有案例重复使用 42 个源结构，不能视为 672 个独立材料样本。\n本图未计算完整 Hessian，不能将内部路径差当作真实键能误差或物理因果证据。\n',encoding='utf-8')
    manifest={f.name:sha(f.read_bytes()) for f in out.iterdir() if f.is_file()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(out),**evidence),indent=2))


if __name__=='__main__':main()
