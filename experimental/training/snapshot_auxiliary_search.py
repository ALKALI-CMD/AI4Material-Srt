"""Audit the entire completed candidate grid without observing new test data."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import auxiliary_weight_study as study

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/auxiliary_search_snapshot_20261117'


def main():
    if OUT.exists():raise FileExistsError('Completed search snapshot already exists')
    protocol=study.read(study.OUT/'protocol.json');study.verify_inputs(protocol)
    search=study.read(study.OUT/'search_outcomes.json');selected=study.read(study.OUT/'selected.json')
    rows=search['results']
    if search['failures'] or len(rows)!=30:raise ValueError('All thirty candidates must finish')
    if selected['protocol_sha256']!=study.sha(study.OUT/'protocol.json') or selected['test_predictions_made'] is not False:
        raise ValueError('Selection provenance differs')
    template=study.read(ROOT/'configs/training/pilot_efs_seed17.json');verified=[]
    for row in rows:
        config=study.make_config(template,row['variant'],row['magnetic_weight'],row['learning_rate'],row['seed'])
        current=study.verify_run(ROOT/row['output'],config,protocol)
        if any(current[k]!=row[k] for k in current):raise ValueError('Candidate record changed')
        verified.append(current)
    choices={v:study.choose(rows,v) for v in study.VARIANTS}
    if choices!=selected['selected']:raise ValueError('Validation-only selection differs')
    summary=dict(at_utc=study.now(),candidate_count=30,search_seed=17,epochs=20,optimizer_steps_per_run=5200,
        reused_primary_candidates=sum(r['reused_primary'] for r in rows),new_candidates=sum(not r['reused_primary'] for r in rows),
        selected={v:{k:choices[v][k] for k in ['magnetic_weight','learning_rate','validation_efs_score','best_epoch','retained_initialization','output']} for v in study.VARIANTS},
        candidate_rows=rows,verified_candidate_artifacts=verified,
        retained_initialization_by_variant={v:sum(r['best_epoch']==0 for r in rows if r['variant']==v) for v in study.VARIANTS},
        protocol_sha256=study.sha(study.OUT/'protocol.json'),selection_sha256=study.sha(study.OUT/'selected.json'),
        scope='Complete seed17 validation grid; original test already observed before this follow-up. Replication seeds 29/43 and post-selection test/external/physical evaluation are not included in this snapshot.',
        selection_rule='Minimum validation E/F/S score; within absolute 1e-6 choose lower magnetic weight, then lower learning rate. The task weights themselves are not selected on test data.',
        checkpoint_scope='Candidate best/last checkpoint bytes audited on server; archive contains their hashes and all configuration/history/completion records, not the weight tensors.')
    OUT.mkdir();study.dump(OUT/'summary.json',summary)
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    titles=['MACE + magnetic head','MACE fusion','CHGNet E/F/S/M']
    for ax,variant,title in zip(axes,study.VARIANTS,titles):
        for lr,color in [(1e-5,'#8b9aaa'),(1e-4,'#27678b')]:
            scores=[next(r['validation_efs_score'] for r in rows if r['variant']==variant and r['learning_rate']==lr and r['magnetic_weight']==w) for w in study.WEIGHTS]
            ax.plot(range(5),scores,'o-',color=color,label=f'LR {lr:.0e}',lw=1.4,ms=4)
        chosen=choices[variant];i=list(study.WEIGHTS).index(chosen['magnetic_weight'])
        ax.scatter([i],[chosen['validation_efs_score']],marker='*',s=150,facecolor='#ca713a',edgecolor='white',linewidth=.6,zorder=5)
        ax.set_title(title);ax.set_xticks(range(5),['0','.001','.01','.1','1']);ax.set_xlabel('Magnetic loss weight')
        ax.set_ylim(.045,.070);ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
        ax.text(.03,.06,f"Selected weight: {chosen['magnetic_weight']:g}\nBest epoch: {chosen['best_epoch']}",transform=ax.transAxes,fontsize=9)
    axes[0].set_ylabel('Validation E/F/S score (lower is better)');axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Completed 30-candidate auxiliary-weight search | seed 17',y=.98)
    fig.text(.5,.018,'Stars: registered selection rule. Equal 20-epoch budgets; six exact primary candidates reused. Replication/test results pending.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.94));fig.savefig(OUT/'validation_weight_grid.png',dpi=180);plt.close(fig)
    sources=[study.OUT/n for n in ['protocol.json','search_outcomes.json','selected.json','zero_weight_equivalence_audit.json']]
    sources += [ROOT/'experimental/training/auxiliary_weight_study.py',Path(__file__),ROOT/'configs/training/pilot_efs_seed17.json']
    for row in rows:
        sources += [ROOT/row['output']/n for n in ['manifest.json','history.jsonl','initial_validation.json','completed.json']]
    for src in sources:
        target=OUT/'evidence'/src.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)
    manifest=dict(files=[dict(path=p.relative_to(OUT).as_posix(),bytes=p.stat().st_size,sha256=study.sha(p)) for p in OUT.rglob('*') if p.is_file()]);study.dump(OUT/'manifest.json',manifest)
    archive=OUT.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(OUT).as_posix())
    print(json.dumps(dict(archive=str(archive),sha256=study.sha(archive),bytes=archive.stat().st_size,files=len(manifest['files']),selected=summary['selected'],retained=summary['retained_initialization_by_variant'])))


if __name__=='__main__':main()
