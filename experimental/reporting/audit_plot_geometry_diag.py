"""Replay diagnostic masks against original analysis and plot their causes."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import collections
import hashlib
import json
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/GenSIvePFS/users/yzhding/srt')
BASE=ROOT/'results/cspbi3_geometry_failure_diagnostic_20261118'
MD=ROOT/'results/npt_heating_cooling_20261117'
GEO=ROOT/'results/npt_observables_20261117'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
protocol=read(BASE/'protocol.json');result=read(BASE/'completed.json')
assert result['protocol_sha256']==sha(BASE/'protocol.json')
assert protocol['census_sha256']==sha(BASE/'existing_geometry_census.json')
verified=[]
for row in result['cases']:
    case=row['case'];base=ROOT/case['base']
    assert sha(base/'completed.json')==case['completion_sha256']
    for name,digest in row['trajectory_chunks_sha256'].items():assert sha(base/name)==digest
    geometry=GEO/case['job_key']/base.name
    completion=read(geometry/'completed.json')
    assert completion['source_completion_sha256']==case['completion_sha256']
    assert sha(geometry/'geometry.jsonl')==completion['artifact_sha256']['geometry.jsonl']
    original={r['time_ps']:r for r in [json.loads(line) for line in (geometry/'geometry.jsonl').read_text().splitlines()]}
    for frame in row['frames']:
        prior=original[frame['time_ps']]
        assert prior['production'] and prior['fully_valid']==frame['fully_valid']
        assert prior['corner_sharing_topology']==frame['corner_sharing']
        np.testing.assert_allclose(prior['local_valid_fraction'],1-frame['local_invalid_sites']/frame['sites'],atol=1e-12,rtol=0)
    verified.append(dict(job=case['job_key'],stage=case['stage_index'],frames=len(row['frames']),
                         original_geometry_completion_sha256=sha(geometry/'completed.json')))
census=read(BASE/'existing_geometry_census.json')['stages']
census_totals={key:sum(r[key] for r in census) for key in ['frames','fully_valid','exceptions','topology_invalid','any_local_invalid']}
summary=[]
for row in result['cases']:
    case=row['case'];summary.append(dict(job=case['job_key'],temperature_K=case['stage']['temperature_K'],
                                       duration_ps=case['stage']['duration_ps'],**row['summary']))
labels=[('Frozen MACE' if 'frozen_mace' in r['job'] else 'Fusion seed17')+f" | {r['duration_ps']:g} ps | {r['temperature_K']} K" for r in summary]
causes=['shell_gap','opposite_angle','orientation_fit']
matrix=np.array([[r['cause_frames'][c] for c in causes]+[r['topology_invalid_frames']] for r in summary])
fig,axes=plt.subplots(1,2,figsize=(11,5),gridspec_kw={'width_ratios':[1.45,1]},constrained_layout=True)
axes[0].imshow(matrix,vmin=0,vmax=16,cmap='YlOrRd',aspect='auto')
for i in range(8):
    for j in range(4):axes[0].text(j,i,f'{matrix[i,j]}/16',ha='center',va='center',fontsize=9,color='white' if matrix[i,j]>9 else 'black')
axes[0].set_yticks(range(8),labels,fontsize=8)
axes[0].set_xticks(range(4),['Shell gap\n< 1.15','Opposite angle\n< 140°','Orientation fit\nRMS > 0.25','Corner-sharing\ncriterion fails'],fontsize=8)
axes[0].set_title('Selected frames failing each criterion',fontsize=11)
y=np.arange(8)
axes[1].barh(y,[100*r['local_invalid_site_fraction'] for r in summary],color=['#315e81' if 'frozen_mace' in r['job'] else '#bd6b4c' for r in summary])
axes[1].set_yticks(y,[]);axes[1].invert_yaxis();axes[1].set_ylim(7.5,-.5)
axes[1].set_xlabel('Local sites failing any shape criterion (%)')
axes[1].set_xlim(0,46);axes[1].set_title('Site fractions in the same selected frames',fontsize=11)
for i,r in enumerate(summary):axes[1].text(100*r['local_invalid_site_fraction']+.6,i,f"{100*r['local_invalid_site_fraction']:.2f}%",va='center',fontsize=9)
axes[1].grid(axis='x',alpha=.15)
fig.savefig(BASE/'geometry_failure_causes.png',dpi=220);plt.close(fig)
audit=dict(source_completion_sha256=sha(BASE/'completed.json'),replayed_original_frames=verified,
           frozen_census_stage_count=len(census),frozen_census_frame_counts=census_totals,
           selected_case_summaries=summary,figure_sha256=sha(BASE/'geometry_failure_causes.png'),
           interpretation='At 750 K every selected frame has at least one invalid local shape. Frozen MACE preserves the six-neighbor corner-sharing criterion in these frames, whereas fusion seed17 has some topology-criterion failures. Neighbor ambiguity and local distortion are not proof of physical bond breaking or a thermodynamic phase transition.',
           limits='16 time-stratified correlated frames per case, one velocity seed, two models, two dwell budgets. Cause categories overlap. Existing validity thresholds and scientific acceptance remain unchanged.')
(BASE/'independent_audit.json').write_text(json.dumps(audit,indent=2))
files=[p for p in BASE.iterdir() if p.suffix in ['.json','.png']]
files += [ROOT/'experimental/.original'/n for n in ['diagnose_cspbi3_geometry_validity.py','audit_plot_geometry_diagnostic_20261118.py']]
manifest={str(p.relative_to(ROOT)):sha(p) for p in files}
with zipfile.ZipFile(BASE/'geometry_diagnostic_evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
    for path in files:z.write(path,str(path.relative_to(ROOT)))
    z.writestr('manifest.json',json.dumps(manifest,indent=2))
print(json.dumps(dict(original_frames_replayed=sum(r['frames'] for r in verified),
                      census_stages=len(census),census_counts=census_totals,
                      archive_sha256=sha(BASE/'geometry_diagnostic_evidence.zip'))))
