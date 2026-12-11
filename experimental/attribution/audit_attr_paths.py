"""Independent full-panel audit from stored nodes; never imports the producer.

math.fsum replaces NumPy's reduction. Arithmetic comparison allowances are
separate from the unchanged 1e-8 eV replay and 1e-3 closure decision thresholds.
No rigorous quadrature bound, physical Hessian or independent material sample
count is inferred from nested integration grids.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import collections
import datetime
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[2]
PANEL=ROOT/'results/attribution_path_refinement_20261119'
OLD=ROOT/'results/attribution_external_panel_20261117'
OUT=ROOT/'results/attribution_path_full_audit_20261119'
TEST=Path(__file__).with_name('test_attribution_path_audit_20261119.py')
LEVELS=(33,65,129)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def require(condition,message):
    if not condition:raise ValueError(message)


def stable_sets(old):
    a=old['attribution'];d=old['distances_A']
    require(len(a)==len(d)==len(old['keys']) and len(a)>=10,'Invalid original edges')
    require(all(math.isfinite(x) for x in a+d),'Nonfinite original edges')
    return dict(top=sorted(range(len(a)),key=lambda i:-abs(a[i]))[:10],
                nearest=sorted(range(len(d)),key=lambda i:d[i])[:10])


def resolve_nodes(nodes,sets):
    require(set(nodes)=={'global','delete_top','delete_nearest'},'Missing or extra path')
    require('alias' not in nodes['global'] and 'alias' not in nodes['delete_top'],'Invalid primary path alias')
    same=set(sets['top'])==set(sets['nearest'])
    if same:require(nodes['delete_nearest']==dict(alias='delete_top'),'Same-set deletion must use declared alias')
    else:require('alias' not in nodes['delete_nearest'],'Different sets cannot alias')
    paths=dict(nodes)
    if same:paths['delete_nearest']=paths['delete_top']
    for name,value in paths.items():
        require(set(value)=={'energies_eV','projected_derivatives_eV'},'Unexpected node schema '+name)
        energy=value['energies_eV'];gradient=value['projected_derivatives_eV']
        require(len(energy)==len(gradient)==129,'Incomplete path '+name)
        require(all(len(v)==3 for v in gradient),'Invalid projection shape '+name)
        require(all(type(x) in (int,float) and math.isfinite(x) for x in energy+[x for v in gradient for x in v]),'Nonfinite path '+name)
    return paths


def trapezoid(values,points):
    require(len(values)==129 and points in LEVELS,'Invalid nested grid')
    step=128//(points-1);sample=values[::step]
    terms=[(a+b)/(2*(points-1)) for a,b in zip(sample,sample[1:])]
    return math.fsum(terms),math.fsum(abs(v) for v in terms)


def close(a,b,scale):
    # A conservative floating-point reduction comparison, not SCF/model or
    # quadrature acceptance. Original scientific decisions are checked below.
    allowance=512*math.ulp(1.)*max(1.,scale)
    require(math.isfinite(a) and math.isfinite(b) and abs(a-b)<=allowance,
            f'Independent scalar reduction differs: {a}, {b}, allowance {allowance}')
    return abs(a-b)


def audit_case(old,new):
    sets=stable_sets(old);paths=resolve_nodes(new['nodes'],sets)
    require(all(new['prior'][target]==old[source] for target,source in [('model','model_name'),('sample','sample'),('formula','formula')]),'Original metadata changed')
    require(new['prior']['sets']==sets,'Original stable-sort edge selection changed')
    require([r['points'] for r in new['levels']]==list(LEVELS),'Incomplete refinement levels')
    require(new['integration_error_bound_established'] is False,'Unestablished integration bound asserted')
    full=paths['global']['energies_eV'][-1];closed=paths['global']['energies_eV'][0]
    endpoints={s:full-paths['delete_'+s]['energies_eV'][-1] for s in sets}
    ten=[r for r in old['interventions']['rows'] if r['k']==10]
    require(len(ten)==1,'Missing original k=10 result');ten=ten[0]
    replay=dict(full_energy_eV=abs(full-old['energy_full']),closed_energy_eV=abs(closed-old['energy_closed']))
    for name,ids in sets.items():
        values=[old['attribution'][i] for i in ids];signed=math.fsum(values);absolute=math.fsum(abs(v) for v in values)
        response=ten['delta_top' if name=='top' else 'delta_nearest']
        original=dict(signed_sum_eV=signed,sum_absolute_eV=absolute,response_absolute_eV=response,
                      cancellation_fraction=1-abs(signed)/absolute if absolute else None,
                      positive=sum(v>0 for v in values),negative=sum(v<0 for v in values),magnitude_mismatch_eV=abs(abs(signed)-response))
        require(original==new['prior'][name],'Original selected values or signs changed')
        replay[name+'_path_start_eV']=abs(paths['delete_'+name]['energies_eV'][0]-full)
        replay[name+'_absolute_response_eV']=abs(abs(endpoints[name])-response)
    levels=[];differences=[];scales=[]
    for level,saved in zip(LEVELS,new['levels']):
        integrals={};scale=1.
        for path,value in paths.items():
            columns=[trapezoid([v[i] for v in value['projected_derivatives_eV']],level) for i in range(3)]
            integrals[path]=[v[0] for v in columns];scale=max(scale,*(v[1] for v in columns))
        scales.append(scale)
        total=integrals['global'][2];global_closure=abs(total-(full-closed))/max(abs(full-closed),1e-12)
        record=dict(points=level,global_projected_integrals_eV=integrals['global'],global_closure_relative=global_closure)
        for a,b in zip(integrals['global'],saved['global_projected_integrals_eV']):differences.append(close(a,b,scale))
        differences.append(close(global_closure,saved['global_closure_relative'],scale/max(abs(full-closed),1e-12)))
        for i,name in enumerate(['top','nearest']):
            a=integrals['global'][i];d=integrals['delete_'+name][i];endpoint=endpoints[name]
            result=dict(global_attribution_sum_eV=a,deletion_path_integral_eV=d,signed_endpoint_response_eV=endpoint,
                        global_minus_endpoint_eV=a-endpoint,global_minus_deletion_integral_eV=a-d,
                        deletion_closure_relative=abs(d-endpoint)/max(abs(endpoint),1e-12))
            require(set(result)==set(saved[name]),'Unexpected scalar result schema')
            for key,value in result.items():
                magnitude=scale/max(abs(endpoint),1e-12) if key=='deletion_closure_relative' else scale
                differences.append(close(value,saved[name][key],magnitude))
            record[name]=result
        if level==old['integration_points']:
            for name in sets:replay[name+'_original_global_integral_eV']=abs(record[name]['global_attribution_sum_eV']-new['prior'][name]['signed_sum_eV'])
            replay['all_original_global_integrals_eV']=abs(total-math.fsum(old['attribution']))
        levels.append(record)
    require(set(replay)==set(new['replay_differences']) and len(replay)==9,'Missing replay observable')
    for key,value in replay.items():differences.append(close(value,new['replay_differences'][key],max(scales)))
    replay_pass=all(v<=1e-8 for v in replay.values())
    closure_pass=levels[-1]['global_closure_relative']<=1e-3 and all(levels[-1][s]['deletion_closure_relative']<=1e-3 for s in sets)
    require(replay_pass==new['original_replay_passed'],'Original replay decision not reproduced')
    require(closure_pass==new['finest_path_closures_passed'],'Original closure decision not reproduced')
    records={}
    for i,name in enumerate(['top','nearest']):
        coarse,middle,fine=[v[name] for v in levels]
        gap=abs(fine['global_minus_endpoint_eV']);change=abs(fine['global_attribution_sum_eV']-middle['global_attribution_sum_eV'])
        records[name]=dict(signed_endpoint_response_eV=endpoints[name],global_sum_33_eV=coarse['global_attribution_sum_eV'],
             global_sum_65_eV=middle['global_attribution_sum_eV'],global_sum_129_eV=fine['global_attribution_sum_eV'],
             global_minus_endpoint_129_eV=fine['global_minus_endpoint_eV'],global_minus_delete_integral_129_eV=fine['global_minus_deletion_integral_eV'],
             deletion_closure_absolute_eV=abs(fine['deletion_path_integral_eV']-endpoints[name]),
             deletion_closure_relative=fine['deletion_closure_relative'],global_change_33_to_65_eV=abs(middle['global_attribution_sum_eV']-coarse['global_attribution_sum_eV']),
             global_change_65_to_129_eV=change,deletion_change_65_to_129_eV=abs(fine['deletion_path_integral_eV']-middle['deletion_path_integral_eV']),
             empirical_change_to_gap_ratio=change/gap if gap else None,original_negative_edges=new['prior'][name]['negative'])
    interval_defects={}
    for name,path in paths.items():
        index=2 if name=='global' else (0 if name=='delete_top' else 1);direction=1 if name=='global' else -1
        e=path['energies_eV'];v=[row[index] for row in path['projected_derivatives_eV']]
        defects=[direction*(a+b)/256-(right-left) for a,b,left,right in zip(v,v[1:],e,e[1:])]
        interval_defects[name]=dict(maximum_absolute_eV=max(map(abs,defects)),sum_absolute_eV=math.fsum(map(abs,defects)),signed_sum_eV=math.fsum(defects))
    return dict(original_replay_passed=replay_pass,finest_path_closures_passed=closure_pass,
                maximum_scalar_reduction_difference=max(differences),original_replay_max_eV=max(replay.values()),
                same_selected_sets=set(sets['top'])==set(sets['nearest']),selected=records,interval_trapezoid_defects=interval_defects,
                integration_error_bound_established=False)


def process(receipt):
    p=Path('/proc')/str(receipt['pid'])
    try:
        stat=(p/'stat').read_text().split(')')[1].split()
        cmd=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v]
    except FileNotFoundError:return dict(live=False,reason='missing_handle')
    ticks=int(stat[19]);state=stat[0]
    require(ticks==receipt['start_ticks'],'Process PID was reused')
    if state=='Z':return dict(live=False,reason='zombie',start_ticks=ticks)
    require(cmd==receipt['command'],'Process command changed')
    return dict(live=True,state=state,start_ticks=ticks,command=cmd)


def validate_sources(protocol):
    for name,digest in protocol['source_sha256'].items():require(sha(ROOT/name)==digest,'Audit dependency changed '+name)


def aggregate(rows):
    def distribution(values):
        return dict(n=len(values),minimum=min(values),median=statistics.median(values),maximum=max(values)) if values else dict(n=0)
    groups={}
    for material in ['SrMnO3','LaMnO3','CsPbI3']:
        selected=[r for r in rows if r['formula']==material]
        group=dict(cases=len(selected),same_selected_sets=sum(r['same_selected_sets'] for r in selected),
                   original_replay_failures=sum(not r['original_replay_passed'] for r in selected),
                   finest_closure_failures=sum(not r['finest_path_closures_passed'] for r in selected))
        for name in ['top','nearest']:
            vals=[r['selected'][name] for r in selected]
            group[name]=dict(endpoint_negative=sum(v['signed_endpoint_response_eV']<0 for v in vals),endpoint_zero=sum(v['signed_endpoint_response_eV']==0 for v in vals),endpoint_positive=sum(v['signed_endpoint_response_eV']>0 for v in vals),
                            absolute_gap_129_eV=distribution([abs(v['global_minus_endpoint_129_eV']) for v in vals]),
                            global_change_65_to_129_eV=distribution([v['global_change_65_to_129_eV'] for v in vals]),
                            empirical_change_to_gap_ratio=distribution([v['empirical_change_to_gap_ratio'] for v in vals if v['empirical_change_to_gap_ratio'] is not None]),
                            deletion_closure_absolute_eV=distribution([v['deletion_closure_absolute_eV'] for v in vals]))
        groups[material]=group
    return groups


def register():
    require(not OUT.exists(),'Inspect existing audit before registration')
    p=read(PANEL/'protocol.json');require(p['cases']==672 and p['levels']==list(LEVELS),'Unexpected full-panel contract')
    require(process(read(PANEL/'launch.json'))['live'] or (PANEL/'completed.json').exists(),'Producer stopped without completion')
    tests=subprocess.run([sys.executable,'-m','pytest','-q',str(TEST)],cwd=ROOT,capture_output=True,text=True)
    require(tests.returncode==0,'Audit tests failed: '+tests.stdout+tests.stderr)
    # Replay the complete four-case registered preflight before waiting on 672.
    pre=ROOT/'results/attribution_path_refinement_preflight_20261119_v2';end=read(pre/'completed.json');replays=[]
    for case in end['cases']:
        file=pre/case['file'];require(sha(file)==case['sha256'],'Preflight output changed')
        require(sha(OLD/'cases'/case['file'])==p['original_result_hashes'][case['file']],'Original preflight source changed')
        result=audit_case(read(OLD/'cases'/case['file']),read(file))
        replays.append(dict(file=case['file'],sha256=sha(file),audit=result))
    require(len(replays)==4,'Original preflight coverage changed')
    OUT.mkdir()
    dump(OUT/'preflight_replay.json',dict(cases=replays,component_tests=dict(exit_code=tests.returncode,stdout=tests.stdout,stderr=tests.stderr)))
    files=[Path(__file__),TEST,PANEL/'protocol.json',PANEL/'launch.json',OLD/'protocol.json',OLD/'completed.json',OUT/'preflight_replay.json']
    protocol=dict(at_utc=now(),cases=672,source_sha256={str(f.relative_to(ROOT)):sha(f) for f in files},
                  source_panel_protocol_sha256=sha(PANEL/'protocol.json'),source_launch=read(PANEL/'launch.json'),
                  scope='All 672 original combinations; independently reduce every stored node with Python math.fsum, preserve every original failure, bind case/weight/source identity.',
                  numerical_decisions=dict(original_replay_absolute_eV=1e-8,finest_closure_relative=1e-3),
                  arithmetic_comparison='512*ulp(1)*max(1, absolute-integral scale), propagated through relative closure denominators. This is not an integration-error allowance.',
                  limitations='No model gradients rerun; no rigorous quadrature bound, measured Hessian, physical causality, independent-sample inference or physical-gate approval.',
                  resources=dict(CUDA_VISIBLE_DEVICES='',threads=1))
    dump(OUT/'protocol.json',protocol);print(json.dumps(dict(registered=True,preflight_cases=4,protocol_sha256=sha(OUT/'protocol.json'))))


def run():
    protocol=read(OUT/'protocol.json');validate_sources(protocol)
    try:
        while True:
            state=process(protocol['source_launch'])
            if not state['live']:break
            dump(OUT/'status.json',dict(at_utc=now(),phase='waiting_for_full_672',producer=state,available_cases=len(list((PANEL/'cases').glob('*.json'))),pid=os.getpid()))
            time.sleep(30)
        validate_sources(protocol);p=read(PANEL/'protocol.json');end=read(PANEL/'completed.json');old_end=read(OLD/'completed.json')
        require(end['cases']==672 and end['protocol_sha256']==sha(PANEL/'protocol.json'),'Invalid full-panel completion')
        require(sha(PANEL/'summary.json')==end['summary_sha256'],'Summary changed')
        names=set(p['original_result_hashes'])
        require(len(names)==672 and names==set(end['results_sha256'])==set(old_end['results_sha256'])=={f.name for f in (PANEL/'cases').glob('*.json')},'Full matrix mismatch')
        for name,digest in p['source_sha256'].items():require(sha(ROOT/name)==digest,'Producer dependency changed '+name)
        samples={s['index']:s for s in p['samples']};runs={r['variant']+(f"_seed{r['seed']}" if r['seed'] is not None else ''):r for r in p['runs']}
        require(names=={f'{name}_sample{i:02}.json' for name in runs for i in samples},'Run/sample matrix changed')
        records=[];failures={}
        for filename in sorted(names):
            old_file=OLD/'cases'/filename;new_file=PANEL/'cases'/filename
            require(sha(old_file)==p['original_result_hashes'][filename]==old_end['results_sha256'][filename],'Original result changed '+filename)
            require(sha(new_file)==end['results_sha256'][filename],'New result changed '+filename)
            old=read(old_file);new=read(new_file)
            try:
                sample=samples[new['sample']];run=runs[new['model']]
                require(filename==f"{new['model']}_sample{new['sample']:02}.json" and new['model']==old['model_name'],'Changed case identity')
                require(new['run']==old['run']==run and new['source_id']==old['source_id']==sample['source_id'],'Changed weight/source identity')
                require(new['formula']==sample['formula'] and new['source_structure_sha256']==sample['structure_sha256'],'Changed geometry identity')
                require(new['protocol_sha256']==sha(PANEL/'protocol.json') and new['original_result_sha256']==sha(old_file),'Changed case provenance')
                result=audit_case(old,new)
                records.append(dict(file=filename,model=new['model'],sample=new['sample'],formula=new['formula'],source_result_sha256=sha(new_file),**result))
            except Exception as error:failures[filename]=repr(error)
        complete=len(records)==672 and not failures
        summary=dict(at_utc=now(),audit_completed=True,all_cases_independently_reduced=complete,expected_cases=672,audited_cases=len(records),failures=failures,
                     original_replay_failures=sum(not r['original_replay_passed'] for r in records),finest_closure_failures=sum(not r['finest_path_closures_passed'] for r in records),
                     maximum_scalar_reduction_difference=max((r['maximum_scalar_reduction_difference'] for r in records),default=None),
                     by_material=aggregate(records),integration_error_bound_established=False,physical_validation_complete=False,
                     protocol_sha256=sha(OUT/'protocol.json'),source_completion_sha256=sha(PANEL/'completed.json'))
        if complete:
            saved=read(PANEL/'summary.json')
            require(saved['completed_cases']==672 and saved['original_replay_passed']==672-summary['original_replay_failures'] and saved['finest_path_closures_passed']==672-summary['finest_closure_failures'],'Aggregate decisions changed')
        validate_sources(protocol);dump(OUT/'case_audits.json',records);dump(OUT/'completed.json',summary)
        files=[OUT/'protocol.json',OUT/'preflight_replay.json',OUT/'case_audits.json',OUT/'completed.json',OUT/'launch.json',Path(__file__),TEST,PANEL/'protocol.json',PANEL/'launch.json',PANEL/'summary.json',PANEL/'completed.json',OLD/'protocol.json',OLD/'completed.json',OLD/'summary.json']
        files += [PANEL/'cases'/name for name in sorted(names)]+[OLD/'cases'/name for name in sorted(names)]
        files += [ROOT/name for name in p['source_sha256'] if name.endswith('.py')]
        manifest={str(f.relative_to(ROOT)):sha(f) for f in files}
        with zipfile.ZipFile(OUT/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
            for name in manifest:z.write(ROOT/name,name)
            z.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
        dump(OUT/'archive_receipt.json',dict(sha256=sha(OUT/'evidence.zip'),files=len(manifest),all_cases_independently_reduced=complete))
        dump(OUT/'status.json',dict(at_utc=now(),phase='complete',audit_complete=complete,pid=os.getpid()))
    except Exception as error:
        dump(OUT/'failed.json',dict(at_utc=now(),error=repr(error),pid=os.getpid()));raise


def launch():
    p=read(OUT/'protocol.json');validate_sources(p);require(not (OUT/'launch.json').exists(),'Do not restart automatically')
    command=[str(ROOT/'.venv-gpu/bin/python'),str(Path(__file__).resolve()),'--run']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    with (OUT/'worker.log').open('xb') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    ticks=int((Path('/proc')/str(child.pid)/'stat').read_text().split(')')[1].split()[19])
    receipt=dict(at_utc=now(),pid=child.pid,start_ticks=ticks,command=command,protocol_sha256=sha(OUT/'protocol.json'))
    dump(OUT/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['register','launch','run'],nargs='?');parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.run or args.action=='run':run()
    elif args.action=='register':register()
    elif args.action=='launch':launch()
    else:parser.error('Choose an action')
