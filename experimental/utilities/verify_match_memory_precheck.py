"""Independent arithmetic replay of the frozen input-only capacity screen."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'releases/matched_memory_screen_20261119'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    source=DATA/'remote_preflight.json'
    assert sha(source)=='6435eae299329de10c607e6cf374462f6cf80c9bc6cc5ad2348389dc5355edc3'
    report=read(source);frozen=read(ROOT/'releases/qe_capacity_20261119/completed.json')
    assert report['SCFs_launched']==report['models_launched']==0 and report['formal_outputs_absent']
    assert report['expected_production_SCFs']==4329 and len(report['panels'])==18
    for name,digest in report['source_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==digest
    prior={(r['system'],r['case']):r for r in frozen['rows']}
    seen=set();blocked=0
    for row in report['panels']:
        e=row['estimate'];key=(e['system'],row['case']);assert key not in seen;seen.add(key)
        old=prior[key]
        for field in ['atoms','cutoff_Ry','bands','kmesh','kspin_points','single_wfc_bytes','buffered_wfc_bytes']:
            assert e[field]==old[field]
        assert abs(e['volume_bohr3']-old['volume_bohr3'])<1e-7
        waves=math.floor(e['volume_bohr3']*e['cutoff_Ry']**1.5/(6*math.pi**2)+.5)
        single=16*e['bands']*waves;buffered=single*(1+e['kspin_points'])
        assert (waves,single,buffered)==(e['estimated_plane_waves'],e['single_wfc_bytes'],e['buffered_wfc_bytes'])
        budget=max(0,row['visible_memory_bytes']['MemAvailable']-32*1024**3)
        assert row['available_after_reserve_bytes']==budget
        assert row['passed_negative_screen']==(buffered<=budget)
        assert not row['policy']['complete_peak_memory_validated'] and not row['policy']['container_allocation_validated']
        blocked+=not row['passed_negative_screen']
    assert seen==set(prior) and blocked==12
    model=read(DATA/'model_preflight.json')
    assert model['model_precision_variants']==36 and model['model_material_jobs']==108 and model['cases']==648
    assert model['SCFs_launched']==model['models_launched']==0
    assert sha(DATA/'locked_model_plan.json')==model['locked_model_plan_sha256']=='e841ba2c9fe4990e2269eb33739ec9b87f5afc9cecfd21b89ff193d5e9aff362'
    for name,digest in model['sources_sha256'].items():assert sha(ROOT/'experimental/.original'/name)==digest
    result=dict(passed=True,source_sha256=sha(source),panels_recomputed=18,rejected_panels=blocked,
        all_4329_SCFs_retained=True,model_plan_identical_to_previous_version=True,
        complete_peak_memory_validated=False,actual_relaxed_references_available=False,
        scope='Local independent arithmetic replay of cubic-fixture memory estimates; no physical accuracy or production-capacity claim.')
    path=DATA/'local_verified.json'
    with path.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
