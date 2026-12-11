"""Independent stdlib-only coverage/hash review of input-only preflight archive."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import collections
import hashlib
import json
import math
import zipfile

ROOT=Path(__file__).resolve().parents[2]
ARCHIVE=ROOT/'artifacts/physical-study-20261117/qe_phonon_fftw_input_preflight_20261119.zip'
PREFIX='results/qe_phonon_fftw_input_preflight_20261119/'
OUT=ROOT/'releases/qe_phonon_input_preflight_20261119'
SYSTEMS=('SrMnO3','LaMnO3','CsPbI3_black')
CASES={'sc1_d010':(1,.01,6),'sc1_d005':(1,.005,6),'sc2_d005':(2,.005,3),
       'sc3_d005':(3,.005,2),'sc3_d0025':(3,.0025,2),'sc3_d00125':(3,.00125,2)}
sha=lambda data:hashlib.sha256(data).hexdigest()
digest=lambda value:sha(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def verify():
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(set(z.namelist()))
        manifest=json.loads(z.read('manifest.json'))
        assert set(manifest)==set(z.namelist())-{'manifest.json'}
        for name,expected in manifest.items():assert sha(z.read(name))==expected,name
        load=lambda name:json.loads(z.read(PREFIX+name))
        p=load('protocol.json');end=load('completed.json');records=load('input_records.json');fixtures=load('fixtures.json')
        assert end['passed'] and end['inputs_checked']==len(records)==4329
        assert end['production_authorized'] is False and end['final_relaxed_geometries_tested'] is False and end['SCFs_launched']==0
        for name,field in [('protocol.json','protocol_sha256'),('input_records.json','input_records_sha256'),('fixtures.json','fixtures_sha256')]:
            assert sha(z.read(PREFIX+name))==end[field]
        assert p['source_sha256']==end['source_sha256']
        for name,expected in p['source_sha256'].items():assert sha(z.read('scripts/'+name))==expected
        for name,expected in end['metadata_sha256'].items():assert sha(z.read(name))==expected
        assert sha(z.read('results/qe_relaxed_references_20261117/protocol.json'))==p['reference_protocol_sha256']
        assert sha(z.read('results/qe_distortion_grid_20261117/protocol.json'))==p['grid_protocol_sha256']
        assert p['required_pairs']==[2,3,4] and len(p['pairs'])==5
        assert {c['name']:(c['repeats'][0],c['distance_A'],c['kmesh'][0]) for c in p['cases']}==CASES
        assert len({(r['system'],r['key']) for r in records})==4329
        assert set(fixtures)==set(SYSTEMS)
        checked_panels=0
        for system in SYSTEMS:
            fixture=fixtures[system]['record'];assert len(fixture['numbers'])==len(fixture['positions_A'])==40
            assert digest(fixture)==fixtures[system]['record_sha256']
            rows=[r for r in records if r['system']==system];assert len(rows)==1443
            assert collections.Counter(r['atoms'] for r in rows)=={40:481,320:241,1080:721}
            baselines=[r for r in rows if r['displacement'] is None]
            assert {r['key'] for r in baselines}=={'baseline_sc1','baseline_sc2','baseline_sc3'}
            for row in rows:
                n,h,k=CASES[row['case']]
                assert row['atoms']==40*n**3 and row['repeats']==[n]*3 and row['kmesh']==[k]*3 and n*k==6
                assert row['all_cards_unchanged'] and row['only_declared_namelists_changed']
                for field in ['original_input_sha256','candidate_input_sha256','identity_sha256','mapping_sha256']:
                    assert len(row[field])==64 and set(row[field])<=set('0123456789abcdef')
                if system=='CsPbI3_black':assert row['nonspin_byte_identical'] is True and row['original_input_sha256']==row['candidate_input_sha256']
                else:assert row['nonspin_byte_identical'] is None and row['original_input_sha256']!=row['candidate_input_sha256']
                if row['displacement'] is None:assert row['distance_A'] is None
            for case,(n,h,k) in CASES.items():
                group=[r for r in rows if r['case']==case and r['displacement'] is not None]
                assert len(group)==240 and len({r['identity_sha256'] for r in group})==1 and len({r['mapping_sha256'] for r in group})==1
                keys=set();representatives=set()
                for row in group:
                    disp=row['displacement'];vector=disp['vector_A'];atom=disp['number']
                    assert 0<=atom<40*n**3 and len(vector)==3 and all(math.isfinite(v) for v in vector)
                    axes=[i for i,v in enumerate(vector) if v!=0];assert len(axes)==1
                    axis=axes[0];sign=1 if vector[axis]>0 else -1
                    assert abs(abs(vector[axis])-h)<1e-15 and row['distance_A']==h
                    keys.add((atom,axis,sign));representatives.add(atom)
                assert len(representatives)==40 and keys=={(i,a,s) for i in representatives for a in range(3) for s in [-1,1]}
                checked_panels+=1
        assert end['nonspin_byte_identical']==1443 and checked_panels==18
        replay=load('available_output_replay.json')
        assert replay['production_authorized'] is False and replay['outputs_replayed']==len(replay['checks'])==8
        assert replay['runtime_source_sha256']==p['source_sha256']['qe_phonon_fftw_runtime_20261119.py']
        receipt=dict(verified=True,archive_sha256=sha(ARCHIVE.read_bytes()),members=len(manifest)+1,
                     checked_inputs=4329,checked_displacement_panels=18,checked_full_cartesian_displacements=4320,
                     shared_baselines=9,nonspin_byte_identical=1443,magnetic_declared_adaptations=2886,
                     extra_completed_output_replays=8,production_authorized=False,
                     scope='Independent coverage and evidence-hash audit; input transformations were compared by the recorded preflight. Cubic fixtures are not relaxed physical references.',
                     protocol_sha256=end['protocol_sha256'],verifier_sha256=sha(Path(__file__).read_bytes()))
        OUT.mkdir(parents=True,exist_ok=True)
        for name,value in [('verified.json',receipt),('completed.json',end),('protocol.json',p),('available_output_replay.json',replay)]:
            (OUT/name).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(receipt,indent=2))


if __name__=='__main__':verify()
