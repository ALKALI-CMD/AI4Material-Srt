"""Independently check the six-case archive without loading either ML model."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile


def sha(data):return hashlib.sha256(data).hexdigest()


def verify(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        j=lambda name:json.loads(z.read(name))
        done=j('completed.json');protocol=j('protocol.json')
        assert done['protocol_sha256']==sha(z.read('protocol.json'))
        assert done['source_snapshot_sha256']==sha(z.read('source_snapshot.zip'))
        with zipfile.ZipFile(io.BytesIO(z.read('source_snapshot.zip'))) as source:
            assert source.testzip() is None
            assert set(source.namelist())==set(protocol['sources'])
            for name,h in protocol['sources'].items():assert sha(source.read(name))==h
            reference=json.loads(source.read('examples/original_mace_reference.json'))
        expected={(m,s) for m in ['mace-mp','chgnet'] for s in ['SrMnO3','LaMnO3','CsPbI3']}
        assert {(r['model'],r['material']) for r in done['cases']}==expected
        rows=[]
        for item in done['cases']:
            prefix=item['model']+'__'+item['material']+'/'
            receipt=j(prefix+'completed.json')
            for name,h in receipt['artifacts'].items():assert sha(z.read(prefix+name))==h
            p=j(prefix+'result.json');r=p['result'];structure=p['structure']
            assert p['source_code_sha256']==protocol['sources']['attribute_structure.py']
            assert p['checkpoint_sha256']==protocol['checkpoints'][item['model']]['sha256']
            assert p['source_sha256']==protocol['sources']['examples/'+item['material']+'.extxyz']
            assert [level['points'] for level in r['levels']]==[33,65]
            values=r['attribution_eV'];n=len(values)
            assert n==len(r['keys'])==len(r['distances_A'])==len(r['endpoints_A'])
            order=sorted(range(n),key=lambda k:-abs(values[k]))
            assert order==r['ranking_edge_ids']
            assert all(math.isfinite(v) for v in values)
            geom_max=0.;allocation=[0.]*len(structure['symbols'])
            for k,(i,jj,s) in enumerate(r['keys']):
                a=structure['positions_A'][i]
                b=[structure['positions_A'][jj][c]+sum(s[t]*structure['cell_A'][t][c] for t in range(3)) for c in range(3)]
                distance=math.sqrt(sum((b[c]-a[c])**2 for c in range(3)))
                geom_max=max(geom_max,abs(distance-r['distances_A'][k]),
                             max(abs(v-w) for x,y in zip([a,b],r['endpoints_A'][k]) for v,w in zip(x,y)))
                allocation[i]+=values[k]/2;allocation[jj]+=values[k]/2
            assert geom_max<1e-12
            assert allocation==r['endpoint_allocation_eV']
            table=list(csv.DictReader(io.StringIO(z.read(prefix+'edges.csv').decode('utf-8-sig'))))
            assert len(table)==n
            for rank,(edge,t) in enumerate(zip(order,table),1):
                i,jj,s=r['keys'][edge]
                assert [int(t[k]) for k in ['rank','edge_id','i','j']]==[rank,edge,i,jj]
                assert [int(t[k]) for k in ['image_x','image_y','image_z']]==s
                assert [t[k] for k in ['element_i','element_j']]==[structure['symbols'][i],structure['symbols'][jj]]
                assert float(t['signed_attribution_eV'])==values[edge]
                assert float(t['distance_A'])==r['distances_A'][edge]
            for level in r['levels']:
                delta=level['energy_full_eV']-level['energy_closed_eV']
                residual=math.fsum(level['attribution_eV'])-delta
                assert abs(residual-level['completeness_residual_eV'])<1e-10
                assert abs(abs(residual)/max(abs(delta),1)-level['relative_residual'])<1e-12
            assert r['numerical_check']['finest_completeness_passed']==(r['levels'][-1]['relative_residual']<=1e-3)
            selected=r['interventions']['attribution_top']['edge_ids']
            nearest=r['interventions']['nearest']['edge_ids']
            assert selected==order[:10]
            assert nearest==sorted(range(n),key=lambda k:r['distances_A'][k])[:10]
            for response in r['interventions'].values():
                assert abs(math.fsum(values[k] for k in response['edge_ids'])-response['signed_attribution_sum_eV'])<1e-12
                assert r['levels'][-1]['energy_full_eV']-response['energy_deleted_eV']==response['signed_response_eV']
            row=dict(model=item['model'],material=item['material'],edges=n,geometry_max_error_A=geom_max,
                     finest_relative_residual=r['levels'][-1]['relative_residual'],all_export_fields_verified=True,
                     full_gate_vs_ungated_difference_eV=r['full_gate_vs_ungated_difference_eV'])
            if item['model']=='mace-mp':
                old=reference[item['material']];level=r['levels'][0]
                assert old['keys']==r['keys']
                errors=dict(attribution=max(abs(a-b) for a,b in zip(level['attribution_eV'],old['attribution'])),
                            full_energy=abs(level['energy_full_eV']-old['energy_full']),
                            closed_energy=abs(level['energy_closed_eV']-old['energy_closed']))
                assert max(errors.values())<=1e-8
                assert errors==item['original_33_point_replay_differences_eV']
                row['original_replay_differences_eV']=errors
            rows.append(row)
        return dict(archive_sha256=sha(Path(path).read_bytes()),members=len(z.namelist()),cases=rows,
                    model_inference_repeated_locally=False,all_registered_cases_verified=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();result=verify(args.archive)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))
