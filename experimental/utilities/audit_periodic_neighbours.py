"""Independent periodic-neighbour/bridge checks on three frames per fixed stage.

All image candidates are enumerated with a singular-value exclusion bound.
Orientation/Q2 are only a same-library replay; graph and angle checks are new.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import collections
import datetime
import hashlib
import itertools
import json
import os
import subprocess
import sys
import zipfile
import numpy as np
from ase import Atoms
import perovskite_geometry as geometry

ROOT = Path('/GenSIvePFS/users/yzhding/srt')
MD = ROOT/'results/npt_heating_cooling_20261117'
OBS = ROOT/'results/npt_observables_20261117'
PARENT = ROOT/'results/npt_spatial440_audit_20261118'
OUT = ROOT/'results/periodic_neighbour_audit_20261118'
read = lambda p: json.loads(p.read_text())
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
MATCHINGS = sorted({tuple(sorted(tuple(sorted((p[i],p[i+1]))) for i in [0,2,4]))
                    for p in itertools.permutations(range(6))})
assert len(MATCHINGS) == 15


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def dump(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False))
    temporary.replace(path)


def enumerate_images(atoms, b_ids, x_ids, cutoff):
    cell = atoms.cell.array
    inverse = np.linalg.inv(cell)
    smallest = np.linalg.svd(cell,compute_uv=False)[-1]
    radius = max(1,int(np.floor(cutoff/smallest-.5))+1)
    assert smallest*(radius+.5) > cutoff
    shifts = np.array(list(itertools.product(range(-radius,radius+1),repeat=3)),dtype=int)
    result = {}
    for b in b_ids:
        difference = atoms.positions[x_ids]-atoms.positions[b]
        center = np.rint(difference@inverse).astype(int)
        images = shifts[None,:,:]-center[:,None,:]
        vectors = difference[:,None,:]+images@cell
        distances = np.sqrt(np.sum(vectors*vectors,axis=2))
        xi, si = np.where(distances < cutoff)
        rows = [dict(index=int(x_ids[x]),shift=images[x,s].copy(),vector=vectors[x,s].copy(),
                     distance=float(distances[x,s])) for x,s in zip(xi,si)]
        rows.sort(key=lambda r:(round(r['distance'],8),r['index'],tuple(r['shift'])))
        result[int(b)] = rows
    return result, dict(radius=radius,cutoff_A=float(cutoff),excluded_image_lower_bound_A=float(smallest*(radius+.5)))


def graph_and_angles(atoms, reference):
    symbols = np.array(atoms.get_chemical_symbols())
    bids = np.asarray(reference['b_atom_indices'])
    xids = np.flatnonzero(symbols==reference['x_symbol'])
    affine = np.linalg.solve(np.array(reference['cell_A']),atoms.cell.array)
    cutoff = reference['neighbour_cutoff_A']*np.linalg.svd(affine,compute_uv=False).max()
    shells, proof = enumerate_images(atoms,bids,xids,cutoff)
    if any(len(shells[int(b)]) < 7 for b in bids):
        return dict(available=False,reason='insufficient_candidates',counts={str(b):len(shells[int(b)]) for b in bids},proof=proof)
    edges, site_values = collections.defaultdict(list), []
    for b in bids:
        selected = shells[int(b)][:6]
        vectors = np.array([r['vector'] for r in selected])
        length = np.sqrt(np.sum(vectors*vectors,axis=1))
        unit = vectors/length[:,None]
        cosine = unit@unit.T
        matching = min(MATCHINGS,key=lambda pairs:sum(1+cosine[a,c] for a,c in pairs))
        angles = [np.degrees(np.arccos(np.clip(cosine[a,c],-1,1))) for a,c in matching]
        site_values.append(dict(atom_index=int(b),neighbour_atom_indices=[r['index'] for r in selected],
                                neighbour_image_shifts=[r['shift'].tolist() for r in selected],
                                bond_lengths_A=length.tolist(),minimum_opposite_angle_degrees=float(min(angles)),
                                seventh_to_sixth_distance_ratio=shells[int(b)][6]['distance']/float(max(length))))
        for row in selected:
            edges[row['index']].append((int(b),row['shift'],row['vector']))
    bridge_keys, angles = [], []
    for x in xids:
        adjacent = edges[int(x)]
        if len(adjacent)==2:
            (a,sa,va),(b,sb,vb)=adjacent
            delta=sa-sb
            bridge_keys.append(min((a,b,*delta.tolist()),(b,a,*(-delta).tolist())))
            angles.append(float(np.degrees(np.arccos(np.clip(np.dot(va,vb)/np.linalg.norm(va)/np.linalg.norm(vb),-1,1)))))
    count = collections.Counter(bridge_keys)
    topology = all(len(edges[int(x)])==2 for x in xids) and max(count.values(),default=0)==1
    return dict(available=True,sites=site_values,x_coordination={str(int(x)):len(edges[int(x)]) for x in xids},
                corner_sharing_topology=topology,maximum_anions_shared_by_a_B_pair=max(count.values(),default=0),
                mean_BXB_angle_degrees=float(np.mean(angles)) if angles else None,proof=proof)


def component_test():
    base=Atoms('CsPbI3',scaled_positions=[[0,0,0],[.5,.5,.5],[.5,.5,0],[.5,0,.5],[0,.5,.5]],cell=np.eye(3)*4,pbc=True)
    rng=np.random.default_rng(1320044)
    records=[]
    for repeat in [(1,1,1),(2,3,2)]:
        for skew in [False,True]:
            for translated in [False,True]:
                for rattle in [False,True]:
                    atoms=base.repeat(repeat)
                    if skew:
                        atoms.set_cell(atoms.cell.array@np.array([[1.,.07,.03],[.02,1.03,0],[0,.04,.98]]),scale_atoms=True)
                    if rattle:
                        atoms.positions+=rng.normal(scale=.03,size=atoms.positions.shape)
                    if translated:
                        atoms.positions+=rng.integers(-3,4,size=(len(atoms),3))@atoms.cell.array
                    names=np.array(atoms.get_chemical_symbols());bids=np.flatnonzero(names=='Pb');xids=np.flatnonzero(names=='I')
                    cutoff=1.3*(atoms.get_volume()/len(bids))**(1/3)
                    independent,proof=enumerate_images(atoms,bids,xids,cutoff)
                    original=geometry.neighbour_records(atoms,'Pb','I',cutoff)
                    for b in bids:
                        left,right=independent[int(b)],original[int(b)]
                        assert len(left)==len(right)
                        assert [(r['index'],r['shift'].tolist()) for r in left]==[(r['index'],r['shift'].tolist()) for r in right]
                        np.testing.assert_allclose([r['vector'] for r in left],[r['vector'] for r in right],atol=1e-10,rtol=1e-10)
                    if repeat==(1,1,1):
                        assert len({r['index'] for r in independent[1][:6]})==3
                    records.append(dict(repeat=repeat,skew=skew,translated=translated,rattle=rattle,passed=True,proof=proof))
    folder=ROOT/'results/periodic_neighbour_component_tests_20261118';folder.mkdir(exist_ok=True)
    path=folder/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
    dump(path,dict(at_utc=now(),tests=16,passed=16,cases=records,source_sha256=sha(Path(__file__)),geometry_source_sha256=sha(Path(geometry.__file__))))
    print(json.dumps(dict(tests=16,passed=16,path=str(path))))


def register():
    assert not OUT.exists()
    tests=[p for p in (ROOT/'results/periodic_neighbour_component_tests_20261118').glob('*.json')
           if read(p)['source_sha256']==sha(Path(__file__)) and read(p)['passed']==16]
    assert tests
    end=read(PARENT/'completed.json');assert end['selected_stages']==end['passed_stages']==440
    cases=[]
    for case in read(PARENT/'protocol.json')['cases']:
        folder=OBS/case['relative_folder'];completed=read(folder/'completed.json')
        assert sha(folder/'completed.json')==case['geometry_completion_sha256']
        assert sha(folder/'geometry_arrays.npz')==completed['artifact_sha256']['geometry_arrays.npz']
        with np.load(folder/'geometry_arrays.npz',allow_pickle=False) as z:times=z['time_ps'].copy()
        production=np.flatnonzero(times>case['stage']['equilibration_ps'])
        indices=production[np.linspace(0,len(production)-1,3).round().astype(int)]
        assert len(set(indices))==3
        cases.append(dict(case,frame_indices=indices.tolist(),frame_times_ps=times[indices].tolist()))
    dependencies=[MD/'protocol.json',OBS/'protocol.json',PARENT/'protocol.json',PARENT/'completed.json',sorted(tests)[-1]]
    OUT.mkdir();(OUT/'cases').mkdir()
    protocol=dict(at_utc=now(),cases=cases,stages=440,frames=1320,source_sha256=sha(Path(__file__)),
                  geometry_source_sha256=sha(Path(geometry.__file__)),dependencies_sha256={str(p.relative_to(ROOT)):sha(p) for p in dependencies},
                  numeric_tolerance=dict(atol=1e-8,rtol=1e-9),
                  scope='Three deterministic production-time frames per fixed stage: first, midpoint, last. '
                        'Retain invalid frames. Independently enumerate periodic images, first-shell identities, '
                        'shell separation, opposite-pair minimum angles, B-X-B bridge angles and corner-sharing graph. '
                        'Replay rotation/Q2 and validity against cached geometry using the existing geometry library. '
                        'The latter is not an independent orientation algorithm. Not a full-frame geometry audit, '
                        'physical bond energy, equilibrium or phase-transition validation.')
    dump(OUT/'protocol.json',protocol)
    print(json.dumps(dict(registered=True,frames=1320,protocol_sha256=sha(OUT/'protocol.json'))))


def verify(p):
    assert sha(Path(__file__))==p['source_sha256'] and sha(Path(geometry.__file__))==p['geometry_source_sha256']
    for name,digest in p['dependencies_sha256'].items():assert sha(ROOT/name)==digest


def run():
    p=read(OUT/'protocol.json');verify(p)
    jobs={j['key']:j for j in read(MD/'protocol.json')['jobs']}
    files=[OUT/'protocol.json',OUT/'launch.json',Path(__file__),Path(geometry.__file__)]+[ROOT/n for n in p['dependencies_sha256']]
    results=[]
    for number,case in enumerate(p['cases']):
        dump(OUT/'status.json',dict(phase='checking_geometry',pid=os.getpid(),at_utc=now(),completed_stages=number,case=case['relative_folder']))
        source=MD/case['relative_folder'];folder=OBS/case['relative_folder']
        assert sha(source/'completed.json')==case['source_completion_sha256']
        assert sha(source/'manifest.json')==case['source_manifest_sha256']
        assert sha(folder/'completed.json')==case['geometry_completion_sha256']
        completion=read(folder/'completed.json')
        for name,digest in completion['artifact_sha256'].items():assert sha(folder/name)==digest
        saved_rows=[json.loads(s) for s in (folder/'geometry.jsonl').read_text().splitlines()]
        with np.load(folder/'geometry_arrays.npz',allow_pickle=False) as z:cache={k:z[k].copy() for k in z.files}
        snapshots={};chunk_receipts={}
        for entry in read(source/'manifest.json')['chunks']:
            chunk=source/entry['file']
            with np.load(chunk,allow_pickle=False) as z:
                selected=[(i,t) for i,t in enumerate(z['time_ps']) if float(t) in case['frame_times_ps']]
                if not selected:continue
                assert sha(chunk)==entry['sha256'];chunk_receipts[entry['file']]=entry['sha256']
                for i,t in selected:snapshots[float(t)]=(z['positions_A'][i].copy(),z['cell_A'][i].copy())
        assert len(snapshots)==3
        frames=[];reference=jobs[case['job']]['geometry_reference']
        for index,t in zip(case['frame_indices'],case['frame_times_ps']):
            position,cell=snapshots[t];atoms=Atoms(numbers=reference['numbers'],positions=position,cell=cell,pbc=True)
            computed=graph_and_angles(atoms,reference)
            errors=[];detail=None
            try:detail=geometry.analyze(atoms,reference)
            except Exception as error:
                if computed['available'] or saved_rows[index]['fully_valid'] or 'error' not in saved_rows[index]:
                    errors.append(dict(check='exception_replay',error=repr(error)))
            if detail is not None:
                if not computed['available']:errors.append(dict(check='independent_candidate_availability'))
                else:
                    for actual,expected in zip(computed['sites'],detail['sites']):
                        for key in actual:
                            if key in ['atom_index','neighbour_atom_indices','neighbour_image_shifts']:
                                if actual[key]!=expected[key]:errors.append(dict(check=key,atom=actual['atom_index']))
                            elif not np.allclose(actual[key],expected[key],atol=1e-8,rtol=1e-9):
                                errors.append(dict(check=key,atom=actual['atom_index'],actual=actual[key],expected=expected[key]))
                    for key in ['x_coordination','corner_sharing_topology','maximum_anions_shared_by_a_B_pair']:
                        if computed[key]!=detail[key]:errors.append(dict(check=key))
                    a,b=computed['mean_BXB_angle_degrees'],detail['mean_BXB_angle_degrees']
                    if (a is None)!=(b is None) or (a is not None and not np.isclose(a,b,atol=1e-8,rtol=1e-9)):
                        errors.append(dict(check='mean_BXB_angle_degrees',actual=a,expected=b))
                for key,site_key in [('site_rotation_degrees','rotation_vector_degrees'),('site_Q2_A','axis_Q2_A'),('site_Q3_A','axis_Q3_A')]:
                    if not np.allclose([s[site_key] for s in detail['sites']],cache[key][index],atol=1e-8,rtol=1e-9):errors.append(dict(check='cached_'+key))
                local=np.array([s['seventh_to_sixth_distance_ratio']>=1.15 and s['minimum_opposite_angle_degrees']>=140 and s['orientation_fit_RMS']<=.25 for s in detail['sites']])
                valid=bool(detail['corner_sharing_topology'] and local.all())
                if not np.array_equal(local,cache['local_valid'][index]) or valid!=bool(cache['fully_valid'][index]):errors.append(dict(check='cached_validity'))
                if detail['corner_sharing_topology']!=saved_rows[index]['corner_sharing_topology']:errors.append(dict(check='cached_topology'))
            frames.append(dict(frame_index=index,time_ps=t,passed=not errors,discrepancies=errors,
                               independent_graph=computed,cached_fully_valid=bool(cache['fully_valid'][index])))
        target=OUT/'cases'/f'{number:03d}';target.mkdir()
        np.savez_compressed(target/'snapshots.npz',numbers=reference['numbers'],time_ps=case['frame_times_ps'],
                            positions_A=np.array([snapshots[t][0] for t in case['frame_times_ps']]),
                            cell_A=np.array([snapshots[t][1] for t in case['frame_times_ps']]))
        result=dict(case=case,passed=all(f['passed'] for f in frames),frames=frames,selected_raw_chunks_sha256=chunk_receipts,
                    snapshots_sha256=sha(target/'snapshots.npz'))
        dump(target/'audit.json',result);results.append(result)
        files += [target/'audit.json',target/'snapshots.npz']
    verify(p)
    summary=dict(at_utc=now(),stages=len(results),frames=sum(len(r['frames']) for r in results),
                 passed_frames=sum(f['passed'] for r in results for f in r['frames']),
                 audited_sites=sum(len(f['independent_graph'].get('sites',[])) for r in results for f in r['frames']),
                 failed_cases=[r['case']['relative_folder'] for r in results if not r['passed']],
                 by_system={s:dict(frames=sum(len(r['frames']) for r in results if r['case']['system']==s),
                                  passed_frames=sum(f['passed'] for r in results if r['case']['system']==s for f in r['frames']),
                                  fully_valid_frames=sum(f['cached_fully_valid'] for r in results if r['case']['system']==s for f in r['frames']))
                            for s in sorted({r['case']['system'] for r in results})},
                 protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope'])
    dump(OUT/'completed.json',summary);files.append(OUT/'completed.json')
    with zipfile.ZipFile(OUT/'audit_evidence.zip','x',zipfile.ZIP_DEFLATED) as archive:
        manifest={}
        for path in dict.fromkeys(files):
            name=str(path.relative_to(ROOT));archive.write(path,name);manifest[name]=sha(path)
        archive.writestr('manifest.json',json.dumps(manifest,indent=2))
    dump(OUT/'archive_receipt.json',dict(sha256=sha(OUT/'audit_evidence.zip'),files=len(manifest)))
    dump(OUT/'status.json',dict(phase='complete',pid=os.getpid(),at_utc=now(),passed_frames=summary['passed_frames']))


def launch():
    verify(read(OUT/'protocol.json'));assert not (OUT/'launch.json').exists()
    command=[sys.executable,str(Path(__file__).resolve()),'--run']
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (OUT/'worker.log').open('xb') as stream:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=child.pid,command=command,at_utc=now());dump(OUT/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    for key in ['test','register','launch','run']:group.add_argument('--'+key,action='store_true')
    args=parser.parse_args()
    if args.test:component_test()
    elif args.register:register()
    elif args.launch:launch()
    else:
        try:run()
        except Exception as error:
            dump(OUT/'failure.json',dict(at_utc=now(),error=repr(error)));raise
