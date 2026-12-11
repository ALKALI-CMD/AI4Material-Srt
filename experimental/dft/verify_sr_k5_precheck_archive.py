"""Read-only independent replay of all Sr k5 prepared inputs from an archive.

No QE/model evaluations or producer imports. This verifies input preparation,
not convergence, optimized structures, magnetic ground states or phonons.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path, PurePosixPath
import argparse
import datetime
import hashlib
import io
import json
import re
import zipfile
import numpy as np
from ase.io import read as ase_read
from ase.io.espresso import read_fortran_namelist

REMOTE=PurePosixPath('/GenSIvePFS/users/yzhding/srt')
PRE='results/qe_Sr_k5_downstream_preflight_20261119'
OLD='results/qe_distortion_grid_20261117'
OLDREF='results/qe_relaxed_references_20261117'
EXT='results/qe_Sr_kmesh_extension_20261119'
GRID='results/qe_Sr_distortion_grid_k5_20261119'
REF='results/qe_Sr_relaxed_references_k5_20261119'
SYSTEM='SrMnO3'
EXTSHA='2c1dc322223d8fd1767857e2c3519cdf6f81f7601c902b26e0daa04d29f16b4b'
sha=lambda data:hashlib.sha256(data).hexdigest()


def parse(text):
    data,_=read_fortran_namelist(io.StringIO(text))
    data={k:dict(v) for k,v in data.items()}
    atoms=ase_read(io.StringIO(text),format='espresso-in')
    ntyp,nat=data['system']['ntyp'],data['system']['nat']
    species=[l.split()[0] for l in text.split('ATOMIC_SPECIES\n',1)[1].splitlines()[:ntyp]]
    labels=[l.split()[0] for l in text.split('ATOMIC_POSITIONS angstrom\n',1)[1].splitlines()[:nat]]
    assert len(set(species))==ntyp and len(labels)==nat==40
    moments=[data['system'][f'starting_magnetization({species.index(label)+1})'] for label in labels]
    line=re.findall(r'(?m)^K_POINTS automatic\n([^\n]+)',text)
    assert len(line)==1
    kmesh=list(map(int,line[0].split()));assert len(kmesh)==6 and kmesh[3:]==[0,0,0]
    return atoms,data,moments,kmesh[:3]


def geometry(text,structure,moments):
    atoms,data,raw,kmesh=parse(text)
    np.testing.assert_array_equal(atoms.numbers,structure['numbers'])
    np.testing.assert_allclose(atoms.positions,structure['positions_A'],rtol=0,atol=1e-9)
    np.testing.assert_allclose(atoms.cell.array,structure['cell_A'],rtol=0,atol=1e-9)
    np.testing.assert_array_equal(raw,moments)
    assert sum(v>0 for v in raw)==sum(v<0 for v in raw)==4
    return data,kmesh


def verify(archive,digest):
    assert sha(archive.read_bytes())==digest
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('manifest.json'))
        assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
        assert set(z.namelist())==set(manifest)|{'manifest.json'}
        raw={n:z.read(n) for n in manifest}
    assert all(sha(raw[n])==h for n,h in manifest.items())
    load=lambda n:json.loads(raw[n])
    pre=load(PRE+'/completed.json');audit=load(PRE+'/input_audit.json')
    prepared=load(PRE+'/prepared_protocols.json');gp,rp=prepared['grid'],prepared['reference']
    oldg,oldr=load(OLD+'/protocol.json'),load(OLDREF+'/protocol.json')
    assert pre['passed'] and pre['SCFs_launched']==0 and pre['test_exit_code']==0
    assert pre['grid_inputs']==17 and pre['reference_inputs']==72
    assert 'Ran 20 tests' in raw[PRE+'/test_log.txt'].decode() and raw[PRE+'/test_log.txt'].decode().rstrip().endswith('OK')
    for filename,field in [('test_log.txt','test_log_sha256'),('input_audit.json','input_audit_sha256'),('prepared_protocols.json','prepared_protocols_sha256')]:
        assert sha(raw[PRE+'/'+filename])==pre[field]
    for name,d in pre['sources_sha256'].items():assert sha(raw['scripts/'+name])==d
    for p in [oldg,oldr,gp,rp]:
        for name,d in p['scripts_sha256'].items():assert sha(raw['scripts/'+name])==d
    assert sha(raw[EXT+'/protocol.json'])==gp['dependency_protocol_sha256']==EXTSHA
    assert set(gp['profiles'])==set(gp['jobs'])==set(rp['profiles'])=={SYSTEM}
    assert set(oldg['profiles'])==set(oldr['profiles'])=={'SrMnO3','LaMnO3','CsPbI3_black'}
    assert gp['profiles'][SYSTEM]==oldg['profiles'][SYSTEM]==rp['profiles'][SYSTEM]==oldr['profiles'][SYSTEM]
    for key in ['branches','rattle_seed','rattle_sigma_A','selection','optimization','acceptance','convergence_thresholds','recovery']:
        assert rp[key]==oldr[key],key
    assert rp['branches']==['grid_minimum','cubic_rattle']
    assert rp['continuation']['reference_calculations']==6 and rp['continuation']['new_grid_SCFs']==15
    assert gp['convergence_thresholds']==oldg['convergence_thresholds']
    jobs=gp['jobs'][SYSTEM];oldjobs=oldg['jobs'][SYSTEM]
    assert len(jobs)==len(oldjobs)==17 and sum(len(j['aliases']) for j in jobs)==20
    assert len(audit['grid_inputs'])==17 and len(audit['reference_roundtrips'])==72
    gridchecks=[]
    for job,original,row in zip(jobs,oldjobs,audit['grid_inputs'],strict=True):
        key=job['key'];assert key==original['key']==row['key']
        text=raw[PRE+'/grid_inputs/'+key+'.in'].decode()
        oldtext=raw[OLD+'/'+SYSTEM+'/'+key+'/input.in'].decode()
        assert sha(oldtext.encode())==original['input_sha256']
        olddir=str(REMOTE/OLD/SYSTEM/key/'scratch');newdir=str(REMOTE/GRID/SYSTEM/key/'scratch')
        assert oldtext.count(olddir)==text.count(newdir)==1
        reversed_text=text.replace(newdir,olddir).replace('K_POINTS automatic\n5 5 5  0 0 0','K_POINTS automatic\n4 4 4  0 0 0')
        assert reversed_text==oldtext
        assert sha(text.encode())==row['input_sha256']==job['input_sha256']
        assert job['structure']==original['structure'] and job['aliases']==original['aliases']
        assert job['initial_magnetic_moments_muB']==original['initial_magnetic_moments_muB']
        data,kmesh=geometry(text,original['structure'],original['initial_magnetic_moments_muB'])
        assert kmesh==[5,5,5] and data['system']['ecutwfc']==95 and data['system']['ecutrho']==1140
        assert data['control']['restart_mode']=='from_scratch'
        if 'reuse_convergence_key' in job:
            assert job['reuse_convergence_key']==original['reuse_convergence_key'].replace('cut2_k4','cut2_k5')
        gridchecks.append(dict(key=key,nat=40,geometry_and_magnetic_labels_match=True,only_kmesh_and_output_changed=True))
    assert sum('reuse_convergence_key' in j for j in jobs)==2
    structures={j['key']:(j['structure'],j['initial_magnetic_moments_muB']) for j in oldjobs}
    zero=[j for j in oldjobs if len(j['aliases'])==4 and all(a['amplitude']==0 for a in j['aliases'])]
    assert len(zero)==1
    rattled=dict(zero[0]['structure'])
    delta=np.random.default_rng(oldr['rattle_seed']).normal(0.,oldr['rattle_sigma_A'],size=(40,3))
    rattled['positions_A']=(np.asarray(rattled['positions_A'])+delta-delta.mean(axis=0)).tolist()
    structures['registered_cubic_rattle']=(rattled,zero[0]['initial_magnetic_moments_muB'])
    combinations={(key,stage,level) for key in structures for stage,level in
        [('vc-relax','base'),('scf','base'),('scf','higher_cutoff'),('scf','denser_kmesh')]}
    rows=audit['reference_roundtrips']
    assert {(r['key'],r['stage'],r['level']) for r in rows}==combinations
    refchecks=[]
    for row in rows:
        key,stage,level=row['key'],row['stage'],row['level']
        name=key+'__'+stage+'__'+level+'.in';text=raw[PRE+'/reference_inputs/'+name].decode()
        assert sha(text.encode())==row['input_sha256']
        structure,moments=structures[key];data,kmesh=geometry(text,structure,moments)
        expected=(114.,1368.,[5,5,5]) if level=='higher_cutoff' else (95,1140,[6,6,6] if level=='denser_kmesh' else [5,5,5])
        assert (data['system']['ecutwfc'],data['system']['ecutrho'],kmesh)==expected
        ctrl,system,elect=data['control'],data['system'],data['electrons']
        assert ctrl['calculation']==stage and ctrl['restart_mode']=='from_scratch'
        assert ctrl['outdir']==str(REMOTE/REF/SYSTEM/'preflight'/key/(stage+'__'+level)/'scratch')
        assert ctrl['max_seconds']==oldr['maximum_seconds_per_case'] and ctrl['disk_io']=='low'
        assert ctrl['tstress'] and ctrl['tprnfor']
        assert system['nspin']==2 and system['nosym'] and system['noinv'] and system['input_dft']=='PBEsol'
        assert elect['conv_thr']==rp['optimization']['SCF_convergence_Ry']==1e-10
        assert elect['electron_maxstep']==200 and elect['mixing_beta']==.2 and elect['diagonalization']=='david'
        assert 'HUBBARD (ortho-atomic)' in text
        assert re.search(r'(?m)^U\s+Mn-3d\s+3(?:\.0*)?\s*$',text)
        assert re.search(r'(?m)^U\s+Mn1-3d\s+3(?:\.0*)?\s*$',text)
        if stage=='vc-relax':
            assert ctrl['nstep']==200 and ctrl['forc_conv_thr']==2e-5 and ctrl['etot_conv_thr']==1e-8
            assert data['ions']=={'ion_dynamics':'bfgs'}
            assert data['cell']=={'cell_dynamics':'bfgs','press':0.,'press_conv_thr':.1,'cell_dofree':'all'}
        else:assert not data['ions'] and not data['cell']
        refchecks.append(dict(key=key,stage=stage,level=level,nat=40,kmesh=kmesh,passed=True))
    gate=load(PRE+'/registration_gate_check.json')
    assert gate['register_rejected'] and not any(gate['before'].values()) and not any(gate['after'].values())
    assert len(gate['live_handles'])==3 and all(h['actual_live'] and h['pid']>0 and h['start_ticks']>0 and h['command'] for h in gate['live_handles'])
    return dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),archive_sha256=digest,
        archive_members=len(raw)+1,grid_inputs_verified=gridchecks,reference_inputs_verified=refchecks,
        test_cases=20,grid_geometries=17,mode_points=20,reference_input_checks=72,
        new_grid_SCFs_if_accepted=15,reference_calculations_if_accepted=6,SCFs_launched=0,
        actual_registration_gate_snapshot=gate,passed=True,
        scope='Independent archived input replay only. The producer handles were live at the captured time, not newly polled by this archive verifier. No convergence or physical-validation claim.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--sha256',required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=verify(args.archive,args.sha256)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    assert not args.output.exists(),'Preserve existing independent evidence'
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['grid_inputs_verified','reference_inputs_verified','actual_registration_gate_snapshot']}))
