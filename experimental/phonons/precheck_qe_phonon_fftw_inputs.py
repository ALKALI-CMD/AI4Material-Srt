"""Check all 4329 candidate inputs; never execute QE or authorize production.

Uses original 40-atom cubic structures as input fixtures, not relaxed references.
Every actual relaxed reference must undergo the same checks in a future runner.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import collections
import datetime
import hashlib
import json
import os
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/qe_phonon_fftw_input_preflight_20261119'
SOURCES=['qe_phonon_fftw_runtime_20261119.py',Path(__file__).name,
         'test_qe_phonon_fftw_runtime_20261119.py','qe_matched_phonons.py','matched_phonon_core.py']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
digest=lambda v:hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
read=lambda p:json.loads(p.read_text())
now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    import ase
    import numpy as np
    import qe_matched_phonons as old
    import matched_phonon_core as core
    import phonopy
    import qe_identity_reference as identity
    import qe_phonon_fftw_runtime_20261119 as candidate
    reference_path=ROOT/'results/qe_relaxed_references_20261117/protocol.json'
    grid_path=ROOT/'results/qe_distortion_grid_20261117/protocol.json'
    parent=read(reference_path);grid=read(grid_path)
    old.relaxed.verify(parent)
    OUT.mkdir(exist_ok=False)
    sources={name:sha(ROOT/'experimental/.original'/name) for name in SOURCES}
    sources.update(parent['scripts_sha256'])
    protocol=dict(registered_at_utc=now(),scope='Input-only adaptation of every original case on cubic geometry fixtures; no SCF launch, no relaxed-reference claim, no production approval.',
                  reference_protocol_sha256=sha(reference_path),grid_protocol_sha256=sha(grid_path),
                  source_sha256=sources,cases=old.CASES,pairs=old.PAIRS,required_pairs=old.REQUIRED_PAIRS,
                  registered_counts=old.registered_counts(40),expected_inputs=4329,
                  changes_magnetic=dict(conv_thr=[1e-10,1e-18],electron_maxstep=[200,600],startingwfc=['absent','atomic']),
                  changes_nonspin='None: byte-identical input',mixing_beta_retained=0.2,
                  execution='No SCF executable is called. One CPU thread, no GPU.',
                  actual_physical_gates='Unchanged; full independent I/O gate and actual relaxed references remain mandatory.',
                  versions=dict(ase=ase.__version__,numpy=np.__version__,phonopy=phonopy.__version__),
                  phonopy_source_sha256=old.phonopy_hashes())
    dump(OUT/'protocol.json',protocol)
    records=[];panels=[];fixtures={};metadata_hashes={}
    try:
        for system in candidate.SYSTEMS:
            rows=[v for v in grid['jobs'][system] if len(v['aliases'])==4 and all(a['amplitude']==0 for a in v['aliases'])]
            if len(rows)!=1:raise ValueError('Ambiguous cubic input fixture: '+system)
            row=rows[0]
            value=dict(row['structure'],initial_magnetic_moments_muB=row['initial_magnetic_moments_muB'])
            atoms=identity.from_record(value)
            if len(atoms)!=40:raise ValueError('Expected original 40-atom fixture')
            fixtures[system]=dict(original_grid_key=row['key'],record=value,record_sha256=digest(value),scope='unrelaxed cubic input fixture')
            profile=parent['profiles'][system];base=parent['levels'][system]['base']
            magnetic=profile['order']!='nonspin'
            pseudo_root=ROOT/'data/external/sssp_1_3_0'
            meta_path=pseudo_root/('SSSP_1.3.0_'+profile['functional']+'_efficiency.json')
            metadata=read(meta_path);metadata_hashes[str(meta_path.relative_to(ROOT))]=sha(meta_path)
            baselines=set()
            for case in old.CASES:
                ph,mapping=core.build(atoms,case['repeats'],case['distance_A'])
                core.assert_displacement_panel(ph)
                level=old.settings_for(base,case)
                size=tuple(case['repeats'])
                cells=[]
                if size not in baselines:
                    baselines.add(size)
                    cells.append(('baseline_sc'+str(size[0]),ph.supercell,None))
                cells.extend((case['name']+'/disp'+str(i).zfill(3),cell,ph.dataset['first_atoms'][i])
                             for i,cell in enumerate(ph.supercells_with_displacements))
                count=0
                for key,cell,displacement in cells:
                    actual=core.ase_supercell(cell)
                    directory=OUT/'virtual_inputs'/system/key
                    original,ident,data=old.make_force_input(actual,profile,level,directory,metadata,pseudo_root)
                    updated,adapted=candidate.adapt_input(original,data,magnetic)
                    if adapted['electrons']['mixing_beta']!=.2:raise ValueError('Changed original mixing')
                    if not magnetic and updated!=original:raise ValueError('Nonspin input changed')
                    np.testing.assert_array_equal(actual.numbers,atoms.numbers[np.asarray(mapping['unit_atom_for_supercell'])])
                    np.testing.assert_allclose(actual.get_initial_magnetic_moments(),mapping['supercell_initial_moments_muB'],rtol=0,atol=0)
                    records.append(dict(system=system,key=key,atoms=len(actual),case=case['name'],
                        repeats=case['repeats'],kmesh=case['kmesh'],distance_A=None if displacement is None else case['distance_A'],
                        displacement=None if displacement is None else dict(number=int(displacement['number']),vector_A=np.asarray(displacement['displacement']).tolist()),
                        original_input_sha256=hashlib.sha256(original.encode()).hexdigest(),candidate_input_sha256=hashlib.sha256(updated.encode()).hexdigest(),
                        identity_sha256=digest(ident),mapping_sha256=mapping['sha256'],all_cards_unchanged=True,
                        only_declared_namelists_changed=True,nonspin_byte_identical=None if magnetic else original==updated))
                    count+=1
                panels.append(dict(system=system,case=case['name'],inputs=count,displacements=len(ph.dataset['first_atoms']),
                                   atoms=len(ph.supercell),mapping_sha256=mapping['sha256']))
                dump(OUT/'progress.json',dict(at_utc=now(),inputs_completed=len(records),expected_inputs=4329,panels=panels))
                print(json.dumps(panels[-1]),flush=True)
        counts=collections.Counter(r['system'] for r in records)
        if len(records)!=4329 or any(counts[s]!=1443 for s in candidate.SYSTEMS):raise ValueError('Incomplete full case matrix')
        if len({(r['system'],r['key']) for r in records})!=4329:raise ValueError('Duplicate full case identity')
        for name,expected in sources.items():
            if sha(ROOT/'experimental/.original'/name)!=expected:raise ValueError('Source changed during preflight: '+name)
        if sha(reference_path)!=protocol['reference_protocol_sha256'] or sha(grid_path)!=protocol['grid_protocol_sha256']:
            raise ValueError('Parent protocol changed during preflight')
        if old.phonopy_hashes()!=protocol['phonopy_source_sha256']:raise ValueError('Phonopy implementation changed')
        dump(OUT/'fixtures.json',fixtures);dump(OUT/'input_records.json',records)
        dump(OUT/'completed.json',dict(completed_at_utc=now(),passed=True,scope=protocol['scope'],production_authorized=False,
              inputs_checked=len(records),by_material=dict(counts),panels=panels,
              nonspin_byte_identical=sum(r['nonspin_byte_identical'] is True for r in records),
              source_sha256=sources,metadata_sha256=metadata_hashes,protocol_sha256=sha(OUT/'protocol.json'),
              input_records_sha256=sha(OUT/'input_records.json'),fixtures_sha256=sha(OUT/'fixtures.json'),
              final_relaxed_geometries_tested=False,SCFs_launched=0))
        print('Complete input-only preflight: 4329/4329; production remains gated.',flush=True)
    except BaseException as error:
        dump(OUT/'failed.json',dict(at_utc=now(),error=repr(error),traceback=traceback.format_exc(),inputs_checked=len(records),production_authorized=False))
        raise


if __name__=='__main__':main()
