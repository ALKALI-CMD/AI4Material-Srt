"""Actual QE low/minimal I/O parity on small, nonstationary input fixtures.

These reduced cells and Gamma meshes test serialization only, not physical
convergence or any material's magnetic order or phonon spectrum.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import os
from pathlib import Path
import subprocess
import numpy as np
import qe_matched_phonons as workflow
import qe_identity_reference as ref
import qe_relaxed_references as relaxed

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/qe_phonon_io_preflight_v3_20261117'


def magnetic_fixture(full,system):
    from ase.build import make_supercell
    unit=full[:5];unit.set_cell(full.cell.array/2)
    if system=='CsPbI3_black':matrix=np.eye(3,dtype=int)
    elif system=='SrMnO3':matrix=np.asarray([[0,1,1],[1,0,1],[1,1,0]])
    else:matrix=np.diag([1,1,2])
    atoms=make_supercell(unit,matrix)
    mn=np.where(atoms.numbers==25)[0];moments=np.zeros(len(atoms))
    positions=atoms.positions@np.linalg.inv(unit.cell.array)
    if len(mn):
        indices=np.rint(positions[mn]).astype(int)
        parity=indices.sum(axis=1) if system=='SrMnO3' else indices[:,2]
        moments[mn]=np.where(parity%2,-1,1)*(3. if system=='SrMnO3' else 4.)
        # Every cell translation must preserve the specified spin sublattice.
        translation_parity=matrix.sum(axis=1) if system=='SrMnO3' else matrix[:,2]
        if np.any(translation_parity%2):raise ValueError('Fixture violates magnetic periodicity')
    atoms.set_initial_magnetic_moments(moments)
    # Displace the same oxygen/halide basis atom in every chemical cell.
    # This preserves sublattice-exchanging translation plus spin reversal.
    fractional=positions-np.floor(positions+1e-9)
    selected=np.all(np.isclose(fractional,[.5,0,0],atol=1e-9),axis=1)
    if selected.sum()!=round(np.linalg.det(matrix)):raise ValueError('Missing translated displacement partner')
    atoms.positions[selected,1]+=.023
    return atoms


def main():
    import fcntl,resource
    import qe_distortion_convergence as original
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    OUT.mkdir(exist_ok=True)
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        grid=workflow.read(ROOT/'results/qe_distortion_grid_20261117/protocol.json')
        rows=[]
        for system in ['CsPbI3_black','SrMnO3','LaMnO3']:
            job=next(j for j in grid['jobs'][system] if len(j['aliases'])==4)
            atoms=ref.from_record(dict(job['structure'],initial_magnetic_moments_muB=job['initial_magnetic_moments_muB']))
            atoms=magnetic_fixture(atoms,system)
            count=len(atoms)
            profile=grid['profiles'][system]
            metadata=workflow.read(original.PSEUDO/f"SSSP_1.3.0_{profile['functional']}_efficiency.json")
            level=dict(ecutwfc_Ry=40 if count==5 else 65,ecutrho_Ry=320 if count==5 else 780,kmesh=[1]*3)
            predictions={};receipts={};magnetic={}
            for mode in ['low','low_repeat','minimal']:
                base=OUT/system/mode;base.mkdir(parents=True,exist_ok=True)
                if mode!='minimal':text,identity,data=ref.make_input(atoms,profile,level,base,metadata,original.PSEUDO,'scf')
                else:text,identity,data=workflow.make_force_input(atoms,profile,level,base,metadata,original.PSEUDO)
                if (base/'input.in').exists():
                    if (base/'input.in').read_text()!=text:raise ValueError('I/O preflight input changed')
                else:(base/'input.in').write_text(text);(base/'scratch').mkdir()
                receipt=base/'completed.json';xml=base/'scratch/reference.save/data-file-schema.xml'
                if receipt.exists():
                    old=workflow.read(receipt)
                    if not old['passed']:raise ValueError('Prior I/O preflight failure retained')
                    for name,digest in old['artifacts_sha256'].items():
                        if workflow.sha(base/name)!=digest:raise ValueError('I/O preflight raw evidence changed')
                else:
                    if (base/'pw.out').exists():raise FileExistsError('Partial preflight; inspect actual process before retry')
                    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
                    cmd=[str(original.QE/'bin/pw.x'),'-in',str(base/'input.in')]
                    workflow.dump(OUT/'status.json',dict(phase='running',system=system,mode=mode,pid=os.getpid(),at_utc=workflow.now()))
                    with (base/'pw.out').open('xb') as output:
                        process=subprocess.Popen(cmd,cwd=base,env=env,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT)
                        workflow.dump(base/'process.json',dict(pid=process.pid,command=cmd,worker_pid=os.getpid(),at_utc=workflow.now()))
                        code=process.wait()
                    if code!=0:raise RuntimeError('QE preflight exit code '+str(code))
                decoded=relaxed.decode_reference(base/'pw.out',xml,identity,profile,atoms,False)
                files={name:workflow.sha(base/name) for name in ['input.in','pw.out','scratch/reference.save/data-file-schema.xml']}
                if not receipt.exists():workflow.dump(receipt,dict(passed=True,artifacts_sha256=files,decoded=decoded))
                predictions[mode]=decoded['prediction'];receipts[mode]=dict(path=str(receipt.relative_to(ROOT)),sha256=workflow.sha(receipt))
                magnetic[mode]=decoded['magnetic_audit']
                if mode=='minimal' and list((base/'scratch').rglob('wfc*')):raise ValueError('Minimal mode saved wavefunctions')
            # Same-mode repeat is an explicit deterministic-control comparison.
            control_differences={}
            for key in ['energy_total_eV','forces_eV_per_A','stress_tension_positive_GPa']:
                delta=float(np.max(abs(np.asarray(predictions['low'][key])-np.asarray(predictions['low_repeat'][key]))))
                control_differences[key]=delta
                if delta>1e-7:raise ValueError('Single-thread same-mode control is not reproducible: '+key)
            a,b=predictions['low'],predictions['minimal']
            differences={}
            for key in ['energy_total_eV','forces_eV_per_A','stress_tension_positive_GPa']:
                differences[key]=float(np.max(abs(np.asarray(a[key])-np.asarray(b[key]))))
                if differences[key]>1e-7:raise ValueError('I/O mode changes '+key)
            if magnetic['low']['applicable']:
                for key in ['hubbard_3d_moment_muB','total_magnetization_muB']:
                    differences[key]=float(np.max(abs(np.asarray(magnetic['low'][key])-np.asarray(magnetic['minimal'][key]))))
                    if differences[key]>1e-7:raise ValueError('I/O mode changes magnetic output')
            rows.append(dict(system=system,n_atoms=count,passed=True,maximum_absolute_differences=differences,same_mode_control_differences=control_differences,case_receipts=receipts))
        result=dict(passed=True,at_utc=workflow.now(),openmp_threads=1,unchanged_absolute_comparison_limit=1e-7,comparisons=rows,source_sha256=workflow.sha(Path(__file__)),
            waveform_writer_sha256=workflow.sha(Path(workflow.__file__)),
            scope='Single-thread low/low-repeat/minimal SCF serialization parity for three magnetically commensurate reduced-cell Gamma-point fixtures. Original two-thread failure remains separate. XML/text/ASE E/F/S and signed magnetic identities independently decoded. No stationary-reference, cutoff/kmesh, spin-ground-state or phonon result.',
            documentation='https://www.quantum-espresso.org/Doc/INPUT_PW.html')
        if not (OUT/'completed.json').exists():workflow.dump(OUT/'completed.json',result)
        workflow.dump(OUT/'status.json',dict(phase='complete',pid=os.getpid(),at_utc=workflow.now()))
        print(__import__('json').dumps(result),flush=True)


if __name__=='__main__':main()
