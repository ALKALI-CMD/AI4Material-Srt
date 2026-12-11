"""Reproducible CPU SCF smoke at a published cubic CsPbI3 geometry.

This validates the independent DFT execution/parsing path. It is not a cutoff
or k-point convergence study and is not a label for a distortion-path frame.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import numpy as np
from ase import Atoms,units
from ase.io import write

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/qe_smoke_20261116'
PSEUDO=ROOT/'data/external/sssp_1_3_0'
QE=ROOT/'.physics-packages/qe-7.5'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_output(text,n_atoms):
    number=r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?'
    energies=re.findall(r'!\s+total energy\s*=\s*('+number+r')\s+Ry',text)
    if not energies or 'JOB DONE.' not in text or 'convergence has been achieved' not in text:
        raise ValueError('SCF did not finish with confirmed electronic convergence')
    energy=float(energies[-1].replace('D','E'))
    block=text[text.rfind('Forces acting on atoms'):]
    rows=re.findall(r'atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*('+number+r')\s+('+number+r')\s+('+number+r')',block)
    if len(rows)!=n_atoms or [int(r[0]) for r in rows]!=list(range(1,n_atoms+1)):
        raise ValueError('Forces missing or atom ordering changed')
    u=units.create_units('2006')
    forces=np.array([[float(x.replace('D','E')) for x in r[1:]] for r in rows])*u.Ry/u.Bohr
    markers=list(re.finditer(r'total\s+stress.*\(kbar\).*\n',text))
    if not markers:raise ValueError('No stress output')
    lines=text[markers[-1].end():].splitlines()[:3]
    values=np.array([[float(x.replace('D','E')) for x in re.findall(number,line)] for line in lines])
    if values.shape!=(3,6):raise ValueError('Unexpected stress block')
    stress=-values[:,:3]*u.Ry/u.Bohr**3/u.GPa
    np.testing.assert_allclose(stress,-.1*values[:,3:],rtol=0,atol=.002)
    result=dict(energy_total_eV=energy*u.Ry,forces_eV_per_A=forces.tolist(),stress_tension_positive_GPa=stress.tolist(),
        max_force_eV_per_A=float(np.linalg.norm(forces,axis=1).max()),
        convergence_iterations=[int(x) for x in re.findall(r'convergence has been achieved in\s+(\d+)\s+iterations',text)],
        unit_system='ASE CODATA 2006 for QE Ry and Bohr; stress sign reversed to tension-positive; kbar independently checked')
    if not np.isfinite([result['energy_total_eV'],*forces.ravel(),*stress.ravel()]).all():raise ValueError('Nonfinite DFT output')
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    records=ROOT/'data/external/zenodo_8014365/prepared/records.jsonl'
    source=next(json.loads(line) for line in records.read_text().splitlines() if json.loads(line)['source_id']==1)
    from pymatgen.core import Structure
    s=Structure.from_dict(source['structure']);atoms=Atoms(numbers=[site.specie.Z for site in s],scaled_positions=s.frac_coords,cell=s.lattice.matrix,pbc=True)
    metadata=json.loads((PSEUDO/'SSSP_1.3.0_PBE_efficiency.json').read_text())
    pseudos={element:metadata[element]['filename'] for element in ['Cs','Pb','I']}
    settings=dict(control=dict(calculation='scf',prefix='cspbi3_smoke',pseudo_dir=str(PSEUDO/'PBE'),
        outdir=str(OUT/'scratch'),tstress=True,tprnfor=True,verbosity='high',disk_io='low',max_seconds=600),
        system=dict(ibrav=0,input_dft='PBE',ecutwfc=60.,ecutrho=480.,occupations='fixed',nspin=1),
        electrons=dict(conv_thr=1e-10,electron_maxstep=120,mixing_beta=.3))
    protocol=dict(source_id=source['frame_id'],source_file_sha256=sha(records),source_description=source['filename'],
        input_data=settings,kpoints=[4,4,4],koffset=[0,0,0],pseudo_metadata={e:metadata[e] for e in pseudos},
        qe_binary_sha256=sha(QE/'bin/pw.x'),script_sha256=sha(Path(__file__)),ranks=8,threads_per_rank=1,
        functional='PBE, scalar relativistic SSSP, no spin polarization or SOC',
        scope='Execution smoke only; cutoff/k-mesh convergence and independent mode-path labels remain separate tasks.')
    if OUT.exists():
        if json.loads((OUT/'protocol.json').read_text())!=protocol:raise ValueError('Existing protocol changed')
    else:
        OUT.mkdir();(OUT/'scratch').mkdir();(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
        write(OUT/'input.in',atoms,format='espresso-in',input_data=settings,pseudopotentials=pseudos,kpts=(4,4,4),koffset=(0,0,0))
    if args.prepare_only:print(json.dumps(dict(prepared=True,atoms=len(atoms))));return
    if (OUT/'pw.out').exists():raise FileExistsError('Prior SCF output retained; inspect before restarting')
    checks={}
    for element,name in pseudos.items():
        path=PSEUDO/'PBE'/name
        if hashlib.md5(path.read_bytes()).hexdigest()!=metadata[element]['md5']:raise ValueError('Pseudopotential hash mismatch')
        checks[element]=sha(path)
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        OMPI_ALLOW_RUN_AS_ROOT='1',OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1')
    env['PATH']=str(QE/'bin')+os.pathsep+env['PATH']
    command=[str(QE/'bin/mpiexec'),'-np','8',str(QE/'bin/pw.x'),'-nk','2','-in',str(OUT/'input.in')]
    start=time.time()
    with (OUT/'pw.out').open('xb') as log:
        process=subprocess.Popen(command,cwd=OUT,env=env,stdout=log,stderr=subprocess.STDOUT)
        (OUT/'process.json').write_text(json.dumps(dict(pid=process.pid,worker_pid=os.getpid(),command=command,input_sha256=sha(OUT/'input.in'),pseudo_sha256=checks),indent=2)+'\n')
        code=process.wait()
    outcome=dict(exit_code=code,seconds=time.time()-start,output_sha256=sha(OUT/'pw.out'),
                 protocol_sha256=sha(OUT/'protocol.json'),no_model_or_training_changes=True)
    try:
        if code!=0:raise RuntimeError('QE returned nonzero exit code')
        outcome['prediction']=parse_output((OUT/'pw.out').read_text(),len(atoms));outcome['passed']=True
    except Exception as exc:outcome.update(passed=False,error=repr(exc))
    (OUT/'completed.json').write_text(json.dumps(outcome,indent=2)+'\n');print(json.dumps(outcome),flush=True)


if __name__=='__main__':main()
