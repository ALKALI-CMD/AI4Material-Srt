"""Record real input round trips and an independent analytic phonon reference."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.physics-packages/phonopy-4.10'))
import numpy as np
from ase.build import bulk
from ase.calculators.lj import LennardJones
import qe_identity_reference as ref
import qe_matched_phonons as workflow
import matched_phonon_core as core


def analytic_validation():
    epsilon,sigma=.01,3.4;radius=2**(1/6)*sigma;unit=bulk('Ar','fcc',a=radius*2**.5)
    unit.set_initial_magnetic_moments([0.]);neighbors=[]
    for offset in itertools.product([-1,0,1],repeat=3):
        vector=np.asarray(offset)@unit.cell.array
        if abs(np.linalg.norm(vector)-radius)<1e-9:neighbors.append((np.asarray(offset),vector/radius))
    if len(neighbors)!=12:raise ValueError('Analytic nearest-neighbour enumeration failed')
    q=np.asarray([[0,0,0],[.2,.1,.3],[.5,0,0],[.5,.5,0],[.25,.25,.25]])
    SI_factor=np.sqrt(1.602176634e-19/(1e-20*1.66053906660e-27))/(2*np.pi*1e12)
    expected=[]
    for point in q:
        D=sum(72*epsilon/radius**2*np.outer(v,v)*(1-np.cos(2*np.pi*np.dot(point,t))) for t,v in neighbors)/unit.get_masses()[0]
        expected.append(np.sqrt(np.maximum(np.linalg.eigvalsh(D),0))*SI_factor)
    rows=[]
    for delta in [.002,.001]:
        ph,_=core.build(unit,[3]*3,delta)
        def force(cell):
            a=core.ase_supercell(cell);a.calc=LennardJones(epsilon=epsilon,sigma=sigma,rc=4.5)
            return a.get_forces()
        arrays,metrics=core.reconstruct(ph,[force(c) for c in ph.supercells_with_displacements],force(ph.supercell),q)
        error=float(abs(arrays['frequencies_THz']-expected).max())
        if error>2e-5 or metrics['corrected_ASR_residual_eV_per_A2']>1e-10:raise ValueError('Analytic harmonic validation failed')
        rows.append(dict(distance_A=delta,frequency_max_error_THz=error,ASR_residual_eV_per_A2=metrics['corrected_ASR_residual_eV_per_A2'],frequencies_THz=arrays['frequencies_THz'].tolist()))
    if rows[1]['frequency_max_error_THz']>=rows[0]['frequency_max_error_THz']:raise ValueError('Central differences did not refine')
    return dict(passed=True,model='FCC Ar at nearest-neighbour Lennard-Jones pair equilibrium; spring k=72 epsilon/r^2; analytic mass-weighted 3x3 dynamical matrix',
        SI_frequency_conversion_factor=SI_factor,phonopy_conversion_factor=ph.unit_conversion_factor,
        qpoints=q.tolist(),analytic_frequencies_THz=np.asarray(expected).tolist(),trials=rows)


def main():
    import qe_distortion_convergence as original
    output=ROOT/'results'/workflow.PREFLIGHT
    if output.exists():raise FileExistsError('Preflight record already exists')
    env=dict(os.environ,PYTHONPATH=str(ROOT/'.physics-packages/phonopy-4.10')+os.pathsep+str(ROOT/'experimental/.original')+os.pathsep+os.environ.get('PYTHONPATH',''))
    run=subprocess.run([sys.executable,'-m','pytest','-q','experimental/phonons/test_match_phonon_core.py','experimental/phonons/test_qe_match_phonons.py'],cwd=ROOT,env=env,capture_output=True,text=True)
    print(run.stdout,run.stderr,flush=True);run.check_returncode()
    analytical=analytic_validation();parent=workflow.read(workflow.DEPENDENCY/'protocol.json')
    grid=workflow.read(ROOT/'results/qe_distortion_grid_20261117/protocol.json');rows=[]
    for system,jobs in grid['jobs'].items():
        job=next(j for j in jobs if len(j['aliases'])==4)
        atoms=ref.from_record(dict(job['structure'],initial_magnetic_moments_muB=job['initial_magnetic_moments_muB']))
        metadata=workflow.read(original.PSEUDO/f"SSSP_1.3.0_{parent['profiles'][system]['functional']}_efficiency.json")
        for case in workflow.CASES:
            ph,mapping=core.build(atoms,case['repeats'],case['distance_A']);core.assert_displacement_panel(ph)
            level=workflow.settings_for(parent['levels'][system]['base'],case)
            for role,cell in zip(['baseline','positive_x','negative_x'],[ph.supercell,*ph.supercells_with_displacements[:2]]):
                text,identity,data=workflow.make_force_input(core.ase_supercell(cell),parent['profiles'][system],level,
                    workflow.OUT/system/'preflight',metadata,original.PSEUDO)
                rows.append(dict(system=system,case=case['name'],role=role,atoms=len(cell),
                    input_sha256=__import__('hashlib').sha256(text.encode()).hexdigest(),
                    magnetic_identity_sha256=core.digest(identity),mapping_sha256=mapping['sha256'],passed=True))
    if len(rows)!=54:raise ValueError('Incomplete real-structure input checks')
    sources=['matched_phonon_core.py','qe_matched_phonons.py','test_matched_phonon_core.py','test_qe_matched_phonons.py',Path(__file__).name]
    workflow.dump(output,dict(at_utc=workflow.now(),passed=True,remote_test_exit_code=run.returncode,remote_test_stdout=run.stdout,
        actual_structure_input_roundtrips=rows,analytic_phonon_validation=analytical,
        scripts_sha256={n:workflow.sha(ROOT/'experimental/.original'/n) for n in sources},
        scope='27 checks plus 54 input round trips using registered cubic structures as preflight fixtures, and independent analytic SI-frequency validation. Future DFT relaxed geometries and force calculations are not yet available; no material-phonon result is claimed.'))
    print(json.dumps(dict(preflight=str(output),sha256=workflow.sha(output),input_roundtrips=len(rows),analytic_trials=analytical['trials'])))


if __name__=='__main__':main()
