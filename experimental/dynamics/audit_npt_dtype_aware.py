"""Separate follow-up audit: preserve strict original failures and respect stored stress precision."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import datetime
import json
from pathlib import Path

import numpy as np
from ase import Atoms,units

from evaluate_bounded_test import read,sha
from npt_heating_cooling import dump
from npt_stress_arithmetic import check_stress

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'results/npt_heating_cooling_20261117'


def audit_stage(folder,job,stage,settings,previous_folder=None):
    completed=read(folder/'completed.json');manifest=read(folder/'manifest.json')
    if sha(folder/'manifest.json')!=completed['manifest_sha256']:
        raise ValueError('Changed manifest')
    if sha(folder/'initial_state.npz')!=manifest['initial_state_sha256']:
        raise ValueError('Changed initial state')
    n=job['n_atoms'];masses=Atoms(numbers=job['geometry_reference']['numbers']).get_masses()
    total_steps=int(round(stage['duration_ps']*1000/settings['timestep_fs']))
    cadence=int(round(settings['sample_interval_fs']/settings['timestep_fs']))
    collected=[];energies=[];times=[];checked_extended=0
    maximum=dict(kinetic_eV_per_atom=0.,temperature_K=0.,stress_GPa=0.,extended_energy_eV_per_atom=0.)
    final_state=None;stress_formats=set()
    for entry in manifest['chunks']:
        path=folder/entry['file']
        if sha(path)!=entry['sha256']:raise ValueError('Changed chunk')
        with np.load(path,allow_pickle=False) as data:
            if not np.array_equal(data['numbers'],job['geometry_reference']['numbers']):raise ValueError('Atom order changed')
            steps=data['step'];t=data['time_ps'];p=data['momenta'];cell=data['cell_A']
            np.testing.assert_allclose(t,steps*settings['timestep_fs']/1000,rtol=0,atol=1e-12)
            kinetic=np.sum(p*p/masses[None,:,None],axis=(1,2))/2
            temperature=2*kinetic/(3*n*units.kB)
            kinetic_stress=-np.einsum('tna,tnb,n->tab',p,p,1/masses)/np.linalg.det(cell)[:,None,None]/units.GPa
            reconstructed_stress=data['stress_virial_GPa']+kinetic_stress
            discrepancies=dict(kinetic_eV_per_atom=np.max(abs(kinetic/n-data['kinetic_eV_per_atom'])),
                               temperature_K=np.max(abs(temperature-data['temperature_K_dof3N'])),
                               stress_GPa=np.max(abs(reconstructed_stress-data['stress_total_GPa'])))
            for k,v in discrepancies.items():maximum[k]=max(maximum[k],float(v))
            np.testing.assert_allclose(kinetic/n,data['kinetic_eV_per_atom'],rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(temperature,data['temperature_K_dof3N'],rtol=1e-12,atol=1e-9)
            np.testing.assert_allclose(2*kinetic/((3*n-3)*units.kB),data['temperature_K_dof3Nm3'],rtol=1e-12,atol=1e-9)
            stress_check=check_stress(data['stress_virial_GPa'],data['stress_total_GPa'],data['pressure_with_kinetic_GPa'],p,masses,cell)
            stress_formats.add(stress_check['dtype'])
            np.testing.assert_allclose(np.linalg.det(cell)/n,data['volume_A3_per_atom'],rtol=1e-12,atol=1e-12)
            state_step=int(data['state_nsteps'])
            final_state={k:data[k].copy() for k in data.files if k.startswith('state_')}
            if state_step in steps:
                i=int(np.where(steps==state_step)[0][0])
                np.testing.assert_array_equal(data['state_q'],data['positions_A'][i])
                np.testing.assert_array_equal(data['state_p'],data['momenta'][i])
                np.testing.assert_array_equal(data['state_h'],cell[i])
                kT=units.kB*stage['temperature_K']
                Q=np.full(settings['tchain'],kT*(settings['thermostat_time_fs']*units.fs)**2);Q[0]*=3*n
                R=np.full(settings['pchain'],kT*(settings['barostat_time_fs']*units.fs)**2);R[0]*=9
                W=(n+1)*kT*(settings['barostat_time_fs']*units.fs)**2
                eta=data['state_eta'];xi=data['state_xi']
                thermostat=3*n*kT*eta[0]+kT*eta[1:].sum()+np.sum(data['state_p_eta']**2/(2*Q))
                barostat=9*kT*xi[0]+kT*xi[1:].sum()+np.sum(data['state_p_xi']**2/(2*R))
                cell_kinetic=np.sum(data['state_p_g']**2)/(2*W)
                pressure_volume=settings['pressure_GPa']*units.GPa*np.linalg.det(data['state_h'])
                extended=data['potential_eV_per_atom'][i]+kinetic[i]/n+(thermostat+barostat+cell_kinetic+pressure_volume)/n
                error=abs(extended-data['extended_energy_eV_per_atom'][i])
                maximum['extended_energy_eV_per_atom']=max(maximum['extended_energy_eV_per_atom'],float(error))
                np.testing.assert_allclose(extended,data['extended_energy_eV_per_atom'][i],rtol=0,atol=1e-10)
                checked_extended+=1
            collected.extend(steps.tolist());energies.extend(data['extended_energy_eV_per_atom'].tolist());times.extend(t.tolist())
    expected=list(range(0,total_steps+1,cadence))
    if expected[-1]!=total_steps:expected.append(total_steps)
    if collected!=expected or manifest['steps_committed']!=total_steps or checked_extended==0:
        raise ValueError('Trajectory cadence, coverage or checkpoint-energy coverage failed')
    e=np.asarray(energies);time_values=np.asarray(times)
    spread=float(np.ptp(e));slope=float(np.polyfit(time_values,e-e[0],1)[0])
    np.testing.assert_allclose(spread,completed['extended_energy_range_eV_per_atom'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(slope,completed['extended_energy_drift_eV_per_atom_per_ps'],rtol=0,atol=1e-12)
    with np.load(folder/'initial_state.npz',allow_pickle=False) as initial:
        for key in ['state_p_g','state_eta','state_p_eta','state_xi','state_p_xi']:
            if np.any(initial[key]!=0):raise ValueError('Unexpected chain state at temperature boundary')
        if previous_folder is not None:
            previous_manifest=read(previous_folder/'manifest.json')
            previous=previous_folder/previous_manifest['chunks'][-1]['file']
            if sha(previous)!=previous_manifest['chunks'][-1]['sha256']:raise ValueError('Previous stage changed')
            with np.load(previous,allow_pickle=False) as end:
                for key in ['state_q','state_p','state_h']:
                    np.testing.assert_array_equal(initial[key],end[key])
    return dict(job=job['key'],stage=stage['index'],samples=len(collected),passed=True,
                independent_extended_energy_checks=checked_extended,maximum_discrepancies=maximum,
                temperature_boundary_continuity_checked=previous_folder is not None,
                numerical_energy_check_passed=completed['numerical_energy_check_passed'],
                source_completion_sha256=sha(folder/'completed.json'),stress_formats=sorted(stress_formats))


def main():
    protocol=read(SOURCE/'protocol.json');results=[];failures=[]
    for job in protocol['jobs']:
        previous=None
        for stage in job['stages']:
            folder=SOURCE/job['key']/f"stage_{stage['index']:02d}_{stage['direction']}_{stage['temperature_K']}K"
            if (folder/'completed.json').exists():
                try:results.append(audit_stage(folder,job,stage,protocol['settings'],previous))
                except Exception as exc:failures.append(dict(job=job['key'],stage=stage['index'],error=repr(exc)))
            previous=folder
    result=dict(checked_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stages_audited=len(results),
                passed=len(results),failures=failures,all_present_stages_passed=bool(results and not failures),
                results=results,protocol_sha256=sha(SOURCE/'protocol.json'),script_sha256=sha(Path(__file__)),
                stress_arithmetic_sha256=sha(Path(__file__).with_name('npt_stress_arithmetic.py')),
                original_failure_sha256=sha(SOURCE/'independent_trajectory_audit_float32_failure_20261117.json'),
                attempted_stages=len(results)+len(failures),
                scope='All original trajectory checks retained. Float64 stress keeps the original tolerance; float32 stress must exactly match admissible native rounding, and pressure must match the float32 trace exactly. Original strict failures preserved. Does not establish sampling convergence or agreement with DFT.')
    dump(SOURCE/'independent_trajectory_dtype_audit.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['results','scope']}))
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
