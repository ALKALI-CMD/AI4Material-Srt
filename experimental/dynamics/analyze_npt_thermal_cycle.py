"""Geometry and sampling diagnostics for committed heating/cooling plateaus.

The finite-q Ornstein-Zernike length is an explicitly conditional diagnostic,
not a fitted thermodynamic correlation length or a phase-transition estimate.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import datetime
import json
import os
from pathlib import Path
import time

import numpy as np
from ase import Atoms
from ase.geometry import find_mic
from scipy.stats import t as student_t

from evaluate_bounded_test import read, sha
from npt_heating_cooling import dump, checked_chunks
from perovskite_geometry import analyze

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'results/npt_heating_cooling_20261117'
OUT = ROOT/'results/npt_observables_20261117'
FIELDS = {'R_rotation':slice(0,3), 'M_rotation':slice(3,6),
          'Q2':slice(6,7), 'Q2_staggered_xy':slice(7,8)}


def series_statistics(values, dt_ps):
    """Initial-positive monotone autocorrelation pairs, then block intervals."""
    x = np.asarray(values, dtype=float)
    if len(x)<8 or not np.isfinite(x).all():
        return dict(available=False, reason='Fewer than eight finite, uniformly spaced observations')
    centered = x-x.mean()
    variance = float(np.mean(centered**2))
    if variance < 1e-24:
        return dict(available=True, mean=float(x.mean()), constant_series=True,
                    effective_samples=None, block_confidence_interval_95=None,
                    adequate_effective_samples=False)
    n = len(x)
    spectrum = np.fft.rfft(centered, n=1 << (2*n-1).bit_length())
    covariance = np.fft.irfft(spectrum*spectrum.conj())[:n]
    covariance /= np.arange(n,0,-1)
    rho = covariance/covariance[0]
    correlation_sum = 0.
    previous_pair = float('inf')
    last_lag = 0
    for lag in range(1,n//2-1,2):
        pair = float(rho[lag]+rho[lag+1])
        if pair <= 0:
            break
        pair = min(pair, previous_pair)
        correlation_sum += pair
        previous_pair = pair
        last_lag = lag+1
    inefficiency = max(1.,1+2*correlation_sum)
    effective = n/inefficiency
    tau = .5*inefficiency*dt_ps
    block_size = max(1,int(np.ceil(max(.5,5*tau)/dt_ps)))
    count = n//block_size
    interval = None
    if count >= 4:
        block_means = x[:count*block_size].reshape(count,block_size).mean(axis=1)
        radius = float(student_t.ppf(.975,count-1)*block_means.std(ddof=1)/np.sqrt(count))
        interval = [float(block_means.mean()-radius),float(block_means.mean()+radius)]
    return dict(available=True, mean=float(x.mean()), standard_deviation=float(x.std(ddof=1)),
                autocorrelation_time_ps=tau, effective_samples=float(effective),
                autocorrelation_last_lag_ps=last_lag*dt_ps,
                block_duration_ps=block_size*dt_ps, complete_blocks=count,
                block_confidence_interval_95=interval,
                first_half_mean=float(x[:n//2].mean()), second_half_mean=float(x[n//2:].mean()),
                adequate_effective_samples=bool(effective>=20 and interval is not None))


def spatial_diagnostics(fields, fractional_sites, cell):
    """Connected structure factors and binned real-space correlations.

    S(q) = <|sum_i (f_i-<f_i>) exp(-i q.r_i)|^2>/N.
    xi(q) = sqrt(S(0)/S(q)-1)/|q| assumes a Lorentzian S(q).
    Cell reciprocal vectors and site positions use the fixed reference grid.
    """
    fields = np.asarray(fields, dtype=float)
    frames, n, components = fields.shape
    if frames < 8:
        return dict(available=False,reason='Fewer than eight fully valid geometry frames')
    qh = np.vstack([np.zeros(3),np.eye(3)])
    phase = np.exp(-2j*np.pi*np.asarray(fractional_sites)@qh.T)
    centered = fields-fields.mean(axis=0,keepdims=True)
    fourier = np.einsum('tnc,nq->tqc',centered,phase,optimize=True)
    power = np.mean(np.sum(abs(fourier)**2,axis=2),axis=0)/n
    wavevector = 2*np.pi*np.linalg.inv(cell).T
    q_norm = np.linalg.norm(wavevector,axis=1)
    lengths = []
    for axis in range(3):
        sq = float(power[axis+1]); s0 = float(power[0])
        ratio = s0/sq if sq > 1e-20 else None
        xi = np.sqrt(ratio-1)/q_norm[axis] if ratio is not None and ratio>=1 else None
        period = 2*np.pi/q_norm[axis]
        lengths.append(dict(axis=axis,q_magnitude_per_A=float(q_norm[axis]),
             S0_over_Sq=ratio,xi_OZ_A=None if xi is None else float(xi),
             periodic_height_A=float(period),
             reaches_quarter_box=None if xi is None else bool(xi>=period/4)))
    ii,jj = np.triu_indices(n,k=1)
    _, distances = find_mic((fractional_sites[jj]-fractional_sites[ii])@cell,cell,pbc=True)
    spacing = (abs(np.linalg.det(cell))/n)**(1/3)
    half_height = min(2*np.pi/q_norm)/2
    width = spacing/2
    edges = np.arange(0,half_height+width*.50001,width)
    pair_covariance = np.einsum('tic,tic->i',centered[:,ii,:],centered[:,jj,:],optimize=True)/frames
    self_covariance = float(np.mean(np.sum(centered**2,axis=2)))
    bins = []
    for lo,hi in zip(edges[:-1],edges[1:]):
        selected = (distances>lo)&(distances<=hi)
        if selected.any():
            value = float(pair_covariance[selected].mean())
            bins.append(dict(mean_distance_A=float(distances[selected].mean()),pairs=int(selected.sum()),
                             connected_covariance=value,
                             normalized_correlation=value/self_covariance if self_covariance>1e-20 else None))
    return dict(available=True,frames=frames,sites=n,components=components,
                connected_structure_factors=power.tolist(),finite_q_lengths=lengths,
                connected_pair_correlation=bins,
                assumption='Finite-q Lorentzian diagnostic; no fitted exponential length or established size convergence. Invalid/negative ratios are unavailable, never set to zero.')


def geometric_frame(atoms, reference):
    detail = analyze(atoms,reference)
    sites = detail['sites']
    rotations = np.array([v['rotation_vector_degrees'] for v in sites])
    q2 = np.array([v['axis_Q2_A'] for v in sites])
    q3 = np.array([v['axis_Q3_A'] for v in sites])
    grid = np.asarray(reference['b_site_indices'])
    local_valid = np.array([v['seventh_to_sixth_distance_ratio']>=1.15
        and v['minimum_opposite_angle_degrees']>=140 and v['orientation_fit_RMS']<=.25 for v in sites])
    r = rotations*((-1.)**grid.sum(axis=1))[:,None]
    m = rotations*((-1.)**(grid.sum(axis=1)[:,None]-grid))
    field = np.column_stack([r,m,q2,q2*((-1.)**grid[:,:2].sum(axis=1))])
    row = dict(mean_JT_amplitude_A=detail['mean_JT_amplitude_A'],
               mean_rotation_magnitude_degrees=detail['mean_rotation_magnitude_degrees'],
               mean_BXB_angle_degrees=detail['mean_BXB_angle_degrees'],
               mean_Q2_A=float(q2.mean()), mean_Q2_staggered_xy_A=float(field[:,7].mean()),
               local_valid_fraction=float(local_valid.mean()),
               corner_sharing_topology=detail['corner_sharing_topology'],
               fully_valid=bool(detail['corner_sharing_topology'] and local_valid.all()),
               R_vector_degrees=detail['R_vector_degrees'],M_components_degrees=detail['M_components_degrees'])
    return row,field,q2,q3,rotations,local_valid


def analyze_stage(job,stage):
    name = f"stage_{stage['index']:02d}_{stage['direction']}_{stage['temperature_K']}K"
    source = SOURCE/job['key']/name
    output = OUT/job['key']/name
    if not (source/'completed.json').exists():
        return None
    completed = read(source/'completed.json')
    if completed['manifest_sha256']!=sha(source/'manifest.json'):
        raise ValueError('Completed stage manifest changed')
    if (output/'completed.json').exists():
        prior=read(output/'completed.json')
        if prior['source_completion_sha256']!=sha(source/'completed.json'):
            raise ValueError('Analyzed trajectory changed')
        for filename,digest in prior['artifact_sha256'].items():
            if sha(output/filename)!=digest:raise ValueError('Analyzed observations changed')
        return prior
    if output.exists():
        raise FileExistsError('Partial geometry analysis requires explicit diagnosis')
    output.mkdir(parents=True)
    manifest=read(source/'manifest.json')
    atoms=Atoms(numbers=job['geometry_reference']['numbers'],pbc=True)
    reference=job['geometry_reference']
    rows=[];fields=[];q2_all=[];q3_all=[];rotation_all=[];valid_all=[];thermodynamic=[]
    start=time.time()
    with (output/'geometry.jsonl').open('x') as stream:
        for path in checked_chunks(source,manifest):
            with np.load(path,allow_pickle=False) as chunk:
                for i,t in enumerate(chunk['time_ps']):
                    atoms.set_cell(chunk['cell_A'][i]);atoms.set_positions(chunk['positions_A'][i])
                    # Keep frames with invalid coordination in the record. Geometry
                    # failure is not a reason to discard the MD trajectory.
                    try:
                        row,field,q2,q3,rotation,valid=geometric_frame(atoms,reference)
                    except Exception as exc:
                        row=dict(error=repr(exc),fully_valid=False,local_valid_fraction=0.)
                        b=len(reference['b_atom_indices'])
                        field=np.full((b,8),np.nan);q2=q3=np.full(b,np.nan)
                        rotation=np.full((b,3),np.nan);valid=np.zeros(b,dtype=bool)
                    row.update(time_ps=float(t),production=bool(t>stage['equilibration_ps']))
                    stream.write(json.dumps(row,allow_nan=False)+'\n')
                    rows.append(row);fields.append(field);q2_all.append(q2);q3_all.append(q3)
                    rotation_all.append(rotation);valid_all.append(valid)
                    thermodynamic.append({k:chunk[k][i].copy() for k in ['temperature_K_dof3N','volume_A3_per_atom','cell_A']})
            stream.flush()
            dump(OUT/'status.json',dict(pid=os.getpid(),phase='geometry',job=job['key'],stage=stage['index'],frames=len(rows)))
    times=np.array([v['time_ps'] for v in rows]);production=times>stage['equilibration_ps']
    full_valid=np.array([v['fully_valid'] for v in rows])
    fields=np.array(fields)
    np.savez_compressed(output/'geometry_arrays.npz',time_ps=times,fully_valid=full_valid,
        local_valid=np.array(valid_all),site_fields=fields,site_Q2_A=np.array(q2_all),site_Q3_A=np.array(q3_all),
        site_rotation_degrees=np.array(rotation_all))
    series={}
    for key in ['mean_JT_amplitude_A','mean_rotation_magnitude_degrees','mean_BXB_angle_degrees',
                'mean_Q2_A','mean_Q2_staggered_xy_A']:
        values=np.array([v.get(key,np.nan) if v.get(key) is not None else np.nan for v in rows])[production]
        series[key]=series_statistics(values, .02)
    for key in ['temperature_K_dof3N','volume_A3_per_atom']:
        series[key]=series_statistics([v[key] for i,v in enumerate(thermodynamic) if production[i]],.02)
    for prefix,group in [('R',slice(0,3)),('M',slice(3,6))]:
        values=fields[:,:,group].mean(axis=1)
        values[~full_valid]=np.nan
        for axis in range(3):
            series[f'{prefix}_{axis}_degrees']=series_statistics(values[production,axis],.02)
    valid_production=production&full_valid
    reference_atoms=Atoms(numbers=reference['numbers'],cell=reference['cell_A'],pbc=True)
    # B integer indices supply a fixed material frame; no instantaneous
    # relabeling is allowed to erase disorder.
    bcart=np.array(reference['b_site_indices'])@np.array(reference['b_basis_A'])
    frac=bcart@np.linalg.inv(reference_atoms.cell.array)
    mean_cell=np.mean([v['cell_A'] for i,v in enumerate(thermodynamic) if production[i]],axis=0)
    spatial={name:spatial_diagnostics(fields[valid_production,:,columns],frac,mean_cell)
             for name,columns in FIELDS.items()}
    selected_series=['temperature_K_dof3N','volume_A3_per_atom','mean_JT_amplitude_A','mean_rotation_magnitude_degrees']
    checks={}
    for key in selected_series:
        value=series[key]
        checks[key+'_effective_samples']=bool(value.get('adequate_effective_samples',False))
        if value.get('available') and not value.get('constant_series'):
            difference=abs(value['first_half_mean']-value['second_half_mean'])
            threshold={
              'temperature_K_dof3N':.05*stage['temperature_K'],
              'volume_A3_per_atom':.005*abs(value['mean']),
              'mean_JT_amplitude_A':.02,
              'mean_rotation_magnitude_degrees':1.}[key]
            checks[key+'_half_window_agreement']=bool(difference<=threshold)
        else:checks[key+'_half_window_agreement']=False
    checks['mean_temperature_within_5_percent']=bool(abs(series['temperature_K_dof3N']['mean']/stage['temperature_K']-1)<=.05)
    checks['all_production_geometry_valid']=bool(full_valid[production].all())
    result=dict(job_key=job['key'],stage=stage,frames=len(rows),production_frames=int(production.sum()),
        fully_valid_production_frames=int(valid_production.sum()),source_completion_sha256=sha(source/'completed.json'),
        source_manifest_sha256=sha(source/'manifest.json'),series=series,spatial=spatial,checks=checks,
        preliminary_sampling_checks_passed=bool(all(checks.values())),seconds=time.time()-start,
        artifact_sha256={name:sha(output/name) for name in ['geometry.jsonl','geometry_arrays.npz']},
        interpretation='Geometry diagnostics; M/R and spatial results conditional on complete valid BX6 topology. Finite-q length assumes Lorentzian form; no proven equilibrium, phase, Tc, or size/time convergence. Full trajectories and invalid frames retained.')
    dump(output/'completed.json',result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--register',action='store_true');args=parser.parse_args()
    if args.register:
        if OUT.exists():raise FileExistsError('Analysis already registered')
        protocol=dict(registered_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            md_protocol_sha256=sha(SOURCE/'protocol.json'),
            scripts_sha256={n:sha(Path(__file__).with_name(n)) for n in ['analyze_npt_heating_cooling.py','perovskite_geometry.py','npt_heating_cooling.py']},
            frame_interval_ps=.02,geometry='Every saved frame; same periodic BX6 definitions, fixed B-grid labels and validity thresholds as structural analysis. Preserve invalid frames.',
            correlation='Connected site fields after subtracting each site temporal mean, both binned real-space and q=0/three smallest cell reciprocal vectors. xi(q)=sqrt(S0/Sq-1)/|q| is a finite-q Lorentzian diagnostic, unavailable for negative ratios or vanishing Sq. Flag xi>=one-quarter box height.',
            uncertainty='Uniform 20 fs samples, initial-positive monotone paired autocorrelation estimate, blocks at least 0.5 ps and five integrated autocorrelation times, Student t 95 percent intervals only with >=4 complete blocks.',
            limitations='5/10 ps dwell budgets can fail stationarity or effective-sample checks. No inference of phase transitions from completed integration or isolated geometry frames.')
        OUT.mkdir();dump(OUT/'protocol.json',protocol);print(json.dumps(dict(registered=True)));return
    protocol=read(OUT/'protocol.json')
    if protocol['md_protocol_sha256']!=sha(SOURCE/'protocol.json'):raise ValueError('MD protocol changed')
    for name,digest in protocol['scripts_sha256'].items():
        if sha(Path(__file__).with_name(name))!=digest:raise ValueError('Analysis source changed')
    import fcntl
    with (OUT/'analysis.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        done=[]
        for job in read(SOURCE/'protocol.json')['jobs']:
            for stage in job['stages']:
                result=analyze_stage(job,stage)
                if result is not None:
                    done.append(dict(job=job['key'],stage=stage['index'],sampling_checks=result['preliminary_sampling_checks_passed']))
        dump(OUT/'snapshot.json',dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),analyzed_stages=done))
        dump(OUT/'status.json',dict(phase='snapshot_complete',pid=os.getpid(),stages=len(done)))
        print(json.dumps(dict(stages=len(done),preliminary_checks_passed=sum(x['sampling_checks'] for x in done))))


if __name__=='__main__':main()
