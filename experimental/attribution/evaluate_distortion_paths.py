"""All locked models on identical fixed-volume, periodic distortion paths.

No DFT values are manufactured for these newly generated geometries. The
outputs remain model predictions until matched independent references exist.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from evaluate_bounded_test import dump,read,sha,locked_runs,restore
from relax_physical_structures import load_sources
from distortion_paths import make_path,integrate_path,MODES

ROOT=Path(__file__).resolve().parents[2]
AMPLITUDES={mode:np.linspace(-.4,.4,17).tolist() if mode=='Q2_xy' else np.arange(-12,13,2,dtype=float).tolist() for mode in MODES}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'results/distortion_paths_20261116')
    parser.add_argument('--register-only',action='store_true');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();os.chdir(ROOT)
    selected,registration=locked_runs(ROOT)
    runs=[dict(variant='frozen_mace',seed=None),dict(variant='frozen_chgnet',seed=None)]+selected
    sources={k:v for k,v in load_sources(ROOT).items() if k!='CsPbI3_delta'}
    for s in sources.values():s['path_volume_per_formula_A3']=float(abs(np.linalg.det(s['cell_A']))/(len(s['numbers'])/5))
    initial={}
    for family in ['mace','chgnet']:
        values={read(ROOT/r['output']/'manifest.json')['initialization_state_dict_sha256'] for r in selected if ('chgnet' in r['variant'])==(family=='chgnet')}
        if len(values)!=1:raise ValueError('Foundation initialization differs')
        initial[family]=values.pop()
    protocol=dict(runs=runs,sources=sources,amplitudes=AMPLITUDES,repeat=[2,2,2],atoms=40,
        scripts_sha256={name:sha(Path(__file__).with_name(name)) for name in ['evaluate_distortion_paths.py','distortion_paths.py','evaluate_bounded_test.py']},
        initialization_hashes=initial,training_registration=registration,
        modes=dict(M_z='omega_z=(-1)^(nx+ny)*theta',R_z='omega_z=(-1)^(nx+ny+nz)*theta',
                   R_xy_M_z='omega_x=omega_y=(-1)^(nx+ny+nz)*theta; omega_z=(-1)^(nx+ny)*theta',
                   Q2_xy='dx=d0+(-1)^(nx+ny)*Q2/(2sqrt(2)); dy=d0-(-1)^(nx+ny)*Q2/(2sqrt(2))'),
        geometry='Common ideal cubic supercell at each published source volume; fixed cell and A/B atoms. Linear tangential X displacements are not exact finite rigid rotations.',
        reference='All relative energies use this same model/material cubic cell. No fitted offsets and no minimization along additional coordinates.',
        attribution=dict(endpoint='largest positive registered amplitude',quadratures=[16,32],
            relative_completeness_tolerance=.001,absolute_completeness_tolerance_eV=1e-5,
            interpretation='Only X atoms move: zero A/B coordinate attribution is imposed by this path and does not show A/B interactions are irrelevant.'),
        dft_reference_status='Not yet computed for these geometries; do not label these curves DFT-validated.',
        prospective_DFT_grid=dict(rotation_degrees=[-12.,-6.,0.,6.,12.],Q2_A=[-.4,-.2,0.,.2,.4]),
        no_training_or_model_selection=True)
    if args.output.exists():
        if not args.resume or read(args.output/'protocol.json')!=protocol:raise ValueError('Identical protocol required for resume')
    else:
        if args.resume:raise ValueError('No experiment to resume')
        args.output.mkdir(parents=True);dump(args.output/'protocol.json',protocol)
        structures={}
        for system,s in sources.items():
            structures[system]={}
            for mode,amplitudes in AMPLITUDES.items():
                structures[system][mode]=[]
                for amplitude in amplitudes:
                    atoms,tangent=make_path(s['formula'],s['path_volume_per_formula_A3'],mode,amplitude)
                    structures[system][mode].append(dict(amplitude=amplitude,cell_A=atoms.cell.array.tolist(),
                        numbers=atoms.numbers.tolist(),positions_A=atoms.positions.tolist(),derivative_A_per_parameter=tangent.tolist()))
        dump(args.output/'structures.json',structures)
    if args.register_only:
        print(json.dumps(dict(registered=True,models=len(runs),curves=len(runs)*len(sources)*len(MODES))));return
    if not 1<=len([x for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x])<=2:raise ValueError('Explicit one/two GPU limit required')
    import torch
    results={}
    for system,s in sources.items():
        for run in runs:
            name=run['variant']+(f"_seed{run['seed']}" if run['seed'] is not None else '')
            key=system+'__'+name;finish=args.output/(key+'.json')
            if finish.exists():
                saved=read(finish)
                if saved['run']!=run:raise ValueError('Saved model identity changed')
                results[key]=saved;continue
            dump(args.output/'status.json',dict(phase='evaluating',pid=os.getpid(),model=key,completed=len(results),planned=60))
            calc,model=restore(run,ROOT,s['formula'])
            if not run.get('output'):
                h=hashlib.sha256()
                for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
                if h.hexdigest()!=initial['chgnet' if 'chgnet' in run['variant'] else 'mace']:raise ValueError('Foundation changed')
            zero,_=make_path(s['formula'],s['path_volume_per_formula_A3'],'M_z',0.)
            zero.calc=calc;reference_energy=float(zero.get_potential_energy())
            started=time.time();curves={}
            for mode,amplitudes in AMPLITUDES.items():
                values=[]
                for amplitude in amplitudes:
                    atoms,tangent=make_path(s['formula'],s['path_volume_per_formula_A3'],mode,amplitude)
                    atoms.calc=calc;energy=float(atoms.get_potential_energy());forces=atoms.get_forces()
                    values.append(dict(amplitude=amplitude,energy_total_eV=energy,
                        relative_energy_eV_per_atom=(energy-reference_energy)/len(atoms),
                        directional_derivative_eV_per_parameter=float(-np.sum(forces*tangent)),
                        force_max_eV_per_A=float(np.linalg.norm(forces,axis=1).max())))
                endpoint=amplitudes[-1];delta=values[-1]['energy_total_eV']-reference_energy
                attribution={};previous=None
                for points in [16,32]:
                    a=integrate_path(calc,s['formula'],s['path_volume_per_formula_A3'],mode,endpoint,points)
                    residual=float(a.sum()-delta);tolerance=max(1e-5,.001*abs(delta))
                    attribution[str(points)]=dict(atom_attribution_eV=a.tolist(),sum_eV=float(a.sum()),
                        energy_difference_eV=delta,residual_eV=residual,relative_residual=abs(residual)/max(abs(delta),1e-12),
                        passed=abs(residual)<=tolerance,tolerance_eV=tolerance,
                        max_atom_difference_from_lower_quadrature_eV=None if previous is None else float(abs(a-previous).max()))
                    previous=a
                energies=np.array([v['relative_energy_eV_per_atom'] for v in values])
                z=int(np.argmin(abs(np.array(amplitudes))));step=amplitudes[z+1]-amplitudes[z]
                curves[mode]=dict(values=values,attribution=attribution,
                    sampled_minimum_amplitude=amplitudes[int(energies.argmin())],
                    central_curvature_eV_per_atom_per_parameter2=float((energies[z+1]+energies[z-1]-2*energies[z])/step**2),
                    inversion_max_energy_difference_eV_per_atom=float(abs(energies-energies[::-1]).max()))
            saved=dict(run=run,system=system,reference_energy_total_eV=reference_energy,curves=curves,seconds=time.time()-started)
            dump(finish,saved);results[key]=saved
            print(json.dumps(dict(model=key,seconds=saved['seconds'],attribution_passed=sum(c['attribution']['32']['passed'] for c in curves.values()))),flush=True)
            del atoms,calc,model;gc.collect();torch.cuda.empty_cache()
    locked_runs(ROOT)
    dump(args.output/'completed.json',dict(model_materials=len(results),curves=len(results)*len(MODES),
        attribution_passed=sum(c['attribution']['32']['passed'] for s in results.values() for c in s['curves'].values()),
        result_sha256={k:sha(args.output/(k+'.json')) for k in results},protocol_sha256=sha(args.output/'protocol.json'),
        structures_sha256=sha(args.output/'structures.json'),dft_reference_status=protocol['dft_reference_status'],no_training_updates=True))
    dump(args.output/'status.json',dict(phase='complete',pid=os.getpid(),model_materials=len(results)))


if __name__=='__main__':main()
