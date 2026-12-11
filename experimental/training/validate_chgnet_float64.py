"""Separate float64 validation; preserve the failed float32 adapter preflight."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import copy
import gc
import json
from pathlib import Path
import numpy as np
import torch
from atomlens.models import calculator_by_name
from chgnet_force_precision import (ROOT,RELAX,read,sha,dump,load_atoms,graph_dtype,
    canonical_hash,official_source_hashes,CHGNetFirstDerivativeCalculator,BatchedGraph,AseAtomsAdaptor)

OUT=ROOT/'results/chgnet_float64_preflight_20261117'


def native_force(model,atoms,dtype):
    """The official full efsm _compute branch; omit only constant AtomRef."""
    with graph_dtype(dtype):
        graph=model.graph_converter(AseAtomsAdaptor.get_structure(atoms)).to('cuda')
        batch=BatchedGraph.from_graphs([graph],model.bond_basis_expansion,
                                      model.angle_basis_expansion,compute_stress=True)
        p=model._compute(batch,compute_force=True,compute_stress=True,compute_magmom=True,
                         return_crystal_feas=True)
        return p['f'][0].detach().cpu().numpy().copy()


def main():
    if OUT.exists():raise FileExistsError('Existing float64 validation must be preserved')
    torch.set_num_threads(2);torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    specification=dict(systems=['SrMnO3','LaMnO3'],repeats=[1,2],seed=80817,
        rattle_sigma_A=.01,shear=.002,force_native_float64_atol=1e-10,
        finite_difference_steps_A=[1e-4,5e-5],finite_difference_limit_eV_per_A=1e-6,
        deterministic_algorithms=True,cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
        source_hashes={n:sha(Path(__file__).with_name(n)) for n in ['chgnet_force_precision.py','validate_chgnet_float64.py']},
        official_source_hashes=official_source_hashes(),
        prior_failure='results/chgnet_precision_preflight_20261117; optimized float32 failed its 2e-6 absolute force parity gate and will NOT replace native float32 controls.',
        scope='Retain original float64 thresholds. Compare optimized first derivative with the official full efsm compute branch in double precision, and finite differences of the same energy. No training or geometry-selection change.')
    OUT.mkdir();dump(OUT/'protocol.json',specification)
    native=calculator_by_name('chgnet',device='cuda');original=canonical_hash(native.model)
    expected=read(RELAX/'protocol.json')['initialization_state_dict_sha256']['chgnet']
    if original!=expected:raise ValueError('Wrong foundation weights')
    optimized=CHGNetFirstDerivativeCalculator(native.model,torch.float64)
    official64=copy.deepcopy(native.model).double().eval()
    if canonical_hash(optimized.model,torch.float32)!=original or canonical_hash(official64,torch.float32)!=original:
        raise ValueError('Numerical weights changed during promotion')
    complete=read(RELAX/'completed.json');rows=[]
    for system in specification['systems']:
        key=complete['downstream_structures'][system]['frozen_chgnet']['chosen_case']
        path=RELAX/key/'final_structure.json';unit=load_atoms(path)
        if sha(path)!=read(RELAX/(key+'.json'))['artifacts_sha256']['final_structure.json']:
            raise ValueError('Source structure changed')
        for repeat in specification['repeats']:
            atoms=unit.repeat((repeat,)*3);rng=np.random.default_rng(specification['seed'])
            if repeat==2:
                deformation=np.eye(3);deformation[0,1]=specification['shear']
                atoms.set_cell(atoms.cell.array@deformation,scale_atoms=True)
            atoms.positions+=rng.normal(scale=specification['rattle_sigma_A'],size=(len(atoms),3))
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            reference=native_force(official64,atoms,torch.float64);native_peak=torch.cuda.max_memory_allocated()
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            _,forces=optimized.evaluate(atoms);optimized_peak=torch.cuda.max_memory_allocated()
            delta=float(np.max(abs(reference-forces)))
            np.testing.assert_allclose(forces,reference,atol=specification['force_native_float64_atol'],rtol=0)
            direction=rng.normal(size=(len(atoms),3));direction/=np.linalg.norm(direction)
            analytic=-float(np.sum(forces*direction));errors=[]
            for h in specification['finite_difference_steps_A']:
                plus=atoms.copy();minus=atoms.copy();plus.positions+=h*direction;minus.positions-=h*direction
                ep,_=optimized.evaluate(plus);em,_=optimized.evaluate(minus)
                errors.append(abs((ep-em)/(2*h)-analytic))
            if max(errors)>specification['finite_difference_limit_eV_per_A']:
                raise ValueError('Float64 energy derivative check failed')
            with graph_dtype(torch.float32):
                g32=native.model.graph_converter(AseAtomsAdaptor.get_structure(atoms))
            with graph_dtype(torch.float64):
                g64=official64.graph_converter(AseAtomsAdaptor.get_structure(atoms))
            for name in ['atomic_number','atom_graph','bond_graph','directed2undirected','undirected2directed']:
                if not torch.equal(getattr(g32,name),getattr(g64,name)):
                    raise ValueError('Graph topology changed on promotion')
            row=dict(system=system,repeat=repeat,n_atoms=len(atoms),passed=True,
                native_vs_optimized64_max_force_difference_eV_per_A=delta,
                finite_difference_errors_eV_per_A=errors,native64_peak_bytes=native_peak,
                optimized64_peak_bytes=optimized_peak,integer_graph_equal=True,
                source_structure_sha256=sha(path))
            rows.append(row);dump(OUT/'progress.json',dict(results=rows));print(json.dumps(row),flush=True)
            del g32,g64;gc.collect();torch.cuda.empty_cache()
    dump(OUT/'completed.json',dict(passed=True,results=rows,foundation_sha256=original,
        float64_state_sha256=canonical_hash(optimized.model),
        float64_projected_back_to_float32_sha256=canonical_hash(optimized.model,torch.float32),
        protocol_sha256=sha(OUT/'protocol.json'),source_hashes=specification['source_hashes']))


if __name__=='__main__':
    if not 1<=len([x for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x])<=2:
        raise ValueError('Explicit one/two-GPU limit required')
    main()
