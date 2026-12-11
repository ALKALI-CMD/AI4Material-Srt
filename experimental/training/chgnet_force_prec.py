"""CHGNet force inference without retaining a second-derivative graph.

Only first coordinate derivatives are needed for finite-displacement phonons.
The native model creates derivative graphs for training. Here we use its same
graph builder and energy computation, then differentiate once. The atomic
composition reference is coordinate independent and is omitted from the
internal network-energy diagnostic; this calculator exposes forces only.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import argparse
from contextlib import contextmanager
import copy
import gc
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from ase.calculators.calculator import Calculator,all_changes
from pymatgen.io.ase import AseAtomsAdaptor

import chgnet.graph.converter as converter_module
import chgnet.graph.crystalgraph as crystalgraph_module
import chgnet.model.model as model_module
from chgnet.model.model import BatchedGraph

from evaluate_bounded_test import read,sha,locked_runs
from md_timestep_validation import load_atoms,dump

ROOT=Path(__file__).resolve().parents[2]
RELAX=ROOT/'results/structural_relaxation_20261116'
PREFLIGHT=ROOT/'results/chgnet_precision_preflight_20261117'


def canonical_hash(model, dtype=None):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        value=tensor.detach().cpu()
        if dtype is not None and value.is_floating_point():value=value.to(dtype)
        h.update(name.encode());h.update(value.numpy().tobytes())
    return h.hexdigest()


@contextmanager
def graph_dtype(dtype):
    """Scoped to this serial inference process; never edit installed files."""
    modules=[converter_module,crystalgraph_module,model_module]
    previous=[m.TORCH_DTYPE for m in modules]
    default=torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        for module in modules:module.TORCH_DTYPE=dtype
        yield
    finally:
        torch.set_default_dtype(default)
        for module,old in zip(modules,previous):module.TORCH_DTYPE=old


class CHGNetFirstDerivativeCalculator(Calculator):
    implemented_properties=['forces']

    def __init__(self, model, dtype, device='cuda', **kwargs):
        super().__init__(**kwargs)
        self.model=copy.deepcopy(model).to(device=device,dtype=dtype).eval()
        self.model.requires_grad_(False)
        self.dtype=dtype;self.device=device
        for value in list(self.model.parameters())+list(self.model.buffers()):
            if value.is_floating_point() and value.dtype!=dtype:
                raise ValueError('Model has a floating tensor with the wrong precision')

    def batch_graph(self,atoms):
        graph=self.model.graph_converter(AseAtomsAdaptor.get_structure(atoms)).to(self.device)
        for key in ['atom_frac_coord','lattice','neighbor_image']:
            if getattr(graph,key).dtype!=self.dtype:raise ValueError('Geometry precision mismatch')
        batch=BatchedGraph.from_graphs([graph],self.model.bond_basis_expansion,
                                      self.model.angle_basis_expansion,compute_stress=False)
        return graph,batch

    def evaluate(self,atoms,native_force_graph=False):
        with graph_dtype(self.dtype):
            _,batch=self.batch_graph(atoms)
            intensive=self.model.is_intensive
            try:
                # Native force evaluation differentiates the extensive network
                # energy before its final per-atom normalization. Match that
                # operation order exactly, avoiding multiply/divide roundoff.
                self.model.is_intensive=False
                prediction=self.model._compute(batch,compute_force=native_force_graph,
                                                compute_stress=False,compute_magmom=False)
            finally:self.model.is_intensive=intensive
            energy=prediction['e'].sum()
            if native_force_graph:
                force=prediction['f'][0]
            else:
                force=-torch.autograd.grad(energy,batch.atom_positions,create_graph=False,
                                          retain_graph=False)[0]
            return float(energy.detach().cpu()),force.detach().cpu().numpy().copy()

    def calculate(self,atoms=None,properties=None,system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        energy,forces=self.evaluate(atoms)
        self.results={'forces':forces,'network_energy_without_composition_eV':energy}


def official_source_hashes():
    import chgnet.model.dynamics as dynamics_module
    import chgnet.model.basis as basis_module
    return {module.__name__:sha(Path(inspect.getfile(module))) for module in
            [converter_module,crystalgraph_module,model_module,dynamics_module,basis_module]}


def preflight():
    if PREFLIGHT.exists():raise FileExistsError('Existing precision preflight; diagnose rather than overwrite')
    from atomlens.models import calculator_by_name
    locked_runs(ROOT)
    completed=read(RELAX/'completed.json');source_protocol=read(RELAX/'protocol.json')
    specification=dict(systems=['SrMnO3','LaMnO3'],
        tests=['rattled_unit_cell','sheared_rattled_2x2x2'],seed=80817,
        rattle_sigma_A=.01,shear=.002,force_native_float32_atol=2e-6,
        force_native_float32_rtol=1e-5,force_native_float64_atol=1e-10,
        directional_energy_difference_steps_A=[1e-4,5e-5],directional_force_error_limit_eV_per_A=1e-6,
        adapter_sha256=sha(Path(__file__)),official_source_sha256=official_source_hashes(),
        source_relaxation_completion_sha256=sha(RELAX/'completed.json'),
        scope='Same pretrained numbers, native graph/energy operations; only first derivative retained. Network-energy diagnostic omits coordinate-independent atomic composition baseline; calculator does not expose total energies or stresses.')
    PREFLIGHT.mkdir();dump(PREFLIGHT/'protocol.json',specification)
    torch.set_default_dtype(torch.float32)
    native=calculator_by_name('chgnet',device='cuda');original=canonical_hash(native.model)
    if original!=source_protocol['initialization_state_dict_sha256']['chgnet']:
        raise ValueError('Foundation weights do not match the locked experiment')
    optimized32=CHGNetFirstDerivativeCalculator(native.model,torch.float32)
    optimized64=CHGNetFirstDerivativeCalculator(native.model,torch.float64)
    if canonical_hash(optimized32.model)!=original or canonical_hash(optimized64.model,torch.float32)!=original:
        raise ValueError('Promoted model changed stored numerical weights/buffers')
    rows=[]
    for system in specification['systems']:
        key=completed['downstream_structures'][system]['frozen_chgnet']['chosen_case']
        structure=RELAX/key/'final_structure.json'
        saved=read(RELAX/(key+'.json'))
        if sha(structure)!=saved['artifacts_sha256']['final_structure.json']:raise ValueError('Structure changed')
        unit=load_atoms(structure)
        for repeat in [1,2]:
            atoms=unit.repeat((repeat,)*3)
            rng=np.random.default_rng(specification['seed'])
            if repeat==2:
                deformation=np.eye(3);deformation[0,1]=specification['shear']
                atoms.set_cell(atoms.cell.array@deformation,scale_atoms=True)
            atoms.positions+=rng.normal(scale=specification['rattle_sigma_A'],size=(len(atoms),3))
            with graph_dtype(torch.float32):
                atoms.calc=native;torch.cuda.reset_peak_memory_stats()
                reference=atoms.get_forces().copy();native_peak=torch.cuda.max_memory_allocated()
            _,f32=optimized32.evaluate(atoms)
            np.testing.assert_allclose(f32,reference,atol=specification['force_native_float32_atol'],rtol=specification['force_native_float32_rtol'])
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            _,f64=optimized64.evaluate(atoms);optimized_peak=torch.cuda.max_memory_allocated()
            _,f64_native=optimized64.evaluate(atoms,native_force_graph=True)
            np.testing.assert_allclose(f64,f64_native,rtol=0,atol=specification['force_native_float64_atol'])
            with graph_dtype(torch.float32):g32,_=optimized32.batch_graph(atoms)
            with graph_dtype(torch.float64):g64,_=optimized64.batch_graph(atoms)
            for name in ['atomic_number','atom_graph','bond_graph','directed2undirected','undirected2directed']:
                if not torch.equal(getattr(g32,name),getattr(g64,name)):raise ValueError('Precision changed the integer graph topology')
            direction=rng.normal(size=(len(atoms),3));direction/=np.linalg.norm(direction)
            predicted=-float(np.sum(f64*direction));errors=[]
            for h in specification['directional_energy_difference_steps_A']:
                plus=atoms.copy();minus=atoms.copy();plus.positions+=h*direction;minus.positions-=h*direction
                ep,_=optimized64.evaluate(plus);em,_=optimized64.evaluate(minus)
                derivative=(ep-em)/(2*h);error=abs(derivative-predicted);errors.append(error)
                if error>specification['directional_force_error_limit_eV_per_A']:raise ValueError('Force/energy derivative check failed')
            row=dict(system=system,repeat=repeat,n_atoms=len(atoms),
                native_vs_optimized32_max_force_difference_eV_per_A=float(np.max(abs(reference-f32))),
                native_vs_optimized64_max_force_difference_eV_per_A=float(np.max(abs(f64_native-f64))),
                float32_vs_float64_max_force_difference_eV_per_A=float(np.max(abs(f32-f64))),
                directional_force_errors_eV_per_A=errors,native32_peak_bytes=native_peak,optimized64_peak_bytes=optimized_peak,
                integer_graph_equal=True,passed=True,source_structure_sha256=sha(structure))
            rows.append(row);dump(PREFLIGHT/'progress.json',dict(results=rows));print(json.dumps(row),flush=True)
            del g32,g64;gc.collect();torch.cuda.empty_cache()
    if canonical_hash(native.model)!=original:raise ValueError('Native foundation weights changed')
    dump(PREFLIGHT/'completed.json',dict(passed=True,results=rows,foundation_sha256=original,
        float64_state_sha256=canonical_hash(optimized64.model),float64_projected_back_to_float32_sha256=canonical_hash(optimized64.model,torch.float32),
        protocol_sha256=sha(PREFLIGHT/'protocol.json'),adapter_sha256=sha(Path(__file__)),
        official_source_sha256=official_source_hashes()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    if not args.preflight:parser.error('Use --preflight')
    import os
    if not 1<=len([x for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x])<=2:
        raise ValueError('Explicit one/two-GPU limit required')
    torch.set_num_threads(2)
    preflight()
