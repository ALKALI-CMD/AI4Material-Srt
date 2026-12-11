"""Separately registered precision/determinism diagnostic on fixed 2^3 cells."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import copy
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from ase.calculators.calculator import Calculator,all_changes
from atomlens.models import calculator_by_name
import equilibrium_phonons as core
from equilibrium_phonons_asr_refinement import reconstruct
from chgnet_force_precision import (canonical_hash,official_source_hashes,graph_dtype,
    CHGNetFirstDerivativeCalculator)
from validate_chgnet_float64 import native_force

ROOT=core.ROOT
OUT=ROOT/'results/chgnet_phonon_precision_diagnostic_20261117'
PREFLIGHT=ROOT/'results/chgnet_float64_preflight_20261117'
DISTANCES=[.005,.0025,.00125,.000625,.0003125]
MODES=['native32_default','native32_deterministic','first_derivative64_deterministic','native64_deterministic']
SCRIPTS=['diagnose_chgnet_phonon_precision.py','chgnet_force_precision.py','validate_chgnet_float64.py',
         'equilibrium_phonons.py','equilibrium_phonons_asr_refinement.py','evaluate_bounded_test.py']


class NativeDoubleForce(Calculator):
    implemented_properties=['forces']
    def __init__(self,model):
        super().__init__();self.model=copy.deepcopy(model).double().eval()
    def calculate(self,atoms=None,properties=None,system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        self.results={'forces':native_force(self.model,atoms,torch.float64)}


class HeadroomCalculator(Calculator):
    implemented_properties=['forces']
    def __init__(self,calculator,minimum_free_MiB):
        super().__init__();self.wrapped=calculator;self.minimum_free_MiB=minimum_free_MiB
    def calculate(self,atoms=None,properties=None,system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        while True:
            free,_=torch.cuda.mem_get_info()
            reusable=torch.cuda.memory_reserved()-torch.cuda.memory_allocated()
            if (free+reusable)/2**20>=self.minimum_free_MiB:break
            gc.collect();torch.cuda.empty_cache()
            core.dump(OUT/'resource_status.json',dict(pid=os.getpid(),phase='waiting_for_gpu_headroom',
                      required_free_MiB=self.minimum_free_MiB,free_MiB=free/2**20))
            time.sleep(15)
        self.wrapped.calculate(atoms,properties=['forces'],system_changes=all_changes)
        self.results={'forces':self.wrapped.results['forces'].copy()}


def register():
    if OUT.exists():raise FileExistsError('Precision diagnostic already registered')
    pre=core.read(PREFLIGHT/'completed.json')
    if not pre['passed'] or len(pre['results'])!=4 or pre['protocol_sha256']!=core.sha(PREFLIGHT/'protocol.json'):
        raise ValueError('Float64 validation incomplete')
    for name,digest in pre['source_hashes'].items():
        if core.sha(Path(__file__).with_name(name))!=digest:raise ValueError('Validated interface changed')
    core.locked_runs(ROOT)
    parent=core.read(ROOT/'results/equilibrium_phonons_asr_refinement_20261116/protocol.json')
    sources=[j for j in parent['jobs'] if j['name']=='frozen_chgnet' and j['system'] in ['SrMnO3','LaMnO3']]
    if len(sources)!=2:raise ValueError('Expected both oxide source cells')
    jobs=[]
    for source in sources:
        for mode in MODES:
            steps=DISTANCES[-1:] if mode=='native64_deterministic' else DISTANCES
            cases=[dict(name='d'+str(d).replace('.','p'),supercell=[2,2,2],distance_A=d) for d in steps]
            jobs.append(dict(source=source,mode=mode,cases=cases))
    protocol=dict(jobs=jobs,cases=sum(len(j['cases']) for j in jobs),registered_epoch=time.time(),
        distances_A=DISTANCES,preflight_completion_sha256=core.sha(PREFLIGHT/'completed.json'),
        preflight_protocol_sha256=core.sha(PREFLIGHT/'protocol.json'),
        foundation_sha256=pre['foundation_sha256'],official_source_hashes=official_source_hashes(),
        scripts_sha256={n:core.sha(Path(__file__).with_name(n)) for n in SCRIPTS},
        convergence=core.LIMITS,qpoints=core.QPOINTS.tolist(),
        gpu_headroom_MiB=dict(native64_deterministic=26000,other_modes=18000),
        factorization='Native float32 default versus native float32 deterministic isolates reduction nondeterminism. Native float32 deterministic versus float64 deterministic tests arithmetic precision; the double-precision first-derivative interface is independently checked against native efsm to 1e-10 eV/A. At the smallest displacement also calculate the full native float64 force graph as a spectral control.',
        precision='All parameters/buffers are exact promotions of stored float32 values. Graph-coordinate arithmetic follows each mode precision; integer neighbor graphs were independently checked unchanged. No training or changes to cutoffs/geometry/ASR/thresholds.',
        forces='All atoms, Cartesian +/- displacements, subtract undisplaced forces, traditional compact FC, ASR level10, 64 identical q points, no NAC.',
        failure_preservation='The initial optimized-float32 parity preflight failed and remains recorded; it is not used for float32 production. All earlier phonon failures remain unchanged.',
        scope='Small-cell numerical diagnosis, not a replacement for 3^3/4^3 size convergence, independently matched DFT, or proof of material stability.')
    OUT.mkdir();core.dump(OUT/'protocol.json',protocol)
    print(json.dumps(dict(registered=True,cases=protocol['cases'],jobs=len(jobs))))


def summarize(protocol):
    rows=[]
    for source in ['SrMnO3','LaMnO3']:
        for mode in MODES[:3]:
            folder=OUT/(source+'__'+mode)
            for left,right in zip(DISTANCES[:-1],DISTANCES[1:]):
                a=folder/('d'+str(left).replace('.','p'))/'phonons.npz'
                b=folder/('d'+str(right).replace('.','p'))/'phonons.npz'
                if not a.exists() or not b.exists():continue
                with np.load(a) as aa,np.load(b) as bb:
                    f=aa['frequencies_THz']-bb['frequencies_THz']
                    raw=aa['raw_compact_force_constants']-bb['raw_compact_force_constants']
                maximum=float(abs(f).max());rms=float(np.sqrt(np.mean(f**2)))
                rows.append(dict(system=source,mode=mode,left_A=left,right_A=right,
                    max_frequency_difference_THz=maximum,RMS_frequency_difference_THz=rms,
                    max_raw_FC_difference_eV_per_A2=float(abs(raw).max()),
                    passed=bool(maximum<=core.LIMITS['displacement_max_THz'] and rms<=core.LIMITS['displacement_RMS_THz'])))
    native_controls=[]
    for system in ['SrMnO3','LaMnO3']:
        label='d'+str(DISTANCES[-1]).replace('.','p')
        a=OUT/(system+'__first_derivative64_deterministic')/label/'phonons.npz'
        b=OUT/(system+'__native64_deterministic')/label/'phonons.npz'
        if a.exists() and b.exists():
            with np.load(a) as aa,np.load(b) as bb:
                diff=aa['frequencies_THz']-bb['frequencies_THz']
                fc=aa['asr_compact_force_constants']-bb['asr_compact_force_constants']
            native_controls.append(dict(system=system,maximum_frequency_difference_THz=float(abs(diff).max()),
                                       maximum_FC_difference_eV_per_A2=float(abs(fc).max())))
    result=dict(displacement_comparisons=rows,native_double_controls=native_controls,
                protocol_sha256=core.sha(OUT/'protocol.json'),scope=protocol['scope'])
    core.dump(OUT/'summary.json',result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--register',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.register:register();return
    if not args.resume:parser.error('Need registration and --resume')
    if not 1<=len([x for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x])<=2:raise ValueError('Explicit GPU limit required')
    torch.set_num_threads(2);torch.set_default_dtype(torch.float32)
    protocol=core.read(OUT/'protocol.json');core.locked_runs(ROOT);core.reconstruct=reconstruct
    if official_source_hashes()!=protocol['official_source_hashes']:raise ValueError('Installed CHGNet source changed')
    for name,digest in protocol['scripts_sha256'].items():
        if core.sha(Path(__file__).with_name(name))!=digest:raise ValueError('Precision experiment source changed')
    results=[]
    for plan in protocol['jobs']:
        source=plan['source'];mode=plan['mode'];folder=OUT/(source['system']+'__'+mode);folder.mkdir(exist_ok=True)
        deterministic=mode!='native32_default';torch.use_deterministic_algorithms(deterministic)
        if core.sha(ROOT/source['structure_path'])!=source['structure_sha256']:raise ValueError('Chosen structure changed')
        atoms=core.load_atoms(ROOT/source['structure_path'])
        native=calculator_by_name('chgnet',device='cuda');native.model.eval()
        if canonical_hash(native.model)!=protocol['foundation_sha256']:raise ValueError('Foundation parameters changed')
        if mode.startswith('native32'):calculator=native
        elif mode=='first_derivative64_deterministic':calculator=CHGNetFirstDerivativeCalculator(native.model,torch.float64)
        else:calculator=NativeDoubleForce(native.model)
        if canonical_hash(calculator.model,torch.float32)!=protocol['foundation_sha256']:raise ValueError('Precision changed numerical weights')
        wrapped=HeadroomCalculator(calculator,protocol['gpu_headroom_MiB']['native64_deterministic' if mode=='native64_deterministic' else 'other_modes'])
        identity=dict(system=source['system'],name='frozen_chgnet',chosen_case=source['chosen_case'],
            structure_sha256=source['structure_sha256'],run=source['run'],precision_mode=mode,
            protocol_sha256=core.sha(OUT/'protocol.json'))
        repeat_path=folder/'baseline_repeatability.json'
        if not repeat_path.exists():
            supercell=atoms.repeat((2,2,2));observed=[]
            for _ in range(5):
                wrapped.calculate(supercell);observed.append(wrapped.results['forces'].copy())
            core.dump(repeat_path,dict(repetitions=5,maximum_repeat_range_eV_per_A=float(np.ptp(observed,axis=0).max()),
                                      mode=mode,deterministic=deterministic))
        for case in plan['cases']:
            directory=folder/case['name'];finish=directory/'completed.json'
            if finish.exists():
                value=core.read(finish)
                if value['identity']!=identity or core.sha(directory/'phonons.npz')!=value['arrays_sha256']:
                    raise ValueError('Recorded precision case changed')
            else:
                torch.cuda.reset_peak_memory_stats()
                value=core.run_case(wrapped,atoms,case,directory,OUT/'status.json',identity)
                print(json.dumps(dict(system=source['system'],mode=mode,distance=case['distance_A'],seconds=value['seconds'],peak_bytes=value['cuda_peak_bytes'])),flush=True)
            results.append(dict(path=str(finish.relative_to(ROOT)),sha256=core.sha(finish)))
            summarize(protocol);gc.collect();torch.cuda.empty_cache()
        del calculator,wrapped,native,atoms;gc.collect();torch.cuda.empty_cache()
    summary=summarize(protocol)
    core.locked_runs(ROOT)
    core.dump(OUT/'completed.json',dict(cases=len(results),results=results,summary_sha256=core.sha(OUT/'summary.json'),protocol_sha256=core.sha(OUT/'protocol.json')))
    core.dump(OUT/'status.json',dict(phase='complete',pid=os.getpid(),cases=len(results)))


if __name__=='__main__':main()
