"""Registered direct model E/F test along a soft mode and a positive control."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / '.imports'))
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import numpy as np
import equilibrium_phonons as core
from phonon_mode_direction import mode_direction

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT/'results/equilibrium_phonon_convergence_followup_20261117/LaMnO3__fusion_seed17'
OUT = ROOT/'results/lamno3_softmode_energy_20261118'
SOURCE_COMPLETION = '1ff5701861b21ba779df96ec54ffde44dde9e8ea839430e3d2137db6a948cf9a'
AMPLITUDES = [.0005,.001,.002,.005,.01,.02,.04,.08]


def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path): return json.loads(path.read_text())
def write(path, value):
    with path.open('x') as stream: json.dump(value, stream, indent=2, allow_nan=False)


def register():
    assert sha(PARENT/'completed.json') == SOURCE_COMPLETION
    parent = read(PARENT/'completed.json'); job = parent['job']
    assert parent['passed'] and all(c['passed'] for c in parent['comparisons'])
    structure = ROOT/job['structure_path']
    checkpoint = ROOT/job['run']['output']/'best.pt'
    assert sha(structure) == job['structure_sha256']
    assert sha(checkpoint) == job['run']['best_checkpoint_sha256']
    case = parent['cases'][parent['final_case']]
    arrays = PARENT/parent['final_case']/'phonons.npz'
    assert sha(arrays) == case['arrays_sha256']
    atoms = core.load_atoms(structure); ph = core.build(atoms, case['case'])
    with np.load(arrays) as data:
        ph.force_constants = data['asr_compact_force_constants']
        original_q = data['qpoints'].copy(); original_f = data['frequencies_THz'].copy()
    replay = ph.run_qpoints(original_q).frequencies
    np.testing.assert_allclose(replay, original_f, atol=1e-9, rtol=0)
    q = case['minimum_qpoint_fractional']; band = case['minimum_mode_index']
    freqs = ph.run_qpoints([q]).frequencies[0]
    controls = [i for i,f in enumerate(freqs) if f > 1. and
                min(abs(f-freqs[j]) for j in range(len(freqs)) if j != i) > .05]
    if not controls: raise ValueError('No isolated positive control under preregistered rule')
    directions, modes, shared = {}, {}, None
    for name,index in [('soft',band),('positive_control',controls[0])]:
        cell, direction, proof = mode_direction(ph, q, index, [1,2,2])
        if shared is not None:
            np.testing.assert_array_equal(cell.numbers, shared.numbers)
            np.testing.assert_allclose(cell.positions, shared.positions, atol=1e-12, rtol=0)
        else: shared = cell
        directions[name] = direction; modes[name] = proof
    assert modes['soft']['frequency_THz'] < -.1 and modes['positive_control']['frequency_THz'] > 1
    OUT.mkdir(exist_ok=False)
    np.savez_compressed(OUT/'directions.npz', numbers=shared.numbers, masses=shared.masses,
                        positions_A=shared.positions, cell_A=shared.cell, **directions)
    sources = [Path(__file__), Path(__file__).with_name('phonon_mode_direction.py'),
               Path(__file__).with_name('test_phonon_mode_direction.py'), Path(core.__file__),
               Path(__file__).with_name('evaluate_bounded_test.py'), ROOT/'src/atomlens/training/checkpoint.py']
    import phonopy.phonon.modulation as module
    write(OUT/'protocol.json', dict(at_utc=now(), parent_completion_sha256=SOURCE_COMPLETION,
          source_arrays_path=str(arrays.relative_to(ROOT)), source_arrays_sha256=sha(arrays),
          job=job, modes=modes, amplitudes_A=AMPLITUDES, repeats=[1,2,2], atoms=len(shared),
          directions_sha256=sha(OUT/'directions.npz'), source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
          phonopy_modulation_sha256=sha(Path(module.__file__)),
          geometry='Fixed selected model-relaxed 40-atom cell, repeated to 160 atoms; no further relaxation or symmetry snapping.',
          normalization='Q is max atomic displacement in A, after the official mass-weighted Bloch pattern and independent geometry-based phase replay.',
          positive_control='First mode at the same q with frequency >1 THz and gap >0.05 THz from every other mode; selection uses saved Hessian, not energy scan.',
          acceptance=dict(curvature_absolute_eV_per_A2=.001, curvature_relative=.01, smallest_amplitudes_A=AMPLITUDES[:3],
                          repeat_energy_eV=1e-9, repeat_force_eV_per_A=1e-9, replication_energy_eV_per_atom=1e-8, replication_force_eV_per_A=1e-8),
          measures='kE=(E(+h)+E(-h)-2E0)/h^2; kF=-(G(+h)-G(-h))/(2h), G=F dot direction. Both must match signed-frequency squared times effective mass at all three smallest amplitudes. Preserve all larger-amplitude results without fitting a barrier.',
          scope='Internal model negative-curvature validation only. No independent DFT, physical phase transition, or magnetic-mechanism claim.',
          documentation=['https://phonopy.github.io/phonopy/setting-tags.html#modulation','https://phonopy.github.io/phonopy/formulation.html'],
          resources=dict(gpus=1, minimum_free_MiB=8192, torch_threads=2)))
    print(json.dumps(dict(registered=True, out=str(OUT), protocol_sha256=sha(OUT/'protocol.json'), modes={k:{f:v[f] for f in ['band','frequency_THz','predicted_curvature_eV_per_A2']} for k,v in modes.items()})))


def verify(protocol):
    assert sha(PARENT/'completed.json') == protocol['parent_completion_sha256']
    assert sha(ROOT/protocol['source_arrays_path']) == protocol['source_arrays_sha256']
    assert sha(OUT/'directions.npz') == protocol['directions_sha256']
    for relative, digest in protocol['source_sha256'].items(): assert sha(ROOT/relative) == digest
    job = protocol['job']
    assert sha(ROOT/job['structure_path']) == job['structure_sha256']
    assert sha(ROOT/job['run']['output']/'best.pt') == job['run']['best_checkpoint_sha256']
    import phonopy.phonon.modulation as module
    assert sha(Path(module.__file__)) == protocol['phonopy_modulation_sha256']


def run():
    import torch
    from ase import Atoms
    protocol = read(OUT/'protocol.json'); verify(protocol)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    torch.set_num_threads(2)
    while torch.cuda.mem_get_info()[0]/2**20 < protocol['resources']['minimum_free_MiB']:
        time.sleep(15)
    calc, model = core.restore(protocol['job']['run'], ROOT, 'LaMnO3')
    assert all(p.dtype == torch.float64 for p in model.parameters() if p.is_floating_point())
    with np.load(OUT/'directions.npz') as data:
        base = Atoms(numbers=data['numbers'], masses=data['masses'], positions=data['positions_A'], cell=data['cell_A'], pbc=True)
        directions = {name:data[name].copy() for name in protocol['modes']}
    def evaluate(atoms):
        calc.reset(); atoms.calc = calc
        energy = float(atoms.get_potential_energy()); forces = atoms.get_forces()
        if not np.isfinite(energy) or forces.shape != (len(atoms),3) or not np.isfinite(forces).all(): raise ValueError('Invalid model E/F')
        return energy, forces.copy()
    e0, f0 = evaluate(base.copy())
    unit = core.load_atoms(ROOT/protocol['job']['structure_path']); eu, fu = evaluate(unit)
    mapping = protocol['modes']['soft']['primitive_atom_indices']
    rep_e = abs(e0/len(base)-eu/len(unit)); rep_f = float(abs(f0-fu[mapping]).max())
    limits = protocol['acceptance']
    assert rep_e <= limits['replication_energy_eV_per_atom'] and rep_f <= limits['replication_force_eV_per_A']
    rows, arrays, comparisons = [], dict(baseline_forces=f0), {}
    for name, direction in directions.items():
        records = {0.:dict(Q_A=0., energy_eV=e0, projected_force_eV_per_A=float(np.sum(f0*direction)))}
        for h in protocol['amplitudes_A']:
            for sign in [-1,1]:
                amplitude = sign*h; atoms = base.copy(); atoms.positions += amplitude*direction
                energy, forces = evaluate(atoms)
                record = dict(mode=name, Q_A=amplitude, energy_eV=energy, delta_energy_eV=energy-e0,
                              projected_force_eV_per_A=float(np.sum(forces*direction)))
                records[amplitude] = record; rows.append(record)
                arrays[name+'_'+str(amplitude)] = forces
        target = protocol['modes'][name]['predicted_curvature_eV_per_A2']
        tolerance = max(limits['curvature_absolute_eV_per_A2'], limits['curvature_relative']*abs(target))
        measured = []
        for h in protocol['amplitudes_A']:
            plus, minus = records[h], records[-h]
            ke = (plus['energy_eV']+minus['energy_eV']-2*e0)/(h*h)
            kf = -(plus['projected_force_eV_per_A']-minus['projected_force_eV_per_A'])/(2*h)
            measured.append(dict(amplitude_A=h, energy_curvature_eV_per_A2=ke, force_curvature_eV_per_A2=kf,
                                 predicted_curvature_eV_per_A2=target, absolute_tolerance=tolerance,
                                 required_small_amplitude=h in limits['smallest_amplitudes_A'],
                                 matches_harmonic_prediction=abs(ke-target)<=tolerance and abs(kf-target)<=tolerance))
        comparisons[name] = dict(curvatures=measured, passed=all(r['matches_harmonic_prediction'] for r in measured if r['required_small_amplitude']),
                                 baseline_projected_force_eV_per_A=records[0.]['projected_force_eV_per_A'])
    repeat_e, repeat_f = evaluate(base.copy())
    repeat = dict(energy_eV=abs(repeat_e-e0), force_eV_per_A=float(abs(repeat_f-f0).max()))
    assert repeat['energy_eV'] <= limits['repeat_energy_eV'] and repeat['force_eV_per_A'] <= limits['repeat_force_eV_per_A']
    np.savez_compressed(OUT/'force_samples.npz', **arrays)
    write(OUT/'energy_curve.json', dict(baseline_energy_eV=e0, atoms=len(base), rows=rows))
    verify(protocol)
    result = dict(at_utc=now(), passed=all(v['passed'] for v in comparisons.values()), comparisons=comparisons,
                  supercell_replication=dict(energy_eV_per_atom=rep_e, force_eV_per_A=rep_f), repeat=repeat,
                  protocol_sha256=sha(OUT/'protocol.json'), force_samples_sha256=sha(OUT/'force_samples.npz'),
                  energy_curve_sha256=sha(OUT/'energy_curve.json'), scope=protocol['scope'])
    write(OUT/'completed.json', result)
    print(json.dumps(dict(passed=result['passed'], comparisons=comparisons)), flush=True)


def launch():
    protocol = read(OUT/'protocol.json'); verify(protocol)
    if (OUT/'launch.json').exists() or (OUT/'completed.json').exists(): raise FileExistsError('Inspect existing worker/result; no implicit restart')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='2', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    command = [sys.executable,str(Path(__file__).resolve()),'--run']
    with (OUT/'worker.log').open('xb') as log:
        child = subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt = dict(pid=child.pid, command=command, at_utc=now(), protocol_sha256=sha(OUT/'protocol.json'))
    write(OUT/'launch.json',receipt);print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--register',action='store_true'); group.add_argument('--launch',action='store_true'); group.add_argument('--run',action='store_true')
    args = parser.parse_args()
    if args.register: register()
    elif args.launch: launch()
    else: run()
